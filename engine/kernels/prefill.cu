// Prefill GEMMs (M5): chunks of M = 128..8192 rows at per-rank TP=4 shapes, on tensor cores, reading
// the decode weight layouts unchanged (L1 tile_fp8, L2 = bf16 rows through tile_fp8, L3 tile_fp4):
//  - gemm_fp8_p: FP8 x FP8 block-scaled GEMM (mma.sync kind::mxf8f6f4.block_scale m16n8k32), a
//    multistage cp.async pipeline into XOR-swizzled shared memory, ldmatrix fragments; epilogues:
//    bf16 out, or SwiGLU (gate <= 10, up within +-10, silu in fp32) + bf16 + act_quant;
//  - gemm16_p: bf16 activations x bf16 weights (gate, fp32 logits) or x FP8 weights widened exactly
//    to bf16 in registers (wo_a, block-diagonal), m16n8k16 bf16 MMA, fp32 accumulation;
//  - moe_prefill: the routed experts as a grouped GEMM. Rows are bucketed by expert (count, scan,
//    scatter), 64-row tiles of one expert, experts by descending count. Up: gathered e4m3 rows x
//    MXFP4 w1/w3 streamed from global, SwiGLU, routing weight, bf16, act_quant fused. Down: x w2,
//    each expert's output rounded to bf16. A combine sums each row's experts in ascending id order
//    in fp32 and adds the shared expert (dense FP8 GEMMs) last, as the reference does. The routed
//    scales from their 1-bit code when the weights carry it (dsk.h, ScaleCode), as in the decode.
#include <algorithm>

#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/dsk_w36b_dmr.h"
#include "kernels/prefill_attn.h"
#include "kernels/prefill_fp8_ws128.cuh"
#define W38_C32_INCLUDE_MOE_TETRIS
#include "kernels/w38_c32_kernels.cuh"  // W38_3_PREFILL_INCLUDE

#include <cuda.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace dsk {

namespace {

constexpr int kDimP = 5120, kInterP = 576;
constexpr int kKB1P = kDimP / 32, kKB2P = kInterP / 32;  // 160, 18 scale blocks per row
constexpr int kP1P = kDimP / 64, kP2P = kInterP / 64;    // 80, 9 steps of 64
constexpr size_t kW13P = (size_t)kInterP * kDimP / 2, kS13P = (size_t)kInterP * kKB1P;
constexpr size_t kW2P = (size_t)kDimP * kInterP / 2, kS2P = (size_t)kDimP * kKB2P;
constexpr int kTileRows = 64;  // rows (token, expert pairs) per grouped-GEMM tile
// the experts' scale code (scale_code): 16-row tiles a matrix, words of a tile's code block
constexpr int kT13P = kInterP / 16, kT2P = kDimP / 16, kB13P = code_block_words(kP1P), kB2P = code_block_words(kP2P);

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// 16 / 8 bytes global -> shared, zero-filled when !pred (the source is then not read).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 8 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Fetch the 128-byte line holding p into L2 (no registers held).
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// L2 eviction priority per access (MoE): 0 normal (the default), 1 evict_first for weights that
// stream once, 2 evict_last for data that later CTAs of the same launch read again.
__device__ __forceinline__ uint64_t l2_policy(int pri) {
  uint64_t p;
  if (pri == 1)
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else if (pri == 2)
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  else
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
// With H the access carries the policy; without, it is the plain instruction (no cache-hint operand).
template <bool H>
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 16 : 0), "l"(pol)
                 : "memory");
  else
    cp_async16(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 8 : 0), "l"(pol)
                 : "memory");
  else
    cp_async8(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 4 : 0), "l"(pol)
                 : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 4 : 0) : "memory");
}
template <bool H>
__device__ __forceinline__ uint4 ldg128(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream128(p);
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ uint32_t ldg32(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream32(p);
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  return r;
}
// ldg32 of a when flags & mask, else of b (common.cuh's ldg_stream32_sel), with the policy.
template <bool H>
__device__ __forceinline__ uint32_t ldg32_sel(uint32_t flags, uint32_t mask, const void* a, const void* b, uint64_t pol) {
  if constexpr (!H) return ldg_stream32_sel(flags, mask, a, b);
  uint32_t r;
  asm volatile(
      "{\n .reg .pred q;\n .reg .b32 m;\n and.b32 m, %1, %2;\n setp.ne.b32 q, m, 0;\n mov.u32 %0, 0;\n"
      " @q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%3], %5;\n"
      " @!q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%4], %5;\n}"
      : "=r"(r)
      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));
  return r;
}
// Wave 2D (DSGB10_MOE_COMPACT_EXC=1): when compact==false, identical to ldg32_sel<H>; when compact==true,
// reads code_ptr (96.96% coded fast path) and follows its 32-bit byte offset into exc_base_g on flagged exceptions.
template <bool H>
__device__ __forceinline__ uint32_t ldg32_cs_scale(uint32_t flags, uint32_t mask, const void* raw_ptr,
                                                   const uint32_t* code_ptr, const uint8_t* exc_base_g,
                                                   bool compact, uint64_t pol) {
  if (!compact) return ldg32_sel<H>(flags, mask, raw_ptr, code_ptr, pol);
  uint32_t v = ldg32<H>(code_ptr, pol);
  if (flags & mask) v = ldg32<H>(exc_base_g + (size_t)v, pol);
  return v;
}
// Wave 2E (mega16e): compile-time Compact specialization -> zero dead raw_ptr registers, zero branch spills.
template <bool H, bool Compact>
__device__ __forceinline__ uint32_t ldg32_cs_scale_t(uint32_t flags, uint32_t mask, const void* raw_ptr,
                                                     const uint32_t* code_ptr, const uint8_t* exc_base_g,
                                                     uint64_t pol) {
  if constexpr (!Compact) {
    return ldg32_sel<H>(flags, mask, raw_ptr, code_ptr, pol);
  } else {
    uint32_t v = ldg32<H>(code_ptr, pol);
    if (flags & mask) v = ldg32<H>(exc_base_g + (size_t)v, pol);
    return v;
  }
}
template <bool H>
__device__ __forceinline__ void stg128(void* p, uint4 v, uint64_t pol) {
  if constexpr (H)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
                 "r"(v.w), "l"(pol)
                 : "memory");
  else
    *reinterpret_cast<uint4*>(p) = v;
}
template <bool H>
__device__ __forceinline__ void stg_f8(float* p, const float (&s)[8], uint64_t pol) {
  stg128<H>(p, make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3])),
            pol);
  stg128<H>(p + 4,
            make_uint4(__float_as_uint(s[4]), __float_as_uint(s[5]), __float_as_uint(s[6]), __float_as_uint(s[7])), pol);
}

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }

// 8 e4m3 bytes (k = 0..7) times 2^(s-127) -> 4 bf16x2 words (k pairs 01, 23, 45, 67), exact for s <= 134.
__device__ __forceinline__ void widen8(uint2 u, uint32_t s, uint32_t (&o)[4]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 120u) << 7)));
  const uint32_t v[2] = {u.x, u.y};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    uint32_t lo = __byte_perm(v[j], 0, 0x4140), hi = __byte_perm(v[j], 0, 0x4342);
    lo = ((lo << 8) & 0x80008000u) | ((lo << 4) & 0x07F007F0u);
    hi = ((hi << 8) & 0x80008000u) | ((hi << 4) & 0x07F007F0u);
    __nv_bfloat162 a = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
    __nv_bfloat162 b = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
    o[2 * j] = *reinterpret_cast<uint32_t*>(&a);
    o[2 * j + 1] = *reinterpret_cast<uint32_t*>(&b);
  }
}

// The reference's SwiGLU on bf16 gate/up values: up clamped to +-10, gate to <= 10, silu in fp32.
__device__ __forceinline__ float swiglu(float gt, float up) {
  up = fminf(fmaxf(up, -10.f), 10.f);
  gt = fminf(gt, 10.f);
  return gt / (1.0f + expf(-gt)) * up;
}

// act_quant of 8 consecutive values per lane, 4 lanes per 32-block (lanes 4j..4j+3, all 32 lanes of
// the warp present): the e4m3 bytes, and the block's ue8m0 byte in e.
__device__ __forceinline__ uint2 quant8(const float (&v)[8], uint32_t& e) {
  float m = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                  fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  e = act_scale_byte(m);
  const float inv = __uint_as_float((254u - e) << 23);
  return make_uint2(e4m3x4_hw(v[0], v[1], v[2], v[3], inv), e4m3x4_hw(v[4], v[5], v[6], v[7], inv));
}

__device__ __forceinline__ void bf16x8(const uint4& u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) v[2 * j] = bf16_lo(w[j]), v[2 * j + 1] = bf16_hi(w[j]);
}

template <class K>
void set_smem(K kernel, size_t bytes) {
  if (bytes > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

// =============================================================================================
// FP8 x FP8 GEMM. CTA tile BM x BN, K in stages of 64 (one L1 block). Shared memory per stage: A
// [BM][64] and B [BN][64], 16-byte chunk c of row r stored at chunk c ^ ((r >> 1) & 3), which keeps
// both the cp.async writes and the ldmatrix reads free of bank conflicts.
enum { kEpiBf16 = 0, kEpiSwiglu = 1, kEpiActQuant = 2, kEpiActQuantFp4 = 3, kEpiQPackFp8 = 4 };

struct GemmArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][K], ue8m0 [M][K/32]
  int M, K;
  int nseg;
  Fp8Seg seg[kMaxSegs];     // SwiGLU: seg[0] = w1, seg[1] = w3
  int tile0[kMaxSegs + 1];  // first n-tile of each segment
  uint8_t *hq, *hs;         // SwiGLU out: e4m3 [M][n_inter], ue8m0 [M][n_inter / 32]
  int n_inter;
  int ldx = 0;              // row stride of xq (0 -> K); >K for block-diagonal wo_a
  int group_rows = 0;       // block-diagonal output rows per group (0 -> single group)
  bool swap_xy = false;     // true: m-tiles along x, n-tiles along y (keeps W + A in L2 when N > M)
};

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
__device__ __forceinline__ void gemm_fp8_impl(GemmArgs a, const int* q_pos = nullptr,
                                              const float2* q_table = nullptr) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && ACH * NTH == BM * 4 && BCH * NTH == BN * 4, "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;
  // Wave 13 L2 swizzle:
  // - When group_rows > 0: sweep (grp outer, m_tile middle, nt_in_g inner) so all N-tiles of a group
  //   share the exact same 1 MB M-slice of xq_grp simultaneously in L2 while keeping W_grp (4 MB) L2-hot!
  // - Otherwise: swap_xy sweeps M-tiles first for large W (N > M).
  int m0, nt;
  if (a.group_rows > 0 && a.group_rows >= BN) {
    const int n_per_g = a.group_rows / BN;
    const int mtiles = (M + BM - 1) / BM;
    const int id = (int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x;
    const int g_tiles = mtiles * n_per_g;
    const int g_id = id / g_tiles;
    const int rem = id - g_id * g_tiles;
    const int m_t = rem / n_per_g;
    const int n_t = rem - m_t * n_per_g;
    m0 = m_t * BM;
    nt = g_id * n_per_g + n_t;
  } else {
    m0 = (a.swap_xy ? blockIdx.x : blockIdx.y) * BM;
    nt = a.swap_xy ? blockIdx.y : blockIdx.x;
  }
  static_assert(kMaxSegs == 4, "k_gemm_fp8 constant-index segment selection assumes kMaxSegs == 4");
  int si = 0, t0 = a.tile0[0];
  if constexpr (EPI == kEpiBf16) {
    if (a.nseg > 1 && nt >= a.tile0[1]) si = 1, t0 = a.tile0[1];
    if (a.nseg > 2 && nt >= a.tile0[2]) si = 2, t0 = a.tile0[2];
    if (a.nseg > 3 && nt >= a.tile0[3]) si = 3, t0 = a.tile0[3];
  }
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - t0) * BN;
  // Value-copy active segment from constant memory (avoids taking &a.seg[si] which spills 216B GemmArgs to stack).
  const Fp8Seg sg_cur = (EPI == kEpiBf16)
                            ? (si == 0 ? a.seg[0] : si == 1 ? a.seg[1] : si == 2 ? a.seg[2] : a.seg[3])
                            : a.seg[0];

  const int ldx = a.ldx ? a.ldx : K;
  const int grp = (a.group_rows > 0) ? (n_base / a.group_rows) : 0;
  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = a.xq + (size_t)(aok[j] ? row : 0) * ldx + (size_t)grp * K + 16 * c;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3;
    const bool hi_half = (EPI == kEpiSwiglu) && (r >= BN / 2);
    const uint8_t* Wp = (EPI == kEpiSwiglu) ? (hi_half ? a.seg[1].W : a.seg[0].W) : sg_cur.W;
    const int n = n_base + (hi_half ? r - BN / 2 : r);
    bsrc[j] = Wp + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  // scale bytes of both 32-blocks of a stage in one 16-bit load (KB is even), a stage ahead
  const uint16_t* sfa_p[MI];
  const int lds = ldx / 32;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)row * lds + (size_t)grp * KB);
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const int rr = wn * WN + ni * 8;
    const bool hi_half = (EPI == kEpiSwiglu) && (rr >= BN / 2);
    const uint8_t* Sp = (EPI == kEpiSwiglu) ? (hi_half ? a.seg[1].S : a.seg[0].S) : sg_cur.S;
    const int n = n_base + (hi_half ? rr - BN / 2 : rr);
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(Sp + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NI];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_n[ni] = __ldg(sfb_p[ni] + kt);
  };
  const uint32_t s_base = smem_addr(smem);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 64, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    cp_async_commit();
  }
  load_sf(0);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa[2][MI], sfb[2][NI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa[0][mi] = sfa_n[mi], sfa[1][mi] = sfa_n[mi] >> 8;
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb[0][ni] = sfb_n[ni], sfb[1][ni] = sfb_n[ni] >> 8;
    if (kt + 1 < KT) load_sf(kt + 1);
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      cp_async_commit();
    }
    const uint32_t sa0 = s_base + (kt % STAGES) * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
              bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1], sfa[kb][mi],
                        sfb[kb][ni]);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  // bf16 C tile through shared memory: coalesced stores, and the SwiGLU pairs gate with up
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = sg_cur;
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(sg.y + (size_t)row * (sg.ld ? sg.ld : sg.N) + n_base + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  } else if constexpr (EPI == kEpiActQuant) {
    constexpr int NB = BN / 32;
    static_assert((BM * NB) % (NTH / 4) == 0, "act_quant epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  } else if constexpr (EPI == kEpiActQuantFp4) {
    constexpr int NB = BN / 32;
    static_assert((BM * NB) % (NTH / 4) == 0, "act_quant_fp4 epilogue passes");
    const int sub = lane & 3;
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * sub;
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                         fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t ex = act_scale_byte_fp4(amax);
      const float inv = __uint_as_float((254u - ex) << 23);
      const uint32_t b0 = e2m1x2_pack(v[0] * inv, v[1] * inv);
      const uint32_t b1 = e2m1x2_pack(v[2] * inv, v[3] * inv);
      const uint32_t b2 = e2m1x2_pack(v[4] * inv, v[5] * inv);
      const uint32_t b3 = e2m1x2_pack(v[6] * inv, v[7] * inv);
      if (row < M) {
        *reinterpret_cast<uint32_t*>(a.hq + (size_t)row * (a.n_inter / 2) + (n_base / 2) + 16 * jb + 4 * sub) =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (sub == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)ex;
      }
    }
  } else if constexpr (EPI == kEpiQPackFp8) {
    constexpr int NB = BN / 32;
    static_assert(BN == 128 && (BM * NB) % (NTH / 4) == 0, "qpack fp8 epilogue passes");
    const int head_global = n_base >> 9;
    const int hg = head_global >> 4, h = head_global & 15;
    const int d_tile = n_base & 511;
    const bool is_rope_tile = (d_tile == 384);
    const bool write_fp4 = (a.n_inter != 0);
    const int t4 = lane & 3;
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + (tid >> 2), r = u / NB, jb = u % NB, row = m0 + r;
      const int c = 32 * jb + 8 * t4;
      const bool valid = (row < M);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      if (is_rope_tile && jb >= 2 && valid) {
        const int p = __ldg(q_pos + row);
        const float2* tb = q_table + (size_t)p * 32;
        const int pair0 = ((jb - 2) << 4) + (t4 << 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = __ldg(tb + pair0 + j);
          const float rx = __fmaf_rn(v[2 * j], cs.x, -__fmul_rn(v[2 * j + 1], cs.y));
          const float ry = __fmaf_rn(v[2 * j + 1], cs.x, __fmul_rn(v[2 * j], cs.y));
          v[2 * j] = rx;
          v[2 * j + 1] = ry;
        }
      }
      const float mx8 = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                              fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
      const float mx16 = fmaxf(mx8, __shfl_xor_sync(0xffffffffu, mx8, 1));
      const float mx32 = fmaxf(mx16, __shfl_xor_sync(0xffffffffu, mx16, 2));
      const uint32_t sb8 = act_scale_byte(mx32);
      const float inv8 = __uint_as_float((254u - sb8) << 23);
      const uint2 q8 = make_uint2(e4m3x4_hw(v[0], v[1], v[2], v[3], inv8),
                                  e4m3x4_hw(v[4], v[5], v[6], v[7], inv8));
      if (valid) {
        uint8_t* hg_dst = a.hq + ((size_t)row * 4 + hg) * 13056u;
        *reinterpret_cast<uint2*>(hg_dst + h * 512 + d_tile + 32 * jb + 8 * t4) = q8;
        if (t4 == 0) hg_dst[8192 + h * 16 + (d_tile >> 5) + jb] = (uint8_t)sb8;
      }
      if (write_fp4) {
        const float s_arg = mx16 * (1.f / 6.f);
        uint32_t sc16 = 0;
        asm("{.reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %2; cvt.u32.u16 %0, q;}"
            : "=r"(sc16) : "f"(s_arg), "f"(s_arg));
        float sf;
        asm("{.reg .b16 lo; .reg .b32 h2; .reg .b16 h0, h1; "
            "cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 h2, lo; "
            "mov.b32 {h0, h1}, h2; cvt.f32.f16 %0, h0;}"
            : "=f"(sf) : "r"(sc16));
        float inv4 = 0.f;
        if (sf > 0.f) {
          float rc;
          asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(sf));
          inv4 = rc * (2.0f - sf * rc);
        }
        const uint32_t b0 = e2m1x2_pack(v[0] * inv4, v[1] * inv4);
        const uint32_t b1 = e2m1x2_pack(v[2] * inv4, v[3] * inv4);
        const uint32_t b2 = e2m1x2_pack(v[4] * inv4, v[5] * inv4);
        const uint32_t b3 = e2m1x2_pack(v[6] * inv4, v[7] * inv4);
        if (valid) {
          uint8_t* hg_dst = a.hq + ((size_t)row * 4 + hg) * 13056u;
          *reinterpret_cast<uint32_t*>(hg_dst + 8448 + h * 256 + (d_tile >> 1) + 16 * jb + 4 * t4) =
              b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
          if ((t4 & 1) == 0)
            hg_dst[12544 + h * 32 + (d_tile >> 4) + 2 * jb + (t4 >> 1)] = (uint8_t)(sc16 & 0xffu);
        }
      }
    }
  } else {
    constexpr int NB = BN / 64;  // 32-wide blocks of h per row; 8 blocks per warp and pass
    static_assert((BM * NB) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_fp8(GemmArgs a) {
  gemm_fp8_impl<BM, BN, WM, WN, STAGES, EPI>(a);
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_fp8_qpack(
    GemmArgs a, const int* q_pos, const float2* q_table) {
  gemm_fp8_impl<BM, BN, WM, WN, STAGES, EPI>(a, q_pos, q_table);
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_fp8_skip(GemmArgs a, const int* skip_pos, int skip_lim) {
  if (skip_pos && skip_lim > 0) {
    int mp = 0;
    for (int r = 0; r < a.M; ++r) mp = max(mp, skip_pos[r]);
    if (mp + 1 <= skip_lim) { pdl_launch_dependents(); pdl_wait(); return; }
  }
  gemm_fp8_impl<BM, BN, WM, WN, STAGES, EPI>(a);
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
void launch_gemm_fp8(const GemmArgs& a_in, int ntiles, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, smem), attr = true;
  GemmArgs a = a_in;
  const int mtiles = (a.M + BM - 1) / BM;
  // When weight matrix exceeds half of L2 (e.g. DP wq_b 42 MB, wo_b 42 MB) and N > M, sweep M-tiles
  // first so each N-tile's weights are read from DRAM once across all M rows instead of M/BM times.
  const size_t w_bytes = (size_t)ntiles * BN * a.K;
  a.swap_xy = (EPI == kEpiBf16 || EPI == kEpiActQuant || EPI == kEpiActQuantFp4) && (w_bytes > (12ull << 20)) && (ntiles * BN > a.M);
  const dim3 grid = a.swap_xy ? dim3(mtiles, ntiles) : dim3(ntiles, mtiles);
  launch_pdl(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, grid, dim3(NTH), smem, st, true, a);
}

// =============================================================================================
// bf16 GEMM: A bf16 [M][lda] (block-diagonal: the CTA's rows' group selects a K-wide slice), B bf16
// (L2 layout) or FP8 widened to bf16 (L1 layout, [N/32][K/32] scales). Stages of 64 k. Each lane
// owns k = 8t..8t+7 of every 32 (lds.128 of A, of bf16 B, lds.64 of FP8 B); the k order inside the
// two MMAs that cover them is permuted alike for A and B.
struct G16Args {
  const __nv_bfloat16* x;
  int lda, M, K;  // K: per group
  const uint8_t *W, *S;
  int N, group_rows;
  float* yf;          // fp32 out [M][N], or
  __nv_bfloat16* yb;  // bf16 out [M][N] and/or
  uint8_t *q, *qs;    // act_quant(bf16 out)
  // gemm_bf16_rows_p: row-major bf16 weights, rows n < N0 of W (row stride ldw elements) into yf [M][N0],
  // the rest from W1 into yf1 [M][N - N0]; rnd rounds the fp32 outputs to bf16 values
  int ldw = 0, N0 = 0;
  const uint8_t* W1 = nullptr;
  float* yf1 = nullptr;
  bool rnd = false;
  bool swap_xy = false;
};

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm16(G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int RB = WIDEN ? 64 : 128;  // B bytes per row and stage
  constexpr bool PART = !WIDEN;
  constexpr int SA = BM * 128, SB = BN * RB, STG = SA + SB;
  constexpr int ACH = BM * 8 / NTH, BCH = BN * (RB / 16) / NTH;
  static_assert(ACH * NTH == BM * 8 && BCH * NTH == BN * (RB / 16), "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64;
  const int m0 = (a.swap_xy ? blockIdx.x : blockIdx.y) * BM;
  const int n0 = (a.swap_xy ? blockIdx.y : blockIdx.x) * BN;
  const int xoff = (n0 / a.group_rows) * K;

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 3, c = i & 7, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = reinterpret_cast<const uint8_t*>(a.x + (size_t)(aok[j] ? row : 0) * a.lda + xoff + 8 * c);
    adst[j] = r * 128 + 16 * (c ^ ((r & 1) << 2));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH;
    if constexpr (WIDEN) {
      const int r = i >> 2, c = i & 3, n = n0 + r;
      bsrc[j] = a.W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
      bdst[j] = SA + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1);
    } else {
      const int r = i >> 3, c = i & 7, n = n0 + r;
      if (a.ldw)  // row-major: the stage's 128 bytes of row n are contiguous
        bsrc[j] = (n0 < a.N0 ? a.W + (size_t)n * a.ldw * 2 : a.W1 + (size_t)(n - a.N0) * a.ldw * 2) + 16 * c;
      else
        bsrc[j] = a.W + (size_t)(n >> 3) * (2 * KT) * 512 + (n & 7) * 64 + (c >> 2) * 512 + 16 * (c & 3);
      bdst[j] = SA + r * 128 + 16 * (c ^ ((r & 1) << 2));
    }
  }
  const uint8_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sfb_p[ni] = WIDEN ? a.S + (size_t)((n0 + wn * WN + ni * 8) >> 5) * (K / 32) : nullptr;
  uint32_t sb_n[NI];  // both scale bytes of the next stage (K / 32 is even)
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sb_n[ni] = WIDEN ? __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni])) : 0;
  const uint32_t s_base = smem_addr(smem);
  const size_t bstep = WIDEN ? 512 : a.ldw ? 128 : 1024;  // B bytes per stage along a row's source
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 128, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * bstep, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    cp_async_commit();
  }
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      cp_async_commit();
    }
    uint32_t sb[2][NI];
    if constexpr (WIDEN) {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sb[0][ni] = sb_n[ni] & 0xFF, sb[1][ni] = sb_n[ni] >> 8;
      if (kt + 1 < KT)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]) + kt + 1);
    }
    const uint8_t* sa0 = smem + (kt % STAGES) * STG;
    const uint8_t* sb0 = sa0 + SA;
    // fp32 outputs (the gate's logits): a stage's 4 MMAs per output sum into a fresh accumulator
    // that is then added with an fp32 add. One chain of tensor-core accumulations over K = 5120
    // loses ~1e-5 relative (torch: ~2e-7); per-stage partials keep it at fp32 rounding level.
    // bf16 outputs (wo_a) do not need it.
    float part[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint4 xa[MI], xb[MI];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + g;
        const int off = 16 * ((4 * q + t) ^ ((r & 1) << 2));
        xa[mi] = *reinterpret_cast<const uint4*>(sa0 + r * 128 + off);
        xb[mi] = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + off);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = wn * WN + ni * 8 + g;
        uint32_t w[4];
        if constexpr (WIDEN) {
          const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 32 * (q ^ ((r >> 1) & 1)) + 8 * t);
          widen8(u, sb[q][ni], w);
        } else {
          const uint4 v = *reinterpret_cast<const uint4*>(sb0 + r * 128 + 16 * ((4 * q + t) ^ ((r & 1) << 2)));
          w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          float* d = PART ? part[mi][ni] : acc[mi][ni];
          mma_bf16(d, xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
          mma_bf16(d, xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
        }
      }
    }
    if constexpr (PART)
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[mi][ni][j] += part[mi][ni][j];
  }
  cp_async_wait<0>();

  if (a.yf) {
    float* yf = a.yf;
    int ldy = a.N, cb = 0;
    if (a.ldw) {
      ldy = n0 < a.N0 ? a.N0 : a.N - a.N0;
      if (n0 >= a.N0) yf = a.yf1, cb = a.N0;
    }
    auto out = [&](float v) { return a.rnd ? __bfloat162float(__float2bfloat16_rn(v)) : v; };
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = m0 + wm * WM + mi * 16 + g, c = n0 + wn * WN + ni * 8 + 2 * t - cb;
        if (r < M)
          *reinterpret_cast<float2*>(yf + (size_t)r * ldy + c) = make_float2(out(acc[mi][ni][0]), out(acc[mi][ni][1]));
        if (r + 8 < M)
          *reinterpret_cast<float2*>(yf + (size_t)(r + 8) * ldy + c) =
              make_float2(out(acc[mi][ni][2]), out(acc[mi][ni][3]));
      }
    return;
  }
  __syncthreads();
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if (a.yb)
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(a.yb + (size_t)row * a.N + n0 + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  if constexpr (BN >= 32) if (a.q) {  // act_quant per 32 of the bf16 values, 8 values per lane (launch_gemm16:
                                      // none below 32 columns)
    static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
        if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
void launch_gemm16(const G16Args& a_in, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  if (BN < 32 && a_in.q) die("launch_gemm16: act_quant needs 32 columns a tile (BN=%d)", BN);
  const size_t smem =
      std::max<size_t>((size_t)STAGES * (BM * 128 + BN * (WIDEN ? 64 : 128)), (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, smem), attr = true;
  G16Args a = a_in;
  const int mtiles = (a.M + BM - 1) / BM, ntiles = a.N / BN;
  // For block-diagonal wo_a (group_rows < N) or large W > L2, sweeping M-tiles inner keeps each
  // group's A slice + W slice resident in L2 (21 MB < 24 MB L2) instead of thrashing across groups.
  const size_t w_bytes = (size_t)a.N * a.K * (WIDEN ? 1 : 2);
  a.swap_xy = (w_bytes > (12ull << 20)) && (a.N > a.M);
  const dim3 grid = a.swap_xy ? dim3(mtiles, ntiles) : dim3(ntiles, mtiles);
  launch_pdl(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, grid, dim3(NTH), smem, st, true, a);
}

// Four bf16 partials summed in fp32 in order, rounded once (comm's sum8_bf16 and reduce16).
__global__ void k_sum4_bf16(const uint4* __restrict__ part, size_t slot16, size_t n16, uint4* __restrict__ out) {
  pdl_launch_dependents();
  pdl_wait();
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    float s[8], f[8];
    bf16x8(part[i], s);
#pragma unroll
    for (int k = 1; k < 4; ++k) {
      bf16x8(part[k * slot16 + i], f);
#pragma unroll
      for (int j = 0; j < 8; ++j) s[j] += f[j];
    }
    out[i] = make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]), pack_bf16x2(s[4], s[5]),
                        pack_bf16x2(s[6], s[7]));
  }
}

// =============================================================================================
// Routed experts.
struct MoePArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][5120], ue8m0 [M][160]
  const int* idx;          // [M][6] expert ids
  const float* wts;        // [M][6] routing weights
  int M, E;
  MoeWeights w;
  int *cnt, *off, *cursor, *ntiles;
  int4* tiles;     // per 64-row tile: expert, first bucket position, rows, the expert's picks (k_moe_bucket)
  int* perm_tok;   // [P] token of each bucketed pair
  float* perm_w;   // [P] its routing weight
  int* pos_of;     // [M][6] bucket position of each pick
  uint8_t *hq, *hs;           // [P][576], [P][18]: the re-quantised SwiGLU output
  __nv_bfloat16* dout;        // [P][5120]: each pick's expert output, bf16
  const __nv_bfloat16* shout; // [M][5120]: the shared expert's output, bf16
  float* y;                   // [M][5120]
  int* done;                  // [40][ceil(M / 64)] picks finished per (column block, row group): fused combine
  int cb0, ncb;               // down and combine: column blocks [cb0, cb0 + ncb) of 128
  int l2;  // L2 priorities, bits: 1 up's weights evict_first for experts with one tile, 2 down's
           // likewise (and the combine's single-use traffic evict_first), 4 x (up), h and the fused
           // down's outputs evict_last;
           // 8 alone: the hinted instructions with evict_normal everywhere; 0: no hints at all
  int gcb;  // k_moe_down_g: column blocks per CTA
  int upf;  // k_moe_up_p: weights prefetched into L2 this many chunks past the registers' (0: none)
  int picks = kTopK;
};

constexpr int kColBlocks = kDimP / 128, kGroupRows = 64;

// Where the i-th of nt tiles in descending order runs when k > 0: the order takes one tile from the
// front (the experts with most picks, whose later tiles find the weights in L2 and compute) and then k
// from the back (one-tile experts, which stream their weights), so that DRAM and the tensor cores work
// side by side.
__device__ __forceinline__ int tile_pos(int i, int nt, int k) {
  if (k <= 0) return i;
  const int f = (nt + k) / (k + 1);  // front tiles
  if (i < f) return i * (k + 1);
  const int j = nt - 1 - i;
  return j / k * (k + 1) + 1 + j % k;
}

// One CTA of 1024 threads, E <= 1024: the picks per expert (shared-memory atomics, one per group
// of lanes with the same expert), offsets by expert id, cursors reset, and the tile list: experts by
// descending count, ties by id (the longest-running tiles first), then reordered by tile_pos(ord).
template <int K = kTopK>
__global__ void __launch_bounds__(1024) k_moe_bucket(const int* __restrict__ idx, int P, int E, int* __restrict__ cnt,
                                                     int* __restrict__ off, int* __restrict__ cursor,
                                                     int* __restrict__ ntiles, int4* __restrict__ tiles,
                                                     int* __restrict__ done, int ndone, int ord, int tile_rows) {
  __shared__ int sc[1024], snt[1024], wsum[32], stot;
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
  sc[e] = 0;
  pdl_launch_dependents();
  pdl_wait();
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
  // block-wide exclusive scan of v (the same pattern twice)
  auto scan = [&](int v) {
    int incl = v;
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
    const int ex = incl - v + wsum[warp];
    __syncthreads();
    return ex;
  };
  const int ex = scan(c);
  if (e < E) {
    cnt[e] = c, off[e] = ex, cursor[e] = 0;
    if (e == E - 1) off[E] = ex + c;
  }
  int rank = e;
  if (e < E) {
    rank = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = sc[j];
      rank += cj > c || (cj == c && j < e);
    }
  }
  const int nt = (c + tile_rows - 1) / tile_rows;
  snt[rank] = nt;
  __syncthreads();
  const int mine = snt[e];  // tiles of the expert ranked e
  const int start = scan(mine);
  snt[e] = start;
  if (e == 1023) *ntiles = stot = start + mine;
  __syncthreads();
  if (e < E)
    for (int j = 0; j < nt; ++j)
      tiles[tile_pos(snt[rank] + j, stot, ord)] = make_int4(e, ex + j * tile_rows, min(tile_rows, c - j * tile_rows), c);
}

template <int K = kTopK>
__global__ void k_moe_scatter(const int* __restrict__ idx, const float* __restrict__ wts, int n,
                              const int* __restrict__ off, int* __restrict__ cursor, int* __restrict__ perm_tok,
                              float* __restrict__ perm_w, int* __restrict__ pos_of) {
  pdl_launch_dependents();
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  if (i >= n) return;
  // one atomic per group of lanes with the same expert; a pick's place inside its bucket does not
  // change any result
  const int e = idx[i];
  if (e < 0) {
    pos_of[i] = -1;
    return;
  }
  const unsigned peers = __match_any_sync(__activemask(), e);
  const int leader = __ffs(peers) - 1;
  int pos = 0;
  if (lane == leader) pos = atomicAdd(&cursor[e], __popc(peers));
  pos = off[e] + __shfl_sync(peers, pos, leader) + __popc(peers & ((1u << lane) - 1));
  perm_tok[pos] = i / K;
  perm_w[pos] = wts[i];
  pos_of[i] = pos;
}

// Each row's K bucket positions in ascending expert id (the order the combine sums them in).
template <int K = kTopK>
__global__ void k_moe_sortpos(const int* __restrict__ idx, const int* __restrict__ pos_of, int M,
                              int* __restrict__ pos_srt) {
  pdl_launch_dependents();
  pdl_wait();
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  int ex[K], pos[K];
#pragma unroll
  for (int k = 0; k < K; ++k) ex[k] = idx[m * K + k], pos[k] = pos_of[m * K + k];
#pragma unroll
  for (int i = 1; i < K; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
#pragma unroll
  for (int k = 0; k < K; ++k) pos_srt[m * K + k] = pos[k];
}

// Up: CTA = (64 intermediate rows q, one 64-row tile of an expert), 4 warps; warp w streams w1 and w3
// rows q*64 + 16w .. +15 (L3 layout: each lane loads its own 16 bytes per 64 k) straight from global
// into registers, KU steps ahead, while the tile's gathered activation rows pass through shared
// memory in chunks of 64*KU k (double-buffered cp.async). Activation fragments follow L3's k order.
// CS: w1's and w3's scales from their 1-bit code (a.w.c1, c3): a step's word is its code word or, flagged
// raw, the raw one (the decode's k_moe_up), into the same MMAs in the same order. The tiles' flags are read
// first, in by the time the weights' loads go out (they wait for the tile's token ids).
template <int KU, bool H, bool CS = false, int TR = kTileRows, bool BIG_ONLY = false>
__global__ void __launch_bounds__(128) k_moe_up_p(MoePArgs a) {
  constexpr int KC = 64 * KU, NCH = kDimP / KC, MT = TR / 16;
  static_assert(NCH % 2 == 0, "chunks come in pairs");
  static_assert(32 % KU == 0, "a chunk's flags in one word");
  static_assert(TR % 16 == 0 && TR <= kTileRows && (TR * (KC / 16)) % 128 == 0, "TR tile geometry");
  __shared__ __align__(16) uint8_t sA[2][TR * KC];
  __shared__ __align__(16) uint8_t sS[2][TR * (KC / 32)];
  __shared__ __align__(16) __nv_bfloat16 sH[TR][64 + 8];
  __shared__ int stok[TR];
  __shared__ float srw[TR];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];  // (read beside the count: entries past it are stale, never used)
  if ((int)blockIdx.y >= *a.ntiles) return;
  if constexpr (BIG_ONLY) {
    if (te.z <= 16) return;
  }
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + warp;  // this warp's n16 group of w1 / w3
  const int mt = (rows + 15) / 16;              // m16 tiles with rows
  // CS: the tiles' code blocks (cbo: their word offset) and raw flags: sfl[warp][3 mat + j], steps 32j .. 32j + 31
  // of w1 (mat 0) or w3, read beside the token ids (in shared memory: in registers they spill)
  __shared__ uint32_t sfl[CS ? 4 : 1][8];
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  uint32_t fword = 0;
  if (CS && lane < 6) fword = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);
  // weights evict_first unless another tile of the expert reads them again
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= TR), pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < TR) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if (CS && lane < 6) sfl[CS ? warp : 0][lane] = fword;
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sA[0][0]), sS0 = smem_addr(&sS[0][0]);
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < TR * (KC / 16) / 128; ++j) {
      const int i = tid + 128 * j, r = i / (KC / 16), c16 = i % (KC / 16);
      cp_async16<H>(sA0 + buf * TR * KC + r * KC + 32 * ((c16 >> 1) ^ (r & 3)) + 16 * (c16 & 1),
                 a.xq + (size_t)stok[r] * kDimP + c * KC + 16 * c16, r < rows, pol_x);
    }
    if (tid < TR)
      cp_async8<H>(sS0 + buf * TR * (KC / 32) + tid * (KC / 32),
                   a.xs + (size_t)stok[tid] * kKB1P + c * (KC / 32), tid < rows, pol_x);
    cp_async_commit();
  };
  const uint8_t* w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const bool cmp1 = CS && a.w.c1.compact;
  const bool cmp3 = CS && a.w.c3.compact;
  const uint8_t* s1p = cmp1 ? (a.w.s1 + g * 4) : (a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4);
  const uint8_t* s3p = cmp3 ? (a.w.s3 + g * 4) : (a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4);
  // the L2 prefetch of a chunk: lanes 0-15 the 16 lines of this warp's w1 rows, 16-31 of w3's, lanes 0
  // and 1 the line of s1's and s3's
  const uint8_t* wpf = (lane < 16 ? a.w.w1 : a.w.w3) + (size_t)e * kW13P + (size_t)nq * kP1P * 512 + (lane & 15) * 128;
  const uint8_t* spf = (cmp1 || cmp3) ? nullptr : ((lane & 1 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + (size_t)nq * kP1P * 32);
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  // CS: steps p0 .. p0 + KU - 1's raw flags of w1 (mat 0) or w3
  auto chunk_flags = [&](int p0, int mat) -> uint32_t {
    return (sfl[CS ? warp : 0][3 * mat + (p0 >> 5)] >> (p0 & 31)) & ((1u << KU) - 1u);
  };
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      w[u][0] = ldg128<H>(w1p + (size_t)(p0 + u) * 512, pol_w);
      w[u][1] = ldg128<H>(w3p + (size_t)(p0 + u) * 512, pol_w);
      if constexpr (CS) {
        s[u][0] = ldg32_cs_scale<H>(chunk_flags(p0, 0), 1u << u, cmp1 ? nullptr : (s1p + (size_t)(p0 + u) * 32),
                                    a.w.c1.code + cbo + p0 + u, s1p, cmp1, pol_w);
        s[u][1] = ldg32_cs_scale<H>(chunk_flags(p0, 1), 1u << u, cmp3 ? nullptr : (s3p + (size_t)(p0 + u) * 32),
                                    a.w.c3.code + cbo + p0 + u, s3p, cmp3, pol_w);
      } else {
        s[u][0] = ldg32<H>(s1p + (size_t)(p0 + u) * 32, pol_w);
        s[u][1] = ldg32<H>(s3p + (size_t)(p0 + u) * 32, pol_w);
      }
    }
    if (const int pf = p0 + a.upf * KU; a.upf && pf < kP1P) {
      prefetch_l2(wpf + (size_t)pf * 512);
      if (lane < 2 && spf) prefetch_l2(spf + (size_t)pf * 32);
    }
  };
  float acc[MT][4][4];  // [m16 tile][w1 lo, w1 hi, w3 lo, w3 hi][c]
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf, int p0) {
    const uint8_t* A = &sA[buf][0];
    const uint8_t* S = &sS[buf][0];
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        sw[u][mat] = s[u][mat];
        if constexpr (CS)
          if (!(chunk_flags(p0, mat) >> u & 1u))
            sw[u][mat] = ((s[u][mat] >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * u + blk;  // 32-k block within the chunk
        uint32_t af[MT][4], sfa[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt) break;  // m16 tiles without rows are skipped (uniform per CTA)
          const int r = mi * 16 + g;
          const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = S[(mi * 16 + g + 8 * (lane & 1)) * (KC / 32) + unit];
        }
#pragma unroll
        for (int mat = 0; mat < 2; ++mat)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][mat].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfb = (sw[u][mat] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
  };

  load_a(0, 0);
  load_w(wa, sa, 0);
  for (int c = 0; c < NCH; c += 2) {
    load_a(1, c + 1);
    load_w(wb, sb, (c + 1) * KU);
    cp_async_wait<1>();
    __syncthreads();
    compute(wa, sa, 0, c * KU);
    __syncthreads();
    if (c + 2 < NCH) {
      load_a(0, c + 2);
      load_w(wa, sa, (c + 2) * KU);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    compute(wb, sb, 1, (c + 1) * KU);
    __syncthreads();
  }

  // SwiGLU (gate and up of the same columns sit in this thread), routing weight, bf16 -> sH
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
    if (mi < mt)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = mi * 16 + g + 8 * hr, col = 16 * warp + 8 * h + 2 * t;
        const float rw = srw[r];
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r][col]) = pack_bf16x2(v[0], v[1]);
      }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 4) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r][32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// mega19c (tu95/sparking f831d5a4/edcb9f9f, DSGB10_PF_WIDE16_UP=1, default 0):
// 1-pass persistent 48-CTA x 512-thread (WK=4 x WN=4) FP8xMXFP4 up+SwiGLU for M<=128 (e.g. ced_replay).
// Supports both dense and Wave 2D compact exception scales (scode.compact != 0).
// Note: WK=4 split-K reduction tree differs from sequential k_moe_up_p (0-1 ULP); opt-in only.
template <bool H, bool CS>
__global__ void __launch_bounds__(512, 1) k_moe_up_wide16_512(MoePArgs a) {
  constexpr int WK = 4, WN = 4, KU = 4, kSteps = kP1P / WK;  // 20
  __shared__ int stok[16];
  __shared__ float srw[16];
  __shared__ float red[WK][16][64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kSteps * wi_k, p1 = p0 + kSteps;
  const bool odd = (lane & 1) != 0;
  pdl_launch_dependents();
  pdl_wait();
  const int nt = *a.ntiles;
  const int total = nt * (kInterP / 32);  // 18 tasks/tile

#pragma unroll 1
  for (int task = (int)blockIdx.x; task < total; task += (int)gridDim.x) {
    const int tile = task / (kInterP / 32), jb = task % (kInterP / 32);
    const int4 te = a.tiles[tile];
    if (te.z > 16) continue;
    const int e = te.x, base = te.y, rows = te.z;
    const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= kTileRows);

    if (tid < 16) {
      stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
      srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
    }
    __syncthreads();

    const bool live = g < rows, live2 = (g + 8) < rows, slive = odd ? live2 : live;
    const uint8_t* arow1 = a.xq + (size_t)(live ? stok[g] : 0) * kDimP + 8 * t;
    const uint8_t* arow2 = a.xq + (size_t)(live2 ? stok[g + 8] : 0) * kDimP + 8 * t;
    const uint8_t* srowm = a.xs + (size_t)(slive ? stok[g + 8 * (lane & 1)] : 0) * kKB1P;

    const int nq = 2 * jb + (wi_n & 1);
    const bool is_w3 = wi_n >= 2;
    const uint8_t* wp = (is_w3 ? a.w.w3 : a.w.w1) + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
    const uint8_t* s_base = is_w3 ? a.w.s3 : a.w.s1;
    const ScaleCode& scode = is_w3 ? a.w.c3 : a.w.c1;
    const bool cmp = CS && (scode.compact != 0u);
    const uint8_t* sp = cmp ? (s_base + g * 4) : (s_base + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4);

    uint32_t my_cw = 0u, my_raw = 0u, fl = 0u, b4 = CS ? scode.base4 : 0u;
    if constexpr (CS) {
      const uint32_t* cwp = scode.code + ((size_t)e * kT13P + nq) * kB13P;
      if (lane < kSteps) my_cw = ldg32<H>(cwp + p0 + lane, pol_w);
      else if (lane < kSteps + 3) my_cw = __ldg(cwp + kP1P + (lane - kSteps));
    }

    uint4 ba[KU], bb[KU];
    auto load_w = [&](uint4 (&b)[KU], int p) {
#pragma unroll
      for (int q = 0; q < KU; ++q) b[q] = ldg128<H>(wp + (size_t)(p + q) * 512, pol_w);
    };
    load_w(ba, p0);
    load_w(bb, p0 + KU);

    if constexpr (CS) {
      const int f0 = p0 >> 5;
      const uint32_t fw0 = __shfl_sync(~0u, my_cw, kSteps + f0);
      const uint32_t fw1 = __shfl_sync(~0u, my_cw, kSteps + min(f0 + 1, 2));
      fl = __funnelshift_r(fw0, fw1, p0 & 31) & ((1u << kSteps) - 1u);
      if (!cmp && __builtin_expect(fl != 0u, 0)) {
        uint32_t fm = fl;
        const int rgrp = lane >> 3, rword = lane & 7;
        if (rgrp > 0) fm &= fm - 1u;
        if (rgrp > 1) fm &= fm - 1u;
        if (rgrp > 2) fm &= fm - 1u;
        if (fm) {
          const uint8_t* sr_base = s_base + (size_t)e * kS13P + (size_t)nq * (kP1P * 32);
          my_raw = ldg32<H>(sr_base + (size_t)(p0 + __ffs(fm) - 1) * 32 + rword * 4, pol_w);
        }
      }
    }

    float c[2][4] = {};
    auto comp_w = [&](const uint4 (&b)[KU], int p) {
#pragma unroll
      for (int q = 0; q < KU; ++q) {
        const int sidx = p + q - p0;
        uint32_t sw;
        if constexpr (CS) {
          if (__builtin_expect((fl >> sidx) & 1u, 0)) {
            if (cmp) {
              const uint32_t off_b = __shfl_sync(~0u, my_cw, sidx);
              sw = ldg32<H>(sp + (size_t)off_b, pol_w);
            } else {
              const int r = __popc(fl & ((1u << sidx) - 1u));
              sw = r < 4 ? __shfl_sync(~0u, my_raw, r * 8 + g) : ldg32<H>(sp + (size_t)(p + q) * 32, pol_w);
            }
          } else {
            sw = ((__shfl_sync(~0u, my_cw, sidx) >> g) & 0x01010101u) + b4;
          }
        } else {
          sw = ldg32<H>(sp + (size_t)(p + q) * 32, pol_w);
        }
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const int kb = 2 * (p + q) + blk;
          const uint2 lo = live ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb * 32)) : make_uint2(0, 0);
          const uint2 hi = live2 ? __ldg(reinterpret_cast<const uint2*>(arow2 + kb * 32)) : make_uint2(0, 0);
          const uint32_t sfa = slive ? __ldg(srowm + kb) : 0u;
          const uint32_t af0 = lo.x, af1 = hi.x, af2 = lo.y, af3 = hi.y;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&b[q].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfb = (sw >> (8 * (2 * h + blk))) & 0xFFu;
            mma_e4m3_e2m1(c[h], af0, af1, af2, af3, b0, b1, sfa, sfb);
          }
        }
      }
    };

    for (int p = p0; p < p1; p += 2 * KU) {
      comp_w(ba, p);
      if (p + KU >= p1) break;
      if (p + 2 * KU < p1) load_w(ba, p + 2 * KU);
      comp_w(bb, p + KU);
      if (p + 3 * KU < p1) load_w(bb, p + 3 * KU);
    }

    const int rcol0 = 16 * wi_n + 2 * t;
    if (live) {
      red[wi_k][g][rcol0] = c[0][0];
      red[wi_k][g][rcol0 + 1] = c[0][1];
      red[wi_k][g][rcol0 + 8] = c[1][0];
      red[wi_k][g][rcol0 + 9] = c[1][1];
    }
    if (live2) {
      red[wi_k][g + 8][rcol0] = c[0][2];
      red[wi_k][g + 8][rcol0 + 1] = c[0][3];
      red[wi_k][g + 8][rcol0 + 8] = c[1][2];
      red[wi_k][g + 8][rcol0 + 9] = c[1][3];
    }
    __syncthreads();
    if (warp < rows) {
      const int r = warp;
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < WK; ++k) gs += red[k][r][lane], us += red[k][r][32 + lane];
      const float gt = __bfloat162float(__float2bfloat16_rn(gs));
      const float up = __bfloat162float(__float2bfloat16_rn(us));
      const float h = __bfloat162float(__float2bfloat16_rn(srw[r] * swiglu(gt, up)));
      const uint32_t ex = act_scale_byte(warp_max(fabsf(h)));
      a.hq[(size_t)(base + r) * kInterP + 32 * jb + lane] = (uint8_t)quant_e4m3(h, ex);
      if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + jb] = (uint8_t)ex;
    }
    __syncthreads();
  }
}

// Quantize BF16 [M][K] into lane-matched MXFP4 [M][K/2] + ue8m0 [M][K/32] (for DSGB10_PF_MOE_FP4=1).
__global__ void __launch_bounds__(128) k_quant_mxf4_perm(const __nv_bfloat16* __restrict__ x, int M, int K,
                                                         uint8_t* __restrict__ xq4, uint8_t* __restrict__ xs4) {
  pdl_launch_dependents();
  pdl_wait();
  const int r = blockIdx.x;
  if (r >= M) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nblk = K / 32;
  const __nv_bfloat16* xr = x + (size_t)r * K;
  uint8_t* qr = xq4 + (size_t)r * (K / 2);
  uint8_t* sr = xs4 + (size_t)r * nblk;
  for (int blk = warp; blk < nblk; blk += 4) {
    const float v = __bfloat162float(__ldg(xr + blk * 32 + lane));
    warp_quant_mxf4_perm(v, reinterpret_cast<uint32_t*>(qr + blk * 16), sr + blk);
  }
}

// Blackwell native 488-TFLOPS MXFP4 x MXFP4 up+SwiGLU kernel (DSGB10_PF_MOE_FP4=1).
// Reads lane-matched MXFP4 activations [M][kDimP/2] + scales [M][kKB1P], writes lane-matched MXFP4 hq [P][kInterP/2].
template <int KU, bool H, bool CS = false>
__global__ void __launch_bounds__(128, KU == 1 ? 4 : KU == 2 ? 3 : 2) k_moe_up_p_fp4(MoePArgs a) {
  constexpr int KC = 64 * KU, KCB = KC / 2, NCH = kDimP / KC, BMASK = (KC / 32) - 1;
  static_assert(NCH % 2 == 0, "chunks come in pairs");
  static_assert(32 % KU == 0, "a chunk's flags in one word");
  __shared__ __align__(16) uint8_t sA[2][kTileRows * KCB];
  __shared__ __align__(16) uint8_t sS[2][kTileRows * (KC / 32)];
  __shared__ __align__(16) __nv_bfloat16 sH[kTileRows][64 + 8];
  __shared__ int stok[kTileRows];
  __shared__ float srw[kTileRows];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + warp;
  const int mt = (rows + 15) / 16;
  __shared__ uint32_t sfl[CS ? 4 : 1][8];
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  uint32_t fword = 0;
  if (CS && lane < 6) fword = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= kTileRows), pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < kTileRows) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if (CS && lane < 6) sfl[CS ? warp : 0][lane] = fword;
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sA[0][0]), sS0 = smem_addr(&sS[0][0]);
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < kTileRows * (KC / 32) / 128; ++j) {
      const int i = tid + 128 * j, r = i / (KC / 32), blk = i % (KC / 32);
      cp_async16<H>(sA0 + buf * kTileRows * KCB + r * KCB + 16 * (blk ^ (r & BMASK)),
                    a.xq + (size_t)stok[r] * (kDimP / 2) + c * KCB + 16 * blk, r < rows, pol_x);
    }
    if constexpr (KU == 4) {
      if (tid < kTileRows)
        cp_async8<H>(sS0 + buf * kTileRows * 8 + tid * 8,
                     a.xs + (size_t)stok[tid] * kKB1P + c * 8, tid < rows, pol_x);
    } else if constexpr (KU == 2) {
      if (tid < kTileRows)
        cp_async4<H>(sS0 + buf * kTileRows * 4 + tid * 4,
                     a.xs + (size_t)stok[tid] * kKB1P + c * 4, tid < rows, pol_x);
    } else {
      if (tid < kTileRows)
        *reinterpret_cast<uint16_t*>(&sS[buf][tid * 2]) =
            tid < rows ? *reinterpret_cast<const uint16_t*>(a.xs + (size_t)stok[tid] * kKB1P + c * 2) : 0x7F7Fu;
    }
    cp_async_commit();
  };
  const uint8_t* w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const bool cmp1 = CS && a.w.c1.compact;
  const bool cmp3 = CS && a.w.c3.compact;
  const uint8_t* s1p = cmp1 ? (a.w.s1 + g * 4) : (a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4);
  const uint8_t* s3p = cmp3 ? (a.w.s3 + g * 4) : (a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4);
  const uint8_t* wpf = (lane < 16 ? a.w.w1 : a.w.w3) + (size_t)e * kW13P + (size_t)nq * kP1P * 512 + (lane & 15) * 128;
  const uint8_t* spf = (cmp1 || cmp3) ? nullptr : ((lane & 1 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + (size_t)nq * kP1P * 32);
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto chunk_flags = [&](int p0, int mat) -> uint32_t {
    return (sfl[CS ? warp : 0][3 * mat + (p0 >> 5)] >> (p0 & 31)) & ((1u << KU) - 1u);
  };
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      w[u][0] = ldg128<H>(w1p + (size_t)(p0 + u) * 512, pol_w);
      w[u][1] = ldg128<H>(w3p + (size_t)(p0 + u) * 512, pol_w);
      if constexpr (CS) {
        s[u][0] = ldg32_cs_scale<H>(chunk_flags(p0, 0), 1u << u, cmp1 ? nullptr : (s1p + (size_t)(p0 + u) * 32),
                                    a.w.c1.code + cbo + p0 + u, s1p, cmp1, pol_w);
        s[u][1] = ldg32_cs_scale<H>(chunk_flags(p0, 1), 1u << u, cmp3 ? nullptr : (s3p + (size_t)(p0 + u) * 32),
                                    a.w.c3.code + cbo + p0 + u, s3p, cmp3, pol_w);
      } else {
        s[u][0] = ldg32<H>(s1p + (size_t)(p0 + u) * 32, pol_w);
        s[u][1] = ldg32<H>(s3p + (size_t)(p0 + u) * 32, pol_w);
      }
    }
    if (const int pf = p0 + a.upf * KU; a.upf && pf < kP1P) {
      prefetch_l2(wpf + (size_t)pf * 512);
      if (lane < 2 && spf) prefetch_l2(spf + (size_t)pf * 32);
    }
  };
  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  // Wave 23b (0-ULP): stream sA/sS per-mi (5 regs instead of 20) & decode sw per-u -> STACK:0 at 168 regs!
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf, int p0) {
    const uint8_t* A = &sA[buf][0];
    const uint8_t* S = &sS[buf][0];
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      const int b0 = 2 * u, b1 = 2 * u + 1;
      uint32_t sw0 = s[u][0], sw1 = s[u][1];
      if constexpr (CS) {
        if (!(chunk_flags(p0, 0) >> u & 1u)) sw0 = ((sw0 >> g) & 0x01010101u) + a.w.c1.base4;
        if (!(chunk_flags(p0, 1) >> u & 1u)) sw1 = ((sw1 >> g) & 0x01010101u) + a.w.c3.base4;
      }
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const int swz0 = 16 * (b0 ^ (r0 & BMASK)) + 4 * t;
        const int swz1 = 16 * (b1 ^ (r0 & BMASK)) + 4 * t;
        const uint32_t af0 = *reinterpret_cast<const uint32_t*>(A + r0 * KCB + swz0);
        const uint32_t af1 = *reinterpret_cast<const uint32_t*>(A + r1 * KCB + swz0);
        const uint32_t af2 = *reinterpret_cast<const uint32_t*>(A + r0 * KCB + swz1);
        const uint32_t af3 = *reinterpret_cast<const uint32_t*>(A + r1 * KCB + swz1);
        const int ar = r0 + 8 * (lane & 1);
        const uint32_t sfa = *reinterpret_cast<const uint16_t*>(S + ar * (KC / 32) + b0);
        mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w[u][0].x, w[u][0].y, sfa, sw0 & 0xFFFFu);
        mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w[u][0].z, w[u][0].w, sfa, sw0 >> 16);
        mma_mxf4_k64(acc[mi][2], af0, af1, af2, af3, w[u][1].x, w[u][1].y, sfa, sw1 & 0xFFFFu);
        mma_mxf4_k64(acc[mi][3], af0, af1, af2, af3, w[u][1].z, w[u][1].w, sfa, sw1 >> 16);
      }
    }
  };

  load_a(0, 0);
  load_w(wa, sa, 0);
  for (int c = 0; c < NCH; c += 2) {
    load_a(1, c + 1);
    load_w(wb, sb, (c + 1) * KU);
    cp_async_wait<1>();
    __syncthreads();
    compute(wa, sa, 0, c * KU);
    __syncthreads();
    if (c + 2 < NCH) {
      load_a(0, c + 2);
      load_w(wa, sa, (c + 2) * KU);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    compute(wb, sb, 1, (c + 1) * KU);
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    if (mi < mt)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = mi * 16 + g + 8 * hr, col = 16 * warp + 8 * h + 2 * t;
        const float rw = srw[r];
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r][col]) = pack_bf16x2(v[0], v[1]);
      }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 4) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r][32 * jb + lane]);
    warp_quant_mxf4_perm(v, reinterpret_cast<uint32_t*>(a.hq + (size_t)(base + r) * (kInterP / 2) + q * 32 + 16 * jb),
                         a.hs + (size_t)(base + r) * kKB2P + q * 2 + jb);
  }
}


// The fused combine for one (column block, row group) whose picks are all done: per row, the outputs
// summed in ascending expert id in fp32, then the shared expert; 16 threads per row, 8 columns each.
// The dout lines are dead afterwards and leave L2 without a write-back.
template <int K, bool H, bool Y_BF16 = false>
__device__ void combine_picks(const MoePArgs& a, int cb, int grp) {
  const int sub = threadIdx.x & 15, c0 = cb * 128 + 8 * sub;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  const int m_end = min(a.M, (grp + 1) * kGroupRows);
  for (int m0 = grp * kGroupRows; m0 < m_end; m0 += 8) {
    const int m = m0 + (threadIdx.x >> 4);
    const bool ok = m < m_end;
    int ex[K], pos[K];
    if (ok) {
#pragma unroll
      for (int k = 0; k < K; ++k) ex[k] = a.idx[m * K + k], pos[k] = a.pos_of[m * K + k];
#pragma unroll
      for (int i = 1; i < K; ++i)
#pragma unroll
        for (int j = i; j > 0; --j)
          if (ex[j] < ex[j - 1]) {
            const int te = ex[j], tp = pos[j];
            ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
          }
      float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < K; ++k) {
        if (pos[k] < 0) continue;
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(a.dout + (size_t)pos[k] * kDimP + c0));
        const uint32_t* vv = &v.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      }
      const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + c0, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      if constexpr (Y_BF16)
        stg128<H>(reinterpret_cast<__nv_bfloat16*>(a.y) + (size_t)m * kDimP + c0,
                  make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]), pack_bf16x2(s[4], s[5]),
                             pack_bf16x2(s[6], s[7])),
                  pol_s);
      else
        stg_f8<H>(a.y + (size_t)m * kDimP + c0, s, pol_s);
    }
    __syncwarp();
    if (ok && (sub & 7) == 0)
#pragma unroll
      for (int k = 0; k < K; ++k)
        if (pos[k] >= 0)
          asm volatile("discard.global.L2 [%0], 128;" ::"l"(a.dout + (size_t)pos[k] * kDimP + c0) : "memory");
  }
}

template <bool H, bool Y_BF16 = false>
__device__ void combine_group(const MoePArgs& a, int cb, int grp) {
  if (a.picks == 3) combine_picks<3, H, Y_BF16>(a, cb, grp);
  else combine_picks<6, H, Y_BF16>(a, cb, grp);
}

// Down: CTA = (128 output columns, one 64-row tile of an expert), 4 warps of 2 n16 groups each; the
// tile's h rows (all of K = 576) sit in shared memory, w2 streams from global into registers.
// FUSED: column-block-major order (one column block of all picks' outputs, P x 256 B, stays in L2),
// and each CTA counts its rows into their (column block, 64-row group); the CTA that completes a
// group runs its combine. Otherwise k_moe_combine runs afterwards over outputs that went to DRAM.
// CS: w2's scales from their 1-bit code (a.w.c2), as in k_moe_up_p; the flags read before the h rows.
template <bool FUSED, bool H, bool CS = false, int TR = kTileRows, bool Y_BF16 = false>
__global__ void __launch_bounds__(128) k_moe_down_p(MoePArgs a) {
  constexpr int KU = 3, LDA = kInterP, MT = TR / 16;  // 9 steps in 3 batches
  static_assert(TR % 16 == 0 && TR <= kTileRows, "TR tile geometry");
  __shared__ __align__(16) uint8_t sA[TR * LDA];  // also the bf16 output staging
  __shared__ uint8_t sS[TR * kKB2P];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int ng = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x);  // output columns ng*128 .. +127
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;  // m16 tiles with rows
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= TR), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const int nq0 = ng * 8 + 2 * warp;
  const uint32_t* cp[2] = {};  // CS: this warp's two tiles' code blocks and raw flags (bit p: step p)
  uint32_t fl[2] = {};
  if constexpr (CS)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      cp[i] = a.w.c2.code + ((size_t)e * kT2P + nq0 + i) * kB2P;
      fl[i] = __ldg(cp[i] + kP2P);
    }
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < TR * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
               a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < TR * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  const bool cmp2 = CS && a.w.c2.compact;
  const uint8_t* wp[2];
  const uint8_t* sp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    wp[i] = a.w.w2 + (size_t)e * kW2P + ((size_t)(nq0 + i) * kP2P * 32 + lane) * 16;
    sp[i] = cmp2 ? (a.w.s2 + g * 4) : (a.w.s2 + (size_t)e * kS2P + ((size_t)(nq0 + i) * kP2P * 8 + g) * 4);
  }
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        w[u][i] = ldg128<H>(wp[i] + (size_t)(p0 + u) * 512, pol_w);
        if constexpr (CS)
          s[u][i] = ldg32_cs_scale<H>(fl[i] >> p0, 1u << u, cmp2 ? nullptr : (sp[i] + (size_t)(p0 + u) * 32),
                                      cp[i] + p0 + u, sp[i], cmp2, pol_w);
        else
          s[u][i] = ldg32<H>(sp[i] + (size_t)(p0 + u) * 32, pol_w);
      }
  };
  float acc[MT][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int p0) {
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[u][i] = s[u][i];
        if constexpr (CS)
          if (!(fl[i] >> (p0 + u) & 1u)) sw[u][i] = ((s[u][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * (p0 + u) + blk;
        uint32_t af[MT][4], sfa[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfb = (sw[u][i] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
  };
  load_w(wa, sa, 0);
  load_w(wb, sb, KU);
  cp_async_wait<0>();
  __syncthreads();
  compute(wa, sa, 0);
  load_w(wa, sa, 2 * KU);
  compute(wb, sb, KU);
  compute(wa, sa, 2 * KU);
  __syncthreads();

  // bf16 outputs through shared memory (over sA), then 16-byte stores of whole 256-byte row pieces
  constexpr int LDO = 128 + 8;
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sA);
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
    if (mi < mt)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = mi * 16 + g, c = 32 * warp + 8 * j + 2 * t;
      *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
    }
  __syncthreads();
  for (int i = tid; i < rows * 16; i += 128) {
    const int r = i >> 4, c8 = i & 15;
    stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
              *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
  }
  if constexpr (FUSED) {
    __shared__ int sgrp[TR], nsgrp;
    if (tid == 0) nsgrp = 0;
    __syncthreads();  // every thread's stores precede the releases below
    const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
    if (tid < rows) {
      const int m = a.perm_tok[base + tid], grp = m / kGroupRows;
      const int target = a.picks * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
      __threadfence();
      if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
        __threadfence();
        sgrp[atomicAdd(&nsgrp, 1)] = grp;
      }
    }
    __syncthreads();
    for (int i = 0; i < nsgrp; ++i) combine_group<H, Y_BF16>(a, ng, sgrp[i]);
  }
}


// Down, a CTA per (tile, a.gcb column blocks of 128): the tile's h rows go to shared memory once, w2
// streams from global into registers D steps of 64 k ahead with no break between column blocks, and
// each block's bf16 outputs leave through shared memory, 32 rows at a time, while the next block's
// first weights are in flight (46.7 KB of shared memory: 2 CTAs per SM, as k_moe_down_p). FUSED as in
// k_moe_down_p: the grid runs column group by column group, and the CTA that completes a (column
// block, 64-row group) runs its combine. Every output is k_moe_down_p's sum, in its order.
constexpr int kDownGSmem = kTileRows * kInterP + kTileRows * kKB2P + 32 * (128 + 8) * 2;

template <int D, bool FUSED, bool H>
__global__ void __launch_bounds__(128) k_moe_down_g(MoePArgs a) {
  constexpr int LDA = kInterP, LDO = 128 + 8, NS = kP2P;  // 9 steps of 64 k per column block
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                                                          // [64][576] h
  uint8_t* sS = dsm + kTileRows * LDA;                                                        // [64][18]
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P);  // [32][LDO]
  __shared__ int sgrp[kTileRows], nsgrp;  // FUSED: the row groups a block completed
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x) * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy(((a.l2 & 16) != 0) || ((a.l2 & 2) && te.w <= kTileRows)), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  // FUSED: this thread's row (tid < rows), its 64-row group and the picks that complete the group
  const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
  int grp = 0, target = 0;
  if (FUSED && tid < rows) {
    grp = a.perm_tok[base + tid] / kGroupRows;
    target = a.picks * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
  }
  // this warp's first n16 group of the CTA's first column block; group i of block b is 8 b + i past it
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfb = (s[j][i] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
      // the slot's next step: D past this one, in this block or the next
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    const int ng = cb1 + b;
    // bf16 outputs through shared memory, 32 rows at a time, then 16-byte stores of whole 256-byte
    // row pieces
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (32 * hf >= rows) break;
      __syncthreads();  // sO is free, and the previous block's combines have read nsgrp
#pragma unroll
      for (int mi = 2 * hf; mi < 2 * hf + 2; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = mi * 16 - 32 * hf + g, c = 32 * warp + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      __syncthreads();
      const int n = min(32, rows - 32 * hf);
      for (int i = tid; i < n * 16; i += 128) {
        const int r = i >> 4, c8 = i & 15;
        stg128<H>(a.dout + (size_t)(base + 32 * hf + r) * kDimP + ng * 128 + 8 * c8,
                  *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
      }
    }
    if constexpr (FUSED) {
      if (tid == 0) nsgrp = 0;
      __syncthreads();  // every thread's stores precede the releases below
      if (tid < rows) {
        __threadfence();
        if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
          __threadfence();
          sgrp[atomicAdd(&nsgrp, 1)] = grp;
        }
      }
      __syncthreads();
      for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
    }
  }
}

template <bool H, int K = kTopK>
__global__ void __launch_bounds__(128) k_moe_combine(MoePArgs a) {
  pdl_launch_dependents();
  pdl_wait();
  const int m = blockIdx.x;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  int ex[K], pos[K];
#pragma unroll
  for (int k = 0; k < K; ++k) ex[k] = a.idx[m * K + k], pos[k] = a.pos_of[m * K + k];
#pragma unroll
  for (int i = 1; i < K; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
  for (int c = a.cb0 * 16 + threadIdx.x; c < (a.cb0 + a.ncb) * 16; c += 128) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < K; ++k) {
      if (pos[k] < 0) continue;
      const uint4 v = ldg128<H>(a.dout + (size_t)pos[k] * kDimP + 8 * c, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    }
    const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + 8 * c, pol_s);
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    stg_f8<H>(a.y + (size_t)m * kDimP + 8 * c, s, pol_s);
  }
}

// The combine fused into the reduce-scatter of its output (moe_combine_rs). A quarter (rank k's rows
// [k rq, (k + 1) rq) of the column group) is one stream of rq * cols fp32, posted in pieces of up to
// cap / 4 bytes as comm's bulk reduce-scatter posts them, with its pipeline: piece i + 1 summed into
// its send buffer while i travels, then i reduced and i + 2 summed in. A send buffer's 16 bytes are
// four columns of a row: its six outputs in ascending expert id, then the shared expert, in fp32 from
// 0 as k_moe_combine adds them (zeros past M). This rank's quarter of the four contributions is summed
// in rank order (comm's sum4_f32) and rounded to bf16.
struct CombRsArgs {
  const __nv_bfloat16 *dout, *shout, *sh_sub;
  const int* pos_srt;
  int M, rq, c0, cols;
  __nv_bfloat16* out;
  size_t ld_out;
};

template <bool kBf16Wire>
__global__ void __launch_bounds__(256) k_moe_combine_rs(comm::DevChannel ch, CombRsArgs a, uint32_t piece) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  constexpr size_t kElemB = kBf16Wire ? 2 : 4;
  const size_t qbytes = (size_t)a.rq * a.cols * kElemB, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto sums4 = [&](int m, int col) {
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    if (m < a.M) {
      int pos[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) pos[k] = __ldg(a.pos_srt + m * kTopK + k);
      uint2 v[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) v[k] = __ldcs(reinterpret_cast<const uint2*>(a.dout + (size_t)pos[k] * kDimP + col));
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        s[0] += bf16_lo(v[k].x), s[1] += bf16_hi(v[k].x), s[2] += bf16_lo(v[k].y), s[3] += bf16_hi(v[k].y);
      if (a.shout) {
        const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
        s[0] += bf16_lo(sv.x), s[1] += bf16_hi(sv.x), s[2] += bf16_lo(sv.y), s[3] += bf16_hi(sv.y);
      }
    }
    return make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3]));
  };
  auto sums8_bf16 = [&](int m, int col) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (m < a.M) {
      int pos[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) pos[k] = __ldg(a.pos_srt + m * kTopK + k);
      uint4 v[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) v[k] = __ldcs(reinterpret_cast<const uint4*>(a.dout + (size_t)pos[k] * kDimP + col));
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        s[0] += bf16_lo(v[k].x), s[1] += bf16_hi(v[k].x), s[2] += bf16_lo(v[k].y), s[3] += bf16_hi(v[k].y);
        s[4] += bf16_lo(v[k].z), s[5] += bf16_hi(v[k].z), s[6] += bf16_lo(v[k].w), s[7] += bf16_hi(v[k].w);
      }
      if (a.shout) {
        const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
        s[0] += bf16_lo(sv.x), s[1] += bf16_hi(sv.x), s[2] += bf16_lo(sv.y), s[3] += bf16_hi(sv.y);
        s[4] += bf16_lo(sv.z), s[5] += bf16_hi(sv.z), s[6] += bf16_lo(sv.w), s[7] += bf16_hi(sv.w);
      }
    }
    return make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]),
                      pack_bf16x2(s[4], s[5]), pack_bf16x2(s[6], s[7]));
  };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / kElemB;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
#pragma unroll 1
      for (int k = 0; k < 4; k++)
        sb[(size_t)k * pl + j] = kBf16Wire ? sums8_bf16(k * a.rq + r, col) : sums4(k * a.rq + r, col);
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / kElemB;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
      if constexpr (!kBf16Wire) {
        float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        if (a.sh_sub) {
          const uint2 sv = *reinterpret_cast<const uint2*>(a.sh_sub + (size_t)r * a.ld_out + col);
          v.x += bf16_lo(sv.x), v.y += bf16_hi(sv.x), v.z += bf16_lo(sv.y), v.w += bf16_hi(sv.y);
        }
        *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
      } else {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        if (a.sh_sub) {
          const uint4 sv = *reinterpret_cast<const uint4*>(a.sh_sub + (size_t)r * a.ld_out + col);
          f[0] += bf16_lo(sv.x), f[1] += bf16_hi(sv.x), f[2] += bf16_lo(sv.y), f[3] += bf16_hi(sv.y);
          f[4] += bf16_lo(sv.z), f[5] += bf16_hi(sv.z), f[6] += bf16_lo(sv.w), f[7] += bf16_hi(sv.w);
        }
        *reinterpret_cast<uint4*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                       pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
      }
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}

// Fire-and-forget coalesced L2 atomic adds (sm_90+/sm_121a PTX).
__device__ __forceinline__ void red_add_f32x2(float* p, float v0, float v1) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(v0), "f"(v1) : "memory");
}
__device__ __forceinline__ void red_add_bf16x2_raw(__nv_bfloat16* p, uint32_t pk) {
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(p), "r"(pk) : "memory");
}
__device__ __forceinline__ void red_add_bf16x2(__nv_bfloat16* p, float v0, float v1) {
  red_add_bf16x2_raw(p, pack_bf16x2(v0, v1));
}

// Direct L2-resident atomic-strip down kernel: accumulates routed expert outputs straight into
// y_strip [M][cols] (fp32 or bf16, zeroed before launch) with zero b.dout DRAM traffic.
constexpr int kDownAtSmem = kTileRows * kInterP + kTileRows * kKB2P + kTileRows * 4;

template <int D, bool H, bool CS, bool kBf16Strip>
__global__ void __launch_bounds__(128) k_moe_down_g_at(MoePArgs a, void* __restrict__ y_strip_v, int strip_cols) {
  constexpr int LDA = kInterP, NS = kP2P;
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;
  uint8_t* sS = dsm + kTileRows * LDA;
  int* sTok = reinterpret_cast<int*>(dsm + kTileRows * LDA + kTileRows * kKB2P);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + blockIdx.x * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows),
                 pol_h = l2_policy((a.l2 & 8) ? 1 : (a.l2 & 4 ? 2 : 0));
  if (tid < rows) sTok[tid] = a.perm_tok[base + tid];
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  // Preload 1-bit scale code flags for all blocks in this CTA's group (nb <= 10)
  uint32_t fl_arr[10][2];
  const uint32_t* c0 = nullptr;
  if constexpr (CS) {
    c0 = a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * warp) * kB2P;
    for (int b = 0; b < nb; ++b) {
      fl_arr[b][0] = __ldg(c0 + (size_t)(8 * b + 0) * kB2P + kP2P);
      fl_arr[b][1] = __ldg(c0 + (size_t)(8 * b + 1) * kB2P + kP2P);
    }
  }
  const bool cmp2 = CS && a.w.c2.compact;
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = cmp2 ? (a.w.s2 + g * 4) : (a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4);
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      if constexpr (CS)
        s[j][i] = ldg32_cs_scale<H>(fl_arr[b][i], 1u << p, cmp2 ? nullptr : (s0 + st * 32),
                                    c0 + (size_t)(8 * b + i) * kB2P + p, s0, cmp2, pol_w);
      else
        s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];
  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if constexpr (CS)
          if (!(fl_arr[b][i] >> p & 1u)) sw[i] = ((s[j][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfb = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt)
                mma_e4m3_e2m1(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
          }
      }
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    const int c_off = (cb1 - a.cb0 + b) * 128 + 32 * warp + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int r0 = mi * 16 + g, r1 = r0 + 8;
      if (r0 < rows) {
        const size_t idx0 = (size_t)sTok[r0] * strip_cols + c_off;
        if constexpr (kBf16Strip) {
          __nv_bfloat16* p0 = static_cast<__nv_bfloat16*>(y_strip_v) + idx0;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_bf16x2(p0 + 8 * j, acc[mi][j][0], acc[mi][j][1]);
        } else {
          float* p0 = static_cast<float*>(y_strip_v) + idx0;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p0 + 8 * j, acc[mi][j][0], acc[mi][j][1]);
        }
      }
      if (r1 < rows) {
        const size_t idx1 = (size_t)sTok[r1] * strip_cols + c_off;
        if constexpr (kBf16Strip) {
          __nv_bfloat16* p1 = static_cast<__nv_bfloat16*>(y_strip_v) + idx1;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_bf16x2(p1 + 8 * j, acc[mi][j][2], acc[mi][j][3]);
        } else {
          float* p1 = static_cast<float*>(y_strip_v) + idx1;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p1 + 8 * j, acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
  }
}

// Blackwell native 488-TFLOPS MXFP4 x MXFP4 atomic-strip down kernel (DSGB10_PF_MOE_FP4=1).
// Stride 304 = 288 + 16 B (76 banks = 12 mod 32) gives 0 shared-memory bank conflicts and halves SMEM (20.9 KB).
constexpr int kInterP4 = kInterP / 2;
constexpr int kDownAtFp4Ld = kInterP4 + 16;  // 304 bytes
constexpr int kDownAtFp4Ldo = 128 + 8;
constexpr int kDownAtFp4Smem = kTileRows * kDownAtFp4Ld + kTileRows * kKB2P + kTileRows * 4 + 32 * kDownAtFp4Ldo * 2;

template <int D, bool H, bool CS, bool kBf16Strip, bool Compact = false>
__global__ void __launch_bounds__(128, 3) k_moe_down_g_at_fp4(MoePArgs a, void* __restrict__ y_strip_v, int strip_cols,
                                                              int ab_qh) {
  constexpr int LDA = kDownAtFp4Ld, NS = kP2P;
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;
  uint8_t* sS = dsm + kTileRows * LDA;
  int* sTok = reinterpret_cast<int*>(dsm + kTileRows * LDA + kTileRows * kKB2P);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + blockIdx.x * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows),
                 pol_h = l2_policy((a.l2 & 8) ? 1 : (a.l2 & 4 ? 2 : 0));
  if (tid < rows) {
    int tk = a.perm_tok[base + tid];
    if (ab_qh > 0) {
      const int mh = 4 * ab_qh;
      const int hid = tk >= mh ? 1 : 0;
      const int loc = tk - hid * mh;
      const int rid = loc / ab_qh;
      tk = rid * (ab_qh << 1) + hid * ab_qh + (loc - rid * ab_qh);
    }
    sTok[tid] = tk;
  }
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P, blk = i % kKB2P;
    cp_async16<H>(sA0 + r * LDA + 16 * blk,
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP4 + 16 * blk, r < rows, pol_h);
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + blk] : 127;
  }
  cp_async_commit();
  __shared__ uint32_t sfl[CS ? 4 : 1][10][2];
  const uint32_t* c0 = nullptr;
  if constexpr (CS) {
    c0 = a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * warp) * kB2P;
    if (lane < nb) {
      sfl[CS ? warp : 0][lane][0] = __ldg(c0 + (size_t)(8 * lane + 0) * kB2P + kP2P);
      sfl[CS ? warp : 0][lane][1] = __ldg(c0 + (size_t)(8 * lane + 1) * kB2P + kP2P);
    }
    __syncwarp();
  }
  constexpr bool kCmp2 = CS && Compact;
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = kCmp2 ? (a.w.s2 + g * 4) : (a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4);
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      if constexpr (CS)
        s[j][i] = ldg32_cs_scale_t<H, kCmp2>(sfl[CS ? warp : 0][b][i], 1u << p, kCmp2 ? nullptr : (s0 + st * 32),
                                             c0 + (size_t)(8 * b + i) * kB2P + p, s0, pol_w);
      else
        s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];
  for (int b = 0; b < nb; ++b) {
    const uint32_t fl0 = CS ? sfl[CS ? warp : 0][b][0] : 0u;
    const uint32_t fl1 = CS ? sfl[CS ? warp : 0][b][1] : 0u;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if constexpr (CS)
          if (!((i ? fl1 : fl0) >> p & 1u)) sw[i] = ((s[j][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
      // Wave 23b (0-ULP): stream sA/sS per-mi (5 regs instead of 20) -> slashes 88B stack spill at 168 regs!
      const int b0 = 2 * p, b1 = 2 * p + 1;
      const uint32_t sw0 = sw[0], sw1 = sw[1];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const uint32_t af0 = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * b0 + 4 * t);
        const uint32_t af1 = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * b0 + 4 * t);
        const uint32_t af2 = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * b1 + 4 * t);
        const uint32_t af3 = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * b1 + 4 * t);
        const int ar = r0 + 8 * (lane & 1);
        const uint32_t sfa = *reinterpret_cast<const uint16_t*>(sS + ar * kKB2P + b0);
        mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w[j][0].x, w[j][0].y, sfa, sw0 & 0xFFFFu);
        mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w[j][0].z, w[j][0].w, sfa, sw0 >> 16);
        mma_mxf4_k64(acc[mi][2], af0, af1, af2, af3, w[j][1].x, w[j][1].y, sfa, sw1 & 0xFFFFu);
        mma_mxf4_k64(acc[mi][3], af0, af1, af2, af3, w[j][1].z, w[j][1].w, sfa, sw1 >> 16);
      }
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    if constexpr (kBf16Strip) {
      __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P + kTileRows * 4);
      const int c_base = (cb1 - a.cb0 + b) * 128;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        if (32 * hf >= rows) break;
        __syncthreads();
#pragma unroll
        for (int mi = 2 * hf; mi < 2 * hf + 2; ++mi)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int r = mi * 16 - 32 * hf + g, c = 32 * warp + 8 * j + 2 * t;
            *reinterpret_cast<uint32_t*>(&sO[r * kDownAtFp4Ldo + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
            *reinterpret_cast<uint32_t*>(&sO[(r + 8) * kDownAtFp4Ldo + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
          }
        __syncthreads();
        const int n = min(32, rows - 32 * hf);
        for (int r = warp; r < n; r += 4) {
          __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_strip_v) + (size_t)sTok[32 * hf + r] * strip_cols + c_base;
          const uint32_t* src32 = reinterpret_cast<const uint32_t*>(&sO[r * kDownAtFp4Ldo]);
          red_add_bf16x2_raw(dst + 2 * lane, src32[lane]);
          red_add_bf16x2_raw(dst + 64 + 2 * lane, src32[32 + lane]);
        }
      }
    } else {
      const int c_off = (cb1 - a.cb0 + b) * 128 + 32 * warp + 2 * t;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        if (r0 < rows) {
          float* p0 = static_cast<float*>(y_strip_v) + (size_t)sTok[r0] * strip_cols + c_off;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p0 + 8 * j, acc[mi][j][0], acc[mi][j][1]);
        }
        if (r1 < rows) {
          float* p1 = static_cast<float*>(y_strip_v) + (size_t)sTok[r1] * strip_cols + c_off;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p1 + 8 * j, acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
  }
}

struct StripRsArgs {
  void* y_strip;
  const __nv_bfloat16 *shout, *sh_sub;
  int M, rq, c0, cols;
  __nv_bfloat16* out;
  size_t ld_out;
};

// WAVE36A_PREFILL_MICRO: L2 discard for dead 128B y_strip cache lines (eliminates LPDDR5X writebacks).
__device__ __forceinline__ void l2_discard_128(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory");
#else
  (void)p;
#endif
}

template <bool kBf16Strip, bool kBf16Wire, int kZeroMode = 0>
__global__ void __launch_bounds__(256, 2) k_moe_strip_rs(comm::DevChannel ch, StripRsArgs a, uint32_t piece) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const uint32_t lane = threadIdx.x & 31u;
  constexpr size_t kElemB = kBf16Wire ? 2 : 4;
  constexpr size_t kStripElemB = kBf16Strip ? 2 : 4;
  const size_t qbytes = (size_t)a.rq * a.cols * kElemB, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    if (!a.shout) {
      // Pure contiguous streaming copy for ALL (BF16/FP32 strip x BF16/FP32 wire) combos: no per-16B div/mod!
      // kZeroMode==1: zero-clear every [0, 4*rq*cols) slot with L2-retaining stores right after reading.
      // kZeroMode==0 (!kZero): discard dead 128B y_strip lines from L2 after all lanes covering the line finish.
      constexpr int kWireEls = kBf16Wire ? 8 : 4;
      const size_t q_u4 = (size_t)a.rq * (a.cols / kWireEls);
      const size_t p_u4 = i * (piece / 16);
      const size_t max_u4 = (size_t)a.M * (a.cols / kWireEls);
      for (int k = 0; k < 4; ++k) {
        const size_t base = (size_t)k * q_u4 + p_u4;
        uint4* dst = sb + (size_t)k * pl;
        for (uint32_t j = t0; j < pl; j += stride) {
          const size_t idx = base + j;
          if constexpr (kBf16Strip == kBf16Wire) {
            const uint4* ys = reinterpret_cast<const uint4*>(a.y_strip);
            const uint4 v = idx < max_u4 ? __ldcs(ys + idx) : make_uint4(0, 0, 0, 0);
            dst[j] = v;
            if constexpr (kZeroMode == 1) {
              reinterpret_cast<uint4*>(a.y_strip)[idx] = make_uint4(0, 0, 0, 0);
            } else if constexpr (kZeroMode == 0) {
              __syncwarp(__activemask());
              if ((lane & 7u) == 0u && j + 7u < pl && (((uintptr_t)(ys + idx)) & 127u) == 0u)
                l2_discard_128(ys + idx);
            }
          } else if constexpr (!kBf16Strip && kBf16Wire) {
            const uint4* ys = reinterpret_cast<const uint4*>(a.y_strip);
            uint4 outv = make_uint4(0, 0, 0, 0);
            if (idx < max_u4) {
              const uint4 v0 = __ldcs(ys + 2 * idx);
              const uint4 v1 = __ldcs(ys + 2 * idx + 1);
              outv = make_uint4(pack_bf16x2(__uint_as_float(v0.x), __uint_as_float(v0.y)),
                                pack_bf16x2(__uint_as_float(v0.z), __uint_as_float(v0.w)),
                                pack_bf16x2(__uint_as_float(v1.x), __uint_as_float(v1.y)),
                                pack_bf16x2(__uint_as_float(v1.z), __uint_as_float(v1.w)));
            }
            dst[j] = outv;
            if constexpr (kZeroMode == 1) {
              uint4* ys_w = reinterpret_cast<uint4*>(a.y_strip);
              ys_w[2 * idx] = make_uint4(0, 0, 0, 0);
              ys_w[2 * idx + 1] = make_uint4(0, 0, 0, 0);
            } else if constexpr (kZeroMode == 0) {
              __syncwarp(__activemask());
              if ((lane & 3u) == 0u && j + 3u < pl && (((uintptr_t)(ys + 2 * idx)) & 127u) == 0u)
                l2_discard_128(ys + 2 * idx);
            }
          } else {
            const uint2* ys2 = reinterpret_cast<const uint2*>(a.y_strip);
            uint4 outv = make_uint4(0, 0, 0, 0);
            if (idx < max_u4) {
              const uint2 v = __ldcs(ys2 + idx);
              outv = make_uint4(__float_as_uint(bf16_lo(v.x)), __float_as_uint(bf16_hi(v.x)),
                                __float_as_uint(bf16_lo(v.y)), __float_as_uint(bf16_hi(v.y)));
            }
            dst[j] = outv;
            if constexpr (kZeroMode == 1) {
              reinterpret_cast<uint2*>(a.y_strip)[idx] = make_uint2(0, 0);
            } else if constexpr (kZeroMode == 0) {
              __syncwarp(__activemask());
              if ((lane & 15u) == 0u && j + 15u < pl && (((uintptr_t)(ys2 + idx)) & 127u) == 0u)
                l2_discard_128(ys2 + idx);
            }
          }
        }
      }
      return;
    }
    constexpr uint32_t kLineLanes = (kBf16Strip == kBf16Wire) ? 8u : ((!kBf16Strip && kBf16Wire) ? 4u : 16u);
    for (int k = 0; k < 4; ++k) {
      uint4* dst = sb + (size_t)k * pl;
      for (uint32_t j = t0; j < pl; j += stride) {
        const uint32_t e = (uint32_t)((i * piece + (size_t)j * 16) / kElemB);
        const int r = (int)(e / (uint32_t)a.cols), lc = (int)(e % (uint32_t)a.cols), col = a.c0 + lc;
        const int m = k * a.rq + r;
        const uint8_t* ys_line = static_cast<const uint8_t*>(a.y_strip) + ((size_t)m * a.cols + lc) * kStripElemB;
        uint4 outv = make_uint4(0, 0, 0, 0);
        if (m < a.M) {
          if constexpr (kBf16Strip && kBf16Wire) {
            uint4* yp = reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(a.y_strip) + (size_t)m * a.cols + lc);
            outv = __ldcs(yp);
            if constexpr (kZeroMode == 1) *yp = make_uint4(0, 0, 0, 0);
            const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
            outv = make_uint4(pack_bf16x2(bf16_lo(outv.x) + bf16_lo(sv.x), bf16_hi(outv.x) + bf16_hi(sv.x)),
                              pack_bf16x2(bf16_lo(outv.y) + bf16_lo(sv.y), bf16_hi(outv.y) + bf16_hi(sv.y)),
                              pack_bf16x2(bf16_lo(outv.z) + bf16_lo(sv.z), bf16_hi(outv.z) + bf16_hi(sv.z)),
                              pack_bf16x2(bf16_lo(outv.w) + bf16_lo(sv.w), bf16_hi(outv.w) + bf16_hi(sv.w)));
          } else if constexpr (kBf16Strip && !kBf16Wire) {
            uint2* yp = reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(a.y_strip) + (size_t)m * a.cols + lc);
            const uint2 v = __ldcs(yp);
            if constexpr (kZeroMode == 1) *yp = make_uint2(0, 0);
            float f0 = bf16_lo(v.x), f1 = bf16_hi(v.x), f2 = bf16_lo(v.y), f3 = bf16_hi(v.y);
            const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
            f0 += bf16_lo(sv.x), f1 += bf16_hi(sv.x), f2 += bf16_lo(sv.y), f3 += bf16_hi(sv.y);
            outv = make_uint4(__float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), __float_as_uint(f3));
          } else if constexpr (!kBf16Strip && !kBf16Wire) {
            uint4* yp = reinterpret_cast<uint4*>(static_cast<float*>(a.y_strip) + (size_t)m * a.cols + lc);
            outv = __ldcs(yp);
            if constexpr (kZeroMode == 1) *yp = make_uint4(0, 0, 0, 0);
            const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
            float f0 = __uint_as_float(outv.x) + bf16_lo(sv.x);
            float f1 = __uint_as_float(outv.y) + bf16_hi(sv.x);
            float f2 = __uint_as_float(outv.z) + bf16_lo(sv.y);
            float f3 = __uint_as_float(outv.w) + bf16_hi(sv.y);
            outv = make_uint4(__float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), __float_as_uint(f3));
          } else {
            uint4* yp0 = reinterpret_cast<uint4*>(static_cast<float*>(a.y_strip) + (size_t)m * a.cols + lc);
            uint4* yp1 = reinterpret_cast<uint4*>(static_cast<float*>(a.y_strip) + (size_t)m * a.cols + lc + 4);
            const uint4 v0 = __ldcs(yp0);
            const uint4 v1 = __ldcs(yp1);
            if constexpr (kZeroMode == 1) {
              *yp0 = make_uint4(0, 0, 0, 0);
              *yp1 = make_uint4(0, 0, 0, 0);
            }
            const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
            outv = make_uint4(pack_bf16x2(__uint_as_float(v0.x) + bf16_lo(sv.x), __uint_as_float(v0.y) + bf16_hi(sv.x)),
                              pack_bf16x2(__uint_as_float(v0.z) + bf16_lo(sv.y), __uint_as_float(v0.w) + bf16_hi(sv.y)),
                              pack_bf16x2(__uint_as_float(v1.x) + bf16_lo(sv.z), __uint_as_float(v1.y) + bf16_hi(sv.z)),
                              pack_bf16x2(__uint_as_float(v1.z) + bf16_lo(sv.w), __uint_as_float(v1.w) + bf16_hi(sv.w)));
          }
        } else if constexpr (kZeroMode == 1) {
          if constexpr (kBf16Strip && kBf16Wire) {
            *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(a.y_strip) + (size_t)m * a.cols + lc) = make_uint4(0, 0, 0, 0);
          } else if constexpr (kBf16Strip && !kBf16Wire) {
            *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(a.y_strip) + (size_t)m * a.cols + lc) = make_uint2(0, 0);
          } else if constexpr (!kBf16Strip && !kBf16Wire) {
            *reinterpret_cast<uint4*>(static_cast<float*>(a.y_strip) + (size_t)m * a.cols + lc) = make_uint4(0, 0, 0, 0);
          } else {
            *reinterpret_cast<uint4*>(static_cast<float*>(a.y_strip) + (size_t)m * a.cols + lc) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(static_cast<float*>(a.y_strip) + (size_t)m * a.cols + lc + 4) = make_uint4(0, 0, 0, 0);
          }
        }
        dst[j] = outv;
        if constexpr (kZeroMode == 0) {
          __syncwarp(__activemask());
          if ((lane & (kLineLanes - 1u)) == 0u && j + (kLineLanes - 1u) < pl && (((uintptr_t)ys_line) & 127u) == 0u)
            l2_discard_128(ys_line);
        }
      }
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      const uint32_t e = (uint32_t)((i * piece + (size_t)j * 16) / kElemB);
      const int r = (int)(e / (uint32_t)a.cols), col = a.c0 + (int)(e % (uint32_t)a.cols);
      if constexpr (!kBf16Wire) {
        float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        if (a.sh_sub) {
          const uint2 sv = *reinterpret_cast<const uint2*>(a.sh_sub + (size_t)r * a.ld_out + col);
          v.x += bf16_lo(sv.x), v.y += bf16_hi(sv.x), v.z += bf16_lo(sv.y), v.w += bf16_hi(sv.y);
        }
        *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
      } else {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        if (a.sh_sub) {
          const uint4 sv = *reinterpret_cast<const uint4*>(a.sh_sub + (size_t)r * a.ld_out + col);
          f[0] += bf16_lo(sv.x), f[1] += bf16_hi(sv.x), f[2] += bf16_lo(sv.y), f[3] += bf16_hi(sv.y);
          f[4] += bf16_lo(sv.z), f[5] += bf16_hi(sv.z), f[6] += bf16_lo(sv.w), f[7] += bf16_hi(sv.w);
        }
        *reinterpret_cast<uint4*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                       pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
      }
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);
      copy(i + 2, s + 2);
    }
  }
  if constexpr (kZeroMode == 2) {
    // Post-RS zero-clear (DSGB10_PF_POST_ZERO_CLEAR=1|2): all npieces have completed
    // copy() + post_grid() + wait_all() + reduce, so no CTA will read a.y_strip again.
    // Coalesced 16-byte L2-allocating stores zero [0, 4*rq*cols) with 0 ns delay to comm::post
    // and leave ymoe_strip[c & 1] L2-hot for down(c + 2) after ev_rs_done[c & 1].
    const size_t strip_u4 = (size_t)4 * a.rq * a.cols * (kBf16Strip ? 2u : 4u) / 16u;
    uint4* ys_w = reinterpret_cast<uint4*>(a.y_strip);
    for (size_t j = t0; j < strip_u4; j += stride) {
      ys_w[j] = make_uint4(0, 0, 0, 0);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}

size_t align256(size_t b) { return (b + 255) & ~(size_t)255; }

// Workspace carve-up (shared by moe_prefill and its size query).
struct MoePWs {
  int *cnt, *off, *cursor, *ntiles, *done;
  int4* tiles;
  int *perm_tok, *pos_of, *pos_srt;
  float* perm_w;
  uint8_t *hq, *hs, *shq, *shs;
  __nv_bfloat16 *dout, *shout;
  size_t bytes;
};

static inline size_t dmr_p24a_scratch_bytes(int M, int E) {
  const size_t P = (size_t)M * kTopK, maxt128 = (size_t)E + P / 128 + 1;
  constexpr int kNCtrl = 3 + 2 * (kDimP / 256);
  return align256((size_t)M * 256 * 4) + align256((size_t)M * 4) + align256(maxt128 * 16) +
         align256(4) + align256((size_t)kNCtrl * 4) + align256(P);
}

MoePWs carve_raw(void* base, int M, int E, size_t dout_bytes) {
  const size_t P = (size_t)M * kTopK, maxt = E + P / 16 + 1;
  uint8_t* p = static_cast<uint8_t*>(base);
  size_t o = 0;
  auto take = [&](size_t b) {
    uint8_t* r = p ? p + o : nullptr;
    o += align256(b);
    return r;
  };
  MoePWs w;
  w.cnt = reinterpret_cast<int*>(take(E * 4));
  w.off = reinterpret_cast<int*>(take((E + 1) * 4));
  w.cursor = reinterpret_cast<int*>(take(E * 4));
  w.ntiles = reinterpret_cast<int*>(take(4));
  w.done = reinterpret_cast<int*>(take((size_t)kColBlocks * ((M + kGroupRows - 1) / kGroupRows) * 4));
  w.tiles = reinterpret_cast<int4*>(take(maxt * 16));
  w.perm_tok = reinterpret_cast<int*>(take(P * 4));
  w.pos_of = reinterpret_cast<int*>(take(P * 4));
  w.pos_srt = reinterpret_cast<int*>(take(P * 4));
  w.perm_w = reinterpret_cast<float*>(take(P * 4));
  w.hq = take(P * kInterP);
  w.hs = take(P * kKB2P);
  w.shq = take((size_t)M * kInterP);
  w.shs = take((size_t)M * kKB2P);
  w.dout = dout_bytes ? reinterpret_cast<__nv_bfloat16*>(take(dout_bytes)) : nullptr;
  w.shout = reinterpret_cast<__nv_bfloat16*>(take((size_t)M * kDimP * 2));
  w.bytes = o;
  return w;
}

MoePWs carve(void* base, int M, int E) {
  // PF10B: DSGB10_PF_SKIP_DOUT=1 (default 0) omits b.dout (960 MiB at 16K) on non-fused chunks when
  // PF_MOE_AT > 0 && !PF_W2_DMR_FP4. With DSGB10_PF_DMR_RACE_FIX=1 + PF_W2_DMR_FP4=1 + PF_SKIP_DOUT=1,
  // reserve only compact dmr_p24a_scratch_bytes (~16.2 MiB vs 960 MiB = -943.8 MiB RAM) for DMR!
  static const int pf_dout_mode = [] {
    const char* s = std::getenv("DSGB10_PF_SKIP_DOUT");
    if (!s || std::atoi(s) == 0) return 0;
    const char* at = std::getenv("DSGB10_PF_MOE_AT");
    const int moe_at = at ? std::atoi(at) : 0;
    const char* dmr = std::getenv("DSGB10_PF_W2_DMR_FP4");
    const bool w2_dmr = dmr && std::atoi(dmr) != 0;
    const char* fix = std::getenv("DSGB10_PF_DMR_RACE_FIX");
    const bool race_fix = fix && std::atoi(fix) != 0;
    if (moe_at > 0 && !w2_dmr) return 1;        // omit b.dout on non-fused chunks
    if (moe_at > 0 && w2_dmr && race_fix) return 2;  // compact 16.2 MiB DMR scratch only
    return 0;
  }();
  const bool non_fused = !dsk::moe_prefill_fuses(M);
  const size_t full_dout = (size_t)M * kTopK * kDimP * 2;
  const size_t dout_bytes = (pf_dout_mode == 1 && non_fused)
                                ? 0u
                                : (pf_dout_mode == 2 && non_fused ? dmr_p24a_scratch_bytes(M, E) : full_dout);
  MoePWs w = carve_raw(base, M, E, dout_bytes);
  if (pf_dout_mode > 0 && non_fused && !base && dsk::moe_prefill_fuses(1)) {
    constexpr int kMaxFusedM = (int)((12u << 20) / ((size_t)kTopK * (256 + kInterP)));  // 2520
    const int mf = M < kMaxFusedM ? M : kMaxFusedM;
    const size_t fbytes = carve_raw(nullptr, mf, E, (size_t)mf * kTopK * kDimP * 2).bytes;
    if (fbytes > w.bytes) w.bytes = fbytes;
  }
  return w;
}

#ifndef DSK_PF_TMA_HELPERS_DEFINED
#define DSK_PF_TMA_HELPERS_DEFINED
__device__ __forceinline__ void mbar_init(uint64_t* m, uint32_t cnt) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* m) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(addr) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* m, uint32_t tx_bytes) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" ::"r"(addr), "r"(tx_bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t parity) {
  const uint32_t addr = smem_addr(m);
  asm volatile(
      "{\n .reg .pred P1;\n MBAR_W_%=:\n"
      " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
      " @!P1 bra MBAR_W_%=;\n}\n" ::"r"(addr),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void tma_load_3d(uint32_t smem_dst, const CUtensorMap* tmap, uint32_t mbar_addr,
                                            int32_t c0, int32_t c1, int32_t c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4, %5}], [%2];\n"
      :
      : "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1), "r"(c2)
      : "memory");
}

static bool get_l3_tmap(const void* ptr, int E, int T_per_e, int P_steps, uint32_t box_k4, uint32_t box_n16,
                        CUtensorMap& out) {
  struct Key {
    const void* p;
    int e, t, p_st;
    uint32_t bk, bn;
    bool operator==(const Key& o) const {
      return p == o.p && e == o.e && t == o.t && p_st == o.p_st && bk == o.bk && bn == o.bn;
    }
  };
  struct Hash {
    size_t operator()(const Key& k) const {
      return ((uintptr_t)k.p >> 4) ^ ((size_t)k.e * 2654435761u) ^ ((size_t)k.t << 16) ^ k.bk;
    }
  };
  static std::mutex mu;
  static std::unordered_map<Key, CUtensorMap, Hash> cache;
  Key key{ptr, E, T_per_e, P_steps, box_k4, box_n16};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      out = it->second;
      return true;
    }
  }
  using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static EncodeFn encode_fn = []() -> EncodeFn {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess)
      return reinterpret_cast<EncodeFn>(fp);
    return nullptr;
  }();
  if (!encode_fn) return false;
  const cuuint64_t gdim[3] = {128u, (cuuint64_t)(4 * P_steps), (cuuint64_t)E * (cuuint64_t)T_per_e};
  const cuuint64_t gstr[2] = {128u, (cuuint64_t)P_steps * 512u};
  const cuuint32_t bdim[3] = {128u, box_k4, box_n16};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  static const int l2p_mode =
      std::getenv("DSGB10_PF_TMA_L2P") ? std::atoi(std::getenv("DSGB10_PF_TMA_L2P")) : 1;
  const CUtensorMapL2promotion l2p = l2p_mode == 2   ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                                     : l2p_mode == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                                     : CU_TENSOR_MAP_L2_PROMOTION_NONE;
  CUtensorMap tm{};
  CUresult rc = encode_fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, l2p,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) return false;
  {
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(key, tm);
  }
  out = tm;
  return true;
}
#endif  // DSK_PF_TMA_HELPERS_DEFINED

__device__ __forceinline__ bool mbar_try_wait(uint64_t* m, uint32_t parity) {
  const uint32_t addr = smem_addr(m);
  uint32_t done;
  asm volatile(
      "{\n .reg .pred P1;\n"
      " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%1], %2;\n"
      " selp.u32 %0, 1, 0, P1;\n}\n"
      : "=r"(done) : "r"(addr), "r"(parity) : "memory");
  return done != 0u;
}
__device__ __forceinline__ void prefetch_l2_g(const void* p) {
  asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p));
}
__device__ __forceinline__ void st_u8_ef(uint8_t* p, uint8_t v, uint64_t pol) {
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.u8 [%0], %1, %2;\n"
               :: "l"(p), "h"((uint16_t)v), "l"(pol) : "memory");
}
__device__ __forceinline__ void st_u4_ef(uint4* p, uint4 v, uint64_t pol) {
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}

template <bool H>
__device__ __forceinline__ void tma_load_3d_hint_p(uint32_t smem_dst, const CUtensorMap* tmap, uint32_t mbar_addr,
                                                   int32_t c0, int32_t c1, int32_t c2, uint64_t pol) {
  if constexpr (H) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
        :
        : "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1), "r"(c2), "l"(pol)
        : "memory");
  } else {
    tma_load_3d(smem_dst, tmap, mbar_addr, c0, c1, c2);
  }
}

// Wave 2A: Parallel O(E^2) descending-count 96-row tile builder (exact tie-break by ascending expert id).
__global__ void __launch_bounds__(1024) k_moe_prep_96(const int* __restrict__ off, int E, int4* __restrict__ tiles96,
                                                      int* __restrict__ ntiles96, uint32_t* __restrict__ ticket = nullptr) {
  __shared__ int cnt[1024], ord[1024], base_t[1025], nact_s;
  const int tid = threadIdx.x;
  pdl_launch_dependents();
  pdl_wait();
  if (tid < E) cnt[tid] = off[tid + 1] - off[tid];
  if (tid == 0) {
    nact_s = 0;
    if (ticket) *ticket = 0u;
  }
  __syncthreads();
  if (tid < E && cnt[tid] > 0) {
    const int c = cnt[tid];
    int pos = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = cnt[j];
      if (cj > c || (cj == c && j < tid)) ++pos;
    }
    ord[pos] = tid;
    atomicAdd(&nact_s, 1);
  }
  __syncthreads();
  const int nact = nact_s;
  if (tid == 0) {
    int acc = 0;
    for (int i = 0; i < nact; ++i) {
      base_t[i] = acc;
      acc += (cnt[ord[i]] + 95) / 96;
    }
    base_t[nact] = acc;
    *ntiles96 = acc;
  }
  __syncthreads();
  if (tid < nact) {
    const int e = ord[tid], c = cnt[e], o0 = off[e];
    int dst = base_t[tid];
    for (int m0 = 0; m0 < c; m0 += 96) tiles96[dst++] = make_int4(e, o0 + m0, min(96, c - m0), c);
  }
}

// Wave 2A SMEM layout (all TMA buffers 128B aligned, total 66,400 B = 64.84 KiB <= 99 KiB):
//   [0 .. 12288)      smA[2][96*64]          = 12,288 B  (stage stride 6,144 B, 128B aligned)
//   [12288 .. 36864)  smB1[2][12*2*32*16]    = 24,576 B  (stage stride 12,288 B, 128B aligned for TMA)
//   [36864 .. 61440)  smB3[2][12*2*32*16]    = 24,576 B  (stage stride 12,288 B, 128B aligned for TMA)
//   -- union with epilogue sH[96][200] bf16  = 38,400 B <= 61,440 B
//   [61440 .. 62208)  smS[2][96*4]           =    768 B
//   [62208 .. 63744)  smS1[2][192] u32       =  1,536 B
//   [63744 .. 65280)  smS3[2][192] u32       =  1,536 B
//   [65280 .. 65664)  stok[96] int           =    384 B
//   [65664 .. 66048)  srw[96] float          =    384 B
//   [66048 .. 66336)  sfl[12][6] u32         =    288 B
//   [66336 .. 66368)  mbar[4] u64            =     32 B  (66,336 % 16 == 0)
constexpr int kUp96Fp4Smem = 61440 + 768 + 1536 * 2 + 768 + 288 + 64;  // 66,400 B = 64.84 KiB

// Wave 2A: 96x192x128 512-thread Warp-Specialized (12 Consumer warps @ 152 regs + 4 Producer warps @ 48 regs)
// 2-stage mbarrier pipeline, Native-L3 Rank-3 TMA for W1/W3, 0-conflict ldsm4 on MXFP4 A, 488-TFLOPS mma_mxf4_k64.
// Exact K-order p=0..79 -> 0-ULP bit-identical hq/hs to k_moe_up_p_fp4.
template <bool H, bool CS, bool TMA = false, bool Compact = false>
__global__ __launch_bounds__(512, 1) void k_moe_up_96x192_fp4(MoePArgs a, const int4* __restrict__ tiles96,
                                                              const int* __restrict__ ntiles96,
                                                              const __grid_constant__ CUtensorMap tmW1,
                                                              const __grid_constant__ CUtensorMap tmW3) {
  constexpr int M_TILE = 96, KC = 128, KCB = KC / 2, NCH = kDimP / KC;  // 64 B/row, 40 chunks of 128 K
  extern __shared__ __align__(128) uint8_t dsm[];
  uint8_t* smA = dsm;                                            // [2][6144]
  uint4* smB1 = reinterpret_cast<uint4*>(dsm + 12288);           // [2][768]
  uint4* smB3 = reinterpret_cast<uint4*>(dsm + 36864);           // [2][768]
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(dsm);     // [96][200]
  uint8_t* smS = dsm + 61440;                                    // [2][384]
  uint32_t* smS1 = reinterpret_cast<uint32_t*>(smS + 768);       // [2][192]
  uint32_t* smS3 = smS1 + 384;                                   // [2][192]
  int* stok = reinterpret_cast<int*>(smS3 + 384);                // [96]
  float* srw = reinterpret_cast<float*>(stok + 96);              // [96]
  uint32_t* sfl = reinterpret_cast<uint32_t*>(srw + 96);         // [12][6]
  uint64_t* mbar = reinterpret_cast<uint64_t*>(dsm + 66336);     // [4]: full[2], empty[2]

  const int tid = threadIdx.x;
  const int tile_idx = blockIdx.y;
  pdl_launch_dependents();
  pdl_wait();
  if (tile_idx >= *ntiles96) return;
  const int4 te = tiles96[tile_idx];
  const int e = te.x, base = te.y, rows = te.z, ecnt = te.w;
  const int q = blockIdx.x;

  if (tid == 0) {
    mbar_init(&mbar[0], TMA ? 129u : 128u);  // full[0]
    mbar_init(&mbar[1], TMA ? 129u : 128u);  // full[1]
    mbar_init(&mbar[2], 384u);               // empty[0]
    mbar_init(&mbar[3], 384u);               // empty[1]
    if constexpr (TMA) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid < M_TILE) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if constexpr (CS) {
    if (tid < 72) {
      const int ng = tid / 6, f = tid % 6;
      const uint32_t cbo = ((uint32_t)e * kT13P + (q * 12 + ng)) * kB13P;
      sfl[tid] = __ldg((f < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + f % 3);
    }
  }
  __syncthreads();

  if (tid >= 384) {
    // ---- 4 Producer Warps (128 threads) @ 48 regs (48*128 + 152*384 = 64,512 <= 65,536) ----
    asm volatile("setmaxnreg.dec.sync.aligned.u32 48;\n");
    const int pt = tid - 384;
    const uint32_t smA0 = smem_addr(smA), smB10 = smem_addr(smB1), smB30 = smem_addr(smB3);
    const uint64_t pol_w = l2_policy((a.l2 & 1) && ecnt <= M_TILE);
    const uint64_t pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
    uint32_t empty_ph = 0u;
#pragma unroll 1
    for (int ch = 0; ch < NCH; ++ch) {
      const int st = ch & 1, p0 = ch * 2;
      if (ch >= 2) {
        mbar_wait(&mbar[2 + st], (empty_ph >> st) & 1u);
        empty_ph ^= (1u << st);
      }
      if constexpr (TMA) {
        if (pt == 0) {
          mbar_expect_tx(&mbar[st], 24576u);
          tma_load_3d(smB10 + st * 12288, &tmW1, smem_addr(&mbar[st]), 0, 4 * p0, e * 36 + q * 12);
          tma_load_3d(smB30 + st * 12288, &tmW3, smem_addr(&mbar[st]), 0, 4 * p0, e * 36 + q * 12);
        }
      }
      // 3 cp.async16/thread for MXFP4 smA (96 rows x 4 blocks = 384 / 128 = 3)
      // 16B XOR swizzle: r * 64 + 16 * (c ^ ((r >> 1) & 3)) -> 0 bank conflicts on ldsm4!
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        const int u = pt + it * 128, r = u >> 2, c = u & 3;
        const int sw = r * KCB + 16 * (c ^ ((r >> 1) & 3));
        cp_async16<H>(smA0 + st * 6144 + sw, a.xq + (size_t)stok[r] * (kDimP / 2) + ch * KCB + 16 * c,
                      r < rows, pol_x);
      }
      if constexpr (!TMA) {
        // 6 cp.async16/thread for smB1 and smB3 (12 n16 x 2 u x 32 lanes = 768 / 128 = 6)
#pragma unroll
        for (int it = 0; it < 6; ++it) {
          const int u = pt + it * 128;
          const int l = u & 31, uu = (u >> 5) & 1, ng = u >> 6;
          const int nq = q * 12 + ng;
          const size_t woff = (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + l) * 16 + (size_t)(p0 + uu) * 512;
          cp_async16<H>(smB10 + st * 12288 + u * 16, a.w.w1 + woff, true, pol_w);
          cp_async16<H>(smB30 + st * 12288 + u * 16, a.w.w3 + woff, true, pol_w);
        }
      }
      cp_async_commit();
      if (pt < M_TILE) {
        *reinterpret_cast<uint32_t*>(smS + st * 384 + pt * 4) =
            pt < rows ? *reinterpret_cast<const uint32_t*>(a.xs + (size_t)stok[pt] * kKB1P + ch * 4) : 0x7F7F7F7Fu;
      }
      for (int idx = pt; idx < 192; idx += 128) {
        const int ng = idx >> 4, uu = (idx >> 3) & 1, g8 = idx & 7;
        const int nq = q * 12 + ng, p = p0 + uu;
        uint32_t sw1, sw3;
        if constexpr (CS) {
          const uint32_t cbo = ((uint32_t)e * kT13P + nq) * kB13P;
          const uint32_t fl1 = sfl[ng * 6 + (p >> 5)];
          const uint32_t fl3 = sfl[ng * 6 + 3 + (p >> 5)];
          sw1 = ldg32_cs_scale_t<H, Compact>(
              fl1, 1u << (p & 31),
              Compact ? nullptr : (a.w.s1 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4),
              a.w.c1.code + cbo + p, a.w.s1 + g8 * 4, pol_w);
          sw3 = ldg32_cs_scale_t<H, Compact>(
              fl3, 1u << (p & 31),
              Compact ? nullptr : (a.w.s3 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4),
              a.w.c3.code + cbo + p, a.w.s3 + g8 * 4, pol_w);
          if (!(fl1 >> (p & 31) & 1u)) sw1 = ((sw1 >> g8) & 0x01010101u) + a.w.c1.base4;
          if (!(fl3 >> (p & 31) & 1u)) sw3 = ((sw3 >> g8) & 0x01010101u) + a.w.c3.base4;
        } else {
          sw1 = ldg32<H>(a.w.s1 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4, pol_w);
          sw3 = ldg32<H>(a.w.s3 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4, pol_w);
        }
        smS1[st * 192 + idx] = sw1;
        smS3[st * 192 + idx] = sw3;
      }
      cp_async_wait<0>();
      mbar_arrive(&mbar[st]);  // signal full[st]
    }
    return;
  }

  // ---- 12 Consumer Warps (384 threads) @ 152 regs ----
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n");
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mw = warp / 6, nw = warp % 6;
  const int mt = min(3, max(0, (rows - mw * 48 + 15) >> 4));
  const bool warp_active = (mt > 0), warp_full = (mt == 3);
  const uint32_t smA0 = smem_addr(smA);

  float acc1[3][4][4], acc3[3][4][4];
  if (warp_active) {
#pragma unroll
    for (int mi = 0; mi < 3; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc1[mi][j][0] = acc1[mi][j][1] = acc1[mi][j][2] = acc1[mi][j][3] = 0.f;
        acc3[mi][j][0] = acc3[mi][j][1] = acc3[mi][j][2] = acc3[mi][j][3] = 0.f;
      }
  }

  uint32_t full_ph = 0u;
#pragma unroll 1
  for (int ch = 0; ch < NCH; ++ch) {
    const int st = ch & 1;
    mbar_wait(&mbar[st], (full_ph >> st) & 1u);
    full_ph ^= (1u << st);
    if (warp_active) {
      const uint32_t A_st = smA0 + (uint32_t)(st * 6144);
      const uint8_t* S = smS + st * 384;
      const uint4* B1 = smB1 + st * 768;
      const uint4* B3 = smB3 + st * 768;
      const uint32_t* S1 = smS1 + st * 192;
      const uint32_t* S3 = smS3 + st * 192;
      const uint32_t sfa0_32 = *reinterpret_cast<const uint32_t*>(S + (mw * 48 + 0 + g + 8 * (lane & 1)) * 4);
      const uint32_t sfa1_32 =
          (mt > 1) ? *reinterpret_cast<const uint32_t*>(S + (mw * 48 + 16 + g + 8 * (lane & 1)) * 4) : 0x7F7F7F7Fu;
      const uint32_t sfa2_32 =
          (mt > 2) ? *reinterpret_cast<const uint32_t*>(S + (mw * 48 + 32 + g + 8 * (lane & 1)) * 4) : 0x7F7F7F7Fu;
      const int rl0 = mw * 48 + 0 + (lane & 15);
      const int rl1 = mw * 48 + 16 + (lane & 15);
      const int rl2 = mw * 48 + 32 + (lane & 15);

      auto run_step = [&](int u) {
        const int cl = 2 * u + (lane >> 4);
        const uint32_t sfa0 = u == 0 ? (sfa0_32 & 0xFFFFu) : (sfa0_32 >> 16);
        const uint32_t sfa1 = u == 0 ? (sfa1_32 & 0xFFFFu) : (sfa1_32 >> 16);
        const uint32_t sfa2 = u == 0 ? (sfa2_32 & 0xFFFFu) : (sfa2_32 >> 16);
        const uint4 w1_0 = B1[((2 * nw) * 2 + u) * 32 + lane];
        const uint4 w3_0 = B3[((2 * nw) * 2 + u) * 32 + lane];
        const uint4 w1_1 = B1[((2 * nw + 1) * 2 + u) * 32 + lane];
        const uint4 w3_1 = B3[((2 * nw + 1) * 2 + u) * 32 + lane];
        const uint32_t sw1_0 = S1[((2 * nw) * 2 + u) * 8 + g];
        const uint32_t sw3_0 = S3[((2 * nw) * 2 + u) * 8 + g];
        const uint32_t sw1_1 = S1[((2 * nw + 1) * 2 + u) * 8 + g];
        const uint32_t sw3_1 = S3[((2 * nw + 1) * 2 + u) * 8 + g];
        const uint32_t sb1_00 = sw1_0 & 0xFFFFu, sb1_01 = sw1_0 >> 16;
        const uint32_t sb3_00 = sw3_0 & 0xFFFFu, sb3_01 = sw3_0 >> 16;
        const uint32_t sb1_10 = sw1_1 & 0xFFFFu, sb1_11 = sw1_1 >> 16;
        const uint32_t sb3_10 = sw3_1 & 0xFFFFu, sb3_11 = sw3_1 >> 16;

        if (warp_full) {
          uint32_t a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
          ldsm4(A_st + rl0 * KCB + 16 * (cl ^ ((rl0 >> 1) & 3)), a00, a01, a02, a03);
          ldsm4(A_st + rl1 * KCB + 16 * (cl ^ ((rl1 >> 1) & 3)), a10, a11, a12, a13);
          ldsm4(A_st + rl2 * KCB + 16 * (cl ^ ((rl2 >> 1) & 3)), a20, a21, a22, a23);

          mma_mxf4_k64(acc1[0][0], a00, a01, a02, a03, w1_0.x, w1_0.y, sfa0, sb1_00);
          mma_mxf4_k64(acc1[1][0], a10, a11, a12, a13, w1_0.x, w1_0.y, sfa1, sb1_00);
          mma_mxf4_k64(acc1[2][0], a20, a21, a22, a23, w1_0.x, w1_0.y, sfa2, sb1_00);

          mma_mxf4_k64(acc3[0][0], a00, a01, a02, a03, w3_0.x, w3_0.y, sfa0, sb3_00);
          mma_mxf4_k64(acc3[1][0], a10, a11, a12, a13, w3_0.x, w3_0.y, sfa1, sb3_00);
          mma_mxf4_k64(acc3[2][0], a20, a21, a22, a23, w3_0.x, w3_0.y, sfa2, sb3_00);

          mma_mxf4_k64(acc1[0][1], a00, a01, a02, a03, w1_0.z, w1_0.w, sfa0, sb1_01);
          mma_mxf4_k64(acc1[1][1], a10, a11, a12, a13, w1_0.z, w1_0.w, sfa1, sb1_01);
          mma_mxf4_k64(acc1[2][1], a20, a21, a22, a23, w1_0.z, w1_0.w, sfa2, sb1_01);

          mma_mxf4_k64(acc3[0][1], a00, a01, a02, a03, w3_0.z, w3_0.w, sfa0, sb3_01);
          mma_mxf4_k64(acc3[1][1], a10, a11, a12, a13, w3_0.z, w3_0.w, sfa1, sb3_01);
          mma_mxf4_k64(acc3[2][1], a20, a21, a22, a23, w3_0.z, w3_0.w, sfa2, sb3_01);

          mma_mxf4_k64(acc1[0][2], a00, a01, a02, a03, w1_1.x, w1_1.y, sfa0, sb1_10);
          mma_mxf4_k64(acc1[1][2], a10, a11, a12, a13, w1_1.x, w1_1.y, sfa1, sb1_10);
          mma_mxf4_k64(acc1[2][2], a20, a21, a22, a23, w1_1.x, w1_1.y, sfa2, sb1_10);

          mma_mxf4_k64(acc3[0][2], a00, a01, a02, a03, w3_1.x, w3_1.y, sfa0, sb3_10);
          mma_mxf4_k64(acc3[1][2], a10, a11, a12, a13, w3_1.x, w3_1.y, sfa1, sb3_10);
          mma_mxf4_k64(acc3[2][2], a20, a21, a22, a23, w3_1.x, w3_1.y, sfa2, sb3_10);

          mma_mxf4_k64(acc1[0][3], a00, a01, a02, a03, w1_1.z, w1_1.w, sfa0, sb1_11);
          mma_mxf4_k64(acc1[1][3], a10, a11, a12, a13, w1_1.z, w1_1.w, sfa1, sb1_11);
          mma_mxf4_k64(acc1[2][3], a20, a21, a22, a23, w1_1.z, w1_1.w, sfa2, sb1_11);

          mma_mxf4_k64(acc3[0][3], a00, a01, a02, a03, w3_1.z, w3_1.w, sfa0, sb3_11);
          mma_mxf4_k64(acc3[1][3], a10, a11, a12, a13, w3_1.z, w3_1.w, sfa1, sb3_11);
          mma_mxf4_k64(acc3[2][3], a20, a21, a22, a23, w3_1.z, w3_1.w, sfa2, sb3_11);
        } else {
#pragma unroll
          for (int mi = 0; mi < 3; ++mi) {
            if (mi >= mt) break;
            const int rl = mw * 48 + mi * 16 + (lane & 15);
            uint32_t a0, a1, a2, a3;
            ldsm4(A_st + rl * KCB + 16 * (cl ^ ((rl >> 1) & 3)), a0, a1, a2, a3);
            const uint32_t sfa = mi == 0 ? sfa0 : (mi == 1 ? sfa1 : sfa2);
            mma_mxf4_k64(acc1[mi][0], a0, a1, a2, a3, w1_0.x, w1_0.y, sfa, sb1_00);
            mma_mxf4_k64(acc3[mi][0], a0, a1, a2, a3, w3_0.x, w3_0.y, sfa, sb3_00);
            mma_mxf4_k64(acc1[mi][1], a0, a1, a2, a3, w1_0.z, w1_0.w, sfa, sb1_01);
            mma_mxf4_k64(acc3[mi][1], a0, a1, a2, a3, w3_0.z, w3_0.w, sfa, sb3_01);
            mma_mxf4_k64(acc1[mi][2], a0, a1, a2, a3, w1_1.x, w1_1.y, sfa, sb1_10);
            mma_mxf4_k64(acc3[mi][2], a0, a1, a2, a3, w3_1.x, w3_1.y, sfa, sb3_10);
            mma_mxf4_k64(acc1[mi][3], a0, a1, a2, a3, w1_1.z, w1_1.w, sfa, sb1_11);
            mma_mxf4_k64(acc3[mi][3], a0, a1, a2, a3, w3_1.z, w3_1.w, sfa, sb3_11);
          }
        }
      };
      run_step(0);
      run_step(1);
    }
    mbar_arrive(&mbar[2 + st]);  // signal empty[st]
  }

  // Consumer-only barrier before reusing smA/smB1/smB3 as sH (producer warps have already exited).
  asm volatile("barrier.sync 2, 384;\n" ::: "memory");
  if (warp_active) {
#pragma unroll
    for (int mi = 0; mi < 3; ++mi) {
      if (mi >= mt) break;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int r = mw * 48 + mi * 16 + g + 8 * hr;
          if (r >= rows) continue;
          const int col = nw * 32 + ni * 8 + 2 * t;
          const float rw = srw[r];
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc1[mi][ni][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc3[mi][ni][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sH[r * 200 + col]) = pack_bf16x2(v[0], v[1]);
        }
    }
  }
  asm volatile("barrier.sync 2, 384;\n" ::: "memory");
  for (int u = warp; u < rows * 6; u += 12) {
    const int r = u / 6, jb = u % 6;
    const float v = bf2f(sH[r * 200 + 32 * jb + lane]);
    warp_quant_mxf4_perm(v, reinterpret_cast<uint32_t*>(a.hq + (size_t)(base + r) * (kInterP / 2) + q * 96 + 16 * jb),
                         a.hs + (size_t)(base + r) * kKB2P + q * 6 + jb);
  }
}

void launch_up_96x192_fp4(MoePArgs a, const MoePWs& b, int M, int E, bool h, bool cs, cudaStream_t st) {
  static int4* s_tiles96 = nullptr;
  static int* s_ntiles96 = nullptr;
  static size_t s_cap96 = 0;
  const size_t P = (size_t)M * kTopK, maxt96 = (size_t)E + P / 96 + 1;
  if (maxt96 > s_cap96) {
    if (s_tiles96) cudaFree(s_tiles96);
    if (s_ntiles96) cudaFree(s_ntiles96);
    CUDA_CHECK(cudaMalloc(&s_tiles96, maxt96 * 16));
    CUDA_CHECK(cudaMalloc(&s_ntiles96, 4));
    s_cap96 = maxt96;
  }
  launch_pdl(k_moe_prep_96, dim3(1), dim3(1024), 0, st, true, b.off, E, s_tiles96, s_ntiles96, (uint32_t*)nullptr);
  static const bool pf_tma = !std::getenv("DSGB10_PF_TMA") || std::atoi(std::getenv("DSGB10_PF_TMA")) != 0;
  CUtensorMap tmW1{}, tmW3{};
  const bool use_tma = pf_tma && get_l3_tmap(a.w.w1, E, 36, kP1P, 8u, 12u, tmW1) &&
                       get_l3_tmap(a.w.w3, E, 36, kP1P, 8u, 12u, tmW3);
  using K = void (*)(MoePArgs, const int4*, const int*, CUtensorMap, CUtensorMap);
  const int cs_mode = !cs ? 0 : ((a.w.c1.compact && a.w.c3.compact) ? 2 : 1);
  static const K ks[2][2][3] = {
      {{k_moe_up_96x192_fp4<false, false, false, false>, k_moe_up_96x192_fp4<false, true, false, false>,
        k_moe_up_96x192_fp4<false, true, false, true>},
       {k_moe_up_96x192_fp4<true, false, false, false>, k_moe_up_96x192_fp4<true, true, false, false>,
        k_moe_up_96x192_fp4<true, true, false, true>}},
      {{k_moe_up_96x192_fp4<false, false, true, false>, k_moe_up_96x192_fp4<false, true, true, false>,
        k_moe_up_96x192_fp4<false, true, true, true>},
       {k_moe_up_96x192_fp4<true, false, true, false>, k_moe_up_96x192_fp4<true, true, true, false>,
        k_moe_up_96x192_fp4<true, true, true, true>}},
  };
  K fn = ks[use_tma][h][cs_mode];
  static bool smem_set[2][2][3] = {};
  if (!smem_set[use_tma][h][cs_mode]) {
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kUp96Fp4Smem));
    smem_set[use_tma][h][cs_mode] = true;
  }
  launch_pdl(fn, dim3(kInterP / 192, (unsigned)maxt96), dim3(512), kUp96Fp4Smem, st, true, a, s_tiles96, s_ntiles96,
             tmW1, tmW3);
}

// ============================================================================
// Wave 33A: Persistent 1-CTA/SM 4-Stage K64 Warp-Specialized TMA W1/W3 Prefill
//   (DSGB10_PF_UP_TMA_PIPE=1, 100% 0-ULP bit-identical hq/hs to k_moe_up_96x192_fp4)
//   - 12 Consumer warps (152 regs): mma_mxf4_k64 + ZERO-SMEM register-only MXFP4 epilogue
//   -  3 Loader warps   ( 56 regs): round-robin across 4 K64 stages (up to 2 in flight/loader)
//   -  1 Scout warp     ( 56 regs): claims next (tile, q), prefetches xq, streams K512 scale runs
//   - 3*152 + 56 = 512 regs/sub-core (exact SM121a fit), SmemUpPipe = 94,496 B <= 99 KiB
// ============================================================================
struct alignas(128) SmemUpPipe {
  struct Stage {
    uint8_t a[96 * 32];    // 3,072 B (K64 MXFP4, XOR swizzle r*32 + 16*(c ^ ((r>>2)&1)))
    uint4 b1[12 * 32];     // 6,144 B (TMA box {128B, 4, 12}, 128B aligned)
    uint4 b3[12 * 32];     // 6,144 B (TMA box {128B, 4, 12}, 128B aligned)
  };
  Stage st[4];             // 61,440 B

  struct Run {             // 1 K512 run = 8 K64 steps (10 runs per tile)
    uint4 xsc[96];         // 1,536 B (96 rows * 16 scale bytes)
    uint32_t s1[8][96];    // 3,072 B (8 p-steps * 12 ng * 8 g8)
    uint32_t s3[8][96];    // 3,072 B
  };
  Run run[4];              // 30,720 B

  struct Job {
    int e, base, rows, ecnt, q;
    int pad[3];
    int stok[96];          // 384 B
    float srw[96];         // 384 B
    uint32_t sfl[72];      // 288 B (12 ng * 6 flag words)
  };
  Job job[2];              // 2,176 B

  alignas(8) uint64_t full[4];       // loader(32) + TMA expect_tx(1) = 33 -> consumers
  alignas(8) uint64_t empty[4];      // consumers(384) -> loaders
  alignas(8) uint64_t job_full[2];   // scout(32) -> loaders + consumers
  alignas(8) uint64_t job_empty[2];  // consumers(384) + loaders(96) = 480 -> scout
  alignas(8) uint64_t run_full[4];   // scout(32) -> consumers
  alignas(8) uint64_t run_empty[4];  // consumers(384) -> scout
};
static_assert(sizeof(SmemUpPipe) <= 101376, "SmemUpPipe must fit <= 99 KiB on SM121a");
static_assert(sizeof(SmemUpPipe::Stage) % 128 == 0, "SmemUpPipe::Stage 128B aligned");
static_assert(offsetof(SmemUpPipe::Stage, b1) % 128 == 0, "b1 128B aligned");
static_assert(offsetof(SmemUpPipe::Stage, b3) % 128 == 0, "b3 128B aligned");

template <bool H, bool CS, bool Compact>
__global__ __launch_bounds__(512, 1) void k_moe_up_96x192_pipe_fp4(
    MoePArgs a, const int4* __restrict__ tiles96, const int* __restrict__ ntiles96,
    uint32_t* __restrict__ ticket, const __grid_constant__ CUtensorMap tmW1,
    const __grid_constant__ CUtensorMap tmW3) {
  constexpr int M_TILE = 96, KCB = 32, NS = 4, NRUNS = 10, NRING = 4, NLOADERS = 3;
  extern __shared__ __align__(128) uint8_t dsm[];
  SmemUpPipe& sm = *reinterpret_cast<SmemUpPipe*>(dsm);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      mbar_init(&sm.full[s], 33u);    // 32 loader threads + 1 expect_tx arrival
      mbar_init(&sm.empty[s], 384u);  // 12 consumer warps
    }
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      mbar_init(&sm.job_full[s], 32u);    // 1 scout warp
      mbar_init(&sm.job_empty[s], 480u);  // 12 consumer warps (384) + 3 loader warps (96)
    }
#pragma unroll
    for (int s = 0; s < NRING; ++s) {
      mbar_init(&sm.run_full[s], 32u);    // 1 scout warp
      mbar_init(&sm.run_empty[s], 384u);  // 12 consumer warps
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();

  if (tid >= 384) {
    // Warpgroup 3 (3 loader warps + 1 scout warp) must ALL execute the same setmaxnreg before splitting!
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n");

    if (tid >= 480) {
      // ========================== SCOUT WARP (warp 15) ==========================
      const uint32_t total_work = (uint32_t)(*ntiles96) * 3u;
      const uint64_t pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
      uint32_t runs = 0u;
#pragma unroll 1
      for (uint32_t jn = 0u;; ++jn) {
        const uint32_t js = jn & 1u;
        if (jn >= 2u) mbar_wait(&sm.job_empty[js], ((jn >> 1) - 1u) & 1u);
        SmemUpPipe::Job& jb = sm.job[js];
        if (lane == 0) {
          const uint32_t wid = atomicAdd(ticket, 1u);
          if (wid < total_work) {
            const int4 te = __ldg(tiles96 + (wid / 3u));
            jb.e = te.x;
            jb.base = te.y;
            jb.rows = te.z;
            jb.ecnt = te.w;
            jb.q = (int)(wid % 3u);
          } else {
            jb.e = -1;
            jb.rows = 0;
            jb.q = 0;
          }
        }
        __syncwarp();
        const int e = jb.e, base = jb.base, rows = jb.rows, ecnt = jb.ecnt, q = jb.q;
        if (e >= 0) {
#pragma unroll
          for (int i = 0; i < 3; ++i) {
            const int r = lane + i * 32;
            const bool in = r < rows;
            jb.stok[r] = in ? __ldg(a.perm_tok + base + r) : 0;
            jb.srw[r] = in ? __ldg(a.perm_w + base + r) : 0.f;
          }
          if constexpr (CS) {
            for (int idx = lane; idx < 72; idx += 32) {
              const int ng = idx / 6, f = idx % 6;
              const uint32_t cbo = ((uint32_t)e * kT13P + (q * 12 + ng)) * kB13P;
              jb.sfl[idx] = __ldg((f < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + f % 3);
            }
          }
        }
        __syncwarp();
        mbar_arrive(&sm.job_full[js]);
        if (e < 0) return;

        const uint64_t pol_w = l2_policy((a.l2 & 1) && ecnt <= M_TILE);
        const int pf_r = lane * 3 + q;
        const bool do_xpf = pf_r < rows;
        const uint8_t* const xpf_row = do_xpf ? (a.xq + (size_t)jb.stok[pf_r] * (kDimP / 2)) : nullptr;

#pragma unroll 1
        for (int w = 0; w < NRUNS; ++w, ++runs) {
          const uint32_t rq = runs & 3u, ruse = runs >> 2;
          if (ruse) mbar_wait(&sm.run_empty[rq], (ruse - 1u) & 1u);

          // Prefetch K512 activation slice (256 B = 2 cache lines) for this tile's rows into L2
          if (xpf_row) {
            prefetch_l2_g(xpf_row + w * 256);
            prefetch_l2_g(xpf_row + w * 256 + 128);
          }

          // Stream 96 rows x 16 B of x-scales (K512) via cp.async16
#pragma unroll
          for (int i = 0; i < 3; ++i) {
            const int r = lane + i * 32;
            cp_async16<H>(smem_addr(&sm.run[rq].xsc[r]),
                          a.xs + (size_t)jb.stok[r] * kKB1P + w * 16, r < rows, pol_x);
          }
          cp_async_commit();

          // Decode W1/W3 scales for all 8 K64 steps (96 (ng, uu) pairs -> 3 per lane!)
          if constexpr (CS && Compact) {
            const uint32_t base4_1 = a.w.c1.base4;
            const uint32_t base4_3 = a.w.c3.base4;
#pragma unroll
            for (int it = 0; it < 3; ++it) {
              const int u96 = lane + it * 32;
              const int ng = u96 >> 3, uu = u96 & 7;
              const int nq = q * 12 + ng, p = w * 8 + uu;
              const uint32_t cbo = ((uint32_t)e * kT13P + nq) * kB13P;
              const uint32_t fl1 = jb.sfl[ng * 6 + (p >> 5)];
              const uint32_t fl3 = jb.sfl[ng * 6 + 3 + (p >> 5)];
              const uint32_t bit = 1u << (p & 31);
              const uint32_t c1 = ldg32<H>(a.w.c1.code + cbo + p, pol_w);
              const uint32_t c3 = ldg32<H>(a.w.c3.code + cbo + p, pol_w);
              uint32_t* dst1 = &sm.run[rq].s1[uu][ng * 8];
              uint32_t* dst3 = &sm.run[rq].s3[uu][ng * 8];
              if (!(fl1 & bit)) {
#pragma unroll
                for (int g8 = 0; g8 < 8; ++g8) dst1[g8] = ((c1 >> g8) & 0x01010101u) + base4_1;
              } else {
                const uint8_t* ep1 = a.w.s1 + (size_t)c1;
#pragma unroll
                for (int g8 = 0; g8 < 8; ++g8) dst1[g8] = ldg32<H>(ep1 + g8 * 4, pol_w);
              }
              if (!(fl3 & bit)) {
#pragma unroll
                for (int g8 = 0; g8 < 8; ++g8) dst3[g8] = ((c3 >> g8) & 0x01010101u) + base4_3;
              } else {
                const uint8_t* ep3 = a.w.s3 + (size_t)c3;
#pragma unroll
                for (int g8 = 0; g8 < 8; ++g8) dst3[g8] = ldg32<H>(ep3 + g8 * 4, pol_w);
              }
            }
          } else {
            for (int idx = lane; idx < 8 * 96; idx += 32) {
              const int uu = idx / 96, rem = idx % 96;
              const int ng = rem >> 3, g8 = rem & 7;
              const int nq = q * 12 + ng, p = w * 8 + uu;
              uint32_t sw1, sw3;
              if constexpr (CS) {
                const uint32_t cbo = ((uint32_t)e * kT13P + nq) * kB13P;
                const uint32_t fl1 = jb.sfl[ng * 6 + (p >> 5)];
                const uint32_t fl3 = jb.sfl[ng * 6 + 3 + (p >> 5)];
                sw1 = ldg32_cs_scale_t<H, false>(
                    fl1, 1u << (p & 31),
                    a.w.s1 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4,
                    a.w.c1.code + cbo + p, a.w.s1 + g8 * 4, pol_w);
                sw3 = ldg32_cs_scale_t<H, false>(
                    fl3, 1u << (p & 31),
                    a.w.s3 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4,
                    a.w.c3.code + cbo + p, a.w.s3 + g8 * 4, pol_w);
                if (!(fl1 >> (p & 31) & 1u)) sw1 = ((sw1 >> g8) & 0x01010101u) + a.w.c1.base4;
                if (!(fl3 >> (p & 31) & 1u)) sw3 = ((sw3 >> g8) & 0x01010101u) + a.w.c3.base4;
              } else {
                sw1 = ldg32<H>(a.w.s1 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4, pol_w);
                sw3 = ldg32<H>(a.w.s3 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4, pol_w);
              }
              sm.run[rq].s1[uu][rem] = sw1;
              sm.run[rq].s3[uu][rem] = sw3;
            }
          }
          cp_async_wait<0>();
          mbar_arrive(&sm.run_full[rq]);
        }
      }
    }

    // ========================== 3 LOADER WARPS (warps 12..14) ==========================
    const uint32_t lid = (uint32_t)(tid - 384) >> 5;
    const uint64_t pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
    // Global K64 step counters for this loader: gi = next to issue, ga = oldest in-flight to publish
    uint32_t gi = lid, ga = lid;
    uint32_t jn_i = 0u, jn_a = 0u;
    int ks_i = (int)lid, ks_a = (int)lid;
    bool fresh = true, drained = false;

#pragma unroll 1
    for (;;) {
      bool can_issue = false;
      if (!drained && gi - ga < 2u * NLOADERS) {
        if (fresh) {
          const uint32_t js = jn_i & 1u, jph = (jn_i >> 1) & 1u;
          bool jready = false;
          if (gi == ga) {
            mbar_wait(&sm.job_full[js], jph);
            jready = true;
          } else {
            jready = mbar_try_wait(&sm.job_full[js], jph);
          }
          if (jready) {
            fresh = false;
            drained = sm.job[js].e < 0;
          }
        }
        if (!fresh && !drained) {
          const uint32_t st_i = gi & 3u, use_i = gi >> 2;
          if (use_i == 0u) {
            can_issue = true;
          } else if (gi == ga) {
            mbar_wait(&sm.empty[st_i], (use_i - 1u) & 1u);
            can_issue = true;
          } else {
            can_issue = mbar_try_wait(&sm.empty[st_i], (use_i - 1u) & 1u);
          }
        }
      }

      if (can_issue) {
        const uint32_t st_i = gi & 3u;
        const SmemUpPipe::Job& jb = sm.job[jn_i & 1u];
        const int e = jb.e, q = jb.q, rows = jb.rows, ecnt = jb.ecnt;
        const uint64_t pol_w = l2_policy((a.l2 & 1) && ecnt <= M_TILE);
        if (lane == 0) {
          mbar_expect_tx(&sm.full[st_i], 12288u);
          tma_load_3d_hint_p<H>(smem_addr(sm.st[st_i].b1), &tmW1, smem_addr(&sm.full[st_i]), 0, 4 * ks_i,
                              e * 36 + q * 12, pol_w);
          tma_load_3d_hint_p<H>(smem_addr(sm.st[st_i].b3), &tmW3, smem_addr(&sm.full[st_i]), 0, 4 * ks_i,
                              e * 36 + q * 12, pol_w);
        }
        const uint32_t smA_dst = smem_addr(sm.st[st_i].a);
#pragma unroll
        for (int it = 0; it < 6; ++it) {
          const int u = lane + it * 32;  // 0..191 (96 rows * 2 16B chunks)
          const int r = u >> 1, c = u & 1;
          const int sw = r * KCB + 16 * (c ^ ((r >> 2) & 1));
          cp_async16<H>(smA_dst + sw, a.xq + (size_t)jb.stok[r] * (kDimP / 2) + ks_i * KCB + 16 * c,
                        r < rows, pol_x);
        }
        cp_async_commit();
        gi += NLOADERS;
        ks_i += NLOADERS;
        if (ks_i >= kP1P) {
          ks_i -= kP1P;
          ++jn_i;
          fresh = true;
        }
      }

      if (ga < gi) {
        // If we have 2 in flight (gi - ga == 2*NLOADERS) or couldn't issue a 2nd, publish oldest ga
        const bool two_in_flight = (gi - ga) >= 2u * NLOADERS;
        if (two_in_flight) {
          cp_async_wait<1>();
        } else if (!can_issue) {
          cp_async_wait<0>();
        } else {
          continue;  // just issued 1st stage from idle, try issuing 2nd before waiting!
        }
        mbar_arrive(&sm.full[ga & 3u]);
        ga += NLOADERS;
        ks_a += NLOADERS;
        if (ks_a >= kP1P) {
          mbar_arrive(&sm.job_empty[jn_a & 1u]);
          ks_a -= kP1P;
          ++jn_a;
        }
      } else if (drained) {
        return;
      }
    }
  }

  // ========================== 12 CONSUMER WARPS (warps 0..11) ==========================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n");
  const int warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int mw = warp / 6, nw = warp % 6;
  const int rl0 = mw * 48 + (lane & 15);
  const int cl = lane >> 4;
  const int sw0 = rl0 * KCB + 16 * (cl ^ ((rl0 >> 2) & 1));
  const uint64_t pol_hq = l2_policy(1);
  const bool hq_ef = (a.l2 & 8) != 0;

  uint32_t gstep = 0u, grun = 0u;
#pragma unroll 1
  for (uint32_t jn = 0u;; ++jn) {
    const uint32_t js = jn & 1u;
    mbar_wait(&sm.job_full[js], (jn >> 1) & 1u);
    const SmemUpPipe::Job& jb = sm.job[js];
    const int e = jb.e;
    if (e < 0) return;

    const int base = jb.base, rows = jb.rows, q = jb.q;
    const int mt = min(3, max(0, (rows - mw * 48 + 15) >> 4));
    const bool warp_active = (mt > 0), warp_full = (mt == 3);

    float acc1[3][4][4], acc3[3][4][4];
    if (warp_active) {
#pragma unroll
      for (int mi = 0; mi < 3; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc1[mi][j][0] = acc1[mi][j][1] = acc1[mi][j][2] = acc1[mi][j][3] = 0.f;
          acc3[mi][j][0] = acc3[mi][j][1] = acc3[mi][j][2] = acc3[mi][j][3] = 0.f;
        }
    }

#pragma unroll 1
    for (int w = 0; w < NRUNS; ++w, ++grun) {
      const uint32_t rq = grun & 3u, rph = (grun >> 2) & 1u;
      mbar_wait(&sm.run_full[rq], rph);
      const uint16_t* xsc_u16 = reinterpret_cast<const uint16_t*>(&sm.run[rq].xsc[0]);
      const int r_sfa0 = mw * 48 + g + 8 * (lane & 1);

#pragma unroll 1
      for (int uu = 0; uu < 8; ++uu, ++gstep) {
        const uint32_t st_c = gstep & 3u, sph = (gstep >> 2) & 1u;
        mbar_wait(&sm.full[st_c], sph);
        if (warp_active) {
          const uint32_t A_st = smem_addr(sm.st[st_c].a);
          const uint4* B1 = sm.st[st_c].b1;
          const uint4* B3 = sm.st[st_c].b3;
          const uint32_t* S1 = sm.run[rq].s1[uu];
          const uint32_t* S3 = sm.run[rq].s3[uu];

          const uint32_t sfa0 = xsc_u16[r_sfa0 * 8 + uu];
          const uint32_t sfa1 = (mt > 1) ? xsc_u16[(r_sfa0 + 16) * 8 + uu] : 0x7F7Fu;
          const uint32_t sfa2 = (mt > 2) ? xsc_u16[(r_sfa0 + 32) * 8 + uu] : 0x7F7Fu;

          const uint4 w1_0 = B1[(2 * nw) * 32 + lane];
          const uint4 w3_0 = B3[(2 * nw) * 32 + lane];
          const uint4 w1_1 = B1[(2 * nw + 1) * 32 + lane];
          const uint4 w3_1 = B3[(2 * nw + 1) * 32 + lane];
          const uint32_t sw1_0 = S1[(2 * nw) * 8 + g];
          const uint32_t sw3_0 = S3[(2 * nw) * 8 + g];
          const uint32_t sw1_1 = S1[(2 * nw + 1) * 8 + g];
          const uint32_t sw3_1 = S3[(2 * nw + 1) * 8 + g];
          const uint32_t sb1_00 = sw1_0 & 0xFFFFu, sb1_01 = sw1_0 >> 16;
          const uint32_t sb3_00 = sw3_0 & 0xFFFFu, sb3_01 = sw3_0 >> 16;
          const uint32_t sb1_10 = sw1_1 & 0xFFFFu, sb1_11 = sw1_1 >> 16;
          const uint32_t sb3_10 = sw3_1 & 0xFFFFu, sb3_11 = sw3_1 >> 16;

          if (warp_full) {
            uint32_t a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
            ldsm4(A_st + sw0, a00, a01, a02, a03);
            ldsm4(A_st + sw0 + 16 * KCB, a10, a11, a12, a13);
            ldsm4(A_st + sw0 + 32 * KCB, a20, a21, a22, a23);

            mma_mxf4_k64(acc1[0][0], a00, a01, a02, a03, w1_0.x, w1_0.y, sfa0, sb1_00);
            mma_mxf4_k64(acc1[1][0], a10, a11, a12, a13, w1_0.x, w1_0.y, sfa1, sb1_00);
            mma_mxf4_k64(acc1[2][0], a20, a21, a22, a23, w1_0.x, w1_0.y, sfa2, sb1_00);

            mma_mxf4_k64(acc3[0][0], a00, a01, a02, a03, w3_0.x, w3_0.y, sfa0, sb3_00);
            mma_mxf4_k64(acc3[1][0], a10, a11, a12, a13, w3_0.x, w3_0.y, sfa1, sb3_00);
            mma_mxf4_k64(acc3[2][0], a20, a21, a22, a23, w3_0.x, w3_0.y, sfa2, sb3_00);

            mma_mxf4_k64(acc1[0][1], a00, a01, a02, a03, w1_0.z, w1_0.w, sfa0, sb1_01);
            mma_mxf4_k64(acc1[1][1], a10, a11, a12, a13, w1_0.z, w1_0.w, sfa1, sb1_01);
            mma_mxf4_k64(acc1[2][1], a20, a21, a22, a23, w1_0.z, w1_0.w, sfa2, sb1_01);

            mma_mxf4_k64(acc3[0][1], a00, a01, a02, a03, w3_0.z, w3_0.w, sfa0, sb3_01);
            mma_mxf4_k64(acc3[1][1], a10, a11, a12, a13, w3_0.z, w3_0.w, sfa1, sb3_01);
            mma_mxf4_k64(acc3[2][1], a20, a21, a22, a23, w3_0.z, w3_0.w, sfa2, sb3_01);

            mma_mxf4_k64(acc1[0][2], a00, a01, a02, a03, w1_1.x, w1_1.y, sfa0, sb1_10);
            mma_mxf4_k64(acc1[1][2], a10, a11, a12, a13, w1_1.x, w1_1.y, sfa1, sb1_10);
            mma_mxf4_k64(acc1[2][2], a20, a21, a22, a23, w1_1.x, w1_1.y, sfa2, sb1_10);

            mma_mxf4_k64(acc3[0][2], a00, a01, a02, a03, w3_1.x, w3_1.y, sfa0, sb3_10);
            mma_mxf4_k64(acc3[1][2], a10, a11, a12, a13, w3_1.x, w3_1.y, sfa1, sb3_10);
            mma_mxf4_k64(acc3[2][2], a20, a21, a22, a23, w3_1.x, w3_1.y, sfa2, sb3_10);

            mma_mxf4_k64(acc1[0][3], a00, a01, a02, a03, w1_1.z, w1_1.w, sfa0, sb1_11);
            mma_mxf4_k64(acc1[1][3], a10, a11, a12, a13, w1_1.z, w1_1.w, sfa1, sb1_11);
            mma_mxf4_k64(acc1[2][3], a20, a21, a22, a23, w1_1.z, w1_1.w, sfa2, sb1_11);

            mma_mxf4_k64(acc3[0][3], a00, a01, a02, a03, w3_1.z, w3_1.w, sfa0, sb3_11);
            mma_mxf4_k64(acc3[1][3], a10, a11, a12, a13, w3_1.z, w3_1.w, sfa1, sb3_11);
            mma_mxf4_k64(acc3[2][3], a20, a21, a22, a23, w3_1.z, w3_1.w, sfa2, sb3_11);
          } else {
#pragma unroll
            for (int mi = 0; mi < 3; ++mi) {
              if (mi >= mt) break;
              const int sw = sw0 + mi * (16 * KCB);
              uint32_t a0, a1, a2, a3;
              ldsm4(A_st + sw, a0, a1, a2, a3);
              const uint32_t sfa = mi == 0 ? sfa0 : (mi == 1 ? sfa1 : sfa2);
              mma_mxf4_k64(acc1[mi][0], a0, a1, a2, a3, w1_0.x, w1_0.y, sfa, sb1_00);
              mma_mxf4_k64(acc3[mi][0], a0, a1, a2, a3, w3_0.x, w3_0.y, sfa, sb3_00);
              mma_mxf4_k64(acc1[mi][1], a0, a1, a2, a3, w1_0.z, w1_0.w, sfa, sb1_01);
              mma_mxf4_k64(acc3[mi][1], a0, a1, a2, a3, w3_0.z, w3_0.w, sfa, sb3_01);
              mma_mxf4_k64(acc1[mi][2], a0, a1, a2, a3, w1_1.x, w1_1.y, sfa, sb1_10);
              mma_mxf4_k64(acc3[mi][2], a0, a1, a2, a3, w3_1.x, w3_1.y, sfa, sb3_10);
              mma_mxf4_k64(acc1[mi][3], a0, a1, a2, a3, w1_1.z, w1_1.w, sfa, sb1_11);
              mma_mxf4_k64(acc3[mi][3], a0, a1, a2, a3, w3_1.z, w3_1.w, sfa, sb3_11);
            }
          }
        }
        mbar_arrive(&sm.empty[st_c]);
      }
      mbar_arrive(&sm.run_empty[rq]);
    }

    // ZERO-SMEM, ZERO-BARRIER register-only MXFP4 epilogue (100% bit-identical to sH + warp_quant_mxf4_perm!)
    // Loaders are ALREADY TMA-filling the next tile into sm.st[0..3] concurrently!
    if (warp_active) {
      const int quad_base = lane & ~3;
#pragma unroll
      for (int mi = 0; mi < 3; ++mi) {
        if (mi >= mt) break;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int r = mw * 48 + mi * 16 + g + 8 * hr;
          const bool in_row = r < rows;
          const float rw = in_row ? jb.srw[r] : 0.f;
          float v[4][2];
          float am = 0.f;
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const float gt = __bfloat162float(__float2bfloat16_rn(acc1[mi][ni][2 * hr + j]));
              const float up = __bfloat162float(__float2bfloat16_rn(acc3[mi][ni][2 * hr + j]));
              const float sv = __bfloat162float(__float2bfloat16_rn(rw * swiglu(gt, up)));
              v[ni][j] = sv;
              am = fmaxf(am, fabsf(sv));
            }
          }
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
          const uint32_t ex = act_scale_byte_fp4(am);
          const float inv = __uint_as_float((254u - ex) << 23);
          const uint32_t b0 = e2m1x2_pack(v[0][0] * inv, v[0][1] * inv);
          const uint32_t b1 = e2m1x2_pack(v[1][0] * inv, v[1][1] * inv);
          const uint32_t b2 = e2m1x2_pack(v[2][0] * inv, v[2][1] * inv);
          const uint32_t b3 = e2m1x2_pack(v[3][0] * inv, v[3][1] * inv);
          const uint32_t own = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
          const uint32_t w0 = __shfl_sync(0xffffffffu, own, quad_base + 0);
          const uint32_t w1 = __shfl_sync(0xffffffffu, own, quad_base + 1);
          const uint32_t w2 = __shfl_sync(0xffffffffu, own, quad_base + 2);
          const uint32_t w3 = __shfl_sync(0xffffffffu, own, quad_base + 3);
          if (t == 0 && in_row) {
            const uint32_t lo01 = __byte_perm(w0, w1, 0x5140u);
            const uint32_t lo23 = __byte_perm(w2, w3, 0x5140u);
            const uint32_t hi01 = __byte_perm(w0, w1, 0x7362u);
            const uint32_t hi23 = __byte_perm(w2, w3, 0x7362u);
            const uint4 out4 = make_uint4(__byte_perm(lo01, lo23, 0x5410u), __byte_perm(lo01, lo23, 0x7632u),
                                          __byte_perm(hi01, hi23, 0x5410u), __byte_perm(hi01, hi23, 0x7632u));
            uint4* hq_p = reinterpret_cast<uint4*>(a.hq + (size_t)(base + r) * (kInterP / 2) + q * 96 + 16 * nw);
            uint8_t* hs_p = a.hs + (size_t)(base + r) * kKB2P + q * 6 + nw;
            if (hq_ef) {
              st_u4_ef(hq_p, out4, pol_hq);
              st_u8_ef(hs_p, (uint8_t)ex, pol_hq);
            } else {
              *hq_p = out4;
              *hs_p = (uint8_t)ex;
            }
          }
        }
      }
    }
    mbar_arrive(&sm.job_empty[js]);
  }
}

void launch_up_96x192_pipe_fp4(MoePArgs a, const MoePWs& b, int M, int E, bool h, bool cs, cudaStream_t st) {
  static int4* s_tiles96 = nullptr;
  static int* s_ntiles96 = nullptr;
  static uint32_t* s_ticket = nullptr;
  static size_t s_cap96 = 0;
  static int s_num_sms = 0;
  if (s_num_sms == 0) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&s_num_sms, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaMalloc(&s_ticket, 4));
  }
  const size_t P = (size_t)M * kTopK, maxt96 = (size_t)E + P / 96 + 1;
  if (maxt96 > s_cap96) {
    if (s_tiles96) cudaFree(s_tiles96);
    if (s_ntiles96) cudaFree(s_ntiles96);
    CUDA_CHECK(cudaMalloc(&s_tiles96, maxt96 * 16));
    CUDA_CHECK(cudaMalloc(&s_ntiles96, 4));
    s_cap96 = maxt96;
  }
  CUtensorMap tmW1{}, tmW3{};
  const bool use_tma = get_l3_tmap(a.w.w1, E, 36, kP1P, 4u, 12u, tmW1) &&
                       get_l3_tmap(a.w.w3, E, 36, kP1P, 4u, 12u, tmW3);
  if (!use_tma) {
    launch_up_96x192_fp4(a, b, M, E, h, cs, st);
    return;
  }
  launch_pdl(k_moe_prep_96, dim3(1), dim3(1024), 0, st, true, b.off, E, s_tiles96, s_ntiles96, s_ticket);
  using K = void (*)(MoePArgs, const int4*, const int*, uint32_t*, CUtensorMap, CUtensorMap);
  const int cs_mode = !cs ? 0 : ((a.w.c1.compact && a.w.c3.compact) ? 2 : 1);
  static const K ks[2][3] = {
      {k_moe_up_96x192_pipe_fp4<false, false, false>, k_moe_up_96x192_pipe_fp4<false, true, false>,
       k_moe_up_96x192_pipe_fp4<false, true, true>},
      {k_moe_up_96x192_pipe_fp4<true, false, false>, k_moe_up_96x192_pipe_fp4<true, true, false>,
       k_moe_up_96x192_pipe_fp4<true, true, true>},
  };
  K fn = ks[h][cs_mode];
  static bool smem_set[2][3] = {};
  if (!smem_set[h][cs_mode]) {
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SmemUpPipe)));
    smem_set[h][cs_mode] = true;
  }
  launch_pdl(fn, dim3((unsigned)s_num_sms), dim3(512), (int)sizeof(SmemUpPipe), st, true, a, s_tiles96, s_ntiles96,
             s_ticket, tmW1, tmW3);
}

// ---- PF10B: Full-N 32x576x64 MXFP4xMXFP4 Up+SwiGLU (DSGB10_PF_UP_32X576=1, 100% 0-ULP, STACK:0) ----
// Cuts xq4+xs4 random gathers 3x (18x -> 6x per token) to defeat the 24 MiB L2 cliff at M=12K/16K.

template <bool H>
__device__ __forceinline__ void tma_load_3d_hint(uint32_t smem_dst, const CUtensorMap* tmap, uint32_t mbar_addr,
                                                 int32_t c0, int32_t c1, int32_t c2, uint64_t pol) {
  if constexpr (H) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
        :
        : "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1), "r"(c2), "l"(pol)
        : "memory");
  } else {
    tma_load_3d(smem_dst, tmap, mbar_addr, c0, c1, c2);
  }
}

static bool get_l3_tmap_up32(const void* ptr, int E, int T_per_e, int P_steps, uint32_t box_k4, uint32_t box_n16,
                             int l2p_mode, CUtensorMap& out) {
  struct Key {
    const void* p;
    int e, t, p_st, l2p;
    uint32_t bk, bn;
    bool operator==(const Key& o) const {
      return p == o.p && e == o.e && t == o.t && p_st == o.p_st && l2p == o.l2p && bk == o.bk && bn == o.bn;
    }
  };
  struct Hash {
    size_t operator()(const Key& k) const {
      return ((uintptr_t)k.p >> 4) ^ ((size_t)k.e * 2654435761u) ^ ((size_t)k.t << 16) ^ ((size_t)k.l2p << 8) ^ k.bk;
    }
  };
  static std::mutex mu;
  static std::unordered_map<Key, CUtensorMap, Hash> cache;
  Key key{ptr, E, T_per_e, P_steps, l2p_mode, box_k4, box_n16};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      out = it->second;
      return true;
    }
  }
  using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static EncodeFn encode_fn = []() -> EncodeFn {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess)
      return reinterpret_cast<EncodeFn>(fp);
    return nullptr;
  }();
  if (!encode_fn) return false;
  const cuuint64_t gdim[3] = {128u, (cuuint64_t)(4 * P_steps), (cuuint64_t)E * (cuuint64_t)T_per_e};
  const cuuint64_t gstr[2] = {128u, (cuuint64_t)P_steps * 512u};
  const cuuint32_t bdim[3] = {128u, box_k4, box_n16};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  const CUtensorMapL2promotion l2p = l2p_mode == 2   ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                                     : l2p_mode == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                                     : CU_TENSOR_MAP_L2_PROMOTION_NONE;
  CUtensorMap tm{};
  CUresult rc = encode_fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, l2p,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) return false;
  {
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(key, tm);
  }
  out = tm;
  return true;
}

// PF10B: Parallel O(E^2) descending-count 32-row tile builder (exact tie-break by ascending expert id).
__global__ void __launch_bounds__(1024) k_moe_prep_32(const int* __restrict__ off, int E, int4* __restrict__ tiles32,
                                                      int* __restrict__ ntiles32) {
  __shared__ int cnt[1024], ord[1024], base_t[1025], nact_s;
  const int tid = threadIdx.x;
  pdl_launch_dependents();
  pdl_wait();
  if (tid < E) cnt[tid] = off[tid + 1] - off[tid];
  if (tid == 0) nact_s = 0;
  __syncthreads();
  if (tid < E && cnt[tid] > 0) {
    const int c = cnt[tid];
    int pos = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = cnt[j];
      if (cj > c || (cj == c && j < tid)) ++pos;
    }
    ord[pos] = tid;
    atomicAdd(&nact_s, 1);
  }
  __syncthreads();
  const int nact = nact_s;
  if (tid == 0) {
    int acc = 0;
    for (int i = 0; i < nact; ++i) {
      base_t[i] = acc;
      acc += (cnt[ord[i]] + 31) >> 5;
    }
    base_t[nact] = acc;
    *ntiles32 = acc;
  }
  __syncthreads();
  if (tid < nact) {
    const int e = ord[tid], c = cnt[e], o0 = off[e];
    int dst = base_t[tid];
    for (int m0 = 0; m0 < c; m0 += 32) tiles32[dst++] = make_int4(e, o0 + m0, min(32, c - m0), c);
  }
}

// PF10B SMEM layout (all TMA buffers 128B aligned, total 81,696 B = 79.78 KiB <= 99 KiB):
//   [0 .. 2048)       smA[2][32*32]         =  2,048 B  (stage stride  1,024 B, 128B aligned)
//   [2048 .. 38912)   smB1[2][36*32*16]     = 36,864 B  (stage stride 18,432 B, 128B aligned for TMA)
//   [38912 .. 75776)  smB3[2][36*32*16]     = 36,864 B  (stage stride 18,432 B, 128B aligned for TMA)
//   -- union with epilogue sH[32][584] bf16 = 37,376 B <= 75,776 B (38,400 B margin)
//   [75776 .. 75904)  smS[2][32*2]          =    128 B  (stage stride     64 B)
//   [75904 .. 78208)  smS1[2][36*8] u32     =  2,304 B  (stage stride  1,152 B)
//   [78208 .. 80512)  smS3[2][36*8] u32     =  2,304 B  (stage stride  1,152 B)
//   [80512 .. 80640)  stok[32] int          =    128 B
//   [80640 .. 80768)  srw[32] float         =    128 B
//   [80768 .. 81632)  sfl[36][6] u32        =    864 B
//   [81632 .. 81664)  mbar[4] u64           =     32 B  (81,632 % 16 == 0)
constexpr int kUp32Fp4HStride = kInterP + 8;  // 584 bf16 = 1,168 B (16B aligned, 0-bank-conflict epilogue)
constexpr int kUp32Fp4Smem = 75776 + 128 + 2304 * 2 + 256 + 864 + 64;  // 81,696 B = 79.78 KiB
static_assert(32 * kUp32Fp4HStride * 2 <= 75776, "sH epilogue union fits inside smA+smB1+smB3");
static_assert(kUp32Fp4Smem <= 99 * 1024, "kUp32Fp4Smem fits <= 99 KiB on GB10");

// PF10B: 32x576x64 512-thread Warp-Specialized (12 Consumer warps @ 152 regs + 4 Producer warps @ 48 regs).
// 2-stage mbarrier pipeline, full-N Native-L3 Rank-3 TMA ({128,4,36}) for W1/W3, 0-conflict ldsm4 on smA,
// 488-TFLOPS mma_mxf4_k64. Exact K-order p=0..79 -> 0-ULP bit-identical hq/hs to k_moe_up_p_fp4.
template <bool H, bool CS, bool TMA = false>
__global__ __launch_bounds__(512, 1) void k_moe_up_32x576_fp4(MoePArgs a, const int4* __restrict__ tiles32,
                                                              const int* __restrict__ ntiles32,
                                                              const __grid_constant__ CUtensorMap tmW1,
                                                              const __grid_constant__ CUtensorMap tmW3) {
  constexpr int M_TILE = 32, KC = 64, KCB = KC / 2, NCH = kP1P;  // 32 B/row, 80 steps of 64 K
  extern __shared__ __align__(128) uint8_t dsm[];
  uint8_t* smA = dsm;                                            // [2][1024]
  uint4* smB1 = reinterpret_cast<uint4*>(dsm + 2048);            // [2][1152]
  uint4* smB3 = reinterpret_cast<uint4*>(dsm + 38912);           // [2][1152]
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(dsm);     // [32][584]
  uint8_t* smS = dsm + 75776;                                    // [2][64]
  uint32_t* smS1 = reinterpret_cast<uint32_t*>(dsm + 75904);     // [2][288]
  uint32_t* smS3 = reinterpret_cast<uint32_t*>(dsm + 78208);     // [2][288]
  int* stok = reinterpret_cast<int*>(dsm + 80512);               // [32]
  float* srw = reinterpret_cast<float*>(dsm + 80640);            // [32]
  uint32_t* sfl = reinterpret_cast<uint32_t*>(dsm + 80768);      // [36][6]
  uint64_t* mbar = reinterpret_cast<uint64_t*>(dsm + 81632);     // [4]: full[2], empty[2]

  const int tid = threadIdx.x;
  const int tile_idx = blockIdx.y;
  pdl_launch_dependents();
  pdl_wait();
  if (tile_idx >= *ntiles32) return;
  const int4 te = tiles32[tile_idx];
  const int e = te.x, base = te.y, rows = te.z, ecnt = te.w;

  if (tid == 0) {
    mbar_init(&mbar[0], TMA ? 129u : 128u);  // full[0]
    mbar_init(&mbar[1], TMA ? 129u : 128u);  // full[1]
    mbar_init(&mbar[2], 384u);               // empty[0]
    mbar_init(&mbar[3], 384u);               // empty[1]
    if constexpr (TMA) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid < M_TILE) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if constexpr (CS) {
    if (tid < 216) {
      const int ng = tid / 6, f = tid % 6;
      const uint32_t cbo = ((uint32_t)e * kT13P + ng) * kB13P;
      sfl[tid] = __ldg((f < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + f % 3);
    }
  }
  __syncthreads();

  if (tid >= 384) {
    // ---- 4 Producer Warps (128 threads) @ 48 regs (48*128 + 152*384 = 64,512 <= 65,536) ----
    asm volatile("setmaxnreg.dec.sync.aligned.u32 48;\n");
    const int pt = tid - 384;
    const uint32_t smA0 = smem_addr(smA), smB10 = smem_addr(smB1), smB30 = smem_addr(smB3);
    // At M > 8192, evict_first on W1/W3 TMA + scales so 384 experts do not evict hot xq4 (44.6 MB at 16K).
    const uint64_t pol_w = l2_policy((a.l2 & 1) && (a.M > 8192 || ecnt <= M_TILE));
    const uint64_t pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
    uint32_t empty_ph = 0u;
#pragma unroll 1
    for (int p = 0; p < NCH; ++p) {
      const int st = p & 1;
      if (p >= 2) {
        mbar_wait(&mbar[2 + st], (empty_ph >> st) & 1u);
        empty_ph ^= (1u << st);
      }
      if constexpr (TMA) {
        if (pt == 0) {
          mbar_expect_tx(&mbar[st], 36864u);
          tma_load_3d_hint<H>(smB10 + (uint32_t)(st * 18432), &tmW1, smem_addr(&mbar[st]), 0, 4 * p, e * 36, pol_w);
          tma_load_3d_hint<H>(smB30 + (uint32_t)(st * 18432), &tmW3, smem_addr(&mbar[st]), 0, 4 * p, e * 36, pol_w);
        }
      }
      // 1 cp.async16 for 64 producer threads (32 rows x 2 blocks = 64).
      // 16B XOR swizzle c ^ ((r >> 2) & 1) -> 0 bank conflicts on both cp.async16 and ldsm4!
      if (pt < 64) {
        const int r = pt >> 1, c = pt & 1;
        const int sw = r * KCB + 16 * (c ^ ((r >> 2) & 1));
        cp_async16<H>(smA0 + (uint32_t)(st * 1024 + sw), a.xq + (size_t)stok[r] * (kDimP / 2) + p * KCB + 16 * c,
                      r < rows, pol_x);
      }
      if constexpr (!TMA) {
        // 9 cp.async16/thread for smB1 and smB3 (36 n16 x 32 lanes = 1,152 / 128 = 9)
#pragma unroll
        for (int it = 0; it < 9; ++it) {
          const int u = pt + it * 128;
          const int l = u & 31, ng = u >> 5;
          const size_t woff = (size_t)e * kW13P + ((size_t)ng * kP1P * 32 + l) * 16 + (size_t)p * 512;
          cp_async16<H>(smB10 + (uint32_t)(st * 18432 + u * 16), a.w.w1 + woff, true, pol_w);
          cp_async16<H>(smB30 + (uint32_t)(st * 18432 + u * 16), a.w.w3 + woff, true, pol_w);
        }
      }
      cp_async_commit();
      if (pt < M_TILE) {
        *reinterpret_cast<uint16_t*>(smS + st * 64 + pt * 2) =
            pt < rows ? *reinterpret_cast<const uint16_t*>(a.xs + (size_t)stok[pt] * kKB1P + p * 2) : 0x7F7Fu;
      }
      for (int idx = pt; idx < 288; idx += 128) {
        const int ng = idx >> 3, g8 = idx & 7;
        uint32_t sw1, sw3;
        if constexpr (CS) {
          const uint32_t cbo = ((uint32_t)e * kT13P + ng) * kB13P;
          const uint32_t fl1 = sfl[ng * 6 + (p >> 5)];
          const uint32_t fl3 = sfl[ng * 6 + 3 + (p >> 5)];
          const bool cmp1 = a.w.c1.compact != 0, cmp3 = a.w.c3.compact != 0;
          sw1 = ldg32_cs_scale<H>(fl1, 1u << (p & 31),
                                  cmp1 ? nullptr : (a.w.s1 + (size_t)e * kS13P + (((size_t)ng * kP1P + p) * 8 + g8) * 4),
                                  a.w.c1.code + cbo + p, a.w.s1 + g8 * 4, cmp1, pol_w);
          sw3 = ldg32_cs_scale<H>(fl3, 1u << (p & 31),
                                  cmp3 ? nullptr : (a.w.s3 + (size_t)e * kS13P + (((size_t)ng * kP1P + p) * 8 + g8) * 4),
                                  a.w.c3.code + cbo + p, a.w.s3 + g8 * 4, cmp3, pol_w);
          if (!(fl1 >> (p & 31) & 1u)) sw1 = ((sw1 >> g8) & 0x01010101u) + a.w.c1.base4;
          if (!(fl3 >> (p & 31) & 1u)) sw3 = ((sw3 >> g8) & 0x01010101u) + a.w.c3.base4;
        } else {
          sw1 = ldg32<H>(a.w.s1 + (size_t)e * kS13P + (((size_t)ng * kP1P + p) * 8 + g8) * 4, pol_w);
          sw3 = ldg32<H>(a.w.s3 + (size_t)e * kS13P + (((size_t)ng * kP1P + p) * 8 + g8) * 4, pol_w);
        }
        smS1[st * 288 + idx] = sw1;
        smS3[st * 288 + idx] = sw3;
      }
      cp_async_wait<0>();
      mbar_arrive(&mbar[st]);  // signal full[st]
    }
    return;
  }

  // ---- 12 Consumer Warps (384 threads) @ 152 regs ----
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n");
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nw = warp;  // 0..11, each owns 3 n16 tiles (48 cols) across all 32 rows
  const int mt = (rows + 15) >> 4;  // 1 or 2 (every tile has rows >= 1)
  const bool full_m = (mt == 2);
  const uint32_t smA0 = smem_addr(smA);
  const int rl0 = lane & 15, rl1 = 16 + rl0, cl = lane >> 4;
  const uint32_t a_off0 = (uint32_t)(rl0 * KCB + 16 * (cl ^ ((rl0 >> 2) & 1)));
  const uint32_t a_off1 = (uint32_t)(rl1 * KCB + 16 * (cl ^ ((rl1 >> 2) & 1)));
  const int sfa_off0 = (g + 8 * (lane & 1)) * 2;
  const int sfa_off1 = (16 + g + 8 * (lane & 1)) * 2;

  float acc1[2][6][4], acc3[2][6][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      acc1[mi][j][0] = acc1[mi][j][1] = acc1[mi][j][2] = acc1[mi][j][3] = 0.f;
      acc3[mi][j][0] = acc3[mi][j][1] = acc3[mi][j][2] = acc3[mi][j][3] = 0.f;
    }

  uint32_t full_ph = 0u;
#pragma unroll 1
  for (int p = 0; p < NCH; ++p) {
    const int st = p & 1;
    mbar_wait(&mbar[st], (full_ph >> st) & 1u);
    full_ph ^= (1u << st);
    const uint32_t A_st = smA0 + (uint32_t)(st * 1024);
    const uint8_t* S = smS + st * 64;
    const uint4* B1 = smB1 + st * 1152;
    const uint4* B3 = smB3 + st * 1152;
    const uint32_t* S1 = smS1 + st * 288;
    const uint32_t* S3 = smS3 + st * 288;
    const uint32_t sfa0 = *reinterpret_cast<const uint16_t*>(S + sfa_off0);

    if (full_m) {
      const uint32_t sfa1 = *reinterpret_cast<const uint16_t*>(S + sfa_off1);
      uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
      ldsm4(A_st + a_off0, a00, a01, a02, a03);
      ldsm4(A_st + a_off1, a10, a11, a12, a13);
#pragma unroll
      for (int gi = 0; gi < 3; ++gi) {
        const int ng = 3 * nw + gi;
        const uint4 w1 = B1[ng * 32 + lane];
        const uint4 w3 = B3[ng * 32 + lane];
        const uint32_t sw1 = S1[ng * 8 + g];
        const uint32_t sw3 = S3[ng * 8 + g];
        const uint32_t sb1_0 = sw1 & 0xFFFFu, sb1_1 = sw1 >> 16;
        const uint32_t sb3_0 = sw3 & 0xFFFFu, sb3_1 = sw3 >> 16;

        mma_mxf4_k64(acc1[0][2 * gi + 0], a00, a01, a02, a03, w1.x, w1.y, sfa0, sb1_0);
        mma_mxf4_k64(acc1[1][2 * gi + 0], a10, a11, a12, a13, w1.x, w1.y, sfa1, sb1_0);
        mma_mxf4_k64(acc3[0][2 * gi + 0], a00, a01, a02, a03, w3.x, w3.y, sfa0, sb3_0);
        mma_mxf4_k64(acc3[1][2 * gi + 0], a10, a11, a12, a13, w3.x, w3.y, sfa1, sb3_0);

        mma_mxf4_k64(acc1[0][2 * gi + 1], a00, a01, a02, a03, w1.z, w1.w, sfa0, sb1_1);
        mma_mxf4_k64(acc1[1][2 * gi + 1], a10, a11, a12, a13, w1.z, w1.w, sfa1, sb1_1);
        mma_mxf4_k64(acc3[0][2 * gi + 1], a00, a01, a02, a03, w3.z, w3.w, sfa0, sb3_1);
        mma_mxf4_k64(acc3[1][2 * gi + 1], a10, a11, a12, a13, w3.z, w3.w, sfa1, sb3_1);
      }
    } else {
      uint32_t a00, a01, a02, a03;
      ldsm4(A_st + a_off0, a00, a01, a02, a03);
#pragma unroll
      for (int gi = 0; gi < 3; ++gi) {
        const int ng = 3 * nw + gi;
        const uint4 w1 = B1[ng * 32 + lane];
        const uint4 w3 = B3[ng * 32 + lane];
        const uint32_t sw1 = S1[ng * 8 + g];
        const uint32_t sw3 = S3[ng * 8 + g];
        const uint32_t sb1_0 = sw1 & 0xFFFFu, sb1_1 = sw1 >> 16;
        const uint32_t sb3_0 = sw3 & 0xFFFFu, sb3_1 = sw3 >> 16;

        mma_mxf4_k64(acc1[0][2 * gi + 0], a00, a01, a02, a03, w1.x, w1.y, sfa0, sb1_0);
        mma_mxf4_k64(acc3[0][2 * gi + 0], a00, a01, a02, a03, w3.x, w3.y, sfa0, sb3_0);
        mma_mxf4_k64(acc1[0][2 * gi + 1], a00, a01, a02, a03, w1.z, w1.w, sfa0, sb1_1);
        mma_mxf4_k64(acc3[0][2 * gi + 1], a00, a01, a02, a03, w3.z, w3.w, sfa0, sb3_1);
      }
    }
    mbar_arrive(&mbar[2 + st]);  // signal empty[st]
  }

  // Consumer-only barrier before reusing smA/smB1/smB3 as sH (producer warps have already exited).
  asm volatile("barrier.sync 2, 384;\n" ::: "memory");
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    if (mi >= mt) break;
#pragma unroll
    for (int ni = 0; ni < 6; ++ni)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = mi * 16 + g + 8 * hr;
        if (r >= rows) continue;
        const int col = nw * 48 + ni * 8 + 2 * t;
        const float rw = srw[r];
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc1[mi][ni][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc3[mi][ni][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r * kUp32Fp4HStride + col]) = pack_bf16x2(v[0], v[1]);
      }
  }
  asm volatile("barrier.sync 2, 384;\n" ::: "memory");
  for (int u = warp; u < rows * kKB2P; u += 12) {
    const int r = u / kKB2P, jb = u % kKB2P;
    const float v = bf2f(sH[r * kUp32Fp4HStride + 32 * jb + lane]);
    warp_quant_mxf4_perm(v, reinterpret_cast<uint32_t*>(a.hq + (size_t)(base + r) * (kInterP / 2) + 16 * jb),
                         a.hs + (size_t)(base + r) * kKB2P + jb);
  }
}

void launch_up_32x576_fp4(MoePArgs a, const MoePWs& b, int M, int E, bool h, bool cs, cudaStream_t st) {
  static int4* s_tiles32 = nullptr;
  static int* s_ntiles32 = nullptr;
  static size_t s_cap32 = 0;
  const size_t P = (size_t)M * kTopK, maxt32 = (size_t)E + P / 32 + 1;
  if (maxt32 > s_cap32) {
    if (s_tiles32) cudaFree(s_tiles32);
    if (s_ntiles32) cudaFree(s_ntiles32);
    CUDA_CHECK(cudaMalloc(&s_tiles32, maxt32 * 16));
    CUDA_CHECK(cudaMalloc(&s_ntiles32, 4));
    s_cap32 = maxt32;
  }
  launch_pdl(k_moe_prep_32, dim3(1), dim3(1024), 0, st, true, b.off, E, s_tiles32, s_ntiles32);
  static const bool pf_tma = !std::getenv("DSGB10_PF_TMA") || std::atoi(std::getenv("DSGB10_PF_TMA")) != 0;
  static const int base_l2p =
      std::getenv("DSGB10_PF_TMA_L2P") ? std::atoi(std::getenv("DSGB10_PF_TMA_L2P")) : 1;
  // At M > 8192, use CU_TENSOR_MAP_L2_PROMOTION_NONE so 384 experts do not evict hot xq4 (44.6 MB at 16K).
  const int l2p_use = M > 8192 ? 0 : base_l2p;
  CUtensorMap tmW1{}, tmW3{};
  const bool use_tma = pf_tma && get_l3_tmap_up32(a.w.w1, E, 36, kP1P, 4u, 36u, l2p_use, tmW1) &&
                       get_l3_tmap_up32(a.w.w3, E, 36, kP1P, 4u, 36u, l2p_use, tmW3);
  using K = void (*)(MoePArgs, const int4*, const int*, CUtensorMap, CUtensorMap);
  static const K ks[2][2][2] = {
      {{k_moe_up_32x576_fp4<false, false, false>, k_moe_up_32x576_fp4<false, true, false>},
       {k_moe_up_32x576_fp4<true, false, false>, k_moe_up_32x576_fp4<true, true, false>}},
      {{k_moe_up_32x576_fp4<false, false, true>, k_moe_up_32x576_fp4<false, true, true>},
       {k_moe_up_32x576_fp4<true, false, true>, k_moe_up_32x576_fp4<true, true, true>}},
  };
  K fn = ks[use_tma][h][cs];
  static bool smem_set[2][2][2] = {};
  if (!smem_set[use_tma][h][cs]) {
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kUp32Fp4Smem));
    smem_set[use_tma][h][cs] = true;
  }
  launch_pdl(fn, dim3(1, (unsigned)maxt32), dim3(512), kUp32Fp4Smem, st, true, a, s_tiles32, s_ntiles32, tmW1, tmW3);
}

PrefillTuning g_tune;
// k_moe_down_g's column blocks per CTA by default, for the separate and the fused combine (0: k_moe_down_p)
constexpr int kDownGroup = 0, kDownGroupF = 0;
constexpr int kTileOrder = 0;   // tile_pos's k by default (0: descending count)
constexpr int kUpPrefetch = 0;  // k_moe_up_p's L2 prefetch distance in chunks by default (0: none)

// k_moe_down_g by column groups of G blocks, with g_tune.dring (3 or 9) weight steps in flight
void launch_down_g(MoePArgs a, int G, int maxt, bool fused, bool h, cudaStream_t st) {
  using K = void (*)(MoePArgs);
  static const K ks[2][2][2] = {{{k_moe_down_g<3, false, false>, k_moe_down_g<3, false, true>},
                                 {k_moe_down_g<3, true, false>, k_moe_down_g<3, true, true>}},
                                {{k_moe_down_g<9, false, false>, k_moe_down_g<9, false, true>},
                                 {k_moe_down_g<9, true, false>, k_moe_down_g<9, true, true>}}};
  a.gcb = G;
  const int ncg = (a.ncb + G - 1) / G;
  launch_pdl(ks[g_tune.dring == 9][fused][h], fused ? dim3(maxt, ncg) : dim3(ncg, maxt), dim3(128), kDownGSmem, st,
             true, a);
}

// WAVE36B_FP8_WS128_DISPATCH: Blackwell 128x128x128 3-stage warp-specialized MXFP8 TMA GEMM
// launchers reading Pico's exact existing (N/8, K/64, 8, 64) L1 weights (0-ULP, 0 repacking).
static inline bool pf_fp8_ws128_on() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_PF_FP8_WS128");
    const bool v = !e || !*e || std::atoi(e) != 0;
    if (!v) std::fprintf(stderr, "dsk: DSGB10_PF_FP8_WS128=0 (WS128 TMA disabled)\n");
    return v;
  }();
  return on;
}

static inline int ws128_min_m(int default_min) {
  static const int env_min = [] {
    const char* e = std::getenv("DSGB10_PF_FP8_WS128_MINM");
    return (e && *e) ? std::max(1, std::atoi(e)) : -1;
  }();
  return env_min > 0 ? env_min : default_min;
}

static inline int ws128_min_tiles() {
  static const int env_t = [] {
    const char* e = std::getenv("DSGB10_PF_FP8_WS128_MINTILES");
    return (e && *e) ? std::max(1, std::atoi(e)) : 48;
  }();
  return env_t;
}

static inline bool ws128_smem_ok() {
  static const bool ok = [] {
    int dev = 0, ms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&ms, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return false;
    return ms >= ws128::kSmemBytes;
  }();
  return ok;
}

static inline bool ws128_enc_a(CUtensorMap& tm, const uint8_t* ptr, uint64_t width, uint64_t height, uint64_t ldx) {
  return w4p::encode_tma_2d_u8_swz_cached(&tm, ptr, width, height, ldx, 128u, 128u,
                                          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
}

static inline bool ws128_enc_b(CUtensorMap& tm, const uint8_t* W, int N, int K, uint32_t box3) {
  const uint64_t kt = (uint64_t)(K / 64), n8 = (uint64_t)(N / 8);
  if (n8 * kt * 8ull >= (uint64_t{1} << 31)) return false;
  return w4p::encode_tma_4d_u8_swz_cached(&tm, W, 64ull, 8ull, kt, n8,
                                          64ull, 512ull, kt * 512ull,
                                          64u, 8u, 1u, box3,
                                          CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
}

template <bool SwzN, bool CS>
static bool launch_ws128_bf16(const GemmArgs& a, cudaStream_t st) {
  if (!ws128_smem_ok()) return false;
  constexpr int SMEM = ws128::kSmemBytes;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(ws128::k_fp8_ws128<3, 0, 8, SwzN, CS>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  const int N = a.seg[0].N, K = a.K, M = a.M, ldx = a.ldx ? a.ldx : K;
  const int ld_out = a.seg[0].ld ? a.seg[0].ld : N;
  CUtensorMap tmA{}, tmB{};
  if (!ws128_enc_a(tmA, a.xq, (uint64_t)K, (uint64_t)M, (uint64_t)ldx)) return false;
  if (!ws128_enc_b(tmB, a.seg[0].W, N, K, 16u)) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 7);
  const int grid = std::min(48, total_tiles);
  ws128::k_fp8_ws128<3, 0, 8, SwzN, CS><<<grid, 288, SMEM, st>>>(
      tmA, tmB, a.xs, a.seg[0].S, a.seg[0].y, nullptr, M, N, K, ldx, 0, ld_out);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

static bool try_launch_ws128_bf16(const GemmArgs& a, cudaStream_t st) {
  if (!pf_fp8_ws128_on() || a.nseg != 1 || a.group_rows != 0) return false;
  const int M = a.M, K = a.K, N = a.seg[0].N, ldx = a.ldx ? a.ldx : K;
  const int ld_out = a.seg[0].ld ? a.seg[0].ld : N;
  if (M < ws128_min_m(256) || N < 128 || K < 128 || (N & 127) != 0 || (K & 127) != 0 || (ldx & 127) != 0 || (ld_out & 7) != 0)
    return false;
  if (((uintptr_t(a.xq) | uintptr_t(a.seg[0].W) | uintptr_t(a.seg[0].y)) & 15u) != 0) return false;
  if (((uintptr_t(a.xs) | uintptr_t(a.seg[0].S)) & 3u) != 0) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 7);
  if (total_tiles < ws128_min_tiles()) return false;
  const size_t w_bytes = (size_t)N * K, a_bytes = (size_t)M * K;
  const bool swz_n = (w_bytes > (16ull << 20)) && (a_bytes <= (18ull << 20));
  const bool cs = ((size_t)M * (size_t)N * 2ull) > (24ull << 20);
  if (swz_n && cs) return launch_ws128_bf16<true, true>(a, st);
  if (swz_n) return launch_ws128_bf16<true, false>(a, st);
  if (cs) return launch_ws128_bf16<false, true>(a, st);
  return launch_ws128_bf16<false, false>(a, st);
}

template <bool SwzN, bool CS>
static bool launch_ws128_bf16_2seg(const GemmArgs& a, cudaStream_t st) {
  if (!ws128_smem_ok()) return false;
  constexpr int SMEM = ws128::kSmemBytes;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(ws128::k_fp8_ws128_2seg<3, 8, SwzN, CS>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  const int M = a.M, K = a.K, ldx = a.ldx ? a.ldx : K;
  const int N0 = a.seg[0].N, N1 = a.seg[1].N;
  const int ld0 = a.seg[0].ld ? a.seg[0].ld : N0;
  const int ld1 = a.seg[1].ld ? a.seg[1].ld : N1;
  CUtensorMap tmA{}, tmB0{}, tmB1{};
  if (!ws128_enc_a(tmA, a.xq, (uint64_t)K, (uint64_t)M, (uint64_t)ldx)) return false;
  if (!ws128_enc_b(tmB0, a.seg[0].W, N0, K, 16u)) return false;
  if (!ws128_enc_b(tmB1, a.seg[1].W, N1, K, 16u)) return false;
  const int total_tiles = ((M + 127) >> 7) * ((N0 >> 7) + (N1 >> 7));
  const int grid = std::min(48, total_tiles);
  ws128::k_fp8_ws128_2seg<3, 8, SwzN, CS><<<grid, 288, SMEM, st>>>(
      tmA, tmB0, tmB1, a.xs, a.seg[0].S, a.seg[1].S, a.seg[0].y, a.seg[1].y, M, N0, N1, K, ldx, ld0, ld1);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

static bool try_launch_ws128_bf16_2seg(const GemmArgs& a, cudaStream_t st) {
  if (!pf_fp8_ws128_on() || a.nseg != 2 || a.group_rows != 0) return false;
  const int M = a.M, K = a.K, ldx = a.ldx ? a.ldx : K;
  const int N0 = a.seg[0].N, N1 = a.seg[1].N;
  const int ld0 = a.seg[0].ld ? a.seg[0].ld : N0;
  const int ld1 = a.seg[1].ld ? a.seg[1].ld : N1;
  if (M < ws128_min_m(256) || N0 < 128 || N1 < 128 || K < 128) return false;
  if ((N0 & 127) != 0 || (N1 & 127) != 0 || (K & 127) != 0 || (ldx & 127) != 0 || (ld0 & 7) != 0 || (ld1 & 7) != 0)
    return false;
  if (((uintptr_t(a.xq) | uintptr_t(a.seg[0].W) | uintptr_t(a.seg[1].W) | uintptr_t(a.seg[0].y) | uintptr_t(a.seg[1].y)) &
       15u) != 0)
    return false;
  if (((uintptr_t(a.xs) | uintptr_t(a.seg[0].S) | uintptr_t(a.seg[1].S)) & 3u) != 0) return false;
  const int total_tiles = ((M + 127) >> 7) * ((N0 >> 7) + (N1 >> 7));
  if (total_tiles < ws128_min_tiles()) return false;
  const size_t w_bytes = (size_t)(N0 + N1) * K, a_bytes = (size_t)M * K;
  const bool swz_n = (w_bytes > (16ull << 20)) && (a_bytes <= (18ull << 20));
  const bool cs = ((size_t)M * (size_t)(N0 + N1) * 2ull) > (24ull << 20);
  if (swz_n && cs) return launch_ws128_bf16_2seg<true, true>(a, st);
  if (swz_n) return launch_ws128_bf16_2seg<true, false>(a, st);
  if (cs) return launch_ws128_bf16_2seg<false, true>(a, st);
  return launch_ws128_bf16_2seg<false, false>(a, st);
}

template <int EPI>
static bool launch_ws128_woa(const GemmArgs& a, cudaStream_t st) {
  if (!ws128_smem_ok()) return false;
  constexpr int SMEM = ws128::kSmemBytes;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(ws128::k_fp8_ws128<3, EPI, 8, false, false>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  const int M = a.M, K = a.K, N = a.seg[0].N, G = a.group_rows, ldx = a.ldx ? a.ldx : K;
  CUtensorMap tmA{}, tmB{};
  if (!ws128_enc_a(tmA, a.xq, (uint64_t)ldx, (uint64_t)M, (uint64_t)ldx)) return false;
  if (!ws128_enc_b(tmB, a.seg[0].W, N, K, 16u)) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 7);
  ws128::k_fp8_ws128<3, EPI, 8, false, false><<<std::min(48, total_tiles), 288, SMEM, st>>>(
      tmA, tmB, a.xs, a.seg[0].S, a.hq, a.hs, M, N, K, ldx, G, a.n_inter);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

static bool try_launch_ws128_woa(const GemmArgs& a, bool fp4_out, cudaStream_t st) {
  if (!pf_fp8_ws128_on()) return false;
  const int M = a.M, K = a.K, N = a.seg[0].N, G = a.group_rows, ldx = a.ldx ? a.ldx : K;
  if (M < ws128_min_m(256) || N < 128 || K < 128 || G <= 0) return false;
  if ((N & 127) != 0 || (K & 127) != 0 || (G & 127) != 0 || (N % G) != 0 || (ldx & 127) != 0) return false;
  if (((uintptr_t(a.xq) | uintptr_t(a.seg[0].W)) & 15u) != 0) return false;
  if (((uintptr_t(a.xs) | uintptr_t(a.seg[0].S)) & 3u) != 0) return false;
  if ((uintptr_t(a.hq) & (fp4_out ? 3u : 7u)) != 0) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 7);
  if (total_tiles < ws128_min_tiles()) return false;
  return fp4_out ? launch_ws128_woa<3>(a, st) : launch_ws128_woa<2>(a, st);
}

template <bool WriteFp4>
static bool launch_ws128_qpack(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S,
                               int N, int K, const int* pos, const float2* table, uint8_t* qpack, cudaStream_t st) {
  if (!ws128_smem_ok()) return false;
  constexpr int SMEM = ws128::kSmemBytes;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(ws128::k_fp8_ws128_qpack<3, 8, true, WriteFp4>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  CUtensorMap tmA{}, tmB{};
  if (!ws128_enc_a(tmA, xq, (uint64_t)K, (uint64_t)M, (uint64_t)K)) return false;
  if (!ws128_enc_b(tmB, W, N, K, 16u)) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 7);
  ws128::k_fp8_ws128_qpack<3, 8, true, WriteFp4><<<std::min(48, total_tiles), 288, SMEM, st>>>(
      tmA, tmB, xs, S, pos, table, qpack, M, N, K);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

static bool try_launch_ws128_qpack(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S,
                                   int N, int K, const int* pos, const float2* table, uint8_t* qpack, bool write_fp4,
                                   cudaStream_t st) {
  if (!pf_fp8_ws128_on()) return false;
  if (M < ws128_min_m(128) || N != 32768 || K < 128 || (K & 127) != 0) return false;
  if (((uintptr_t(xq) | uintptr_t(W)) & 15u) != 0) return false;
  if (((uintptr_t(xs) | uintptr_t(S)) & 3u) != 0) return false;
  if ((uintptr_t(qpack) & 7u) != 0) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 7);
  if (total_tiles < ws128_min_tiles()) return false;
  return write_fp4 ? launch_ws128_qpack<true>(xq, xs, M, W, S, N, K, pos, table, qpack, st)
                   : launch_ws128_qpack<false>(xq, xs, M, W, S, N, K, pos, table, qpack, st);
}

static bool try_launch_ws128_swiglu(const GemmArgs& a, cudaStream_t st) {
  if (!pf_fp8_ws128_on() || !ws128_smem_ok()) return false;
  const int M = a.M, K = a.K, N = a.n_inter;
  if (M < ws128_min_m(256) || N < 64 || K < 128 || (N & 63) != 0 || (K & 127) != 0) return false;
  if (((uintptr_t(a.xq) | uintptr_t(a.seg[0].W) | uintptr_t(a.seg[1].W)) & 15u) != 0) return false;
  if (((uintptr_t(a.xs) | uintptr_t(a.seg[0].S) | uintptr_t(a.seg[1].S)) & 3u) != 0) return false;
  if ((uintptr_t(a.hq) & 7u) != 0) return false;
  const int total_tiles = ((M + 127) >> 7) * (N >> 6);
  if (total_tiles < ws128_min_tiles()) return false;
  constexpr int SMEM = ws128::kSmemBytes;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(ws128::k_fp8_ws128_swiglu<3, 8>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  CUtensorMap tmA{}, tmB0{}, tmB1{};
  if (!ws128_enc_a(tmA, a.xq, (uint64_t)K, (uint64_t)M, (uint64_t)K)) return false;
  if (!ws128_enc_b(tmB0, a.seg[0].W, N, K, 8u)) return false;
  if (!ws128_enc_b(tmB1, a.seg[1].W, N, K, 8u)) return false;
  ws128::k_fp8_ws128_swiglu<3, 8><<<std::min(48, total_tiles), 288, SMEM, st>>>(
      tmA, tmB0, tmB1, a.xs, a.seg[0].S, a.seg[1].S, a.hq, a.hs, M, N, K);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

void gemm_fp8_any(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, int epi,
                  uint8_t* hq, uint8_t* hs, int n_inter, cudaStream_t st, bool qa_small = false) {
  if (M < 1 || K % 64 || nseg < 1 || nseg > kMaxSegs) die("gemm_fp8_p: M=%d K=%d nseg=%d", M, K, nseg);
  GemmArgs a{};
  a.xq = xq, a.xs = xs, a.M = M, a.K = K, a.nseg = nseg, a.hq = hq, a.hs = hs, a.n_inter = n_inter;
  bool all128 = true;
  for (int i = 0; i < nseg; ++i) {
    a.seg[i] = segs[i];
    if (segs[i].N % 64) die("gemm_fp8_p: segment %d N=%d not a multiple of 64", i, segs[i].N);
    all128 &= segs[i].N % 128 == 0;
  }
  // Tiles (measured at M = 2048 / 4096, docs in README): 128x128 with 4 warps of 64x64 and 3 stages
  // (48 KB, two CTAs per SM) beats 8-warp and 128x256 / 256x128 tiles by 5-25 %.
  const int v = g_tune.fp8;
  if (epi == kEpiSwiglu) {
    if (n_inter % 64) die("gemm_fp8_swiglu_p: N=%d", n_inter);
    if (g_tune.small || M <= g_tune.sh_m) {  // 32 columns of w1 and w3 a tile: one act_quant group
      launch_gemm_fp8<32, 64, 32, 32, 4, kEpiSwiglu>(a, n_inter / 32, st);
      return;
    }
    if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiSwiglu>(a, n_inter / 64, st);
    else {
      if (v == 0 && try_launch_ws128_swiglu(a, st)) return;
      launch_gemm_fp8<128, 128, 64, 64, 3, kEpiSwiglu>(a, n_inter / 64, st);
    }
    return;
  }
  static const int qa_small_maxm = [] {
    const char* e = std::getenv("DSGB10_QA_SMALL_MAXM");
    int v = (e && *e) ? std::atoi(e) : 256;
    if (v < 0) v = 0;
    if (v != 256)
      std::fprintf(stderr, "dsk: DSGB10_QA_SMALL_MAXM=%d (qa_small narrow 32x64 FP8 GEMM max M)\n", v);
    return v;
  }();
  const bool narrow = M > 16 && M <= qa_small_maxm && K == 5120 && nseg == 2 &&
                      segs[0].N == 320 && segs[1].N == 128;
  if ((narrow && qa_small) || g_tune.small != 0) {  // small-M tiles: narrower N tiles for more CTAs; each output's K chain unchanged
    const int sb = (narrow && qa_small) || g_tune.small == 1 ? 64 : 32;
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) {
      if (segs[i].N % sb) die("gemm_fp8_p: small tiles: segment %d N=%d not a multiple of %d", i, segs[i].N, sb);
      a.tile0[i + 1] = a.tile0[i] + segs[i].N / sb;
    }
    if (sb == 64) launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
    else launch_gemm_fp8<32, 32, 32, 16, 4, kEpiBf16>(a, a.tile0[nseg], st);
    return;
  }
  int bn = v == 2 || v == 5 ? 256 : 128;
  for (int i = 0; i < nseg; ++i)
    if (segs[i].N % bn) bn = all128 ? 128 : 64;
  a.tile0[0] = 0;
  for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / bn;
  const int nt = a.tile0[nseg];
  static const int pf_fp8_bm32_maxm = [] {
    const char* e = std::getenv("DSGB10_PF_FP8_BM32_MAXM");
    int lim = (e && *e) ? std::atoi(e) : 64;
    if (lim < 0) lim = 0;
    if (lim != 64) std::fprintf(stderr, "dsk: DSGB10_PF_FP8_BM32_MAXM=%d\n", lim);
    return lim;
  }();
  if (M <= pf_fp8_bm32_maxm && v == 0) {
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 64;
    launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
    return;
  }
  if (M <= 128 && v == 0 && bn == 128 && nt < 96) {
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 64;
    launch_gemm_fp8<128, 64, 64, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
    return;
  }
  if (bn == 64) launch_gemm_fp8<128, 64, 64, 32, 4, kEpiBf16>(a, nt, st);
  else if (bn == 256 && v == 5) launch_gemm_fp8<128, 256, 64, 64, 4, kEpiBf16>(a, nt, st);
  else if (bn == 256) launch_gemm_fp8<128, 256, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 1) launch_gemm_fp8<128, 128, 64, 32, 3, kEpiBf16>(a, nt, st);
  else if (v == 3) launch_gemm_fp8<256, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiBf16>(a, nt, st);
  else {
    if (a.nseg == 1 && try_launch_ws128_bf16(a, st)) return;
    if (a.nseg == 2 && try_launch_ws128_bf16_2seg(a, st)) return;
    launch_gemm_fp8<128, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
  }
}

}  // namespace

void gemm_fp8_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, cudaStream_t st,
                bool qa_small) {
  gemm_fp8_any(xq, xs, M, segs, nseg, K, kEpiBf16, nullptr, nullptr, 0, st, qa_small);
}

void gemm_fp8_wqb_qpack_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S, int N,
                          int K, const int* pos, const float2* table, uint8_t* qpack, bool write_fp4,
                          cudaStream_t st) {
  if (M < 1 || N != 32768 || K % 64) die("gemm_fp8_wqb_qpack_p: M=%d N=%d K=%d", M, N, K);
  if (try_launch_ws128_qpack(xq, xs, M, W, S, N, K, pos, table, qpack, write_fp4, st)) return;
  constexpr int BM = 128, BN = 128, WM = 64, WN = 64, STAGES = 3;
  constexpr int NTH = (BM / WM) * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_fp8_qpack<BM, BN, WM, WN, STAGES, kEpiQPackFp8>, smem), attr = true;
  GemmArgs a{};
  a.xq = xq; a.xs = xs; a.M = M; a.K = K; a.nseg = 1;
  a.seg[0] = Fp8Seg{W, S, nullptr, N};
  a.tile0[0] = 0; a.tile0[1] = N / BN;
  a.hq = qpack;
  a.n_inter = write_fp4 ? 1 : 0;
  const int mtiles = (M + BM - 1) / BM, ntiles = N / BN;
  a.swap_xy = ((size_t)ntiles * BN * K > (12ull << 20)) && (N > M);
  const dim3 grid = a.swap_xy ? dim3(mtiles, ntiles) : dim3(ntiles, mtiles);
  launch_pdl(k_gemm_fp8_qpack<BM, BN, WM, WN, STAGES, kEpiQPackFp8>, grid, dim3(NTH), smem, st, true, a, pos, table);
}
void gemm_fp8_p_skip(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, cudaStream_t st,
                     const int* skip_pos, int skip_lim) {
  if (!skip_pos || skip_lim <= 0 || M > 64 || nseg != 1 || segs[0].N % 64) {
    gemm_fp8_p(xq, xs, M, segs, nseg, K, st);
    return;
  }
  GemmArgs a{};
  a.xq = xq; a.xs = xs; a.M = M; a.K = K; a.nseg = 1; a.seg[0] = segs[0];
  a.tile0[0] = 0; a.tile0[1] = segs[0].N / 64;
  constexpr int BM = 32, BN = 64, WM = 32, WN = 32, STAGES = 4;
  constexpr size_t smem = (size_t)STAGES * (BM + BN) * 64 + 64 * 4;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm_fp8_skip<BM, BN, WM, WN, STAGES, kEpiBf16>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = true;
  }
  const int mt = (M + BM - 1) / BM, nt = segs[0].N / BN;
  launch_pdl(k_gemm_fp8_skip<BM, BN, WM, WN, STAGES, kEpiBf16>, dim3(nt, mt), dim3((BM / WM) * (BN / WN) * 32), smem, st, true, a, skip_pos, skip_lim);
}

void sum4_bf16_p(const __nv_bfloat16* part, size_t slot, size_t n, __nv_bfloat16* out, cudaStream_t st) {
  if (n % 8 || slot % 8) die("sum4_bf16_p: n=%zu slot=%zu", n, slot);
  if (!n) return;
  const size_t n16 = n / 8;
  const int blocks = (int)std::min<size_t>((n16 + 255) / 256, 48 * 8);
  launch_pdl(k_sum4_bf16, dim3(blocks), dim3(256), 0, st, true, reinterpret_cast<const uint4*>(part), slot / 8, n16,
             reinterpret_cast<uint4*>(out));
}

void gemm_fp8_swiglu_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w1, const uint8_t* s1,
                       const uint8_t* w3, const uint8_t* s3, int N, int K, uint8_t* hq, uint8_t* hs, cudaStream_t st) {
  const Fp8Seg segs[2] = {{w1, s1, nullptr, N}, {w3, s3, nullptr, N}};
  gemm_fp8_any(xq, xs, M, segs, 2, K, kEpiSwiglu, hq, hs, N, st);
}

void gemm_bf16_p(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* y, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 32) die("gemm_bf16_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, nullptr, N, N, y, nullptr, nullptr, nullptr};
  // small-M tiles (the router gate: N = 384 in 12 CTAs/M-tile; DSpark router: N = 128 in 4 CTAs/M-tile instead of 1)
  static const bool dspark_gate_small = !std::getenv("DSGB10_DSPARK_GATE_SMALL") || std::atoi(std::getenv("DSGB10_DSPARK_GATE_SMALL")) != 0;
  if (((dspark_gate_small && N == 128 && K == kDimP) || g_tune.small == 1 || (N == 384 && M <= g_tune.gate_m)) && N % 32 == 0)
    return launch_gemm16<32, 32, 32, 16, 4, false>(a, st);
  if (g_tune.small == 2 && N % 16 == 0) return launch_gemm16<16, 16, 16, 16, 4, false>(a, st);
  if (N % 128 == 0) launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else if (N % 64 == 0) launch_gemm16<128, 64, 64, 32, 3, false>(a, st);
  else launch_gemm16<128, 32, 32, 32, 3, false>(a, st);
}

void gemm_bf16_rows_p(const __nv_bfloat16* x, int M, int K, const uint16_t* W0, const uint16_t* W1, int N0, int N,
                      float* y0, float* y1, bool round_bf16, cudaStream_t st) {
  if (M < 1 || K % 64 || N0 % 64 || N % 64 || N0 > N || (N > N0 && !W1))
    die("gemm_bf16_rows_p: M=%d N0=%d N=%d K=%d", M, N0, N, K);
  G16Args a{x, K, M, K, reinterpret_cast<const uint8_t*>(W0), nullptr, N, N, y0, nullptr, nullptr, nullptr};
  a.ldw = K, a.N0 = N0, a.W1 = reinterpret_cast<const uint8_t*>(W1), a.yf1 = y1, a.rnd = round_bf16;
  // 128x128 tiles while they make two waves, else 64x64 (both divide every segment)
  if (N0 % 128 == 0 && N % 128 == 0 && N / 128 * ((M + 127) / 128) >= 96)
    launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else
    launch_gemm16<64, 64, 32, 32, 4, false>(a, st);
}

void gemm_woa_fp8_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S, int N, int K,
                    int group_rows, uint8_t* q, uint8_t* qs, cudaStream_t st, bool fp4_out) {
  if (M < 1 || K % 64 || N % 128 || group_rows % 128) die("gemm_woa_fp8_p: M=%d N=%d K=%d", M, N, K);
  GemmArgs a{};
  a.xq = xq; a.xs = xs; a.M = M; a.K = K; a.nseg = 1;
  a.seg[0] = Fp8Seg{W, S, nullptr, N, N};
  a.tile0[0] = 0; a.tile0[1] = N / 128;
  a.hq = q; a.hs = qs; a.n_inter = N;
  a.ldx = K * (N / group_rows);
  a.group_rows = group_rows;
  if (try_launch_ws128_woa(a, fp4_out, st)) return;
  if (M <= 256) {
    a.tile0[1] = N / 64;
    if (fp4_out) launch_gemm_fp8<64, 64, 32, 32, 3, kEpiActQuantFp4>(a, N / 64, st);
    else launch_gemm_fp8<64, 64, 32, 32, 3, kEpiActQuant>(a, N / 64, st);
  } else if (fp4_out) {
    launch_gemm_fp8<128, 128, 64, 64, 3, kEpiActQuantFp4>(a, N / 128, st);
  } else {
    launch_gemm_fp8<128, 128, 64, 64, 3, kEpiActQuant>(a, N / 128, st);
  }
}

void gemm_woa_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
                __nv_bfloat16* y, uint8_t* q, uint8_t* qs, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 128 || group_rows % 128) die("gemm_woa_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K * (N / group_rows), M, K, W, S, N, group_rows, nullptr, y, q, qs};
  // 128x256 tiles while they make two waves or more; smaller tiles for short chunks
  const int mtiles = (M + 127) / 128;
  const bool t256 = N % 256 == 0 && group_rows % 256 == 0;
  if (g_tune.small == 1) return launch_gemm16<32, 64, 32, 32, 4, true>(a, st);
  if (g_tune.small == 2) return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);
  if (g_tune.w16 == 1 && t256) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (g_tune.w16 == 2) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else if (g_tune.w16 == 3) launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
  else if (t256 && N / 256 * mtiles >= 96) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (N / 128 * mtiles >= 96) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
}

void gemm_fp8w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,
                     cudaStream_t st) {
  if (M < 1 || K % 64 || N % 64) die("gemm_fp8w_f32_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, S, N, N, y, nullptr, nullptr, nullptr};
  static const int w42_gt = [] {
    const char* e = std::getenv("DSGB10_W42_GATE_TILE");
    int v = e ? std::atoi(e) : 0;
    if (v > 0) std::fprintf(stderr, "prefill: DSGB10_W42_GATE_TILE=%d (0-ULP high-occupancy gate_8 for N=384 M<=64)\n", v);
    return v;
  }();
  if (N == 384 && M <= 64) {
    if (w42_gt == 1) return launch_gemm16<32, 8, 32, 8, 4, true>(a, st);
    if (w42_gt == 2) return launch_gemm16<16, 8, 16, 8, 4, true>(a, st);
  }
  if (N == 384 && M <= 256) return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);
  launch_gemm16<128, 64, 64, 32, 3, true>(a, st);
}

void prefill_tuning(const PrefillTuning& t) { g_tune = t; }

namespace {
std::string g_pf_file, g_pf_text = "\x01";
long g_pf_stamp = -2;
int g_pf_rank = -1;
void pf_apply(const std::string& text) {
  if (text == g_pf_text) return;
  g_pf_text = text;
  int hc = 0, gate = 0, sh = 0, down = 0;
  size_t i = 0;
  while (i < text.size()) {
    size_t j = text.find(',', i);
    if (j == std::string::npos) j = text.size();
    std::string tok = text.substr(i, j - i);
    i = j + 1;
    while (!tok.empty() && (tok.back() == '\n' || tok.back() == ' ' || tok.back() == '\r')) tok.pop_back();
    if (tok.empty()) continue;
    const size_t eq = tok.find('=');
    const std::string name = tok.substr(0, eq);
    const int v = eq == std::string::npos ? -1 : std::atoi(tok.c_str() + eq + 1);
    if (name == "hc") hc = v >= 0 ? v : 344;
    else if (name == "gate") gate = v >= 0 ? v : 256;
    else if (name == "sh") sh = v >= 0 ? v : 256;
    else if (name == "small") gate = sh = v >= 0 ? v : 256;
    else if (name == "down") down = v >= 0 ? v : 4096;
    else die("DSGB10_PF_TUNE: unknown item '%s' (hc, gate, sh, small, down)", tok.c_str());
  }
  if (hc > 512) die("DSGB10_PF_TUNE: hc=%d (at most 512 rows a rank)", hc);
  g_tune.gate_m = gate, g_tune.sh_m = sh, g_tune.down_m = down;
  hc_boundary_split(hc, 0);
  std::fprintf(stderr, "pf: rank %d: prefill tuning hc %d gate %d sh %d down %d\n", g_pf_rank, hc, gate, sh, down);
}

#ifndef DSK_PF_TMA_HELPERS_DEFINED
#define DSK_PF_TMA_HELPERS_DEFINED
__device__ __forceinline__ void mbar_init(uint64_t* m, uint32_t cnt) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* m) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(addr) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* m, uint32_t tx_bytes) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" ::"r"(addr), "r"(tx_bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t parity) {
  const uint32_t addr = smem_addr(m);
  asm volatile(
      "{\n .reg .pred P1;\n MBAR_W_%=:\n"
      " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
      " @!P1 bra MBAR_W_%=;\n}\n" ::"r"(addr),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void tma_load_3d(uint32_t smem_dst, const CUtensorMap* tmap, uint32_t mbar_addr,
                                            int32_t c0, int32_t c1, int32_t c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4, %5}], [%2];\n"
      :
      : "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1), "r"(c2)
      : "memory");
}

static bool get_l3_tmap(const void* ptr, int E, int T_per_e, int P_steps, uint32_t box_k4, uint32_t box_n16,
                        CUtensorMap& out) {
  struct Key {
    const void* p;
    int e, t, p_st;
    uint32_t bk, bn;
    bool operator==(const Key& o) const {
      return p == o.p && e == o.e && t == o.t && p_st == o.p_st && bk == o.bk && bn == o.bn;
    }
  };
  struct Hash {
    size_t operator()(const Key& k) const {
      return ((uintptr_t)k.p >> 4) ^ ((size_t)k.e * 2654435761u) ^ ((size_t)k.t << 16) ^ k.bk;
    }
  };
  static std::mutex mu;
  static std::unordered_map<Key, CUtensorMap, Hash> cache;
  Key key{ptr, E, T_per_e, P_steps, box_k4, box_n16};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      out = it->second;
      return true;
    }
  }
  using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static EncodeFn encode_fn = []() -> EncodeFn {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess)
      return reinterpret_cast<EncodeFn>(fp);
    return nullptr;
  }();
  if (!encode_fn) return false;
  const cuuint64_t gdim[3] = {128u, (cuuint64_t)(4 * P_steps), (cuuint64_t)E * (cuuint64_t)T_per_e};
  const cuuint64_t gstr[2] = {128u, (cuuint64_t)P_steps * 512u};
  const cuuint32_t bdim[3] = {128u, box_k4, box_n16};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  static const int l2p_mode =
      std::getenv("DSGB10_PF_TMA_L2P") ? std::atoi(std::getenv("DSGB10_PF_TMA_L2P")) : 1;
  const CUtensorMapL2promotion l2p = l2p_mode == 2   ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                                     : l2p_mode == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                                     : CU_TENSOR_MAP_L2_PROMOTION_NONE;
  CUtensorMap tm{};
  CUresult rc = encode_fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, l2p,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) return false;
  {
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(key, tm);
  }
  out = tm;
  return true;
}
#endif  // DSK_PF_TMA_HELPERS_DEFINED

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ float4 ldg_cg_f4(const float4* p, uint64_t pol) {
  float4 r;
  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ void stg_cg_f4(float4* p, float4 v, uint64_t pol) {
  asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void stg_cg_u2(uint2* p, uint2 v, uint64_t pol) {
  asm volatile("st.global.cg.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;" ::"l"(p), "r"(v.x), "r"(v.y), "l"(pol)
               : "memory");
}

// Wave 2B prep: build ascending-expert 128-row tiles, zero ctrl + tickets (0 cudaMemsetAsync!),
// and compute per-pick ascending slot (0..5) directly from (idx, pos_of) -> preserves F03_NO_SORTPOS=1!
__global__ void __launch_bounds__(256) k_moe_prep_p24a_fp4(
    const int* __restrict__ off, int E, const int* __restrict__ idx, const int* __restrict__ pos_of, int M,
    int4* __restrict__ tiles128, int* __restrict__ ntiles128, uint32_t* __restrict__ ctrl, int n_ctrl,
    uint32_t* __restrict__ tickets, uint8_t* __restrict__ perm_slot) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int nt = 0;
    for (int e = 0; e < E; ++e) {
      const int o0 = off[e], cnt = off[e + 1] - o0;
      for (int m0 = 0; m0 < cnt; m0 += 128) tiles128[nt++] = make_int4(e, o0 + m0, min(128, cnt - m0), cnt);
    }
    *ntiles128 = nt;
    for (int i = 0; i < n_ctrl; ++i) ctrl[i] = 0u;
  }
  if (tid < M) {
    tickets[tid] = 0u;
    int ex[kTopK], pos[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      ex[k] = idx[tid * kTopK + k];
      pos[k] = pos_of[tid * kTopK + k];
    }
#pragma unroll
    for (int i = 1; i < kTopK; ++i)
#pragma unroll
      for (int j = i; j > 0; --j)
        if (ex[j] < ex[j - 1]) {
          const int te = ex[j], tp = pos[j];
          ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
        }
#pragma unroll
    for (int k = 0; k < kTopK; ++k) perm_slot[pos[k]] = (uint8_t)k;
  }
}

// Wave 2B SMEM layout (total 73,104 B = 71.39 KiB <= 99 KiB, 128B-aligned TMA smB):
//   Union [0 .. 65536):
//     Compute: smA[3][128*32] = 12,288 B ([0..12288)) + smB[3][16*512] = 24,576 B ([12288..36864)) = 36 KiB
//     Epilogue: sO[128][256] bf16 = 65,536 B (64 KiB)
//   Metadata [65536 .. 73088):
//     sS[128][18]     = 2,304 B ([65536..67840))
//     sSW[16][9][8]   = 4,608 B ([67840..72448))
//     sm_tok[128]     =   512 B ([72448..72960))
//     sm_slot[128]    =   128 B ([72960..73088))
constexpr int kDownP24aFp4Smem = 65536 + 128 * kKB2P + 16 * kP2P * 8 * 4 + 128 * 4 + 128 + 16;  // 73,104 B = 71.39 KiB

// Wave 2B: 1-launch persistent 128x256 512-thread (__maxnreg__ 128) 3-stage TMA + ldsm4 + 488-TF mma_mxf4_k64
// Direct-MR W2 down kernel across all 20 bands (256 cols/band), zero b.dout traffic, zero memsets, zero atomics.
template <bool CS, bool TMA, bool ADD_SHOUT, bool kBf16Wire>
__global__ __maxnreg__(128) void k_moe_down_p24a_fp4(
    MoePArgs a, const int4* __restrict__ tiles128, const int* __restrict__ ntiles128,
    uint32_t* __restrict__ work_ctr, const uint8_t* __restrict__ perm_slot, float* __restrict__ band,
    uint32_t* __restrict__ tickets, int n_bands, const __grid_constant__ CUtensorMap tmW2,
    comm::DevChannel ch, uint32_t* __restrict__ band_done, const uint32_t* __restrict__ rs_consumed,
    const uint32_t* __restrict__ rs_arrived, int rq, int ab_qh, int race_fix, bool one_fence) {
  constexpr int M_TILE = 128, N_TILE = 256, NS = kP2P, ST = 3;
  const uint64_t s0_dmr = comm::next_seq(ch);
  __shared__ bool sm_last_tile;
  __shared__ int sm_tile_id;
  __shared__ __align__(8) uint64_t tma_mbar[ST];
  extern __shared__ __align__(128) uint8_t dsm[];
  uint8_t* smA = dsm;                                        // [ST=3][128*32 = 4096] = 12,288 B
  uint4* smB = reinterpret_cast<uint4*>(dsm + ST * 4096);    // [ST=3][16*32 = 512]   = 24,576 B (128B aligned!)
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm); // [128][256] bf16       = 65,536 B
  uint8_t* sS = dsm + 65536;                                 // [128][18]
  uint32_t* sSW = reinterpret_cast<uint32_t*>(sS + M_TILE * kKB2P);  // [16][9][8]
  int* sm_tok = reinterpret_cast<int*>(sSW + 16 * NS * 8);           // [128]
  uint8_t* sm_slot = reinterpret_cast<uint8_t*>(sm_tok + M_TILE);    // [128]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mw = warp >> 3, nw = warp & 7;  // 2 M-warps (64 rows each) x 8 N-warps (32 cols each)
  const int nt = *ntiles128;
  const int total_work = n_bands * nt;

  const uint32_t smA0 = smem_addr(smA), smB0 = smem_addr(smB);
  // 128 rows x 2 16B-blocks = 256 cp.async16 transfers (tid < 256); 0-conflict ldsm4 swizzle: c ^ ((r >> 2) & 1)
  const int rA = tid >> 1, c16A = tid & 1;
  const int swA_off = rA * 32 + 16 * (c16A ^ ((rA >> 2) & 1));
  // mega19c: hint-free cp_async16 eliminates ptxas 13.0 LDGSTS desc[UR1] odd-UR bug (pol_h dropped)
  const uint64_t pol_ef = l2_policy(1), pol_el = l2_policy(2);
  uint32_t tma_ph = 0u;
  if constexpr (TMA) {
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s) mbar_init(&tma_mbar[s], 1u);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();
  }

  while (true) {
    if (tid == 0) sm_tile_id = (int)atomicAdd(work_ctr, 1u);
    __syncthreads();
    const int tile_id = sm_tile_id;
    if (tile_id >= total_work) break;

    const int g_idx = tile_id / nt;
    const int wt = tile_id - g_idx * nt;
    const int4 te = tiles128[wt];
    const int e = te.x, base = te.y, rows = te.z, ecnt = te.w;
    const int cb256 = g_idx;
    const int col_global = cb256 * N_TILE;
    const int mt = min(4, max(0, (rows - mw * 64 + 15) >> 4));
    const bool warp_active = (mt > 0);
    const uint64_t pol_w = l2_policy((a.l2 & 2) && ecnt <= M_TILE ? 1 : 0);

    const uint8_t* hq_row = a.hq + (size_t)(base + (rA < rows ? rA : 0)) * (kInterP / 2) + 16 * c16A;
    const uint8_t* w2_base = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb256 * 16 + warp) * kP2P * 32 + lane) * 16;

    auto issue_stage = [&](int st, int p) {
      if (tid < 256) cp_async16(smA0 + (uint32_t)(st * 4096 + swA_off), hq_row + p * 32, rA < rows);
      if constexpr (TMA) {
        if (tid == 0) {
          mbar_expect_tx(&tma_mbar[st], 8192u);
          tma_load_3d(smB0 + (uint32_t)(st * 8192), &tmW2, smem_addr(&tma_mbar[st]), 0, 4 * p, e * 320 + cb256 * 16);
        }
      } else {
        cp_async16(smB0 + (uint32_t)(st * 8192 + tid * 16), w2_base + (size_t)p * 512, true);
      }
      cp_async_commit();
    };

    // Prime stages 0 and 1 into 3-stage ring while loading scales + tile metadata
    issue_stage(0, 0);
    issue_stage(1, 1);

    for (int i = tid; i < M_TILE * kKB2P; i += 512) {
      const int r = i / kKB2P;
      sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
    }
    if (tid < rows) {
      sm_tok[tid] = __ldg(a.perm_tok + base + tid);
      sm_slot[tid] = __ldg(perm_slot + base + tid);
    }
    {
      const bool cmp2 = CS && a.w.c2.compact;
      const uint8_t* s2_e = cmp2 ? a.w.s2 : (a.w.s2 + (size_t)e * kS2P);
      const uint32_t* c2_e = CS ? a.w.c2.code + (size_t)e * kT2P * kB2P : nullptr;
      for (int idx = tid; idx < 16 * NS * 8; idx += 512) {
        const int g8 = idx & 7, p = (idx >> 3) % NS, ng16 = idx / (NS * 8);
        const int n16 = cb256 * 16 + ng16;
        uint32_t sw;
        if constexpr (CS) {
          const uint32_t fl = __ldg(c2_e + (size_t)n16 * kB2P + kP2P);
          sw = ldg32_cs_scale<true>(fl, 1u << p, cmp2 ? nullptr : (s2_e + (((size_t)n16 * kP2P + p) * 8 + g8) * 4),
                                    c2_e + (size_t)n16 * kB2P + p, a.w.s2 + g8 * 4, cmp2, pol_w);
          if (!(fl >> p & 1u)) sw = ((sw >> g8) & 0x01010101u) + a.w.c2.base4;
        } else {
          sw = ldg32<true>(s2_e + (((size_t)n16 * kP2P + p) * 8 + g8) * 4, pol_w);
        }
        sSW[idx] = sw;
      }
    }

    float acc[4][4][4];
    if (warp_active) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
    }

    cp_async_wait<1>();
    if constexpr (TMA) {
      if (tid == 0) mbar_wait(&tma_mbar[0], tma_ph & 1u);
      tma_ph ^= 1u;
    }
    __syncthreads();

    const int cl = lane >> 4;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      if (p + 2 < NS) issue_stage((p + 2) % ST, p + 2);
      if (warp_active) {
        const uint32_t A_st = smA0 + (uint32_t)((p % ST) * 4096);
        const uint4* B_cur = smB + (p % ST) * 512;
        const uint4 w0 = B_cur[(2 * nw) * 32 + lane];
        const uint4 w1 = B_cur[(2 * nw + 1) * 32 + lane];
        const uint32_t sw0 = sSW[((2 * nw) * NS + p) * 8 + g];
        const uint32_t sw1 = sSW[((2 * nw + 1) * NS + p) * 8 + g];
        const uint32_t sfb0 = sw0 & 0xFFFFu, sfb1 = sw0 >> 16;
        const uint32_t sfb2 = sw1 & 0xFFFFu, sfb3 = sw1 >> 16;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int rl = mw * 64 + mi * 16 + (lane & 15);
          uint32_t a0, a1, a2, a3;
          ldsm4(A_st + (uint32_t)(rl * 32 + 16 * (cl ^ ((rl >> 2) & 1))), a0, a1, a2, a3);
          const int ar = mw * 64 + mi * 16 + g + 8 * (lane & 1);
          const uint32_t sfa = *reinterpret_cast<const uint16_t*>(sS + ar * kKB2P + 2 * p);
          mma_mxf4_k64(acc[mi][0], a0, a1, a2, a3, w0.x, w0.y, sfa, sfb0);
          mma_mxf4_k64(acc[mi][1], a0, a1, a2, a3, w0.z, w0.w, sfa, sfb1);
          mma_mxf4_k64(acc[mi][2], a0, a1, a2, a3, w1.x, w1.y, sfa, sfb2);
          mma_mxf4_k64(acc[mi][3], a0, a1, a2, a3, w1.z, w1.w, sfa, sfb3);
        }
      }
      if (p + 2 < NS) {
        cp_async_wait<1>();
      } else if (p + 1 < NS) {
        cp_async_wait<0>();
      }
      if constexpr (TMA) {
        if (p + 1 < NS) {
          const int nxt = (p + 1) % ST;
          if (tid == 0) mbar_wait(&tma_mbar[nxt], (tma_ph >> nxt) & 1u);
          tma_ph ^= (1u << nxt);
        }
      }
      __syncthreads();
    }

    if (warp_active) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mw * 64 + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = 32 * nw + 8 * j + 2 * t;
          const int c8 = (c >> 3) ^ (r0 & 3), sub = c & 7;
          const int c8_1 = (c >> 3) ^ (r1 & 3);
          if (r0 < rows)
            *reinterpret_cast<uint32_t*>(&sO[r0 * N_TILE + (c8 << 3) + sub]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          if (r1 < rows)
            *reinterpret_cast<uint32_t*>(&sO[r1 * N_TILE + (c8_1 << 3) + sub]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
    __syncthreads();

    const uint32_t tk_base = (uint32_t)g_idx * 6u;
    const bool is_last_grp = (g_idx == n_bands - 1);
    const uint64_t s_dmr = s0_dmr + (uint64_t)g_idx;
    uint8_t* sb_dmr_u8 = comm::send_buf(ch, s_dmr);
    // kSlots=3 ring safety before reusing send_buf[slot(s_dmr)]:
    //   With DSGB10_PF_DMR_RACE_FIX=1 (MiaAI PR #37/#38/#40):
    //   - Band kSlots-1 (g_idx==2) ALREADY reuses the preceding collective's send_buf slot (slot(s0-1))!
    //     Requiring band 0 arrival from all peers (rs_arrived >= 1 && ch.ready >= s0) proves every peer
    //     completed the preceding collective and entered W2 before persistent CTAs overwrite slot(s0-1).
    //   - For g_idx >= kSlots (3+), requiring rs_consumed >= g_idx-kSlots+1 && rs_arrived >= g_idx-kSlots+2
    //     && ch.ready >= s_dmr-(kSlots-1) guarantees both local reads and peer NIC transfers finished.
    const int min_guard_g = race_fix ? (comm::kSlots - 1) : comm::kSlots;
    if (g_idx >= min_guard_g) {
      if (tid == 0) {
        const uint32_t need_c = g_idx >= comm::kSlots ? (uint32_t)(g_idx - comm::kSlots + 1) : 0u;
        const uint32_t need_a = (uint32_t)(g_idx - comm::kSlots + 2);
        if (race_fix) {
          const uint64_t need_ready = s_dmr - (uint64_t)(comm::kSlots - 1);
          while (ld_acq_gpu_u32(rs_consumed) < need_c || ld_acq_gpu_u32(rs_arrived) < need_a ||
                 comm::ld_acquire_gpu(ch.ready) < need_ready)
            __nanosleep(32u);
        } else {
          while (ld_acq_gpu_u32(rs_consumed) < need_c || ld_acq_gpu_u32(rs_arrived) < need_a) __nanosleep(32u);
        }
      }
      __syncthreads();
    }

    for (int half = 0; half < 2; ++half) {
      const int r_base = half * 64;
      const int h_valid = min(64, max(0, rows - r_base));
      if (h_valid <= 0) break;

      uint32_t rem_mask = 0u;
#pragma unroll
      for (int rs = 0; rs < 4; ++rs)
        if (warp + rs * 16 < h_valid) rem_mask |= (1u << rs);

      int my_tok = 0;
      uint32_t my_slot = 0u;
      uint32_t* my_tptr = nullptr;
      if (lane < 4 && ((rem_mask >> lane) & 1u)) {
        const int lr = r_base + warp + lane * 16;
        my_tok = sm_tok[lr];
        my_slot = (uint32_t)sm_slot[lr];
        my_tptr = tickets + (size_t)my_tok;
      }

      int empty_sweeps = 0;
      while (rem_mask != 0u) {
        bool lane_ready = false;
        if (lane < 4 && ((rem_mask >> lane) & 1u)) {
          const uint32_t expected = tk_base + my_slot;
          lane_ready = (expected == 0u) ? true : (ld_acq_gpu_u32(my_tptr) == expected);
        }
        const uint32_t ready_mask = __ballot_sync(0xFFFFFFFFu, lane_ready) & 0xFu;
        if (ready_mask == 0u) {
          ++empty_sweeps;
          if (empty_sweeps > 8) __nanosleep(64u);
          else if (empty_sweeps > 2) __nanosleep(32u);
          continue;
        }
        empty_sweeps = 0;
        rem_mask &= ~ready_mask;
        uint32_t rel_mask = 0u;

#pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
          if ((ready_mask & (1u << rs)) == 0u) continue;
          const int lr = r_base + warp + rs * 16;
          const int tok = sm_tok[lr];
          const uint32_t slot = (uint32_t)sm_slot[lr];
          float4* acc_f4 = reinterpret_cast<float4*>(band + (size_t)tok * N_TILE);

          const int c4_0 = lane, c4_1 = lane + 32;
          const uint2 bv0 = *reinterpret_cast<const uint2*>(
              &sO[lr * N_TILE + (((c4_0 >> 1) ^ (lr & 3)) << 3) + ((c4_0 & 1) << 2)]);
          const uint2 bv1 = *reinterpret_cast<const uint2*>(
              &sO[lr * N_TILE + (((c4_1 >> 1) ^ (lr & 3)) << 3) + ((c4_1 & 1) << 2)]);
          float4 v0 = make_float4(bf16_lo(bv0.x), bf16_hi(bv0.x), bf16_lo(bv0.y), bf16_hi(bv0.y));
          float4 v1 = make_float4(bf16_lo(bv1.x), bf16_hi(bv1.x), bf16_lo(bv1.y), bf16_hi(bv1.y));

          float4 a0, a1;
          if (slot == 0u) {
            a0 = v0;
            a1 = v1;
          } else {
            const uint64_t rpol = (slot == 5u && is_last_grp) ? pol_ef : pol_el;
            a0 = ldg_cg_f4(acc_f4 + lane, rpol);
            a1 = ldg_cg_f4(acc_f4 + lane + 32, rpol);
            a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
            a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
            a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
            a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
          }

          if (slot < 5u) {
            rel_mask |= (1u << rs);
            stg_cg_f4(acc_f4 + lane, a0, pol_el);
            stg_cg_f4(acc_f4 + lane + 32, a1, pol_el);
          } else {
            if constexpr (ADD_SHOUT) {
              uint2 sv0, sv1;
              asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                           : "=r"(sv0.x), "=r"(sv0.y)
                           : "l"(a.shout + (size_t)tok * kDimP + col_global + 4 * lane), "l"(pol_ef));
              asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                           : "=r"(sv1.x), "=r"(sv1.y)
                           : "l"(a.shout + (size_t)tok * kDimP + col_global + 128 + 4 * lane), "l"(pol_ef));
              a0.x = __fadd_rn(a0.x, bf16_lo(sv0.x)); a0.y = __fadd_rn(a0.y, bf16_hi(sv0.x));
              a0.z = __fadd_rn(a0.z, bf16_lo(sv0.y)); a0.w = __fadd_rn(a0.w, bf16_hi(sv0.y));
              a1.x = __fadd_rn(a1.x, bf16_lo(sv1.x)); a1.y = __fadd_rn(a1.y, bf16_hi(sv1.x));
              a1.z = __fadd_rn(a1.z, bf16_lo(sv1.y)); a1.w = __fadd_rn(a1.w, bf16_hi(sv1.y));
            }
            int dst_tok = tok;
            if (ab_qh > 0) {
              const int mh = 4 * ab_qh;
              const int hid = tok >= mh ? 1 : 0;
              const int loc = tok - hid * mh;
              const int rid = loc / ab_qh;
              dst_tok = rid * rq + hid * ab_qh + (loc - rid * ab_qh);
            }
            if constexpr (kBf16Wire) {
              uint2* out_u2 = reinterpret_cast<uint2*>(sb_dmr_u8 + (size_t)dst_tok * (N_TILE * 2));
              stg_cg_u2(out_u2 + lane, make_uint2(pack_bf16x2(a0.x, a0.y), pack_bf16x2(a0.z, a0.w)), pol_ef);
              stg_cg_u2(out_u2 + lane + 32, make_uint2(pack_bf16x2(a1.x, a1.y), pack_bf16x2(a1.z, a1.w)), pol_ef);
            } else {
              float4* out_f4 = reinterpret_cast<float4*>(sb_dmr_u8 + (size_t)dst_tok * (N_TILE * 4));
              stg_cg_f4(out_f4 + lane, a0, pol_ef);
              stg_cg_f4(out_f4 + lane + 32, a1, pol_ef);
            }
            if (is_last_grp) {
              __syncwarp();
              if (lane < 8) asm volatile("discard.global.L2 [%0], 128;" ::"l"(acc_f4 + lane * 8) : "memory");
              if (lane == 0) tickets[(size_t)tok] = 0u;
            } else {
              rel_mask |= (1u << rs);
            }
          }
        }
        if (rel_mask != 0u) {
          if (!one_fence) fence_acq_rel_gpu();
          __syncwarp();
          if (lane < 4 && ((rel_mask >> lane) & 1u)) st_rel_gpu_u32(my_tptr, tk_base + my_slot + 1u);
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      sm_last_tile = (atomicAdd(band_done + g_idx, 1u) == (uint32_t)(nt - 1));
    }
    __syncthreads();
    if (sm_last_tile) {
      if (4 * rq > a.M) {
        const int pad_rows = 4 * rq - a.M;
        constexpr int kVecsPerRow = kBf16Wire ? (N_TILE / 8) : (N_TILE / 4);  // 32 or 64 uint4s per row
        uint4* sb_u4 = reinterpret_cast<uint4*>(sb_dmr_u8);
        for (int i = tid; i < pad_rows * kVecsPerRow; i += 512) {
          const int r = i / kVecsPerRow, v = i % kVecsPerRow;
          sb_u4[(size_t)(a.M + r) * kVecsPerRow + v] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
      }
      if (tid == 0) {
        // Strict ring.h kSlots=3 post invariant:
        //   post s0 + g_idx only after s0 + (g_idx - 1) arrived from all ranks AND s0 + (g_idx - 2) was consumed!
        if (g_idx >= 1) {
          const uint32_t need_a = (uint32_t)g_idx;
          const uint32_t need_c = g_idx >= comm::kSlots - 1 ? (uint32_t)(g_idx - comm::kSlots + 2) : 0u;
          if (race_fix) {
            while (ld_acq_gpu_u32(rs_arrived) < need_a || ld_acq_gpu_u32(rs_consumed) < need_c ||
                   comm::ld_acquire_gpu(ch.ready) < s_dmr - 1)
              __nanosleep(32u);
          } else {
            while (ld_acq_gpu_u32(rs_arrived) < need_a || ld_acq_gpu_u32(rs_consumed) < need_c) __nanosleep(32u);
          }
        }
        asm volatile("fence.acq_rel.sys;" ::: "memory");
        comm::Flag* f = ch.post[comm::slot(s_dmr)];
        comm::st_relaxed_sys_u32(&f->nbytes, (uint32_t)((size_t)4 * rq * N_TILE * (kBf16Wire ? 2u : 4u)));
        comm::st_relaxed_sys_u32(&f->op, comm::kOpReduceScatter);
        comm::st_release_sys(&f->seq, s_dmr);
      }
    }
  }
}

// Wave 2B: 2-CTA Direct-MR reduce-scatter finish across all 20 bands with optional dp_sh `sh_sub` add.
template <bool kBf16Wire>
__global__ void __launch_bounds__(256) k_rs_finish_dmr_all(
    comm::DevChannel ch, int n_bands, int rq, const __nv_bfloat16* __restrict__ sh_sub,
    __nv_bfloat16* __restrict__ out, size_t ld_out, uint32_t* __restrict__ rs_arr,
    uint32_t* __restrict__ rs_consumed, uint32_t* __restrict__ rs_arrived, int race_fix) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  constexpr uint32_t kChunksPerRow = kBf16Wire ? 32u : 64u;
  constexpr size_t kRowBytes = kBf16Wire ? (256u * 2u) : (256u * 4u);
  const uint32_t pl = (uint32_t)((size_t)rq * kChunksPerRow);
  const size_t qoff = (size_t)ch.rank * (size_t)rq * kRowBytes;
  for (int bi = 0; bi < n_bands; ++bi) {
    const uint64_t s = s0 + (uint64_t)bi;
    comm::wait_all(ch, s);
    // MiaAI PR #37: wait_all only publishes ch.ready when gridDim.x > 1; publish for gridDim.x == 1 too.
    if (race_fix && gridDim.x == 1 && threadIdx.x == 0) comm::st_release_gpu(ch.ready, s);
    if (blockIdx.x == 0 && threadIdx.x == 0) st_rel_gpu_u32(rs_arrived, (uint32_t)(bi + 1));
    const int col0 = bi * 256;
    for (uint32_t j = t0; j < pl; j += stride) {
      if constexpr (kBf16Wire) {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        const int r = (int)(j >> 5), col = col0 + (int)((j & 31u) << 3);
        if (sh_sub) {
          const uint4 sv = *reinterpret_cast<const uint4*>(sh_sub + (size_t)r * ld_out + col);
          f[0] += bf16_lo(sv.x); f[1] += bf16_hi(sv.x); f[2] += bf16_lo(sv.y); f[3] += bf16_hi(sv.y);
          f[4] += bf16_lo(sv.z); f[5] += bf16_hi(sv.z); f[6] += bf16_lo(sv.w); f[7] += bf16_hi(sv.w);
        }
        *reinterpret_cast<uint4*>(out + (size_t)r * ld_out + col) =
            make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                       pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
      } else {
        float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        const int r = (int)(j >> 6), col = col0 + (int)((j & 63u) << 2);
        if (sh_sub) {
          const uint2 sv = *reinterpret_cast<const uint2*>(sh_sub + (size_t)r * ld_out + col);
          v.x += bf16_lo(sv.x); v.y += bf16_hi(sv.x); v.z += bf16_lo(sv.y); v.w += bf16_hi(sv.y);
        }
        *reinterpret_cast<uint2*>(out + (size_t)r * ld_out + col) =
            make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      if (comm::atom_acq_rel_gpu_add_u32(rs_arr + bi, 1u) == gridDim.x - 1)
        st_rel_gpu_u32(rs_consumed, (uint32_t)(bi + 1));
    }
  }
  comm::finish_grid(ch, s0 + (uint64_t)(n_bands - 1));
}
}  // namespace

void prefill_tune_env(int rank) {
  g_pf_rank = rank;
  const char* e = std::getenv("DSGB10_PF_TUNE");
  if (!e || !*e) return;
  if (*e == '@') {
    g_pf_file = e + 1;
    if (g_pf_file.rfind("~/", 0) == 0 && std::getenv("HOME")) g_pf_file = std::string(std::getenv("HOME")) + g_pf_file.substr(1);
    hc_boundary_split(344, 0), hc_boundary_split(0, 0);  // the split kernel's scratch, once, before the session store is sized
    prefill_tune_poll();
  } else {
    pf_apply(e);
  }
}

void prefill_tune_poll() {
  if (g_pf_file.empty()) return;
  struct stat sb;
  long stamp = -1;
  if (stat(g_pf_file.c_str(), &sb) == 0) stamp = (long)sb.st_mtim.tv_sec * 1000000L + sb.st_mtim.tv_nsec / 1000 + sb.st_size;
  if (stamp == g_pf_stamp) return;
  g_pf_stamp = stamp;
  std::string text;
  if (stamp >= 0)
    if (FILE* f = std::fopen(g_pf_file.c_str(), "r")) {
      char buf[256];
      const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
      std::fclose(f);
      text.assign(buf, n);
      const size_t nl = text.find('\n');
      if (nl != std::string::npos) text.resize(nl);
    }
  pf_apply(text);
}

size_t moe_prefill_workspace_bytes(int M, int E) { return carve(nullptr, M, E).bytes; }
__nv_bfloat16* moe_prefill_shout(void* ws, int M, int E) { return carve(ws, M, E).shout; }

bool moe_prefill_fuses(int M) {
  const size_t P = (size_t)M * kTopK;
  return g_tune.down == 0 ? P * (256 + kInterP) <= (12u << 20) : g_tune.down == 2;
}

void moe_combine_rs(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                    __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks, const __nv_bfloat16* sh_sub,
                    bool bf16_wire) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 8)
    die("moe_combine_rs: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  const MoePWs b = carve(ws, M, E);
  if (!b.dout) die("moe_combine_rs: b.dout is null for M=%d (DSGB10_PF_SKIP_DOUT=1 requires DSGB10_PF_MOE_AT>0)", M);
  CombRsArgs a{b.dout, sh_sub ? nullptr : b.shout, sh_sub, b.pos_srt, M, rq, col0, cols, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const uint32_t piece = (ch.cap / 4) & ~63u;
  if (bf16_wire)
    k_moe_combine_rs<true><<<blocks, 256, 0, st>>>(ch, a, piece);
  else
    k_moe_combine_rs<false><<<blocks, 256, 0, st>>>(ch, a, piece);
  CUDA_CHECK(cudaGetLastError());
}

void quant_mxf4_perm_p(const __nv_bfloat16* x, int M, int K, uint8_t* xq4, uint8_t* xs4, cudaStream_t st) {
  if (M < 1 || K % 32) die("quant_mxf4_perm_p: M=%d K=%d", M, K);
  launch_pdl(k_quant_mxf4_perm, dim3(M), dim3(128), 0, st, true, x, M, K, xq4, xs4);
}

// Wave 28D v2: 2-CTA/SM Blackwell Native-L3 Rank-3 TMA + Warp-Specialized MXFP4 MoE Down kernel (DSGB10_PF_DOWN_TMA=1).
// Drops sO[64][136] (-17,408 B) -> 47,360 B dynamic SMEM -> 2 CTA/SM (16 consumer warps + 2 TMA producer warps/SM!).
// Direct register -> red_add_bf16x2_raw epilogue (0 SMEM, 0 bar.sync), explicit fence.proxy.async.shared::cta after mbar_init.
constexpr int kDownTmaBBytes = 8 * 3 * 512;       // 12,288 B per stage (128B aligned)
constexpr int kDownTmaSwWords = 8 * 3 * 8;        // 192 uint32_t scales per stage (768 B)
constexpr int kDownTmaSmem =
    2 * kDownTmaBBytes +                          // [0 .. 24576)      smB[2] (128B aligned)
    kTileRows * kDownAtFp4Ld +                    // [24576 .. 44032)  sA[64][304] (19,456 B)
    2 * kDownTmaSwWords * 4 +                     // [44032 .. 45568)  smSW[2][192] (1,536 B)
    kTileRows * kKB2P +                           // [45568 .. 46720)  sS[64][18] (1,152 B)
    kTileRows * 4 +                               // [46720 .. 46976)  sTok[64] (256 B)
    10 * 8 * 4 +                                  // [46976 .. 47296)  sfl[10][8] (320 B)
    64;                                           // [47296 .. 47360)  mbar[4] (8B aligned)

template <bool H, bool CS, bool kBf16Strip, bool Compact = false>
__global__ __launch_bounds__(288, 2) void k_moe_down_tma_fp4(MoePArgs a, void* __restrict__ y_strip_v, int strip_cols,
                                                             int ab_qh, const __grid_constant__ CUtensorMap tmW2) {
  constexpr int LDA = kDownAtFp4Ld;
  extern __shared__ __align__(128) uint8_t dsm[];
  uint4* smB = reinterpret_cast<uint4*>(dsm);                                       // [2][768]
  uint8_t* sA = dsm + 2 * kDownTmaBBytes;                                           // [64][304]
  uint32_t* smSW = reinterpret_cast<uint32_t*>(sA + kTileRows * LDA);               // [2][192]
  uint8_t* sS = reinterpret_cast<uint8_t*>(smSW + 2 * kDownTmaSwWords);             // [64][18]
  int* sTok = reinterpret_cast<int*>(sS + kTileRows * kKB2P);                       // [64]
  uint32_t* sfl = reinterpret_cast<uint32_t*>(sTok + kTileRows);                    // [80]
  uint64_t* mbar = reinterpret_cast<uint64_t*>(sfl + 80);                           // [4]

  const int tid = threadIdx.x;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int cb1 = a.cb0 + blockIdx.x * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const uint64_t pol_w = l2_policy(((a.l2 & 16) != 0) || ((a.l2 & 2) && te.w <= kTileRows));
  const uint64_t pol_h = l2_policy((a.l2 & 8) ? 1 : (a.l2 & 4 ? 2 : 0));

  if (tid == 0) {
    mbar_init(&mbar[0], 33u);   // full[0]: 32 producer threads + 1 TMA expect_tx
    mbar_init(&mbar[1], 33u);   // full[1]
    mbar_init(&mbar[2], 256u);  // empty[0]: 256 consumer threads
    mbar_init(&mbar[3], 256u);  // empty[1]
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid < rows) {
    int tk = a.perm_tok[base + tid];
    if (ab_qh > 0) {
      const int mh = 4 * ab_qh;
      const int hid = tk >= mh ? 1 : 0;
      const int loc = tk - hid * mh;
      const int rid = loc / ab_qh;
      tk = rid * (ab_qh << 1) + hid * ab_qh + (loc - rid * ab_qh);
    }
    sTok[tid] = tk;
  }
  if constexpr (CS) {
    if (tid < nb * 8) {
      const int b = tid >> 3, nt = tid & 7;
      sfl[tid] = __ldg(a.w.c2.code + ((size_t)e * kT2P + (cb1 + b) * 8 + nt) * kB2P + kP2P);
    }
  }
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * kKB2P; i += 288) {
    const int r = i / kKB2P, blk = i % kKB2P;
    cp_async16<H>(sA0 + r * LDA + 16 * blk,
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP4 + 16 * blk, r < rows, pol_h);
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + blk] : 127;
  }
  dsk::cp_async_commit();
  dsk::cp_async_wait<0>();
  __syncthreads();

  if (tid >= 256) {
    // ---- 1 Producer Warp (32 threads): continuous 2-stage TMA for W2 + pre-unpacked scales ----
    const int pt = tid - 256;
    const uint32_t smB0 = smem_addr(smB);
    constexpr bool kCmp2 = CS && Compact;
    uint32_t empty_ph = 0u;
    int stage_idx = 0;
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
      const int nq_base = (cb1 + b) * 8;
      for (int ch = 0; ch < 3; ++ch) {
        const int st = stage_idx & 1;
        if (stage_idx >= 2) {
          mbar_wait(&mbar[2 + st], (empty_ph >> st) & 1u);
          empty_ph ^= (1u << st);
        }
        if (pt == 0) {
          mbar_expect_tx(&mbar[st], (uint32_t)kDownTmaBBytes);
          tma_load_3d_hint<H>(smB0 + (uint32_t)(st * kDownTmaBBytes), &tmW2, smem_addr(&mbar[st]),
                              0, 4 * (ch * 3), e * kT2P + nq_base, pol_w);
        }
        const int p0 = ch * 3;
        uint32_t* sw_dst = smSW + st * kDownTmaSwWords;
#pragma unroll
        for (int it = 0; it < 6; ++it) {
          const int idx = pt + it * 32;  // 0..191: [nt 0..7][u 0..2][g8 0..7]
          const int g8 = idx & 7;
          const int t24 = idx >> 3;      // 0..23
          const int nt = t24 / 3;
          const int u = t24 - nt * 3;
          const int p = p0 + u;
          const int nq = nq_base + nt;
          uint32_t sw;
          if constexpr (CS) {
            const uint32_t fl = sfl[b * 8 + nt];
            const uint32_t* cp = a.w.c2.code + ((size_t)e * kT2P + nq) * kB2P + p;
            sw = ldg32_cs_scale_t<H, kCmp2>(
                fl, 1u << p,
                kCmp2 ? nullptr : (a.w.s2 + (size_t)e * kS2P + (((size_t)nq * kP2P + p) * 8 + g8) * 4),
                cp, a.w.s2 + g8 * 4, pol_w);
            if (!(fl >> p & 1u)) sw = ((sw >> g8) & 0x01010101u) + a.w.c2.base4;
          } else {
            sw = ldg32<H>(a.w.s2 + (size_t)e * kS2P + (((size_t)nq * kP2P + p) * 8 + g8) * 4, pol_w);
          }
          sw_dst[idx] = sw;
        }
        mbar_arrive(&mbar[st]);
        ++stage_idx;
      }
    }
    return;
  }

  // ---- 8 Consumer Warps (256 threads): 2x4 warp grid (mw in 0..1 -> 32 rows, nw in 0..3 -> 32 cols) ----
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mw = warp >> 2, nw = warp & 3;
  const int row_base = mw * 32;
  const int mt = min(2, max(0, (rows - row_base + 15) >> 4));
  uint32_t full_ph = 0u;
  int stage_idx = 0;

  for (int b = 0; b < nb; ++b) {
    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      const int st = stage_idx & 1;
      mbar_wait(&mbar[st], (full_ph >> st) & 1u);
      full_ph ^= (1u << st);
      if (mt > 0) {
        const uint4* B = smB + st * 768;
        const uint32_t* SW = smSW + st * kDownTmaSwWords;
        const int p0 = ch * 3;
#pragma unroll
        for (int u = 0; u < 3; ++u) {
          const int p = p0 + u;
          const int b0 = 2 * p, b1 = 2 * p + 1;
          const uint4 w0 = B[((2 * nw + 0) * 3 + u) * 32 + lane];
          const uint4 w1 = B[((2 * nw + 1) * 3 + u) * 32 + lane];
          const uint32_t sw0 = SW[((2 * nw + 0) * 3 + u) * 8 + g];
          const uint32_t sw1 = SW[((2 * nw + 1) * 3 + u) * 8 + g];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            if (mi >= mt) break;
            const int r0 = row_base + mi * 16 + g, r1 = r0 + 8;
            const uint32_t af0 = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * b0 + 4 * t);
            const uint32_t af1 = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * b0 + 4 * t);
            const uint32_t af2 = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * b1 + 4 * t);
            const uint32_t af3 = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * b1 + 4 * t);
            const int ar = r0 + 8 * (lane & 1);
            const uint32_t sfa = *reinterpret_cast<const uint16_t*>(sS + ar * kKB2P + b0);
            mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w0.x, w0.y, sfa, sw0 & 0xFFFFu);
            mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w0.z, w0.w, sfa, sw0 >> 16);
            mma_mxf4_k64(acc[mi][2], af0, af1, af2, af3, w1.x, w1.y, sfa, sw1 & 0xFFFFu);
            mma_mxf4_k64(acc[mi][3], af0, af1, af2, af3, w1.z, w1.w, sfa, sw1 >> 16);
          }
        }
      }
      mbar_arrive(&mbar[2 + st]);
      ++stage_idx;
    }

    const int c_off = (cb1 - a.cb0 + b) * 128 + 32 * nw + 2 * t;
    if constexpr (kBf16Strip) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        if (mi >= mt) break;
        const int r0 = row_base + mi * 16 + g, r1 = r0 + 8;
        if (r0 < rows) {
          __nv_bfloat16* p0 = static_cast<__nv_bfloat16*>(y_strip_v) + (size_t)sTok[r0] * strip_cols + c_off;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            red_add_bf16x2_raw(p0 + 8 * j, pack_bf16x2(acc[mi][j][0], acc[mi][j][1]));
        }
        if (r1 < rows) {
          __nv_bfloat16* p1 = static_cast<__nv_bfloat16*>(y_strip_v) + (size_t)sTok[r1] * strip_cols + c_off;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            red_add_bf16x2_raw(p1 + 8 * j, pack_bf16x2(acc[mi][j][2], acc[mi][j][3]));
        }
      }
    } else {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        if (mi >= mt) break;
        const int r0 = row_base + mi * 16 + g, r1 = r0 + 8;
        if (r0 < rows) {
          float* p0 = static_cast<float*>(y_strip_v) + (size_t)sTok[r0] * strip_cols + c_off;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p0 + 8 * j, acc[mi][j][0], acc[mi][j][1]);
        }
        if (r1 < rows) {
          float* p1 = static_cast<float*>(y_strip_v) + (size_t)sTok[r1] * strip_cols + c_off;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p1 + 8 * j, acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
  }
}


// WAVE34B_DOWN_REG_FP4: Register-Stationary 1.0x W2 Down Kernels (100% 0-ULP, 0 spills, 2 CTAs/SM).
// 256 threads (8 warps, 16 cols/warp = 128 cols/CTA). Loads all kP2P=9 K64 steps of W2 ONCE into
// 45 registers with L2::evict_first (eliminating 6x-12x W2 re-reads), pre-decodes scale codes ONCE,
// streams hq/hs in double-buffered TR=32 row tiles, and stages coalesced BF16/F32 atomics via SMEM.
template <int TR, int CHUNK, bool H, bool CS, bool kBf16Strip, bool Compact = false>
__global__ void __launch_bounds__(256, 2) k_moe_down_reg_chunk_fp4(
    MoePArgs a, void* __restrict__ y_strip_v, int strip_cols, int ab_qh) {
  static_assert(TR == 32 && (CHUNK % 64 == 0), "TR=32, CHUNK multiple of 64");
  constexpr int MT = 2;
  constexpr int LDA = kDownAtFp4Ld;  // 304 B
  constexpr int LDS = 20;            // >= kKB2P (18), 4B aligned
  constexpr int LDO_BF16 = 128 + 8;  // 136 bf16
  constexpr int LDO_F32  = 128 + 4;  // 132 float

  pdl_launch_dependents();
  pdl_wait();

  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int e = te.x;
  const int base = te.y;
  const int off_e = a.off[e];
  const int rel = base - off_e;
  if ((rel & (CHUNK - 1)) != 0) return;
  const int rem_e = te.w - rel;
  const int n_my = rem_e < CHUNK ? rem_e : CHUNK;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cb = a.cb0 + blockIdx.x;
  const int c_base = blockIdx.x * 128;

  __shared__ __align__(16) uint8_t sA[2][TR * LDA];
  __shared__ __align__(16) uint8_t sS[2][TR * LDS];
  __shared__ int sTok[2][TR];
  __shared__ __align__(16) uint32_t sO[kBf16Strip ? 2 : 1][(kBf16Strip ? (TR * LDO_BF16 / 2) : (16 * LDO_F32))];

  const uint64_t pol_w = l2_policy(te.w <= CHUNK ? 1 : 0);
  const uint64_t pol_h = l2_policy((a.l2 & 8) ? 1 : (a.l2 & 4 ? 2 : 0));

  auto prefetch_tile = [&](int stg, int r_off) {
    const int rem = n_my - r_off;
    const int n = rem < TR ? rem : TR;
    if (tid < n) {
      int tk = a.perm_tok[base + r_off + tid];
      if (ab_qh > 0) {
        const int mh = 4 * ab_qh, hid = tk >= mh ? 1 : 0, loc = tk - hid * mh, rid = loc / ab_qh;
        tk = rid * (ab_qh << 1) + hid * ab_qh + (loc - rid * ab_qh);
      }
      sTok[stg][tid] = tk;
    }
    const uint32_t sA_base = smem_addr(sA[stg]);
#pragma unroll
    for (int i = tid; i < TR * kKB2P; i += 256) {
      const int r = i / kKB2P, blk = i % kKB2P;
      const bool ok = r < n;
      cp_async16<H>(sA_base + r * LDA + 16 * blk,
                    a.hq + (size_t)(base + r_off + (ok ? r : 0)) * kInterP4 + 16 * blk, ok, pol_h);
      sS[stg][r * LDS + blk] = ok ? a.hs[(size_t)(base + r_off + r) * kKB2P + blk] : 127;
    }
    dsk::cp_async_commit();
  };

  prefetch_tile(0, 0);

  constexpr bool kCmp2 = CS && Compact;
  const int t16 = cb * 8 + warp;
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)t16 * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = kCmp2 ? (a.w.s2 + g * 4) : (a.w.s2 + (size_t)e * kS2P + ((size_t)t16 * kP2P * 8 + g) * 4);
  const uint32_t* c0 = CS ? (a.w.c2.code + ((size_t)e * kT2P + t16) * kB2P) : nullptr;
  const uint32_t fl = CS ? __ldg(c0 + kP2P) : 0u;

  uint4 w[kP2P];
  uint32_t sw[kP2P];
#pragma unroll
  for (int p = 0; p < kP2P; ++p) {
    w[p] = ldg128<true>(w0 + (size_t)p * 512, pol_w);
    uint32_t sr;
    if constexpr (CS) {
      sr = ldg32_cs_scale_t<true, kCmp2>(fl, 1u << p, kCmp2 ? nullptr : (s0 + (size_t)p * 32), c0 + p, s0, pol_w);
      if (!((fl >> p) & 1u)) sr = ((sr >> g) & 0x01010101u) + a.w.c2.base4;
    } else {
      sr = ldg32<true>(s0 + (size_t)p * 32, pol_w);
    }
    sw[p] = sr;
  }

  int stg = 0;
  for (int r_off = 0; r_off < n_my; r_off += TR) {
    const int n_cur = min(TR, n_my - r_off);
    const int mt_cur = (n_cur + 15) >> 4;
    const bool has_next = (r_off + TR < n_my);
    if (has_next) {
      prefetch_tile(stg ^ 1, r_off + TR);
      dsk::cp_async_wait<1>();
    } else {
      dsk::cp_async_wait<0>();
    }
    __syncthreads();

    float acc[MT][2][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
      acc[mi][0][0] = acc[mi][0][1] = acc[mi][0][2] = acc[mi][0][3] = 0.f;
      acc[mi][1][0] = acc[mi][1][1] = acc[mi][1][2] = acc[mi][1][3] = 0.f;
    }

    const uint8_t* __restrict__ curA = sA[stg];
    const uint8_t* __restrict__ curS = sS[stg];
#pragma unroll
    for (int p = 0; p < kP2P; ++p) {
      const int b0 = 2 * p, b1 = 2 * p + 1;
      const uint32_t sw_lo = sw[p] & 0xFFFFu, sw_hi = sw[p] >> 16;
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        if (mi >= mt_cur) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const uint32_t af0 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b0 + 4 * t);
        const uint32_t af1 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b0 + 4 * t);
        const uint32_t af2 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b1 + 4 * t);
        const uint32_t af3 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b1 + 4 * t);
        const int ar = r0 + 8 * (lane & 1);
        const uint32_t sfa = *reinterpret_cast<const uint16_t*>(curS + ar * LDS + b0);
        mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w[p].x, w[p].y, sfa, sw_lo);
        mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w[p].z, w[p].w, sfa, sw_hi);
      }
    }

    if constexpr (kBf16Strip) {
      __nv_bfloat16* sOb = reinterpret_cast<__nv_bfloat16*>(sO[stg]);
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        if (mi >= mt_cur) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int c = 16 * warp + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(&sOb[r0 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<uint32_t*>(&sOb[r1 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      }
      __syncthreads();
      for (int r = warp; r < n_cur; r += 8) {
        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_strip_v) + (size_t)sTok[stg][r] * strip_cols + c_base;
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(&sOb[r * LDO_BF16]);
        red_add_bf16x2_raw(dst + 2 * lane, src32[lane]);
        red_add_bf16x2_raw(dst + 64 + 2 * lane, src32[32 + lane]);
      }
      if (has_next) __syncthreads();
    } else {
      float* sOf = reinterpret_cast<float*>(sO[0]);
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        if (mi >= mt_cur) break;
        if (mi > 0) __syncthreads();
        const int r0 = g, r1 = g + 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int c = 16 * warp + 8 * j + 2 * t;
          *reinterpret_cast<float2*>(&sOf[r0 * LDO_F32 + c]) = make_float2(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<float2*>(&sOf[r1 * LDO_F32 + c]) = make_float2(acc[mi][j][2], acc[mi][j][3]);
        }
        __syncthreads();
        const int n_h = min(16, n_cur - mi * 16);
        for (int r = warp; r < n_h; r += 8) {
          float* dst = static_cast<float*>(y_strip_v) + (size_t)sTok[stg][mi * 16 + r] * strip_cols + c_base;
          const float2* src2 = reinterpret_cast<const float2*>(&sOf[r * LDO_F32]);
          const float2 v0 = src2[lane], v1 = src2[32 + lane];
          red_add_f32x2(dst + 2 * lane, v0.x, v0.y);
          red_add_f32x2(dst + 64 + 2 * lane, v1.x, v1.y);
        }
      }
      if (has_next) __syncthreads();
    }
    stg ^= 1;
  }
}

template <int TR, bool H, bool CS, bool kBf16Strip, bool Compact = false>
__global__ void __launch_bounds__(256, 2) k_moe_down_reg_s1_fp4(
    MoePArgs a, void* __restrict__ y_strip_v, int strip_cols, int ab_qh) {
  static_assert(TR == 32, "TR=32");
  constexpr int MT = 2;
  constexpr int LDA = kDownAtFp4Ld;
  constexpr int LDS = 20;
  constexpr int LDO_BF16 = 128 + 8;
  constexpr int LDO_F32  = 128 + 4;

  pdl_launch_dependents();
  pdl_wait();

  const int e = blockIdx.y;
  const int n_my = a.cnt[e];
  if (n_my <= 0) return;
  const int base = a.off[e];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cb = a.cb0 + blockIdx.x;
  const int c_base = blockIdx.x * 128;

  __shared__ __align__(16) uint8_t sA[2][TR * LDA];
  __shared__ __align__(16) uint8_t sS[2][TR * LDS];
  __shared__ int sTok[2][TR];
  __shared__ __align__(16) uint32_t sO[kBf16Strip ? 2 : 1][(kBf16Strip ? (TR * LDO_BF16 / 2) : (16 * LDO_F32))];

  const uint64_t pol_w = l2_policy(1);
  const uint64_t pol_h = l2_policy((a.l2 & 8) ? 1 : (a.l2 & 4 ? 2 : 0));

  auto prefetch_tile = [&](int stg, int r_off) {
    const int rem = n_my - r_off;
    const int n = rem < TR ? rem : TR;
    if (tid < n) {
      int tk = a.perm_tok[base + r_off + tid];
      if (ab_qh > 0) {
        const int mh = 4 * ab_qh, hid = tk >= mh ? 1 : 0, loc = tk - hid * mh, rid = loc / ab_qh;
        tk = rid * (ab_qh << 1) + hid * ab_qh + (loc - rid * ab_qh);
      }
      sTok[stg][tid] = tk;
    }
    const uint32_t sA_base = smem_addr(sA[stg]);
#pragma unroll
    for (int i = tid; i < TR * kKB2P; i += 256) {
      const int r = i / kKB2P, blk = i % kKB2P;
      const bool ok = r < n;
      cp_async16<H>(sA_base + r * LDA + 16 * blk,
                    a.hq + (size_t)(base + r_off + (ok ? r : 0)) * kInterP4 + 16 * blk, ok, pol_h);
      sS[stg][r * LDS + blk] = ok ? a.hs[(size_t)(base + r_off + r) * kKB2P + blk] : 127;
    }
    dsk::cp_async_commit();
  };

  prefetch_tile(0, 0);

  constexpr bool kCmp2 = CS && Compact;
  const int t16 = cb * 8 + warp;
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)t16 * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = kCmp2 ? (a.w.s2 + g * 4) : (a.w.s2 + (size_t)e * kS2P + ((size_t)t16 * kP2P * 8 + g) * 4);
  const uint32_t* c0 = CS ? (a.w.c2.code + ((size_t)e * kT2P + t16) * kB2P) : nullptr;
  const uint32_t fl = CS ? __ldg(c0 + kP2P) : 0u;

  uint4 w[kP2P];
  uint32_t sw[kP2P];
#pragma unroll
  for (int p = 0; p < kP2P; ++p) {
    w[p] = ldg128<true>(w0 + (size_t)p * 512, pol_w);
    uint32_t sr;
    if constexpr (CS) {
      sr = ldg32_cs_scale_t<true, kCmp2>(fl, 1u << p, kCmp2 ? nullptr : (s0 + (size_t)p * 32), c0 + p, s0, pol_w);
      if (!((fl >> p) & 1u)) sr = ((sr >> g) & 0x01010101u) + a.w.c2.base4;
    } else {
      sr = ldg32<true>(s0 + (size_t)p * 32, pol_w);
    }
    sw[p] = sr;
  }

  int stg = 0;
  for (int r_off = 0; r_off < n_my; r_off += TR) {
    const int n_cur = min(TR, n_my - r_off);
    const int mt_cur = (n_cur + 15) >> 4;
    const bool has_next = (r_off + TR < n_my);
    if (has_next) {
      prefetch_tile(stg ^ 1, r_off + TR);
      dsk::cp_async_wait<1>();
    } else {
      dsk::cp_async_wait<0>();
    }
    __syncthreads();

    float acc[MT][2][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
      acc[mi][0][0] = acc[mi][0][1] = acc[mi][0][2] = acc[mi][0][3] = 0.f;
      acc[mi][1][0] = acc[mi][1][1] = acc[mi][1][2] = acc[mi][1][3] = 0.f;
    }

    const uint8_t* __restrict__ curA = sA[stg];
    const uint8_t* __restrict__ curS = sS[stg];
#pragma unroll
    for (int p = 0; p < kP2P; ++p) {
      const int b0 = 2 * p, b1 = 2 * p + 1;
      const uint32_t sw_lo = sw[p] & 0xFFFFu, sw_hi = sw[p] >> 16;
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        if (mi >= mt_cur) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const uint32_t af0 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b0 + 4 * t);
        const uint32_t af1 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b0 + 4 * t);
        const uint32_t af2 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b1 + 4 * t);
        const uint32_t af3 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b1 + 4 * t);
        const int ar = r0 + 8 * (lane & 1);
        const uint32_t sfa = *reinterpret_cast<const uint16_t*>(curS + ar * LDS + b0);
        mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w[p].x, w[p].y, sfa, sw_lo);
        mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w[p].z, w[p].w, sfa, sw_hi);
      }
    }

    if constexpr (kBf16Strip) {
      __nv_bfloat16* sOb = reinterpret_cast<__nv_bfloat16*>(sO[stg]);
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        if (mi >= mt_cur) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int c = 16 * warp + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(&sOb[r0 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<uint32_t*>(&sOb[r1 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      }
      __syncthreads();
      for (int r = warp; r < n_cur; r += 8) {
        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_strip_v) + (size_t)sTok[stg][r] * strip_cols + c_base;
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(&sOb[r * LDO_BF16]);
        red_add_bf16x2_raw(dst + 2 * lane, src32[lane]);
        red_add_bf16x2_raw(dst + 64 + 2 * lane, src32[32 + lane]);
      }
      if (has_next) __syncthreads();
    } else {
      float* sOf = reinterpret_cast<float*>(sO[0]);
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        if (mi >= mt_cur) break;
        if (mi > 0) __syncthreads();
        const int r0 = g, r1 = g + 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int c = 16 * warp + 8 * j + 2 * t;
          *reinterpret_cast<float2*>(&sOf[r0 * LDO_F32 + c]) = make_float2(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<float2*>(&sOf[r1 * LDO_F32 + c]) = make_float2(acc[mi][j][2], acc[mi][j][3]);
        }
        __syncthreads();
        const int n_h = min(16, n_cur - mi * 16);
        for (int r = warp; r < n_h; r += 8) {
          float* dst = static_cast<float*>(y_strip_v) + (size_t)sTok[stg][mi * 16 + r] * strip_cols + c_base;
          const float2* src2 = reinterpret_cast<const float2*>(&sOf[r * LDO_F32]);
          const float2 v0 = src2[lane], v1 = src2[32 + lane];
          red_add_f32x2(dst + 2 * lane, v0.x, v0.y);
          red_add_f32x2(dst + 64 + 2 * lane, v1.x, v1.y);
        }
      }
      if (has_next) __syncthreads();
    }
    stg ^= 1;
  }
}


// WAVE36B_DOWN_REG_DMR_FP4: Wave 36B Prefill Rocket #2 — Fused Direct-MR TX inside
// register-stationary 1.0x W2 Down (REG <= 128, STACK: 0, LOCAL: 0, 2 CTAs/SM, strictly 0-ULP).
// Accumulates directly into comm::send_buf(ch, s0 + c) via red_add_bf16x2_raw / red_add_f32x2
// and posts kOpReduceScatter from the last W2 CTA (enforcing kSlots=3 ring credit invariants),
// while p.cs runs slim k_rs_finish_dmr_strips (Wave 36A atom_acq_rel_gpu_add_u32 + post-RX
// retired TX buffer zero-clear for slot s0 + bi + 2).
namespace {

constexpr int kW36bMaxStrips = 40;
constexpr int kW36bCtrlBandDoneOff = 0;                       // [0..39]
constexpr int kW36bCtrlRsArrOff = kW36bMaxStrips;             // [40..79]
constexpr int kW36bCtrlRsZeroArrOff = 2 * kW36bMaxStrips;     // [80..119]
constexpr int kW36bCtrlRsArrived = 3 * kW36bMaxStrips;        // 120
constexpr int kW36bCtrlRsConsumed = 3 * kW36bMaxStrips + 1;   // 121
constexpr int kW36bCtrlRsZeroed = 3 * kW36bMaxStrips + 2;     // 122
constexpr int kW36bCtrlWords = 128;                           // 512 bytes

struct W36bStripPlan {
  int n;
  uint16_t col0[kW36bMaxStrips];
  uint16_t scols[kW36bMaxStrips];
};

struct W36bDmrPost {
  comm::DevChannel ch;
  uint32_t* band_done;
  const uint32_t* rs_arrived;
  const uint32_t* rs_consumed;
  int strip_idx;
  int strip_cols;
  uint32_t tx_bytes;
  int ab_qh;
};

__global__ void __launch_bounds__(256) k_w36b_dmr_prep(
    comm::DevChannel ch, uint32_t* __restrict__ ctrl, int n_strips, size_t z0_u4, size_t z1_u4) {
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  if (t0 < (uint32_t)kW36bCtrlWords) {
    ctrl[t0] = (t0 == (uint32_t)kW36bCtrlRsZeroed) ? (uint32_t)(n_strips >= 2 ? 2 : n_strips) : 0u;
  }
  const uint64_t s0 = comm::next_seq(ch);
  uint4* sb0 = reinterpret_cast<uint4*>(comm::send_buf(ch, s0));
  for (size_t j = t0; j < z0_u4; j += stride) sb0[j] = make_uint4(0u, 0u, 0u, 0u);
  if (n_strips >= 2 && z1_u4 > 0u) {
    uint4* sb1 = reinterpret_cast<uint4*>(comm::send_buf(ch, s0 + 1u));
    for (size_t j = t0; j < z1_u4; j += stride) sb1[j] = make_uint4(0u, 0u, 0u, 0u);
  }
}

__global__ void __launch_bounds__(32) k_w36b_dmr_wait_slot(
    const uint32_t* __restrict__ rs_zeroed, uint32_t need) {
  if (threadIdx.x == 0) {
    while (ld_acq_gpu_u32(rs_zeroed) < need) __nanosleep(32u);
  }
}

template <bool kBf16Wire>
__global__ void __launch_bounds__(256) k_rs_finish_dmr_strips(
    comm::DevChannel ch, W36bStripPlan plan, int rq, const __nv_bfloat16* __restrict__ sh_sub,
    __nv_bfloat16* __restrict__ out, size_t ld_out, uint32_t* __restrict__ ctrl) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  uint32_t* rs_arr = ctrl + kW36bCtrlRsArrOff;
  uint32_t* rs_zero_arr = ctrl + kW36bCtrlRsZeroArrOff;
  uint32_t* rs_arrived = ctrl + kW36bCtrlRsArrived;
  uint32_t* rs_consumed = ctrl + kW36bCtrlRsConsumed;
  uint32_t* rs_zeroed = ctrl + kW36bCtrlRsZeroed;

  constexpr uint32_t kElemB = kBf16Wire ? 2u : 4u;
  constexpr uint32_t kWireEls = kBf16Wire ? 8u : 4u;

  for (int bi = 0; bi < plan.n; ++bi) {
    const uint64_t s = s0 + (uint64_t)bi;
    comm::wait_all(ch, s);
    if (gridDim.x == 1 && threadIdx.x == 0) comm::st_release_gpu(ch.ready, s);
    if (blockIdx.x == 0 && threadIdx.x == 0) st_rel_gpu_u32(rs_arrived, (uint32_t)(bi + 1));

    // Retire & zero-clear send_buf(s0 + bi + 2) (= send_buf(s0 + bi - 1)) immediately:
    //   - wait_all(s) proves every peer posted s => every peer already received s - 1 => our NIC
    //     finished DMA-reading send_buf(s - 1).
    //   - rs_consumed >= bi (or ev_prep for bi == 0) proves all local CTAs finished reading send_buf(s - 1).
    if (bi + 2 < plan.n) {
      if (bi >= 1) {
        if (threadIdx.x == 0) {
          while (ld_acq_gpu_u32(rs_consumed) < (uint32_t)bi) __nanosleep(32u);
        }
        __syncthreads();
      }
      uint4* zbuf = reinterpret_cast<uint4*>(comm::send_buf(ch, s + 2u));
      const size_t z_u4 = (size_t)4 * (size_t)rq * (size_t)plan.scols[bi + 2] * kElemB / 16u;
      for (size_t j = t0; j < z_u4; j += stride) zbuf[j] = make_uint4(0u, 0u, 0u, 0u);
      asm volatile("fence.acq_rel.sys;" ::: "memory");
      __syncthreads();
      if (threadIdx.x == 0) {
        if (comm::atom_acq_rel_gpu_add_u32(rs_zero_arr + bi, 1u) == gridDim.x - 1u)
          st_rel_gpu_u32(rs_zeroed, (uint32_t)(bi + 3));
      }
    }

    const uint32_t scols = (uint32_t)plan.scols[bi];
    const uint32_t col0 = (uint32_t)plan.col0[bi];
    const uint32_t chunks_per_row = scols / kWireEls;
    const uint32_t pl = (uint32_t)rq * chunks_per_row;
    const size_t qoff = (size_t)ch.rank * (size_t)rq * (size_t)scols * kElemB;
    const bool fast256 = (scols == 256u);

    for (uint32_t j = t0; j < pl; j += stride) {
      uint32_t r, lc;
      if (fast256) {
        if constexpr (kBf16Wire) {
          r = j >> 5;
          lc = (j & 31u) << 3;
        } else {
          r = j >> 6;
          lc = (j & 63u) << 2;
        }
      } else {
        r = j / chunks_per_row;
        lc = (j % chunks_per_row) * kWireEls;
      }
      const uint32_t col = col0 + lc;
      if constexpr (kBf16Wire) {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16u, f);
        if (sh_sub) {
          const uint4 sv = *reinterpret_cast<const uint4*>(sh_sub + (size_t)r * ld_out + col);
          f[0] += bf16_lo(sv.x); f[1] += bf16_hi(sv.x); f[2] += bf16_lo(sv.y); f[3] += bf16_hi(sv.y);
          f[4] += bf16_lo(sv.z); f[5] += bf16_hi(sv.z); f[6] += bf16_lo(sv.w); f[7] += bf16_hi(sv.w);
        }
        *reinterpret_cast<uint4*>(out + (size_t)r * ld_out + col) =
            make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                       pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
      } else {
        float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16u);
        if (sh_sub) {
          const uint2 sv = *reinterpret_cast<const uint2*>(sh_sub + (size_t)r * ld_out + col);
          v.x += bf16_lo(sv.x); v.y += bf16_hi(sv.x); v.z += bf16_lo(sv.y); v.w += bf16_hi(sv.y);
        }
        *reinterpret_cast<uint2*>(out + (size_t)r * ld_out + col) =
            make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
      }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
      if (comm::atom_acq_rel_gpu_add_u32(rs_arr + bi, 1u) == gridDim.x - 1u)
        st_rel_gpu_u32(rs_consumed, (uint32_t)(bi + 1));
    }
  }
  comm::finish_grid(ch, s0 + (uint64_t)(plan.n - 1));
}

__device__ __forceinline__ void w36b_dmr_post_grid(const W36bDmrPost& dmr, bool did_work) {
  // Drain every warp's posted red.global.add to HOST_NUMA send_buf before CTA barrier & band_done:
  // bar.sync is .cta-scope only and does not flush other warps' REDG writes to system coherence.
  if (did_work) asm volatile("fence.acq_rel.sys;" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t total = gridDim.x * gridDim.y;
    if (comm::atom_acq_rel_gpu_add_u32(dmr.band_done + dmr.strip_idx, 1u) == total - 1u) {
      const uint64_t s = comm::next_seq(dmr.ch) + (uint64_t)dmr.strip_idx;
      if (dmr.strip_idx >= 1) {
        const uint32_t need_a = (uint32_t)dmr.strip_idx;
        const uint32_t need_c = dmr.strip_idx >= 2 ? (uint32_t)(dmr.strip_idx - 1) : 0u;
        while (ld_acq_gpu_u32(dmr.rs_arrived) < need_a ||
               ld_acq_gpu_u32(dmr.rs_consumed) < need_c ||
               comm::ld_acquire_gpu(dmr.ch.ready) < s - 1u) {
          __nanosleep(32u);
        }
      }
      asm volatile("fence.acq_rel.sys;" ::: "memory");
      comm::Flag* f = dmr.ch.post[comm::slot(s)];
      comm::st_relaxed_sys_u32(&f->nbytes, dmr.tx_bytes);
      comm::st_relaxed_sys_u32(&f->op, comm::kOpReduceScatter);
      comm::st_release_sys(&f->seq, s);
    }
  }
}

}  // namespace

template <int TR, int CHUNK, bool H, bool CS, bool kBf16Strip, bool Compact = false>
__global__ void __launch_bounds__(256, 2) k_moe_down_reg_dmr_fp4(MoePArgs a, W36bDmrPost dmr) {
  static_assert(TR == 32 && (CHUNK % 64 == 0), "TR=32, CHUNK multiple of 64");
  constexpr int MT = 2;
  constexpr int LDA = kDownAtFp4Ld;  // 304 B
  constexpr int LDS = 20;            // >= kKB2P (18), 4B aligned
  constexpr int LDO_BF16 = 128 + 8;  // 136 bf16
  constexpr int LDO_F32 = 128 + 4;   // 132 float

  __shared__ __align__(16) uint8_t sA[2][TR * LDA];
  __shared__ __align__(16) uint8_t sS[2][TR * LDS];
  __shared__ int sTok[2][TR];
  __shared__ __align__(16) uint32_t sO[kBf16Strip ? 2 : 1][(kBf16Strip ? (TR * LDO_BF16 / 2) : (16 * LDO_F32))];

  const int tile = blockIdx.y;
  bool do_work = (tile < *a.ntiles);
  int4 te{};
  int e = 0, base = 0, n_my = 0;
  if (do_work) {
    te = a.tiles[tile];
    e = te.x;
    base = te.y;
    const int off_e = a.off[e];
    const int rel = base - off_e;
    if ((rel & (CHUNK - 1)) != 0) {
      do_work = false;
    } else {
      const int rem_e = te.w - rel;
      n_my = rem_e < CHUNK ? rem_e : CHUNK;
      if (n_my <= 0) do_work = false;
    }
  }

  if (do_work) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int cb = a.cb0 + blockIdx.x;
    const int c_base = blockIdx.x * 128;
    const int strip_cols = dmr.strip_cols;
    const int ab_qh = dmr.ab_qh;
    const uint64_t s_work = comm::next_seq(dmr.ch) + (uint64_t)dmr.strip_idx;
    void* __restrict__ y_strip_v = comm::send_buf(dmr.ch, s_work);

    const uint64_t pol_w = l2_policy(te.w <= CHUNK ? 1 : 0);
    const uint64_t pol_h = l2_policy((a.l2 & 8) ? 1 : (a.l2 & 4 ? 2 : 0));

    auto prefetch_tile = [&](int stg, int r_off) {
      const int rem = n_my - r_off;
      const int n = rem < TR ? rem : TR;
      if (tid < n) {
        int tk = a.perm_tok[base + r_off + tid];
        if (ab_qh > 0) {
          const int mh = 4 * ab_qh, hid = tk >= mh ? 1 : 0, loc = tk - hid * mh, rid = loc / ab_qh;
          tk = rid * (ab_qh << 1) + hid * ab_qh + (loc - rid * ab_qh);
        }
        sTok[stg][tid] = tk;
      }
      const uint32_t sA_base = smem_addr(sA[stg]);
#pragma unroll
      for (int i = tid; i < TR * kKB2P; i += 256) {
        const int r = i / kKB2P, blk = i % kKB2P;
        const bool ok = r < n;
        cp_async16<H>(sA_base + r * LDA + 16 * blk,
                      a.hq + (size_t)(base + r_off + (ok ? r : 0)) * kInterP4 + 16 * blk, ok, pol_h);
        sS[stg][r * LDS + blk] = ok ? a.hs[(size_t)(base + r_off + r) * kKB2P + blk] : 127;
      }
      dsk::cp_async_commit();
    };

    prefetch_tile(0, 0);

    constexpr bool kCmp2 = CS && Compact;
    const int t16 = cb * 8 + warp;
    const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)t16 * kP2P * 32 + lane) * 16;
    const uint8_t* s0 = kCmp2 ? (a.w.s2 + g * 4) : (a.w.s2 + (size_t)e * kS2P + ((size_t)t16 * kP2P * 8 + g) * 4);
    const uint32_t* c0 = CS ? (a.w.c2.code + ((size_t)e * kT2P + t16) * kB2P) : nullptr;
    const uint32_t fl = CS ? __ldg(c0 + kP2P) : 0u;

    uint4 w[kP2P];
    uint32_t sw[kP2P];
#pragma unroll
    for (int p = 0; p < kP2P; ++p) {
      w[p] = ldg128<true>(w0 + (size_t)p * 512, pol_w);
      uint32_t sr;
      if constexpr (CS) {
        sr = ldg32_cs_scale_t<true, kCmp2>(fl, 1u << p, kCmp2 ? nullptr : (s0 + (size_t)p * 32), c0 + p, s0, pol_w);
        if (!((fl >> p) & 1u)) sr = ((sr >> g) & 0x01010101u) + a.w.c2.base4;
      } else {
        sr = ldg32<true>(s0 + (size_t)p * 32, pol_w);
      }
      sw[p] = sr;
    }

    int stg = 0;
    for (int r_off = 0; r_off < n_my; r_off += TR) {
      const int n_cur = min(TR, n_my - r_off);
      const int mt_cur = (n_cur + 15) >> 4;
      const bool has_next = (r_off + TR < n_my);
      if (has_next) {
        prefetch_tile(stg ^ 1, r_off + TR);
        dsk::cp_async_wait<1>();
      } else {
        dsk::cp_async_wait<0>();
      }
      __syncthreads();

      float acc[MT][2][4];
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        acc[mi][0][0] = acc[mi][0][1] = acc[mi][0][2] = acc[mi][0][3] = 0.f;
        acc[mi][1][0] = acc[mi][1][1] = acc[mi][1][2] = acc[mi][1][3] = 0.f;
      }

      const uint8_t* __restrict__ curA = sA[stg];
      const uint8_t* __restrict__ curS = sS[stg];
#pragma unroll
      for (int p = 0; p < kP2P; ++p) {
        const int b0 = 2 * p, b1 = 2 * p + 1;
        const uint32_t sw_lo = sw[p] & 0xFFFFu, sw_hi = sw[p] >> 16;
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt_cur) break;
          const int r0 = mi * 16 + g, r1 = r0 + 8;
          const uint32_t af0 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b0 + 4 * t);
          const uint32_t af1 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b0 + 4 * t);
          const uint32_t af2 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b1 + 4 * t);
          const uint32_t af3 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b1 + 4 * t);
          const int ar = r0 + 8 * (lane & 1);
          const uint32_t sfa = *reinterpret_cast<const uint16_t*>(curS + ar * LDS + b0);
          mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w[p].x, w[p].y, sfa, sw_lo);
          mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w[p].z, w[p].w, sfa, sw_hi);
        }
      }

      if constexpr (kBf16Strip) {
        __nv_bfloat16* sOb = reinterpret_cast<__nv_bfloat16*>(sO[stg]);
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt_cur) break;
          const int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int c = 16 * warp + 8 * j + 2 * t;
            *reinterpret_cast<uint32_t*>(&sOb[r0 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
            *reinterpret_cast<uint32_t*>(&sOb[r1 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
          }
        }
        __syncthreads();
        for (int r = warp; r < n_cur; r += 8) {
          __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_strip_v) + (size_t)sTok[stg][r] * strip_cols + c_base;
          const uint32_t* src32 = reinterpret_cast<const uint32_t*>(&sOb[r * LDO_BF16]);
          red_add_bf16x2_raw(dst + 2 * lane, src32[lane]);
          red_add_bf16x2_raw(dst + 64 + 2 * lane, src32[32 + lane]);
        }
        if (has_next) __syncthreads();
      } else {
        float* sOf = reinterpret_cast<float*>(sO[0]);
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt_cur) break;
          if (mi > 0) __syncthreads();
          const int r0 = g, r1 = g + 8;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int c = 16 * warp + 8 * j + 2 * t;
            *reinterpret_cast<float2*>(&sOf[r0 * LDO_F32 + c]) = make_float2(acc[mi][j][0], acc[mi][j][1]);
            *reinterpret_cast<float2*>(&sOf[r1 * LDO_F32 + c]) = make_float2(acc[mi][j][2], acc[mi][j][3]);
          }
          __syncthreads();
          const int n_h = min(16, n_cur - mi * 16);
          for (int r = warp; r < n_h; r += 8) {
            float* dst = static_cast<float*>(y_strip_v) + (size_t)sTok[stg][mi * 16 + r] * strip_cols + c_base;
            const float2* src2 = reinterpret_cast<const float2*>(&sOf[r * LDO_F32]);
            const float2 v0 = src2[lane], v1 = src2[32 + lane];
            red_add_f32x2(dst + 2 * lane, v0.x, v0.y);
            red_add_f32x2(dst + 64 + 2 * lane, v1.x, v1.y);
          }
        }
        if (has_next) __syncthreads();
      }
      stg ^= 1;
    }
  }

  w36b_dmr_post_grid(dmr, do_work);
}

template <int TR, bool H, bool CS, bool kBf16Strip, bool Compact = false>
__global__ void __launch_bounds__(256, 2) k_moe_down_reg_s1_dmr_fp4(MoePArgs a, W36bDmrPost dmr) {
  static_assert(TR == 32, "TR=32");
  constexpr int MT = 2;
  constexpr int LDA = kDownAtFp4Ld;
  constexpr int LDS = 20;
  constexpr int LDO_BF16 = 128 + 8;
  constexpr int LDO_F32 = 128 + 4;

  __shared__ __align__(16) uint8_t sA[2][TR * LDA];
  __shared__ __align__(16) uint8_t sS[2][TR * LDS];
  __shared__ int sTok[2][TR];
  __shared__ __align__(16) uint32_t sO[kBf16Strip ? 2 : 1][(kBf16Strip ? (TR * LDO_BF16 / 2) : (16 * LDO_F32))];

  const int e = blockIdx.y;
  const int n_my = a.cnt[e];
  if (n_my > 0) {
    const int base = a.off[e];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int cb = a.cb0 + blockIdx.x;
    const int c_base = blockIdx.x * 128;
    const int strip_cols = dmr.strip_cols;
    const int ab_qh = dmr.ab_qh;
    const uint64_t s_work = comm::next_seq(dmr.ch) + (uint64_t)dmr.strip_idx;
    void* __restrict__ y_strip_v = comm::send_buf(dmr.ch, s_work);

    const uint64_t pol_w = l2_policy(1);
    const uint64_t pol_h = l2_policy((a.l2 & 8) ? 1 : (a.l2 & 4 ? 2 : 0));

    auto prefetch_tile = [&](int stg, int r_off) {
      const int rem = n_my - r_off;
      const int n = rem < TR ? rem : TR;
      if (tid < n) {
        int tk = a.perm_tok[base + r_off + tid];
        if (ab_qh > 0) {
          const int mh = 4 * ab_qh, hid = tk >= mh ? 1 : 0, loc = tk - hid * mh, rid = loc / ab_qh;
          tk = rid * (ab_qh << 1) + hid * ab_qh + (loc - rid * ab_qh);
        }
        sTok[stg][tid] = tk;
      }
      const uint32_t sA_base = smem_addr(sA[stg]);
#pragma unroll
      for (int i = tid; i < TR * kKB2P; i += 256) {
        const int r = i / kKB2P, blk = i % kKB2P;
        const bool ok = r < n;
        cp_async16<H>(sA_base + r * LDA + 16 * blk,
                      a.hq + (size_t)(base + r_off + (ok ? r : 0)) * kInterP4 + 16 * blk, ok, pol_h);
        sS[stg][r * LDS + blk] = ok ? a.hs[(size_t)(base + r_off + r) * kKB2P + blk] : 127;
      }
      dsk::cp_async_commit();
    };

    prefetch_tile(0, 0);

    constexpr bool kCmp2 = CS && Compact;
    const int t16 = cb * 8 + warp;
    const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)t16 * kP2P * 32 + lane) * 16;
    const uint8_t* s0 = kCmp2 ? (a.w.s2 + g * 4) : (a.w.s2 + (size_t)e * kS2P + ((size_t)t16 * kP2P * 8 + g) * 4);
    const uint32_t* c0 = CS ? (a.w.c2.code + ((size_t)e * kT2P + t16) * kB2P) : nullptr;
    const uint32_t fl = CS ? __ldg(c0 + kP2P) : 0u;

    uint4 w[kP2P];
    uint32_t sw[kP2P];
#pragma unroll
    for (int p = 0; p < kP2P; ++p) {
      w[p] = ldg128<true>(w0 + (size_t)p * 512, pol_w);
      uint32_t sr;
      if constexpr (CS) {
        sr = ldg32_cs_scale_t<true, kCmp2>(fl, 1u << p, kCmp2 ? nullptr : (s0 + (size_t)p * 32), c0 + p, s0, pol_w);
        if (!((fl >> p) & 1u)) sr = ((sr >> g) & 0x01010101u) + a.w.c2.base4;
      } else {
        sr = ldg32<true>(s0 + (size_t)p * 32, pol_w);
      }
      sw[p] = sr;
    }

    int stg = 0;
    for (int r_off = 0; r_off < n_my; r_off += TR) {
      const int n_cur = min(TR, n_my - r_off);
      const int mt_cur = (n_cur + 15) >> 4;
      const bool has_next = (r_off + TR < n_my);
      if (has_next) {
        prefetch_tile(stg ^ 1, r_off + TR);
        dsk::cp_async_wait<1>();
      } else {
        dsk::cp_async_wait<0>();
      }
      __syncthreads();

      float acc[MT][2][4];
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        acc[mi][0][0] = acc[mi][0][1] = acc[mi][0][2] = acc[mi][0][3] = 0.f;
        acc[mi][1][0] = acc[mi][1][1] = acc[mi][1][2] = acc[mi][1][3] = 0.f;
      }

      const uint8_t* __restrict__ curA = sA[stg];
      const uint8_t* __restrict__ curS = sS[stg];
#pragma unroll
      for (int p = 0; p < kP2P; ++p) {
        const int b0 = 2 * p, b1 = 2 * p + 1;
        const uint32_t sw_lo = sw[p] & 0xFFFFu, sw_hi = sw[p] >> 16;
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt_cur) break;
          const int r0 = mi * 16 + g, r1 = r0 + 8;
          const uint32_t af0 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b0 + 4 * t);
          const uint32_t af1 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b0 + 4 * t);
          const uint32_t af2 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b1 + 4 * t);
          const uint32_t af3 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b1 + 4 * t);
          const int ar = r0 + 8 * (lane & 1);
          const uint32_t sfa = *reinterpret_cast<const uint16_t*>(curS + ar * LDS + b0);
          mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w[p].x, w[p].y, sfa, sw_lo);
          mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w[p].z, w[p].w, sfa, sw_hi);
        }
      }

      if constexpr (kBf16Strip) {
        __nv_bfloat16* sOb = reinterpret_cast<__nv_bfloat16*>(sO[stg]);
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt_cur) break;
          const int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int c = 16 * warp + 8 * j + 2 * t;
            *reinterpret_cast<uint32_t*>(&sOb[r0 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
            *reinterpret_cast<uint32_t*>(&sOb[r1 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
          }
        }
        __syncthreads();
        for (int r = warp; r < n_cur; r += 8) {
          __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_strip_v) + (size_t)sTok[stg][r] * strip_cols + c_base;
          const uint32_t* src32 = reinterpret_cast<const uint32_t*>(&sOb[r * LDO_BF16]);
          red_add_bf16x2_raw(dst + 2 * lane, src32[lane]);
          red_add_bf16x2_raw(dst + 64 + 2 * lane, src32[32 + lane]);
        }
        if (has_next) __syncthreads();
      } else {
        float* sOf = reinterpret_cast<float*>(sO[0]);
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt_cur) break;
          if (mi > 0) __syncthreads();
          const int r0 = g, r1 = g + 8;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int c = 16 * warp + 8 * j + 2 * t;
            *reinterpret_cast<float2*>(&sOf[r0 * LDO_F32 + c]) = make_float2(acc[mi][j][0], acc[mi][j][1]);
            *reinterpret_cast<float2*>(&sOf[r1 * LDO_F32 + c]) = make_float2(acc[mi][j][2], acc[mi][j][3]);
          }
          __syncthreads();
          const int n_h = min(16, n_cur - mi * 16);
          for (int r = warp; r < n_h; r += 8) {
            float* dst = static_cast<float*>(y_strip_v) + (size_t)sTok[stg][mi * 16 + r] * strip_cols + c_base;
            const float2* src2 = reinterpret_cast<const float2*>(&sOf[r * LDO_F32]);
            const float2 v0 = src2[lane], v1 = src2[32 + lane];
            red_add_f32x2(dst + 2 * lane, v0.x, v0.y);
            red_add_f32x2(dst + 64 + 2 * lane, v1.x, v1.y);
          }
        }
        if (has_next) __syncthreads();
      }
      stg ^= 1;
    }
  }

  w36b_dmr_post_grid(dmr, n_my > 0);
}

// WAVE38_1_PF_DOWN_256
#include "prefill_w2_256.cuh"

bool moe_down_reg_dmr_fp4(const comm::DevChannel& ch, void* ws, int M, int E, int rq, const MoeWeights& w,
                          const __nv_bfloat16* sh_sub, __nv_bfloat16* out, size_t ld_out, bool bf16_wire,
                          int n_strips, const int* scols, cudaStream_t st, cudaStream_t cs, int ab_qh, int reg_mode) {
  if (!cs || cs == st) return false;
  if (M < 1 || E < kTopK || E > 1024 || rq < 1 || 4 * rq < M || (ld_out % 8) != 0) return false;
  if (ab_qh < 0 || (ab_qh > 0 && 2 * ab_qh != rq)) return false;
  if (!scols || n_strips < 1 || n_strips > kW36bMaxStrips) return false;
  const bool cs2 = w.c2.code != nullptr;
  if (!cs2 && w.c2.compact) die("moe_down_reg_dmr_fp4: compact exc scales require w.c2.code");

  const size_t elem_b = bf16_wire ? 2u : 4u;
  W36bStripPlan plan{};
  plan.n = n_strips;
  int col_sum = 0;
  int max_scols = 0;
  for (int c = 0; c < n_strips; ++c) {
    const int sc = scols[c];
    if (sc < 128 || sc > 1280 || (sc % 128) != 0) return false;
    plan.col0[c] = (uint16_t)col_sum;
    plan.scols[c] = (uint16_t)sc;
    col_sum += sc;
    if (sc > max_scols) max_scols = sc;
  }
  if (col_sum != kDimP) return false;
  const size_t max_strip_bytes = (size_t)4 * (size_t)rq * (size_t)max_scols * elem_b;
  if (max_strip_bytes > (size_t)ch.cap || max_strip_bytes > 0xffffffffu) return false;

  int mode = reg_mode;
  if (mode <= 0) {
    static const int env_down_reg = [] {
      const char* e = std::getenv("DSGB10_PF_DOWN_REG");
      const int v = e ? std::atoi(e) : 1;
      return (v >= 1 && v <= 3) ? v : 1;
    }();
    mode = env_down_reg;
  }
  if (mode < 1 || mode > 3) mode = 1;

  const MoePWs b = carve(ws, M, E);
  const int P = M * kTopK, maxt = E + P / kTileRows + 1;
  static const bool pf_hq_evict_first = [] {
    const char* e = std::getenv("DSGB10_PF_HQ_EVICT_FIRST");
    return e && std::atoi(e) != 0;
  }();
  static const bool pf_w2_evict = [] {
    const char* e = std::getenv("DSGB10_PF_W2_EVICT");
    return e && std::atoi(e) != 0;
  }();
  int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  if (pf_hq_evict_first && M >= 10240) l2 |= 8;
  if (pf_w2_evict && M >= 10240) l2 |= 16;
  const bool h = l2 != 0;
  const int cs2_mode = !cs2 ? 0 : (w.c2.compact ? 2 : 1);

  static uint32_t* d_ctrl = [] {
    uint32_t* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, (size_t)kW36bCtrlWords * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(p, 0, (size_t)kW36bCtrlWords * sizeof(uint32_t)));
    return p;
  }();
  static thread_local cudaEvent_t ev_prep = nullptr, ev_done = nullptr;
  if (!ev_prep) {
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_prep, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming));
  }
  static const int rsb_use = [] {
    const char* e = std::getenv("DSGB10_PF_DOWN_REG_DMR_RSB");
    const int v = e ? std::atoi(e) : 4;
    return v < 1 ? 1 : (v > 16 ? 16 : v);
  }();

  // 0. Select W2 Direct-MR kernel and preload all kernels BEFORE k_rs_finish_dmr_strips can
  //    start spinning on cs. Under CUDA_MODULE_LOADING=LAZY (default on CUDA 12.2+/13.x) or
  //    compute-sanitizer first-launch instrumentation, loading/instrumenting a new kernel triggers
  //    an implicit context sync that deadlocks against an already-spinning persistent consumer on cs.
  using KD = void (*)(MoePArgs, W36bDmrPost);
  static const KD ks_d1[2][3][2] = {
      {{k_moe_down_reg_dmr_fp4<32, 512, false, false, false, false>, k_moe_down_reg_dmr_fp4<32, 512, false, false, true, false>},
       {k_moe_down_reg_dmr_fp4<32, 512, false, true, false, false>,  k_moe_down_reg_dmr_fp4<32, 512, false, true, true, false>},
       {k_moe_down_reg_dmr_fp4<32, 512, false, true, false, true>,   k_moe_down_reg_dmr_fp4<32, 512, false, true, true, true>}},
      {{k_moe_down_reg_dmr_fp4<32, 512, true, false, false, false>,  k_moe_down_reg_dmr_fp4<32, 512, true, false, true, false>},
       {k_moe_down_reg_dmr_fp4<32, 512, true, true, false, false>,   k_moe_down_reg_dmr_fp4<32, 512, true, true, true, false>},
       {k_moe_down_reg_dmr_fp4<32, 512, true, true, false, true>,    k_moe_down_reg_dmr_fp4<32, 512, true, true, true, true>}},
  };
  static const KD ks_d2[2][3][2] = {
      {{k_moe_down_reg_dmr_fp4<32, 256, false, false, false, false>, k_moe_down_reg_dmr_fp4<32, 256, false, false, true, false>},
       {k_moe_down_reg_dmr_fp4<32, 256, false, true, false, false>,  k_moe_down_reg_dmr_fp4<32, 256, false, true, true, false>},
       {k_moe_down_reg_dmr_fp4<32, 256, false, true, false, true>,   k_moe_down_reg_dmr_fp4<32, 256, false, true, true, true>}},
      {{k_moe_down_reg_dmr_fp4<32, 256, true, false, false, false>,  k_moe_down_reg_dmr_fp4<32, 256, true, false, true, false>},
       {k_moe_down_reg_dmr_fp4<32, 256, true, true, false, false>,   k_moe_down_reg_dmr_fp4<32, 256, true, true, true, false>},
       {k_moe_down_reg_dmr_fp4<32, 256, true, true, false, true>,    k_moe_down_reg_dmr_fp4<32, 256, true, true, true, true>}},
  };
  static const KD ks_d3[2][3][2] = {
      {{k_moe_down_reg_s1_dmr_fp4<32, false, false, false, false>, k_moe_down_reg_s1_dmr_fp4<32, false, false, true, false>},
       {k_moe_down_reg_s1_dmr_fp4<32, false, true, false, false>,  k_moe_down_reg_s1_dmr_fp4<32, false, true, true, false>},
       {k_moe_down_reg_s1_dmr_fp4<32, false, true, false, true>,   k_moe_down_reg_s1_dmr_fp4<32, false, true, true, true>}},
      {{k_moe_down_reg_s1_dmr_fp4<32, true, false, false, false>,  k_moe_down_reg_s1_dmr_fp4<32, true, false, true, false>},
       {k_moe_down_reg_s1_dmr_fp4<32, true, true, false, false>,   k_moe_down_reg_s1_dmr_fp4<32, true, true, true, false>},
       {k_moe_down_reg_s1_dmr_fp4<32, true, true, false, true>,    k_moe_down_reg_s1_dmr_fp4<32, true, true, true, true>}},
  };
  const int m256 = pf_down_256_env();
  const bool use_256 = (m256 > 0);
  if (use_256 && reg_mode <= 0 && m256 >= 2 && m256 <= 3) mode = m256;
  const KD fn = use_256 ? pick_moe_down_reg_256_dmr_fn(mode, h, cs2_mode, bf16_wire)
                        : ((mode == 1) ? ks_d1[h][cs2_mode][bf16_wire]
                                       : (mode == 2 ? ks_d2[h][cs2_mode][bf16_wire] : ks_d3[h][cs2_mode][bf16_wire]));
  const int grid_y = (mode == 3) ? E : maxt;

  static bool fn_loaded[3][2][3][2] = {};
  if (!fn_loaded[mode - 1][h][cs2_mode][bf16_wire]) {
    cudaFuncAttributes fa{};
    CUDA_CHECK(cudaFuncGetAttributes(&fa, (const void*)fn));
    fn_loaded[mode - 1][h][cs2_mode][bf16_wire] = true;
  }
  static bool rs_loaded[2] = {};
  if (!rs_loaded[bf16_wire]) {
    cudaFuncAttributes fa{};
    CUDA_CHECK(cudaFuncGetAttributes(&fa, bf16_wire ? (const void*)k_rs_finish_dmr_strips<true>
                                                    : (const void*)k_rs_finish_dmr_strips<false>));
    rs_loaded[bf16_wire] = true;
  }
  static bool wait_warmed = false;
  if (!wait_warmed) {
    cudaFuncAttributes fa{};
    CUDA_CHECK(cudaFuncGetAttributes(&fa, (const void*)k_w36b_dmr_wait_slot));
    // One-time no-op warm launch (need=0) so k_w36b_dmr_wait_slot is both lazy-loaded and
    // compute-sanitizer instrumented before k_rs_finish_dmr_strips ever spins on cs.
    k_w36b_dmr_wait_slot<<<1, 32, 0, st>>>(d_ctrl + kW36bCtrlRsZeroed, 0u);
    CUDA_CHECK(cudaGetLastError());
    wait_warmed = true;
  }

  // 1. Initialize d_ctrl and zero-clear send_buf(s0) & send_buf(s0 + 1) on st.
  const size_t z0_u4 = (size_t)4 * (size_t)rq * (size_t)plan.scols[0] * elem_b / 16u;
  const size_t z1_u4 = n_strips >= 2 ? ((size_t)4 * (size_t)rq * (size_t)plan.scols[1] * elem_b / 16u) : 0u;
  k_w36b_dmr_prep<<<48, 256, 0, st>>>(ch, d_ctrl, n_strips, z0_u4, z1_u4);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(ev_prep, st));
  CUDA_CHECK(cudaStreamWaitEvent(cs, ev_prep, 0));

  uint32_t* const band_done = d_ctrl + kW36bCtrlBandDoneOff;
  const uint32_t* const rs_arrived = d_ctrl + kW36bCtrlRsArrived;
  const uint32_t* const rs_consumed = d_ctrl + kW36bCtrlRsConsumed;
  const uint32_t* const rs_zeroed = d_ctrl + kW36bCtrlRsZeroed;

  auto launch_strip = [&](int c) {
    if (c >= 2) {
      k_w36b_dmr_wait_slot<<<1, 32, 0, st>>>(rs_zeroed, (uint32_t)(c + 1));
      CUDA_CHECK(cudaGetLastError());
    }
    const int sc = (int)plan.scols[c];
    const int cb0 = (int)plan.col0[c] / 128;
    const int ncb = sc / 128;
    MoePArgs a{nullptr, nullptr, nullptr, nullptr, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok,
               b.perm_w, b.pos_of, b.hq, b.hs, b.dout, b.shout, nullptr, b.done, cb0, ncb, l2, ncb, 0};
    W36bDmrPost dmr{ch, band_done, rs_arrived, rs_consumed, c, sc, (uint32_t)((size_t)4 * rq * sc * elem_b), ab_qh};
    fn<<<dim3(use_256 ? (unsigned)((ncb + 1) / 2) : (unsigned)ncb, (unsigned)grid_y),
         dim3(use_256 ? 512u : 256u), 0, st>>>(a, dmr);
    CUDA_CHECK(cudaGetLastError());
  };

  // 2. Launch strip 0 (c = 0) on st BEFORE launching k_rs_finish_dmr_strips on cs:
  //    strip 0 has zero dependency on k_rs_finish_dmr_strips (posts s0 unconditionally), so any
  //    first-launch runtime/sanitizer instrumentation of fn finishes cleanly before cs starts
  //    spinning, while cs still depends only on ev_prep and overlaps 100% with strip 0 on GPU.
  launch_strip(0);

  // 3. Launch slim k_rs_finish_dmr_strips on high-priority cs after prep completes.
  if (bf16_wire)
    k_rs_finish_dmr_strips<true><<<rsb_use, 256, 0, cs>>>(ch, plan, rq, sh_sub, out, ld_out, d_ctrl);
  else
    k_rs_finish_dmr_strips<false><<<rsb_use, 256, 0, cs>>>(ch, plan, rq, sh_sub, out, ld_out, d_ctrl);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(ev_done, cs));

  // 4. Dispatch remaining register-stationary Direct-MR W2 strips (c = 1..n_strips-1) on st.
  for (int c = 1; c < n_strips; ++c) {
    launch_strip(c);
  }

  CUDA_CHECK(cudaStreamWaitEvent(st, ev_done, 0));
  return true;
}

void moe_prefill_down_at(void* ws, int M, int E, const MoeWeights& w, void* y_strip, bool bf16_strip, int col0,
                         int cols, cudaStream_t st, bool fp4_act, int ab_qh) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || cols > 1280)
    die("moe_prefill_down_at: columns %d +%d", col0, cols);
  const MoePWs b = carve(ws, M, E);
  static const bool pf_hq_evict_first = [] {
    const char* e = std::getenv("DSGB10_PF_HQ_EVICT_FIRST");
    const bool on = e && std::atoi(e) != 0;
    if (on) std::fprintf(stderr, "dsk: DSGB10_PF_HQ_EVICT_FIRST=1 (evict_first pol_h for M >= 10240)\n");
    return on;
  }();
  const int P = M * kTopK, maxt = E + P / kTileRows + 1;
  int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  if (pf_hq_evict_first && M >= 10240) l2 |= 8;
  static const bool pf_w2_evict = [] {
    const char* e = std::getenv("DSGB10_PF_W2_EVICT");
    const bool on = e && std::atoi(e) != 0;
    if (on) std::fprintf(stderr, "dsk: DSGB10_PF_W2_EVICT=1 (evict_first pol_w on W2 for M >= 10240)\n");
    return on;
  }();
  if (pf_w2_evict && M >= 10240) l2 |= 16;
  const int cb0 = col0 / 128, ncb = cols / 128;
  MoePArgs a{nullptr, nullptr, nullptr, nullptr, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok,
             b.perm_w, b.pos_of, b.hq, b.hs, b.dout, b.shout, nullptr, b.done, cb0, ncb, l2, ncb, 0};
  const bool h = l2 != 0, cs2 = w.c2.code != nullptr;
  if (!cs2 && w.c2.compact) die("moe_prefill_down_at: compact exc scales require w.c2.code");
  using K = void (*)(MoePArgs, void*, int);
  if (fp4_act) {
    const int cs2_mode = !cs2 ? 0 : (a.w.c2.compact ? 2 : 1);
    static const int pf_down_reg = [] {
      const char* e = std::getenv("DSGB10_PF_DOWN_REG");
      const int v = e ? std::atoi(e) : 0;
      if (v > 0)
        std::fprintf(stderr, "dsk: DSGB10_PF_DOWN_REG=%d (Wave 34B 1.0x register-stationary W2 Down, 0-ULP)\n", v);
      return v;
    }();
    if (M >= 1024 && try_launch_moe_down_reg_256(a, y_strip, cols, ab_qh, maxt, E, h, cs2_mode, bf16_strip,
                                                 pf_down_reg, st))
      return;
    if (pf_down_reg > 0 && M >= 1024) {
      using KR = void (*)(MoePArgs, void*, int, int);
      if (pf_down_reg == 1) {
        static const KR ksr1[2][3][2] = {
            {{k_moe_down_reg_chunk_fp4<32, 512, false, false, false, false>, k_moe_down_reg_chunk_fp4<32, 512, false, false, true, false>},
             {k_moe_down_reg_chunk_fp4<32, 512, false, true, false, false>,  k_moe_down_reg_chunk_fp4<32, 512, false, true, true, false>},
             {k_moe_down_reg_chunk_fp4<32, 512, false, true, false, true>,   k_moe_down_reg_chunk_fp4<32, 512, false, true, true, true>}},
            {{k_moe_down_reg_chunk_fp4<32, 512, true, false, false, false>,  k_moe_down_reg_chunk_fp4<32, 512, true, false, true, false>},
             {k_moe_down_reg_chunk_fp4<32, 512, true, true, false, false>,   k_moe_down_reg_chunk_fp4<32, 512, true, true, true, false>},
             {k_moe_down_reg_chunk_fp4<32, 512, true, true, false, true>,    k_moe_down_reg_chunk_fp4<32, 512, true, true, true, true>}},
        };
        launch_pdl(ksr1[h][cs2_mode][bf16_strip], dim3(ncb, maxt), dim3(256), 0, st, true, a, y_strip, cols, ab_qh);
        return;
      } else if (pf_down_reg == 2) {
        static const KR ksr2[2][3][2] = {
            {{k_moe_down_reg_chunk_fp4<32, 256, false, false, false, false>, k_moe_down_reg_chunk_fp4<32, 256, false, false, true, false>},
             {k_moe_down_reg_chunk_fp4<32, 256, false, true, false, false>,  k_moe_down_reg_chunk_fp4<32, 256, false, true, true, false>},
             {k_moe_down_reg_chunk_fp4<32, 256, false, true, false, true>,   k_moe_down_reg_chunk_fp4<32, 256, false, true, true, true>}},
            {{k_moe_down_reg_chunk_fp4<32, 256, true, false, false, false>,  k_moe_down_reg_chunk_fp4<32, 256, true, false, true, false>},
             {k_moe_down_reg_chunk_fp4<32, 256, true, true, false, false>,   k_moe_down_reg_chunk_fp4<32, 256, true, true, true, false>},
             {k_moe_down_reg_chunk_fp4<32, 256, true, true, false, true>,    k_moe_down_reg_chunk_fp4<32, 256, true, true, true, true>}},
        };
        launch_pdl(ksr2[h][cs2_mode][bf16_strip], dim3(ncb, maxt), dim3(256), 0, st, true, a, y_strip, cols, ab_qh);
        return;
      } else if (pf_down_reg == 3) {
        static const KR ksr3[2][3][2] = {
            {{k_moe_down_reg_s1_fp4<32, false, false, false, false>, k_moe_down_reg_s1_fp4<32, false, false, true, false>},
             {k_moe_down_reg_s1_fp4<32, false, true, false, false>,  k_moe_down_reg_s1_fp4<32, false, true, true, false>},
             {k_moe_down_reg_s1_fp4<32, false, true, false, true>,   k_moe_down_reg_s1_fp4<32, false, true, true, true>}},
            {{k_moe_down_reg_s1_fp4<32, true, false, false, false>,  k_moe_down_reg_s1_fp4<32, true, false, true, false>},
             {k_moe_down_reg_s1_fp4<32, true, true, false, false>,   k_moe_down_reg_s1_fp4<32, true, true, true, false>},
             {k_moe_down_reg_s1_fp4<32, true, true, false, true>,    k_moe_down_reg_s1_fp4<32, true, true, true, true>}},
        };
        launch_pdl(ksr3[h][cs2_mode][bf16_strip], dim3(ncb, E), dim3(256), 0, st, true, a, y_strip, cols, ab_qh);
        return;
      }
    }

    static const bool pf_down_tma = [] {
      const char* e = std::getenv("DSGB10_PF_DOWN_TMA");
      const bool on = e && std::atoi(e) != 0;
      if (on) std::fprintf(stderr, "dsk: DSGB10_PF_DOWN_TMA=1 (288t warp-specialized Native-L3 Rank-3 TMA k_moe_down_tma_fp4, 0-ULP)\n");
      return on;
    }();
    CUtensorMap tmW2{};
    if (pf_down_tma && get_l3_tmap(a.w.w2, E, kT2P, kP2P, 12u, 8u, tmW2)) {
      using KT = void (*)(MoePArgs, void*, int, int, CUtensorMap);
      static const KT kst[2][3][2] = {
          {{k_moe_down_tma_fp4<false, false, false, false>, k_moe_down_tma_fp4<false, false, true, false>},
           {k_moe_down_tma_fp4<false, true, false, false>, k_moe_down_tma_fp4<false, true, true, false>},
           {k_moe_down_tma_fp4<false, true, false, true>, k_moe_down_tma_fp4<false, true, true, true>}},
          {{k_moe_down_tma_fp4<true, false, false, false>, k_moe_down_tma_fp4<true, false, true, false>},
           {k_moe_down_tma_fp4<true, true, false, false>, k_moe_down_tma_fp4<true, true, true, false>},
           {k_moe_down_tma_fp4<true, true, false, true>, k_moe_down_tma_fp4<true, true, true, true>}},
      };
      static bool smem_ok[2][3][2] = {};
      KT fn = kst[h][cs2_mode][bf16_strip];
      if (!smem_ok[h][cs2_mode][bf16_strip]) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kDownTmaSmem));
        smem_ok[h][cs2_mode][bf16_strip] = true;
      }
      launch_pdl(fn, dim3(1, maxt), dim3(288), kDownTmaSmem, st, true, a, y_strip, cols, ab_qh, tmW2);
      return;
    }
    using K4 = void (*)(MoePArgs, void*, int, int);
    static const K4 ks4[2][2][3][2] = {
        {{{k_moe_down_g_at_fp4<3, false, false, false, false>, k_moe_down_g_at_fp4<3, false, false, true, false>},
          {k_moe_down_g_at_fp4<3, false, true, false, false>, k_moe_down_g_at_fp4<3, false, true, true, false>},
          {k_moe_down_g_at_fp4<3, false, true, false, true>, k_moe_down_g_at_fp4<3, false, true, true, true>}},
         {{k_moe_down_g_at_fp4<3, true, false, false, false>, k_moe_down_g_at_fp4<3, true, false, true, false>},
          {k_moe_down_g_at_fp4<3, true, true, false, false>, k_moe_down_g_at_fp4<3, true, true, true, false>},
          {k_moe_down_g_at_fp4<3, true, true, false, true>, k_moe_down_g_at_fp4<3, true, true, true, true>}}},
        {{{k_moe_down_g_at_fp4<9, false, false, false, false>, k_moe_down_g_at_fp4<9, false, false, true, false>},
          {k_moe_down_g_at_fp4<9, false, true, false, false>, k_moe_down_g_at_fp4<9, false, true, true, false>},
          {k_moe_down_g_at_fp4<9, false, true, false, true>, k_moe_down_g_at_fp4<9, false, true, true, true>}},
         {{k_moe_down_g_at_fp4<9, true, false, false, false>, k_moe_down_g_at_fp4<9, true, false, true, false>},
          {k_moe_down_g_at_fp4<9, true, true, false, false>, k_moe_down_g_at_fp4<9, true, true, true, false>},
          {k_moe_down_g_at_fp4<9, true, true, false, true>, k_moe_down_g_at_fp4<9, true, true, true, true>}}},
    };
    launch_pdl(ks4[g_tune.dring == 9][h][cs2_mode][bf16_strip], dim3(1, maxt), dim3(128), kDownAtFp4Smem, st, true, a,
               y_strip, cols, ab_qh);
    return;
  }
  static const K ks[2][2][2][2] = {
      {{{k_moe_down_g_at<3, false, false, false>, k_moe_down_g_at<3, false, false, true>},
        {k_moe_down_g_at<3, false, true, false>, k_moe_down_g_at<3, false, true, true>}},
       {{k_moe_down_g_at<3, true, false, false>, k_moe_down_g_at<3, true, false, true>},
        {k_moe_down_g_at<3, true, true, false>, k_moe_down_g_at<3, true, true, true>}}},
      {{{k_moe_down_g_at<9, false, false, false>, k_moe_down_g_at<9, false, false, true>},
        {k_moe_down_g_at<9, false, true, false>, k_moe_down_g_at<9, false, true, true>}},
       {{k_moe_down_g_at<9, true, false, false>, k_moe_down_g_at<9, true, false, true>},
        {k_moe_down_g_at<9, true, true, false>, k_moe_down_g_at<9, true, true, true>}}},
  };
  launch_pdl(ks[g_tune.dring == 9][h][cs2][bf16_strip], dim3(1, maxt), dim3(128), kDownAtSmem, st, true, a, y_strip,
             cols);
}

void moe_strip_rs(const comm::DevChannel& ch, void* ws, const void* y_strip, bool bf16_strip, bool add_ws_shout,
                  const __nv_bfloat16* sh_sub, int M, int E, int rq, int col0, int cols, __nv_bfloat16* out,
                  size_t ld_out, bool bf16_wire, cudaStream_t st, int blocks, bool zero_clear) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 8)
    die("moe_strip_rs: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  const MoePWs b = carve(ws, M, E);
  StripRsArgs a{const_cast<void*>(y_strip), add_ws_shout ? b.shout : nullptr, sh_sub, M, rq, col0, cols, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  static const int pf_post_zero_clear = [] {
    const char* e = std::getenv("DSGB10_PF_POST_ZERO_CLEAR");
    const int v = e ? std::atoi(e) : 0;
    if (v > 0) std::fprintf(stderr, "dsk: DSGB10_PF_POST_ZERO_CLEAR=%d (post-wait_all L2-hot strip zero-clear)\n", v);
    return v;
  }();
  const int zmode = zero_clear ? (pf_post_zero_clear > 0 ? 2 : 1) : 0;
  const uint32_t piece = (ch.cap / 4) & ~63u;
  if (zmode == 2) {
    if (bf16_strip) {
      if (bf16_wire) k_moe_strip_rs<true, true, 2><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<true, false, 2><<<blocks, 256, 0, st>>>(ch, a, piece);
    } else {
      if (bf16_wire) k_moe_strip_rs<false, true, 2><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<false, false, 2><<<blocks, 256, 0, st>>>(ch, a, piece);
    }
  } else if (zmode == 1) {
    if (bf16_strip) {
      if (bf16_wire) k_moe_strip_rs<true, true, 1><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<true, false, 1><<<blocks, 256, 0, st>>>(ch, a, piece);
    } else {
      if (bf16_wire) k_moe_strip_rs<false, true, 1><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<false, false, 1><<<blocks, 256, 0, st>>>(ch, a, piece);
    }
  } else {
    if (bf16_strip) {
      if (bf16_wire) k_moe_strip_rs<true, true, 0><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<true, false, 0><<<blocks, 256, 0, st>>>(ch, a, piece);
    } else {
      if (bf16_wire) k_moe_strip_rs<false, true, 0><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<false, false, 0><<<blocks, 256, 0, st>>>(ch, a, piece);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}


bool moe_down_p24a_dmr_fp4(const comm::DevChannel& ch, void* ws, int M, int E, int rq, const MoeWeights& w,
                           const int* idx, bool add_ws_shout, const __nv_bfloat16* sh_sub, __nv_bfloat16* out,
                           size_t ld_out, bool bf16_wire, cudaStream_t st, cudaStream_t cs, int ab_qh) {
  if (M < 1 || E < kTopK || E > 1024 || rq < 1 || 4 * rq < M || ld_out % 8) return false;
  if (ab_qh > 0 && 2 * ab_qh != rq) return false;
  constexpr int kNBands = kDimP / 256;  // 20 bands of 256 cols
  const size_t band_tx_bytes = (size_t)4 * rq * 256 * (bf16_wire ? 2u : 4u);
  if (band_tx_bytes > ch.cap) return false;

  const MoePWs b = carve(ws, M, E);
  if (!b.dout) return false;
  const size_t P = (size_t)M * kTopK, maxt128 = (size_t)E + P / 128 + 1;
  uint8_t* ptr = reinterpret_cast<uint8_t*>(b.dout);
  size_t off = 0;
  auto take = [&](size_t sz) {
    uint8_t* r = ptr + off;
    off += align256(sz);
    return r;
  };
  float* band = reinterpret_cast<float*>(take((size_t)M * 256 * 4));
  uint32_t* tickets = reinterpret_cast<uint32_t*>(take((size_t)M * 4));
  int4* tiles128 = reinterpret_cast<int4*>(take(maxt128 * 16));
  int* ntiles128 = reinterpret_cast<int*>(take(4));
  // Contiguous zeroed control block: [0]=work_ctr, [1..20]=band_done, [21..40]=rs_arr, [41]=rs_consumed, [42]=rs_arrived
  constexpr int kNCtrl = 3 + 2 * kNBands;
  uint32_t* ctrl = reinterpret_cast<uint32_t*>(take((size_t)kNCtrl * 4));
  uint32_t* work_ctr = ctrl;
  uint32_t* band_done = ctrl + 1;
  uint32_t* rs_arr = ctrl + 1 + kNBands;
  uint32_t* rs_consumed = ctrl + 1 + 2 * kNBands;
  uint32_t* rs_arrived = ctrl + 2 + 2 * kNBands;
  uint8_t* perm_slot = take(P);
  if (off > P * kDimP * 2) return false;

  // Prep builds 128-row ascending-expert tiles, zeroes ctrl & tickets (0 cudaMemsetAsync!), and computes perm_slot.
  k_moe_prep_p24a_fp4<<<(M + 255) / 256, 256, 0, st>>>(b.off, E, idx, b.pos_of, M, tiles128, ntiles128, ctrl, kNCtrl,
                                                       tickets, perm_slot);
  CUDA_CHECK(cudaGetLastError());

  static const bool dmr_race_fix = [] {
    const char* e = std::getenv("DSGB10_PF_DMR_RACE_FIX");
    const bool on = e && std::atoi(e) != 0;
    if (on) std::fprintf(stderr, "dsk: DSGB10_PF_DMR_RACE_FIX=1 (PR #37/#38/#40 band-2 + ch.ready guards + compact DMR scratch)\n");
    return on;
  }();
  static const bool w2_one_fence = [] {
    const char* e = std::getenv("DSGB10_W2_ONE_FENCE");
    const bool on = e && std::atoi(e) != 0;
    if (on) std::fprintf(stderr, "dsk: DSGB10_W2_ONE_FENCE=1 (knapcio 2d182b28: skip redundant fence.acq_rel.gpu before st.release.gpu)\n");
    return on;
  }();
  static const int pf_l2sync = [] {
    const char* e = std::getenv("DSGB10_PF_L2SYNC");
    const int m = (e && *e) ? std::atoi(e) : 0;
    if (m > 0) std::fprintf(stderr, "dsk: DSGB10_PF_L2SYNC=%d (tu95/sparking: reset persisting L2 after DMR W2)\n", m);
    return m;
  }();
  static const bool dmr_hq_ef = [] {
    const char* e = std::getenv("DSGB10_PF_HQ_EVICT_FIRST");
    return e && std::atoi(e) != 0;
  }();
  int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  if (dmr_hq_ef && M >= 10240) l2 |= 8;
  const bool cs_flag = w.c2.code != nullptr;
  if (!cs_flag && w.c2.compact) die("moe_down_p24a_dmr_fp4: compact exc scales require w.c2.code");
  MoePArgs a{nullptr, nullptr, idx, nullptr, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok,
             b.perm_w, b.pos_of, b.hq, b.hs, b.dout, b.shout, nullptr, b.done, 0, kColBlocks, l2, 0, kUpPrefetch};

  static const bool pf_tma = !std::getenv("DSGB10_PF_TMA") || std::atoi(std::getenv("DSGB10_PF_TMA")) != 0;
  CUtensorMap tmW2{};
  const bool use_tma = pf_tma && get_l3_tmap(a.w.w2, E, 320, kP2P, 4u, 16u, tmW2);
  using K = void (*)(MoePArgs, const int4*, const int*, uint32_t*, const uint8_t*, float*, uint32_t*, int,
                     CUtensorMap, comm::DevChannel, uint32_t*, const uint32_t*, const uint32_t*, int, int, int, bool);
  static const K ks[2][2][2][2] = {
      {{{k_moe_down_p24a_fp4<false, false, false, false>, k_moe_down_p24a_fp4<false, false, false, true>},
        {k_moe_down_p24a_fp4<false, false, true, false>, k_moe_down_p24a_fp4<false, false, true, true>}},
       {{k_moe_down_p24a_fp4<true, false, false, false>, k_moe_down_p24a_fp4<true, false, false, true>},
        {k_moe_down_p24a_fp4<true, false, true, false>, k_moe_down_p24a_fp4<true, false, true, true>}}},
      {{{k_moe_down_p24a_fp4<false, true, false, false>, k_moe_down_p24a_fp4<false, true, false, true>},
        {k_moe_down_p24a_fp4<false, true, true, false>, k_moe_down_p24a_fp4<false, true, true, true>}},
       {{k_moe_down_p24a_fp4<true, true, false, false>, k_moe_down_p24a_fp4<true, true, false, true>},
        {k_moe_down_p24a_fp4<true, true, true, false>, k_moe_down_p24a_fp4<true, true, true, true>}}},
  };
  K fn = ks[use_tma][cs_flag][add_ws_shout][bf16_wire];
  static bool smem_set[2][2][2][2] = {};
  if (!smem_set[use_tma][cs_flag][add_ws_shout][bf16_wire]) {
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kDownP24aFp4Smem));
    smem_set[use_tma][cs_flag][add_ws_shout][bf16_wire] = true;
  }

  static size_t max_persist = [] {
    int v = 0;
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxPersistingL2CacheSize, 0);
    const int cap_mb = std::getenv("DSGB10_PF_DMR_L2_MB") ? std::atoi(std::getenv("DSGB10_PF_DMR_L2_MB")) : 13;
    const size_t cap = std::min((size_t)v, (size_t)(cap_mb > 0 ? cap_mb : 0) << 20);
    if (cap > 0) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cap);
    return cap;
  }();
  const size_t band_bytes = (size_t)M * 256 * 4;
  cudaStreamAttrValue attr{};
  if (max_persist > 0) {
    if (pf_l2sync > 0) {
      size_t cur_pl = 0;
      if (cudaDeviceGetLimit(&cur_pl, cudaLimitPersistingL2CacheSize) != cudaSuccess || cur_pl < max_persist)
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, max_persist);
    }
    attr.accessPolicyWindow.base_ptr = band;
    attr.accessPolicyWindow.num_bytes = band_bytes;
    attr.accessPolicyWindow.hitRatio =
        band_bytes <= max_persist ? 1.0f : (float)max_persist / (float)band_bytes;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
  }

  static thread_local cudaEvent_t ev_prep = nullptr, ev_done = nullptr;
  if (!ev_prep) {
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_prep, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming));
  }
  static const int rsb = std::getenv("DSGB10_PF_DMR_RSB") ? std::atoi(std::getenv("DSGB10_PF_DMR_RSB")) : 2;
  const int rsb_use = rsb < 1 ? 1 : rsb > 16 ? 16 : rsb;
  const int w2_ctas = std::max(16, 48 - rsb_use);

  // Sync cs after prep so ctrl (rs_arr, rs_consumed, rs_arrived) is zeroed before k_rs_finish_dmr_all starts.
  CUDA_CHECK(cudaEventRecord(ev_prep, st));
  CUDA_CHECK(cudaStreamWaitEvent(cs, ev_prep, 0));
  const int rf = dmr_race_fix ? 1 : 0;
  if (bf16_wire)
    k_rs_finish_dmr_all<true><<<rsb_use, 256, 0, cs>>>(ch, kNBands, rq, sh_sub, out, ld_out, rs_arr, rs_consumed,
                                                       rs_arrived, rf);
  else
    k_rs_finish_dmr_all<false><<<rsb_use, 256, 0, cs>>>(ch, kNBands, rq, sh_sub, out, ld_out, rs_arr, rs_consumed,
                                                        rs_arrived, rf);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(ev_done, cs));

  // ONE persistent 46-CTA W2 launch across all 20 bands (zero inter-band barriers, zero memsets, zero b.dout!).
  fn<<<w2_ctas, 512, kDownP24aFp4Smem, st>>>(a, tiles128, ntiles128, work_ctr, perm_slot, band, tickets, kNBands,
                                             tmW2, ch, band_done, rs_consumed, rs_arrived, rq, ab_qh, rf, w2_one_fence);
  CUDA_CHECK(cudaGetLastError());

  if (max_persist > 0) {
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
  }
  CUDA_CHECK(cudaStreamWaitEvent(st, ev_done, 0));
  if (pf_l2sync > 0 && max_persist > 0) {
    if (pf_l2sync == 1) {
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaCtxResetPersistingL2Cache());
      CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
    } else {
      CUDA_CHECK(cudaCtxResetPersistingL2Cache());
    }
  }
  return true;
}

template <int K>
void moe_prefill_impl(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                      const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg) {
  if (M < 1 || E < K || E > 1024) die("moe_prefill: M=%d E=%d", M, E);
  const MoePWs b = carve(ws, M, E);
  // Fused combine while one column block of all picks' outputs plus the h rows it re-reads per column
  // block (P x (256 + 576) B) fit L2 comfortably: up to M ~ 2.5k (saves ~0.7 ms at M = 2048); beyond,
  // the re-read h rows thrash L2 and a separate combine over outputs in DRAM is faster.
  const bool fused = moe_prefill_fuses(M);
  const bool y_bf16 = (cfg.phases & 32) != 0;
  if (y_bf16 && !fused) die("moe_prefill: y_bf16 requires fused combine (M=%d)", M);
  // Wave 2D: k_moe_down_g reads raw w2 scales only; force G=0 (k_moe_down_p<CS=true>, 0-ULP identical) when compact.
  const int G = (y_bf16 || w.c2.compact)
                    ? 0
                    : (g_tune.dgrp >= 0 ? g_tune.dgrp : fused ? kDownGroupF : g_tune.down_m > 0 && M >= g_tune.down_m ? 10 : kDownGroup);
  const int tr = (cfg.tile_rows == 16 || cfg.tile_rows == 32) && !cfg.fp4_act && G == 0 ? cfg.tile_rows : kTileRows;
  static const bool cap_grid = !std::getenv("DSGB10_MOE_CAP_GRID") || std::atoi(std::getenv("DSGB10_MOE_CAP_GRID")) != 0;
  const int P = M * K;
  const bool capped = cap_grid && cfg.active_cap >= K && cfg.active_cap < E;
  const int maxt = capped ? moe_tile_bound(P, cfg.active_cap, tr) : E + P / tr + 1;
  // L2 priorities (MoePArgs::l2): 7 = weights evict_first unless the expert has several tiles, the
  // combine's single-use traffic evict_first, re-read activations evict_last. At M = 8192 that is
  // 19.2 ms against 21.5 without hints (weights of multi-tile experts stay for their next tile).
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  if (cfg.col0 % 128 || cfg.cols % 128 || cfg.col0 + cfg.cols > kDimP) die("moe_prefill: columns %d +%d", cfg.col0, cfg.cols);
  const int cb0 = cfg.col0 / 128, ncb = cfg.cols ? cfg.cols / 128 : kColBlocks - cb0;
  MoePArgs a{xq, xs, idx, wts, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok, b.perm_w,
             b.pos_of, b.hq, b.hs, b.dout, b.shout, y, b.done, cb0, ncb, l2, 0,
             g_tune.upf >= 0 ? g_tune.upf : kUpPrefetch, K};
  const int ndone = kColBlocks * ((M + kGroupRows - 1) / kGroupRows);
  // The shared expert (compute-bound) can run on a side stream while the routed experts stream
  // their weights; the combine joins both.
  static thread_local cudaEvent_t ev[2] = {nullptr, nullptr};
  const bool fork = cfg.side && (cfg.phases & 2);
  if (fork && !ev[0])
    for (auto& e : ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  if (fork) {
    CUDA_CHECK(cudaEventRecord(ev[0], st));
    CUDA_CHECK(cudaStreamWaitEvent(cfg.side, ev[0], 0));
  }
  if (cfg.phases & 2) {
    const cudaStream_t s2 = fork ? cfg.side : st;
    if (cfg.sh_xq4 && w.sh_w1_4 && w.sh_w3_4 && w.sh_w2_4) {
      gemm_mxf4_swiglu_p(cfg.sh_xq4, cfg.sh_xs4, M, w.sh_w1_4, w.sh_s1_4, w.sh_w3_4, w.sh_s3_4, kInterP, kDimP, b.shq,
                         b.shs, s2);
      gemm_mxf4_k64_p(b.shq, b.shs, M, w.sh_w2_4, w.sh_s2_4, kDimP, kInterP, b.shout, s2);
    } else {
      gemm_fp8_swiglu_p(xq, xs, M, w.sh_w1, w.sh_s1, w.sh_w3, w.sh_s3, kInterP, kDimP, b.shq, b.shs, s2);
      const Fp8Seg sh2{w.sh_w2, w.sh_s2, b.shout, kDimP};
      gemm_fp8_p(b.shq, b.shs, M, &sh2, 1, kInterP, s2);
    }
    if (fork) CUDA_CHECK(cudaEventRecord(ev[1], cfg.side));
  }
  if (cfg.phases & 1) {
    if (dsk::w38::moe_tetris_enabled() && E <= 1024) {  // W38_3_PREFILL_BUCKET_TETRIS
      launch_pdl(dsk::w38::k_moe_bucket_tetris<K>, dim3(1), dim3(1024), 0, st, true, idx, P, E, b.cnt, b.off,
                 b.cursor, b.ntiles, b.tiles, b.done, ndone, tr);
    } else {
      launch_pdl(k_moe_bucket<K>, dim3(1), dim3(1024), 0, st, true, idx, P, E, b.cnt, b.off, b.cursor, b.ntiles, b.tiles,
                 b.done, ndone, g_tune.tord >= 0 ? g_tune.tord : g_tune.down_m > 0 && M >= g_tune.down_m ? 1 : kTileOrder, tr);
    }
    launch_pdl(k_moe_scatter<K>, dim3((P + 255) / 256), dim3(256), 0, st, true, idx, wts, P, (const int*)b.off,
               b.cursor, b.perm_tok, b.perm_w, b.pos_of);
    if (!fused && !cfg.skip_sortpos)
      launch_pdl(k_moe_sortpos<K>, dim3((M + 255) / 256), dim3(256), 0, st, true, idx, (const int*)b.pos_of, M, b.pos_srt);
  }
  const bool h = l2 != 0;
  // the routed scales from their code when the weights carry it (k_moe_down_g, a tuning, reads them raw)
  const bool cs13 = w.c1.code && w.c3.code, cs2 = w.c2.code != nullptr;
  if ((!cs13 && (w.c1.compact || w.c3.compact)) || (!cs2 && w.c2.compact))
    die("moe_prefill: compact exc scales require scale codes");
  static const int pf_up_ku = std::getenv("DSGB10_PF_UP_KU") ? std::atoi(std::getenv("DSGB10_PF_UP_KU")) : 4;
  static const int pf_up_tma_fp4 =
      std::getenv("DSGB10_PF_UP_TMA_FP4") ? std::atoi(std::getenv("DSGB10_PF_UP_TMA_FP4")) : 0;
  static const int pf_up_tma_pipe = [] {
    const char* e = std::getenv("DSGB10_PF_UP_TMA_PIPE");
    const int v = e ? std::atoi(e) : 0;
    if (v > 0)
      std::fprintf(stderr, "dsk: DSGB10_PF_UP_TMA_PIPE=%d (Wave 33A persistent 4-stage K64 TMA + reg-only MXFP4 epilogue, 0-ULP)\n", v);
    return v;
  }();
  static const int pf_up_32x576 =
      std::getenv("DSGB10_PF_UP_32X576") ? std::atoi(std::getenv("DSGB10_PF_UP_32X576")) : 0;
  static const bool pf_up_hq_ef = [] {
    const char* e = std::getenv("DSGB10_PF_HQ_EVICT_FIRST");
    return e && std::atoi(e) != 0;
  }();
  if (pf_up_hq_ef && M >= 10240) a.l2 |= 8;
  if (cfg.phases & 4) {
    if (cfg.fp4_act) {
      if (pf_up_32x576 && M >= 256)
        launch_up_32x576_fp4(a, b, M, E, h, cs13, st);
      else if (pf_up_tma_pipe && M >= 256)
        launch_up_96x192_pipe_fp4(a, b, M, E, h, cs13, st);
      else if (pf_up_tma_fp4 && M >= 256)
        launch_up_96x192_fp4(a, b, M, E, h, cs13, st);
      else if (pf_up_ku == 2)
        launch_pdl(cs13 ? (h ? k_moe_up_p_fp4<2, true, true> : k_moe_up_p_fp4<2, false, true>)
                        : (h ? k_moe_up_p_fp4<2, true> : k_moe_up_p_fp4<2, false>),
                   dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
      else
        launch_pdl(cs13 ? (h ? k_moe_up_p_fp4<4, true, true> : k_moe_up_p_fp4<4, false, true>)
                        : (h ? k_moe_up_p_fp4<4, true> : k_moe_up_p_fp4<4, false>),
                   dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
    } else if (tr == 16) {
      launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true, 16> : k_moe_up_p<4, false, true, 16>)
                      : (h ? k_moe_up_p<4, true, false, 16> : k_moe_up_p<4, false, false, 16>),
                 dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
    } else if (tr == 32) {
      launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true, 32> : k_moe_up_p<4, false, true, 32>)
                      : (h ? k_moe_up_p<4, true, false, 32> : k_moe_up_p<4, false, false, 32>),
                 dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
    } else {
      static const int pf_wide16_up = [] {
        const char* e = std::getenv("DSGB10_PF_WIDE16_UP");
        const int v = (e && *e) ? std::atoi(e) : 0;
        if (v > 0)
          std::fprintf(stderr, "dsk: DSGB10_PF_WIDE16_UP=%d (tu95/sparking 1-pass wide16_512 for M<=128 FP8 fused)\n", v);
        return v;
      }();
      if (pf_wide16_up > 0 && fused && M <= 128) {
        launch_pdl(cs13 ? (h ? k_moe_up_wide16_512<true, true> : k_moe_up_wide16_512<false, true>)
                        : (h ? k_moe_up_wide16_512<true, false> : k_moe_up_wide16_512<false, false>),
                   dim3(48), dim3(512), 0, st, true, a);
        if (M > 16)
          launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true, kTileRows, true> : k_moe_up_p<4, false, true, kTileRows, true>)
                          : (h ? k_moe_up_p<4, true, false, kTileRows, true> : k_moe_up_p<4, false, false, kTileRows, true>),
                     dim3(kInterP / 64, maxt), dim3(128), 0, st, false, a);
      } else {
        launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true> : k_moe_up_p<4, false, true>)
                        : (h ? k_moe_up_p<4, true> : k_moe_up_p<4, false>),
                   dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
      }
    }
  }
  if (fork) CUDA_CHECK(cudaStreamWaitEvent(st, ev[1], 0));
  if ((cfg.phases & (8 | 16)) && !b.dout)
    die("moe_prefill: b.dout is null for M=%d (DSGB10_PF_SKIP_DOUT=1 requires DSGB10_PF_MOE_AT>0)", M);
  if (cfg.phases & 8) {  // with the combine fused, after the shared expert (above)
    if (G > 0)
      launch_down_g(a, G, maxt, fused, h, st);
    else if (fused && y_bf16) {
      if (tr == 16)
        launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true, 16, true> : k_moe_down_p<true, false, true, 16, true>)
                       : (h ? k_moe_down_p<true, true, false, 16, true> : k_moe_down_p<true, false, false, 16, true>),
                   dim3(maxt, ncb), dim3(128), 0, st, true, a);
      else if (tr == 32)
        launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true, 32, true> : k_moe_down_p<true, false, true, 32, true>)
                       : (h ? k_moe_down_p<true, true, false, 32, true> : k_moe_down_p<true, false, false, 32, true>),
                   dim3(maxt, ncb), dim3(128), 0, st, true, a);
      else
        launch_pdl(
            cs2 ? (h ? k_moe_down_p<true, true, true, kTileRows, true> : k_moe_down_p<true, false, true, kTileRows, true>)
                : (h ? k_moe_down_p<true, true, false, kTileRows, true> : k_moe_down_p<true, false, false, kTileRows, true>),
            dim3(maxt, ncb), dim3(128), 0, st, true, a);
    } else if (fused) {
      if (tr == 16)
        launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true, 16> : k_moe_down_p<true, false, true, 16>)
                       : (h ? k_moe_down_p<true, true, false, 16> : k_moe_down_p<true, false, false, 16>),
                   dim3(maxt, ncb), dim3(128), 0, st, true, a);
      else if (tr == 32)
        launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true, 32> : k_moe_down_p<true, false, true, 32>)
                       : (h ? k_moe_down_p<true, true, false, 32> : k_moe_down_p<true, false, false, 32>),
                   dim3(maxt, ncb), dim3(128), 0, st, true, a);
      else
        launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true> : k_moe_down_p<true, false, true>)
                       : (h ? k_moe_down_p<true, true> : k_moe_down_p<true, false>),
                   dim3(maxt, ncb), dim3(128), 0, st, true, a);
    } else {
      if (tr == 16)
        launch_pdl(cs2 ? (h ? k_moe_down_p<false, true, true, 16> : k_moe_down_p<false, false, true, 16>)
                       : (h ? k_moe_down_p<false, true, false, 16> : k_moe_down_p<false, false, false, 16>),
                   dim3(ncb, maxt), dim3(128), 0, st, true, a);
      else if (tr == 32)
        launch_pdl(cs2 ? (h ? k_moe_down_p<false, true, true, 32> : k_moe_down_p<false, false, true, 32>)
                       : (h ? k_moe_down_p<false, true, false, 32> : k_moe_down_p<false, false, false, 32>),
                   dim3(ncb, maxt), dim3(128), 0, st, true, a);
      else
        launch_pdl(cs2 ? (h ? k_moe_down_p<false, true, true> : k_moe_down_p<false, false, true>)
                       : (h ? k_moe_down_p<false, true> : k_moe_down_p<false, false>),
                   dim3(ncb, maxt), dim3(128), 0, st, true, a);
    }
  }
  if (!fused && (cfg.phases & 16))
    launch_pdl(h ? k_moe_combine<true, K> : k_moe_combine<false, K>, dim3(M), dim3(128), 0, st, true, a);
}

void moe_prefill(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                 const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg) {
  if (cfg.picks != 3 && cfg.picks != 6) die("moe_prefill: invalid picks=%d", cfg.picks);
  if (cfg.picks == 3) moe_prefill_impl<3>(xq, xs, M, idx, wts, E, w, ws, y, st, cfg);
  else moe_prefill_impl<6>(xq, xs, M, idx, wts, E, w, ws, y, st, cfg);
}

}  // namespace dsk
