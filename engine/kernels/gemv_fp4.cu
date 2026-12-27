// Weight-streaming GEMV with MXFP4 weights (e2m1 under a power-of-two scale per 32 values of a row) and bf16
// activations, fp32 out, for a few rows: the drafter's head as MXFP4 (docs/engine.md, "The draft pass's
// approximations"). A lane widens its e2m1 values to bf16 in registers (times their group's scale, exact) and
// runs gemv16.cu's kWOA MMAs on them (m16n8k16 bf16, fp32 accumulation; split-K across the warps of a CTA,
// fixed-order reduction), the same steps in the same order: on weights that the FP8 head also holds, with the
// same wk, gemv_fp4w_f32 gives gemv_fp8w_f32's bits at half the weight bytes.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/prefill_dense_tma.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace dsk {

namespace {

// mega21a (0-ULP, opt-in default 0): DSGB10_PDL_POST_K=1 defers pdl_launch_dependents()
// until immediately after the final K-loop (before SMEM reduction/epilogue store).
// WAVE36A_DENSE_EF_FP4: DSGB10_DENSE_WEIGHT_EF (default 1, env-gated 0/1, 0-ULP).
// Hoists SM121a L2::evict_first policy outside the K-loop via l2_evict_first_pol() (0 extra GPRs).
inline int dense_weight_ef_fp4() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_DENSE_WEIGHT_EF");
    const int on = e ? (std::atoi(e) != 0 ? 1 : 0) : 1;
    if (on) std::fprintf(stderr, "dsk(fp4): DSGB10_DENSE_WEIGHT_EF=1 (L2::evict_first on dense decode weights)\n");
    return on;
  }();
  return v;
}

inline bool draft_head4_k128_opt() {
  static const bool v = [] {
    const char* e = std::getenv("DSGB10_DRAFT_HEAD4_K128");
    const bool on = e && std::atoi(e) != 0;
    if (on) std::fprintf(stderr, "dsk(fp4): DSGB10_DRAFT_HEAD4_K128=1 (128x128x128 f32 head for M>=65)\n");
    return on;
  }();
  return v;
}

__device__ __forceinline__ uint64_t w36_l2_evict_normal_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return 0ull;
#endif
}

__device__ __forceinline__ uint64_t w36_l2_pol(int ef) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  return ef ? l2_evict_first_pol() : w36_l2_evict_normal_pol();
#else
  (void)ef;
  return 0ull;
#endif
}

__device__ __forceinline__ uint4 ldg_stream128_pol(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
#else
  (void)pol;
  return ldg_stream128(p);
#endif
}

__device__ __forceinline__ uint32_t ldg_stream32_pol(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
               : "=r"(r)
               : "l"(p), "l"(pol));
  return r;
#else
  (void)pol;
  return ldg_stream32(p);
#endif
}

__device__ __forceinline__ uint2 ldg_stream64_pol(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p), "l"(pol));
  return r;
#else
  (void)pol;
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
#endif
}

inline bool pdl_post_k() {
  static const bool v = [] {
    const char* e = std::getenv("DSGB10_PDL_POST_K");
    const bool on = e && std::atoi(e) != 0;
    if (on) std::fprintf(stderr, "dsk(fp4): DSGB10_PDL_POST_K=1 (post-K-loop pdl_launch_dependents)\n");
    return on;
  }();
  return v;
}

// 16 e2m1 weights (8 bytes in lo, hi; value 2i in byte i's low nibble) -> 8 bf16x2 words of w * 2^(s-127),
// word i holding values 2i, 2i + 1 (widen16's order): each nibble's sign, exponent and mantissa bits moved into
// bf16's fields (the value times 2^-126, the subnormal 0.5 included), then one multiply by 2^(s-1) (exact;
// needs s <= 128, scales <= 2).
__device__ __forceinline__ void widen16_fp4(uint32_t lo, uint32_t hi, uint32_t s, uint32_t (&o)[8]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 126u) << 7)));
  const uint32_t v[2] = {lo, hi};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t w4 = v[h] >> 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // byte j's low nibble at bits 3:0 and its high nibble at bits 19:16 (the other bits are not read)
      const uint32_t y = __byte_perm(v[h], w4, (4 + j) << 12 | (4 + j) << 8 | j << 4 | j);
      uint32_t b = ((y << 12) & 0x80008000u) | ((y << 6) & 0x01C001C0u);
      __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&b), f);
      o[4 * h + j] = *reinterpret_cast<uint32_t*>(&r);
    }
  }
}

// W [N/8][K/128][8 rows][4][16 B]: lane (g, t) of tile (n/8, j) holds row g's values k = 128j + 16t + i (bytes
// 0-7, i = 0..15: kWOA's step 2j) and k = 128j + 64 + 16t + i (bytes 8-15: step 2j + 1); S [N/8][K/128][8 rows]
// [4]: row g's scales of the groups 4j .. 4j + 3. Warp wi_k takes kWOA's steps p0 .. p1 - 1 (even bounds: the
// host checks), in batches of KU tiles, double-buffered, the scales beside their tiles.
template <int MT, bool kHi = false>
__global__ void __launch_bounds__(512) k_gemv_fp4w(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
                                                    const uint8_t* __restrict__ S, int N, int K, float* __restrict__ yf,
                                                    int wn, int wk) {
  // Wave 23b (0-ULP): cap KU=1 when MT>=4 so ba+bb+sa+sb fits in 128 regs (STACK:0)
  constexpr int RB = kHi ? kMaxRows : kLowRows, KU = (MT >= 4 ? 1 : 2);
  extern __shared__ float red[];  // [wk][RB][rows_cta]
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int J = K / 128, P = K / 64;
  const int j0 = (P * wi_k) / wk / 2, j1 = (P * (wi_k + 1)) / wk / 2;
  const bool live = g < M, live2 = kHi && (g + 8 < M);

  const uint8_t* const wrow0 = W + (size_t)(n0 / 8) * J * 512 + 16 * lane;
  const uint8_t* const srow0 = S + (size_t)(n0 / 8) * J * 32 + 4 * g;
  const __nv_bfloat16* xrow = x + (size_t)(live ? g : 0) * K + 16 * t;
  const __nv_bfloat16* xrow2 = x + (size_t)(live2 ? g + 8 : 0) * K + 16 * t;
  const int sh = 8 * (t >> 1);

  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t sa[KU][MT], sb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (j + u < j1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128(wrow0 + ((size_t)i * J + j + u) * 512);
          s[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow0 + ((size_t)i * J + j + u) * 32));
        }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (j + u >= j1) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int k0 = (2 * (j + u) + h) * 64;
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, a2 = a0, a3 = a0;
        if (live) a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0)), a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
        if constexpr (kHi)
          if (live2) a2 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0)), a3 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0 + 8));
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          uint32_t wv[8];
          widen16_fp4(h ? b[u][i].z : b[u][i].x, h ? b[u][i].w : b[u][i].y, (s[u][i] >> (sh + 16 * h)) & 0xFFu, wv);
          mma_bf16(c[i], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u, wv[0], wv[1]);
          mma_bf16(c[i], a0.z, kHi ? a2.z : 0u, a0.w, kHi ? a2.w : 0u, wv[2], wv[3]);
          mma_bf16(c[i], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u, wv[4], wv[5]);
          mma_bf16(c[i], a1.z, kHi ? a3.z : 0u, a1.w, kHi ? a3.w : 0u, wv[6], wv[7]);
        }
      }
    }
  };

  load(ba, sa, j0);
  pdl_launch_dependents();
  pdl_wait();
  for (int j = j0; j < j1; j += 2 * KU) {
    if (j + KU < j1) load(bb, sb, j + KU);
    comp(ba, sa, j);
    if (j + KU >= j1) break;
    if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
    comp(bb, sb, j + KU);
  }

  if (live)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
    }
  if constexpr (kHi)
    if (live2)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
      }
  __syncthreads();
  for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
    const int m = idx / rows_cta, r = idx - m * rows_cta;
    float v = 0.f;
    for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
    yf[(size_t)m * N + n_cta + r] = v;
  }
}

template <int MT>
void launch_fp4w(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf, GemvCfg cfg,
                 cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * MT;
  if (N % rows_cta) die("gemv_fp4w_f32: N=%d not a multiple of %d", N, rows_cta);
  if (M > kLowRows)
    launch_pdl(k_gemv_fp4w<MT, true>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), (size_t)cfg.wk * kMaxRows * rows_cta * 4,
               st, cfg.pdl, x, M, W, S, N, K, yf, cfg.wn, cfg.wk);
  else
    launch_pdl(k_gemv_fp4w<MT, false>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), (size_t)cfg.wk * kLowRows * rows_cta * 4,
               st, cfg.pdl, x, M, W, S, N, K, yf, cfg.wn, cfg.wk);
}

}  // namespace


// ============================================================================
// super-mega-v4: Bit-exact CERT=2 MXFP6 E2M3 coarse head (exact BF16 activations)
// Tile [N/8][K/64]: 384 B/tile (lo 256 B = uint2/lane; hi 128 B = uint32/lane)
// Scales S6 [N/8][K/64][8 rows][2 B]: 2 UE8M0 scales per 64-col tile (16 B/tile)
// ============================================================================
__device__ __forceinline__ uint32_t float_to_e2m3_v4(float v) {
  uint32_t s = (v < 0.f) ? 32u : 0u;
  float a = fabsf(v);
  if (a >= 7.5f) return s | 31u;
  if (a < 1.f) {
    // subnormal e=0: grid 0, 1/8, 2/8, ..., 7/8, midpoint to 1.0 is 15/16
    int q = __float2int_rn(a * 8.f);
    if (q >= 8) return s | 8u;  // 1.0 (e=1, m=0)
    return s | (uint32_t)q;
  }
  if (a < 2.f) {
    int q = __float2int_rn((a - 1.f) * 8.f);
    if (q >= 8) return s | 16u;  // 2.0 (e=2, m=0)
    return s | 8u | (uint32_t)q;
  }
  if (a < 4.f) {
    int q = __float2int_rn((a - 2.f) * 4.f);
    if (q >= 8) return s | 24u;  // 4.0 (e=3, m=0)
    return s | 16u | (uint32_t)q;
  }
  int q = __float2int_rn((a - 4.f) * 2.f);
  if (q > 7) q = 7;
  return s | 24u | (uint32_t)q;
}

__device__ __forceinline__ float e2m3_code_to_f_v4(uint32_t c) {
  float s = (c & 32u) ? -1.f : 1.f;
  uint32_t e = (c >> 3) & 3u, m = c & 7u;
  float mag = (e == 0u) ? ((float)m * 0.125f) : (ldexpf(1.f + (float)m * 0.125f, (int)e - 1));
  return s * mag;
}

__device__ __forceinline__ void widen16_fp6_e2m3(uint32_t lo0, uint32_t lo1, uint32_t hi, uint32_t s, uint32_t (&o)[8]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 126u) << 7)));
  const uint32_t lov[2] = {lo0, lo1};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t lw = lov[h];
    const uint32_t hw = hi >> (16 * h);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t c0 = ((lw >> (8 * q)) & 0xFu) | (((hw >> (4 * q)) & 3u) << 4);
      const uint32_t c1 = ((lw >> (8 * q + 4)) & 0xFu) | (((hw >> (4 * q + 2)) & 3u) << 4);
      uint32_t b = (((c0 & 0x20u) << 10) | ((c0 & 0x1Fu) << 4)) |
                   ((((c1 & 0x20u) << 10) | ((c1 & 0x1Fu) << 4)) << 16);
      __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&b), f);
      o[4 * h + q] = *reinterpret_cast<uint32_t*>(&r);
    }
  }
}

__global__ void __launch_bounds__(256) k_quant_bf16_l2_to_mxf6_bound(const uint8_t* __restrict__ head_l2,
                                                                     uint8_t* __restrict__ W6,
                                                                     uint8_t* __restrict__ S6,
                                                                     double* __restrict__ acc, int N, int K) {
  const int P = K / 64, KB = K / 32;
  const size_t tid_w = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const size_t ntiles = (size_t)(N / 8) * P;
  if (tid_w >= ntiles) return;
  const int n8 = (int)(tid_w / P), p = (int)(tid_w % P);
  const int row = n8 * 8 + g;
  const int blk = t >> 1;          // 0 for k=0..31, 1 for k=32..63
  const int k_base = p * 64 + 16 * t;
  // Read 16 bf16 values from L2-tiled head_l2: [N/8][K/32][8][32] bf16
  const size_t l2_tile = (size_t)n8 * KB + (2 * p + blk);
  const uint16_t* src16 = reinterpret_cast<const uint16_t*>(head_l2 + l2_tile * 512 + g * 64) + (t & 1) * 16;
  float vals[16];
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    uint32_t u = (uint32_t)src16[j] << 16;
    float v = __uint_as_float(u);
    vals[j] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  // Share amax across the 2 lanes (t^1) that own the same 32-element block
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  int s_exp = 127;
  if (amax > 0.f) {
    float ratio = amax / 7.5f;
    uint32_t bits = __float_as_uint(ratio);
    int e = (int)((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0);
    if (e < 1) e = 1;
    if (e > 128) e = 128;  // widen16_fp6_e2m3 requires s <= 128 so (s+126)<<7 fits in bf16
    s_exp = e;
  }
  const float inv = __uint_as_float((uint32_t)(254 - s_exp) << 23);
  const float sc = __uint_as_float((uint32_t)s_exp << 23);
  if ((t & 1) == 0) S6[tid_w * 16 + g * 2 + blk] = (uint8_t)s_exp;

  uint32_t lo0 = 0u, lo1 = 0u, hi = 0u;
  double d2 = 0.0, v2 = 0.0, q2 = 0.0;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    uint32_t code = float_to_e2m3_v4(vals[j] * inv);
    if (j < 8) lo0 |= (code & 0xFu) << (4 * j);
    else lo1 |= (code & 0xFu) << (4 * (j - 8));
    hi |= (code >> 4) << (2 * j);
    float w6 = e2m3_code_to_f_v4(code) * sc;
    float diff = vals[j] - w6;
    d2 += (double)diff * (double)diff;
    v2 += (double)vals[j] * (double)vals[j];
    q2 += (double)w6 * (double)w6;
  }
  uint8_t* dst = W6 + tid_w * 384;
  *reinterpret_cast<uint2*>(dst + lane * 8) = make_uint2(lo0, lo1);
  *reinterpret_cast<uint32_t*>(dst + 256 + lane * 4) = hi;

  // Reduce d2, v2, q2 across t = 0..3 for row g
  d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
  d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
  v2 += __shfl_xor_sync(0xffffffffu, v2, 1);
  v2 += __shfl_xor_sync(0xffffffffu, v2, 2);
  q2 += __shfl_xor_sync(0xffffffffu, q2, 1);
  q2 += __shfl_xor_sync(0xffffffffu, q2, 2);
  if (t == 0 && acc) {
    atomicAdd(acc + 3 * (size_t)row + 0, d2);
    atomicAdd(acc + 3 * (size_t)row + 1, v2);
    atomicAdd(acc + 3 * (size_t)row + 2, q2);
  }
}

template <int MT, bool kHi = false>
__global__ void __launch_bounds__(512) k_gemv_fp6w(const __nv_bfloat16* __restrict__ x, int M,
                                                    const uint8_t* __restrict__ W6, const uint8_t* __restrict__ S6,
                                                    int N, int K, float* __restrict__ yf, int wn, int wk) {
  constexpr int RB = kHi ? kMaxRows : kLowRows, KU = 2;
  extern __shared__ float red[];
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int P = K / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const bool live = g < M, live2 = kHi && (g + 8 < M);
  const int blk = t >> 1;

  const uint8_t* wlo[MT];
  const uint8_t* whi[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    const uint8_t* base = W6 + (size_t)(n / 8) * P * 384;
    wlo[i] = base + lane * 8;
    whi[i] = base + 256 + lane * 4;
    srow[i] = S6 + (size_t)(n / 8) * P * 16 + g * 2 + blk;
  }
  const __nv_bfloat16* xrow = x + (size_t)(live ? g : 0) * K + 16 * t;
  const __nv_bfloat16* xrow2 = x + (size_t)(live2 ? g + 8 : 0) * K + 16 * t;

  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

  uint2 la[KU][MT], lb[KU][MT];
  uint32_t ha[KU][MT], hb[KU][MT];
  uint32_t sa[KU][MT], sb[KU][MT];
  auto load = [&](uint2 (&lo)[KU][MT], uint32_t (&hi)[KU][MT], uint32_t (&s)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const size_t t_off = (size_t)(p + u) * 384;
          lo[u][i] = *reinterpret_cast<const uint2*>(wlo[i] + t_off);
          hi[u][i] = __ldg(reinterpret_cast<const uint32_t*>(whi[i] + t_off));
          s[u][i] = __ldg(srow[i] + (size_t)(p + u) * 16);
        }
  };
  auto comp = [&](const uint2 (&lo)[KU][MT], const uint32_t (&hi)[KU][MT], const uint32_t (&s)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (p + u >= p1) break;
      const int k0 = (p + u) * 64;
      uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, a2 = a0, a3 = a0;
      if (live) a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0)), a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
      if constexpr (kHi)
        if (live2) a2 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0)), a3 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0 + 8));
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        uint32_t wv[8];
        widen16_fp6_e2m3(lo[u][i].x, lo[u][i].y, hi[u][i], s[u][i], wv);
        mma_bf16(c[i], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u, wv[0], wv[1]);
        mma_bf16(c[i], a0.z, kHi ? a2.z : 0u, a0.w, kHi ? a2.w : 0u, wv[2], wv[3]);
        mma_bf16(c[i], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u, wv[4], wv[5]);
        mma_bf16(c[i], a1.z, kHi ? a3.z : 0u, a1.w, kHi ? a3.w : 0u, wv[6], wv[7]);
      }
    }
  };

  load(la, ha, sa, p0);
  pdl_launch_dependents();
  pdl_wait();
  for (int p = p0; p < p1; p += 2 * KU) {
    load(lb, hb, sb, p + KU);
    comp(la, ha, sa, p);
    if (p + KU < p1) {
      load(la, ha, sa, p + 2 * KU);
      comp(lb, hb, sb, p + KU);
    }
  }
  const int rbase = (wi_k * RB) * rows_cta + wi_n * 8 * MT;
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = 8 * i + 2 * t;
    if (g < M) red[rbase + g * rows_cta + n] = c[i][0], red[rbase + g * rows_cta + n + 1] = c[i][1];
    if constexpr (kHi)
      if (g + 8 < M) red[rbase + (g + 8) * rows_cta + n] = c[i][2], red[rbase + (g + 8) * rows_cta + n + 1] = c[i][3];
  }
  __syncthreads();
  const int tot = M * rows_cta;
  for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const int m = idx / rows_cta, rn = idx % rows_cta;
    float s = 0.f;
    for (int k = 0; k < wk; ++k) s += red[(k * RB + m) * rows_cta + rn];
    yf[(size_t)m * N + n_cta + rn] = s;
  }
}

void gemv_fp4w_f32(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf,
                   GemvCfg cfg, cudaStream_t st) {
  if (M < 1 || M > kMaxRows || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 || K % (128 * cfg.wk))
    die("gemv_fp4w_f32: unsupported call M=%d K=%d wn=%d wk=%d", M, K, cfg.wn, cfg.wk);
  switch (cfg.mt) {
    case 1: launch_fp4w<1>(x, M, W, S, N, K, yf, cfg, st); break;
    case 2: launch_fp4w<2>(x, M, W, S, N, K, yf, cfg, st); break;
    case 4: launch_fp4w<4>(x, M, W, S, N, K, yf, cfg, st); break;
    default: die("gemv_fp4w_f32: mt=%d (1, 2 or 4)", cfg.mt);
  }
}

namespace {

// Wave 10A: 2D-tiled MXFP4-weight x BF16-act -> fp32 LM-head GEMM (64 vocab cols/CTA, BM <= 192 rows/CTA,
// 8 warps, <=104 regs -> 2 CTAs/SM, 0 spills, double-buffered sA[2][64][64]).
// Reads 88 MB w_.head4 once for M<=192, twice for M=193..384 (176 MB vs 513 MB for FP8 BM=128), 3x for M=385..576.
template <int MAXG>
__global__ void __launch_bounds__(256, 2)
    k_gemm_fp4w_head(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
                     const uint8_t* __restrict__ S, int N, int K, float* __restrict__ yf) {
  __shared__ __align__(16) __nv_bfloat16 sA[2][64][64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 64 + warp * 8;
  const int m0 = blockIdx.y * (MAXG * 16);
  const int m_rem = min(MAXG * 16, M - m0);
  if (m_rem <= 0) { pdl_launch_dependents(); pdl_wait(); return; }  // mega21a: defensive PDL
  const int J = K / 128;
  const uint8_t* wrow = W + (size_t)(n0 / 8) * J * 512 + 16 * lane;
  const uint8_t* srow = S + (size_t)(n0 / 8) * J * 32 + 4 * g;
  const int sh = 8 * (t >> 1);

  float c[MAXG][4];
#pragma unroll
  for (int q = 0; q < MAXG; ++q) c[q][0] = c[q][1] = c[q][2] = c[q][3] = 0.f;

  uint4 b_cur = ldg_stream128(wrow);
  uint32_t s_cur = __ldg(reinterpret_cast<const uint32_t*>(srow));

  pdl_launch_dependents();
  pdl_wait();

  int buf = 0;
  const int sr0 = tid >> 3, sc = (tid & 7) * 8;

  for (int j = 0; j < J; ++j) {
    uint4 b_nxt = (j + 1 < J) ? ldg_stream128(wrow + (size_t)(j + 1) * 512) : make_uint4(0, 0, 0, 0);
    uint32_t s_nxt = (j + 1 < J) ? __ldg(reinterpret_cast<const uint32_t*>(srow + (size_t)(j + 1) * 32)) : 0u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t wv[8];
      widen16_fp4(h ? b_cur.z : b_cur.x, h ? b_cur.w : b_cur.y, (s_cur >> (sh + 16 * h)) & 0xFFu, wv);
      const int k0 = (2 * j + h) * 64;
#pragma unroll
      for (int qb = 0; qb < MAXG; qb += 4) {
        if (qb * 16 >= m_rem) break;
        const int lr0 = qb * 16 + sr0;
        const int lr1 = lr0 + 32;
        *reinterpret_cast<uint4*>(&sA[buf][sr0][sc]) =
            (lr0 < m_rem) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)(m0 + lr0) * K + k0 + sc))
                          : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sA[buf][sr0 + 32][sc]) =
            (lr1 < m_rem) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)(m0 + lr1) * K + k0 + sc))
                          : make_uint4(0, 0, 0, 0);
        __syncthreads();
#pragma unroll
        for (int dq = 0; dq < 4; ++dq) {
          const int q = qb + dq;
          if (q < MAXG && q * 16 < m_rem) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g][16 * t]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g][16 * t + 8]);
            const uint4 a2 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g + 8][16 * t]);
            const uint4 a3 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g + 8][16 * t + 8]);
            mma_bf16(c[q], a0.x, a2.x, a0.y, a2.y, wv[0], wv[1]);
            mma_bf16(c[q], a0.z, a2.z, a0.w, a2.w, wv[2], wv[3]);
            mma_bf16(c[q], a1.x, a3.x, a1.y, a3.y, wv[4], wv[5]);
            mma_bf16(c[q], a1.z, a3.z, a1.w, a3.w, wv[6], wv[7]);
          }
        }
        buf ^= 1;
      }
    }
    b_cur = b_nxt;
    s_cur = s_nxt;
  }

#pragma unroll
  for (int q = 0; q < MAXG; ++q) {
    const int r0 = m0 + q * 16 + g;
    if (r0 < M) {
      yf[(size_t)r0 * N + n0 + 2 * t] = c[q][0];
      yf[(size_t)r0 * N + n0 + 2 * t + 1] = c[q][1];
    }
    const int r1 = r0 + 8;
    if (r1 < M) {
      yf[(size_t)r1 * N + n0 + 2 * t] = c[q][2];
      yf[(size_t)r1 * N + n0 + 2 * t + 1] = c[q][3];
    }
  }
}

}  // namespace

void gemm_fp4w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf,
                     cudaStream_t st) {
  if (M < 1 || (N & 63) || (K & 127))
    die("gemm_fp4w_f32_p: unsupported M=%d N=%d K=%d", M, N, K);
  const dim3 blk(256);
  if (M <= 64)       launch_pdl(k_gemm_fp4w_head<4>,  dim3(N / 64, 1), blk, 0, st, true, x, M, W, S, N, K, yf);
  else if (M <= 128) launch_pdl(k_gemm_fp4w_head<8>,  dim3(N / 64, 1), blk, 0, st, true, x, M, W, S, N, K, yf);
  else               launch_pdl(k_gemm_fp4w_head<12>, dim3(N / 64, (M + 191) / 192), blk, 0, st, true, x, M, W, S, N, K, yf);
}

namespace {

// Load only. One warp owns a block of 32. For exact E2M1 midpoints both
// neighbours have the same pointwise error. Keep PR26's scale and choose
// between those neighbours to reduce squared-norm drift, never changing
// a non-tie. Work in units of the chosen block scale.
__device__ __forceinline__ uint32_t norm_tie_nibble(float x, uint32_t nib) {
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const float a = fabsf(x);
  const int mag = nib & 7u;
  const float q = e2m1_nibble_to_f32(mag);
  const int other = mag + (a > q ? 1 : -1);
  const float alt = e2m1_nibble_to_f32(min(7, max(0, other)));
  const bool tie = other >= 0 && other <= 7 && 2.f * a == q + alt;
  if (!__any_sync(mask, tie)) return nib;

  float drift = warp_sum(q * q - a * a);
  float delta = tie ? alt * alt - q * q : 0.f;
  // Select one strict improvement at a time; lowest lane wins equal gains.
  // Broadcast the same drift to keep every lane in the same warp loop.
  drift = __shfl_sync(mask, drift, 0);
  for (int step = 0; step < 32; ++step) {
    const unsigned cost = __float_as_uint(fabsf(drift + delta));
    const unsigned best = __reduce_min_sync(mask, cost);
    if (best >= __float_as_uint(fabsf(drift))) break;
    const int pick = __ffs(__ballot_sync(mask, cost == best)) - 1;
    drift += __shfl_sync(mask, delta, pick);
    if (lane == pick) {
      // Take the input sign even at the +/-0.25 midpoint rounding to zero.
      nib = (x < 0.f ? 8u : 0u) | static_cast<uint32_t>(other);
      delta = 0.f;
    }
  }
  return nib;
}

// WAVE35Q_FP4_MSE2: Convert tiled FP8-L1 [N/8][K/64][8 rows][64 B] + S8 [(N+31)/32][K/32] ->
// L3 MXFP4 [N/16][K/64][32 lanes][16 B] + S4 [N/16][K/64][8 g][4 B] (exact tile_fp4 layout) with
// MSE-optimal ue8m0 block-32 scale choice: mse_mode=0 {e0}, 1 {e0, e0-1}, 2 {e0, e0-1, e0-2} (e >= 1).
__global__ void __launch_bounds__(256) k_quant_fp8_to_mxf4_l3(const uint8_t* __restrict__ W8,
                                                              const uint8_t* __restrict__ S8,
                                                              uint8_t* __restrict__ W4, uint8_t* __restrict__ S4,
                                                              int N, int K, bool norm_ties, int mse_mode) {
  const size_t wid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int KB = K / 32, P = K / 64;
  const size_t total = (size_t)N * KB;
  if (wid >= total) return;
  const int row = (int)(wid / KB), blk = (int)(wid % KB);
  const size_t w8_off = ((size_t)(row / 8) * P + (blk / 2)) * 512 + (row & 7) * 64 + (blk & 1) * 32 + lane;
  const uint32_t q8 = W8[w8_off];
  const uint32_t e8 = S8[(size_t)(row / 32) * KB + blk];
  const float v = e4m3_to_f32(q8) * ue8m0_to_f32(e8);
  const float amax = warp_max(fabsf(v));

  uint32_t best_e = 1u;
  uint32_t q_nib = 0u;
  if (amax > 0.f) {
    const float sr = fmaxf(amax, 1e-30f) * (1.0f / 6.0f);
    const uint32_t fb = __float_as_uint(sr);
    uint32_t e0 = ((fb >> 23) & 0xFFu) + ((fb & 0x7FFFFFu) != 0);
    e0 = e0 < 1u ? 1u : (e0 > 254u ? 254u : e0);
    const uint32_t e1 = e0 > 1u ? e0 - 1u : 1u;

    auto eval_e = [&](uint32_t ex, uint32_t& nib_out) -> float {
      const float inv = __uint_as_float((254u - ex) << 23);
      const float qv = v * inv;
      const uint32_t nb = e2m1x2_pack(qv, 0.f) & 0xFu;
      nib_out = nb;
      const float dq = e2m1_nibble_to_f32(nb) * ue8m0_to_f32(ex);
      const float d = dq - v;
      float err = d * d;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) err += __shfl_xor_sync(0xffffffffu, err, o);
      return err;
    };
    uint32_t n0 = 0u;
    float best_err = eval_e(e0, n0);
    best_e = e0;
    q_nib = n0;
    if (mse_mode >= 1) {
      uint32_t n1 = 0u;
      const float err1 = eval_e(e1, n1);
      if (err1 < best_err) {
        best_err = err1;
        best_e = e1;
        q_nib = n1;
      }
    }
    if (mse_mode >= 2 && e0 > 2u) {
      const uint32_t e2 = e0 - 2u;  // >= 1u so ue8m0_to_f32(e2) stays exact non-zero
      uint32_t n2 = 0u;
      const float err2 = eval_e(e2, n2);
      if (err2 < best_err) {
        best_err = err2;
        best_e = e2;
        q_nib = n2;
      }
    }
    if (norm_ties) q_nib = norm_tie_nibble(v * __uint_as_float((254u - best_e) << 23), q_nib);
  }

  // Pack pairs (even, odd) into bytes, then 4 bytes per word[t] (t=0..3, elements [8t..8t+7])
  const uint32_t q_hi = __shfl_xor_sync(0xffffffffu, q_nib, 1);
  const uint32_t p2 = (q_nib & 0xFu) | ((q_hi & 0xFu) << 4);
  const uint32_t b0 = __shfl_sync(0xffffffffu, p2, 8 * lane + 0);
  const uint32_t b1 = __shfl_sync(0xffffffffu, p2, 8 * lane + 2);
  const uint32_t b2 = __shfl_sync(0xffffffffu, p2, 8 * lane + 4);
  const uint32_t b3 = __shfl_sync(0xffffffffu, p2, 8 * lane + 6);
  const int n16 = row >> 4, r16 = row & 15, g = r16 & 7, h = r16 >> 3;
  const int p = blk >> 1, b = blk & 1, j = 2 * h + b;
  const size_t tile_id = (size_t)n16 * P + p;
  if (lane < 4) {
    uint32_t* dst = reinterpret_cast<uint32_t*>(W4 + (tile_id * 32 + g * 4 + lane) * 16);
    dst[j] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  if (lane == 0) S4[(tile_id * 8 + g) * 4 + j] = (uint8_t)best_e;
}

// MXFP8 activations x L3 MXFP4 weights GEMV (M <= kLowRows = 8) using 244-TFLOPS mma_e4m3_e2m1.
// Each warp owns MT tiles of 16 rows (rows_cta = wn * 16 * MT). kWoa=true: block-diagonal wo_a with fused act_quant out.
__global__ void __launch_bounds__(256) k_quant_bf16_l2_to_fp8_l1(const uint8_t* __restrict__ W16,
                                                                 uint8_t* __restrict__ W8, uint8_t* __restrict__ S8,
                                                                 int N, int K) {
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  const int KB = K / 32;
  if (blk >= (N / 32) * KB) return;
  const int n0 = (blk / KB) * 32, k = (blk % KB) * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * KB + (k / 32)) * 512 + (n & 7) * 64 + (k & 31) * 2;
    v[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(W16 + off));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const uint32_t e = act_scale_byte(warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    W8[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n & 7) * 64 + (k & 63)] = (uint8_t)quant_e4m3(v[i], e);
  }
  if (lane == 0) S8[blk] = (uint8_t)e;
}

template <int MT, bool kWoa, bool kHi = false, bool NORM = false, bool PostK = false>
__global__ void __launch_bounds__(512) k_gemv_mxf4(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                   int M, const uint8_t* __restrict__ W4,
                                                   const uint8_t* __restrict__ S4, int N, int K, int group_rows,
                                                   __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ oq,
                                                   uint8_t* __restrict__ os, int wn, int wk, NormIn nin, int ef) {
  static_assert(!NORM || (!kWoa && !kHi), "k_gemv_mxf4 NORM supports non-woa M <= kLowRows");
  constexpr int RB = kHi ? kMaxRows : kLowRows, kU = 2;
  extern __shared__ float red[];  // [wk][RB][rows_cta] (NORM: >= 256+RB, then sxq[M][K+32] + sxs[M][K/32])
  const int rows_cta = wn * 16 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 16 * MT;
  const int P = K / 64, KB = K / 32;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const bool live = g < M, live2 = kHi && (g + 8 < M), odd = (lane & 1) != 0;
  const bool slive = odd ? live2 : live;

  uint8_t* const sxq = reinterpret_cast<uint8_t*>(red + max(wk * RB * rows_cta, 256 + RB));
  uint8_t* const sxs = sxq + (size_t)M * (K + 32);
  const int grp = kWoa ? (n_cta / group_rows) : 0;
  const int ng = kWoa ? (N / group_rows) : 1;
  const int ldx = NORM ? (K + 32) : ng * K, lds = NORM ? KB : ng * KB;
  const uint8_t* arow = (NORM ? sxq : xq) + (size_t)(live ? g : 0) * ldx + (size_t)grp * K + 8 * t;
  const uint8_t* arow2 = xq + (size_t)(live2 ? g + 8 : 0) * ldx + (size_t)grp * K + 8 * t;
  const uint8_t* srowa = (NORM ? sxs : xs) + (size_t)(slive ? (odd ? g + 8 : g) : 0) * lds + (size_t)grp * KB;

  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 16 * i;
    wrow[i] = W4 + ((size_t)(n / 16) * P * 32 + lane) * 16;
    srow[i] = S4 + ((size_t)(n / 16) * P * 8 + g) * 4;
  }

  float c[MT][2][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;

  const uint64_t w_pol = w36_l2_pol(ef);
  uint4 ba[kU][MT], bb[kU][MT];
  uint32_t sa[kU][MT], sb[kU][MT];
  auto load = [&](uint4 (&b)[kU][MT], uint32_t (&s)[kU][MT], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128_pol(wrow[i] + (size_t)(p + u) * 512, w_pol);
          s[u][i] = ldg_stream32_pol(srow[i] + (size_t)(p + u) * 32, w_pol);
        }
  };
  auto comp = [&](const uint4 (&b)[kU][MT], const uint32_t (&s)[kU][MT], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      if (p + u >= p1) break;
      const int kb0 = 2 * (p + u), kb1 = kb0 + 1;
      const uint2 a0 = live ? (NORM ? *reinterpret_cast<const uint2*>(arow + kb0 * 32)
                                    : __ldg(reinterpret_cast<const uint2*>(arow + kb0 * 32)))
                            : make_uint2(0, 0);
      const uint2 a1 = live ? (NORM ? *reinterpret_cast<const uint2*>(arow + kb1 * 32)
                                    : __ldg(reinterpret_cast<const uint2*>(arow + kb1 * 32)))
                            : make_uint2(0, 0);
      uint2 a2 = make_uint2(0, 0), a3 = make_uint2(0, 0);
      if constexpr (kHi) {
        if (live2) {
          a2 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb0 * 32));
          a3 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb1 * 32));
        }
      }
      const uint32_t sfa0 = slive ? (NORM ? (uint32_t)srowa[kb0] : (uint32_t)__ldg(srowa + kb0)) : 127u;
      const uint32_t sfa1 = slive ? (NORM ? (uint32_t)srowa[kb1] : (uint32_t)__ldg(srowa + kb1)) : 127u;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint4 w = b[u][i];
        const uint32_t sc = s[u][i];
        mma_e4m3_e2m1(c[i][0], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u, e2m1x4_expand(w.x & 0xFFFFu), e2m1x4_expand(w.x >> 16), sfa0,
                      sc & 0xFFu);
        mma_e4m3_e2m1(c[i][0], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u, e2m1x4_expand(w.y & 0xFFFFu), e2m1x4_expand(w.y >> 16), sfa1,
                      (sc >> 8) & 0xFFu);
        mma_e4m3_e2m1(c[i][1], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u, e2m1x4_expand(w.z & 0xFFFFu), e2m1x4_expand(w.z >> 16), sfa0,
                      (sc >> 16) & 0xFFu);
        mma_e4m3_e2m1(c[i][1], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u, e2m1x4_expand(w.w & 0xFFFFu), e2m1x4_expand(w.w >> 16), sfa1,
                      sc >> 24);
      }
    }
  };

  load(ba, sa, p0);
  if constexpr (!PostK) pdl_launch_dependents();
  pdl_wait();
  if constexpr (NORM) {
    const bool first = blockIdx.x == 0;
    rmsnorm_rows<RB>(nin.x, K, nin.w, M, K, nin.eps, red, nullptr, 0, sxq, K + 32, sxs,
                     first ? nin.q : nullptr, first ? nin.qs : nullptr);
    __syncthreads();
  }
  for (int p = p0; p < p1; p += 2 * kU) {
    if (p + kU < p1) load(bb, sb, p + kU);
    comp(ba, sa, p);
    if (p + kU >= p1) break;
    if (p + 2 * kU < p1) load(ba, sa, p + 2 * kU);
    comp(bb, sb, p + kU);
  }
  if constexpr (PostK) pdl_launch_dependents();

  if (live)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 16 * MT + 16 * i + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[i][0][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][0][1];
      red[(wi_k * RB + g) * rows_cta + r + 8] = c[i][1][0];
      red[(wi_k * RB + g) * rows_cta + r + 9] = c[i][1][1];
    }
  if constexpr (kHi)
    if (live2)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 16 * MT + 16 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][0][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][0][3];
        red[(wi_k * RB + g + 8) * rows_cta + r + 8] = c[i][1][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 9] = c[i][1][3];
      }
  __syncthreads();
  if constexpr (kWoa) {
    // rows_cta == 32: warps loop over rows m < M to quantize 32 output cols directly into oq/os
    const int nwarps = blockDim.x >> 5;
    for (int m = warp; m < M; m += nwarps) {
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * 32 + lane];
      v = __bfloat162float(__float2bfloat16_rn(v));
      const uint32_t e = act_scale_byte(warp_max(fabsf(v)));
      oq[(size_t)m * N + n_cta + lane] = (uint8_t)quant_e4m3(v, e);
      if (lane == 0) os[(size_t)m * (N / 32) + n_cta / 32] = (uint8_t)e;
    }
  } else {
    for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
      const int m = idx / rows_cta, r = idx - m * rows_cta;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
      yb[(size_t)m * N + n_cta + r] = __float2bfloat16_rn(v);
    }
  }
}

// DSGB10_WAVE48_WOA=2: 48-CTA persistent MXFP4 wo_a (0-ULP identical split-K & act_quant,
// single PDL wait, overlaps tile t epilogue with tile t+1 weight loads).
int woa_sm_count() {
  static const int n = [] {
    int d = 0, c = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, d));
    return c;
  }();
  return n;
}

template <bool kHi, bool PostK = false>
__global__ void __launch_bounds__(512) k_gemv_mxf4_woa_p(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                         int M, const uint8_t* __restrict__ W4,
                                                         const uint8_t* __restrict__ S4, int N, int K, int group_rows,
                                                         uint8_t* __restrict__ oq, uint8_t* __restrict__ os,
                                                         int wn, int wk, int ef) {
  constexpr int RB = kHi ? kMaxRows : kLowRows, kU = 4;
  extern __shared__ float red[];  // [wk][RB][32]
  const int rows_cta = 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int P = K / 64, KB = K / 32;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const bool live = g < M, live2 = kHi && (g + 8 < M), odd = (lane & 1) != 0;
  const bool slive = odd ? live2 : live;
  const int ng = N / group_rows, ldx = ng * K, lds = ng * KB;
  const int ntiles = N / 32;
  const int nwarps = blockDim.x >> 5;
  const uint64_t w_pol = w36_l2_pol(ef);
  uint4 ba[kU], bb[kU];
  uint32_t sa[kU], sb[kU];
  if ((int)blockIdx.x >= ntiles) { pdl_launch_dependents(); pdl_wait(); return; }  // mega21a: mxf4_woa_p

  for (int tb = blockIdx.x; tb < ntiles; tb += gridDim.x) {
    const int n_cta = tb * 32, n0 = n_cta + wi_n * 16;
    const int grp = n_cta / group_rows;
    const uint8_t* arow = xq + (size_t)(live ? g : 0) * ldx + (size_t)grp * K + 8 * t;
    const uint8_t* arow2 = xq + (size_t)(live2 ? g + 8 : 0) * ldx + (size_t)grp * K + 8 * t;
    const uint8_t* srowa = xs + (size_t)(slive ? (odd ? g + 8 : g) : 0) * lds + (size_t)grp * KB;
    const uint8_t* wrow = W4 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
    const uint8_t* srow = S4 + ((size_t)(n0 / 16) * P * 8 + g) * 4;
    float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    auto load = [&](uint4 (&b)[kU], uint32_t (&s)[kU], int p) {
#pragma unroll
      for (int u = 0; u < kU; ++u)
        if (p + u < p1) {
          b[u] = ldg_stream128_pol(wrow + (size_t)(p + u) * 512, w_pol);
          s[u] = ldg_stream32_pol(srow + (size_t)(p + u) * 32, w_pol);
        }
    };
    auto comp = [&](const uint4 (&b)[kU], const uint32_t (&s)[kU], int p) {
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        if (p + u >= p1) break;
        const int kb0 = 2 * (p + u), kb1 = kb0 + 1;
        const uint2 a0 = live ? __ldg(reinterpret_cast<const uint2*>(arow + kb0 * 32)) : make_uint2(0, 0);
        const uint2 a1 = live ? __ldg(reinterpret_cast<const uint2*>(arow + kb1 * 32)) : make_uint2(0, 0);
        uint2 a2 = make_uint2(0, 0), a3 = make_uint2(0, 0);
        if constexpr (kHi) {
          if (live2) {
            a2 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb0 * 32));
            a3 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb1 * 32));
          }
        }
        const uint32_t sfa0 = slive ? (uint32_t)__ldg(srowa + kb0) : 127u;
        const uint32_t sfa1 = slive ? (uint32_t)__ldg(srowa + kb1) : 127u;
        const uint4 w = b[u];
        const uint32_t sc = s[u];
        mma_e4m3_e2m1(c[0], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u, e2m1x4_expand(w.x & 0xFFFFu), e2m1x4_expand(w.x >> 16), sfa0,
                      sc & 0xFFu);
        mma_e4m3_e2m1(c[0], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u, e2m1x4_expand(w.y & 0xFFFFu), e2m1x4_expand(w.y >> 16), sfa1,
                      (sc >> 8) & 0xFFu);
        mma_e4m3_e2m1(c[1], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u, e2m1x4_expand(w.z & 0xFFFFu), e2m1x4_expand(w.z >> 16), sfa0,
                      (sc >> 16) & 0xFFu);
        mma_e4m3_e2m1(c[1], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u, e2m1x4_expand(w.w & 0xFFFFu), e2m1x4_expand(w.w >> 16), sfa1,
                      sc >> 24);
      }
    };

    load(ba, sa, p0);
    if (tb == (int)blockIdx.x) {
      if constexpr (!PostK) pdl_launch_dependents();
      pdl_wait();
    }
    for (int p = p0; p < p1; p += 2 * kU) {
      if (p + kU < p1) load(bb, sb, p + kU);
      comp(ba, sa, p);
      if (p + kU >= p1) break;
      if (p + 2 * kU < p1) load(ba, sa, p + 2 * kU);
      comp(bb, sb, p + kU);
    }
    if constexpr (PostK) { if (tb + (int)gridDim.x >= ntiles) pdl_launch_dependents(); }
    if (tb > (int)blockIdx.x) __syncthreads();  // ensure prev tile's epilogue finished reading red[]
    if (live) {
      const int r = wi_n * 16 + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[0][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[0][1];
      red[(wi_k * RB + g) * rows_cta + r + 8] = c[1][0];
      red[(wi_k * RB + g) * rows_cta + r + 9] = c[1][1];
    }
    if constexpr (kHi)
      if (live2) {
        const int r = wi_n * 16 + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[0][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[0][3];
        red[(wi_k * RB + g + 8) * rows_cta + r + 8] = c[1][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 9] = c[1][3];
      }
    __syncthreads();
    for (int m = warp; m < M; m += nwarps) {
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * 32 + lane];
      v = __bfloat162float(__float2bfloat16_rn(v));
      const uint32_t e = act_scale_byte(warp_max(fabsf(v)));
      oq[(size_t)m * N + n_cta + lane] = (uint8_t)quant_e4m3(v, e);
      if (lane == 0) os[(size_t)m * (N / 32) + n_cta / 32] = (uint8_t)e;
    }
  }
}


template <int G, int MT, bool kWoa, bool PostK = false>
__global__ void __launch_bounds__(512, 1) k_gemv_mxf4_rg(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                         int M, const uint8_t* __restrict__ W4,
                                                         const uint8_t* __restrict__ S4, int N, int K, int group_rows,
                                                         __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ oq,
                                                         uint8_t* __restrict__ os, int wn, int wk, int ef) {
  constexpr int RB = kMaxRows, kU = 2;
  extern __shared__ float red[];  // [wk][RB][rows_cta]
  const int rows_cta = wn * 16 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 16 * MT;
  const int P = K / 64, KB = K / 32;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const bool odd = (lane & 1) != 0;

  const int grp = kWoa ? (n_cta / group_rows) : 0;
  const int ng = kWoa ? (N / group_rows) : 1;
  const int ldx = ng * K, lds = ng * KB;
  const uint8_t* xa = xq + (size_t)g * ldx + (size_t)grp * K + 8 * t;
  const uint8_t* xsm = xs + (size_t)(odd ? g + 8 : g) * lds + (size_t)grp * KB;
  uint32_t lm = 0, lm2 = 0;
#pragma unroll
  for (int q = 0; q < G; ++q) {
    const int mq = M - RB * q;
    lm |= (uint32_t)(g < mq) << q;
    lm2 |= (uint32_t)(g + 8 < mq) << q;
  }

  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 16 * i;
    wrow[i] = W4 + ((size_t)(n / 16) * P * 32 + lane) * 16;
    srow[i] = S4 + ((size_t)(n / 16) * P * 8 + g) * 4;
  }

  float c[G][MT][2][4];
#pragma unroll
  for (int q = 0; q < G; ++q)
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) c[q][i][h][0] = c[q][i][h][1] = c[q][i][h][2] = c[q][i][h][3] = 0.f;

  const uint64_t w_pol = w36_l2_pol(ef);
  uint4 ba[kU][MT], bb[kU][MT];
  uint32_t sa[kU][MT], sb[kU][MT];
  auto load = [&](uint4 (&b)[kU][MT], uint32_t (&s)[kU][MT], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128_pol(wrow[i] + (size_t)(p + u) * 512, w_pol);
          s[u][i] = ldg_stream32_pol(srow[i] + (size_t)(p + u) * 32, w_pol);
        }
  };
  auto comp = [&](const uint4 (&b)[kU][MT], const uint32_t (&s)[kU][MT], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      if (p + u >= p1) break;
      const int kb0 = 2 * (p + u), kb1 = kb0 + 1;
      uint2 a0[G], a1[G], a2[G], a3[G];
      uint32_t sfa0[G], sfa1[G];
#pragma unroll
      for (int q = 0; q < G; ++q) {
        const bool v1 = (lm >> q) & 1u, v2 = (lm2 >> q) & 1u, sv = odd ? v2 : v1;
        const uint8_t* ar = xa + (size_t)q * RB * ldx + kb0 * 32;
        a0[q] = a1[q] = a2[q] = a3[q] = make_uint2(0, 0);
        if (v1) {
          a0[q] = __ldg(reinterpret_cast<const uint2*>(ar));
          a1[q] = __ldg(reinterpret_cast<const uint2*>(ar + 32));
        }
        if (v2) {
          a2[q] = __ldg(reinterpret_cast<const uint2*>(ar + (size_t)8 * ldx));
          a3[q] = __ldg(reinterpret_cast<const uint2*>(ar + (size_t)8 * ldx + 32));
        }
        const uint8_t* sr = xsm + (size_t)q * RB * lds + kb0;
        sfa0[q] = sv ? (uint32_t)__ldg(sr) : 127u;
        sfa1[q] = sv ? (uint32_t)__ldg(sr + 1) : 127u;
      }
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint4 w = b[u][i];
        const uint32_t sc = s[u][i];
        const uint32_t wx0 = e2m1x4_expand(w.x & 0xFFFFu), wx1 = e2m1x4_expand(w.x >> 16);
        const uint32_t wy0 = e2m1x4_expand(w.y & 0xFFFFu), wy1 = e2m1x4_expand(w.y >> 16);
        const uint32_t wz0 = e2m1x4_expand(w.z & 0xFFFFu), wz1 = e2m1x4_expand(w.z >> 16);
        const uint32_t ww0 = e2m1x4_expand(w.w & 0xFFFFu), ww1 = e2m1x4_expand(w.w >> 16);
#pragma unroll
        for (int q = 0; q < G; ++q) {
          mma_e4m3_e2m1(c[q][i][0], a0[q].x, a2[q].x, a0[q].y, a2[q].y, wx0, wx1, sfa0[q], sc & 0xFFu);
          mma_e4m3_e2m1(c[q][i][0], a1[q].x, a3[q].x, a1[q].y, a3[q].y, wy0, wy1, sfa1[q], (sc >> 8) & 0xFFu);
          mma_e4m3_e2m1(c[q][i][1], a0[q].x, a2[q].x, a0[q].y, a2[q].y, wz0, wz1, sfa0[q], (sc >> 16) & 0xFFu);
          mma_e4m3_e2m1(c[q][i][1], a1[q].x, a3[q].x, a1[q].y, a3[q].y, ww0, ww1, sfa1[q], sc >> 24);
        }
      }
    }
  };

  load(ba, sa, p0);
  if constexpr (!PostK) pdl_launch_dependents();
  pdl_wait();
  for (int p = p0; p < p1; p += 2 * kU) {
    if (p + kU < p1) load(bb, sb, p + kU);
    comp(ba, sa, p);
    if (p + kU >= p1) break;
    if (p + 2 * kU < p1) load(ba, sa, p + 2 * kU);
    comp(bb, sb, p + kU);
  }
  if constexpr (PostK) pdl_launch_dependents();  // mega21a: mxf4_rg

#pragma unroll
  for (int q = 0; q < G; ++q) {
    const int mq = min(RB, M - RB * q);
    if (mq <= 0) break;
    if ((lm >> q) & 1u)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 16 * MT + 16 * i + 2 * t;
        red[(wi_k * RB + g) * rows_cta + r] = c[q][i][0][0];
        red[(wi_k * RB + g) * rows_cta + r + 1] = c[q][i][0][1];
        red[(wi_k * RB + g) * rows_cta + r + 8] = c[q][i][1][0];
        red[(wi_k * RB + g) * rows_cta + r + 9] = c[q][i][1][1];
      }
    if ((lm2 >> q) & 1u)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 16 * MT + 16 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[q][i][0][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[q][i][0][3];
        red[(wi_k * RB + g + 8) * rows_cta + r + 8] = c[q][i][1][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 9] = c[q][i][1][3];
      }
    __syncthreads();
    if constexpr (kWoa) {
      const int nwarps = blockDim.x >> 5;
      for (int m = warp; m < mq; m += nwarps) {
        float v = 0.f;
        for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * 32 + lane];
        v = __bfloat162float(__float2bfloat16_rn(v));
        const uint32_t e = act_scale_byte(warp_max(fabsf(v)));
        oq[(size_t)(RB * q + m) * N + n_cta + lane] = (uint8_t)quant_e4m3(v, e);
        if (lane == 0) os[(size_t)(RB * q + m) * (N / 32) + n_cta / 32] = (uint8_t)e;
      }
    } else {
      for (int idx = threadIdx.x; idx < mq * rows_cta; idx += blockDim.x) {
        const int m = idx / rows_cta, r = idx - m * rows_cta;
        float v = 0.f;
        for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
        yb[(size_t)(RB * q + m) * N + n_cta + r] = __float2bfloat16_rn(v);
      }
    }
    if (q + 1 < G) __syncthreads();
  }
}

// MEGA10A (0-ULP): Persistent 3-CTA/SM MXFP4 GEMV for DSGB10_WQB_MT2=2 (MT=2, wn=1, wk=5, 160t, 144 CTAs,
// single rmsnorm_rows per CTA) and DSGB10_WOB_MT2=2 (MT=1, wn=1, wk=8, 256t, 144 CTAs across 320 tiles).
// Uses bijective SM-balanced stride (blockIdx.x * 49) % 144 (gcd(49,144)==1; stateless & CUDA-Graph safe)
// so extra remainder tiles spread evenly across all 48 SMs under both contiguous and round-robin scheduling.
template <int MT, bool kHi, bool NORM, int kMaxThr, int kMinCta, bool PostK = false>
__global__ void __launch_bounds__(kMaxThr, kMinCta)
k_gemv_mxf4_p(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M,
              const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4, int N, int K,
              __nv_bfloat16* __restrict__ yb, int wn, int wk, NormIn nin, int ef) {
  static_assert(!NORM || !kHi, "k_gemv_mxf4_p NORM supports M <= kLowRows");
  constexpr int RB = kHi ? kMaxRows : kLowRows, kU = 2;
  extern __shared__ float red[];  // [wk][RB][rows_cta] (NORM: >= 256+RB, then sxq[M][K+32] + sxs[M][K/32])
  const int rows_cta = wn * 16 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int P = K / 64, KB = K / 32;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const bool live = g < M, live2 = kHi && (g + 8 < M), odd = (lane & 1) != 0;
  const bool slive = odd ? live2 : live;

  uint8_t* const sxq = reinterpret_cast<uint8_t*>(red + max(wk * RB * rows_cta, 256 + RB));
  uint8_t* const sxs = sxq + (size_t)M * (K + 32);
  const int ldx = NORM ? (K + 32) : K, lds = KB;
  const uint8_t* const arow = (NORM ? sxq : xq) + (size_t)(live ? g : 0) * ldx + 8 * t;
  const uint8_t* const arow2 = xq + (size_t)(live2 ? g + 8 : 0) * ldx + 8 * t;
  const uint8_t* const srowa = (NORM ? sxs : xs) + (size_t)(slive ? (odd ? g + 8 : g) : 0) * lds;

  const int ntiles = N / rows_cta;
  const int tb0 = (gridDim.x == 144) ? (int)((blockIdx.x * 49u) % 144u) : (int)blockIdx.x;
  if (tb0 >= ntiles) { pdl_launch_dependents(); pdl_wait(); return; }  // mega21a: defensive PDL

  const uint64_t w_pol = w36_l2_pol(ef);
  uint4 ba[kU][MT], bb[kU][MT];
  uint32_t sa[kU][MT], sb[kU][MT];

  auto load_tile = [&](const uint8_t* wrow0, const uint8_t* srow0,
                       uint4 (&b)[kU][MT], uint32_t (&s)[kU][MT], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128_pol(wrow0 + ((size_t)i * P + p + u) * 512, w_pol);
          s[u][i] = ldg_stream32_pol(srow0 + ((size_t)i * P + p + u) * 32, w_pol);
        }
  };
  auto comp_tile = [&](float (&c)[MT][2][4], const uint4 (&b)[kU][MT], const uint32_t (&s)[kU][MT], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      if (p + u >= p1) break;
      const int kb0 = 2 * (p + u), kb1 = kb0 + 1;
      const uint2 a0 = live ? (NORM ? *reinterpret_cast<const uint2*>(arow + kb0 * 32)
                                    : __ldg(reinterpret_cast<const uint2*>(arow + kb0 * 32)))
                            : make_uint2(0, 0);
      const uint2 a1 = live ? (NORM ? *reinterpret_cast<const uint2*>(arow + kb1 * 32)
                                    : __ldg(reinterpret_cast<const uint2*>(arow + kb1 * 32)))
                            : make_uint2(0, 0);
      uint2 a2 = make_uint2(0, 0), a3 = make_uint2(0, 0);
      if constexpr (kHi) {
        if (live2) {
          a2 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb0 * 32));
          a3 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb1 * 32));
        }
      }
      const uint32_t sfa0 = slive ? (NORM ? (uint32_t)srowa[kb0] : (uint32_t)__ldg(srowa + kb0)) : 127u;
      const uint32_t sfa1 = slive ? (NORM ? (uint32_t)srowa[kb1] : (uint32_t)__ldg(srowa + kb1)) : 127u;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint4 w = b[u][i];
        const uint32_t sc = s[u][i];
        mma_e4m3_e2m1(c[i][0], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u,
                      e2m1x4_expand(w.x & 0xFFFFu), e2m1x4_expand(w.x >> 16), sfa0, sc & 0xFFu);
        mma_e4m3_e2m1(c[i][0], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u,
                      e2m1x4_expand(w.y & 0xFFFFu), e2m1x4_expand(w.y >> 16), sfa1, (sc >> 8) & 0xFFu);
        mma_e4m3_e2m1(c[i][1], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u,
                      e2m1x4_expand(w.z & 0xFFFFu), e2m1x4_expand(w.z >> 16), sfa0, (sc >> 16) & 0xFFu);
        mma_e4m3_e2m1(c[i][1], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u,
                      e2m1x4_expand(w.w & 0xFFFFu), e2m1x4_expand(w.w >> 16), sfa1, sc >> 24);
      }
    }
  };

  for (int tb = tb0; tb < ntiles; tb += (int)gridDim.x) {
    const int n_cta = tb * rows_cta, n0 = n_cta + wi_n * 16 * MT;
    const uint8_t* const wrow0 = W4 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
    const uint8_t* const srow0 = S4 + ((size_t)(n0 / 16) * P * 8 + g) * 4;
    float c[MT][2][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;

    load_tile(wrow0, srow0, ba, sa, p0);
    if (tb == tb0) {
      if constexpr (!PostK) pdl_launch_dependents();
      pdl_wait();
      if constexpr (NORM) {
        const bool first = (blockIdx.x == 0);
        rmsnorm_rows<RB>(nin.x, K, nin.w, M, K, nin.eps, red, nullptr, 0, sxq, K + 32, sxs,
                         first ? nin.q : nullptr, first ? nin.qs : nullptr);
        __syncthreads();
      }
    }
    for (int p = p0; p < p1; p += 2 * kU) {
      if (p + kU < p1) load_tile(wrow0, srow0, bb, sb, p + kU);
      comp_tile(c, ba, sa, p);
      if (p + kU >= p1) break;
      if (p + 2 * kU < p1) load_tile(wrow0, srow0, ba, sa, p + 2 * kU);
      comp_tile(c, bb, sb, p + kU);
    }
    if constexpr (PostK) { if (tb + (int)gridDim.x >= ntiles) pdl_launch_dependents(); }  // mega21a: mxf4_p
    if (tb > tb0) __syncthreads();  // ensure previous tile's epilogue finished reading red[]
    if (live)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 16 * MT + 16 * i + 2 * t;
        red[(wi_k * RB + g) * rows_cta + r] = c[i][0][0];
        red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][0][1];
        red[(wi_k * RB + g) * rows_cta + r + 8] = c[i][1][0];
        red[(wi_k * RB + g) * rows_cta + r + 9] = c[i][1][1];
      }
    if constexpr (kHi)
      if (live2)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const int r = wi_n * 16 * MT + 16 * i + 2 * t;
          red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][0][2];
          red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][0][3];
          red[(wi_k * RB + g + 8) * rows_cta + r + 8] = c[i][1][2];
          red[(wi_k * RB + g + 8) * rows_cta + r + 9] = c[i][1][3];
        }
    __syncthreads();
    for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
      const int m = idx / rows_cta, r = idx - m * rows_cta;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
      yb[(size_t)m * N + n_cta + r] = __float2bfloat16_rn(v);
    }
  }
}

// MEGA10A (0-ULP): Occupancy-specialized, zero-spill wide-exact (R=17..64) MXFP4 row-group kernel
// for DSGB10_RG_FP4_2CTA=1|2. Splits activation loads per-q and per-kb0/kb1 (5 live activation regs
// instead of 40 at G=4) and uses kU=1 for MT=2 (same 2048 B/warp prefetch depth as MT=1 kU=2) while
// preserving the exact per-accumulator kb0-then-kb1 MMA order and wk split-K reduction order (0-ULP).
template <int G, int MT, bool kWoa, int kMaxThr, int kMinCta, bool PostK = false>
__global__ void __launch_bounds__(kMaxThr, kMinCta)
k_gemv_mxf4_rg_occ(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M,
                   const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4, int N, int K,
                   int group_rows, __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ oq,
                   uint8_t* __restrict__ os, int wn, int wk, int ef) {
  constexpr int RB = kMaxRows;
  extern __shared__ float red[];  // [wk][RB][rows_cta]
  const int P = K / 64, KB = K / 32;
  const uint64_t w_pol = w36_l2_pol(ef);
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n0 = (threadIdx.x >> 5) % wn, wi_k0 = (threadIdx.x >> 5) / wn;
  const int p0 = (P * wi_k0) / wk, p1 = (P * (wi_k0 + 1)) / wk;
  const bool odd = (lane & 1) != 0;
  const int rows_cta0 = wn * 16 * MT;
  const int n_cta0 = blockIdx.x * rows_cta0, n0_init = n_cta0 + wi_n0 * 16 * MT;
  const int grp = kWoa ? (n_cta0 / group_rows) : 0;
  const int ng = kWoa ? (N / group_rows) : 1;
  const int ldx = ng * K, lds = ng * KB;
  const uint8_t* xa_p = xq + (size_t)g * ldx + (size_t)grp * K + 8 * t + (size_t)p0 * 64;
  const uint8_t* xsm_p = xs + (size_t)(odd ? g + 8 : g) * lds + (size_t)grp * KB + (size_t)p0 * 2;
  uint32_t lm = 0, lm2 = 0;
#pragma unroll
  for (int q = 0; q < G; ++q) {
    const int mq = M - RB * q;
    lm |= (uint32_t)(g < mq) << q;
    lm2 |= (uint32_t)(g + 8 < mq) << q;
  }

  const uint8_t* wp0 = W4 + (((size_t)(n0_init / 16) * P + p0) * 32 + lane) * 16;
  const uint8_t* sp0 = S4 + (((size_t)(n0_init / 16) * P + p0) * 8 + g) * 4;
  const size_t w_tile_bytes = (size_t)P * 512;
  const size_t s_tile_bytes = (size_t)P * 32;

  float c[G][MT][2][4];
#pragma unroll
  for (int q = 0; q < G; ++q)
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) c[q][i][h][0] = c[q][i][h][1] = c[q][i][h][2] = c[q][i][h][3] = 0.f;

  // WAVE36A: Low-register K-loop (0-ULP): pointer-incremented wp/sp/xa/xsm, single-tile expand
  // reused across all G groups, single-q kb0-then-kb1 activation loads, and single-buffer weight
  // fetch when G>=3 && MT==2 (ping-pong otherwise) to eliminate live register pressure.
  auto comp_tile = [&](int i_idx, const uint4& w, uint32_t sc, const uint8_t* xa_cur, const uint8_t* xsm_cur) {
    const uint32_t wx0 = e2m1x4_expand(w.x & 0xFFFFu), wx1 = e2m1x4_expand(w.x >> 16);
    const uint32_t wz0 = e2m1x4_expand(w.z & 0xFFFFu), wz1 = e2m1x4_expand(w.z >> 16);
    const uint32_t sf0 = sc & 0xFFu, sf2 = (sc >> 16) & 0xFFu;
#pragma unroll
    for (int q = 0; q < G; ++q) {
      const bool v1 = (lm >> q) & 1u, v2 = (lm2 >> q) & 1u, sv = odd ? v2 : v1;
      const uint8_t* const ar = xa_cur + (size_t)q * RB * ldx;
      const uint8_t* const sr = xsm_cur + (size_t)q * RB * lds;
      const uint2 a0 = v1 ? __ldg(reinterpret_cast<const uint2*>(ar)) : make_uint2(0, 0);
      const uint2 a2 = v2 ? __ldg(reinterpret_cast<const uint2*>(ar + (size_t)8 * ldx)) : make_uint2(0, 0);
      const uint32_t sfa0 = sv ? (uint32_t)__ldg(sr) : 127u;
      if (i_idx == 0) {
        mma_e4m3_e2m1(c[q][0][0], a0.x, a2.x, a0.y, a2.y, wx0, wx1, sfa0, sf0);
        mma_e4m3_e2m1(c[q][0][1], a0.x, a2.x, a0.y, a2.y, wz0, wz1, sfa0, sf2);
      } else if constexpr (MT > 1) {
        mma_e4m3_e2m1(c[q][1][0], a0.x, a2.x, a0.y, a2.y, wx0, wx1, sfa0, sf0);
        mma_e4m3_e2m1(c[q][1][1], a0.x, a2.x, a0.y, a2.y, wz0, wz1, sfa0, sf2);
      }
      asm volatile("" ::: "memory");
    }
    const uint32_t wy0 = e2m1x4_expand(w.y & 0xFFFFu), wy1 = e2m1x4_expand(w.y >> 16);
    const uint32_t ww0 = e2m1x4_expand(w.w & 0xFFFFu), ww1 = e2m1x4_expand(w.w >> 16);
    const uint32_t sf1 = (sc >> 8) & 0xFFu, sf3 = sc >> 24;
#pragma unroll
    for (int q = 0; q < G; ++q) {
      const bool v1 = (lm >> q) & 1u, v2 = (lm2 >> q) & 1u, sv = odd ? v2 : v1;
      const uint8_t* const ar = xa_cur + (size_t)q * RB * ldx + 32;
      const uint8_t* const sr = xsm_cur + (size_t)q * RB * lds + 1;
      const uint2 a1 = v1 ? __ldg(reinterpret_cast<const uint2*>(ar)) : make_uint2(0, 0);
      const uint2 a3 = v2 ? __ldg(reinterpret_cast<const uint2*>(ar + (size_t)8 * ldx)) : make_uint2(0, 0);
      const uint32_t sfa1 = sv ? (uint32_t)__ldg(sr) : 127u;
      if (i_idx == 0) {
        mma_e4m3_e2m1(c[q][0][0], a1.x, a3.x, a1.y, a3.y, wy0, wy1, sfa1, sf1);
        mma_e4m3_e2m1(c[q][0][1], a1.x, a3.x, a1.y, a3.y, ww0, ww1, sfa1, sf3);
      } else if constexpr (MT > 1) {
        mma_e4m3_e2m1(c[q][1][0], a1.x, a3.x, a1.y, a3.y, wy0, wy1, sfa1, sf1);
        mma_e4m3_e2m1(c[q][1][1], a1.x, a3.x, a1.y, a3.y, ww0, ww1, sfa1, sf3);
      }
      asm volatile("" ::: "memory");
    }
  };

  constexpr bool kSingleBuf = (MT >= 2 && G >= 3);
  int rem = p1 - p0;
  if constexpr (kSingleBuf) {
    uint4 w0{};
    uint32_t s0 = 0u;
    if (rem > 0) {
      w0 = ldg_stream128_pol(wp0, w_pol);
      s0 = ldg_stream32_pol(sp0, w_pol);
    }
    if constexpr (!PostK) pdl_launch_dependents();
    pdl_wait();
#pragma unroll 1
    for (int k = 0; k < rem; ++k) {
      comp_tile(0, w0, s0, xa_p, xsm_p);
      uint4 w1 = ldg_stream128_pol(wp0 + w_tile_bytes, w_pol);
      uint32_t s1 = ldg_stream32_pol(sp0 + s_tile_bytes, w_pol);
      comp_tile(1, w1, s1, xa_p, xsm_p);
      wp0 += 512;
      sp0 += 32;
      xa_p += 64;
      xsm_p += 2;
      if (k + 1 < rem) {
        w0 = ldg_stream128_pol(wp0, w_pol);
        s0 = ldg_stream32_pol(sp0, w_pol);
      }
    }
  } else {
    uint4 w_cur{}, w_nxt{};
    uint32_t s_cur = 0u, s_nxt = 0u;
    if (rem > 0) {
      w_cur = ldg_stream128_pol(wp0, w_pol);
      s_cur = ldg_stream32_pol(sp0, w_pol);
    }
    if constexpr (!PostK) pdl_launch_dependents();
    pdl_wait();
#pragma unroll 1
    for (int k = 0; k < rem; ++k) {
      if constexpr (MT == 2) {
        w_nxt = ldg_stream128_pol(wp0 + w_tile_bytes, w_pol);
        s_nxt = ldg_stream32_pol(sp0 + s_tile_bytes, w_pol);
        comp_tile(0, w_cur, s_cur, xa_p, xsm_p);
        wp0 += 512;
        sp0 += 32;
        if (k + 1 < rem) {
          w_cur = ldg_stream128_pol(wp0, w_pol);
          s_cur = ldg_stream32_pol(sp0, w_pol);
        }
        comp_tile(1, w_nxt, s_nxt, xa_p, xsm_p);
      } else {
        wp0 += 512;
        sp0 += 32;
        if (k + 1 < rem) {
          w_nxt = ldg_stream128_pol(wp0, w_pol);
          s_nxt = ldg_stream32_pol(sp0, w_pol);
        }
        comp_tile(0, w_cur, s_cur, xa_p, xsm_p);
        w_cur = w_nxt;
        s_cur = s_nxt;
      }
      xa_p += 64;
      xsm_p += 2;
    }
  }
  if constexpr (PostK) pdl_launch_dependents();  // mega21a: mxf4_rg_occ

  const int warp = threadIdx.x >> 5;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int rows_cta = wn * 16 * MT;
  const int n_cta = blockIdx.x * rows_cta;
#pragma unroll
  for (int q = 0; q < G; ++q) {
    const int mq = min(RB, M - RB * q);
    if (mq <= 0) break;
    if ((lm >> q) & 1u)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 16 * MT + 16 * i + 2 * t;
        red[(wi_k * RB + g) * rows_cta + r] = c[q][i][0][0];
        red[(wi_k * RB + g) * rows_cta + r + 1] = c[q][i][0][1];
        red[(wi_k * RB + g) * rows_cta + r + 8] = c[q][i][1][0];
        red[(wi_k * RB + g) * rows_cta + r + 9] = c[q][i][1][1];
      }
    if ((lm2 >> q) & 1u)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 16 * MT + 16 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[q][i][0][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[q][i][0][3];
        red[(wi_k * RB + g + 8) * rows_cta + r + 8] = c[q][i][1][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 9] = c[q][i][1][3];
      }
    __syncthreads();
    if constexpr (kWoa) {
      const int nwarps = blockDim.x >> 5;
      for (int m = warp; m < mq; m += nwarps) {
        float v = 0.f;
        for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * 32 + lane];
        v = __bfloat162float(__float2bfloat16_rn(v));
        const uint32_t e = act_scale_byte(warp_max(fabsf(v)));
        oq[(size_t)(RB * q + m) * N + n_cta + lane] = (uint8_t)quant_e4m3(v, e);
        if (lane == 0) os[(size_t)(RB * q + m) * (N / 32) + n_cta / 32] = (uint8_t)e;
      }
    } else {
      for (int idx = threadIdx.x; idx < mq * rows_cta; idx += blockDim.x) {
        const int m = idx / rows_cta, r = idx - m * rows_cta;
        float v = 0.f;
        for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
        yb[(size_t)(RB * q + m) * N + n_cta + r] = __float2bfloat16_rn(v);
      }
    }
    if (q + 1 < G) __syncthreads();
  }
}

}  // namespace

void quant_fp8_to_mxf4_l3(const uint8_t* W8, const uint8_t* S8, uint8_t* W4, uint8_t* S4, int N, int K,
                          cudaStream_t st, bool norm_ties) {
  if (N % 16 || K % 64) die("quant_fp8_to_mxf4_l3: N=%d K=%d", N, K);
  static const int mse_mode = [] {
    const char* e = std::getenv("DSGB10_FP4_MSE");
    int v = (e && *e) ? std::atoi(e) : 2;
    return v < 0 ? 0 : (v > 2 ? 2 : v);
  }();
  static bool logged = false;
  if (!logged) {
    logged = true;
    std::fprintf(stderr, "dsk: quant_fp8_to_mxf4_l3 DSGB10_FP4_MSE=%d\n", mse_mode);
  }
  const size_t total_warps = (size_t)N * (K / 32);
  const unsigned blocks = (unsigned)((total_warps + 7) / 8);
  k_quant_fp8_to_mxf4_l3<<<blocks, 256, 0, st>>>(W8, S8, W4, S4, N, K, norm_ties, mse_mode);
  CUDA_CHECK(cudaGetLastError());
}

void quant_bf16_l2_to_fp8_l1(const uint8_t* W16, uint8_t* W8, uint8_t* S8, int N, int K, cudaStream_t st) {
  if (N % 32 || K % 64) die("quant_bf16_l2_to_fp8_l1: N=%d K=%d", N, K);
  const unsigned blocks = (unsigned)(((size_t)(N / 32) * (K / 32) + 7) / 8);
  k_quant_bf16_l2_to_fp8_l1<<<blocks, 256, 0, st>>>(W16, W8, S8, N, K);
  CUDA_CHECK(cudaGetLastError());
}

// mega21a: gemv_mxf4 PostK dispatch
template <bool PostK>
void gemv_mxf4_impl(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                    __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 16 * cfg.mt;
  const bool hi = M > kLowRows;
  const size_t smem = (size_t)cfg.wk * (hi ? kMaxRows : kLowRows) * rows_cta * 4;
  if (cfg.ctas != 0) {
    const int ntiles = N / rows_cta;
    const int ctas = cfg.ctas < 0 ? std::min(ntiles, (-cfg.ctas) * woa_sm_count()) : std::min(ntiles, cfg.ctas);
    const int ef = dense_weight_ef_fp4();
    if (cfg.mt == 2 && cfg.wn == 1 && cfg.wk == 5) {
      launch_pdl(hi ? k_gemv_mxf4_p<2, true, false, 160, 3, PostK> : k_gemv_mxf4_p<2, false, false, 160, 3, PostK>, dim3(ctas),
                 dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, y, cfg.wn, cfg.wk, NormIn{}, ef);
      return;
    }
    if (cfg.mt == 1 && cfg.wn == 1 && cfg.wk == 8) {
      launch_pdl(hi ? k_gemv_mxf4_p<1, true, false, 256, 3, PostK> : k_gemv_mxf4_p<1, false, false, 256, 3, PostK>, dim3(ctas),
                 dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, y, cfg.wn, cfg.wk, NormIn{}, ef);
      return;
    }
  }
  const int ef = dense_weight_ef_fp4();
  switch (cfg.mt) {
    case 1:
      launch_pdl(hi ? k_gemv_mxf4<1, false, true, false, PostK> : k_gemv_mxf4<1, false, false, false, PostK>, dim3(N / rows_cta),
                 dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, cfg.wn, cfg.wk,
                 NormIn{}, ef);
      break;
    case 2:
      launch_pdl(hi ? k_gemv_mxf4<2, false, true, false, PostK> : k_gemv_mxf4<2, false, false, false, PostK>, dim3(N / rows_cta),
                 dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, cfg.wn, cfg.wk,
                 NormIn{}, ef);
      break;
    default: die("gemv_mxf4: mt=%d", cfg.mt);
  }
}

void gemv_mxf4(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
               __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 16 * cfg.mt;
  if (M < 1 || M > kMaxRows || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 || K % 64 || N % rows_cta)
    die("gemv_mxf4: M=%d N=%d K=%d mt=%d wn=%d wk=%d", M, N, K, cfg.mt, cfg.wn, cfg.wk);
  if (pdl_post_k()) gemv_mxf4_impl<true>(xq, xs, M, W4, S4, N, K, y, cfg, st);
  else gemv_mxf4_impl<false>(xq, xs, M, W4, S4, N, K, y, cfg, st);
}

template <int MT, bool PostK>
void launch_mxf4_norm(const NormIn& nin, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                      __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 16 * MT;
  const size_t smem = (size_t)std::max(cfg.wk * kLowRows * rows_cta, 256 + kLowRows) * sizeof(float) +
                      (size_t)M * (K + 32 + K / 32);
  if constexpr (MT == 2) {
    if (cfg.ctas != 0 && cfg.wn == 1 && cfg.wk == 5) {
      const int ntiles = N / rows_cta;
      const int ctas = cfg.ctas < 0 ? std::min(ntiles, (-cfg.ctas) * woa_sm_count()) : std::min(ntiles, cfg.ctas);
      static size_t attr_p = 48 * 1024;
      if (smem > attr_p) {
        CUDA_CHECK(cudaFuncSetAttribute(k_gemv_mxf4_p<2, false, true, 160, 3, PostK>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr_p = smem;
      }
      launch_pdl(k_gemv_mxf4_p<2, false, true, 160, 3, PostK>, dim3(ctas), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl,
                 (const uint8_t*)nullptr, (const uint8_t*)nullptr, M, W4, S4, N, K, y, cfg.wn, cfg.wk, nin,
                 dense_weight_ef_fp4());
      return;
    }
  }
  static size_t attr = 48 * 1024;
  if (smem > attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv_mxf4<MT, false, false, true, PostK>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = smem;
  }
  launch_pdl(k_gemv_mxf4<MT, false, false, true, PostK>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl,
             (const uint8_t*)nullptr, (const uint8_t*)nullptr, M, W4, S4, N, K, 0, y, (uint8_t*)nullptr,
             (uint8_t*)nullptr, cfg.wn, cfg.wk, nin, dense_weight_ef_fp4());
}

void gemv_mxf4_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* W4,
                    const uint8_t* S4, int N, int K, __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st, uint8_t* q_out,
                    uint8_t* qs_out) {
  const int rows_cta = cfg.wn * 16 * cfg.mt;
  if (M < 1 || M > kLowRows || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 || K % 256 || N % rows_cta)
    die("gemv_mxf4_norm: M=%d N=%d K=%d mt=%d wn=%d wk=%d", M, N, K, cfg.mt, cfg.wn, cfg.wk);
  const NormIn nin{x, norm_w, eps, nullptr, q_out, qs_out};
  if (pdl_post_k()) {
    switch (cfg.mt) {
      case 1: launch_mxf4_norm<1, true>(nin, M, W4, S4, N, K, y, cfg, st); break;
      case 2: launch_mxf4_norm<2, true>(nin, M, W4, S4, N, K, y, cfg, st); break;
      default: die("gemv_mxf4_norm: mt=%d", cfg.mt);
    }
  } else {
    switch (cfg.mt) {
      case 1: launch_mxf4_norm<1, false>(nin, M, W4, S4, N, K, y, cfg, st); break;
      case 2: launch_mxf4_norm<2, false>(nin, M, W4, S4, N, K, y, cfg, st); break;
      default: die("gemv_mxf4_norm: mt=%d", cfg.mt);
    }
  }
}

template <bool PostK>
void gemv_mxf4_woa_impl(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                        int group_rows, uint8_t* oq, uint8_t* os, GemvCfg cfg, cudaStream_t st) {
  const bool hi = M > kLowRows;
  const size_t smem = (size_t)cfg.wk * (hi ? kMaxRows : kLowRows) * 32 * 4;
  static const int wave48_woa = getenv("DSGB10_WAVE48_WOA") ? atoi(getenv("DSGB10_WAVE48_WOA")) : 0;
  const int ef = dense_weight_ef_fp4();
  if (wave48_woa == 1 && cfg.mt == 1 && cfg.wn == 2) {
    // 256 thr/CTA (MT=2, wn=1, wk=8 preserved -> 0-ULP): 2 CTAs/SM = 96/wave -> 64 CTAs in 1 single wave!
    launch_pdl(hi ? k_gemv_mxf4<2, true, true, false, PostK> : k_gemv_mxf4<2, true, false, false, PostK>, dim3(N / 32),
               dim3(32 * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, group_rows, nullptr, oq, os, 1, cfg.wk,
               NormIn{}, ef);
    return;
  }
  if (wave48_woa == 2 && cfg.mt == 1 && cfg.wn == 2) {
    const int ctas = std::min(N / 32, woa_sm_count());
    launch_pdl(hi ? k_gemv_mxf4_woa_p<true, PostK> : k_gemv_mxf4_woa_p<false, PostK>, dim3(ctas), dim3(32 * cfg.wn * cfg.wk),
               smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, group_rows, oq, os, cfg.wn, cfg.wk, ef);
    return;
  }
  launch_pdl(hi ? k_gemv_mxf4<1, true, true, false, PostK> : k_gemv_mxf4<1, true, false, false, PostK>, dim3(N / 32), dim3(32 * cfg.wn * cfg.wk),
             smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, group_rows, nullptr, oq, os, cfg.wn, cfg.wk, NormIn{}, ef);
}

void gemv_mxf4_woa(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                   int group_rows, uint8_t* oq, uint8_t* os, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 16 * cfg.mt;
  if (M < 1 || M > kMaxRows || rows_cta != 32 || cfg.wn * cfg.wk > 16 || K % 64 || N % 32 || group_rows % 32)
    die("gemv_mxf4_woa: M=%d N=%d K=%d gr=%d mt=%d wn=%d wk=%d", M, N, K, group_rows, cfg.mt, cfg.wn, cfg.wk);
  if (pdl_post_k()) gemv_mxf4_woa_impl<true>(xq, xs, M, W4, S4, N, K, group_rows, oq, os, cfg, st);
  else gemv_mxf4_woa_impl<false>(xq, xs, M, W4, S4, N, K, group_rows, oq, os, cfg, st);
}

template <bool PostK>
void gemv_mxf4_rows_impl(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                         __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 16 * cfg.mt;
  const int G = (M + kMaxRows - 1) / kMaxRows;
  const size_t smem = (size_t)cfg.wk * kMaxRows * rows_cta * 4;
  const int ef = dense_weight_ef_fp4();
  static const int rg_fp4_2cta = getenv("DSGB10_RG_FP4_2CTA") ? atoi(getenv("DSGB10_RG_FP4_2CTA")) : 0;
  if (rg_fp4_2cta >= 1) {
    if (cfg.wn == 2 && cfg.wk == 5) {
      switch (G) {
        case 2: launch_pdl(k_gemv_mxf4_rg_occ<2, 2, false, 160, 3, PostK>, dim3(N / 32), dim3(160), smem, st, cfg.pdl,
                           xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, 1, 5, ef); return;
        case 3: launch_pdl(k_gemv_mxf4_rg_occ<3, 2, false, 160, 3, PostK>, dim3(N / 32), dim3(160), smem, st, cfg.pdl,
                           xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, 1, 5, ef); return;
        case 4: launch_pdl(k_gemv_mxf4_rg_occ<4, 2, false, 160, 3, PostK>, dim3(N / 32), dim3(160), smem, st, cfg.pdl,
                           xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, 1, 5, ef); return;
        default: break;
      }
    }
    if (cfg.wn == 1 && cfg.wk == 8) {
      if (rg_fp4_2cta >= 2 && (N % 32 == 0)) {
        const size_t smem2 = (size_t)cfg.wk * kMaxRows * 32 * 4;
        switch (G) {
          case 2: launch_pdl(k_gemv_mxf4_rg_occ<2, 2, false, 256, 2, PostK>, dim3(N / 32), dim3(256), smem2, st, cfg.pdl,
                             xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, 1, 8, ef); return;
          case 3: launch_pdl(k_gemv_mxf4_rg_occ<3, 2, false, 256, 2, PostK>, dim3(N / 32), dim3(256), smem2, st, cfg.pdl,
                             xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, 1, 8, ef); return;
          case 4: launch_pdl(k_gemv_mxf4_rg_occ<4, 2, false, 256, 2, PostK>, dim3(N / 32), dim3(256), smem2, st, cfg.pdl,
                             xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, 1, 8, ef); return;
          default: break;
        }
      }
      switch (G) {
        case 2: launch_pdl(k_gemv_mxf4_rg_occ<2, 1, false, 256, 2, PostK>, dim3(N / 16), dim3(256), smem, st, cfg.pdl,
                           xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, 1, 8, ef); return;
        case 3: launch_pdl(k_gemv_mxf4_rg_occ<3, 1, false, 256, 2, PostK>, dim3(N / 16), dim3(256), smem, st, cfg.pdl,
                           xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, 1, 8, ef); return;
        case 4: launch_pdl(k_gemv_mxf4_rg_occ<4, 1, false, 256, 2, PostK>, dim3(N / 16), dim3(256), smem, st, cfg.pdl,
                           xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, 1, 8, ef); return;
        default: break;
      }
    }
  }
  switch (G) {
    case 2: launch_pdl(k_gemv_mxf4_rg<2, 1, false, PostK>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl,
                       xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, cfg.wn, cfg.wk, ef); break;
    case 3: launch_pdl(k_gemv_mxf4_rg<3, 1, false, PostK>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl,
                       xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, cfg.wn, cfg.wk, ef); break;
    case 4: launch_pdl(k_gemv_mxf4_rg<4, 1, false, PostK>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl,
                       xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, cfg.wn, cfg.wk, ef); break;
    default: die("gemv_mxf4_rows: G=%d", G);
  }
}

void gemv_mxf4_rows(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                    __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  if (M <= kMaxRows) { gemv_mxf4(xq, xs, M, W4, S4, N, K, y, cfg, st); return; }
  const int rows_cta = cfg.wn * 16 * cfg.mt;
  if (M > 64 || cfg.mt != 1 || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 || K % 64 || N % rows_cta)
    die("gemv_mxf4_rows: M=%d N=%d K=%d mt=%d wn=%d wk=%d", M, N, K, cfg.mt, cfg.wn, cfg.wk);
  if (pdl_post_k()) gemv_mxf4_rows_impl<true>(xq, xs, M, W4, S4, N, K, y, cfg, st);
  else gemv_mxf4_rows_impl<false>(xq, xs, M, W4, S4, N, K, y, cfg, st);
}

void gemv_mxf4_rows(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                    __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st, int col0, int cols) {
  if (col0 < 0 || cols < 16 || (col0 & 15) || (cols & 15) || col0 + cols > N || K % 64)
    die("gemv_mxf4_rows(strip): N=%d K=%d col0=%d cols=%d", N, K, col0, cols);
  // L3 MXFP4 layout: tile n/16 occupies P*32*16 = 16*(K/2) weight bytes and P*8*4 = 16*(K/32) scale bytes.
  gemv_mxf4_rows(xq, xs, M, W4 + (size_t)col0 * (K / 2), S4 + (size_t)col0 * (K / 32), cols, K, y, cfg, st);
}

template <bool PostK>
void gemv_mxf4_woa_rows_impl(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                             int group_rows, uint8_t* oq, uint8_t* os, GemvCfg cfg, cudaStream_t st) {
  const int G = (M + kMaxRows - 1) / kMaxRows;
  const size_t smem = (size_t)cfg.wk * kMaxRows * 32 * 4;
  const int ef = dense_weight_ef_fp4();
  static const int rg_fp4_2cta = getenv("DSGB10_RG_FP4_2CTA") ? atoi(getenv("DSGB10_RG_FP4_2CTA")) : 0;
  if (rg_fp4_2cta >= 1 && cfg.wn == 2 && cfg.wk == 8) {
    switch (G) {
      case 2: launch_pdl(k_gemv_mxf4_rg_occ<2, 2, true, 256, 2, PostK>, dim3(N / 32), dim3(256), smem, st, cfg.pdl,
                         xq, xs, M, W4, S4, N, K, group_rows, nullptr, oq, os, 1, 8, ef); return;
      case 3: launch_pdl(k_gemv_mxf4_rg_occ<3, 2, true, 256, 2, PostK>, dim3(N / 32), dim3(256), smem, st, cfg.pdl,
                         xq, xs, M, W4, S4, N, K, group_rows, nullptr, oq, os, 1, 8, ef); return;
      case 4: launch_pdl(k_gemv_mxf4_rg_occ<4, 2, true, 256, 2, PostK>, dim3(N / 32), dim3(256), smem, st, cfg.pdl,
                         xq, xs, M, W4, S4, N, K, group_rows, nullptr, oq, os, 1, 8, ef); return;
      default: break;
    }
  }
  switch (G) {
    case 2: launch_pdl(k_gemv_mxf4_rg<2, 1, true, PostK>, dim3(N / 32), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl,
                       xq, xs, M, W4, S4, N, K, group_rows, nullptr, oq, os, cfg.wn, cfg.wk, ef); break;
    case 3: launch_pdl(k_gemv_mxf4_rg<3, 1, true, PostK>, dim3(N / 32), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl,
                       xq, xs, M, W4, S4, N, K, group_rows, nullptr, oq, os, cfg.wn, cfg.wk, ef); break;
    case 4: launch_pdl(k_gemv_mxf4_rg<4, 1, true, PostK>, dim3(N / 32), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl,
                       xq, xs, M, W4, S4, N, K, group_rows, nullptr, oq, os, cfg.wn, cfg.wk, ef); break;
    default: die("gemv_mxf4_woa_rows: G=%d", G);
  }
}

void gemv_mxf4_woa_rows(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                        int group_rows, uint8_t* oq, uint8_t* os, GemvCfg cfg, cudaStream_t st) {
  if (M <= kMaxRows) { gemv_mxf4_woa(xq, xs, M, W4, S4, N, K, group_rows, oq, os, cfg, st); return; }
  const int rows_cta = cfg.wn * 16 * cfg.mt;
  if (M > 64 || cfg.mt != 1 || rows_cta != 32 || cfg.wn * cfg.wk > 16 || K % 64 || N % 32 || group_rows % 32)
    die("gemv_mxf4_woa_rows: M=%d N=%d K=%d gr=%d mt=%d wn=%d wk=%d", M, N, K, group_rows, cfg.mt, cfg.wn, cfg.wk);
  if (pdl_post_k()) gemv_mxf4_woa_rows_impl<true>(xq, xs, M, W4, S4, N, K, group_rows, oq, os, cfg, st);
  else gemv_mxf4_woa_rows_impl<false>(xq, xs, M, W4, S4, N, K, group_rows, oq, os, cfg, st);
}



namespace {

// Wave 5B: Blackwell 488-TFLOPS MXFP4 x MXFP4 prefill GEMM (BM=64, BN=128, 4 warps, 3 CTAs/SM, REG:140 STACK:0, L2-cached W4).
__global__ void __launch_bounds__(128, 3) k_gemm_mxf4_k64_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, __nv_bfloat16* __restrict__ yb) {
  constexpr int kStages = 2;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;
  uint8_t* sS0 = smem + kStages * 2048;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.x * 64;
  const int n0 = blockIdx.y * 128 + 32 * warp;
  const int mt = min(4, (M - m0 + 15) / 16);
  const int P = K / 64, KB = K / 32, ldx = K / 2;

  const uint8_t* w0row = W4 + ((size_t)(n0 / 16 + 0) * P * 32 + lane) * 16;
  const uint8_t* s0row = S4 + ((size_t)(n0 / 16 + 0) * P * 8 + g) * 4;
  const uint8_t* w1row = W4 + ((size_t)(n0 / 16 + 1) * P * 32 + lane) * 16;
  const uint8_t* s1row = S4 + ((size_t)(n0 / 16 + 1) * P * 8 + g) * 4;

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  auto load_a = [&](int buf, int p) {
    const int r = tid >> 1, blk = tid & 1;
    const int gr = m0 + r;
    const uint8_t* src = xq4 + (size_t)(gr < M ? gr : 0) * ldx + p * 32 + blk * 16;
    const uint32_t dst = sA_base + buf * 2048u + r * 32 + blk * 16;
    const int sz = gr < M ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
    asm volatile("cp.async.commit_group;\n");
    sS0[buf * 128 + tid] = (gr < M) ? __ldg(xs4 + (size_t)gr * KB + 2 * p + blk) : 127u;
  };

  uint4 wa0, wa1, wb0, wb1;
  uint32_t sa0, sa1, sb0, sb1;
  auto load_w = [&](int p, uint4& w0, uint32_t& s0, uint4& w1, uint32_t& s1) {
    w0 = __ldg(reinterpret_cast<const uint4*>(w0row + (size_t)p * 512));
    s0 = __ldg(reinterpret_cast<const uint32_t*>(s0row + (size_t)p * 32));
    w1 = __ldg(reinterpret_cast<const uint4*>(w1row + (size_t)p * 512));
    s1 = __ldg(reinterpret_cast<const uint32_t*>(s1row + (size_t)p * 32));
  };

  pdl_launch_dependents();
  pdl_wait();

  load_a(0, 0);
  load_w(0, wa0, sa0, wa1, sa1);
  for (int p = 0; p < P; ++p) {
    const int buf = p & 1;
    if (p + 1 < P) {
      load_a(buf ^ 1, p + 1);
      load_w(p + 1, wb0, sb0, wb1, sb1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const uint8_t* A = sA0 + buf * 2048;
    const uint8_t* S = sS0 + buf * 128;
    uint32_t af[4][4], sfa[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int r0 = mi * 16 + g, r1 = r0 + 8;
      af[mi][0] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 4 * t);
      af[mi][1] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 4 * t);
      af[mi][2] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 16 + 4 * t);
      af[mi][3] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 16 + 4 * t);
      const int ar = r0 + 8 * (lane & 1);
      sfa[mi] = (uint32_t)S[ar * 2 + 0] | ((uint32_t)S[ar * 2 + 1] << 8);
    }
    const uint32_t sf00 = sa0 & 0xFFFFu, sf01 = sa0 >> 16;
    const uint32_t sf10 = sa1 & 0xFFFFu, sf11 = sa1 >> 16;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi < mt) {
        mma_mxf4_k64(acc[mi][0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa0.x, wa0.y, sfa[mi], sf00);
        mma_mxf4_k64(acc[mi][1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa0.z, wa0.w, sfa[mi], sf01);
        mma_mxf4_k64(acc[mi][2], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa1.x, wa1.y, sfa[mi], sf10);
        mma_mxf4_k64(acc[mi][3], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa1.z, wa1.w, sfa[mi], sf11);
      }
    }
    wa0 = wb0; sa0 = sb0; wa1 = wb1; sa1 = sb1;
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int r0 = m0 + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = n0 + 8 * j + 2 * t;
      if (r0 < M)
        *reinterpret_cast<__nv_bfloat162*>(yb + (size_t)r0 * N + c0) =
            __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);
      if (r1 < M)
        *reinterpret_cast<__nv_bfloat162*>(yb + (size_t)r1 * N + c0) =
            __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);
    }
  }
}

}  // namespace

__device__ __forceinline__ void epi_quant_fp4_64x64(__nv_bfloat16* sC, int tid, int lane, int m0, int M, int n_cta,
                                                    int N, uint8_t* oq4, uint8_t* os4) {
  constexpr int LDC = 72;  // 64 + 8 bf16 = 144 B (16B aligned, bank-conflict free)
  const int sub = lane & 3;
#pragma unroll
  for (int u0 = 0; u0 < 128; u0 += 32) {
    const int u = u0 + (tid >> 2), r = u >> 1, jb = u & 1, row = m0 + r, c = 32 * jb + 8 * sub;
    const uint4 pk = *reinterpret_cast<const uint4*>(&sC[r * LDC + c]);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.w));
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t ex = act_scale_byte_fp4(amax);
    const float inv = __uint_as_float((254u - ex) << 23);
    const uint32_t b0 = e2m1x2_pack(f0.x * inv, f0.y * inv);
    const uint32_t b1 = e2m1x2_pack(f1.x * inv, f1.y * inv);
    const uint32_t b2 = e2m1x2_pack(f2.x * inv, f2.y * inv);
    const uint32_t b3 = e2m1x2_pack(f3.x * inv, f3.y * inv);
    if (row < M) {
      *reinterpret_cast<uint32_t*>(oq4 + (size_t)row * (N / 2) + (n_cta / 2) + 16 * jb + 4 * sub) =
          b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      if (sub == 0) os4[(size_t)row * (N / 32) + (n_cta / 32) + jb] = (uint8_t)ex;
    }
  }
}

// Wave 6A: 488-TFLOPS MXFP4 block-diagonal wo_a (BM=64, BN=64, 4 warps, 4 CTAs/SM) -> MXFP4 oq4/os4.
__global__ void __launch_bounds__(128, 4) k_gemm_mxf4_woa_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, int group_rows, uint8_t* __restrict__ oq4, uint8_t* __restrict__ os4) {
  constexpr int kStages = 2, LDC = 72;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;
  uint8_t* sS0 = smem + kStages * 2048;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.x * 64;
  const int n_cta = blockIdx.y * 64;
  const int n0 = n_cta + 16 * warp;
  const int grp = n_cta / group_rows;
  const int ngrp = N / group_rows;
  const int mt = min(4, (M - m0 + 15) / 16);
  const int P = K / 64, ldx = ngrp * (K / 2), lds = ngrp * (K / 32);
  const uint8_t* xq_g = xq4 + (size_t)grp * (K / 2);
  const uint8_t* xs_g = xs4 + (size_t)grp * (K / 32);

  const uint8_t* wrow = W4 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
  const uint8_t* srow = S4 + ((size_t)(n0 / 16) * P * 8 + g) * 4;

  float acc[4][2][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  auto load_a = [&](int buf, int p) {
    const int r = tid >> 1, blk = tid & 1;
    const int gr = m0 + r;
    const uint8_t* src = xq_g + (size_t)(gr < M ? gr : 0) * ldx + p * 32 + blk * 16;
    const uint32_t dst = sA_base + buf * 2048u + r * 32 + blk * 16;
    const int sz = gr < M ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
    asm volatile("cp.async.commit_group;\n");
    sS0[buf * 128 + tid] = (gr < M) ? __ldg(xs_g + (size_t)gr * lds + 2 * p + blk) : 127u;
  };

  uint4 wa, wb;
  uint32_t sa, sb;
  auto load_w = [&](int p, uint4& w, uint32_t& s) {
    w = __ldg(reinterpret_cast<const uint4*>(wrow + (size_t)p * 512));
    s = __ldg(reinterpret_cast<const uint32_t*>(srow + (size_t)p * 32));
  };

  pdl_launch_dependents();
  pdl_wait();

  load_a(0, 0);
  load_w(0, wa, sa);
  for (int p = 0; p < P; ++p) {
    const int buf = p & 1;
    if (p + 1 < P) {
      load_a(buf ^ 1, p + 1);
      load_w(p + 1, wb, sb);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const uint8_t* A = sA0 + buf * 2048;
    const uint8_t* S = sS0 + buf * 128;
    uint32_t af[4][4], sfa[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int r0 = mi * 16 + g, r1 = r0 + 8;
      af[mi][0] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 4 * t);
      af[mi][1] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 4 * t);
      af[mi][2] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 16 + 4 * t);
      af[mi][3] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 16 + 4 * t);
      const int ar = r0 + 8 * (lane & 1);
      sfa[mi] = (uint32_t)S[ar * 2 + 0] | ((uint32_t)S[ar * 2 + 1] << 8);
    }
    const uint32_t sf0 = sa & 0xFFFFu, sf1 = sa >> 16;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi < mt) {
        mma_mxf4_k64(acc[mi][0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa.x, wa.y, sfa[mi], sf0);
        mma_mxf4_k64(acc[mi][1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa.z, wa.w, sfa[mi], sf1);
      }
    }
    wa = wb; sa = sb;
    __syncthreads();
  }

  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = 16 * warp + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);
    }
  }
  __syncthreads();
  epi_quant_fp4_64x64(sC, tid, lane, m0, M, n_cta, N, oq4, os4);
}

// Wave 6A: 488-TFLOPS MXFP4 fused SwiGLU (BM=64, BN=64, 4 warps, 3 CTAs/SM) -> MXFP4 hq4/hs4.
__global__ void __launch_bounds__(128, 3) k_gemm_mxf4_swiglu_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
    const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
    int N, int K, uint8_t* __restrict__ hq4, uint8_t* __restrict__ hs4) {
  constexpr int kStages = 2, LDC = 72;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;
  uint8_t* sS0 = smem + kStages * 2048;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.x * 64;
  const int n_cta = blockIdx.y * 64;
  const int n0 = n_cta + 16 * warp;
  const int mt = min(4, (M - m0 + 15) / 16);
  const int P = K / 64, KB = K / 32, ldx = K / 2;

  const uint8_t* w1row = W1 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
  const uint8_t* s1row = S1 + ((size_t)(n0 / 16) * P * 8 + g) * 4;
  const uint8_t* w3row = W3 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
  const uint8_t* s3row = S3 + ((size_t)(n0 / 16) * P * 8 + g) * 4;

  float a1[4][2][4], a3[4][2][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      a1[mi][j][0] = a1[mi][j][1] = a1[mi][j][2] = a1[mi][j][3] = 0.f;
      a3[mi][j][0] = a3[mi][j][1] = a3[mi][j][2] = a3[mi][j][3] = 0.f;
    }

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  auto load_a = [&](int buf, int p) {
    const int r = tid >> 1, blk = tid & 1;
    const int gr = m0 + r;
    const uint8_t* src = xq4 + (size_t)(gr < M ? gr : 0) * ldx + p * 32 + blk * 16;
    const uint32_t dst = sA_base + buf * 2048u + r * 32 + blk * 16;
    const int sz = gr < M ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
    asm volatile("cp.async.commit_group;\n");
    sS0[buf * 128 + tid] = (gr < M) ? __ldg(xs4 + (size_t)gr * KB + 2 * p + blk) : 127u;
  };

  uint4 w1a, w3a, w1b, w3b;
  uint32_t s1a, s3a, s1b, s3b;
  auto load_w = [&](int p, uint4& w1, uint32_t& s1, uint4& w3, uint32_t& s3) {
    w1 = __ldg(reinterpret_cast<const uint4*>(w1row + (size_t)p * 512));
    s1 = __ldg(reinterpret_cast<const uint32_t*>(s1row + (size_t)p * 32));
    w3 = __ldg(reinterpret_cast<const uint4*>(w3row + (size_t)p * 512));
    s3 = __ldg(reinterpret_cast<const uint32_t*>(s3row + (size_t)p * 32));
  };

  pdl_launch_dependents();
  pdl_wait();

  load_a(0, 0);
  load_w(0, w1a, s1a, w3a, s3a);
  for (int p = 0; p < P; ++p) {
    const int buf = p & 1;
    if (p + 1 < P) {
      load_a(buf ^ 1, p + 1);
      load_w(p + 1, w1b, s1b, w3b, s3b);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const uint8_t* A = sA0 + buf * 2048;
    const uint8_t* S = sS0 + buf * 128;
    uint32_t af[4][4], sfa[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int r0 = mi * 16 + g, r1 = r0 + 8;
      af[mi][0] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 4 * t);
      af[mi][1] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 4 * t);
      af[mi][2] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 16 + 4 * t);
      af[mi][3] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 16 + 4 * t);
      const int ar = r0 + 8 * (lane & 1);
      sfa[mi] = (uint32_t)S[ar * 2 + 0] | ((uint32_t)S[ar * 2 + 1] << 8);
    }
    const uint32_t sf10 = s1a & 0xFFFFu, sf11 = s1a >> 16;
    const uint32_t sf30 = s3a & 0xFFFFu, sf31 = s3a >> 16;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi < mt) {
        mma_mxf4_k64(a1[mi][0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w1a.x, w1a.y, sfa[mi], sf10);
        mma_mxf4_k64(a1[mi][1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w1a.z, w1a.w, sfa[mi], sf11);
        mma_mxf4_k64(a3[mi][0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w3a.x, w3a.y, sfa[mi], sf30);
        mma_mxf4_k64(a3[mi][1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w3a.z, w3a.w, sfa[mi], sf31);
      }
    }
    w1a = w1b; s1a = s1b; w3a = w3b; s3a = s3b;
    __syncthreads();
  }

  auto swiglu = [](float gt, float up) { up = fminf(fmaxf(up, -10.f), 10.f); gt = fminf(gt, 10.f); return gt / (1.f + __expf(-gt)) * up; };
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = 16 * warp + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) =
          __floats2bfloat162_rn(swiglu(a1[mi][j][0], a3[mi][j][0]), swiglu(a1[mi][j][1], a3[mi][j][1]));
      *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) =
          __floats2bfloat162_rn(swiglu(a1[mi][j][2], a3[mi][j][2]), swiglu(a1[mi][j][3], a3[mi][j][3]));
    }
  }
  __syncthreads();
  epi_quant_fp4_64x64(sC, tid, lane, m0, M, n_cta, N, hq4, hs4);
}

// Wave 11C: Blackwell 488-TFLOPS MXFP4 x MXFP4 FP32-output GEMM (BM=64, BN=64, 4 warps, 4 CTAs/SM, N%64==0)
// for 100%-output-lossless DSpark batch vocab head (N=32320, K=5120, 82.7 MB vs 165.4 MB FP8).
__global__ void __launch_bounds__(128, 4) k_gemm_mxf4_k64_f32_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, float* __restrict__ yf) {
  constexpr int kStages = 2;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;
  uint8_t* sS0 = smem + kStages * 2048;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.x * 64;
  const int n0 = blockIdx.y * 64 + 16 * warp;
  const int mt = min(4, (M - m0 + 15) / 16);
  const int P = K / 64, KB = K / 32, ldx = K / 2;

  const uint8_t* wrow = W4 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
  const uint8_t* srow = S4 + ((size_t)(n0 / 16) * P * 8 + g) * 4;

  float acc[4][2][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  auto load_a = [&](int buf, int p) {
    const int r = tid >> 1, blk = tid & 1;
    const int gr = m0 + r;
    const uint8_t* src = xq4 + (size_t)(gr < M ? gr : 0) * ldx + p * 32 + blk * 16;
    const uint32_t dst = sA_base + buf * 2048u + r * 32 + blk * 16;
    const int sz = gr < M ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
    asm volatile("cp.async.commit_group;\n");
    sS0[buf * 128 + tid] = (gr < M) ? __ldg(xs4 + (size_t)gr * KB + 2 * p + blk) : 127u;
  };

  uint4 wa, wb;
  uint32_t sa, sb;
  auto load_w = [&](int p, uint4& w, uint32_t& s) {
    w = __ldg(reinterpret_cast<const uint4*>(wrow + (size_t)p * 512));
    s = __ldg(reinterpret_cast<const uint32_t*>(srow + (size_t)p * 32));
  };

  pdl_launch_dependents();
  pdl_wait();

  load_a(0, 0);
  load_w(0, wa, sa);
  for (int p = 0; p < P; ++p) {
    const int buf = p & 1;
    if (p + 1 < P) {
      load_a(buf ^ 1, p + 1);
      load_w(p + 1, wb, sb);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const uint8_t* A = sA0 + buf * 2048;
    const uint8_t* S = sS0 + buf * 128;
    uint32_t af[4][4], sfa[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int r0 = mi * 16 + g, r1 = r0 + 8;
      af[mi][0] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 4 * t);
      af[mi][1] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 4 * t);
      af[mi][2] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 16 + 4 * t);
      af[mi][3] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 16 + 4 * t);
      const int ar = r0 + 8 * (lane & 1);
      sfa[mi] = (uint32_t)S[ar * 2 + 0] | ((uint32_t)S[ar * 2 + 1] << 8);
    }
    const uint32_t sf0 = sa & 0xFFFFu, sf1 = sa >> 16;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi < mt) {
        mma_mxf4_k64(acc[mi][0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa.x, wa.y, sfa[mi], sf0);
        mma_mxf4_k64(acc[mi][1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa.z, wa.w, sfa[mi], sf1);
      }
    }
    wa = wb; sa = sb;
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int r0 = m0 + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = n0 + 8 * j + 2 * t;
      if (r0 < M)
        *reinterpret_cast<float2*>(yf + (size_t)r0 * N + c0) = make_float2(acc[mi][j][0], acc[mi][j][1]);
      if (r1 < M)
        *reinterpret_cast<float2*>(yf + (size_t)r1 * N + c0) = make_float2(acc[mi][j][2], acc[mi][j][3]);
    }
  }
}

// Wave 11D: 256-thread coalesced MXFP4 epilogue for 64 rows x BN cols (BN = 64 or 128) in sC[64][BN+8].
template <int BN>
__device__ __forceinline__ void epi_quant_fp4_64xN_256(const __nv_bfloat16* sC, int tid, int m0_half, int M,
                                                       int n_cta, int N, uint8_t* oq4, uint8_t* os4) {
  constexpr int LDC = BN + 8;
  constexpr int NBLK = BN / 32;  // 2 or 4 blocks of 32 per row
  const int r = tid >> 2, sub = tid & 3;  // 64 quads = 1 quad per row!
  const int row = m0_half + r;
#pragma unroll
  for (int jb = 0; jb < NBLK; ++jb) {
    const int c = 32 * jb + 8 * sub;
    const uint4 pk = *reinterpret_cast<const uint4*>(&sC[r * LDC + c]);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.w));
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t ex = act_scale_byte_fp4(amax);
    const float inv = __uint_as_float((254u - ex) << 23);
    const uint32_t b0 = e2m1x2_pack(f0.x * inv, f0.y * inv);
    const uint32_t b1 = e2m1x2_pack(f1.x * inv, f1.y * inv);
    const uint32_t b2 = e2m1x2_pack(f2.x * inv, f2.y * inv);
    const uint32_t b3 = e2m1x2_pack(f3.x * inv, f3.y * inv);
    if (row < M) {
      *reinterpret_cast<uint32_t*>(oq4 + (size_t)row * (N / 2) + (n_cta / 2) + 16 * jb + 4 * sub) =
          b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      if (sub == 0) os4[(size_t)row * (N / 32) + (n_cta / 32) + jb] = (uint8_t)ex;
    }
  }
}

// Wave 13 V2b: 2-stage BK=128 SMEM A+B (34816 B -> 2 CTAs/SM) + LDSM.16.M88.4 + async sSA/sSB + L2 4-N swizzle + 1-sync epilogue.
// Cuts W4 L2 traffic 2x (shared across both M-warps in SMEM), removes all K-loop WARPSYNC/BRA/PLOP3, 100% bit-exact.
__device__ __forceinline__ void ldmatrix_x4_mxf4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                 uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__global__ void __launch_bounds__(256, 2) k_gemm_mxf4_k128_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, __nv_bfloat16* __restrict__ yb) {
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;              // 2 * 8192 = 16384 B
  uint8_t* sB0 = smem + 16384;      // 2 * 8192 = 16384 B
  uint8_t* sSA = smem + 32768;      // 2 * 512  = 1024 B
  uint8_t* sSB = smem + 33792;      // 2 * 512  = 1024 B  -> 34816 B (2 CTAs/SM)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int kGroupN = 4;
  const int n_tiles = gridDim.y, m_tiles = gridDim.x;
  const int flat = blockIdx.y * m_tiles + blockIdx.x;
  const int grp_sz = kGroupN * m_tiles;
  const int grp_id = flat / grp_sz;
  const int grp_n0 = grp_id * kGroupN;
  const int gn = min(kGroupN, n_tiles - grp_n0);
  const int rem = flat - grp_id * grp_sz;
  const int bm = rem / gn;
  const int bn = grp_n0 + (rem % gn);

  const int m0 = bm * 128;
  const int n_cta = bn * 128;
  const int P = K / 64, P2 = K / 128, KB = K / 32, ldx = K / 2;

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB0));
  const uint32_t sSA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSA));
  const uint32_t sSB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSB));

  const int r0_c = tid >> 2, c16_0 = tid & 3;
  const int r1_c = (tid + 256) >> 2, c16_1 = (tid + 256) & 3;
  const int gr0 = m0 + r0_c, gr1 = m0 + r1_c;
  const int sz0 = gr0 < M ? 16 : 0, sz1 = gr1 < M ? 16 : 0;
  const uint8_t* src0 = xq4 + (size_t)(gr0 < M ? gr0 : 0) * ldx + c16_0 * 16;
  const uint8_t* src1 = xq4 + (size_t)(gr1 < M ? gr1 : 0) * ldx + c16_1 * 16;
  const uint32_t dst0_off = (uint32_t)(r0_c * 64 + 16 * (c16_0 ^ (r0_c & 3)));
  const uint32_t dst1_off = (uint32_t)(r1_c * 64 + 16 * (c16_1 ^ (r1_c & 3)));
  const int gr_s = m0 + tid;
  const int sz_s = (tid < 128 && gr_s < M) ? 4 : 0;
  const uint8_t* xs_p = xs4 + (size_t)(sz_s ? gr_s : 0) * KB;

  const int b_tile = n_cta / 16 + warp;
  const uint8_t* wp = W4 + ((size_t)b_tile * P * 32 + lane) * 16;
  const uint8_t* sp = S4 + ((size_t)b_tile * P * 8 + g) * 4;
  const uint32_t sb_u0_off = (uint32_t)((warp * 32 + lane) * 16);
  const uint32_t sb_u1_off = sb_u0_off + 4096u;
  const uint32_t ssb_u0_off = (uint32_t)((warp * 8 + g) * 4);
  const uint32_t ssb_u1_off = ssb_u0_off + 256u;

  auto load_ab = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint32_t bB = sB_base + (uint32_t)buf * 8192u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst0_off), "l"(src0), "r"(sz0));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst1_off), "l"(src1), "r"(sz1));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u0_off), "l"(wp));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u1_off), "l"(wp + 512));
    if (tid < 128)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sSA_base + (uint32_t)buf * 512u + (uint32_t)(tid * 4)), "l"(xs_p), "r"(sz_s));
    if (t == 0) {
      const uint32_t bSB = sSB_base + (uint32_t)buf * 512u;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u0_off), "l"(sp));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u1_off), "l"(sp + 32));
    }
    asm volatile("cp.async.commit_group;\n");
    src0 += 64; src1 += 64; xs_p += 4;
    wp += 1024; sp += 64;
  };

  const int lm_r = wm * 64 + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const uint32_t lm_u0_off = (uint32_t)(lm_r * 64 + 16 * ((0 + lm_c) ^ (lm_r & 3)));
  const uint32_t lm_u1_off = (uint32_t)(lm_r * 64 + 16 * ((2 + lm_c) ^ (lm_r & 3)));
  const int sc_r0 = wm * 64 + g + 8 * (lane & 1);
  const int b0_rd_off = ((2 * wn + 0) * 32 + lane) * 16;
  const int b1_rd_off = ((2 * wn + 1) * 32 + lane) * 16;
  const int sb0_rd_off = ((2 * wn + 0) * 8 + g) * 4;
  const int sb1_rd_off = ((2 * wn + 1) * 8 + g) * 4;

  auto compute_buf = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint8_t* B = sB0 + buf * 8192;
    const uint8_t* SA = sSA + buf * 512;
    const uint8_t* SB = sSB + buf * 512;
    uint32_t sc4[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      sc4[mi] = *reinterpret_cast<const uint32_t*>(SA + (sc_r0 + mi * 16) * 4);

#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint4 w0 = *reinterpret_cast<const uint4*>(B + u * 4096 + b0_rd_off);
      const uint4 w1 = *reinterpret_cast<const uint4*>(B + u * 4096 + b1_rd_off);
      const uint32_t s0 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb0_rd_off);
      const uint32_t s1 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb1_rd_off);
      const uint32_t sf00 = s0 & 0xFFFFu, sf01 = s0 >> 16;
      const uint32_t sf10 = s1 & 0xFFFFu, sf11 = s1 >> 16;
      const uint32_t base_a = bA + (u == 0 ? lm_u0_off : lm_u1_off);
      uint32_t af[2][4];
      ldmatrix_x4_mxf4(af[0][0], af[0][1], af[0][2], af[0][3], base_a);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3)
          ldmatrix_x4_mxf4(af[(mi + 1) & 1][0], af[(mi + 1) & 1][1], af[(mi + 1) & 1][2], af[(mi + 1) & 1][3],
                           base_a + (uint32_t)((mi + 1) * 1024));
        const int cur = mi & 1;
        const uint32_t sfa = (u == 0) ? (sc4[mi] & 0xFFFFu) : (sc4[mi] >> 16);
        mma_mxf4_k64(acc[mi][0], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.x, w0.y, sfa, sf00);
        mma_mxf4_k64(acc[mi][1], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.z, w0.w, sfa, sf01);
        mma_mxf4_k64(acc[mi][2], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.x, w1.y, sfa, sf10);
        mma_mxf4_k64(acc[mi][3], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.z, w1.w, sfa, sf11);
      }
    }
  };

  pdl_launch_dependents();
  pdl_wait();

  load_ab(0);
  for (int p2 = 0; p2 < P2 - 1; ++p2) {
    const int cur = p2 & 1;
    load_ab(cur ^ 1);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    compute_buf(cur);
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();
  compute_buf((P2 - 1) & 1);

  constexpr int LDC = 136;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
  __syncthreads();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = 64 * wm + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = 32 * wn + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int idx = tid + 256 * it, r = idx >> 4, c8 = idx & 15;
    if (m0 + r < M)
      *reinterpret_cast<uint4*>(yb + (size_t)(m0 + r) * N + n_cta + 8 * c8) =
          *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
  }
}


// WAVE36A (DSGB10_DRAFT_HEAD4_K128=1): 128x128x128 2-stage Blackwell Tensor-Core MXFP4 FP32-output GEMM
// (34816 B SMEM, 2 CTAs/SM, REG<=128 STACK:0, 0-ULP bit-exact with k_gemm_mxf4_k64_f32_p).
// Tail-N guarded for N % 64 == 0 (e.g. DSpark vocab head N=32320, K=5120 -> 2x fewer W4 reads for M=65..128).
__global__ void __launch_bounds__(256, 2) k_gemm_mxf4_k128_f32_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, float* __restrict__ yf) {
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;              // 2 * 8192 = 16384 B
  uint8_t* sB0 = smem + 16384;      // 2 * 8192 = 16384 B
  uint8_t* sSA = smem + 32768;      // 2 * 512  = 1024 B
  uint8_t* sSB = smem + 33792;      // 2 * 512  = 1024 B  -> 34816 B (2 CTAs/SM)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int kGroupN = 4;
  const int n_tiles = gridDim.y, m_tiles = gridDim.x;
  const int flat = blockIdx.y * m_tiles + blockIdx.x;
  const int grp_sz = kGroupN * m_tiles;
  const int grp_id = flat / grp_sz;
  const int grp_n0 = grp_id * kGroupN;
  const int gn = min(kGroupN, n_tiles - grp_n0);
  const int rem = flat - grp_id * grp_sz;
  const int bm = rem / gn;
  const int bn = grp_n0 + (rem % gn);

  const int m0 = bm * 128;
  const int n_cta = bn * 128;
  const int P = K / 64, P2 = K / 128, KB = K / 32, ldx = K / 2;

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB0));
  const uint32_t sSA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSA));
  const uint32_t sSB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSB));

  const int r0_c = tid >> 2, c16_0 = tid & 3;
  const int r1_c = (tid + 256) >> 2, c16_1 = (tid + 256) & 3;
  const int gr0 = m0 + r0_c, gr1 = m0 + r1_c;
  const int sz0 = gr0 < M ? 16 : 0, sz1 = gr1 < M ? 16 : 0;
  const uint8_t* src0 = xq4 + (size_t)(gr0 < M ? gr0 : 0) * ldx + c16_0 * 16;
  const uint8_t* src1 = xq4 + (size_t)(gr1 < M ? gr1 : 0) * ldx + c16_1 * 16;
  const uint32_t dst0_off = (uint32_t)(r0_c * 64 + 16 * (c16_0 ^ (r0_c & 3)));
  const uint32_t dst1_off = (uint32_t)(r1_c * 64 + 16 * (c16_1 ^ (r1_c & 3)));
  const int gr_s = m0 + tid;
  const int sz_s = (tid < 128 && gr_s < M) ? 4 : 0;
  const uint8_t* xs_p = xs4 + (size_t)(sz_s ? gr_s : 0) * KB;

  const int n_tiles_16 = N / 16;
  const int b_tile = n_cta / 16 + warp;
  const bool b_ok = b_tile < n_tiles_16;
  const int sz_b = b_ok ? 16 : 0;
  const int sz_sb = b_ok ? 4 : 0;
  const uint8_t* wp = W4 + ((size_t)(b_ok ? b_tile : 0) * P * 32 + lane) * 16;
  const uint8_t* sp = S4 + ((size_t)(b_ok ? b_tile : 0) * P * 8 + g) * 4;
  const uint32_t sb_u0_off = (uint32_t)((warp * 32 + lane) * 16);
  const uint32_t sb_u1_off = sb_u0_off + 4096u;
  const uint32_t ssb_u0_off = (uint32_t)((warp * 8 + g) * 4);
  const uint32_t ssb_u1_off = ssb_u0_off + 256u;

  auto load_ab = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint32_t bB = sB_base + (uint32_t)buf * 8192u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst0_off), "l"(src0), "r"(sz0));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst1_off), "l"(src1), "r"(sz1));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bB + sb_u0_off), "l"(wp), "r"(sz_b));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bB + sb_u1_off), "l"(wp + 512), "r"(sz_b));
    if (tid < 128)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sSA_base + (uint32_t)buf * 512u + (uint32_t)(tid * 4)), "l"(xs_p), "r"(sz_s));
    if (t == 0) {
      const uint32_t bSB = sSB_base + (uint32_t)buf * 512u;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(bSB + ssb_u0_off), "l"(sp), "r"(sz_sb));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(bSB + ssb_u1_off), "l"(sp + 32), "r"(sz_sb));
    }
    asm volatile("cp.async.commit_group;\n");
    src0 += 64; src1 += 64; xs_p += 4;
    wp += 1024; sp += 64;
  };

  const int lm_r = wm * 64 + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const uint32_t lm_u0_off = (uint32_t)(lm_r * 64 + 16 * ((0 + lm_c) ^ (lm_r & 3)));
  const uint32_t lm_u1_off = (uint32_t)(lm_r * 64 + 16 * ((2 + lm_c) ^ (lm_r & 3)));
  const int sc_r0 = wm * 64 + g + 8 * (lane & 1);
  const int b0_rd_off = ((2 * wn + 0) * 32 + lane) * 16;
  const int b1_rd_off = ((2 * wn + 1) * 32 + lane) * 16;
  const int sb0_rd_off = ((2 * wn + 0) * 8 + g) * 4;
  const int sb1_rd_off = ((2 * wn + 1) * 8 + g) * 4;

  auto compute_buf = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint8_t* B = sB0 + buf * 8192;
    const uint8_t* SA = sSA + buf * 512;
    const uint8_t* SB = sSB + buf * 512;
    uint32_t sc4[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      sc4[mi] = *reinterpret_cast<const uint32_t*>(SA + (sc_r0 + mi * 16) * 4);

#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint4 w0 = *reinterpret_cast<const uint4*>(B + u * 4096 + b0_rd_off);
      const uint4 w1 = *reinterpret_cast<const uint4*>(B + u * 4096 + b1_rd_off);
      const uint32_t s0 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb0_rd_off);
      const uint32_t s1 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb1_rd_off);
      const uint32_t sf00 = s0 & 0xFFFFu, sf01 = s0 >> 16;
      const uint32_t sf10 = s1 & 0xFFFFu, sf11 = s1 >> 16;
      const uint32_t base_a = bA + (u == 0 ? lm_u0_off : lm_u1_off);
      uint32_t af[2][4];
      ldmatrix_x4_mxf4(af[0][0], af[0][1], af[0][2], af[0][3], base_a);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3)
          ldmatrix_x4_mxf4(af[(mi + 1) & 1][0], af[(mi + 1) & 1][1], af[(mi + 1) & 1][2], af[(mi + 1) & 1][3],
                           base_a + (uint32_t)((mi + 1) * 1024));
        const int cur = mi & 1;
        const uint32_t sfa = (u == 0) ? (sc4[mi] & 0xFFFFu) : (sc4[mi] >> 16);
        mma_mxf4_k64(acc[mi][0], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.x, w0.y, sfa, sf00);
        mma_mxf4_k64(acc[mi][1], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.z, w0.w, sfa, sf01);
        mma_mxf4_k64(acc[mi][2], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.x, w1.y, sfa, sf10);
        mma_mxf4_k64(acc[mi][3], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.z, w1.w, sfa, sf11);
      }
    }
  };

  pdl_launch_dependents();
  pdl_wait();

  load_ab(0);
  for (int p2 = 0; p2 < P2 - 1; ++p2) {
    const int cur = p2 & 1;
    load_ab(cur ^ 1);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    compute_buf(cur);
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();
  compute_buf((P2 - 1) & 1);

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m0 + 64 * wm + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = n_cta + 32 * wn + 8 * j + 2 * t;
      if (c0 < N) {
        if (r0 < M)
          *reinterpret_cast<float2*>(yf + (size_t)r0 * N + c0) = make_float2(acc[mi][j][0], acc[mi][j][1]);
        if (r1 < M)
          *reinterpret_cast<float2*>(yf + (size_t)r1 * N + c0) = make_float2(acc[mi][j][2], acc[mi][j][3]);
      }
    }
  }
}

// Wave 2C (DSGB10_PF_WQB_FUSE_ROPE_FP8=1): 2-stage BK=128 MXFP4 wq_b GEMM with fused RoPE + exact
// MXFP8 (+ optional NVFP4) Q epilogue writing 13,056 B/head-group (52,224 B/row = -20.3% vs BF16).
// Bit-identical (0-ULP) to BF16 wq_b + attn_p32_nvf4_kernel's load_q_fp8_collab / load_q_nvf4_collab.
template <bool kWriteFp4>
__global__ void __launch_bounds__(256, 2) k_gemm_mxf4_k128_qpack_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, const int* __restrict__ pos, const float2* __restrict__ table,
    uint8_t* __restrict__ qpack) {
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;              // 2 * 8192 = 16384 B
  uint8_t* sB0 = smem + 16384;      // 2 * 8192 = 16384 B
  uint8_t* sSA = smem + 32768;      // 2 * 512  = 1024 B
  uint8_t* sSB = smem + 33792;      // 2 * 512  = 1024 B  -> 34816 B (2 CTAs/SM)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int kGroupN = 4;
  const int n_tiles = gridDim.y, m_tiles = gridDim.x;
  const int flat = blockIdx.y * m_tiles + blockIdx.x;
  const int grp_sz = kGroupN * m_tiles;
  const int grp_id = flat / grp_sz;
  const int grp_n0 = grp_id * kGroupN;
  const int gn = min(kGroupN, n_tiles - grp_n0);
  const int rem = flat - grp_id * grp_sz;
  const int bm = rem / gn;
  const int bn = grp_n0 + (rem % gn);

  const int m0 = bm * 128;
  const int n_cta = bn * 128;
  const int P = K / 64, P2 = K / 128, KB = K / 32, ldx = K / 2;

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB0));
  const uint32_t sSA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSA));
  const uint32_t sSB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSB));

  const int r0_c = tid >> 2, c16_0 = tid & 3;
  const int r1_c = (tid + 256) >> 2, c16_1 = (tid + 256) & 3;
  const int gr0 = m0 + r0_c, gr1 = m0 + r1_c;
  const int sz0 = gr0 < M ? 16 : 0, sz1 = gr1 < M ? 16 : 0;
  const uint8_t* src0 = xq4 + (size_t)(gr0 < M ? gr0 : 0) * ldx + c16_0 * 16;
  const uint8_t* src1 = xq4 + (size_t)(gr1 < M ? gr1 : 0) * ldx + c16_1 * 16;
  const uint32_t dst0_off = (uint32_t)(r0_c * 64 + 16 * (c16_0 ^ (r0_c & 3)));
  const uint32_t dst1_off = (uint32_t)(r1_c * 64 + 16 * (c16_1 ^ (r1_c & 3)));
  const int gr_s = m0 + tid;
  const int sz_s = (tid < 128 && gr_s < M) ? 4 : 0;
  const uint8_t* xs_p = xs4 + (size_t)(sz_s ? gr_s : 0) * KB;

  const int b_tile = n_cta / 16 + warp;
  const uint8_t* wp = W4 + ((size_t)b_tile * P * 32 + lane) * 16;
  const uint8_t* sp = S4 + ((size_t)b_tile * P * 8 + g) * 4;
  const uint32_t sb_u0_off = (uint32_t)((warp * 32 + lane) * 16);
  const uint32_t sb_u1_off = sb_u0_off + 4096u;
  const uint32_t ssb_u0_off = (uint32_t)((warp * 8 + g) * 4);
  const uint32_t ssb_u1_off = ssb_u0_off + 256u;

  auto load_ab = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint32_t bB = sB_base + (uint32_t)buf * 8192u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst0_off), "l"(src0), "r"(sz0));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst1_off), "l"(src1), "r"(sz1));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u0_off), "l"(wp));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u1_off), "l"(wp + 512));
    if (tid < 128)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sSA_base + (uint32_t)buf * 512u + (uint32_t)(tid * 4)), "l"(xs_p), "r"(sz_s));
    if (t == 0) {
      const uint32_t bSB = sSB_base + (uint32_t)buf * 512u;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u0_off), "l"(sp));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u1_off), "l"(sp + 32));
    }
    asm volatile("cp.async.commit_group;\n");
    src0 += 64; src1 += 64; xs_p += 4;
    wp += 1024; sp += 64;
  };

  const int lm_r = wm * 64 + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const uint32_t lm_u0_off = (uint32_t)(lm_r * 64 + 16 * ((0 + lm_c) ^ (lm_r & 3)));
  const uint32_t lm_u1_off = (uint32_t)(lm_r * 64 + 16 * ((2 + lm_c) ^ (lm_r & 3)));
  const int sc_r0 = wm * 64 + g + 8 * (lane & 1);
  const int b0_rd_off = ((2 * wn + 0) * 32 + lane) * 16;
  const int b1_rd_off = ((2 * wn + 1) * 32 + lane) * 16;
  const int sb0_rd_off = ((2 * wn + 0) * 8 + g) * 4;
  const int sb1_rd_off = ((2 * wn + 1) * 8 + g) * 4;

  auto compute_buf = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint8_t* B = sB0 + buf * 8192;
    const uint8_t* SA = sSA + buf * 512;
    const uint8_t* SB = sSB + buf * 512;
    uint32_t sc4[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      sc4[mi] = *reinterpret_cast<const uint32_t*>(SA + (sc_r0 + mi * 16) * 4);

#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint4 w0 = *reinterpret_cast<const uint4*>(B + u * 4096 + b0_rd_off);
      const uint4 w1 = *reinterpret_cast<const uint4*>(B + u * 4096 + b1_rd_off);
      const uint32_t s0 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb0_rd_off);
      const uint32_t s1 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb1_rd_off);
      const uint32_t sf00 = s0 & 0xFFFFu, sf01 = s0 >> 16;
      const uint32_t sf10 = s1 & 0xFFFFu, sf11 = s1 >> 16;
      const uint32_t base_a = bA + (u == 0 ? lm_u0_off : lm_u1_off);
      uint32_t af[2][4];
      ldmatrix_x4_mxf4(af[0][0], af[0][1], af[0][2], af[0][3], base_a);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3)
          ldmatrix_x4_mxf4(af[(mi + 1) & 1][0], af[(mi + 1) & 1][1], af[(mi + 1) & 1][2], af[(mi + 1) & 1][3],
                           base_a + (uint32_t)((mi + 1) * 1024));
        const int cur = mi & 1;
        const uint32_t sfa = (u == 0) ? (sc4[mi] & 0xFFFFu) : (sc4[mi] >> 16);
        mma_mxf4_k64(acc[mi][0], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.x, w0.y, sfa, sf00);
        mma_mxf4_k64(acc[mi][1], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.z, w0.w, sfa, sf01);
        mma_mxf4_k64(acc[mi][2], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.x, w1.y, sfa, sf10);
        mma_mxf4_k64(acc[mi][3], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.z, w1.w, sfa, sf11);
      }
    }
  };

  pdl_launch_dependents();
  pdl_wait();

  load_ab(0);
  for (int p2 = 0; p2 < P2 - 1; ++p2) {
    const int cur = p2 & 1;
    load_ab(cur ^ 1);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    compute_buf(cur);
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();
  compute_buf((P2 - 1) & 1);

  constexpr int LDC = 136;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
  __syncthreads();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = 64 * wm + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = 32 * wn + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);
    }
  }
  __syncthreads();

  // Fused RoPE (dims 448..511 in d_tile==384) + exact MXFP8 (+ optional NVFP4) Q packing.
  // Layout per (row, head-group hg=0..3), 13,056 B (256B-aligned):
  //   [0..8191]:     FP8 codes  [16][512]
  //   [8192..8447]:  FP8 scales [16][16]  (ue8m0 per 32)
  //   [8448..12543]: FP4 codes  [16][256] (e2m1 packed, low nibble first)
  //   [12544..13055]:FP4 scales [16][32]  (ue4m3 per 16)
  (void)N;
  const int head_global = n_cta >> 9;
  const int hg = head_global >> 4, h = head_global & 15;
  const int d_tile = n_cta & 511;
  const bool is_rope_tile = (d_tile == 384);
  const int grp4 = tid >> 2, t4 = tid & 3;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int blk_id = grp4 + 64 * it;
    const int r = blk_id >> 2, b32 = blk_id & 3;
    const int gr = m0 + r;
    const bool valid = (gr < M);
    const uint4 v = *reinterpret_cast<const uint4*>(&sC[r * LDC + 32 * b32 + 8 * t4]);
    float x[8] = {
        __uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
        __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u),
        __uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u),
        __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u),
    };
    if (is_rope_tile && b32 >= 2 && valid) {
      const int p = __ldg(pos + gr);
      const float2* tb = table + (size_t)p * 32;
      const int pair0 = ((b32 - 2) << 4) + (t4 << 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 cs = __ldg(tb + pair0 + j);
        const float rx = __fmaf_rn(x[2 * j], cs.x, -__fmul_rn(x[2 * j + 1], cs.y));
        const float ry = __fmaf_rn(x[2 * j + 1], cs.x, __fmul_rn(x[2 * j], cs.y));
        x[2 * j] = rx;
        x[2 * j + 1] = ry;
      }
    }
    const float mx8 = fmaxf(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
                            fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7]))));
    const float mx16 = fmaxf(mx8, __shfl_xor_sync(0xffffffffu, mx8, 1));
    const float mx32 = fmaxf(mx16, __shfl_xor_sync(0xffffffffu, mx16, 2));
    const uint32_t sb8 = act_scale_byte(mx32);
    const float inv8 = __uint_as_float((254u - sb8) << 23);
    const uint2 q8 = make_uint2(e4m3x4_hw(x[0], x[1], x[2], x[3], inv8),
                                e4m3x4_hw(x[4], x[5], x[6], x[7], inv8));
    if (valid) {
      uint8_t* hg_dst = qpack + ((size_t)gr * 4 + hg) * 13056u;
      *reinterpret_cast<uint2*>(hg_dst + h * 512 + d_tile + 32 * b32 + 8 * t4) = q8;
      if (t4 == 0) hg_dst[8192 + h * 16 + (d_tile >> 5) + b32] = (uint8_t)sb8;
    }
    if constexpr (kWriteFp4) {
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
      const uint32_t b0 = e2m1x2_pack(x[0] * inv4, x[1] * inv4);
      const uint32_t b1 = e2m1x2_pack(x[2] * inv4, x[3] * inv4);
      const uint32_t b2 = e2m1x2_pack(x[4] * inv4, x[5] * inv4);
      const uint32_t b3 = e2m1x2_pack(x[6] * inv4, x[7] * inv4);
      if (valid) {
        uint8_t* hg_dst = qpack + ((size_t)gr * 4 + hg) * 13056u;
        *reinterpret_cast<uint32_t*>(hg_dst + 8448 + h * 256 + (d_tile >> 1) + 16 * b32 + 4 * t4) =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if ((t4 & 1) == 0)
          hg_dst[12544 + h * 32 + (d_tile >> 4) + 2 * b32 + (t4 >> 1)] = (uint8_t)(sc16 & 0xffu);
      }
    }
  }
}

// Wave 13 V2b: 2-stage BK=128 SMEM A+B block-diagonal wo_a -> MXFP4 oq4/os4 (34816 B, 2 CTAs/SM).
__global__ void __launch_bounds__(256, 2) k_gemm_mxf4_woa_128_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, int group_rows, uint8_t* __restrict__ oq4, uint8_t* __restrict__ os4) {
  constexpr int LDC = 136;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;
  uint8_t* sB0 = smem + 16384;
  uint8_t* sSA = smem + 32768;
  uint8_t* sSB = smem + 33792;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int kGroupN = 4;
  const int n_tiles = gridDim.y, m_tiles = gridDim.x;
  const int flat = blockIdx.y * m_tiles + blockIdx.x;
  const int grp_sz = kGroupN * m_tiles;
  const int grp_id = flat / grp_sz;
  const int grp_n0 = grp_id * kGroupN;
  const int gn = min(kGroupN, n_tiles - grp_n0);
  const int rem = flat - grp_id * grp_sz;
  const int bm = rem / gn;
  const int bn = grp_n0 + (rem % gn);

  const int m0 = bm * 128;
  const int n_cta = bn * 128;
  const int grp = n_cta / group_rows;
  const int ngrp = N / group_rows;
  const int P = K / 64, P2 = K / 128, ldx = ngrp * (K / 2), lds = ngrp * (K / 32);
  const uint8_t* xq_g = xq4 + (size_t)grp * (K / 2);
  const uint8_t* xs_g = xs4 + (size_t)grp * (K / 32);

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB0));
  const uint32_t sSA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSA));
  const uint32_t sSB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSB));

  const int r0_c = tid >> 2, c16_0 = tid & 3;
  const int r1_c = (tid + 256) >> 2, c16_1 = (tid + 256) & 3;
  const int gr0 = m0 + r0_c, gr1 = m0 + r1_c;
  const int sz0 = gr0 < M ? 16 : 0, sz1 = gr1 < M ? 16 : 0;
  const uint8_t* src0 = xq_g + (size_t)(gr0 < M ? gr0 : 0) * ldx + c16_0 * 16;
  const uint8_t* src1 = xq_g + (size_t)(gr1 < M ? gr1 : 0) * ldx + c16_1 * 16;
  const uint32_t dst0_off = (uint32_t)(r0_c * 64 + 16 * (c16_0 ^ (r0_c & 3)));
  const uint32_t dst1_off = (uint32_t)(r1_c * 64 + 16 * (c16_1 ^ (r1_c & 3)));
  const int gr_s = m0 + tid;
  const int sz_s = (tid < 128 && gr_s < M) ? 4 : 0;
  const uint8_t* xs_p = xs_g + (size_t)(sz_s ? gr_s : 0) * lds;

  const int b_tile = n_cta / 16 + warp;
  const uint8_t* wp = W4 + ((size_t)b_tile * P * 32 + lane) * 16;
  const uint8_t* sp = S4 + ((size_t)b_tile * P * 8 + g) * 4;
  const uint32_t sb_u0_off = (uint32_t)((warp * 32 + lane) * 16);
  const uint32_t sb_u1_off = sb_u0_off + 4096u;
  const uint32_t ssb_u0_off = (uint32_t)((warp * 8 + g) * 4);
  const uint32_t ssb_u1_off = ssb_u0_off + 256u;

  auto load_ab = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint32_t bB = sB_base + (uint32_t)buf * 8192u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst0_off), "l"(src0), "r"(sz0));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst1_off), "l"(src1), "r"(sz1));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u0_off), "l"(wp));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u1_off), "l"(wp + 512));
    if (tid < 128)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sSA_base + (uint32_t)buf * 512u + (uint32_t)(tid * 4)), "l"(xs_p), "r"(sz_s));
    if (t == 0) {
      const uint32_t bSB = sSB_base + (uint32_t)buf * 512u;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u0_off), "l"(sp));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u1_off), "l"(sp + 32));
    }
    asm volatile("cp.async.commit_group;\n");
    src0 += 64; src1 += 64; xs_p += 4;
    wp += 1024; sp += 64;
  };

  const int lm_r = wm * 64 + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const uint32_t lm_u0_off = (uint32_t)(lm_r * 64 + 16 * ((0 + lm_c) ^ (lm_r & 3)));
  const uint32_t lm_u1_off = (uint32_t)(lm_r * 64 + 16 * ((2 + lm_c) ^ (lm_r & 3)));
  const int sc_r0 = wm * 64 + g + 8 * (lane & 1);
  const int b0_rd_off = ((2 * wn + 0) * 32 + lane) * 16;
  const int b1_rd_off = ((2 * wn + 1) * 32 + lane) * 16;
  const int sb0_rd_off = ((2 * wn + 0) * 8 + g) * 4;
  const int sb1_rd_off = ((2 * wn + 1) * 8 + g) * 4;

  auto compute_buf = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint8_t* B = sB0 + buf * 8192;
    const uint8_t* SA = sSA + buf * 512;
    const uint8_t* SB = sSB + buf * 512;
    uint32_t sc4[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      sc4[mi] = *reinterpret_cast<const uint32_t*>(SA + (sc_r0 + mi * 16) * 4);

#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint4 w0 = *reinterpret_cast<const uint4*>(B + u * 4096 + b0_rd_off);
      const uint4 w1 = *reinterpret_cast<const uint4*>(B + u * 4096 + b1_rd_off);
      const uint32_t s0 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb0_rd_off);
      const uint32_t s1 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb1_rd_off);
      const uint32_t sf00 = s0 & 0xFFFFu, sf01 = s0 >> 16;
      const uint32_t sf10 = s1 & 0xFFFFu, sf11 = s1 >> 16;
      const uint32_t base_a = bA + (u == 0 ? lm_u0_off : lm_u1_off);
      uint32_t af[2][4];
      ldmatrix_x4_mxf4(af[0][0], af[0][1], af[0][2], af[0][3], base_a);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3)
          ldmatrix_x4_mxf4(af[(mi + 1) & 1][0], af[(mi + 1) & 1][1], af[(mi + 1) & 1][2], af[(mi + 1) & 1][3],
                           base_a + (uint32_t)((mi + 1) * 1024));
        const int cur = mi & 1;
        const uint32_t sfa = (u == 0) ? (sc4[mi] & 0xFFFFu) : (sc4[mi] >> 16);
        mma_mxf4_k64(acc[mi][0], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.x, w0.y, sfa, sf00);
        mma_mxf4_k64(acc[mi][1], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.z, w0.w, sfa, sf01);
        mma_mxf4_k64(acc[mi][2], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.x, w1.y, sfa, sf10);
        mma_mxf4_k64(acc[mi][3], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.z, w1.w, sfa, sf11);
      }
    }
  };

  pdl_launch_dependents();
  pdl_wait();

  load_ab(0);
  for (int p2 = 0; p2 < P2 - 1; ++p2) {
    const int cur = p2 & 1;
    load_ab(cur ^ 1);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    compute_buf(cur);
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();
  compute_buf((P2 - 1) & 1);

  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
  __syncthreads();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = 64 * wm + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = 32 * wn + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);
    }
  }
  __syncthreads();
  epi_quant_fp4_64xN_256<128>(sC, tid, m0, M, n_cta, N, oq4, os4);
  epi_quant_fp4_64xN_256<128>(sC + 64 * LDC, tid, m0 + 64, M, n_cta, N, oq4, os4);
}

// Wave 13 V2b: 2-stage BK=128 SMEM A+(W1,W3) fused SwiGLU -> MXFP4 hq4/hs4 (34816 B, 2 CTAs/SM).
__global__ void __launch_bounds__(256, 2) k_gemm_mxf4_swiglu_128_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
    const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
    int N, int K, uint8_t* __restrict__ hq4, uint8_t* __restrict__ hs4) {
  constexpr int LDC = 72;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;              // 2 * 8192 = 16384 B
  uint8_t* sB0 = smem + 16384;      // 2 * 8192 = 16384 B (warps 0..3: W1[0..3], warps 4..7: W3[0..3])
  uint8_t* sSA = smem + 32768;      // 2 * 512  = 1024 B
  uint8_t* sSB = smem + 33792;      // 2 * 512  = 1024 B  -> 34816 B
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int kGroupN = 4;
  const int n_tiles = gridDim.y, m_tiles = gridDim.x;
  const int flat = blockIdx.y * m_tiles + blockIdx.x;
  const int grp_sz = kGroupN * m_tiles;
  const int grp_id = flat / grp_sz;
  const int grp_n0 = grp_id * kGroupN;
  const int gn = min(kGroupN, n_tiles - grp_n0);
  const int rem = flat - grp_id * grp_sz;
  const int bm = rem / gn;
  const int bn = grp_n0 + (rem % gn);

  const int m0 = bm * 128;
  const int n_cta = bn * 64;
  const int P = K / 64, P2 = K / 128, KB = K / 32, ldx = K / 2;

  float a1[4][2][4], a3[4][2][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      a1[mi][j][0] = a1[mi][j][1] = a1[mi][j][2] = a1[mi][j][3] = 0.f;
      a3[mi][j][0] = a3[mi][j][1] = a3[mi][j][2] = a3[mi][j][3] = 0.f;
    }

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB0));
  const uint32_t sSA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSA));
  const uint32_t sSB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSB));

  const int r0_c = tid >> 2, c16_0 = tid & 3;
  const int r1_c = (tid + 256) >> 2, c16_1 = (tid + 256) & 3;
  const int gr0 = m0 + r0_c, gr1 = m0 + r1_c;
  const int sz0 = gr0 < M ? 16 : 0, sz1 = gr1 < M ? 16 : 0;
  const uint8_t* src0 = xq4 + (size_t)(gr0 < M ? gr0 : 0) * ldx + c16_0 * 16;
  const uint8_t* src1 = xq4 + (size_t)(gr1 < M ? gr1 : 0) * ldx + c16_1 * 16;
  const uint32_t dst0_off = (uint32_t)(r0_c * 64 + 16 * (c16_0 ^ (r0_c & 3)));
  const uint32_t dst1_off = (uint32_t)(r1_c * 64 + 16 * (c16_1 ^ (r1_c & 3)));
  const int gr_s = m0 + tid;
  const int sz_s = (tid < 128 && gr_s < M) ? 4 : 0;
  const uint8_t* xs_p = xs4 + (size_t)(sz_s ? gr_s : 0) * KB;

  // Warps 0..3 load W1 tiles 0..3 into sB[buf][u][0..3]; warps 4..7 load W3 tiles 0..3 into sB[buf][u][4..7]
  const int b_tile = n_cta / 16 + wn;
  const uint8_t* wp = (wm == 0 ? W1 : W3) + ((size_t)b_tile * P * 32 + lane) * 16;
  const uint8_t* sp = (wm == 0 ? S1 : S3) + ((size_t)b_tile * P * 8 + g) * 4;
  const uint32_t sb_u0_off = (uint32_t)((warp * 32 + lane) * 16);
  const uint32_t sb_u1_off = sb_u0_off + 4096u;
  const uint32_t ssb_u0_off = (uint32_t)((warp * 8 + g) * 4);
  const uint32_t ssb_u1_off = ssb_u0_off + 256u;

  auto load_ab = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint32_t bB = sB_base + (uint32_t)buf * 8192u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst0_off), "l"(src0), "r"(sz0));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst1_off), "l"(src1), "r"(sz1));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u0_off), "l"(wp));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u1_off), "l"(wp + 512));
    if (tid < 128)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sSA_base + (uint32_t)buf * 512u + (uint32_t)(tid * 4)), "l"(xs_p), "r"(sz_s));
    if (t == 0) {
      const uint32_t bSB = sSB_base + (uint32_t)buf * 512u;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u0_off), "l"(sp));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u1_off), "l"(sp + 32));
    }
    asm volatile("cp.async.commit_group;\n");
    src0 += 64; src1 += 64; xs_p += 4;
    wp += 1024; sp += 64;
  };

  const int lm_r = wm * 64 + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const uint32_t lm_u0_off = (uint32_t)(lm_r * 64 + 16 * ((0 + lm_c) ^ (lm_r & 3)));
  const uint32_t lm_u1_off = (uint32_t)(lm_r * 64 + 16 * ((2 + lm_c) ^ (lm_r & 3)));
  const int sc_r0 = wm * 64 + g + 8 * (lane & 1);
  const int w1_rd_off = (wn * 32 + lane) * 16;
  const int w3_rd_off = ((4 + wn) * 32 + lane) * 16;
  const int s1_rd_off = (wn * 8 + g) * 4;
  const int s3_rd_off = ((4 + wn) * 8 + g) * 4;

  auto compute_buf = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint8_t* B = sB0 + buf * 8192;
    const uint8_t* SA = sSA + buf * 512;
    const uint8_t* SB = sSB + buf * 512;
    uint32_t sc4[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      sc4[mi] = *reinterpret_cast<const uint32_t*>(SA + (sc_r0 + mi * 16) * 4);

#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint4 w1 = *reinterpret_cast<const uint4*>(B + u * 4096 + w1_rd_off);
      const uint4 w3 = *reinterpret_cast<const uint4*>(B + u * 4096 + w3_rd_off);
      const uint32_t s1 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + s1_rd_off);
      const uint32_t s3 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + s3_rd_off);
      const uint32_t sf10 = s1 & 0xFFFFu, sf11 = s1 >> 16;
      const uint32_t sf30 = s3 & 0xFFFFu, sf31 = s3 >> 16;
      const uint32_t base_a = bA + (u == 0 ? lm_u0_off : lm_u1_off);
      uint32_t af[2][4];
      ldmatrix_x4_mxf4(af[0][0], af[0][1], af[0][2], af[0][3], base_a);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3)
          ldmatrix_x4_mxf4(af[(mi + 1) & 1][0], af[(mi + 1) & 1][1], af[(mi + 1) & 1][2], af[(mi + 1) & 1][3],
                           base_a + (uint32_t)((mi + 1) * 1024));
        const int cur = mi & 1;
        const uint32_t sfa = (u == 0) ? (sc4[mi] & 0xFFFFu) : (sc4[mi] >> 16);
        mma_mxf4_k64(a1[mi][0], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.x, w1.y, sfa, sf10);
        mma_mxf4_k64(a1[mi][1], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.z, w1.w, sfa, sf11);
        mma_mxf4_k64(a3[mi][0], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w3.x, w3.y, sfa, sf30);
        mma_mxf4_k64(a3[mi][1], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w3.z, w3.w, sfa, sf31);
      }
    }
  };

  pdl_launch_dependents();
  pdl_wait();

  load_ab(0);
  for (int p2 = 0; p2 < P2 - 1; ++p2) {
    const int cur = p2 & 1;
    load_ab(cur ^ 1);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    compute_buf(cur);
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();
  compute_buf((P2 - 1) & 1);

  auto swiglu = [](float gt, float up) { up = fminf(fmaxf(up, -10.f), 10.f); gt = fminf(gt, 10.f); return gt / (1.f + __expf(-gt)) * up; };
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
  __syncthreads();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = 64 * wm + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = 16 * wn + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) =
          __floats2bfloat162_rn(swiglu(a1[mi][j][0], a3[mi][j][0]), swiglu(a1[mi][j][1], a3[mi][j][1]));
      *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) =
          __floats2bfloat162_rn(swiglu(a1[mi][j][2], a3[mi][j][2]), swiglu(a1[mi][j][3], a3[mi][j][3]));
    }
  }
  __syncthreads();
  epi_quant_fp4_64xN_256<64>(sC, tid, m0, M, n_cta, N, hq4, hs4);
  epi_quant_fp4_64xN_256<64>(sC + 64 * LDC, tid, m0 + 64, M, n_cta, N, hq4, hs4);
}

void gemm_mxf4_k64_p(const uint8_t* xq4, const uint8_t* xs4, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                     __nv_bfloat16* y, cudaStream_t st) {
  if (M < 1 || N % 128 || K % 64) die("gemm_mxf4_k64_p: M=%d N=%d K=%d", M, N, K);
  if (mxf4_ws128::try_gemm_mxf4_bf16_tma(xq4, xs4, M, W4, S4, N, K, y, st)) return;
  if (M >= 128 && K % 128 == 0 && K >= 256)
    launch_pdl(k_gemm_mxf4_k128_p, dim3((M + 127) / 128, N / 128), dim3(256), 34816, st, true, xq4, xs4, M, W4, S4, N,
               K, y);
  else
    launch_pdl(k_gemm_mxf4_k64_p, dim3((M + 63) / 64, N / 128), dim3(128), 4352, st, true, xq4, xs4, M, W4, S4, N, K,
               y);
}

void gemm_mxf4_wqb_qpack_p(const uint8_t* xq4, const uint8_t* xs4, int M, const uint8_t* W4, const uint8_t* S4, int N,
                           int K, const int* pos, const float2* table, uint8_t* qpack, bool write_fp4,
                           cudaStream_t st) {
  if (M < 1 || N != 32768 || K % 128 || K < 256)
    die("gemm_mxf4_wqb_qpack_p: M=%d N=%d K=%d", M, N, K);
  if (mxf4_ws128::try_gemm_mxf4_wqb_qpack_tma(xq4, xs4, M, W4, S4, N, K, pos, table, qpack, write_fp4, st))
    return;
  const dim3 grid((M + 127) / 128, N / 128);
  if (write_fp4)
    launch_pdl(k_gemm_mxf4_k128_qpack_p<true>, grid, dim3(256), 34816, st, true, xq4, xs4, M, W4, S4, N, K, pos, table,
               qpack);
  else
    launch_pdl(k_gemm_mxf4_k128_qpack_p<false>, grid, dim3(256), 34816, st, true, xq4, xs4, M, W4, S4, N, K, pos, table,
               qpack);
}

void gemm_mxf4_k64_f32_p(const uint8_t* xq4, const uint8_t* xs4, int M, const uint8_t* W4, const uint8_t* S4, int N,
                         int K, float* yf, cudaStream_t st) {
  if (M < 1 || N % 64 || K % 64) die("gemm_mxf4_k64_f32_p: M=%d N=%d K=%d", M, N, K);
  if (mxf4_ws128::try_gemm_mxf4_f32_tma(xq4, xs4, M, W4, S4, N, K, yf, st)) return;
  if (draft_head4_k128_opt() && M >= 65 && K % 128 == 0 && K >= 256) {
    launch_pdl(k_gemm_mxf4_k128_f32_p, dim3((M + 127) / 128, (N + 127) / 128), dim3(256), 34816, st, true, xq4, xs4, M,
               W4, S4, N, K, yf);
    return;
  }
  launch_pdl(k_gemm_mxf4_k64_f32_p, dim3((M + 63) / 64, N / 64), dim3(128), 4352, st, true, xq4, xs4, M, W4, S4, N, K,
             yf);
}

void gemm_mxf4_woa_p(const uint8_t* xq4, const uint8_t* xs4, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                     int group_rows, uint8_t* oq4, uint8_t* os4, cudaStream_t st) {
  if (M < 1 || N % 64 || K % 64 || group_rows % 64 || N % group_rows)
    die("gemm_mxf4_woa_p: M=%d N=%d K=%d gr=%d", M, N, K, group_rows);
  if (mxf4_ws128::try_gemm_mxf4_woa_tma(xq4, xs4, M, W4, S4, N, K, group_rows, oq4, os4, st)) return;
  if (M >= 128 && N % 128 == 0 && group_rows % 128 == 0 && K % 128 == 0 && K >= 256)
    launch_pdl(k_gemm_mxf4_woa_128_p, dim3((M + 127) / 128, N / 128), dim3(256), 34816, st, true, xq4, xs4, M, W4, S4,
               N, K, group_rows, oq4, os4);
  else
    launch_pdl(k_gemm_mxf4_woa_p, dim3((M + 63) / 64, N / 64), dim3(128), 64 * 72 * 2, st, true, xq4, xs4, M, W4, S4, N,
               K, group_rows, oq4, os4);
}

void gemm_mxf4_swiglu_p(const uint8_t* xq4, const uint8_t* xs4, int M, const uint8_t* W1, const uint8_t* S1,
                        const uint8_t* W3, const uint8_t* S3, int N, int K, uint8_t* hq4, uint8_t* hs4,
                        cudaStream_t st) {
  if (M < 1 || N % 64 || K % 64) die("gemm_mxf4_swiglu_p: M=%d N=%d K=%d", M, N, K);
  if (mxf4_ws128::try_gemm_mxf4_swiglu_tma(xq4, xs4, M, W1, S1, W3, S3, N, K, hq4, hs4, st)) return;
  if (M >= 128 && K % 128 == 0 && K >= 256)
    launch_pdl(k_gemm_mxf4_swiglu_128_p, dim3((M + 127) / 128, N / 64), dim3(256), 34816, st, true, xq4, xs4, M, W1, S1,
               W3, S3, N, K, hq4, hs4);
  else
    launch_pdl(k_gemm_mxf4_swiglu_p, dim3((M + 63) / 64, N / 64), dim3(128), 64 * 72 * 2, st, true, xq4, xs4, M, W1, S1,
               W3, S3, N, K, hq4, hs4);
}


namespace {

__device__ __forceinline__ uint2 ldg_stream64(const void* p) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ void mma_e4m3_e2m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ uint32_t float_to_e2m3_code(float x) {
  uint32_t neg = x < 0.f ? 0x20u : 0u;
  float a = fabsf(x);
  if (a > 7.5f) a = 7.5f;
  int v = __float2int_rn(a * 8.f);
  if (v < 0) v = 0;
  if (v > 60) v = 60;
  uint32_t mag;
  if (v < 16) mag = (uint32_t)v;
  else if (v < 32) mag = 16u + (uint32_t)((v - 16 + ((v & 1) && ((v >> 1) & 1))) >> 1);
  else {
    int q = (v - 32) >> 2, r = (v - 32) & 3;
    if (r > 2 || (r == 2 && (q & 1))) ++q;
    if (q > 7) q = 7;
    mag = 24u + (uint32_t)q;
  }
  return mag ? (neg | mag) : 0u;
}

__global__ void __launch_bounds__(256) k_quant_fp8_to_mxf6(const uint8_t* __restrict__ W8, const uint8_t* __restrict__ S8,
                                                           uint8_t* __restrict__ W6, uint8_t* __restrict__ S6, int N, int K) {
  const int P = K / 64, KB = K / 32;
  const size_t tid_w = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const size_t ntiles = (size_t)(N / 8) * P;
  if (tid_w >= ntiles) return;
  const int n8 = (int)(tid_w / P), p = (int)(tid_w % P);
  const int row = n8 * 8 + g;
  const uint8_t* src = W8 + tid_w * 512 + g * 64;
  uint8_t* dst = W6 + tid_w * 384;
  const int off = 16 * (t & 1) + 8 * (t >> 1);

  uint32_t lo_w[2] = {0u, 0u};
  uint32_t hi_w = 0u;
#pragma unroll
  for (int blk = 0; blk < 2; ++blk) {
    const int kb = 2 * p + blk;
    const uint8_t s8 = S8[(size_t)(row / 32) * KB + kb];
    float vals[8];
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = __half2float(__half(__nv_cvt_fp8_to_halfraw(src[blk * 32 + off + j], __NV_E4M3)));
      vals[j] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    int d = 0;
    if (amax > 0.f) {
      float ratio = amax / 7.5f;
      uint32_t bits = __float_as_uint(ratio);
      d = (int)((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0);
      if ((int)s8 + d < 0) d = -(int)s8;
      if ((int)s8 + d > 254) d = 254 - (int)s8;
    }
    const float inv = __uint_as_float((uint32_t)(127 - d) << 23);
    if (t == 0) S6[(size_t)row * KB + kb] = (uint8_t)((int)s8 + d);
    uint32_t lw = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint32_t code = float_to_e2m3_code(vals[j] * inv);
      uint32_t byte = j & 3u, h = j >> 2u;
      lw |= (code & 15u) << (8u * byte + 4u * h);
      hi_w |= (code >> 4u) << (8u * byte + 2u * (2u * blk + h));
    }
    lo_w[blk] = lw;
  }
  *reinterpret_cast<uint2*>(dst + g * 32 + t * 8) = make_uint2(lo_w[0], lo_w[1]);
  *reinterpret_cast<uint32_t*>(dst + 256 + g * 16 + t * 4) = hi_w;
}

template <int MT, bool kWoa, bool kHi = false, bool PostK = false>
__global__ void __launch_bounds__(512) k_gemv_mxf6(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                   int M, const uint8_t* __restrict__ W6, const uint8_t* __restrict__ S6,
                                                   int N, int K, int group_rows, __nv_bfloat16* __restrict__ yb,
                                                   uint8_t* __restrict__ oq, uint8_t* __restrict__ os, int wn, int wk,
                                                   int ef) {
  constexpr int RB = kHi ? kMaxRows : kLowRows, kU = (MT >= 4) ? 1 : 2;
  extern __shared__ float red[];
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int P = K / 64, KB = K / 32;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool live = g < M, live2 = kHi && (g + 8 < M), odd = (lane & 1) != 0;
  const bool slive = odd ? live2 : live;

  const int grp = kWoa ? (n_cta / group_rows) : 0;
  const int ng = kWoa ? (N / group_rows) : 1;
  const int ldx = ng * K, lds = ng * KB;
  const uint8_t* arow = xq + (size_t)(live ? g : 0) * ldx + (size_t)grp * K + off;
  const uint8_t* arow2 = xq + (size_t)(live2 ? g + 8 : 0) * ldx + (size_t)grp * K + off;
  const uint8_t* srowa = xs + (size_t)(slive ? (odd ? g + 8 : g) : 0) * lds + (size_t)grp * KB;

  // Derive whi = wlo + hi_delta and per-tile pointers from single base (saves 5-6 regs on MT=2: REG 82 -> <=80, STACK=0).
  const uint8_t* const wlo0 = W6 + (size_t)(n0 / 8) * P * 384 + g * 32 + t * 8;
  const uint32_t w_tile_stride = (uint32_t)P * 384u;
  const uint32_t hi_delta = (uint32_t)(256 - g * 16 - t * 4);
  const uint8_t* const sr0 = S6 + (size_t)(n0 + g) * KB;
  const uint32_t s_tile_stride = (uint32_t)(8 * KB);

  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

  const uint64_t w_pol = w36_l2_pol(ef);
  uint2 loa[kU][MT], lob[kU][MT];
  uint32_t hia[kU][MT], hib[kU][MT];
  auto load = [&](uint2 (&lo)[kU][MT], uint32_t (&hi)[kU][MT], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u)
      if (p + u < p1) {
        const uint8_t* wp0 = wlo0 + (size_t)(p + u) * 384;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const uint8_t* wp = wp0 + (size_t)i * w_tile_stride;
          lo[u][i] = ldg_stream64_pol(wp, w_pol);
          hi[u][i] = ldg_stream32_pol(wp + hi_delta, w_pol);
        }
      }
  };
  auto comp = [&](const uint2 (&lo)[kU][MT], const uint32_t (&hi)[kU][MT], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      if (p + u >= p1) break;
      const int kb0 = 2 * (p + u), kb1 = kb0 + 1;
      const uint2 a0 = live ? __ldg(reinterpret_cast<const uint2*>(arow + kb0 * 32)) : make_uint2(0, 0);
      const uint2 a1 = live ? __ldg(reinterpret_cast<const uint2*>(arow + kb1 * 32)) : make_uint2(0, 0);
      uint2 a2 = make_uint2(0, 0), a3 = make_uint2(0, 0);
      if constexpr (kHi) {
        if (live2) {
          a2 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb0 * 32));
          a3 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb1 * 32));
        }
      }
      const uint32_t sfa0 = slive ? __ldg(srowa + kb0) : 127u;
      const uint32_t sfa1 = slive ? __ldg(srowa + kb1) : 127u;
      const uint8_t* sp0 = sr0 + kb0;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint32_t lx = lo[u][i].x, ly = lo[u][i].y, h = hi[u][i];
        const uint32_t b00 = (lx & 0x0F0F0F0Fu) | ((h << 4) & 0x30303030u);
        const uint32_t b01 = ((lx >> 4) & 0x0F0F0F0Fu) | ((h << 2) & 0x30303030u);
        const uint32_t b10 = (ly & 0x0F0F0F0Fu) | (h & 0x30303030u);
        const uint32_t b11 = ((ly >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u);
        const uint8_t* sp = sp0 + (size_t)i * s_tile_stride;
        const uint32_t sfb0 = __ldg(sp);
        const uint32_t sfb1 = __ldg(sp + 1);
        mma_e4m3_e2m3(c[i], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u, b00, b01, sfa0, sfb0);
        mma_e4m3_e2m3(c[i], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u, b10, b11, sfa1, sfb1);
      }
    }
  };

  load(loa, hia, p0);
  if constexpr (!PostK) pdl_launch_dependents();
  pdl_wait();
  for (int p = p0; p < p1; p += 2 * kU) {
    if (p + kU < p1) load(lob, hib, p + kU);
    comp(loa, hia, p);
    if (p + kU >= p1) break;
    if (p + 2 * kU < p1) load(loa, hia, p + 2 * kU);
    comp(lob, hib, p + kU);
  }
  if constexpr (PostK) pdl_launch_dependents();  // mega21a: mxf6

  if (live)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
    }
  if constexpr (kHi)
    if (live2)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
      }
  __syncthreads();
  if constexpr (kWoa) {
    const int nwarps = blockDim.x >> 5;
    for (int m = warp; m < M; m += nwarps) {
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * 32 + lane];
      v = __bfloat162float(__float2bfloat16_rn(v));
      const uint32_t e = act_scale_byte(warp_max(fabsf(v)));
      oq[(size_t)m * N + n_cta + lane] = (uint8_t)quant_e4m3(v, e);
      if (lane == 0) os[(size_t)m * (N / 32) + n_cta / 32] = (uint8_t)e;
    }
  } else {
    for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
      const int m = idx / rows_cta, r = idx - m * rows_cta;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
      yb[(size_t)m * N + n_cta + r] = __float2bfloat16_rn(v);
    }
  }
}

// DSGB10_WAVE48_WOA=2: 48-CTA persistent MXFP6 wo_a (0-ULP identical split-K & act_quant, 1 wave on 48 SMs).
template <int MT, bool kHi, bool PostK = false>
__global__ void __launch_bounds__(512) k_gemv_mxf6_woa_p(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                         int M, const uint8_t* __restrict__ W6,
                                                         const uint8_t* __restrict__ S6, int N, int K, int group_rows,
                                                         uint8_t* __restrict__ oq, uint8_t* __restrict__ os,
                                                         int wn, int wk, int ef) {
  constexpr int RB = kHi ? kMaxRows : kLowRows, kU = 2;
  extern __shared__ float red[];  // [wk][RB][32]
  const int rows_cta = 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int P = K / 64, KB = K / 32;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool live = g < M, live2 = kHi && (g + 8 < M), odd = (lane & 1) != 0;
  const bool slive = odd ? live2 : live;
  const int ng = N / group_rows, ldx = ng * K, lds = ng * KB;
  const int ntiles = N / 32;
  const int nwarps = blockDim.x >> 5;
  const uint32_t w_tile_stride = (uint32_t)P * 384u;
  const uint32_t hi_delta = (uint32_t)(256 - g * 16 - t * 4);
  const uint32_t s_tile_stride = (uint32_t)(8 * KB);
  const uint64_t w_pol = w36_l2_pol(ef);
  uint2 loa[kU][MT], lob[kU][MT];
  uint32_t hia[kU][MT], hib[kU][MT];
  if ((int)blockIdx.x >= ntiles) { pdl_launch_dependents(); pdl_wait(); return; }  // mega21a: mxf6_woa_p

  for (int tb = blockIdx.x; tb < ntiles; tb += gridDim.x) {
    const int n_cta = tb * 32, n0 = n_cta + wi_n * 8 * MT;
    const int grp = n_cta / group_rows;
    const uint8_t* arow = xq + (size_t)(live ? g : 0) * ldx + (size_t)grp * K + off;
    const uint8_t* arow2 = xq + (size_t)(live2 ? g + 8 : 0) * ldx + (size_t)grp * K + off;
    const uint8_t* srowa = xs + (size_t)(slive ? (odd ? g + 8 : g) : 0) * lds + (size_t)grp * KB;
    const uint8_t* const wlo0 = W6 + (size_t)(n0 / 8) * P * 384 + g * 32 + t * 8;
    const uint8_t* const sr0 = S6 + (size_t)(n0 + g) * KB;
    float c[MT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

    auto load = [&](uint2 (&lo)[kU][MT], uint32_t (&hi)[kU][MT], int p) {
#pragma unroll
      for (int u = 0; u < kU; ++u)
        if (p + u < p1) {
          const uint8_t* wp0 = wlo0 + (size_t)(p + u) * 384;
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            const uint8_t* wp = wp0 + (size_t)i * w_tile_stride;
            lo[u][i] = ldg_stream64_pol(wp, w_pol);
            hi[u][i] = ldg_stream32_pol(wp + hi_delta, w_pol);
          }
        }
    };
    auto comp = [&](const uint2 (&lo)[kU][MT], const uint32_t (&hi)[kU][MT], int p) {
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        if (p + u >= p1) break;
        const int kb0 = 2 * (p + u), kb1 = kb0 + 1;
        const uint2 a0 = live ? __ldg(reinterpret_cast<const uint2*>(arow + kb0 * 32)) : make_uint2(0, 0);
        const uint2 a1 = live ? __ldg(reinterpret_cast<const uint2*>(arow + kb1 * 32)) : make_uint2(0, 0);
        uint2 a2 = make_uint2(0, 0), a3 = make_uint2(0, 0);
        if constexpr (kHi) {
          if (live2) {
            a2 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb0 * 32));
            a3 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb1 * 32));
          }
        }
        const uint32_t sfa0 = slive ? __ldg(srowa + kb0) : 127u;
        const uint32_t sfa1 = slive ? __ldg(srowa + kb1) : 127u;
        const uint8_t* sp0 = sr0 + kb0;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const uint32_t lx = lo[u][i].x, ly = lo[u][i].y, h = hi[u][i];
          const uint32_t b00 = (lx & 0x0F0F0F0Fu) | ((h << 4) & 0x30303030u);
          const uint32_t b01 = ((lx >> 4) & 0x0F0F0F0Fu) | ((h << 2) & 0x30303030u);
          const uint32_t b10 = (ly & 0x0F0F0F0Fu) | (h & 0x30303030u);
          const uint32_t b11 = ((ly >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u);
          const uint8_t* sp = sp0 + (size_t)i * s_tile_stride;
          const uint32_t sfb0 = __ldg(sp);
          const uint32_t sfb1 = __ldg(sp + 1);
          mma_e4m3_e2m3(c[i], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u, b00, b01, sfa0, sfb0);
          mma_e4m3_e2m3(c[i], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u, b10, b11, sfa1, sfb1);
        }
      }
    };

    load(loa, hia, p0);
    if (tb == (int)blockIdx.x) {
      if constexpr (!PostK) pdl_launch_dependents();
      pdl_wait();
    }
    for (int p = p0; p < p1; p += 2 * kU) {
      if (p + kU < p1) load(lob, hib, p + kU);
      comp(loa, hia, p);
      if (p + kU >= p1) break;
      if (p + 2 * kU < p1) load(loa, hia, p + 2 * kU);
      comp(lob, hib, p + kU);
    }
    if constexpr (PostK) { if (tb + (int)gridDim.x >= ntiles) pdl_launch_dependents(); }  // mega21a: mxf6_woa_p
    if (tb > (int)blockIdx.x) __syncthreads();  // ensure prev tile's epilogue finished reading red[]
    if (live)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
        red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
      }
    if constexpr (kHi)
      if (live2)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const int r = wi_n * 8 * MT + 8 * i + 2 * t;
          red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][2];
          red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
        }
    __syncthreads();
    for (int m = warp; m < M; m += nwarps) {
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * 32 + lane];
      v = __bfloat162float(__float2bfloat16_rn(v));
      const uint32_t e = act_scale_byte(warp_max(fabsf(v)));
      oq[(size_t)m * N + n_cta + lane] = (uint8_t)quant_e4m3(v, e);
      if (lane == 0) os[(size_t)m * (N / 32) + n_cta / 32] = (uint8_t)e;
    }
  }
}

}  // namespace

void quant_fp8_to_mxf6(const uint8_t* W8, const uint8_t* S8, uint8_t* W6, uint8_t* S6, int N, int K, cudaStream_t st) {
  if (N % 32 || K % 64) die("quant_fp8_to_mxf6: N=%d K=%d", N, K);
  const size_t ntiles = (size_t)(N / 8) * (K / 64);
  k_quant_fp8_to_mxf6<<<(unsigned)((ntiles + 7) / 8), 256, 0, st>>>(W8, S8, W6, S6, N, K);
  CUDA_CHECK(cudaGetLastError());
}

// mega21a: gemv_mxf6 PostK dispatch
template <bool PostK>
void gemv_mxf6_impl(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W6, const uint8_t* S6, int N, int K,
                    __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * cfg.mt;
  const bool hi = M > kLowRows;
  const size_t smem = (size_t)cfg.wk * (hi ? kMaxRows : kLowRows) * rows_cta * 4;
  const int ef = dense_weight_ef_fp4();
  switch (cfg.mt) {
    case 1: launch_pdl(hi ? k_gemv_mxf6<1, false, true, PostK> : k_gemv_mxf6<1, false, false, PostK>, dim3(N / rows_cta),
                       dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W6, S6, N, K, 0, y, nullptr,
                       nullptr, cfg.wn, cfg.wk, ef); break;
    case 2: launch_pdl(hi ? k_gemv_mxf6<2, false, true, PostK> : k_gemv_mxf6<2, false, false, PostK>, dim3(N / rows_cta),
                       dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W6, S6, N, K, 0, y, nullptr,
                       nullptr, cfg.wn, cfg.wk, ef); break;
    default: die("gemv_mxf6: mt=%d", cfg.mt);
  }
}

void gemv_mxf6(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W6, const uint8_t* S6, int N, int K,
               __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * cfg.mt;
  if (M < 1 || M > kMaxRows || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 || K % 64 || N % rows_cta)
    die("gemv_mxf6: M=%d N=%d K=%d mt=%d wn=%d wk=%d", M, N, K, cfg.mt, cfg.wn, cfg.wk);
  if (pdl_post_k()) gemv_mxf6_impl<true>(xq, xs, M, W6, S6, N, K, y, cfg, st);
  else gemv_mxf6_impl<false>(xq, xs, M, W6, S6, N, K, y, cfg, st);
}

template <bool PostK>
void gemv_mxf6_woa_impl(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W6, const uint8_t* S6, int N, int K,
                        int group_rows, uint8_t* oq, uint8_t* os, GemvCfg cfg, cudaStream_t st) {
  const bool hi = M > kLowRows;
  const size_t smem = (size_t)cfg.wk * (hi ? kMaxRows : kLowRows) * 32 * 4;
  static const int wave48_woa = getenv("DSGB10_WAVE48_WOA") ? atoi(getenv("DSGB10_WAVE48_WOA")) : 0;
  const int ef = dense_weight_ef_fp4();
  if (wave48_woa == 1 && cfg.mt == 2 && cfg.wn == 2) {
    launch_pdl(hi ? k_gemv_mxf6<4, true, true, PostK> : k_gemv_mxf6<4, true, false, PostK>, dim3(N / 32),
               dim3(32 * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W6, S6, N, K, group_rows, nullptr, oq, os, 1, cfg.wk, ef);
    return;
  }
  if (wave48_woa == 2 && cfg.mt == 2 && cfg.wn == 2) {
    const int ctas = std::min(N / 32, woa_sm_count());
    launch_pdl(hi ? k_gemv_mxf6_woa_p<2, true, PostK> : k_gemv_mxf6_woa_p<2, false, PostK>, dim3(ctas),
               dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W6, S6, N, K, group_rows, oq, os, cfg.wn,
               cfg.wk, ef);
    return;
  }
  switch (cfg.mt) {
    case 1: launch_pdl(hi ? k_gemv_mxf6<1, true, true, PostK> : k_gemv_mxf6<1, true, false, PostK>, dim3(N / 32),
                       dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W6, S6, N, K, group_rows,
                       nullptr, oq, os, cfg.wn, cfg.wk, ef); break;
    case 2: launch_pdl(hi ? k_gemv_mxf6<2, true, true, PostK> : k_gemv_mxf6<2, true, false, PostK>, dim3(N / 32),
                       dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W6, S6, N, K, group_rows,
                       nullptr, oq, os, cfg.wn, cfg.wk, ef); break;
    default: die("gemv_mxf6_woa: mt=%d", cfg.mt);
  }
}

void gemv_mxf6_woa(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W6, const uint8_t* S6, int N, int K,
                   int group_rows, uint8_t* oq, uint8_t* os, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * cfg.mt;
  if (M < 1 || M > kMaxRows || rows_cta != 32 || cfg.wn * cfg.wk > 16 || K % 64 || N % 32 || group_rows % 32)
    die("gemv_mxf6_woa: M=%d N=%d K=%d gr=%d mt=%d wn=%d wk=%d", M, N, K, group_rows, cfg.mt, cfg.wn, cfg.wk);
  if (pdl_post_k()) gemv_mxf6_woa_impl<true>(xq, xs, M, W6, S6, N, K, group_rows, oq, os, cfg, st);
  else gemv_mxf6_woa_impl<false>(xq, xs, M, W6, S6, N, K, group_rows, oq, os, cfg, st);
}

void quant_bf16_l2_to_mxf6_bound(const uint8_t* head_l2, uint8_t* W6, uint8_t* S6, double* acc, int N, int K,
                                 cudaStream_t st) {
  const size_t ntiles = (size_t)(N / 8) * (K / 64);
  k_quant_bf16_l2_to_mxf6_bound<<<(unsigned)((ntiles + 7) / 8), 256, 0, st>>>(head_l2, W6, S6, acc, N, K);
  CUDA_CHECK(cudaGetLastError());
}

void gemv_fp6w_f32(const __nv_bfloat16* x, int M, const uint8_t* W6, const uint8_t* S6, int N, int K, float* yf,
                   GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * cfg.mt;
  if (M < 1 || M > kMaxRows || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 || K % (64 * cfg.wk) || N % rows_cta)
    die("gemv_fp6w_f32: M=%d N=%d K=%d mt=%d wn=%d wk=%d", M, N, K, cfg.mt, cfg.wn, cfg.wk);
  const bool hi = M > kLowRows;
  const size_t smem = (size_t)cfg.wk * (hi ? kMaxRows : kLowRows) * rows_cta * 4;
  switch (cfg.mt) {
    case 1: launch_pdl(hi ? k_gemv_fp6w<1, true> : k_gemv_fp6w<1, false>, dim3(N / rows_cta),
                       dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, x, M, W6, S6, N, K, yf, cfg.wn, cfg.wk); break;
    case 2: launch_pdl(hi ? k_gemv_fp6w<2, true> : k_gemv_fp6w<2, false>, dim3(N / rows_cta),
                       dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, x, M, W6, S6, N, K, yf, cfg.wn, cfg.wk); break;
    default: die("gemv_fp6w_f32: mt=%d", cfg.mt);
  }
}

namespace {
// WAVE34D_GEMM_FP6W_HEAD: 2D-tiled MXFP6 E2M3 weight x BF16 act -> fp32 LM-head GEMM
// (64 vocab cols/CTA, 8 warps = 256t, 2 CTAs/SM, 0 spills, double-buffered sA[2][64][64]).
// Reads the 129.3 MB MXFP6 head ONCE for M <= 64 (MAXG=4) or M <= 128 (MAXG=8).
template <int MAXG>
__global__ void __launch_bounds__(256, 2)
    k_gemm_fp6w_head(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W6,
                     const uint8_t* __restrict__ S6, int N, int K, float* __restrict__ yf) {
  __shared__ __align__(16) __nv_bfloat16 sA[2][64][64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int blk = t >> 1;
  const int n0 = blockIdx.x * 64 + warp * 8;
  const int m0 = blockIdx.y * (MAXG * 16);
  const int m_rem = min(MAXG * 16, M - m0);
  if (m_rem <= 0) { pdl_launch_dependents(); pdl_wait(); return; }
  const int P = K / 64;
  const uint8_t* wbase = W6 + (size_t)(n0 / 8) * P * 384;
  const uint8_t* wlo = wbase + lane * 8;
  const uint8_t* whi = wbase + 256 + lane * 4;
  const uint8_t* srow = S6 + (size_t)(n0 / 8) * P * 16 + g * 2 + blk;

  float c[MAXG][4];
#pragma unroll
  for (int q = 0; q < MAXG; ++q) c[q][0] = c[q][1] = c[q][2] = c[q][3] = 0.f;

  uint2 lo_cur = *reinterpret_cast<const uint2*>(wlo);
  uint32_t hi_cur = __ldg(reinterpret_cast<const uint32_t*>(whi));
  uint32_t s_cur = __ldg(srow);

  pdl_launch_dependents();
  pdl_wait();

  int buf = 0;
  const int sr0 = tid >> 3, sc = (tid & 7) * 8;

  for (int p = 0; p < P; ++p) {
    uint2 lo_nxt = (p + 1 < P) ? *reinterpret_cast<const uint2*>(wlo + (size_t)(p + 1) * 384) : make_uint2(0, 0);
    uint32_t hi_nxt = (p + 1 < P) ? __ldg(reinterpret_cast<const uint32_t*>(whi + (size_t)(p + 1) * 384)) : 0u;
    uint32_t s_nxt = (p + 1 < P) ? (uint32_t)__ldg(srow + (size_t)(p + 1) * 16) : 0u;

    uint32_t wv[8];
    widen16_fp6_e2m3(lo_cur.x, lo_cur.y, hi_cur, s_cur, wv);
    const int k0 = p * 64;
#pragma unroll
    for (int qb = 0; qb < MAXG; qb += 4) {
      if (qb * 16 >= m_rem) break;
      const int lr0 = qb * 16 + sr0;
      const int lr1 = lr0 + 32;
      *reinterpret_cast<uint4*>(&sA[buf][sr0][sc]) =
          (lr0 < m_rem) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)(m0 + lr0) * K + k0 + sc))
                        : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sA[buf][sr0 + 32][sc]) =
          (lr1 < m_rem) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)(m0 + lr1) * K + k0 + sc))
                        : make_uint4(0, 0, 0, 0);
      __syncthreads();
#pragma unroll
      for (int dq = 0; dq < 4; ++dq) {
        const int q = qb + dq;
        if (q < MAXG && q * 16 < m_rem) {
          const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g][16 * t]);
          const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g][16 * t + 8]);
          const uint4 a2 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g + 8][16 * t]);
          const uint4 a3 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g + 8][16 * t + 8]);
          mma_bf16(c[q], a0.x, a2.x, a0.y, a2.y, wv[0], wv[1]);
          mma_bf16(c[q], a0.z, a2.z, a0.w, a2.w, wv[2], wv[3]);
          mma_bf16(c[q], a1.x, a3.x, a1.y, a3.y, wv[4], wv[5]);
          mma_bf16(c[q], a1.z, a3.z, a1.w, a3.w, wv[6], wv[7]);
        }
      }
      buf ^= 1;
    }
    lo_cur = lo_nxt;
    hi_cur = hi_nxt;
    s_cur = s_nxt;
  }

#pragma unroll
  for (int q = 0; q < MAXG; ++q) {
    const int r0 = m0 + q * 16 + g;
    if (r0 < M) {
      yf[(size_t)r0 * N + n0 + 2 * t] = c[q][0];
      yf[(size_t)r0 * N + n0 + 2 * t + 1] = c[q][1];
    }
    const int r1 = r0 + 8;
    if (r1 < M) {
      yf[(size_t)r1 * N + n0 + 2 * t] = c[q][2];
      yf[(size_t)r1 * N + n0 + 2 * t + 1] = c[q][3];
    }
  }
}
}  // namespace

void gemm_fp6w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W6, const uint8_t* S6, int N, int K, float* yf,
                     cudaStream_t st) {
  if (M < 1 || (N & 63) || (K & 63))
    die("gemm_fp6w_f32_p: unsupported M=%d N=%d K=%d", M, N, K);
  const dim3 blk(256);
  if (M <= 64)       launch_pdl(k_gemm_fp6w_head<4>, dim3(N / 64, 1), blk, 0, st, true, x, M, W6, S6, N, K, yf);
  else if (M <= 128) launch_pdl(k_gemm_fp6w_head<8>, dim3(N / 64, 1), blk, 0, st, true, x, M, W6, S6, N, K, yf);
  else               launch_pdl(k_gemm_fp6w_head<8>, dim3(N / 64, (M + 127) / 128), blk, 0, st, true, x, M, W6, S6, N, K, yf);
}


}  // namespace dsk
