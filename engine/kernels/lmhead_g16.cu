// WAVE36B_LMHEAD_G16_CU
// Two-plane 4-bit group-16 exact 0-ULP certified LM head (knapcio/ds41-fast) + DSPARK_HEAD_G16 A1 GEMM.
// Every kernel is engineered for STACK: 0, LOCAL: 0 on sm_121a (CUDA 13.5).
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/lmhead_g16.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <vector>

namespace dsk {
namespace lmhead_g16 {

namespace {

constexpr int kXRow = kHidden / 8;  // 640 uint4 per BF16 row

template <int MT> inline constexpr int kTiles = (MT <= 16) ? 1 : (MT / 16);
template <int MT> inline constexpr int kFragWords = (MT == 8) ? 2 : 4;
template <int MT> inline constexpr int kXParts = (MT == 8) ? 1 : (MT == 16) ? 2 : (MT == 32) ? 5 : 10;
template <int MT> inline constexpr size_t kXSmem = static_cast<size_t>(kHidden) * 2 * MT / kXParts<MT>;
template <int MT> using RowMask = std::conditional_t<(MT <= 16), uint32_t, uint64_t>;

// ---- bit-identical sampling helpers matching model/ops.h & kernels/gemv16.cu -------------------
__device__ __forceinline__ uint64_t g16_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
__device__ __forceinline__ float g16_gumbel_noise(uint64_t h) {
  const float v = fminf(((float)(h >> 32) + 0.5f) * (1.0f / 4294967296.0f), 0.99999994f);
  return -logf(-log1pf(-v));
}
__device__ __forceinline__ float g16_score(float y, const RowMeta& rm, int gid) {
  if (rm.flags & kRowFlagGumbel) {
    return y * rm.invT + g16_gumbel_noise(g16_mix64(rm.gumbel_base + (uint64_t)(uint32_t)gid * 0xD1B54A32D192ED03ull));
  }
  return y;
}
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;  // NaN never wins seed selection
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ uint4 ld_u4_pol(const uint4* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
#else
  (void)pol;
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   *reinterpret_cast<const __nv_bfloat162*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// ---- BF16X / raw L2 single-row step loader (exact match to kernels/gemv16.cu) ------------------
__host__ __device__ constexpr size_t g16_bf16x_raw_off(size_t T) { return (T * 388 + 255) & ~(size_t)255; }

template <uint32_t M>
__device__ __forceinline__ uint32_t g16_mad_imm(uint32_t a, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M), "r"(c));
  return d;
}

__device__ __forceinline__ uint4 g16_bf16x_dec(uint32_t s0, uint32_t s1, uint32_t e, uint32_t hb) {
  const uint32_t e2 = e >> 8;
  uint4 o;
  o.x = (__byte_perm(s0, 0, 0x1100) & 0x807F807Fu) | g16_mad_imm<128>(e & 0x000F000Fu, hb);
  o.y = (__byte_perm(s0, 0, 0x3322) & 0x807F807Fu) | g16_mad_imm<8>(e & 0x00F000F0u, hb);
  o.z = (__byte_perm(s1, 0, 0x1100) & 0x807F807Fu) | g16_mad_imm<128>(e2 & 0x000F000Fu, hb);
  o.w = (__byte_perm(s1, 0, 0x3322) & 0x807F807Fu) | g16_mad_imm<8>(e2 & 0x00F000F0u, hb);
  return o;
}

template <bool CODED>
__device__ __forceinline__ uint4 load_bf16_row_step(const uint8_t* __restrict__ W, size_t T, int v, int p, int t) {
  if (v < 0) return make_uint4(0u, 0u, 0u, 0u);
  const int n8 = v >> 3;
  const int lane_v = ((v & 7) << 2) | t;
  const size_t tile = static_cast<size_t>(n8) * kBlocks + p;
  if constexpr (CODED) {
    const uint32_t h = __ldg(reinterpret_cast<const uint32_t*>(W + T * 384) + tile);
    if (static_cast<int32_t>(h) < 0) {
      const size_t r = static_cast<size_t>(h & 0x7FFFFFFFu);
      return __ldg(reinterpret_cast<const uint4*>(W + g16_bf16x_raw_off(T) + r * 512 + lane_v * 16));
    }
    const uint2 s01 = __ldg(reinterpret_cast<const uint2*>(W + tile * 256 + lane_v * 8));
    const uint32_t e = __ldg(reinterpret_cast<const uint32_t*>(W + T * 256 + tile * 128 + lane_v * 4));
    return g16_bf16x_dec(s01.x, s01.y, e, h);
  } else {
    (void)T;
    return __ldg(reinterpret_cast<const uint4*>(W + tile * 512 + lane_v * 16));
  }
}

__device__ __forceinline__ void store_empty_head_part(HeadCtaPart* dst_part) {
  uint4* dst = reinterpret_cast<uint4*>(dst_part);
  dst[0] = make_uint4(__float_as_uint(-INFINITY), (uint32_t)INT_MAX, 0u, __float_as_uint(-INFINITY));
  dst[1] = make_uint4((uint32_t)INT_MAX, 0u, 0u, 0u);
}

// ---- Boot-time encoder (STACK: 0, LOCAL: 0 via in-place 16-weight unrolled groups) -------------
__device__ __forceinline__ uint8_t encode_group16_inplace(float (&w)[16], int g, uint32_t (&words)[4], double& r_sq) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(w[i]));
  const uint32_t need = f32_bits(amax * (1.0f / 18.0f));
  int top = static_cast<int>(need >> 20) - static_cast<int>(kScaleBase >> 4) + ((need & 0xFFFFFu) != 0u ? 1 : 0);
  top = top < 0 ? 0 : (top > 255 ? 255 : top);
  uint32_t best = static_cast<uint32_t>(top);
  float best_err = INFINITY;
  for (int code = top; code >= 0 && code >= top - 8; --code) {
    const float s = scale_f32(static_cast<uint32_t>(code));
    const float inv = 1.0f / s;
    float err = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float a = fabsf(w[i]) * inv;
      const float d = a - level_f32(nearest_level(a));
      err = fmaf(d, d, err);
    }
    err *= s * s;
    if (err < best_err) {
      best_err = err;
      best = static_cast<uint32_t>(code);
    }
  }
  const float s = scale_f32(best);
  const float inv = 1.0f / s;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint32_t lv = nearest_level(fabsf(w[i]) * inv);
    const uint32_t neg = w[i] < 0.0f ? 1u : 0u;
    const float q = level_f32(lv) * s;
    const float r = w[i] - (neg ? -q : q);
    w[i] = r;
    r_sq += static_cast<double>(r) * static_cast<double>(r);
    words[(i >> 1) & 3] |= pack_weight(2 * g + (i >> 3), i & 1, lv, neg);
  }
  return static_cast<uint8_t>(best);
}

__global__ void __launch_bounds__(160)
    k_g16_encode_l2(const uint8_t* __restrict__ head_l2, uint8_t* __restrict__ a1, uint8_t* __restrict__ a2,
                    float* __restrict__ b1, float* __restrict__ b2) {
  __shared__ double sm[kBlocks][3];
  const int v = blockIdx.x;
  const int b = threadIdx.x;  // 0..159 (32 columns per thread)
  const int s = b >> 3;
  const int j = (b >> 2) & 1;
  const int word = b & 3;
  const int c = v & 7;

  // L2 layout: [N/8][K/32][8][32] bf16 -> row v block b is 64 contiguous bytes!
  const size_t l2_tile = static_cast<size_t>(v >> 3) * kBlocks + b;
  const uint4* src4 = reinterpret_cast<const uint4*>(head_l2 + l2_tile * 512 + c * 64);

  uint32_t words1[4] = {0u, 0u, 0u, 0u};
  uint32_t words2[4] = {0u, 0u, 0u, 0u};
  uint8_t sc1[2] = {0u, 0u};
  uint8_t sc2[2] = {0u, 0u};
  double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0;

#pragma unroll
  for (int g = 0; g < 2; ++g) {
    const uint4 u0 = src4[2 * g];
    const uint4 u1 = src4[2 * g + 1];
    float w[16];
    w[0] = bf16_lo(u0.x); w[1] = bf16_hi(u0.x);
    w[2] = bf16_lo(u0.y); w[3] = bf16_hi(u0.y);
    w[4] = bf16_lo(u0.z); w[5] = bf16_hi(u0.z);
    w[6] = bf16_lo(u0.w); w[7] = bf16_hi(u0.w);
    w[8] = bf16_lo(u1.x); w[9] = bf16_hi(u1.x);
    w[10] = bf16_lo(u1.y); w[11] = bf16_hi(u1.y);
    w[12] = bf16_lo(u1.z); w[13] = bf16_hi(u1.z);
    w[14] = bf16_lo(u1.w); w[15] = bf16_hi(u1.w);
#pragma unroll
    for (int i = 0; i < 16; ++i) sum0 += static_cast<double>(w[i]) * static_cast<double>(w[i]);
    sc1[g] = encode_group16_inplace(w, g, words1, sum1);
    sc2[g] = encode_group16_inplace(w, g, words2, sum2);
  }

  uint8_t* tile = a1 + static_cast<size_t>(v >> 3) * kTileBytes;
  uint8_t* row = a2 + static_cast<size_t>(v) * kRowBytes;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    reinterpret_cast<uint32_t*>(tile + tile_nibble_offset(c, s, j, t))[word] = words1[t];
    reinterpret_cast<uint32_t*>(row + row_nibble_offset(s, j, t))[word] = words2[t];
  }
  tile[tile_scale_offset(c, s) + (b & 7) * 2 + 0] = sc1[0];
  tile[tile_scale_offset(c, s) + (b & 7) * 2 + 1] = sc1[1];
  row[row_scale_offset(s) + (b & 7) * 2 + 0] = sc2[0];
  row[row_scale_offset(s) + (b & 7) * 2 + 1] = sc2[1];

  sm[b][0] = sum0;
  sm[b][1] = sum1;
  sm[b][2] = sum2;
  __syncthreads();
  if (b == 0) {
    double t0 = sm[0][0], t1 = sm[0][1], t2 = sm[0][2];
    for (int k = 1; k < kBlocks; ++k) {
      t0 += sm[k][0];
      t1 += sm[k][1];
      t2 += sm[k][2];
    }
    const double wn = sqrt(t0), n1 = sqrt(t1), n2 = sqrt(t2);
    const bool ok = isfinite(wn) && isfinite(n1) && isfinite(n2);
    b1[v] = ok ? row_bound1(wn, n1) : INFINITY;
    b2[v] = ok ? row_bound2(wn, n1, n2) : INFINITY;
  }
}

// ---- 4-bit Plane Scanners (Stage 1 A1, Stage 2 A2, standalone DSPARK A1 GEMM) ------------------
struct Chunk {
  uint4 scale;
  uint4 nib[2];
};

struct CoarsePlane {
  const uint8_t* plane;
  const uint8_t* base = nullptr;
  __device__ __forceinline__ void open(int group, int) {
    base = plane + static_cast<size_t>(group) * kTileBytes;
  }
  __device__ __forceinline__ void load(Chunk& q, int s, int c, int t, uint64_t pol) const {
    q.scale = ld_u4_pol(reinterpret_cast<const uint4*>(base + tile_scale_offset(c, s)), pol);
    q.nib[0] = ld_u4_pol(reinterpret_cast<const uint4*>(base + tile_nibble_offset(c, s, 0, t)), pol);
    q.nib[1] = ld_u4_pol(reinterpret_cast<const uint4*>(base + tile_nibble_offset(c, s, 1, t)), pol);
  }
};

struct ResidualPlane {
  const uint8_t* plane;
  const int32_t* ids;
  int n;
  const uint8_t* base = nullptr;
  __device__ __forceinline__ void open(int group, int c) {
    base = plane + static_cast<size_t>(ids[min(group * 8 + c, n - 1)]) * kRowBytes;
  }
  __device__ __forceinline__ void load(Chunk& q, int s, int, int t, uint64_t pol) const {
    q.scale = ld_u4_pol(reinterpret_cast<const uint4*>(base + row_scale_offset(s)), pol);
    q.nib[0] = ld_u4_pol(reinterpret_cast<const uint4*>(base + row_nibble_offset(s, 0, t)), pol);
    q.nib[1] = ld_u4_pol(reinterpret_cast<const uint4*>(base + row_nibble_offset(s, 1, t)), pol);
  }
};

template <int MT>
__device__ __forceinline__ void mma_chunk(const Chunk& q, const uint32_t* xf, float (&d)[kTiles<MT>][4]) {
  constexpr int WORDS = kFragWords<MT>;
  constexpr int TILES = kTiles<MT>;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const uint4 n = q.nib[w >> 2];
    const uint32_t word = (w & 3) == 0 ? n.x : (w & 3) == 1 ? n.y : (w & 3) == 2 ? n.z : n.w;
    const uint32_t sc = (w >> 1) == 0 ? q.scale.x : (w >> 1) == 1 ? q.scale.y : (w >> 1) == 2 ? q.scale.z : q.scale.w;
    uint32_t p0, p1, p2, p3;
    unpack_word(word, p0, p1, p2, p3);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int step = 2 * w + e;
      const uint32_t s = scale_bf16x2((sc >> (8 * (step & 3))) & 0xFFu);
      const uint32_t b0 = mul_bf16x2(e == 0 ? p0 : p2, s);
      const uint32_t b1 = mul_bf16x2(e == 0 ? p1 : p3, s);
#pragma unroll
      for (int j = 0; j < TILES; ++j) {
        const uint32_t* x = xf + (step * TILES + j) * 32 * WORDS;
        if constexpr (WORDS == 2) {
          const uint2 a = *reinterpret_cast<const uint2*>(x);
          mma_bf16(d[j], a.x, 0u, a.y, 0u, b0, b1);
        } else {
          const uint4 a = *reinterpret_cast<const uint4*>(x);
          mma_bf16(d[j], a.x, a.y, a.z, a.w, b0, b1);
        }
      }
    }
  }
}

template <int MT, int DEPTH, bool WAIT, class Plane, class Emit>
__device__ __forceinline__ void scan_groups(Plane plane, const uint4* X, int M, int groups, Emit emit) {
  constexpr int WORDS = kFragWords<MT>;
  constexpr int TILES = kTiles<MT>;
  constexpr int PARTS = kXParts<MT>;
  constexpr int CHUNKS = kSupers / PARTS;
  static_assert(kSupers % PARTS == 0 && CHUNKS % DEPTH == 0, "scan_groups");
  extern __shared__ __align__(16) uint32_t xf[];
  const int tid = threadIdx.x, lane = tid & 31, c = lane >> 2, t = lane & 3, threads = blockDim.x;
  const int stride = (threads >> 5) * gridDim.x;
  const uint64_t pol = l2_evict_first_pol();

  int group = (tid >> 5) * gridDim.x + blockIdx.x;
  int next = group, next_s = 0;
  Chunk q[DEPTH];
  if (next < groups) plane.open(next, c);
  auto fetch = [&](Chunk& slot) {
    if (next < groups) plane.load(slot, next_s, c, t, pol);
    if (++next_s == kSupers) {
      next_s = 0;
      next += stride;
      if (next < groups) plane.open(next, c);
    }
  };
#pragma unroll
  for (int i = 0; i < DEPTH; ++i) fetch(q[i]);
  if constexpr (WAIT) pdl_wait();

  auto load_x = [&](int part) {
    constexpr int PER_ROW = kXRow / PARTS;
    const int n = M * PER_ROW;
    for (int i = tid; i < n; i += 4 * threads) {
      uint4 v0, v1, v2, v3;
      const int j0 = i;
      const int j1 = i + threads;
      const int j2 = i + 2 * threads;
      const int j3 = i + 3 * threads;
      if (j0 < n) v0 = __ldg(X + (j0 / PER_ROW) * kXRow + part * PER_ROW + j0 % PER_ROW);
      if (j1 < n) v1 = __ldg(X + (j1 / PER_ROW) * kXRow + part * PER_ROW + j1 % PER_ROW);
      if (j2 < n) v2 = __ldg(X + (j2 / PER_ROW) * kXRow + part * PER_ROW + j2 % PER_ROW);
      if (j3 < n) v3 = __ldg(X + (j3 / PER_ROW) * kXRow + part * PER_ROW + j3 % PER_ROW);
      auto st = [&](int j, const uint4& v) {
        const int m = j / PER_ROW, k = j % PER_ROW;
        uint32_t* dst = xf + (TILES == 1 ? xfrag_index(WORDS, m, k >> 1, k & 1, 0)
                                         : xfrag_index(WORDS, m & 15, (k >> 1) * TILES + (m >> 4), k & 1, 0));
        dst[0] = v.x;
        dst[WORDS] = v.y;
        dst[2 * WORDS] = v.z;
        dst[3 * WORDS] = v.w;
      };
      if (j0 < n) st(j0, v0);
      if (j1 < n) st(j1, v1);
      if (j2 < n) st(j2, v2);
      if (j3 < n) st(j3, v3);
    }
  };
  load_x(0);
  __syncthreads();

  const int rounds = (groups + stride - 1) / stride;
  for (int r = 0; r < rounds; ++r, group += stride) {
    const bool active = group < groups;
    if constexpr (PARTS == 1) {
      if (!active) break;
    } else {
      if (r * stride + static_cast<int>(blockIdx.x) >= groups) break;
    }
    float d[TILES][4];
#pragma unroll
    for (int j = 0; j < TILES; ++j) d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.0f;
    for (int part = 0; part < PARTS; ++part) {
      if constexpr (PARTS > 1) {
        if (r + part > 0) {
          __syncthreads();
          load_x(part);
          __syncthreads();
        }
      }
      if (!active) continue;
      for (int s = 0; s < CHUNKS; s += DEPTH) {
#pragma unroll
        for (int i = 0; i < DEPTH; ++i) {
          mma_chunk<MT>(q[i], xf + ((s + i) * 16 * TILES * 32 + lane) * WORDS, d);
          fetch(q[i]);
        }
      }
    }
    if (active) emit(group, d);
  }
}

// ---- Stage 1: A1 scan + upper bounds + per-warp best seed candidates ---------------------------
template <int MT>
__global__ void __launch_bounds__(kScanWarps * 32, 1)
    k_g16_stage1(const uint4* __restrict__ X, const uint8_t* __restrict__ a1, const float* __restrict__ b1,
                 const RowMeta* __restrict__ meta, int vocab0, int V, float* __restrict__ y1, float* __restrict__ ub1,
                 uint64_t* __restrict__ cand_u64, int M) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  uint64_t best[MT / 8];
#pragma unroll
  for (int h = 0; h < MT / 8; ++h) best[h] = 0ull;

  scan_groups<MT, 2, true>(CoarsePlane{a1}, X, M, V / kTileRows, [&](int tile, const float (&d)[kTiles<MT>][4]) {
    const int v0 = tile * kTileRows + 2 * t;
    const float bv0 = __ldg(b1 + v0);
    const float bv1 = __ldg(b1 + v0 + 1);
#pragma unroll
    for (int h = 0; h < MT / 8; ++h) {
      const int m = g + 8 * h;
      if (m < M) {
        const RowMeta rm = meta[m];
        const float y0 = d[h >> 1][2 * (h & 1) + 0];
        const float y1v = d[h >> 1][2 * (h & 1) + 1];
        const size_t base = static_cast<size_t>(m) * V + v0;
        y1[base] = y0;
        y1[base + 1] = y1v;

        const float sc0 = g16_score(y0, rm, vocab0 + v0);
        const float sc1 = g16_score(y1v, rm, vocab0 + v0 + 1);
        const float rad0 = rm.nscale * bv0 + rm.eps + 1e-5f * fabsf(sc0);
        const float rad1 = rm.nscale * bv1 + rm.eps + 1e-5f * fabsf(sc1);
        const float u0 = (isfinite(y0) && isfinite(rad0)) ? (sc0 + rad0) : INFINITY;
        const float u1 = (isfinite(y1v) && isfinite(rad1)) ? (sc1 + rad1) : INFINITY;
        ub1[base] = u0;
        ub1[base + 1] = u1;

        const uint64_t k0 = (static_cast<uint64_t>(f32_to_ordered_u32(sc0)) << 32) | static_cast<uint32_t>(v0);
        const uint64_t k1 = (static_cast<uint64_t>(f32_to_ordered_u32(sc1)) << 32) | static_cast<uint32_t>(v0 + 1);
        if (k0 > best[h]) best[h] = k0;
        if (k1 > best[h]) best[h] = k1;
      }
    }
  });

  const int warp = (threadIdx.x >> 5) * gridDim.x + blockIdx.x;
  const int warps = kScanWarps * gridDim.x;
#pragma unroll
  for (int h = 0; h < MT / 8; ++h) {
    uint64_t bk = best[h];
    uint64_t o1 = __shfl_xor_sync(0xFFFFFFFFu, bk, 1);
    if (o1 > bk) bk = o1;
    uint64_t o2 = __shfl_xor_sync(0xFFFFFFFFu, bk, 2);
    if (o2 > bk) bk = o2;
    if (t == 0 && g + 8 * h < M) cand_u64[static_cast<size_t>(g + 8 * h) * warps + warp] = bk;
  }
  pdl_launch_dependents();
}

// ---- Stage 1b: Exact top-8 BF16/BF16X seeds (chead wk=16 0-ULP accumulation order) -------------
template <bool CODED>
__global__ void __launch_bounds__(512, 1)
    k_g16_seed(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ head, int V, int vocab0,
               const RowMeta* __restrict__ meta, const uint64_t* __restrict__ cand_u64, int n_cand,
               ArgMax* __restrict__ cand_out) {
  __shared__ uint64_t s_best[16];
  __shared__ int32_t sm_id[kSeeds];
  __shared__ float red[16][kSeeds];
  __shared__ float sm_score[kSeeds];

  pdl_wait();
  const int m = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const uint64_t* crow = cand_u64 + static_cast<size_t>(m) * n_cand;

  // Select top-8 distinct candidate vocab ids from cand_u64.
  uint64_t ceiling = 0xFFFFFFFFFFFFFFFFull;
  for (int k = 0; k < kSeeds; ++k) {
    uint64_t bk = 0ull;
    for (int i = tid; i < n_cand; i += 512) {
      const uint64_t v = crow[i];
      if (v > bk && v < ceiling) bk = v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const uint64_t ov = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
      if (ov > bk) bk = ov;
    }
    if (lane == 0) s_best[warp] = bk;
    __syncthreads();
    uint64_t topk = 0ull;
#pragma unroll
    for (int w = 0; w < 16; ++w) {
      if (s_best[w] > topk) topk = s_best[w];
    }
    if (tid == 0) sm_id[k] = (topk > 0ull) ? static_cast<int32_t>(topk & 0xFFFFFFFFu) : -1;
    ceiling = topk;
    __syncthreads();
  }

  // Exact BF16/BF16X dot product of row m with sm_id[0..7] in exact chead wk=16 order.
  const size_t T = static_cast<size_t>(V >> 3) * kBlocks;
  const int vid = sm_id[g];
  const int p0 = warp * 10;
  const __nv_bfloat16* xrow = x + static_cast<size_t>(m) * kHidden + 8 * t;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  for (int p = p0; p < p0 + 10; ++p) {
    const uint4 w = load_bf16_row_step<CODED>(head, T, vid, p, t);
    const uint4 a = (g == 0) ? __ldg(reinterpret_cast<const uint4*>(xrow + p * 32)) : make_uint4(0u, 0u, 0u, 0u);
    mma_bf16(c, a.x, 0u, a.y, 0u, w.x, w.y);
    mma_bf16(c, a.z, 0u, a.w, 0u, w.z, w.w);
  }
  if (g == 0) {
    red[warp][2 * t] = c[0];
    red[warp][2 * t + 1] = c[1];
  }
  __syncthreads();

  if (tid < kSeeds) {
    const int id = sm_id[tid];
    float sc = -INFINITY;
    if (id >= 0) {
      float y = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) y += red[j][tid];
      if (isfinite(y)) sc = g16_score(y, meta[m], vocab0 + id);
    }
    sm_score[tid] = sc;
  }
  __syncthreads();

  if (tid == 0) {
    float best_s = -INFINITY;
    int best_i = INT_MAX;
#pragma unroll
    for (int k = 0; k < kSeeds; ++k) {
      const int id = sm_id[k];
      if (id >= 0) {
        const float s = sm_score[k];
        const int gid = vocab0 + id;
        if (s > best_s || (s == best_s && gid < best_i)) {
          best_s = s;
          best_i = gid;
        }
      }
    }
    cand_out[m] = ArgMax{best_s, best_i};
  }
  pdl_launch_dependents();
}

// ---- Stage 1d: Filter Stage-1 survivors using global exact seed threshold ----------------------
template <int MT>
__global__ void __launch_bounds__(256)
    k_g16_filter(const float* __restrict__ y1, const float* __restrict__ ub1, const RowMeta* __restrict__ meta,
                 const ArgMax* __restrict__ gcand, int M, int V, int32_t* __restrict__ ids1,
                 RowMask<MT>* __restrict__ masks1, int32_t* __restrict__ n_surv, float* __restrict__ logits,
                 uint32_t* __restrict__ stats, int force, bool relax_ok, bool write_logits) {
  __shared__ float s_thresh[MT];
  __shared__ int32_t s_draft[MT];
  __shared__ uint8_t s_all[MT];
  __shared__ uint8_t s_rel[MT];

  pdl_wait();
  const int tid = threadIdx.x, lane = tid & 31;
  const int v = blockIdx.x * 256 + tid;
  const bool forced = (force > 0) && stats && (stats[0] % static_cast<uint32_t>(force) == 0u);
  if (blockIdx.x == 0 && tid == 0 && forced && stats) stats[6] += 1u;
  if (tid < M) {
    const float th = gcand[tid].v;
    const RowMeta rm = meta[tid];
    s_thresh[tid] = th;
    s_draft[tid] = rm.draft_col;
    const bool fin = (rm.flags & kRowFlagFiniteOk) != 0u;
    s_all[tid] = (forced || !(fabsf(th) < INFINITY) || !fin) ? 1u : 0u;
    s_rel[tid] = (relax_ok && !(rm.flags & kRowFlagGumbel)) ? 1u : 0u;
  }
  __syncthreads();

  RowMask<MT> mask = 0;
  if (v < V) {
    for (int m = 0; m < M; ++m) {
      const size_t idx = static_cast<size_t>(m) * V + v;
      if (write_logits) logits[idx] = s_rel[m] ? y1[idx] : -INFINITY;
      if (s_all[m] || v == s_draft[m] || !(ub1[idx] < s_thresh[m])) {
        mask |= (static_cast<RowMask<MT>>(1) << m);
      }
    }
  }
  const unsigned active = __ballot_sync(0xFFFFFFFFu, mask != 0);
  if (active != 0u) {
    const int first = __ffs(static_cast<int>(active)) - 1;
    int slot = (lane == first) ? atomicAdd(n_surv, __popc(active)) : 0;
    slot = __shfl_sync(0xFFFFFFFFu, slot, first) + __popc(active & ((1u << lane) - 1u));
    if (mask != 0) {
      ids1[slot] = v;
      masks1[slot] = mask;
    }
  }
  pdl_launch_dependents();
}

// ---- Stage 2: A2 residual plane scan on Stage-1 survivors --------------------------------------
template <int MT> struct Keep {
  uint64_t rows[2] = {0ull, 0ull};
  __device__ __forceinline__ void add(int m, int e) { rows[e] |= (1ull << m); }
  __device__ __forceinline__ void merge(int off) {
    rows[0] |= __shfl_xor_sync(0xFFFFFFFFu, rows[0], off);
    rows[1] |= __shfl_xor_sync(0xFFFFFFFFu, rows[1], off);
  }
  __device__ __forceinline__ uint64_t get(int e) const { return rows[e]; }
};
struct Keep16 {
  uint32_t rows = 0u;
  __device__ __forceinline__ void add(int m, int e) { rows |= (1u << (m + 16 * e)); }
  __device__ __forceinline__ void merge(int off) { rows |= __shfl_xor_sync(0xFFFFFFFFu, rows, off); }
  __device__ __forceinline__ uint32_t get(int e) const { return (rows >> (16 * e)) & 0xFFFFu; }
};
template <> struct Keep<8> : Keep16 {};
template <> struct Keep<16> : Keep16 {};

template <int MT>
__global__ void __launch_bounds__(512, 1)
    k_g16_stage2(const uint4* __restrict__ X, const uint8_t* __restrict__ a2, const float* __restrict__ b2,
                 const RowMeta* __restrict__ meta, int vocab0, int V, const float* __restrict__ y1,
                 const ArgMax* __restrict__ gcand, const int32_t* __restrict__ ids1,
                 const RowMask<MT>* __restrict__ masks1, int32_t* __restrict__ n_surv, int32_t* __restrict__ ids2,
                 RowMask<MT>* __restrict__ masks2, int M, const uint32_t* __restrict__ stats, int force) {
  pdl_wait();
  const int n = n_surv[0];
  if (n <= 0) {
    pdl_launch_dependents();
    return;
  }
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const bool forced = (force > 0) && stats && (stats[0] % static_cast<uint32_t>(force) == 0u);

  scan_groups<MT, 2, false>(ResidualPlane{a2, ids1, n}, X, M, (n + 7) / 8,
                            [&](int group, const float (&d)[kTiles<MT>][4]) {
                              Keep<MT> keep;
                              const int i0 = group * 8 + 2 * t;
                              const int i1 = i0 + 1;
                              const RowMask<MT> mk0 = (i0 < n) ? masks1[i0] : 0;
                              const RowMask<MT> mk1 = (i1 < n) ? masks1[i1] : 0;
                              const int v0 = (i0 < n) ? ids1[i0] : 0;
                              const int v1 = (i1 < n) ? ids1[i1] : 0;
                              const float bv0 = (i0 < n) ? __ldg(b2 + v0) : 0.f;
                              const float bv1 = (i1 < n) ? __ldg(b2 + v1) : 0.f;
#pragma unroll
                              for (int h = 0; h < MT / 8; ++h) {
                                const int m = g + 8 * h;
                                if (m < M) {
                                  const RowMeta rm = meta[m];
                                  const float th = gcand[m].v;
                                  const bool row_all =
                                      forced || !(fabsf(th) < INFINITY) || ((rm.flags & kRowFlagFiniteOk) == 0u);
                                  if ((mk0 >> m) & 1) {
                                    const float y = y1[static_cast<size_t>(m) * V + v0] + d[h >> 1][2 * (h & 1) + 0];
                                    const float sc = g16_score(y, rm, vocab0 + v0);
                                    const float rad = rm.nscale * bv0 + rm.eps + 1e-5f * fabsf(sc);
                                    const float ub = (isfinite(y) && isfinite(rad)) ? (sc + rad) : INFINITY;
                                    if (row_all || v0 == rm.draft_col || !(ub < th)) keep.add(m, 0);
                                  }
                                  if ((mk1 >> m) & 1) {
                                    const float y = y1[static_cast<size_t>(m) * V + v1] + d[h >> 1][2 * (h & 1) + 1];
                                    const float sc = g16_score(y, rm, vocab0 + v1);
                                    const float rad = rm.nscale * bv1 + rm.eps + 1e-5f * fabsf(sc);
                                    const float ub = (isfinite(y) && isfinite(rad)) ? (sc + rad) : INFINITY;
                                    if (row_all || v1 == rm.draft_col || !(ub < th)) keep.add(m, 1);
                                  }
                                }
                              }
#pragma unroll
                              for (int off = 4; off < 32; off <<= 1) keep.merge(off);
                              if (g == 0) {
                                const auto m0 = keep.get(0);
                                if (m0 != 0) {
                                  const int slot = atomicAdd(n_surv + 1, 1);
                                  ids2[slot] = v0;
                                  masks2[slot] = static_cast<RowMask<MT>>(m0);
                                }
                                const auto m1 = keep.get(1);
                                if (m1 != 0) {
                                  const int slot = atomicAdd(n_surv + 1, 1);
                                  ids2[slot] = v1;
                                  masks2[slot] = static_cast<RowMask<MT>>(m1);
                                }
                              }
                            });
  pdl_launch_dependents();
}

// ---- Stage 3: Exact individual-row BF16/BF16X rescore (chead wk=16 0-ULP order!) ---------------
template <int MT, bool CODED>
__global__ void __launch_bounds__(512, 1)
    k_g16_exact(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ head, int V, int M,
                const RowMeta* __restrict__ meta, const int32_t* __restrict__ ids2,
                const RowMask<MT>* __restrict__ masks2, const int32_t* __restrict__ n_surv,
                float* __restrict__ surv_logits, float* __restrict__ logits, uint32_t* __restrict__ stats,
                bool write_logits) {
  constexpr int TILES = kTiles<MT>;
  __shared__ int32_t sm_id[8];
  __shared__ uint64_t sm_mask[8];
  __shared__ float red[16][16][8];  // 8 KB static SMEM

  pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n2 = n_surv[1];
  if (blockIdx.x == 0 && tid == 0 && stats) {
    stats[3] += static_cast<uint32_t>(n2);
    if (static_cast<uint32_t>(n2) > stats[5]) stats[5] = static_cast<uint32_t>(n2);
  }
  if (n2 <= 0) {
    pdl_launch_dependents();
    return;
  }

  const size_t T = static_cast<size_t>(V >> 3) * kBlocks;
  const int p0 = warp * 10;

  for (int first = blockIdx.x * 8; first < n2; first += gridDim.x * 8) {
    if (tid < 8) {
      const int idx = first + tid;
      sm_id[tid] = (idx < n2) ? ids2[idx] : -1;
      sm_mask[tid] = (idx < n2) ? static_cast<uint64_t>(masks2[idx]) : 0ull;
    }
    __syncthreads();

    const int vid = sm_id[g];
    float c[TILES][4];
#pragma unroll
    for (int ti = 0; ti < TILES; ++ti) c[ti][0] = c[ti][1] = c[ti][2] = c[ti][3] = 0.f;

    for (int p = p0; p < p0 + 10; ++p) {
      const uint4 w = load_bf16_row_step<CODED>(head, T, vid, p, t);
#pragma unroll
      for (int ti = 0; ti < TILES; ++ti) {
        const int r0 = ti * 16 + g;
        const int r1 = r0 + 8;
        const uint4 a0 = (r0 < M) ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0) * kHidden + p * 32 + 8 * t))
                                  : make_uint4(0u, 0u, 0u, 0u);
        uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (MT > 8) {
          if (r1 < M) a1 = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r1) * kHidden + p * 32 + 8 * t));
        }
        mma_bf16(c[ti], a0.x, a1.x, a0.y, a1.y, w.x, w.y);
        mma_bf16(c[ti], a0.z, a1.z, a0.w, a1.w, w.z, w.w);
      }
    }

#pragma unroll
    for (int ti = 0; ti < TILES; ++ti) {
      if (ti * 16 >= M) break;
      red[warp][g][2 * t] = c[ti][0];
      red[warp][g][2 * t + 1] = c[ti][1];
      if constexpr (MT > 8) {
        red[warp][g + 8][2 * t] = c[ti][2];
        red[warp][g + 8][2 * t + 1] = c[ti][3];
      }
      __syncthreads();
      if (tid < 128) {
        const int mr = tid >> 3;
        const int col = tid & 7;
        const int m = ti * 16 + mr;
        const int cid = sm_id[col];
        if (m < M && cid >= 0 && ((sm_mask[col] >> m) & 1ull)) {
          float v = 0.f;
#pragma unroll
          for (int j = 0; j < 16; ++j) v += red[j][mr][col];
          if (surv_logits) surv_logits[static_cast<size_t>(first + col) * kMaxRows + m] = v;
          if (write_logits || cid == meta[m].draft_col) logits[static_cast<size_t>(m) * V + cid] = v;
        }
      }
      __syncthreads();
    }
  }
  pdl_launch_dependents();
}

// ---- Stage 4 (optional HEAD_FUSED_RED): emit exact survivor HeadCtaPart into L2 ----------------
template <int MT>
__global__ void __launch_bounds__(256)
    k_g16_hred_finalize(const float* __restrict__ surv_logits, const int32_t* __restrict__ ids2,
                        const RowMask<MT>* __restrict__ masks2, const int32_t* __restrict__ n_surv,
                        HeadRedArgs hred, int hred_ctas, int V, float* __restrict__ logits) {
  __shared__ float s_m[8], s_z[8], s_gv[8], s_gl[8];
  __shared__ int32_t s_mi[8], s_gi[8];

  pdl_wait();
  const int m = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n2 = n_surv[1];
  const HeadRowInfo ri = hred.info[hred.row_off + m];
  HeadCtaPart* dst_row = hred.part + static_cast<size_t>(hred.row_off + m) * hred_ctas;

  if (!(ri.flags & kHeadRowActive) || n2 <= 0) {
    for (int c = tid; c < hred_ctas; c += 256) store_empty_head_part(dst_row + c);
    pdl_launch_dependents();
    return;
  }

  // Zero slots 1..hred_ctas-1 in L2 (slot 0 gets the exact reduced survivor summary).
  for (int c = tid + 1; c < hred_ctas; c += 256) store_empty_head_part(dst_row + c);

  const bool do_gum = (ri.flags & kHeadRowGumbel) != 0u;
  const bool wr_log = (ri.flags & kHeadRowWriteLogits) != 0u;
  float lm = -INFINITY, lgv = -INFINITY, lgl = 0.f;
  int lmi = INT_MAX, lgi = INT_MAX;

  for (int i = tid; i < n2; i += 256) {
    if ((masks2[i] >> m) & 1) {
      const int col = ids2[i];
      const float v = surv_logits[static_cast<size_t>(i) * kMaxRows + m];
      if (wr_log) logits[static_cast<size_t>(m) * V + col] = v;
      else if (col == ri.draft_col) logits[static_cast<size_t>(m) * V + col] = v;
      if (v > -INFINITY) {
        const int id = hred.vocab0 + col;
        if (v > lm || (v == lm && id < lmi)) lm = v, lmi = id;
        if (do_gum) {
          const float gv =
              v * ri.invT + g16_gumbel_noise(g16_mix64(ri.gumbel_base + static_cast<uint64_t>(id) * 0xD1B54A32D192ED03ull));
          if (gv > lgv || (gv == lgv && id < lgi)) lgv = gv, lgi = id, lgl = v;
        }
      }
    }
  }

  // Warp reduce max & gumbel-max
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float om = __shfl_xor_sync(0xFFFFFFFFu, lm, off);
    const int omi = __shfl_xor_sync(0xFFFFFFFFu, lmi, off);
    if (om > lm || (om == lm && omi < lmi)) lm = om, lmi = omi;
    if (do_gum) {
      const float ogv = __shfl_xor_sync(0xFFFFFFFFu, lgv, off);
      const int ogi = __shfl_xor_sync(0xFFFFFFFFu, lgi, off);
      const float ogl = __shfl_xor_sync(0xFFFFFFFFu, lgl, off);
      if (ogv > lgv || (ogv == lgv && ogi < lgi)) lgv = ogv, lgi = ogi, lgl = ogl;
    }
  }
  if (lane == 0) {
    s_m[warp] = lm; s_mi[warp] = lmi;
    s_gv[warp] = lgv; s_gi[warp] = lgi; s_gl[warp] = lgl;
  }
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < 8; ++w) {
      if (s_m[w] > lm || (s_m[w] == lm && s_mi[w] < lmi)) lm = s_m[w], lmi = s_mi[w];
      if (do_gum && (s_gv[w] > lgv || (s_gv[w] == lgv && s_gi[w] < lgi))) lgv = s_gv[w], lgi = s_gi[w], lgl = s_gl[w];
    }
    s_m[0] = lm; s_mi[0] = lmi;
    s_gv[0] = lgv; s_gi[0] = lgi; s_gl[0] = lgl;
  }
  __syncthreads();

  const float row_m = s_m[0];
  float lz = 0.f;
  if (row_m > -INFINITY) {
    for (int i = tid; i < n2; i += 256) {
      if ((masks2[i] >> m) & 1) {
        const float v = surv_logits[static_cast<size_t>(i) * kMaxRows + m];
        if (v > -INFINITY) lz += expf((v - row_m) * ri.invT);
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) lz += __shfl_xor_sync(0xFFFFFFFFu, lz, off);
  if (lane == 0) s_z[warp] = lz;
  __syncthreads();
  if (tid == 0) {
    float ztot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) ztot += s_z[w];
    uint4* dst = reinterpret_cast<uint4*>(dst_row);
    dst[0] = make_uint4(__float_as_uint(s_m[0]), static_cast<uint32_t>(s_mi[0]), __float_as_uint(ztot),
                        __float_as_uint(s_gv[0]));
    dst[1] = make_uint4(static_cast<uint32_t>(s_gi[0]), __float_as_uint(s_gl[0]), 0u, 0u);
  }
  pdl_launch_dependents();
}

// ---- Standalone DSPARK_HEAD_G16 A1 GEMM (93.08 MB vs 165.5 MB FP8, -44% traffic) ---------------
template <int MT>
__global__ void __launch_bounds__(kScanWarps * 32, 1)
    k_g16_gemm_a1(const uint4* __restrict__ X, const uint8_t* __restrict__ a1, int V, float* __restrict__ yf, int M) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  scan_groups<MT, 2, true>(CoarsePlane{a1}, X, M, V / kTileRows, [&](int tile, const float (&d)[kTiles<MT>][4]) {
    const int v0 = tile * kTileRows + 2 * t;
#pragma unroll
    for (int h = 0; h < MT / 8; ++h) {
      const int m = g + 8 * h;
      if (m < M) {
        const size_t base = static_cast<size_t>(m) * V + v0;
        yf[base] = d[h >> 1][2 * (h & 1) + 0];
        yf[base + 1] = d[h >> 1][2 * (h & 1) + 1];
      }
    }
  });
  pdl_launch_dependents();
}

template <int MT>
void configure_mt() {
  CUDA_CHECK(cudaFuncSetAttribute(k_g16_stage1<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(kXSmem<MT>)));
  CUDA_CHECK(cudaFuncSetAttribute(k_g16_stage2<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(kXSmem<MT>)));
  CUDA_CHECK(cudaFuncSetAttribute(k_g16_gemm_a1<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(kXSmem<MT>)));
}

template <int MT>
void launch_stage1_and_seed_mt(const __nv_bfloat16* x, int R, const Planes& pl, const uint8_t* head, bool head_coded,
                               int vocab0, const RowMeta* meta, Scratch& sc, ArgMax* cand_out, cudaStream_t st) {
  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  const int sms = sc.sms;
  launch_pdl(k_g16_stage1<MT>, dim3(sms), dim3(kScanWarps * 32), kXSmem<MT>, st, true, x4,
             (const uint8_t*)pl.a1, (const float*)pl.b1, meta, vocab0, pl.vocab_local, sc.y1, sc.ub1, sc.cand_u64, R);
  if (head_coded) {
    launch_pdl(k_g16_seed<true>, dim3(R), dim3(512), 0, st, true, x, head, pl.vocab_local, vocab0, meta,
               (const uint64_t*)sc.cand_u64, sms * kScanWarps, cand_out);
  } else {
    launch_pdl(k_g16_seed<false>, dim3(R), dim3(512), 0, st, true, x, head, pl.vocab_local, vocab0, meta,
               (const uint64_t*)sc.cand_u64, sms * kScanWarps, cand_out);
  }
}

template <int MT>
void launch_filter_stage2_exact_mt(const __nv_bfloat16* x, int R, const Planes& pl, const uint8_t* head,
                                   bool head_coded, int vocab0, const RowMeta* meta, const ArgMax* gcand, Scratch& sc,
                                   float* logits, uint32_t* stats, int force, bool relax_ok, bool use_hred,
                                   const HeadRedArgs& hred, int hred_ctas, cudaStream_t st) {
  using Mask = RowMask<MT>;
  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  const int V = pl.vocab_local;
  const int sms = sc.sms;
  auto* masks1 = reinterpret_cast<Mask*>(sc.masks1);
  auto* masks2 = reinterpret_cast<Mask*>(sc.masks2);
  const bool write_logits = !use_hred;

  launch_pdl(k_g16_filter<MT>, dim3((V + 255) / 256), dim3(256), 0, st, true, (const float*)sc.y1,
             (const float*)sc.ub1, meta, gcand, R, V, sc.ids1, masks1, sc.n_surv, logits, stats, force, relax_ok,
             write_logits);

  launch_pdl(k_g16_stage2<MT>, dim3(sms), dim3(512), kXSmem<MT>, st, true, x4, (const uint8_t*)pl.a2,
             (const float*)pl.b2, meta, vocab0, V, (const float*)sc.y1, gcand, (const int32_t*)sc.ids1,
             (const Mask*)masks1, sc.n_surv, sc.ids2, masks2, R, (const uint32_t*)stats, force);

  // Reuse dead sc.ub1 ([kMaxRows][V] = [V][kMaxRows]) as surv_logits when use_hred == true.
  float* surv_logits = use_hred ? sc.ub1 : nullptr;
  if (head_coded) {
    launch_pdl(k_g16_exact<MT, true>, dim3(sms), dim3(512), 0, st, true, x, head, V, R, meta, (const int32_t*)sc.ids2,
               (const Mask*)masks2, (const int32_t*)sc.n_surv, surv_logits, logits, stats, write_logits);
  } else {
    launch_pdl(k_g16_exact<MT, false>, dim3(sms), dim3(512), 0, st, true, x, head, V, R, meta, (const int32_t*)sc.ids2,
               (const Mask*)masks2, (const int32_t*)sc.n_surv, surv_logits, logits, stats, write_logits);
  }

  if (use_hred) {
    launch_pdl(k_g16_hred_finalize<MT>, dim3(R), dim3(256), 0, st, true, (const float*)surv_logits,
               (const int32_t*)sc.ids2, (const Mask*)masks2, (const int32_t*)sc.n_surv, hred, hred_ctas, V, logits);
  }
}

int g_configured_sms = 0;

}  // namespace

int configure() {
  if (g_configured_sms > 0) return g_configured_sms;
  int dev = 0, sms = 48;
  if (cudaGetDevice(&dev) == cudaSuccess) {
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0) sms = v;
  }
  if (sms > kMaxSms) sms = kMaxSms;
  configure_mt<8>();
  configure_mt<16>();
  configure_mt<32>();
  configure_mt<48>();
  configure_mt<64>();
  g_configured_sms = sms;
  return sms;
}

void encode_bf16_l2(const uint8_t* head_l2, int N, int K, Planes& out, double* stats_out, cudaStream_t st) {
  if (K != kHidden || N <= 0 || (N & 15))
    die("lmhead_g16::encode_bf16_l2: unsupported N=%d K=%d (need K=%d, N%%16==0)", N, K, kHidden);
  out.vocab_local = N;
  k_g16_encode_l2<<<dim3(N), dim3(kBlocks), 0, st>>>(head_l2, out.a1, out.a2, out.b1, out.b2);
  CUDA_CHECK(cudaGetLastError());
  if (stats_out) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> hb1(N), hb2(N);
    CUDA_CHECK(cudaMemcpy(hb1.data(), out.b1, static_cast<size_t>(N) * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb2.data(), out.b2, static_cast<size_t>(N) * sizeof(float), cudaMemcpyDeviceToHost));
    double s1 = 0.0, m1 = 0.0, s2 = 0.0, m2 = 0.0;
    for (int v = 0; v < N; ++v) {
      s1 += hb1[v]; m1 = std::max(m1, static_cast<double>(hb1[v]));
      s2 += hb2[v]; m2 = std::max(m2, static_cast<double>(hb2[v]));
    }
    stats_out[0] = s1 / N;
    stats_out[1] = m1;
    stats_out[2] = s2 / N;
    stats_out[3] = m2;
  }
}

void stage1_and_seed(const __nv_bfloat16* x, int R, const Planes& pl, const uint8_t* head, bool head_coded,
                     int vocab0, const RowMeta* meta, Scratch& sc, ArgMax* cand_out, cudaStream_t st) {
  if (R < 1 || R > kMaxRows || pl.vocab_local <= 0 || (pl.vocab_local & 15))
    die("lmhead_g16::stage1_and_seed: invalid R=%d V=%d", R, pl.vocab_local);
  if (sc.sms <= 0) sc.sms = configure();
  if (R <= 8)       launch_stage1_and_seed_mt<8>(x, R, pl, head, head_coded, vocab0, meta, sc, cand_out, st);
  else if (R <= 16) launch_stage1_and_seed_mt<16>(x, R, pl, head, head_coded, vocab0, meta, sc, cand_out, st);
  else if (R <= 32) launch_stage1_and_seed_mt<32>(x, R, pl, head, head_coded, vocab0, meta, sc, cand_out, st);
  else if (R <= 48) launch_stage1_and_seed_mt<48>(x, R, pl, head, head_coded, vocab0, meta, sc, cand_out, st);
  else              launch_stage1_and_seed_mt<64>(x, R, pl, head, head_coded, vocab0, meta, sc, cand_out, st);
}

void filter_stage2_exact(const __nv_bfloat16* x, int R, const Planes& pl, const uint8_t* head, bool head_coded,
                         int vocab0, const RowMeta* meta, const ArgMax* gcand, Scratch& sc, float* logits,
                         uint32_t* stats, int force, bool relax_ok, bool use_hred, const HeadRedArgs& hred,
                         int hred_ctas, cudaStream_t st) {
  if (R < 1 || R > kMaxRows || pl.vocab_local <= 0 || (pl.vocab_local & 15))
    die("lmhead_g16::filter_stage2_exact: invalid R=%d V=%d", R, pl.vocab_local);
  if (sc.sms <= 0) sc.sms = configure();
  if (R <= 8)
    launch_filter_stage2_exact_mt<8>(x, R, pl, head, head_coded, vocab0, meta, gcand, sc, logits, stats, force,
                                     relax_ok, use_hred, hred, hred_ctas, st);
  else if (R <= 16)
    launch_filter_stage2_exact_mt<16>(x, R, pl, head, head_coded, vocab0, meta, gcand, sc, logits, stats, force,
                                      relax_ok, use_hred, hred, hred_ctas, st);
  else if (R <= 32)
    launch_filter_stage2_exact_mt<32>(x, R, pl, head, head_coded, vocab0, meta, gcand, sc, logits, stats, force,
                                      relax_ok, use_hred, hred, hred_ctas, st);
  else if (R <= 48)
    launch_filter_stage2_exact_mt<48>(x, R, pl, head, head_coded, vocab0, meta, gcand, sc, logits, stats, force,
                                      relax_ok, use_hred, hred, hred_ctas, st);
  else
    launch_filter_stage2_exact_mt<64>(x, R, pl, head, head_coded, vocab0, meta, gcand, sc, logits, stats, force,
                                      relax_ok, use_hred, hred, hred_ctas, st);
}

void gemm_a1_f32(const __nv_bfloat16* x, int M, const uint8_t* a1, int N, int K, float* yf, cudaStream_t st) {
  if (M < 1 || K != kHidden || N <= 0 || (N & 7))
    die("lmhead_g16::gemm_a1_f32: unsupported M=%d N=%d K=%d", M, N, K);
  const int sms = configure();
  for (int r0 = 0; r0 < M; r0 += kMaxRows) {
    const int m = std::min(kMaxRows, M - r0);
    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0) * K);
    float* out = yf + static_cast<size_t>(r0) * N;
    if (m <= 8)       launch_pdl(k_g16_gemm_a1<8>, dim3(sms), dim3(kScanWarps * 32), kXSmem<8>, st, true, x4, a1, N, out, m);
    else if (m <= 16) launch_pdl(k_g16_gemm_a1<16>, dim3(sms), dim3(kScanWarps * 32), kXSmem<16>, st, true, x4, a1, N, out, m);
    else if (m <= 32) launch_pdl(k_g16_gemm_a1<32>, dim3(sms), dim3(kScanWarps * 32), kXSmem<32>, st, true, x4, a1, N, out, m);
    else if (m <= 48) launch_pdl(k_g16_gemm_a1<48>, dim3(sms), dim3(kScanWarps * 32), kXSmem<48>, st, true, x4, a1, N, out, m);
    else              launch_pdl(k_g16_gemm_a1<64>, dim3(sms), dim3(kScanWarps * 32), kXSmem<64>, st, true, x4, a1, N, out, m);
  }
}

}  // namespace lmhead_g16
}  // namespace dsk
