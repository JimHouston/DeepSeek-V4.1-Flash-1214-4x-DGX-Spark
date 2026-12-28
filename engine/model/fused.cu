// Collectives fused with the work around them (ops.h), from the ring_dev.cuh halves: each kernel
// copies this rank's contribution, posts it, lets the next kernel launch (PDL: the following GEMV
// loads its first weights while the contributions travel), waits, and consumes the four
// contributions in place, in rank order, exactly as the standalone collective plus the kernels it
// replaces would.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "attn/launch.h"
#include "attn/mhc_dev.cuh"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "model/ops.h"
#include "model/w38_fused_ar_mhc.cuh"  // W38_4_FUSED_AR_MHC_FUSED_INC

namespace model::ops {
namespace {

__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ void launch_dependents() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// Before next_seq: the kernel before this one (and so every earlier collective) has finished.
__device__ __forceinline__ void wait_prev() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// allreduce_hc's grid: block b takes columns [128 b, 128 b + 128) of every row, in items of 16 bytes of
// each contribution (8 columns of bf16 partial sums, 4 of fp32), one item per thread from warp 1 on. So
// the epilogue's 40 KB per row of hc_post and collapse is spread over 40 SMs (a kernel that waits may
// have at most 48 blocks), and a warp reads contiguous host memory (fp32 items of 8 columns, two loads
// 16 bytes apart, ran 2-4x slower). With the mixes riding along, warp w < R of block 0 works them out
// for row w before the other blocks are let go (wait_all's hook): 40 blocks reading the same few lines
// of host memory instead queue up for them (~11 µs at one row).
// The block holds the rows (an item per thread), so the kernels whose block size depends on the rows come in
// two instances by the row budget RB (ops.h row_budget): kLowRows, the kernels and launches of before B4, for
// steps of at most 8 rows; kDecodeRows for 9..16. wide64: 17..kMaxRows rows take k_allreduce_hc_wide (1024
// threads, items in a loop): each item's arithmetic is the same, so every output has the same bits.
constexpr int kArGrid = 40;
constexpr int kArCols = kDim / kArGrid;  // 128
// (kMixStride, ops.h: floats per row of the mix partials, after the partial sums)
constexpr int kMaxChunks = kDim / 512;   // attn::hc_project chunks of one copy
static_assert(kDim % kArGrid == 0, "allreduce_hc columns");
template <bool kF32, int RB>
struct ArShape {
  static constexpr int kCols = kF32 ? 4 : 8;      // columns per item
  static constexpr int kItems = kArCols / kCols;  // per row and block
  // >= 8 warps (up to kLowRows rows: as before B4); past them a warp per row and one more, for the mixes' hook
  static constexpr int kMin = RB <= kLowRows ? 256 : 32 * (RB + 1);
  static constexpr int kThreads = 32 + RB * kItems < kMin ? kMin : 32 + RB * kItems;
};
template <int N>
using BfVec = std::conditional_t<N == 8, uint4, uint2>;  // N bf16 values

__device__ __forceinline__ uint32_t vec_word(const uint4& v, int j) {
  return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}
__device__ __forceinline__ uint32_t vec_word(const uint2& v, int j) { return j == 0 ? v.x : v.y; }
__device__ __forceinline__ void vec_set(uint4& v, int j, uint32_t w) {
  if (j == 0) v.x = w;
  else if (j == 1) v.y = w;
  else if (j == 2) v.z = w;
  else v.w = w;
}
__device__ __forceinline__ void vec_set(uint2& v, int j, uint32_t w) {
  if (j == 0) v.x = w;
  else v.y = w;
}

template <int N>
__device__ __forceinline__ BfVec<N> pack_bf16(const float* f) {
  BfVec<N> o{};
#pragma unroll
  for (int j = 0; j < N / 2; ++j) vec_set(o, j, (uint32_t)f2bf(f[2 * j]) | ((uint32_t)f2bf(f[2 * j + 1]) << 16));
  return o;
}

// The sum of this rank's nchunks hc_project chunks [nchunks][R][25] of row r, value v < 25, in chunk order.
__device__ __forceinline__ float chunk_sum(const float* chunks, int nchunks, int R, int r, int v) {
  float pc[kMaxChunks], m = 0.f;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) pc[c] = c < nchunks ? chunks[((size_t)c * R + r) * 25 + v] : 0.f;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c)
    if (c < nchunks) m = __fadd_rn(m, pc[c]);
  return m;
}

// kMixes: chunks [nchunks][R][25] (this rank's hc_project of its copy) are summed in chunk order and sent
// along; pre, post and comb are outputs. Otherwise they are inputs.
template <bool kF32, bool kMixes, int RB, bool kEarlyRes = false>
__global__ void __launch_bounds__((ArShape<kF32, RB>::kThreads))
    k_allreduce_hc(comm::DevChannel ch, const uint8_t* part, int R, const float* chunks, int nchunks,
                   const float* scale, const float* base, const uint16_t* res, float* pre, float* post, float* comb,
                   uint16_t* stream, uint16_t* yraw, uint16_t* sub) {
  constexpr int N = ArShape<kF32, RB>::kCols, kItems = ArShape<kF32, RB>::kItems, ES = kF32 ? 4 : 2;
  using Vec = BfVec<N>;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, i = t - 32;
  const bool item = i >= 0 && i < R * kItems;
  const int r = item ? i / kItems : 0, d0 = blockIdx.x * kArCols + (item ? i % kItems : 0) * N;
  float sc = 0.f, bs = 0.f;  // weights, read before the PDL wait
  if (kMixes && blockIdx.x == 0 && warp < R) {
    sc = attn::hc_lane_scale(scale, lane);
    bs = attn::hc_lane_base(base, lane);
  }
  wait_prev();
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  const size_t off = ((size_t)r * kDim + d0) * ES;  // the item's 16 bytes of each contribution
  if (item) *reinterpret_cast<uint4*>(sb + off) = *reinterpret_cast<const uint4*>(part + off);
  const size_t moff = (size_t)R * kDim * ES;    // mix partials [R][kMixStride]
  if (kMixes && blockIdx.x < R && t < 25)  // row b's 25 partials over this rank's copy
    reinterpret_cast<float*>(sb + moff)[blockIdx.x * kMixStride + t] = chunk_sum(chunks, nchunks, R, blockIdx.x, t);
  comm::post_grid(ch, s, (uint32_t)(moff + (kMixes ? (size_t)R * kMixStride * 4 : 0)));
  launch_dependents();
  // the stream's four copies at this item (and the mixes, when they are inputs) while the contributions travel
  Vec xin[kHc];
  float po[kHc], pr[kHc], cb[kHc * kHc];
  float acc[kHc][N];
  if (item) {
#pragma unroll
    for (int c = 0; c < kHc; ++c) xin[c] = *reinterpret_cast<const Vec*>(res + (size_t)r * kHcDim + (size_t)c * kDim + d0);
    if constexpr (!kMixes) {
#pragma unroll
      for (int j = 0; j < kHc; ++j) po[j] = post[r * kHc + j], pr[j] = yraw ? pre[r * kHc + j] : 0.f;
#pragma unroll
      for (int j = 0; j < kHc * kHc; ++j) cb[j] = comb[r * kHc * kHc + j];
      if constexpr (kEarlyRes) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
          float x[kHc];
#pragma unroll
          for (int c = 0; c < kHc; ++c) x[c] = bf2f(reinterpret_cast<const uint16_t*>(&xin[c])[j]);
#pragma unroll
          for (int c = 0; c < kHc; ++c) {
            float a = __fadd_rn(__fmul_rn(cb[c], x[0]), __fmul_rn(cb[4 + c], x[1]));
            a = __fadd_rn(a, __fmul_rn(cb[8 + c], x[2]));
            a = __fadd_rn(a, __fmul_rn(cb[12 + c], x[3]));
            acc[c][j] = a;
          }
        }
      }
    }
  }
  if constexpr (kMixes) {
    // block 0, warp w < R: row w's partials, the four ranks' added in rank order, and attn::hc_finish's
    // arithmetic into pre, post and comb, which the other blocks read once their wait_all returns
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
    if (item) {
#pragma unroll
      for (int j = 0; j < kHc; ++j) po[j] = __ldcg(post + r * kHc + j), pr[j] = __ldcg(pre + r * kHc + j);
#pragma unroll
      for (int j = 0; j < kHc * kHc; ++j) cb[j] = __ldcg(comb + r * kHc * kHc + j);
    }
  } else {
    comm::wait_all(ch, s);
  }
  float v[N];  // the reduced sublayer output, rounded to bf16 as the standalone all-reduce (+ f32_to_bf16)
  if (item) {
    if constexpr (kF32) {
      const float4 a = comm::sum4_f32(ch, s, off);
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    } else {
      comm::sum8_bf16(ch, s, off, v);
    }
  }
  comm::finish_grid(ch, s);  // thread 0 has no item
  if (!item) return;
#pragma unroll
  for (int j = 0; j < N; ++j) v[j] = bf2f(f2bf(v[j]));
  if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = pack_bf16<N>(v);
  // hc_post (attn::hc_post's arithmetic): y[i] = bf16(post[i] v + (((c0i x0 + c1i x1) + c2i x2) + c3i x3))
  float y[kHc][N];
  if constexpr (kEarlyRes && !kMixes) {
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
      for (int c = 0; c < kHc; ++c) {
        y[c][j] = bf2f(f2bf(__fadd_rn(__fmul_rn(po[c], v[j]), acc[c][j])));
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < N; ++j) {
      float x[kHc];
#pragma unroll
      for (int c = 0; c < kHc; ++c) x[c] = bf2f(reinterpret_cast<const uint16_t*>(&xin[c])[j]);
#pragma unroll
      for (int c = 0; c < kHc; ++c) {
        float a = __fadd_rn(__fmul_rn(cb[c], x[0]), __fmul_rn(cb[4 + c], x[1]));
        a = __fadd_rn(a, __fmul_rn(cb[8 + c], x[2]));
        a = __fadd_rn(a, __fmul_rn(cb[12 + c], x[3]));
        y[c][j] = bf2f(f2bf(__fadd_rn(__fmul_rn(po[c], v[j]), a)));
      }
    }
  }
  uint16_t* so = stream + (size_t)r * kHcDim;
#pragma unroll
  for (int c = 0; c < kHc; ++c) *reinterpret_cast<Vec*>(so + (size_t)c * kDim + d0) = pack_bf16<N>(y[c]);
  if (!yraw) return;
  // the next sublayer's collapse (attn::hc_pre without the norm): bf16(((p0 y0 + p1 y1) + p2 y2) + p3 y3)
  float a[N];
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float q = __fadd_rn(__fmul_rn(pr[0], y[0][j]), __fmul_rn(pr[1], y[1][j]));
    q = __fadd_rn(q, __fmul_rn(pr[2], y[2][j]));
    a[j] = __fadd_rn(q, __fmul_rn(pr[3], y[3][j]));
  }
  *reinterpret_cast<Vec*>(yraw + (size_t)r * kDim + d0) = pack_bf16<N>(a);
}

// The attention projections' all-gather, unpacked on the way out (ops::unpack_attn's layout).
// All CTAs post and finish a single collective. Each rank's CTAs stripe both the unpack and
// optional trailing mix partials in 16-byte units.
template <int ncomp, int CTAs>
__global__ void __launch_bounds__(256) k_allgather_attn(comm::DevChannel ch, const uint8_t* pack, int R,
                                                        uint32_t per_rank, bf16* qa, bf16* kv, float* ckv, float* csc,
                                                        const float* chunks, int nchunks, float* mix) {
  wait_prev();
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < per_rank / 16; i += gridDim.x * blockDim.x)
    reinterpret_cast<uint4*>(sb)[i] = reinterpret_cast<const uint4*>(pack)[i];
  // mix value gi % kMixStride of row gi / kMixStride (wide64: a loop past the grid's 1024 threads)
  for (int gi = blockIdx.x * blockDim.x + threadIdx.x; chunks && gi < R * kMixStride; gi += gridDim.x * blockDim.x) {
    const int v = gi % kMixStride;
    reinterpret_cast<float*>(sb + per_rank)[gi] = v < 25 ? chunk_sum(chunks, nchunks, R, gi / kMixStride, v) : 0.f;
  }
  comm::post_grid(ch, s, per_rank + (chunks ? (uint32_t)R * kMixStride * 4 : 0));
  launch_dependents();
  comm::wait_all(ch, s);
  const int k = blockIdx.x / CTAs;
  const int start = (blockIdx.x % CTAs) * blockDim.x + threadIdx.x;
  const uint8_t* b = comm::src(ch, s, k);
  constexpr int cq = kQaPart / 8, ck = kKvPart / 8, cc = kCompPart / 4;  // 16-byte chunks per row
  constexpr int per_row = cq + ck + ncomp * cc;
  for (int i = start; i < R * per_row; i += CTAs * blockDim.x) {
    const int p = i / per_row;
    int j = i % per_row;
    const uint8_t* from;
    uint8_t* to;
    if (j < cq) {
      from = b + ((size_t)p * kQaPart + 8 * j) * 2;
      to = reinterpret_cast<uint8_t*>(qa + (size_t)p * kQLora + kQaPart * k + 8 * j);
    } else if ((j -= cq) < ck) {
      from = b + (size_t)R * kQaPart * 2 + ((size_t)p * kKvPart + 8 * j) * 2;
      to = reinterpret_cast<uint8_t*>(kv + (size_t)p * kHead + kKvPart * k + 8 * j);
    } else {
      j -= ck;
      const int which = j / cc;  // 0: ckv, 1: csc
      j %= cc;
      from = b + (size_t)R * (kQaPart + kKvPart) * 2 + (size_t)which * R * kCompPart * 4 + ((size_t)p * kCompPart + 4 * j) * 4;
      to = reinterpret_cast<uint8_t*>((which ? csc : ckv) + (size_t)p * kHead + kCompPart * k + 4 * j);
    }
    *reinterpret_cast<uint4*>(to) = comm::ld_cv16(from);
  }
  if (chunks)
    for (int i = start; i < R * kMixStride / 4; i += CTAs * blockDim.x)
      reinterpret_cast<uint4*>(mix + (size_t)k * R * kMixStride)[i] = comm::ld_cv16(b + per_rank + 16 * i);
  comm::finish_grid(ch, s);
}

// A sublayer's mixes as a collective of their own, for a side stream: this rank's chunk sums [R][kMixStride]
// go out, and warp w < R adds row w's four in rank order and runs attn::hc_finish's arithmetic (as
// allreduce_hc_mix's hook does). One block of a warp per row of the budget RB (kLowRows: the 256 threads of
// before B4). Launched without PDL behind an event, after the kernel that finished the previous collective,
// so next_seq is this one's.
// Wide batches stripe complete rows across CTAs. All participate in one post/wait/finish.
template <int RB>
__global__ void __launch_bounds__(32 * (RB < 32 ? RB : 32)) k_mix_allreduce(comm::DevChannel ch, const float* chunks,
                                                                           int nchunks, int R, const float* scale,
                                                                           const float* base, float* pre, float* post,
                                                                           float* comb) {
  const int t = threadIdx.x, lane = t & 31;
  constexpr int kNT = 32 * (RB < 32 ? RB : 32);
  float sc = 0.f, bs = 0.f;
  if ((t >> 5) < R) sc = attn::hc_lane_scale(scale, lane), bs = attn::hc_lane_base(base, lane);
  const uint64_t s = comm::next_seq(ch);
  for (int i = blockIdx.x * kNT + t; i < R * kMixStride; i += gridDim.x * kNT) {
    const int v = i % kMixStride;
    reinterpret_cast<float*>(comm::send_buf(ch, s))[i] = v < 25 ? chunk_sum(chunks, nchunks, R, i / kMixStride, v) : 0.f;
  }
  comm::post_grid(ch, s, (uint32_t)R * kMixStride * 4);
  comm::wait_all(ch, s);
  for (int warp = blockIdx.x * (kNT / 32) + (t >> 5); warp < R; warp += gridDim.x * (kNT / 32)) {
    float mv = 0.f;
    if (lane < 25) {
      const size_t o = ((size_t)warp * kMixStride + lane) * 4;
      mv = __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, 0) + o));
#pragma unroll
      for (int k = 1; k < kRanks; ++k) mv = __fadd_rn(mv, __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, k) + o)));
    }
    const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
    if (lane < kHc) pre[warp * kHc + lane] = m;
    else if (lane < 2 * kHc) post[warp * kHc + lane - kHc] = m;
    else if (lane < kMix) comb[warp * kHc * kHc + lane - 2 * kHc] = m;
  }
  comm::finish_grid(ch, s);
}

// The mixes from the four ranks' partial sums mix [kRanks][R][kMixStride], added in rank order (warp w:
// row w), with attn::hc_finish's arithmetic: allreduce_hc_mix's hook, as a kernel of its own. One block of a
// warp per row (R <= kMaxRows).
__global__ void __launch_bounds__(32 * kDecodeRows) k_mix_ranks(const float* mix, int R, const float* scale,
                                                                const float* base, float* pre, float* post, float* comb) {
  const int lane = threadIdx.x & 31;
  const float sc = attn::hc_lane_scale(scale, lane), bs = attn::hc_lane_base(base, lane);
  for (int warp = threadIdx.x >> 5; warp < R; warp += blockDim.x >> 5) {  // wide64: rows past the block's warps
  float mv = 0.f;
  if (lane < 25) {
    mv = mix[warp * kMixStride + lane];
#pragma unroll
    for (int k = 1; k < kRanks; ++k) mv = __fadd_rn(mv, mix[((size_t)k * R + warp) * kMixStride + lane]);
  }
  const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
  if (lane < kHc) pre[warp * kHc + lane] = m;
  else if (lane < 2 * kHc) post[warp * kHc + lane - kHc] = m;
  else if (lane < kMix) comb[warp * kHc * kHc + lane - 2 * kHc] = m;
  }
}

// DSGB10_FUSED_AR_512=1|0 (default 1): launch wide/bulk fused AR+mHC kernels (<=40 CTAs = 1 CTA/SM) at
// 512 threads (__launch_bounds__(512, 1)) instead of 1024, doubling per-thread regs (64 -> 128) to zero
// all 48-104 B/thread stack spills (0-ULP bit-exact).
inline bool fused_ar_512() {
  static const bool v = !getenv("DSGB10_FUSED_AR_512") || atoi(getenv("DSGB10_FUSED_AR_512")) != 0;
  return v;
}

// MEGA16A (0-ULP): DSGB10_FUSED_BULK_NOSPILL=0 (default, untouched) | =1 (512t, 0B SMEM, STACK:0)
// | =2 (1024t, conflict-free sm_yr when yraw!=nullptr, STACK:0). Never touches k_allreduce_hc (C1).
inline int fused_bulk_nospill_mode() {
  static const int v = [] {
    const char* e = getenv("DSGB10_FUSED_BULK_NOSPILL");
    if (!e) return 0;
    const int m = atoi(e);
    return (m == 1 || m == 2) ? m : 0;
  }();
  return v;
}

// Exact 0-ULP IEEE-754 pair step matching k_allreduce_bulk_hc: computes two bf16 stream outputs
// (packed into one uint32_t) with identical __fmul_rn/__fadd_rn/f2bf/bf2f associativity order.
__device__ __forceinline__ uint32_t bulk_hc_pair_step(uint32_t sw, uint32_t xw0, uint32_t xw1, uint32_t xw2,
                                                      uint32_t xw3, float po_c, float cb0, float cb1, float cb2,
                                                      float cb3) {
  const float vm0 = bf2f((uint16_t)(sw & 0xFFFFu));
  const float vm1 = bf2f((uint16_t)(sw >> 16));
  float a0 = __fadd_rn(__fmul_rn(cb0, bf2f((uint16_t)(xw0 & 0xFFFFu))),
                       __fmul_rn(cb1, bf2f((uint16_t)(xw1 & 0xFFFFu))));
  a0 = __fadd_rn(a0, __fmul_rn(cb2, bf2f((uint16_t)(xw2 & 0xFFFFu))));
  a0 = __fadd_rn(a0, __fmul_rn(cb3, bf2f((uint16_t)(xw3 & 0xFFFFu))));
  const uint16_t yb0 = f2bf(__fadd_rn(__fmul_rn(po_c, vm0), a0));
  float a1 = __fadd_rn(__fmul_rn(cb0, bf2f((uint16_t)(xw0 >> 16))),
                       __fmul_rn(cb1, bf2f((uint16_t)(xw1 >> 16))));
  a1 = __fadd_rn(a1, __fmul_rn(cb2, bf2f((uint16_t)(xw2 >> 16))));
  a1 = __fadd_rn(a1, __fmul_rn(cb3, bf2f((uint16_t)(xw3 >> 16))));
  const uint16_t yb1 = f2bf(__fadd_rn(__fmul_rn(po_c, vm1), a1));
  return (uint32_t)yb0 | ((uint32_t)yb1 << 16);
}

// wide64: k_allreduce_hc for 17..kMaxRows rows. The same per-item arithmetic as k_allreduce_hc (so the same bits),
// the items in a loop over kNT - 32 threads (warp 0 keeps no item, as there), the mixes' hook a loop over the rows.
constexpr int kWideThreads = 1024;
template <bool kF32, bool kMixes, int kNT = kWideThreads>
__global__ void __launch_bounds__(kNT, 1)
    k_allreduce_hc_wide(comm::DevChannel ch, const uint8_t* part, int R, const float* chunks, int nchunks,
                        const float* scale, const float* base, const uint16_t* res, float* pre, float* post, float* comb,
                        uint16_t* stream, uint16_t* yraw, uint16_t* sub) {
  constexpr int N = kF32 ? 4 : 8, kItems = kArCols / N, ES = kF32 ? 4 : 2;
  using Vec = BfVec<N>;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  constexpr int kNW = kNT / 32;
  float sc = 0.f, bs = 0.f;
  if (kMixes && blockIdx.x == 0) {
    sc = attn::hc_lane_scale(scale, lane);
    bs = attn::hc_lane_base(base, lane);
  }
  wait_prev();
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  const int nitems = R * kItems;
  if (t >= 32) {
    for (int i = t - 32; i < nitems; i += kNT - 32) {
      const int r = i / kItems, d0 = blockIdx.x * kArCols + (i % kItems) * N;
      const size_t off = ((size_t)r * kDim + d0) * ES;
      *reinterpret_cast<uint4*>(sb + off) = *reinterpret_cast<const uint4*>(part + off);
    }
  }
  const size_t moff = (size_t)R * kDim * ES;
  if (kMixes)
    for (int rb = blockIdx.x; rb < R; rb += gridDim.x)
      if (t < 25) reinterpret_cast<float*>(sb + moff)[rb * kMixStride + t] = chunk_sum(chunks, nchunks, R, rb, t);
  comm::post_grid(ch, s, (uint32_t)(moff + (kMixes ? (size_t)R * kMixStride * 4 : 0)));
  launch_dependents();
  if constexpr (kMixes) {
    comm::wait_all(ch, s, [&] {
      for (int w = warp; w < R; w += kNW) {
        float mv = 0.f;
        if (lane < 25) {
          const size_t o = moff + ((size_t)w * kMixStride + lane) * 4;
          mv = __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, 0) + o));
#pragma unroll
          for (int k = 1; k < kRanks; ++k)
            mv = __fadd_rn(mv, __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, k) + o)));
        }
        const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
        if (lane < kHc) pre[w * kHc + lane] = m;
        else if (lane < 2 * kHc) post[w * kHc + lane - kHc] = m;
        else if (lane < kMix) comb[w * kHc * kHc + lane - 2 * kHc] = m;
      }
    });
  } else {
    comm::wait_all(ch, s);
  }
  if (t >= 32)
  for (int i = t - 32; i < nitems; i += kNT - 32) {
    const int r = i / kItems, d0 = blockIdx.x * kArCols + (i % kItems) * N;
    const size_t off = ((size_t)r * kDim + d0) * ES;
    Vec xin[kHc];
#pragma unroll
    for (int c = 0; c < kHc; ++c) xin[c] = *reinterpret_cast<const Vec*>(res + (size_t)r * kHcDim + (size_t)c * kDim + d0);
    float v[N];
    if constexpr (kF32) {
      const float4 a = comm::sum4_f32(ch, s, off);
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    } else {
      comm::sum8_bf16(ch, s, off, v);
    }
    const Vec sv = pack_bf16<N>(v);
    if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = sv;
    uint16_t* so = stream + (size_t)r * kHcDim;
    float yr[N];
#pragma unroll
    for (int m = 0; m < N; ++m) yr[m] = 0.f;
#pragma unroll
    for (int c = 0; c < kHc; ++c) {
      // kMixes=true: post/pre/comb were written by block 0 in wait_all's hook -> must use __ldcg (bypass L1/RO cache).
      const float po_c = kMixes ? __ldcg(post + r * kHc + c) : __ldg(post + r * kHc + c);
      const float pr_c = yraw ? (kMixes ? __ldcg(pre + r * kHc + c) : __ldg(pre + r * kHc + c)) : 0.f;
      const float cb0 = kMixes ? __ldcg(comb + r * kHc * kHc + c) : __ldg(comb + r * kHc * kHc + c);
      const float cb1 = kMixes ? __ldcg(comb + r * kHc * kHc + 4 + c) : __ldg(comb + r * kHc * kHc + 4 + c);
      const float cb2 = kMixes ? __ldcg(comb + r * kHc * kHc + 8 + c) : __ldg(comb + r * kHc * kHc + 8 + c);
      const float cb3 = kMixes ? __ldcg(comb + r * kHc * kHc + 12 + c) : __ldg(comb + r * kHc * kHc + 12 + c);
      Vec vo{};
#pragma unroll
      for (int j = 0; j < N / 2; ++j) {
        const uint32_t sw = vec_word(sv, j);
        const uint32_t xw0 = vec_word(xin[0], j);
        const uint32_t xw1 = vec_word(xin[1], j);
        const uint32_t xw2 = vec_word(xin[2], j);
        const uint32_t xw3 = vec_word(xin[3], j);
        const float vm0 = bf2f((uint16_t)(sw & 0xFFFFu));
        const float vm1 = bf2f((uint16_t)(sw >> 16));
        float a0 = __fadd_rn(__fmul_rn(cb0, bf2f((uint16_t)(xw0 & 0xFFFFu))), __fmul_rn(cb1, bf2f((uint16_t)(xw1 & 0xFFFFu))));
        a0 = __fadd_rn(a0, __fmul_rn(cb2, bf2f((uint16_t)(xw2 & 0xFFFFu))));
        a0 = __fadd_rn(a0, __fmul_rn(cb3, bf2f((uint16_t)(xw3 & 0xFFFFu))));
        const uint16_t yb0 = f2bf(__fadd_rn(__fmul_rn(po_c, vm0), a0));
        float a1 = __fadd_rn(__fmul_rn(cb0, bf2f((uint16_t)(xw0 >> 16))), __fmul_rn(cb1, bf2f((uint16_t)(xw1 >> 16))));
        a1 = __fadd_rn(a1, __fmul_rn(cb2, bf2f((uint16_t)(xw2 >> 16))));
        a1 = __fadd_rn(a1, __fmul_rn(cb3, bf2f((uint16_t)(xw3 >> 16))));
        const uint16_t yb1 = f2bf(__fadd_rn(__fmul_rn(po_c, vm1), a1));
        vec_set(vo, j, (uint32_t)yb0 | ((uint32_t)yb1 << 16));
        if (yraw) {
          const float t0 = __fmul_rn(pr_c, bf2f(yb0));
          const float t1 = __fmul_rn(pr_c, bf2f(yb1));
          yr[2 * j] = (c == 0) ? t0 : __fadd_rn(yr[2 * j], t0);
          yr[2 * j + 1] = (c == 0) ? t1 : __fadd_rn(yr[2 * j + 1], t1);
        }
      }
      *reinterpret_cast<Vec*>(so + (size_t)c * kDim + d0) = vo;
    }
    if (yraw) *reinterpret_cast<Vec*>(yraw + (size_t)r * kDim + d0) = pack_bf16<N>(yr);
  }
  comm::finish_grid(ch, s);
}

template <bool kF32, bool kMixes>
void launch_allreduce_hc(const comm::DevChannel& ch, const void* part, int R, const float* chunks, int nchunks,
                         const float* scale, const float* base, const bf16* res, float* pre, float* post, float* comb,
                         bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s) {
  const size_t bytes = (size_t)R * kDim * (kF32 ? 4 : 2) + (kMixes ? (size_t)R * kMixStride * 4 : 0);
  if (R < 1 || R > kMaxRows || bytes > ch.cap || (kMixes && (nchunks < 1 || nchunks > kMaxChunks)))
    die("allreduce_hc: %d rows, %d chunks, %zu bytes (cap %u)", R, nchunks, bytes, ch.cap);
  static const bool early_res = !getenv("DSGB10_HC_RES_EARLY") || atoi(getenv("DSGB10_HC_RES_EARLY")) != 0;
  if (R <= kLowRows) {
    if constexpr (!kMixes) {
      if (early_res) {
        attn::launch(k_allreduce_hc<kF32, false, kLowRows, true>, dim3(kArGrid), dim3((ArShape<kF32, kLowRows>::kThreads)), 0, s,
                     true, ch, static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                     reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                     reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
        return;
      }
    }
    attn::launch(k_allreduce_hc<kF32, kMixes, kLowRows, false>, dim3(kArGrid), dim3((ArShape<kF32, kLowRows>::kThreads)), 0, s,
                 true, ch, static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                 reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                 reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
  } else if (R > kDecodeRows) {
    if (fused_ar_512())
      attn::launch(k_allreduce_hc_wide<kF32, kMixes, 512>, dim3(kArGrid), dim3(512), 0, s, true, ch,
                   static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                   reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                   reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
    else
      attn::launch(k_allreduce_hc_wide<kF32, kMixes, kWideThreads>, dim3(kArGrid), dim3(kWideThreads), 0, s, true, ch,
                   static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                   reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                   reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
  } else {
    if constexpr (!kMixes) {
      if (early_res) {
        attn::launch(k_allreduce_hc<kF32, false, kDecodeRows, true>, dim3(kArGrid), dim3((ArShape<kF32, kDecodeRows>::kThreads)), 0, s,
                     true, ch, static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                     reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                     reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
        return;
      }
    }
    attn::launch(k_allreduce_hc<kF32, kMixes, kDecodeRows, false>, dim3(kArGrid), dim3((ArShape<kF32, kDecodeRows>::kThreads)), 0, s,
                 true, ch, static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                 reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                 reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
  }
}

}  // namespace

template <bool kInF32, bool kBf16Wire, int kNT = 1024>
__global__ void __launch_bounds__(kNT, 1)
    k_allreduce_bulk_hc(comm::DevChannel ch, const uint8_t* __restrict__ part, size_t nbytes, uint32_t chunk,
                        const uint16_t* __restrict__ res, const float* __restrict__ post,
                        const float* __restrict__ comb, const float* __restrict__ pre,
                        uint16_t* __restrict__ stream, uint16_t* __restrict__ yraw, uint16_t* __restrict__ sub) {
  constexpr bool kWireBf16 = !kInF32 || kBf16Wire;
  constexpr int N = kWireBf16 ? 8 : 4;
  using Vec = std::conditional_t<kWireBf16, uint4, uint2>;
  static_assert(kDim % N == 0, "kDim aligned to bulk vector width");
  wait_prev();
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    if constexpr (kInF32 && kBf16Wire) {
      const float4* fin = reinterpret_cast<const float4*>(part) + i * (size_t)(chunk / 8);
      for (uint32_t j = t0; j < chunks; j += stride) {
        const float4 a = fin[2 * j], b = fin[2 * j + 1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
        sb[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
      }
    } else {
      const uint4* cin = reinterpret_cast<const uint4*>(part) + i * (size_t)(chunk / 16);
      for (uint32_t j = t0; j < chunks; j += stride) sb[j] = cin[j];
    }
    comm::post_grid(ch, s, len(i), comm::kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    comm::wait_all(ch, s);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    if constexpr (kWireBf16) {
      uint4* red = reinterpret_cast<uint4*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        uint32_t w[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * m], f[2 * m + 1]);
          w[m] = *(const uint32_t*)&b;
        }
        red[j] = make_uint4(w[0], w[1], w[2], w[3]);
      }
      comm::post_grid(ch, s + 1, len(i) / 4);
    } else {
      uint2* red = reinterpret_cast<uint2*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        const float4 a = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        const __nv_bfloat16 b[4] = {__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y), __float2bfloat16_rn(a.z),
                                    __float2bfloat16_rn(a.w)};
        red[j] = *(const uint2*)b;
      }
      comm::post_grid(ch, s + 1, len(i) / 8);
    }
  };
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    const size_t elem_base = i * (size_t)(kWireBf16 ? (chunk / 2) : (chunk / 4));
    for (int k = 0; k < kRanks; ++k) {
      const uint8_t* p = comm::src(ch, s + 1, k);
      for (uint32_t j = t0; j < qchunks; j += stride) {
        Vec sv;
        if constexpr (kWireBf16) sv = comm::ld_cv16(p + (size_t)j * 16);
        else sv = __ldcv(reinterpret_cast<const uint2*>(p) + j);
        const size_t elem = elem_base + ((size_t)k * qchunks + j) * N;
        const int r = (int)(elem / kDim), d0 = (int)(elem % kDim);
        if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = sv;
        Vec xin[kHc];
#pragma unroll
        for (int c = 0; c < kHc; ++c)
          xin[c] = *reinterpret_cast<const Vec*>(res + (size_t)r * kHcDim + (size_t)c * kDim + d0);
        uint16_t* so = stream + (size_t)r * kHcDim;
        float yr[N];
#pragma unroll
        for (int m = 0; m < N; ++m) yr[m] = 0.f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
          const float po_c = __ldg(post + r * kHc + c);
          const float pr_c = yraw ? __ldg(pre + r * kHc + c) : 0.f;
          const float cb0 = __ldg(comb + r * kHc * kHc + c);
          const float cb1 = __ldg(comb + r * kHc * kHc + 4 + c);
          const float cb2 = __ldg(comb + r * kHc * kHc + 8 + c);
          const float cb3 = __ldg(comb + r * kHc * kHc + 12 + c);
          Vec vo{};
#pragma unroll
          for (int j = 0; j < N / 2; ++j) {
            const uint32_t sw = vec_word(sv, j);
            const uint32_t xw0 = vec_word(xin[0], j);
            const uint32_t xw1 = vec_word(xin[1], j);
            const uint32_t xw2 = vec_word(xin[2], j);
            const uint32_t xw3 = vec_word(xin[3], j);
            const float vm0 = bf2f((uint16_t)(sw & 0xFFFFu));
            const float vm1 = bf2f((uint16_t)(sw >> 16));
            float a0 = __fadd_rn(__fmul_rn(cb0, bf2f((uint16_t)(xw0 & 0xFFFFu))), __fmul_rn(cb1, bf2f((uint16_t)(xw1 & 0xFFFFu))));
            a0 = __fadd_rn(a0, __fmul_rn(cb2, bf2f((uint16_t)(xw2 & 0xFFFFu))));
            a0 = __fadd_rn(a0, __fmul_rn(cb3, bf2f((uint16_t)(xw3 & 0xFFFFu))));
            const uint16_t yb0 = f2bf(__fadd_rn(__fmul_rn(po_c, vm0), a0));
            float a1 = __fadd_rn(__fmul_rn(cb0, bf2f((uint16_t)(xw0 >> 16))), __fmul_rn(cb1, bf2f((uint16_t)(xw1 >> 16))));
            a1 = __fadd_rn(a1, __fmul_rn(cb2, bf2f((uint16_t)(xw2 >> 16))));
            a1 = __fadd_rn(a1, __fmul_rn(cb3, bf2f((uint16_t)(xw3 >> 16))));
            const uint16_t yb1 = f2bf(__fadd_rn(__fmul_rn(po_c, vm1), a1));
            vec_set(vo, j, (uint32_t)yb0 | ((uint32_t)yb1 << 16));
            if (yraw) {
              const float t0 = __fmul_rn(pr_c, bf2f(yb0));
              const float t1 = __fmul_rn(pr_c, bf2f(yb1));
              yr[2 * j] = (c == 0) ? t0 : __fadd_rn(yr[2 * j], t0);
              yr[2 * j + 1] = (c == 0) ? t1 : __fadd_rn(yr[2 * j + 1], t1);
            }
          }
          *reinterpret_cast<Vec*>(so + (size_t)c * kDim + d0) = vo;
        }
        if (yraw) *reinterpret_cast<Vec*>(yraw + (size_t)r * kDim + d0) = pack_bf16<N>(yr);
      }
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; ++i) {
    const uint64_t s = s0 + 2 * i;
    if (i + 1 == nchunks) launch_dependents();
    comm::wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  comm::finish_grid(ch, s0 + 2 * nchunks - 1);
}

// MEGA16A (0-ULP, STACK:0): register-lean k_allreduce_bulk_hc variant:
// - Compile-time kHasYraw eliminates yr[N]/pre/yraw when yraw == nullptr (DSpark & tail layers)
// - #pragma unroll 1 on c=0..3 prevents 4x4 nested-unroll 24-coeff + 40-float hoisting explosion
// - Explicit scalar Vec x0..x3 (no indexable array) + 32-bit vec_idx division (no 64-bit div)
// - Conflict-free thread-private sm_yr[N][1024] when kNT=1024 && kHasYraw (0 syncs, 0 spills)
template <bool kInF32, bool kBf16Wire, bool kHasYraw, int kNT>
__global__ void __launch_bounds__(kNT, 1)
    k_allreduce_bulk_hc_nospill(comm::DevChannel ch, const uint8_t* __restrict__ part, size_t nbytes, uint32_t chunk,
                                const uint16_t* __restrict__ res, const float* __restrict__ post,
                                const float* __restrict__ comb, const float* __restrict__ pre,
                                uint16_t* __restrict__ stream, uint16_t* __restrict__ yraw,
                                uint16_t* __restrict__ sub) {
  constexpr bool kWireBf16 = !kInF32 || kBf16Wire;
  constexpr int N = kWireBf16 ? 8 : 4;
  constexpr uint32_t kDimVec = kDim / N;
  constexpr bool kSmYr = (kNT > 512) && kHasYraw;
  using Vec = std::conditional_t<kWireBf16, uint4, uint2>;
  static_assert(kDim % N == 0, "kDim aligned to bulk vector width");
  __shared__ float sm_yr[kSmYr ? N : 1][kSmYr ? kNT : 1];
  wait_prev();
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  const uint32_t chunk_vecs = chunk >> 4;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    if constexpr (kInF32 && kBf16Wire) {
      const float4* fin = reinterpret_cast<const float4*>(part) + i * (size_t)(chunk / 8);
      for (uint32_t j = t0; j < chunks; j += stride) {
        const float4 a = fin[2 * j], b = fin[2 * j + 1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
        sb[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
      }
    } else {
      const uint4* cin = reinterpret_cast<const uint4*>(part) + i * (size_t)(chunk / 16);
      for (uint32_t j = t0; j < chunks; j += stride) sb[j] = cin[j];
    }
    comm::post_grid(ch, s, len(i), comm::kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    comm::wait_all(ch, s);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    if constexpr (kWireBf16) {
      uint4* red = reinterpret_cast<uint4*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
        red[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
      }
      comm::post_grid(ch, s + 1, len(i) / 4);
    } else {
      uint2* red = reinterpret_cast<uint2*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        const float4 a = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        red[j] = make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
      }
      comm::post_grid(ch, s + 1, len(i) / 8);
    }
  };
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    const uint32_t base_vec = (uint32_t)(i * (size_t)chunk_vecs);
    for (int k = 0; k < kRanks; ++k) {
      const uint8_t* p = comm::src(ch, s + 1, k);
      const uint32_t k_vec = base_vec + (uint32_t)k * qchunks;
      for (uint32_t j = t0; j < qchunks; j += stride) {
        Vec sv;
        if constexpr (kWireBf16) sv = comm::ld_cv16(p + (size_t)j * 16);
        else sv = __ldcv(reinterpret_cast<const uint2*>(p) + j);
        const uint32_t vec_idx = k_vec + j;
        const int r = (int)(vec_idx / kDimVec);
        const int d0 = (int)(vec_idx % kDimVec) * N;
        if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = sv;
        const uint16_t* res_r = res + (size_t)r * kHcDim + d0;
        const Vec x0 = *reinterpret_cast<const Vec*>(res_r);
        const Vec x1 = *reinterpret_cast<const Vec*>(res_r + kDim);
        const Vec x2 = *reinterpret_cast<const Vec*>(res_r + 2 * kDim);
        const Vec x3 = *reinterpret_cast<const Vec*>(res_r + 3 * kDim);
        uint16_t* so = stream + (size_t)r * kHcDim + d0;
        const float* comb_r = comb + (size_t)r * (kHc * kHc);
        float yr[kHasYraw && !kSmYr ? N : 1];
        if constexpr (kHasYraw && !kSmYr) {
#pragma unroll
          for (int m = 0; m < N; ++m) yr[m] = 0.f;
        }
#pragma unroll 1
        for (int c = 0; c < kHc; ++c) {
          const float po_c = __ldg(post + r * kHc + c);
          const float pr_c = kHasYraw ? __ldg(pre + r * kHc + c) : 0.f;
          const float cb0 = __ldg(comb_r + c);
          const float cb1 = __ldg(comb_r + 4 + c);
          const float cb2 = __ldg(comb_r + 8 + c);
          const float cb3 = __ldg(comb_r + 12 + c);
          Vec vo{};
#pragma unroll
          for (int m = 0; m < N / 2; ++m) {
            const uint32_t pw = bulk_hc_pair_step(vec_word(sv, m), vec_word(x0, m), vec_word(x1, m),
                                                  vec_word(x2, m), vec_word(x3, m), po_c, cb0, cb1, cb2, cb3);
            vec_set(vo, m, pw);
            if constexpr (kHasYraw) {
              const float t0_y = __fmul_rn(pr_c, bf2f((uint16_t)(pw & 0xFFFFu)));
              const float t1_y = __fmul_rn(pr_c, bf2f((uint16_t)(pw >> 16)));
              if constexpr (kSmYr) {
                sm_yr[2 * m][threadIdx.x] = (c == 0) ? t0_y : __fadd_rn(sm_yr[2 * m][threadIdx.x], t0_y);
                sm_yr[2 * m + 1][threadIdx.x] = (c == 0) ? t1_y : __fadd_rn(sm_yr[2 * m + 1][threadIdx.x], t1_y);
              } else {
                yr[2 * m] = (c == 0) ? t0_y : __fadd_rn(yr[2 * m], t0_y);
                yr[2 * m + 1] = (c == 0) ? t1_y : __fadd_rn(yr[2 * m + 1], t1_y);
              }
            }
          }
          *reinterpret_cast<Vec*>(so + (size_t)c * kDim) = vo;
        }
        if constexpr (kHasYraw) {
          if constexpr (kSmYr) {
            Vec yv{};
#pragma unroll
            for (int m = 0; m < N / 2; ++m) {
              const uint16_t b0 = f2bf(sm_yr[2 * m][threadIdx.x]);
              const uint16_t b1 = f2bf(sm_yr[2 * m + 1][threadIdx.x]);
              vec_set(yv, m, (uint32_t)b0 | ((uint32_t)b1 << 16));
            }
            *reinterpret_cast<Vec*>(yraw + (size_t)r * kDim + d0) = yv;
          } else {
            *reinterpret_cast<Vec*>(yraw + (size_t)r * kDim + d0) = pack_bf16<N>(yr);
          }
        }
      }
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; ++i) {
    const uint64_t s = s0 + 2 * i;
    if (i + 1 == nchunks) launch_dependents();
    comm::wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  comm::finish_grid(ch, s0 + 2 * nchunks - 1);
}

void allreduce_bulk_hc(const comm::DevChannel& ch, const void* part, bool f32, bool bf16_wire, int R, const bf16* res,
                       const float* post, const float* comb, const float* pre, bf16* stream, bf16* yraw, bf16* sub,
                       cudaStream_t s) {
  static const int blocks = [] {
    int b = getenv("DSGB10_WIDE_AR_BLOCKS") ? atoi(getenv("DSGB10_WIDE_AR_BLOCKS")) : 32;
    return b < 1 ? 1 : b > 48 ? 48 : b;
  }();
  const bool wire_bf16 = !f32 || bf16_wire;
  const size_t nbytes = (size_t)R * kDim * (wire_bf16 ? 2 : 4);
  const uint32_t chunk = wire_bf16 ? (ch.cap & ~63u) : (ch.cap & ~127u);
  const uint8_t* p = static_cast<const uint8_t*>(part);
  const uint16_t* r = reinterpret_cast<const uint16_t*>(res);
  uint16_t* st_o = reinterpret_cast<uint16_t*>(stream);
  uint16_t* yr_o = reinterpret_cast<uint16_t*>(yraw);
  uint16_t* sb_o = reinterpret_cast<uint16_t*>(sub);
  if (const int ns = fused_bulk_nospill_mode()) {
    static bool logged = false;
    if (!logged && ch.rank == 0) {
      std::fprintf(stderr,
                   "fused: rank 0: DSGB10_FUSED_BULK_NOSPILL=%d (k_allreduce_bulk_hc_nospill, %d threads, STACK:0, 0-ULP)\n",
                   ns, ns == 2 ? 1024 : 512);
      logged = true;
    }
    const bool has_yraw = (yraw != nullptr);
    auto launch_ns = [&]<int NT>() {
      if (!f32) {
        if (has_yraw)
          attn::launch(k_allreduce_bulk_hc_nospill<false, true, true, NT>, dim3(blocks), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, r, post, comb, pre, st_o, yr_o, sb_o);
        else
          attn::launch(k_allreduce_bulk_hc_nospill<false, true, false, NT>, dim3(blocks), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, r, post, comb, pre, st_o, yr_o, sb_o);
      } else if (bf16_wire) {
        if (has_yraw)
          attn::launch(k_allreduce_bulk_hc_nospill<true, true, true, NT>, dim3(blocks), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, r, post, comb, pre, st_o, yr_o, sb_o);
        else
          attn::launch(k_allreduce_bulk_hc_nospill<true, true, false, NT>, dim3(blocks), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, r, post, comb, pre, st_o, yr_o, sb_o);
      } else {
        if (has_yraw)
          attn::launch(k_allreduce_bulk_hc_nospill<true, false, true, NT>, dim3(blocks), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, r, post, comb, pre, st_o, yr_o, sb_o);
        else
          attn::launch(k_allreduce_bulk_hc_nospill<true, false, false, NT>, dim3(blocks), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, r, post, comb, pre, st_o, yr_o, sb_o);
      }
    };
    if (ns == 2) launch_ns.operator()<1024>();
    else launch_ns.operator()<512>();
    return;
  }
  if (fused_ar_512()) {
    if (!f32)
      attn::launch(k_allreduce_bulk_hc<false, true, 512>, dim3(blocks), dim3(512), 0, s, true, ch, p, nbytes, chunk, r,
                   post, comb, pre, st_o, yr_o, sb_o);
    else if (bf16_wire)
      attn::launch(k_allreduce_bulk_hc<true, true, 512>, dim3(blocks), dim3(512), 0, s, true, ch, p, nbytes, chunk, r,
                   post, comb, pre, st_o, yr_o, sb_o);
    else
      attn::launch(k_allreduce_bulk_hc<true, false, 512>, dim3(blocks), dim3(512), 0, s, true, ch, p, nbytes, chunk, r,
                   post, comb, pre, st_o, yr_o, sb_o);
  } else {
    if (!f32)
      attn::launch(k_allreduce_bulk_hc<false, true, 1024>, dim3(blocks), dim3(1024), 0, s, true, ch, p, nbytes, chunk, r,
                   post, comb, pre, st_o, yr_o, sb_o);
    else if (bf16_wire)
      attn::launch(k_allreduce_bulk_hc<true, true, 1024>, dim3(blocks), dim3(1024), 0, s, true, ch, p, nbytes, chunk, r,
                   post, comb, pre, st_o, yr_o, sb_o);
    else
      attn::launch(k_allreduce_bulk_hc<true, false, 1024>, dim3(blocks), dim3(1024), 0, s, true, ch, p, nbytes, chunk, r,
                   post, comb, pre, st_o, yr_o, sb_o);
  }
}

template <bool kInF32, bool kBf16Wire, int kNT = 1024>
__global__ void __launch_bounds__(kNT, 1)
    k_allreduce_bulk_hc_strip(comm::DevChannel ch, const uint8_t* __restrict__ part, size_t nbytes, uint32_t chunk,
                              int col0, int cols, int part_stride, int part_col0, const uint16_t* __restrict__ res,
                              const float* __restrict__ post, const float* __restrict__ comb,
                              const float* __restrict__ pre, uint16_t* __restrict__ stream,
                              uint16_t* __restrict__ yraw, uint16_t* __restrict__ sub) {
  constexpr bool kWireBf16 = !kInF32 || kBf16Wire;
  constexpr int N = kWireBf16 ? 8 : 4;
  using Vec = std::conditional_t<kWireBf16, uint4, uint2>;
  wait_prev();
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    const size_t elem_base = i * (size_t)(kWireBf16 ? (chunk / 2) : (chunk / 4));
    uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    if constexpr (kInF32 && kBf16Wire) {
      const float4* fin = reinterpret_cast<const float4*>(part);
      for (uint32_t j = t0; j < chunks; j += stride) {
        const size_t elem = elem_base + (size_t)j * 8;
        const int r = (int)(elem / cols), d_rel = (int)(elem % cols);
        const size_t idx4 = ((size_t)r * part_stride + part_col0 + d_rel) >> 2;
        const float4 a = fin[idx4], b = fin[idx4 + 1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
        sb[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
      }
    } else {
      constexpr int kElemBytes = kInF32 ? 4 : 2;
      for (uint32_t j = t0; j < chunks; j += stride) {
        const size_t elem = elem_base + (size_t)j * N;
        const int r = (int)(elem / cols), d_rel = (int)(elem % cols);
        const size_t off = ((size_t)r * part_stride + part_col0 + d_rel) * kElemBytes;
        sb[j] = *reinterpret_cast<const uint4*>(part + off);
      }
    }
    comm::post_grid(ch, s, len(i), comm::kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    comm::wait_all(ch, s);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    if constexpr (kWireBf16) {
      uint4* red = reinterpret_cast<uint4*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        uint32_t w[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * m], f[2 * m + 1]);
          w[m] = *(const uint32_t*)&b;
        }
        red[j] = make_uint4(w[0], w[1], w[2], w[3]);
      }
      comm::post_grid(ch, s + 1, len(i) / 4);
    } else {
      uint2* red = reinterpret_cast<uint2*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        const float4 a = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        const __nv_bfloat16 b[4] = {__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y), __float2bfloat16_rn(a.z),
                                    __float2bfloat16_rn(a.w)};
        red[j] = *(const uint2*)b;
      }
      comm::post_grid(ch, s + 1, len(i) / 8);
    }
  };
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    const size_t elem_base = i * (size_t)(kWireBf16 ? (chunk / 2) : (chunk / 4));
    for (int k = 0; k < kRanks; ++k) {
      const uint8_t* p = comm::src(ch, s + 1, k);
      for (uint32_t j = t0; j < qchunks; j += stride) {
        Vec sv;
        if constexpr (kWireBf16) sv = comm::ld_cv16(p + (size_t)j * 16);
        else sv = __ldcv(reinterpret_cast<const uint2*>(p) + j);
        const size_t elem = elem_base + ((size_t)k * qchunks + j) * N;
        const int r = (int)(elem / cols), d0 = col0 + (int)(elem % cols);
        if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = sv;
        Vec xin[kHc];
#pragma unroll
        for (int c = 0; c < kHc; ++c)
          xin[c] = *reinterpret_cast<const Vec*>(res + (size_t)r * kHcDim + (size_t)c * kDim + d0);
        uint16_t* so = stream + (size_t)r * kHcDim;
        float yr[N];
#pragma unroll
        for (int m = 0; m < N; ++m) yr[m] = 0.f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
          const float po_c = __ldg(post + r * kHc + c);
          const float pr_c = yraw ? __ldg(pre + r * kHc + c) : 0.f;
          const float cb0 = __ldg(comb + r * kHc * kHc + c);
          const float cb1 = __ldg(comb + r * kHc * kHc + 4 + c);
          const float cb2 = __ldg(comb + r * kHc * kHc + 8 + c);
          const float cb3 = __ldg(comb + r * kHc * kHc + 12 + c);
          Vec vo{};
#pragma unroll
          for (int j = 0; j < N / 2; ++j) {
            const uint32_t sw = vec_word(sv, j);
            const uint32_t xw0 = vec_word(xin[0], j);
            const uint32_t xw1 = vec_word(xin[1], j);
            const uint32_t xw2 = vec_word(xin[2], j);
            const uint32_t xw3 = vec_word(xin[3], j);
            const float vm0 = bf2f((uint16_t)(sw & 0xFFFFu));
            const float vm1 = bf2f((uint16_t)(sw >> 16));
            float a0 = __fadd_rn(__fmul_rn(cb0, bf2f((uint16_t)(xw0 & 0xFFFFu))), __fmul_rn(cb1, bf2f((uint16_t)(xw1 & 0xFFFFu))));
            a0 = __fadd_rn(a0, __fmul_rn(cb2, bf2f((uint16_t)(xw2 & 0xFFFFu))));
            a0 = __fadd_rn(a0, __fmul_rn(cb3, bf2f((uint16_t)(xw3 & 0xFFFFu))));
            const uint16_t yb0 = f2bf(__fadd_rn(__fmul_rn(po_c, vm0), a0));
            float a1 = __fadd_rn(__fmul_rn(cb0, bf2f((uint16_t)(xw0 >> 16))), __fmul_rn(cb1, bf2f((uint16_t)(xw1 >> 16))));
            a1 = __fadd_rn(a1, __fmul_rn(cb2, bf2f((uint16_t)(xw2 >> 16))));
            a1 = __fadd_rn(a1, __fmul_rn(cb3, bf2f((uint16_t)(xw3 >> 16))));
            const uint16_t yb1 = f2bf(__fadd_rn(__fmul_rn(po_c, vm1), a1));
            vec_set(vo, j, (uint32_t)yb0 | ((uint32_t)yb1 << 16));
            if (yraw) {
              const float t0 = __fmul_rn(pr_c, bf2f(yb0));
              const float t1 = __fmul_rn(pr_c, bf2f(yb1));
              yr[2 * j] = (c == 0) ? t0 : __fadd_rn(yr[2 * j], t0);
              yr[2 * j + 1] = (c == 0) ? t1 : __fadd_rn(yr[2 * j + 1], t1);
            }
          }
          *reinterpret_cast<Vec*>(so + (size_t)c * kDim + d0) = vo;
        }
        if (yraw) *reinterpret_cast<Vec*>(yraw + (size_t)r * kDim + d0) = pack_bf16<N>(yr);
      }
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; ++i) {
    const uint64_t s = s0 + 2 * i;
    if (i + 1 == nchunks) launch_dependents();
    comm::wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  comm::finish_grid(ch, s0 + 2 * nchunks - 1);
}

// MEGA16A (0-ULP, STACK:0): register-lean k_allreduce_bulk_hc_strip variant with 32-bit cols_vec div
// in both scatter() and gather(), compile-time kHasYraw, #pragma unroll 1 on c=0..3, and conflict-free
// sm_yr[N][1024] for kNT=1024 && kHasYraw.
template <bool kInF32, bool kBf16Wire, bool kHasYraw, int kNT>
__global__ void __launch_bounds__(kNT, 1)
    k_allreduce_bulk_hc_strip_nospill(comm::DevChannel ch, const uint8_t* __restrict__ part, size_t nbytes,
                                      uint32_t chunk, int col0, int cols, int part_stride, int part_col0,
                                      const uint16_t* __restrict__ res, const float* __restrict__ post,
                                      const float* __restrict__ comb, const float* __restrict__ pre,
                                      uint16_t* __restrict__ stream, uint16_t* __restrict__ yraw,
                                      uint16_t* __restrict__ sub) {
  constexpr bool kWireBf16 = !kInF32 || kBf16Wire;
  constexpr int N = kWireBf16 ? 8 : 4;
  constexpr bool kSmYr = (kNT > 512) && kHasYraw;
  using Vec = std::conditional_t<kWireBf16, uint4, uint2>;
  __shared__ float sm_yr[kSmYr ? N : 1][kSmYr ? kNT : 1];
  wait_prev();
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  const uint32_t chunk_vecs = chunk >> 4;
  const uint32_t cols_vec = (uint32_t)(cols / N);
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    const uint32_t base_vec = (uint32_t)(i * (size_t)chunk_vecs);
    uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    if constexpr (kInF32 && kBf16Wire) {
      const float4* fin = reinterpret_cast<const float4*>(part);
      for (uint32_t j = t0; j < chunks; j += stride) {
        const uint32_t vec_idx = base_vec + j;
        const int r = (int)(vec_idx / cols_vec);
        const int d_rel = (int)(vec_idx % cols_vec) * 8;
        const size_t idx4 = ((size_t)r * part_stride + part_col0 + d_rel) >> 2;
        const float4 a = fin[idx4], b = fin[idx4 + 1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
        sb[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
      }
    } else {
      constexpr int kElemBytes = kInF32 ? 4 : 2;
      for (uint32_t j = t0; j < chunks; j += stride) {
        const uint32_t vec_idx = base_vec + j;
        const int r = (int)(vec_idx / cols_vec);
        const int d_rel = (int)(vec_idx % cols_vec) * N;
        const size_t off = ((size_t)r * part_stride + part_col0 + d_rel) * kElemBytes;
        sb[j] = *reinterpret_cast<const uint4*>(part + off);
      }
    }
    comm::post_grid(ch, s, len(i), comm::kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    comm::wait_all(ch, s);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    if constexpr (kWireBf16) {
      uint4* red = reinterpret_cast<uint4*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
        red[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
      }
      comm::post_grid(ch, s + 1, len(i) / 4);
    } else {
      uint2* red = reinterpret_cast<uint2*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        const float4 a = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        red[j] = make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
      }
      comm::post_grid(ch, s + 1, len(i) / 8);
    }
  };
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    const uint32_t base_vec = (uint32_t)(i * (size_t)chunk_vecs);
    for (int k = 0; k < kRanks; ++k) {
      const uint8_t* p = comm::src(ch, s + 1, k);
      const uint32_t k_vec = base_vec + (uint32_t)k * qchunks;
      for (uint32_t j = t0; j < qchunks; j += stride) {
        Vec sv;
        if constexpr (kWireBf16) sv = comm::ld_cv16(p + (size_t)j * 16);
        else sv = __ldcv(reinterpret_cast<const uint2*>(p) + j);
        const uint32_t vec_idx = k_vec + j;
        const int r = (int)(vec_idx / cols_vec);
        const int d0 = col0 + (int)(vec_idx % cols_vec) * N;
        if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = sv;
        const uint16_t* res_r = res + (size_t)r * kHcDim + d0;
        const Vec x0 = *reinterpret_cast<const Vec*>(res_r);
        const Vec x1 = *reinterpret_cast<const Vec*>(res_r + kDim);
        const Vec x2 = *reinterpret_cast<const Vec*>(res_r + 2 * kDim);
        const Vec x3 = *reinterpret_cast<const Vec*>(res_r + 3 * kDim);
        uint16_t* so = stream + (size_t)r * kHcDim + d0;
        const float* comb_r = comb + (size_t)r * (kHc * kHc);
        float yr[kHasYraw && !kSmYr ? N : 1];
        if constexpr (kHasYraw && !kSmYr) {
#pragma unroll
          for (int m = 0; m < N; ++m) yr[m] = 0.f;
        }
#pragma unroll 1
        for (int c = 0; c < kHc; ++c) {
          const float po_c = __ldg(post + r * kHc + c);
          const float pr_c = kHasYraw ? __ldg(pre + r * kHc + c) : 0.f;
          const float cb0 = __ldg(comb_r + c);
          const float cb1 = __ldg(comb_r + 4 + c);
          const float cb2 = __ldg(comb_r + 8 + c);
          const float cb3 = __ldg(comb_r + 12 + c);
          Vec vo{};
#pragma unroll
          for (int m = 0; m < N / 2; ++m) {
            const uint32_t pw = bulk_hc_pair_step(vec_word(sv, m), vec_word(x0, m), vec_word(x1, m),
                                                  vec_word(x2, m), vec_word(x3, m), po_c, cb0, cb1, cb2, cb3);
            vec_set(vo, m, pw);
            if constexpr (kHasYraw) {
              const float t0_y = __fmul_rn(pr_c, bf2f((uint16_t)(pw & 0xFFFFu)));
              const float t1_y = __fmul_rn(pr_c, bf2f((uint16_t)(pw >> 16)));
              if constexpr (kSmYr) {
                sm_yr[2 * m][threadIdx.x] = (c == 0) ? t0_y : __fadd_rn(sm_yr[2 * m][threadIdx.x], t0_y);
                sm_yr[2 * m + 1][threadIdx.x] = (c == 0) ? t1_y : __fadd_rn(sm_yr[2 * m + 1][threadIdx.x], t1_y);
              } else {
                yr[2 * m] = (c == 0) ? t0_y : __fadd_rn(yr[2 * m], t0_y);
                yr[2 * m + 1] = (c == 0) ? t1_y : __fadd_rn(yr[2 * m + 1], t1_y);
              }
            }
          }
          *reinterpret_cast<Vec*>(so + (size_t)c * kDim) = vo;
        }
        if constexpr (kHasYraw) {
          if constexpr (kSmYr) {
            Vec yv{};
#pragma unroll
            for (int m = 0; m < N / 2; ++m) {
              const uint16_t b0 = f2bf(sm_yr[2 * m][threadIdx.x]);
              const uint16_t b1 = f2bf(sm_yr[2 * m + 1][threadIdx.x]);
              vec_set(yv, m, (uint32_t)b0 | ((uint32_t)b1 << 16));
            }
            *reinterpret_cast<Vec*>(yraw + (size_t)r * kDim + d0) = yv;
          } else {
            *reinterpret_cast<Vec*>(yraw + (size_t)r * kDim + d0) = pack_bf16<N>(yr);
          }
        }
      }
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; ++i) {
    const uint64_t s = s0 + 2 * i;
    if (i + 1 == nchunks) launch_dependents();
    comm::wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  comm::finish_grid(ch, s0 + 2 * nchunks - 1);
}

void allreduce_bulk_hc_strip(const comm::DevChannel& ch, const void* part, bool f32, bool bf16_wire, int R, int col0,
                             int cols, int part_stride, const bf16* res, const float* post, const float* comb,
                             const float* pre, bf16* stream, bf16* yraw, bf16* sub, int blocks, cudaStream_t s) {
  if (col0 < 0 || cols < 128 || (cols & 127) || col0 + cols > kDim)
    die("allreduce_bulk_hc_strip: bad strip col0=%d cols=%d", col0, cols);
  const int b = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const bool wire_bf16 = !f32 || bf16_wire;
  const size_t nbytes = (size_t)R * cols * (wire_bf16 ? 2 : 4);
  if (nbytes % (wire_bf16 ? 64 : 128))
    die("allreduce_bulk_hc_strip: unaligned nbytes=%zu (R=%d cols=%d)", nbytes, R, cols);
  const uint32_t chunk = wire_bf16 ? (ch.cap & ~63u) : (ch.cap & ~127u);
  const int part_col0 = (part_stride == kDim) ? col0 : 0;
  const uint8_t* p = static_cast<const uint8_t*>(part);
  const uint16_t* r = reinterpret_cast<const uint16_t*>(res);
  uint16_t* st_o = reinterpret_cast<uint16_t*>(stream);
  uint16_t* yr_o = reinterpret_cast<uint16_t*>(yraw);
  uint16_t* sb_o = reinterpret_cast<uint16_t*>(sub);
  if (const int ns = fused_bulk_nospill_mode()) {
    static bool logged = false;
    if (!logged && ch.rank == 0) {
      std::fprintf(stderr,
                   "fused: rank 0: DSGB10_FUSED_BULK_NOSPILL=%d (k_allreduce_bulk_hc_strip_nospill, %d threads, STACK:0, 0-ULP)\n",
                   ns, ns == 2 ? 1024 : 512);
      logged = true;
    }
    const bool has_yraw = (yraw != nullptr);
    auto launch_ns = [&]<int NT>() {
      if (!f32) {
        if (has_yraw)
          attn::launch(k_allreduce_bulk_hc_strip_nospill<false, true, true, NT>, dim3(b), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
        else
          attn::launch(k_allreduce_bulk_hc_strip_nospill<false, true, false, NT>, dim3(b), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
      } else if (bf16_wire) {
        if (has_yraw)
          attn::launch(k_allreduce_bulk_hc_strip_nospill<true, true, true, NT>, dim3(b), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
        else
          attn::launch(k_allreduce_bulk_hc_strip_nospill<true, true, false, NT>, dim3(b), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
      } else {
        if (has_yraw)
          attn::launch(k_allreduce_bulk_hc_strip_nospill<true, false, true, NT>, dim3(b), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
        else
          attn::launch(k_allreduce_bulk_hc_strip_nospill<true, false, false, NT>, dim3(b), dim3(NT), 0, s, true, ch, p,
                       nbytes, chunk, col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
      }
    };
    if (ns == 2) launch_ns.operator()<1024>();
    else launch_ns.operator()<512>();
    return;
  }
  if (fused_ar_512()) {
    if (!f32)
      attn::launch(k_allreduce_bulk_hc_strip<false, true, 512>, dim3(b), dim3(512), 0, s, true, ch, p, nbytes, chunk,
                   col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
    else if (bf16_wire)
      attn::launch(k_allreduce_bulk_hc_strip<true, true, 512>, dim3(b), dim3(512), 0, s, true, ch, p, nbytes, chunk,
                   col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
    else
      attn::launch(k_allreduce_bulk_hc_strip<true, false, 512>, dim3(b), dim3(512), 0, s, true, ch, p, nbytes, chunk,
                   col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
  } else {
    if (!f32)
      attn::launch(k_allreduce_bulk_hc_strip<false, true, 1024>, dim3(b), dim3(1024), 0, s, true, ch, p, nbytes, chunk,
                   col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
    else if (bf16_wire)
      attn::launch(k_allreduce_bulk_hc_strip<true, true, 1024>, dim3(b), dim3(1024), 0, s, true, ch, p, nbytes, chunk,
                   col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
    else
      attn::launch(k_allreduce_bulk_hc_strip<true, false, 1024>, dim3(b), dim3(1024), 0, s, true, ch, p, nbytes, chunk,
                   col0, cols, part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o);
  }
}

void allreduce_hc(const comm::DevChannel& ch, const void* part, bool f32, int R, const bf16* res, const float* post,
                  const float* comb, const float* pre, bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s) {
  float *pr = const_cast<float*>(pre), *po = const_cast<float*>(post), *cb = const_cast<float*>(comb);
  if (f32) launch_allreduce_hc<true, false>(ch, part, R, nullptr, 0, nullptr, nullptr, res, pr, po, cb, stream, yraw, sub, s);
  else launch_allreduce_hc<false, false>(ch, part, R, nullptr, 0, nullptr, nullptr, res, pr, po, cb, stream, yraw, sub, s);
}

void allreduce_hc_mix(const comm::DevChannel& ch, const void* part, bool f32, int R, const float* chunks, int nchunks,
                      const float* scale, const float* base, const bf16* res, float* pre, float* post, float* comb,
                      bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s) {
  if (f32) launch_allreduce_hc<true, true>(ch, part, R, chunks, nchunks, scale, base, res, pre, post, comb, stream, yraw, sub, s);
  else launch_allreduce_hc<false, true>(ch, part, R, chunks, nchunks, scale, base, res, pre, post, comb, stream, yraw, sub, s);
}

static void launch_ag(const comm::DevChannel& ch, const uint8_t* pack, int R, int ncomp, bf16* qa, bf16* kv,
                      float* ckv, float* csc, const float* chunks, int nchunks, float* mix, cudaStream_t s) {
  static const int ct = getenv("DSGB10_AG_ATTN_CTA") ? atoi(getenv("DSGB10_AG_ATTN_CTA")) : 4;
  if ((ct != 1 && ct != 4) || ncomp < 0 || ncomp > 2) die("attention gather: CTAs=%d ncomp=%d", ct, ncomp);
  auto run = [&]<int C>() {
    auto kernel = ncomp == 0 ? k_allgather_attn<0, C> : ncomp == 1 ? k_allgather_attn<1, C> : k_allgather_attn<2, C>;
    attn::launch(kernel, dim3(kRanks * C), dim3(256), 0, s, true, ch, pack, R,
                 (uint32_t)attn_pack_bytes(R, ncomp), qa, kv, ckv, csc, chunks, nchunks, mix);
  };
  if (ct == 1) run.operator()<1>();
  else run.operator()<4>();
}

void allgather_attn(const comm::DevChannel& ch, const uint8_t* pack, int R, int ncomp, bf16* qa, bf16* kv, float* ckv,
                    float* csc, cudaStream_t s) {
  launch_ag(ch, pack, R, ncomp, qa, kv, ckv, csc, nullptr, 0, nullptr, s);
}

void allgather_attn_mix(const comm::DevChannel& ch, const uint8_t* pack, int R, int ncomp, const float* chunks,
                        int nchunks, bf16* qa, bf16* kv, float* ckv, float* csc, float* mix, cudaStream_t s) {
  const size_t bytes = attn_pack_bytes(R, ncomp) + (size_t)R * kMixStride * 4;
  if (R < 1 || R > kMaxRows || nchunks < 1 || nchunks > kMaxChunks || bytes > ch.cap)
    die("allgather_attn_mix: %d rows, %d chunks, %zu bytes (cap %u)", R, nchunks, bytes, ch.cap);
  launch_ag(ch, pack, R, ncomp, qa, kv, ckv, csc, chunks, nchunks, mix, s);
}

void mix_allreduce(const comm::DevChannel& ch, const float* chunks, int nchunks, int R, const float* scale,
                   const float* base, float* pre, float* post, float* comb, cudaStream_t s) {
  if (R < 1 || R > kMaxRows || nchunks < 1 || nchunks > kMaxChunks || (size_t)R * kMixStride * 4 > ch.cap)
    die("mix_allreduce: %d rows, %d chunks (cap %u)", R, nchunks, ch.cap);
  static const int mix_ar_max_cta = [] {
    if (const char* e = getenv("DSGB10_MIX_AR_CTA")) {
      const int v = atoi(e);
      return v < 1 ? 1 : v > 4 ? 4 : v;
    }
    if (const char* e = getenv("DSGB10_AR_BULK_OPT")) return atoi(e) ? 4 : 1;
    return 4;
  }();
  if (R <= kLowRows)
    attn::launch(k_mix_allreduce<kLowRows>, dim3(1), dim3(32 * kLowRows), 0, s, false, ch, chunks, nchunks, R, scale, base,
                 pre, post, comb);
  else if (R <= kDecodeRows)
    attn::launch(k_mix_allreduce<kDecodeRows>, dim3(1), dim3(32 * kDecodeRows), 0, s, false, ch, chunks, nchunks, R, scale,
                 base, pre, post, comb);
  else
    attn::launch(k_mix_allreduce<kMaxRows>, dim3(mix_ar_max_cta > 1 ? std::min(mix_ar_max_cta, (R + 31) / 32) : 1),
                 dim3(32 * 32), 0, s, false, ch, chunks, nchunks, R, scale, base, pre, post, comb);
}

void mix_ranks(const float* mix, int R, const float* scale, const float* base, float* pre, float* post, float* comb,
               cudaStream_t s) {
  if (R < 1 || R > kMaxRows) die("mix_ranks: %d rows", R);
  attn::launch(k_mix_ranks, dim3(1), dim3(32 * std::min(R, kDecodeRows)), 0, s, false, mix, R, scale, base, pre, post,
               comb);
}

// W38_4_FUSED_AR_MHC_FUSED_DEF: DSGB10_FUSED_AR_MHC=1 (default 0)
namespace {
int g_w38_fused_ar_mhc_override = -1;
}  // namespace

// W41_FUSED_AR_MHC_MAXR_IMPL
int fused_ar_mhc_maxr() {
  if (g_w38_fused_ar_mhc_override == 0) return 0;
  static const int maxr = [] {
    const char* e = std::getenv("DSGB10_FUSED_AR_MHC");
    if (!e || std::atoi(e) == 0) return 0;
    const char* em = std::getenv("DSGB10_FUSED_AR_MHC_MAXR");
    int r = em ? std::atoi(em) : 8;
    if (r < 1) r = 8;
    if (r > kDecodeRows) r = kDecodeRows;
    std::fprintf(stderr, "model: DSGB10_FUSED_AR_MHC=1 (W41 0-ULP fused AR+mHC+RMSNorm+Quant, R=1..%d)\n", r);
    return r;
  }();
  return (g_w38_fused_ar_mhc_override > 0 && maxr == 0) ? 8 : maxr;
}

int w42_fused_attn_maxr() {
  static const int maxr = [] {
    const char* e = std::getenv("DSGB10_W42_FUSED_ATTN_MAXR");
    int r = e ? std::atoi(e) : 0;
    if (r < 0) r = 0;
    if (r > 48) r = 48;
    if (r > 0) std::fprintf(stderr, "model: DSGB10_W42_FUSED_ATTN_MAXR=%d (W42 0-ULP 1-phase fused Attn AR+mHC+RMSNorm+Quant R=17..%d)\n", r, r);
    return r;
  }();
  return maxr;
}
int w42_fused_ffn_maxr() {
  static const int maxr = [] {
    const char* e = std::getenv("DSGB10_W42_FUSED_FFN_MAXR");
    int r = e ? std::atoi(e) : 0;
    if (r < 0) r = 0;
    if (r > 48) r = 48;
    if (r > 0) std::fprintf(stderr, "model: DSGB10_W42_FUSED_FFN_MAXR=%d (W42 0-ULP 1-phase fused FFN AR+mHC+RMSNorm+Quant R=17..%d)\n", r, r);
    return r;
  }();
  return maxr;
}
bool fused_ar_mhc_enabled() { return fused_ar_mhc_maxr() > 0; }

void set_fused_ar_mhc_override(int mode) { g_w38_fused_ar_mhc_override = mode; }

void allreduce_hc_rmsnorm_quant(const comm::DevChannel& ch, const void* part, bool f32, int R, const bf16* res,
                                const float* post, const float* comb, const float* pre, const bf16* norm_w, float eps,
                                bf16* stream, uint8_t* xq, uint8_t* xs, bf16* y_norm_opt, bf16* yraw_opt,
                                bf16* sub_opt, cudaStream_t s, uint8_t* xq4, uint8_t* xs4, bool norm256) {
  if (!norm_w) {
    allreduce_hc(ch, part, f32, R, res, post, comb, pre, stream, yraw_opt, sub_opt, s);
    return;
  }
  float *pr = const_cast<float*>(pre), *po = const_cast<float*>(post), *cb = const_cast<float*>(comb);
  if (f32)
    w38::launch_fused_ar_mhc<true, false>(ch, part, R, nullptr, 0, nullptr, nullptr, res, pr, po, cb, norm_w, eps,
                                          stream, xq, xs, xq4, xs4, y_norm_opt, yraw_opt, sub_opt, norm256, s);
  else
    w38::launch_fused_ar_mhc<false, false>(ch, part, R, nullptr, 0, nullptr, nullptr, res, pr, po, cb, norm_w, eps,
                                           stream, xq, xs, xq4, xs4, y_norm_opt, yraw_opt, sub_opt, norm256, s);
}

}  // namespace model::ops
