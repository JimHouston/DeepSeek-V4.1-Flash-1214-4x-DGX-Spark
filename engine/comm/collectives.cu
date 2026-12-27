// Standalone collectives on the ring (collectives.h), built from the ring_dev.cuh halves.
#include "comm/collectives.h"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace comm {
namespace {

constexpr int kThreads = 1024;  // one 16-byte chunk per thread up to 16 KiB in a single block

// WAVE36A_COLLECTIVES_FASTDIV_U4: Bonelli Wave 4 FastDiv (exact Granlund-Montgomery unsigned 32-bit div/mod
// via single __umulhi, valid for all n in [0, 2^32-1] and d in [1, 2^32-1]) + contiguous fast paths
// in reduce_scatter_bulk_kernel & alltoall_rows_kernel + uint4 gather in allreduce_bulk_f32_bf16_kernel.
struct FastDiv {
  uint32_t d = 1;
  uint32_t mul = 0;
  uint32_t sh1 = 0;
  uint32_t sh2 = 0;
  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    const uint32_t t = __umulhi(n, mul);
    q = (t + ((n - t) >> sh1)) >> sh2;
    r = n - q * d;
  }
};

inline FastDiv make_fast_div(uint32_t d) {
  FastDiv fd{};
  fd.d = d;
  if (d <= 1u) return fd;
  const uint32_t l = 32u - (uint32_t)__builtin_clz(d - 1u);
  fd.sh1 = 1u;
  fd.sh2 = l - 1u;
  if ((d & (d - 1u)) != 0u) {
    fd.mul = (uint32_t)((((1ull << l) - (uint64_t)d) << 32) / (uint64_t)d + 1ull);
  }
  return fd;
}

#ifdef DSGB10_COMM_TEST_HOOKS
// Test only: compiled into ring_test's copy of this library (dsgb10_comm_test) and out of every other build. One
// block of a pipelined reduce-scatter, all-to-all or multi-buffer all-gather stalls for ns after posting piece
// i + 1 and before reading piece i, at i = `piece` (or npieces - 4 if negative: the last piece whose send buffer
// the short last piece reuses). That holds open the window wait_posted closes (docs/ring.md, the pipelined
// reduce-scatters' race); the all-gather needs no wait, as each unit of its send buffer has one thread.
struct TestStall {
  uint32_t ns;
  int block, piece;
};
__device__ TestStall g_test_stall;
__device__ __forceinline__ void stall_for_test(size_t i, size_t npieces) {
  const TestStall t = g_test_stall;
  if (!t.ns || (int)blockIdx.x != t.block || (long)i != (t.piece < 0 ? (long)npieces - 4 : (long)t.piece)) return;
  if (threadIdx.x == 0) {
    uint64_t t0, tn;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tn));
    while (tn - t0 < t.ns);
  }
  __syncthreads();
}
#define TEST_STALL(i, npieces) stall_for_test(i, npieces)
#else
#define TEST_STALL(i, npieces) ((void)0)
#endif

// The sum of the four contributions' 16 bytes at offset off, as 16 bytes of the same element type.
template <bool kBf16>
__device__ __forceinline__ uint4 reduce16(const DevChannel& ch, uint64_t s, size_t off) {
  if constexpr (kBf16) {
    float f[8];
    sum8_bf16(ch, s, off, f);
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * j], f[2 * j + 1]);
      w[j] = *(uint32_t*)&b;
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
  } else {
    float4 a = sum4_f32(ch, s, off);
    return make_uint4(__float_as_uint(a.x), __float_as_uint(a.y), __float_as_uint(a.z), __float_as_uint(a.w));
  }
}

template <bool kBf16>
__global__ void __launch_bounds__(kThreads) allreduce_kernel(DevChannel ch, const uint4* in, uint4* out, uint32_t nbytes) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint32_t chunks = nbytes / 16;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (uint32_t c = t0; c < chunks; c += stride) sb[c] = in[c];
  post_grid(ch, s, nbytes);
  wait_all(ch, s);
  for (uint32_t c = t0; c < chunks; c += stride) out[c] = reduce16<kBf16>(ch, s, (size_t)c * 16);
  finish_grid(ch, s);
}

template <bool kBf16>
__global__ void __launch_bounds__(kThreads) reduce_scatter_kernel(DevChannel ch, const uint4* in, uint4* out, uint32_t nbytes) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint32_t chunks = nbytes / 16, qchunks = chunks / 4;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (uint32_t c = t0; c < chunks; c += stride) sb[c] = in[c];
  post_grid(ch, s, nbytes, kOpReduceScatter);
  wait_all(ch, s);
  const size_t qoff = (size_t)ch.rank * qchunks * 16;
  for (uint32_t c = t0; c < qchunks; c += stride) out[c] = reduce16<kBf16>(ch, s, qoff + (size_t)c * 16);
  finish_grid(ch, s);
}

// Two collectives per chunk: reduce-scatter s (each rank sums its quarter, straight into its send
// buffer for s + 1) and all-gather s + 1. Pipelined one deep: chunk i + 1's reduce-scatter is
// posted as soon as chunk i's all-gather has arrived, and chunk i is copied out while it travels.
// That posts s + 2 before s + 1 is consumed, which the three buffer sets allow (ring.h). wait_all's
// grid barrier keeps blocks in step, so no block overwrites a buffer another block still reads.
template <bool kBf16>
__global__ void __launch_bounds__(kThreads) allreduce_bulk_kernel(DevChannel ch, const uint4* in, uint4* out, size_t nbytes,
                                                                  uint32_t chunk) {
  static_assert(kSlots >= 3, "the pipelined bulk all-reduce needs three buffer sets");
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  // copy chunk i in and post its reduce-scatter (seq s)
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    const uint4* cin = in + i * (chunk / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t j = t0; j < chunks; j += stride) sb[j] = cin[j];
    post_grid(ch, s, len(i), kOpReduceScatter);
  };
  // reduce this rank's quarter of chunk i's reduce-scatter s and post it as all-gather s + 1
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    wait_all(ch, s);
    uint4* red = (uint4*)send_buf(ch, s + 1);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    for (uint32_t j = t0; j < qchunks; j += stride) red[j] = reduce16<kBf16>(ch, s, qoff + (size_t)j * 16);
    post_grid(ch, s + 1, len(i) / 4);
  };
  // copy chunk i's all-gather s + 1 out (it has arrived)
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    uint4* cout = out + i * (chunk / 16);
    for (int k = 0; k < kRanks; k++) {
      const uint8_t* p = src(ch, s + 1, k);
      for (uint32_t j = t0; j < qchunks; j += stride) cout[(size_t)k * qchunks + j] = ld_cv16(p + (size_t)j * 16);
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; i++) {
    const uint64_t s = s0 + 2 * i;
    wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  finish_grid(ch, s0 + 2 * nchunks - 1);
}

// allreduce_bulk_kernel<false> with the reduced quarter rounded to bf16 before its all-gather (collectives.h:
// allreduce_bulk_f32_bf16). A 16-byte unit of the fp32 chunk becomes an 8-byte unit of the all-gather and of out.
__global__ void __launch_bounds__(kThreads) allreduce_bulk_f32_bf16_kernel(DevChannel ch, const uint4* in, uint2* out,
                                                                           size_t nbytes, uint32_t chunk) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    const uint4* cin = in + i * (chunk / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t j = t0; j < chunks; j += stride) sb[j] = cin[j];
    post_grid(ch, s, len(i), kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    wait_all(ch, s);
    uint2* red = (uint2*)send_buf(ch, s + 1);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    for (uint32_t j = t0; j < qchunks; j += stride) {
      const float4 a = sum4_f32(ch, s, qoff + (size_t)j * 16);
      __nv_bfloat16 b[4] = {__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y), __float2bfloat16_rn(a.z),
                            __float2bfloat16_rn(a.w)};
      red[j] = *(const uint2*)b;
    }
    post_grid(ch, s + 1, len(i) / 8);
  };
  const bool out_aligned16 = (((uintptr_t)out & 15u) == 0u);
  auto gather = [&](size_t i, uint64_t s) {
    if (out_aligned16 && ((len(i) & 127u) == 0u)) {
      const uint32_t qchunks4 = len(i) / 128;
      uint4* cout4 = (uint4*)((uint8_t*)out + i * (size_t)(chunk / 2));
      for (int k = 0; k < kRanks; k++) {
        const uint8_t* p = src(ch, s + 1, k);
        for (uint32_t j = t0; j < qchunks4; j += stride)
          cout4[(size_t)k * qchunks4 + j] = ld_cv16(p + (size_t)j * 16);
      }
    } else {
      const uint32_t qchunks = len(i) / 64;
      uint2* cout = out + i * (chunk / 16);
      for (int k = 0; k < kRanks; k++) {
        const uint2* p = (const uint2*)src(ch, s + 1, k);
        for (uint32_t j = t0; j < qchunks; j += stride) cout[(size_t)k * qchunks + j] = __ldcv(p + j);
      }
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; i++) {
    const uint64_t s = s0 + 2 * i;
    wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  finish_grid(ch, s0 + 2 * nchunks - 1);
}

// Bulk all-reduce: fp32 input converted to bf16 into send_buf before RS (half RS wire traffic, 1 chunk <= 4 MiB).
__global__ void __launch_bounds__(kThreads) allreduce_bulk_f32_bf16_wire_kernel(DevChannel ch, const float4* in,
                                                                                uint4* out, size_t nbytes,
                                                                                uint32_t chunk) {
  static_assert(kSlots >= 3, "the pipelined bulk all-reduce needs three buffer sets");
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;  // 8 bf16 elements = 2 float4s per unit
    const float4* fin = in + i * (size_t)(chunk / 8);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t j = t0; j < chunks; j += stride) {
      const float4 a = fin[2 * j], b = fin[2 * j + 1];
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
      const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
      sb[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
    }
    post_grid(ch, s, len(i), kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    wait_all(ch, s);
    uint4* red = (uint4*)send_buf(ch, s + 1);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    for (uint32_t j = t0; j < qchunks; j += stride) red[j] = reduce16<true>(ch, s, qoff + (size_t)j * 16);
    post_grid(ch, s + 1, len(i) / 4);
  };
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    uint4* cout = out + i * (size_t)(chunk / 16);
    for (int k = 0; k < kRanks; k++) {
      const uint8_t* p = src(ch, s + 1, k);
      for (uint32_t j = t0; j < qchunks; j += stride) cout[(size_t)k * qchunks + j] = ld_cv16(p + (size_t)j * 16);
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; i++) {
    const uint64_t s = s0 + 2 * i;
    wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  finish_grid(ch, s0 + 2 * nchunks - 1);
}

// WAVE35Q_COLLECTIVES_INPLACE_CS: Bonelli Wave 6 inplace self-copy skip + st.global.cs.v4.u32 for >= 1 MiB bulk AllGather.
__device__ __forceinline__ void st_cs16(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__global__ void __launch_bounds__(kThreads) allgather_kernel(DevChannel ch, const uint4* in, uint4* out, uint32_t nbytes) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint32_t chunks = nbytes / 16;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (uint32_t c = t0; c < chunks; c += stride) sb[c] = in[c];
  post_grid(ch, s, nbytes);
  wait_all(ch, s);
  const bool in_place = ((const uint8_t*)out + (size_t)ch.rank * nbytes == (const uint8_t*)in);
  for (int k = 0; k < kRanks; k++) {
    if (k == ch.rank && in_place) continue;
    const uint8_t* p = src(ch, s, k);
    for (uint32_t c = t0; c < chunks; c += stride) out[(size_t)k * chunks + c] = ld_cv16(p + (size_t)c * 16);
  }
  finish_grid(ch, s);
}

// All-gather of more than cap bytes per rank: chunks of up to cap bytes, pipelined one deep like
// the bulk all-reduce (chunk j + 1 is posted as soon as chunk j has arrived, and chunk j is copied
// out while j + 1 travels).
__global__ void __launch_bounds__(kThreads) allgather_bulk_kernel(DevChannel ch, const uint4* in, uint4* out, size_t nbytes,
                                                                  uint32_t chunk) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  const bool bulk_inplace = ((const uint8_t*)out + (size_t)ch.rank * nbytes == (const uint8_t*)in);
  const bool bulk_cs = (nbytes >= (1u << 20));
  auto len = [&](size_t j) { return (uint32_t)(nbytes - j * chunk < chunk ? nbytes - j * chunk : chunk); };
  auto send = [&](size_t j, uint64_t s) {
    const uint32_t chunks = len(j) / 16;
    const uint4* cin = in + j * (chunk / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t i = t0; i < chunks; i += stride) sb[i] = cin[i];
    post_grid(ch, s, len(j));
  };
  send(0, s0);
  for (size_t j = 0; j < nchunks; j++) {
    const uint64_t s = s0 + j;
    wait_all(ch, s);
    if (j + 1 < nchunks) send(j + 1, s + 1);
    const uint32_t chunks = len(j) / 16;
    for (int k = 0; k < kRanks; k++) {
      if (k == ch.rank && bulk_inplace) continue;
      const uint8_t* p = src(ch, s, k);
      uint4* o = out + ((size_t)k * nbytes + j * chunk) / 16;
      if (bulk_cs) {
        for (uint32_t i = t0; i < chunks; i += stride) st_cs16(o + i, ld_cv16(p + (size_t)i * 16));
      } else {
        for (uint32_t i = t0; i < chunks; i += stride) o[i] = ld_cv16(p + (size_t)i * 16);
      }
    }
  }
  finish_grid(ch, s0 + nchunks - 1);
}

// mega19c (knapcio 3db0edd2, proven in mega18): ILP=4 unrolled uint4 streaming copy helpers (__ldcg/__ldcv + __stcg/st.cs).
__device__ __forceinline__ void st_cg16(uint4* p, uint4 v) { __stcg(p, v); }

__device__ __forceinline__ void copy_u4_tx_wide(const uint4* __restrict__ src_p, uint4* __restrict__ dst_p,
                                                uint32_t units, uint32_t t0, uint32_t stride) {
  const uint32_t stride4 = stride * 4u;
  const uint32_t limit4 = (units > 3u * stride) ? (units - 3u * stride) : 0u;
  uint32_t i = t0;
  for (; i < limit4; i += stride4) {
    const uint4 v0 = __ldcg(src_p + i);
    const uint4 v1 = __ldcg(src_p + i + stride);
    const uint4 v2 = __ldcg(src_p + i + 2u * stride);
    const uint4 v3 = __ldcg(src_p + i + 3u * stride);
    st_cg16(dst_p + i, v0);
    st_cg16(dst_p + i + stride, v1);
    st_cg16(dst_p + i + 2u * stride, v2);
    st_cg16(dst_p + i + 3u * stride, v3);
  }
  for (; i < units; i += stride) st_cg16(dst_p + i, __ldcg(src_p + i));
}

template <bool kCs = false>
__device__ __forceinline__ void copy_u4_rx_wide(const uint4* __restrict__ src_p, uint4* __restrict__ dst_p,
                                                uint32_t units, uint32_t t0, uint32_t stride) {
  const uint32_t stride4 = stride * 4u;
  const uint32_t limit4 = (units > 3u * stride) ? (units - 3u * stride) : 0u;
  uint32_t i = t0;
  for (; i < limit4; i += stride4) {
    const uint4 v0 = __ldcv(src_p + i);
    const uint4 v1 = __ldcv(src_p + i + stride);
    const uint4 v2 = __ldcv(src_p + i + 2u * stride);
    const uint4 v3 = __ldcv(src_p + i + 3u * stride);
    if constexpr (kCs) {
      st_cs16(dst_p + i, v0);
      st_cs16(dst_p + i + stride, v1);
      st_cs16(dst_p + i + 2u * stride, v2);
      st_cs16(dst_p + i + 3u * stride, v3);
    } else {
      st_cg16(dst_p + i, v0);
      st_cg16(dst_p + i + stride, v1);
      st_cg16(dst_p + i + 2u * stride, v2);
      st_cg16(dst_p + i + 3u * stride, v3);
    }
  }
  for (; i < units; i += stride) {
    const uint4 v = __ldcv(src_p + i);
    if constexpr (kCs) st_cs16(dst_p + i, v);
    else st_cg16(dst_p + i, v);
  }
}

__global__ void __launch_bounds__(kThreads) allgather_bulk_kernel_wide(DevChannel ch, const uint4* in, uint4* out,
                                                                       size_t nbytes, uint32_t chunk) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  const bool in_place = ((const uint8_t*)in == (const uint8_t*)out + (size_t)ch.rank * nbytes);
  const bool use_cs = (nbytes >= (1u << 20));
  auto len = [&](size_t j) { return (uint32_t)(nbytes - j * chunk < chunk ? nbytes - j * chunk : chunk); };
  auto send = [&](size_t j, uint64_t s) {
    const uint32_t chunks = len(j) / 16;
    const uint4* cin = in + j * (chunk / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    copy_u4_tx_wide(cin, sb, chunks, t0, stride);
    post_grid(ch, s, len(j));
  };
  send(0, s0);
  for (size_t j = 0; j < nchunks; j++) {
    const uint64_t s = s0 + j;
    wait_all(ch, s);
    if (j + 1 < nchunks) send(j + 1, s + 1);
    const uint32_t chunks = len(j) / 16;
    for (int k = 0; k < kRanks; k++) {
      if (in_place && k == ch.rank) continue;
      const uint4* p = (const uint4*)src(ch, s, k);
      uint4* o = out + ((size_t)k * nbytes + j * chunk) / 16;
      if (use_cs) copy_u4_rx_wide<true>(p, o, chunks, t0, stride);
      else copy_u4_rx_wide<false>(p, o, chunks, t0, stride);
    }
  }
  finish_grid(ch, s0 + nchunks - 1);
}

// Reduce-scatter of more than cap bytes: post i carries piece i (`piece` bytes, the last one shorter)
// of every quarter, so quarter k of the send buffer is again rank k's. A quarter is `rows` rows of
// `rb` bytes (row r of quarter k at in + (k rows + r) ld_in bytes; its sum at out + r ld_out), taken
// as one stream of rows * rb bytes. Pipelined with the copies ahead:
// piece i + 1 is copied into its send buffer while i travels, so that it is posted the moment i has
// arrived; then i is reduced and i + 2 copied in while i + 1 travels. The copy of s + 2 reuses the
// send buffer of s - 1, which every neighbour had received before it posted s (ring.h's rule), so the
// NIC is done with it once s has arrived. This grid's own blocks read their parts of its quarter
// while they reduce s - 1, which a slow block may still do: quarter k is at k len(i), so with a
// shorter last piece one block's copy lands on another block's part. So the copy first waits until
// every block has posted s + 1, which each does only after reducing s - 1.
template <bool kBf16, bool kInF32 = false>
__global__ void __launch_bounds__(kThreads) reduce_scatter_bulk_kernel(DevChannel ch, const uint8_t* in, size_t ld_in,
                                                                       uint8_t* out, size_t ld_out, uint32_t rows,
                                                                       uint32_t rb, uint32_t piece, FastDiv upr_div) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = (size_t)rows * rb, npieces = (qbytes + piece - 1) / piece;
  const bool in_contig = (ld_in == (kInF32 ? (size_t)rb * 2u : (size_t)rb)) || (rows == 1u);
  const bool out_contig = (ld_out == (size_t)rb) || (rows == 1u);
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    const size_t u0 = i * (piece / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (int k = 0; k < kRanks; k++) {
      const uint8_t* q = in + (size_t)k * rows * ld_in;
      if constexpr (kInF32) {
        if (in_contig) {
          const float4* fq = (const float4*)q + 2 * u0;
          for (uint32_t j = t0; j < pl; j += stride) {
            const float4 a = fq[2 * j], b = fq[2 * j + 1];
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
            sb[(size_t)k * pl + j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1,
                                                *(const uint32_t*)&b2, *(const uint32_t*)&b3);
          }
        } else {
          for (uint32_t j = t0; j < pl; j += stride) {
            uint32_t row, col;
            upr_div.divmod((uint32_t)(u0 + j), row, col);
            const float4* fp = (const float4*)(q + (size_t)row * ld_in + (size_t)col * 32u);
            const float4 a = fp[0], b = fp[1];
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
            sb[(size_t)k * pl + j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1,
                                                *(const uint32_t*)&b2, *(const uint32_t*)&b3);
          }
        }
      } else {
        if (in_contig) {
          const uint4* q4 = (const uint4*)q + u0;
          for (uint32_t j = t0; j < pl; j += stride) sb[(size_t)k * pl + j] = q4[j];
        } else {
          for (uint32_t j = t0; j < pl; j += stride) {
            uint32_t row, col;
            upr_div.divmod((uint32_t)(u0 + j), row, col);
            sb[(size_t)k * pl + j] = *(const uint4*)(q + (size_t)row * ld_in + (size_t)col * 16u);
          }
        }
      }
    }
  };
  copy(0, s0);
  post_grid(ch, s0, 4 * len(0), kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    wait_all(ch, s);
    if (i + 1 < npieces) post_grid(ch, s + 1, 4 * len(i + 1), kOpReduceScatter);
    TEST_STALL(i, npieces);
    const uint32_t pl = len(i) / 16;
    const size_t u0 = i * (piece / 16), qoff = (size_t)ch.rank * pl * 16;
    if (out_contig) {
      uint4* out4 = (uint4*)out + u0;
      for (uint32_t j = t0; j < pl; j += stride)
        out4[j] = reduce16<kBf16>(ch, s, qoff + (size_t)j * 16);
    } else {
      for (uint32_t j = t0; j < pl; j += stride) {
        uint32_t row, col;
        upr_div.divmod((uint32_t)(u0 + j), row, col);
        *(uint4*)(out + (size_t)row * ld_out + (size_t)col * 16u) = reduce16<kBf16>(ch, s, qoff + (size_t)j * 16);
      }
    }
    if (i + 2 < npieces) {
      if (i > 0) wait_posted(ch, s + 1);  // every block is done with s - 1's send buffer (see above)
      copy(i + 2, s + 2);
    }
  }
  finish_grid(ch, s0 + npieces - 1);
}

// All-gather of several buffers: per rank they are one stream (the segments one after another),
// sent in chunks of up to cap bytes, the copies ahead as in reduce_scatter_bulk_kernel.
struct AgArgs {
  const uint8_t* in[kMaxAgSegs];
  uint8_t* out[kMaxAgSegs];
  size_t bytes[kMaxAgSegs];
  size_t dst_stride[kMaxAgSegs];  // Wave 21C: per-rank dst byte stride (>= bytes)
  size_t off[kMaxAgSegs + 1];  // stream offset of each segment; off[nseg] = total
  int nseg;
  uint8_t inplace[kMaxAgSegs];
};

__global__ void __launch_bounds__(kThreads) allgather_multi_kernel(DevChannel ch, AgArgs a, uint32_t chunk) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t total = a.off[a.nseg], nchunks = (total + chunk - 1) / chunk;
  const bool use_cs = (total >= (1u << 20));
  auto len = [&](size_t j) { return (uint32_t)(total - j * chunk < chunk ? total - j * chunk : chunk); };
  auto seg_of = [&](size_t x) {
    int g = 0;
    while (g + 1 < a.nseg && x >= a.off[g + 1]) ++g;
    return g;
  };
  auto copy = [&](size_t j, uint64_t s) {
    const uint32_t units = len(j) / 16;
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t i = t0; i < units; i += stride) {
      const size_t x = j * chunk + (size_t)i * 16;
      const int g = seg_of(x);
      sb[i] = *(const uint4*)(a.in[g] + (x - a.off[g]));
    }
  };
  copy(0, s0);
  post_grid(ch, s0, len(0));
  if (nchunks > 1) copy(1, s0 + 1);
  for (size_t j = 0; j < nchunks; j++) {
    const uint64_t s = s0 + j;
    wait_all(ch, s);
    if (j + 1 < nchunks) post_grid(ch, s + 1, len(j + 1));
    TEST_STALL(j, nchunks);
    const uint32_t units = len(j) / 16;
    for (int k = 0; k < kRanks; k++) {
      const uint8_t* p = src(ch, s, k);
      for (uint32_t i = t0; i < units; i += stride) {
        const size_t x = j * chunk + (size_t)i * 16;
        const int g = seg_of(x);
        if (k == ch.rank && a.inplace[g]) continue;
        uint4* dst = (uint4*)(a.out[g] + (size_t)k * a.dst_stride[g] + (x - a.off[g]));
        const uint4 v = ld_cv16(p + (size_t)i * 16);
        if (use_cs) st_cs16(dst, v);
        else *dst = v;
      }
    }
    if (j + 2 < nchunks) copy(j + 2, s + 2);
  }
  finish_grid(ch, s0 + nchunks - 1);
}

__global__ void __launch_bounds__(kThreads) allgather_multi_kernel_wide(DevChannel ch, AgArgs a, uint32_t chunk) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t total = a.off[a.nseg], nchunks = (total + chunk - 1) / chunk;
  const bool use_cs = (total >= (1u << 20));
  auto len = [&](size_t j) { return (uint32_t)(total - j * chunk < chunk ? total - j * chunk : chunk); };
  auto copy = [&](size_t j, uint64_t s) {
    const size_t c0 = j * chunk, c1 = c0 + len(j);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (int g = 0; g < a.nseg; ++g) {
      const size_t lo = c0 > a.off[g] ? c0 : a.off[g];
      const size_t hi = c1 < a.off[g + 1] ? c1 : a.off[g + 1];
      if (lo >= hi) continue;
      const uint32_t sb_off = (uint32_t)((lo - c0) / 16);
      const size_t seg_off = (lo - a.off[g]) / 16;
      const uint32_t units = (uint32_t)((hi - lo) / 16);
      copy_u4_tx_wide((const uint4*)a.in[g] + seg_off, sb + sb_off, units, t0, stride);
    }
  };
  copy(0, s0);
  post_grid(ch, s0, len(0));
  if (nchunks > 1) copy(1, s0 + 1);
  for (size_t j = 0; j < nchunks; j++) {
    const uint64_t s = s0 + j;
    wait_all(ch, s);
    if (j + 1 < nchunks) post_grid(ch, s + 1, len(j + 1));
    TEST_STALL(j, nchunks);
    const size_t c0 = j * chunk, c1 = c0 + len(j);
    for (int k = 0; k < kRanks; k++) {
      const uint4* p = (const uint4*)src(ch, s, k);
      for (int g = 0; g < a.nseg; ++g) {
        if (k == ch.rank && a.inplace[g]) continue;
        const size_t lo = c0 > a.off[g] ? c0 : a.off[g];
        const size_t hi = c1 < a.off[g + 1] ? c1 : a.off[g + 1];
        if (lo >= hi) continue;
        const uint32_t sb_off = (uint32_t)((lo - c0) / 16);
        const size_t seg_off = (lo - a.off[g]) / 16;
        const uint32_t units = (uint32_t)((hi - lo) / 16);
        uint4* dst_g = (uint4*)(a.out[g] + (size_t)k * a.dst_stride[g]) + seg_off;
        if (use_cs) copy_u4_rx_wide<true>(p + sb_off, dst_g, units, t0, stride);
        else copy_u4_rx_wide<false>(p + sb_off, dst_g, units, t0, stride);
      }
    }
    if (j + 2 < nchunks) copy(j + 2, s + 2);
  }
  finish_grid(ch, s0 + nchunks - 1);
}

// All-to-all by rows (alltoall_rows): the bulk reduce-scatter's pieces and pipeline, with every
// contribution's piece of this rank's quarter copied out to its own place instead of summed.
struct A2aArgs {
  const uint8_t* in[kMaxA2aSegs];  // quarter k of segment g at in[g] + k rows ld_in[g]
  uint8_t* out[kMaxA2aSegs];       // rank k's quarter for this rank at out[g] + k rows ld_out[g]
  size_t ld_in[kMaxA2aSegs], ld_out[kMaxA2aSegs], rb[kMaxA2aSegs];
  size_t off[kMaxA2aSegs + 1];  // stream offset of each segment's rows within a quarter; off[nseg] = total
  FastDiv upr_div[kMaxA2aSegs];
  int nseg, rows;
  uint8_t in_contig[kMaxA2aSegs];
  uint8_t out_contig[kMaxA2aSegs];
};

constexpr int kA2aThreads = 256;

__global__ void __launch_bounds__(kA2aThreads) alltoall_rows_kernel(DevChannel ch, A2aArgs a, uint32_t piece) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = a.off[a.nseg], npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    const size_t c0 = i * piece, c1 = c0 + len(i);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (int g = 0; g < a.nseg; ++g) {
      const size_t lo = c0 > a.off[g] ? c0 : a.off[g];
      const size_t hi = c1 < a.off[g + 1] ? c1 : a.off[g + 1];
      if (lo >= hi) continue;
      const uint32_t sb_off = (uint32_t)((lo - c0) >> 4);
      const uint32_t seg_u0 = (uint32_t)((lo - a.off[g]) >> 4);
      const uint32_t units = (uint32_t)((hi - lo) >> 4);
      const size_t qs = (size_t)a.rows * a.ld_in[g];
      if (a.in_contig[g]) {
        const uint8_t* base_g = a.in[g] + (size_t)seg_u0 * 16u;
        for (uint32_t u = t0; u < units; u += stride) {
          const size_t off_b = (size_t)u * 16u;
          uint4 v[kRanks];
#pragma unroll
          for (int k = 0; k < kRanks; k++) v[k] = *(const uint4*)(base_g + (size_t)k * qs + off_b);
#pragma unroll
          for (int k = 0; k < kRanks; k++) sb[(size_t)k * pl + sb_off + u] = v[k];
        }
      } else {
        const FastDiv fd = a.upr_div[g];
        const size_t ld = a.ld_in[g];
        for (uint32_t u = t0; u < units; u += stride) {
          uint32_t row, col;
          fd.divmod(seg_u0 + u, row, col);
          const size_t oi = (size_t)row * ld + (size_t)col * 16u;
          uint4 v[kRanks];
#pragma unroll
          for (int k = 0; k < kRanks; k++) v[k] = *(const uint4*)(a.in[g] + (size_t)k * qs + oi);
#pragma unroll
          for (int k = 0; k < kRanks; k++) sb[(size_t)k * pl + sb_off + u] = v[k];
        }
      }
    }
  };
  copy(0, s0);
  post_grid(ch, s0, 4 * len(0), kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    wait_all(ch, s);
    if (i + 1 < npieces) post_grid(ch, s + 1, 4 * len(i + 1), kOpReduceScatter);
    TEST_STALL(i, npieces);
    const uint32_t pl = len(i) / 16;
    const size_t c0 = i * piece, c1 = c0 + len(i);
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (int g = 0; g < a.nseg; ++g) {
      const size_t lo = c0 > a.off[g] ? c0 : a.off[g];
      const size_t hi = c1 < a.off[g + 1] ? c1 : a.off[g + 1];
      if (lo >= hi) continue;
      const uint32_t sb_off = (uint32_t)((lo - c0) >> 4);
      const uint32_t seg_u0 = (uint32_t)((lo - a.off[g]) >> 4);
      const uint32_t units = (uint32_t)((hi - lo) >> 4);
      const size_t qs = (size_t)a.rows * a.ld_out[g];
      if (a.out_contig[g]) {
        uint8_t* base_g = a.out[g] + (size_t)seg_u0 * 16u;
        for (uint32_t u = t0; u < units; u += stride) {
          const size_t src_off = qoff + (size_t)(sb_off + u) * 16u;
          const size_t off_b = (size_t)u * 16u;
          uint4 v[kRanks];
#pragma unroll
          for (int k = 0; k < kRanks; k++) v[k] = ld_cv16(src(ch, s, k) + src_off);
#pragma unroll
          for (int k = 0; k < kRanks; k++) *(uint4*)(base_g + (size_t)k * qs + off_b) = v[k];
        }
      } else {
        const FastDiv fd = a.upr_div[g];
        const size_t ld = a.ld_out[g];
        for (uint32_t u = t0; u < units; u += stride) {
          uint32_t row, col;
          fd.divmod(seg_u0 + u, row, col);
          const size_t oo = (size_t)row * ld + (size_t)col * 16u;
          const size_t src_off = qoff + (size_t)(sb_off + u) * 16u;
          uint4 v[kRanks];
#pragma unroll
          for (int k = 0; k < kRanks; k++) v[k] = ld_cv16(src(ch, s, k) + src_off);
#pragma unroll
          for (int k = 0; k < kRanks; k++) *(uint4*)(a.out[g] + (size_t)k * qs + oo) = v[k];
        }
      }
    }
    if (i + 2 < npieces) {
      if (i > 0) wait_posted(ch, s + 1);  // every block is done with s - 1's send buffer (see above)
      copy(i + 2, s + 2);
    }
  }
  finish_grid(ch, s0 + npieces - 1);
}

__global__ void __launch_bounds__(256) argmax_kernel(DevChannel ch, const ArgMax* in, ArgMax* out, int rows) {
  const uint64_t s = next_seq(ch);
  ArgMax* sb = (ArgMax*)send_buf(ch, s);
  for (int r = threadIdx.x; r < rows; r += blockDim.x) sb[r] = in[r];
  post_grid(ch, s, rows * sizeof(ArgMax));
  wait_all(ch, s);
  for (int r = threadIdx.x; r < rows; r += blockDim.x) {
    ArgMax best{-__int_as_float(0x7f800000), 0x7fffffff};
    for (int k = 0; k < kRanks; k++) {
      const uint2 w = __ldcv((const uint2*)(src(ch, s, k)) + r);
      const ArgMax a{__uint_as_float(w.x), (int)w.y};
      if (a.v > best.v || (a.v == best.v && a.i < best.i)) best = a;
    }
    out[r] = best;
  }
  finish_grid(ch, s);
}

__global__ void __launch_bounds__(256) argmax_cf_kernel(DevChannel ch, const ArgMax* in, ArgMax* out, int rows,
                                                        const uint4* cf_in, uint4* cf_grec_out, int cf_vecs) {
  const uint64_t s = next_seq(ch);
  const int cand_vecs = (rows * (int)sizeof(ArgMax) + 15) / 16;
  uint4* sb = (uint4*)send_buf(ch, s);
  ArgMax* sb_cand = (ArgMax*)sb;
  for (int r = threadIdx.x; r < rows; r += blockDim.x) sb_cand[r] = in[r];
  uint4* sb_cf = sb + cand_vecs;
  for (int i = threadIdx.x; i < cf_vecs; i += blockDim.x) sb_cf[i] = cf_in[i];
  post_grid(ch, s, (size_t)(cand_vecs + cf_vecs) * 16);
  wait_all(ch, s);
  for (int r = threadIdx.x; r < rows; r += blockDim.x) {
    ArgMax best{-__int_as_float(0x7f800000), 0x7fffffff};
    for (int k = 0; k < kRanks; k++) {
      const uint2 w = __ldcv((const uint2*)(src(ch, s, k)) + r);
      const ArgMax a{__uint_as_float(w.x), (int)w.y};
      if (a.v > best.v || (a.v == best.v && a.i < best.i)) best = a;
    }
    out[r] = best;
  }
  const size_t cf_off = (size_t)cand_vecs * 16;
  for (int i = threadIdx.x; i < cf_vecs; i += blockDim.x) {
    for (int k = 0; k < kRanks; k++) {
      cf_grec_out[(size_t)k * cf_vecs + i] = ld_cv16(src(ch, s, k) + cf_off + (size_t)i * 16);
    }
  }
  finish_grid(ch, s);
}

void check_size(const DevChannel& ch, size_t bytes, size_t align = 16) {
  if (bytes % align || bytes > ch.cap || !bytes)
    die("comm: collective of %zu bytes (a multiple of %zu, at most %u)", bytes, align, ch.cap);
}

template <bool kBf16>
void bulk(const DevChannel& ch, const void* in, void* out, size_t bytes, cudaStream_t st, int blocks) {
  if (bytes % 64 || !bytes) die("comm: bulk all-reduce of %zu bytes (a multiple of 64)", bytes);
  const uint32_t chunk = ch.cap & ~63u;
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  allreduce_bulk_kernel<kBf16><<<blocks, kThreads, 0, st>>>(ch, (const uint4*)in, (uint4*)out, bytes, chunk);
  CUDA_CHECK(cudaGetLastError());
}

// rows of rb bytes per quarter (a multiple of 16), row strides in bytes
template <bool kBf16>
void rs_bulk(const DevChannel& ch, const void* in, size_t ld_in, void* out, size_t ld_out, size_t rows, size_t rb,
             cudaStream_t st, int blocks) {
  if (rb % 16 || !rb || !rows || rows * rb > 0xffffffffull * 16 || rb > 0xffffffffu || rows > 0xffffffffu)
    die("comm: bulk reduce-scatter of %zu rows of %zu bytes per quarter (a multiple of 16)", rows, rb);
  const uint32_t piece = (ch.cap / 4) & ~63u;
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  reduce_scatter_bulk_kernel<kBf16><<<blocks, kThreads, 0, st>>>(ch, (const uint8_t*)in, ld_in, (uint8_t*)out, ld_out,
                                                                  (uint32_t)rows, (uint32_t)rb, piece,
                                                                  make_fast_div((uint32_t)(rb / 16)));
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

int grid_for(size_t bytes) {
  const size_t chunks = (bytes + 15) / 16;
  int g = (int)((chunks + kThreads - 1) / kThreads);
  return g < 1 ? 1 : g > 48 ? 48 : g;
}

int block_for(size_t bytes) {
  const size_t chunks = (bytes + 15) / 16;
  return chunks >= kThreads ? kThreads : (int)((chunks + 31) / 32 * 32);
}

void allreduce_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 2;
  check_size(ch, bytes);
  allreduce_kernel<true><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 4;
  check_size(ch, bytes);
  allreduce_kernel<false><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

static bool ag_wide_copy_enabled(int rank) {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_AG_WIDE_COPY");
    return e && std::atoi(e) != 0;
  }();
  static bool logged = false;
  if (on && rank == 0 && !logged) {
    logged = true;
    std::fprintf(stderr, "comm: DSGB10_AG_WIDE_COPY=1 (ILP=4 uint4 ldcg/ldcv/stcg + in-place self-skip)\n");
  }
  return on;
}

void allgather(const DevChannel& ch, const void* in, void* out, size_t nbytes, cudaStream_t st) {
  if (nbytes > ch.cap) {
    if (nbytes % 16) die("comm: all-gather of %zu bytes (a multiple of 16)", nbytes);
    if (ag_wide_copy_enabled(ch.rank))
      allgather_bulk_kernel_wide<<<16, kThreads, 0, st>>>(ch, (const uint4*)in, (uint4*)out, nbytes, ch.cap & ~63u);
    else
      allgather_bulk_kernel<<<16, kThreads, 0, st>>>(ch, (const uint4*)in, (uint4*)out, nbytes, ch.cap & ~63u);
  } else {
    check_size(ch, nbytes);
    allgather_kernel<<<grid_for(nbytes), block_for(nbytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)nbytes);
  }
  CUDA_CHECK(cudaGetLastError());
}

void reduce_scatter_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 2;
  check_size(ch, bytes, 64);
  reduce_scatter_kernel<true><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

void reduce_scatter_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 4;
  check_size(ch, bytes, 64);
  reduce_scatter_kernel<false><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_bulk_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st, int blocks) {
  bulk<true>(ch, in, out, n * 2, st, blocks);
}

void allreduce_bulk_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st, int blocks) {
  bulk<false>(ch, in, out, n * 4, st, blocks);
}

void allreduce_bulk_f32_bf16(const DevChannel& ch, const float* in, __nv_bfloat16* out, size_t n, cudaStream_t st,
                             int blocks) {
  const size_t bytes = n * 4;
  // every chunk's quarter must be whole 16-byte units of bf16: chunks of a multiple of 128 bytes
  if (bytes % 128 || !bytes) die("comm: bulk all-reduce to bf16 of %zu bytes (a multiple of 128)", bytes);
  const uint32_t chunk = ch.cap & ~127u;
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  allreduce_bulk_f32_bf16_kernel<<<blocks, kThreads, 0, st>>>(ch, (const uint4*)in, (uint2*)out, bytes, chunk);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_bulk_f32_bf16_wire(const DevChannel& ch, const float* in, __nv_bfloat16* out, size_t n, cudaStream_t st,
                                  int blocks) {
  const size_t bytes = n * 2;
  if (bytes % 64 || !bytes) die("comm: bulk all-reduce bf16-wire of %zu bytes (a multiple of 64)", bytes);
  const uint32_t chunk = ch.cap & ~63u;
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  allreduce_bulk_f32_bf16_wire_kernel<<<blocks, kThreads, 0, st>>>(ch, (const float4*)in, (uint4*)out, bytes, chunk);
  CUDA_CHECK(cudaGetLastError());
}

void reduce_scatter_bulk_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n,
                              cudaStream_t st, int blocks) {
  if (n * 2 % 64) die("comm: bulk reduce-scatter of %zu bytes (a multiple of 64)", n * 2);
  rs_bulk<true>(ch, in, n / 2, out, n / 2, 1, n / 2, st, blocks);
}

void reduce_scatter_bulk_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st, int blocks) {
  if (n * 4 % 64) die("comm: bulk reduce-scatter of %zu bytes (a multiple of 64)", n * 4);
  rs_bulk<false>(ch, in, n, out, n, 1, n, st, blocks);
}

void reduce_scatter_rows_bf16(const DevChannel& ch, const __nv_bfloat16* in, size_t ld_in, __nv_bfloat16* out,
                              size_t ld_out, int rows, int cols, cudaStream_t st, int blocks) {
  rs_bulk<true>(ch, in, ld_in * 2, out, ld_out * 2, rows, (size_t)cols * 2, st, blocks);
}

void reduce_scatter_rows_f32(const DevChannel& ch, const float* in, size_t ld_in, float* out, size_t ld_out, int rows,
                             int cols, cudaStream_t st, int blocks) {
  rs_bulk<false>(ch, in, ld_in * 4, out, ld_out * 4, rows, (size_t)cols * 4, st, blocks);
}

void reduce_scatter_rows_f32_bf16(const DevChannel& ch, const float* in, size_t ld_in, __nv_bfloat16* out,
                                  size_t ld_out, int rows, int cols, cudaStream_t st, int blocks) {
  const size_t rb = (size_t)cols * 2;
  if (rb % 16 || !rb || rows < 1 || (size_t)rows * rb > 0xffffffffull * 16 || rb > 0xffffffffu)
    die("comm: reduce_scatter_rows_f32_bf16 rows=%d cols=%d", rows, cols);
  const uint32_t piece = (ch.cap / 4) & ~63u;
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  reduce_scatter_bulk_kernel<true, true><<<blocks, kThreads, 0, st>>>(ch, (const uint8_t*)in, ld_in * 4,
                                                                      (uint8_t*)out, ld_out * 2,
                                                                      (uint32_t)rows, (uint32_t)rb, piece,
                                                                      make_fast_div((uint32_t)(rb / 16)));
  CUDA_CHECK(cudaGetLastError());
}

void allgather_multi(const DevChannel& ch, const AgSeg* segs, int nseg, cudaStream_t st, int blocks) {
  if (nseg < 1 || nseg > kMaxAgSegs) die("comm: all-gather of %d segments (1 to %d)", nseg, kMaxAgSegs);
  AgArgs a{};
  a.nseg = nseg;
  for (int g = 0; g < nseg; ++g) {
    if (segs[g].bytes % 16 || !segs[g].bytes) die("comm: all-gather segment of %zu bytes (a multiple of 16)", segs[g].bytes);
    a.in[g] = (const uint8_t*)segs[g].in, a.out[g] = (uint8_t*)segs[g].out, a.bytes[g] = segs[g].bytes;
    a.dst_stride[g] = segs[g].bytes;
    a.inplace[g] = ((const uint8_t*)segs[g].out + (size_t)ch.rank * segs[g].bytes == (const uint8_t*)segs[g].in) ? 1 : 0;
    a.off[g + 1] = a.off[g] + segs[g].bytes;
  }
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  static const uint32_t ag_cap =
      std::getenv("DSGB10_AG_PIECE") ? (uint32_t)std::strtoul(std::getenv("DSGB10_AG_PIECE"), nullptr, 10) : 0u;
  const uint32_t piece = (ag_cap ? std::min<uint32_t>(ch.cap, ag_cap) : ch.cap) & ~63u;
  const uint32_t use_piece = piece ? piece : (ch.cap & ~63u);
  if (ag_wide_copy_enabled(ch.rank))
    allgather_multi_kernel_wide<<<blocks, kThreads, 0, st>>>(ch, a, use_piece);
  else
    allgather_multi_kernel<<<blocks, kThreads, 0, st>>>(ch, a, use_piece);
  CUDA_CHECK(cudaGetLastError());
}

void allgather_multi_strided(const DevChannel& ch, const AgStridedSeg* segs, int nseg, cudaStream_t st, int blocks) {
  if (nseg < 1 || nseg > kMaxAgSegs) die("comm: strided all-gather of %d segments (1 to %d)", nseg, kMaxAgSegs);
  AgArgs a{};
  a.nseg = nseg;
  for (int g = 0; g < nseg; ++g) {
    if (segs[g].bytes % 16 || !segs[g].bytes || segs[g].dst_rank_stride % 16 ||
        segs[g].dst_rank_stride < segs[g].bytes)
      die("comm: strided all-gather segment bytes=%zu dst_rank_stride=%zu (multiples of 16, stride>=bytes)",
          segs[g].bytes, segs[g].dst_rank_stride);
    a.in[g] = (const uint8_t*)segs[g].in;
    a.out[g] = (uint8_t*)segs[g].out;
    a.bytes[g] = segs[g].bytes;
    a.dst_stride[g] = segs[g].dst_rank_stride;
    a.inplace[g] =
        ((const uint8_t*)segs[g].out + (size_t)ch.rank * segs[g].dst_rank_stride == (const uint8_t*)segs[g].in) ? 1 : 0;
    a.off[g + 1] = a.off[g] + segs[g].bytes;
  }
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  static const uint32_t ag_cap =
      std::getenv("DSGB10_AG_PIECE") ? (uint32_t)std::strtoul(std::getenv("DSGB10_AG_PIECE"), nullptr, 10) : 0u;
  const uint32_t piece = (ag_cap ? std::min<uint32_t>(ch.cap, ag_cap) : ch.cap) & ~63u;
  const uint32_t use_piece = piece ? piece : (ch.cap & ~63u);
  if (ag_wide_copy_enabled(ch.rank))
    allgather_multi_kernel_wide<<<blocks, kThreads, 0, st>>>(ch, a, use_piece);
  else
    allgather_multi_kernel<<<blocks, kThreads, 0, st>>>(ch, a, use_piece);
  CUDA_CHECK(cudaGetLastError());
}

void alltoall_rows(const DevChannel& ch, const A2aSeg* segs, int nseg, int rows, cudaStream_t st, int blocks) {
  if (nseg < 1 || nseg > kMaxA2aSegs || rows < 1) die("comm: all-to-all of %d segments of %d rows", nseg, rows);
  A2aArgs a{};
  a.nseg = nseg, a.rows = rows;
  for (int g = 0; g < nseg; ++g) {
    const A2aSeg& e = segs[g];
    if (!e.rb || e.rb % 16 || e.ld_in % 16 || e.ld_out % 16 || e.rb > e.ld_in || e.rb > e.ld_out ||
        e.rb / 16 > 0xffffffffu || (size_t)rows * (e.rb / 16) > 0xffffffffull)
      die("comm: all-to-all segment of %zu-byte rows (strides %zu, %zu; multiples of 16)", e.rb, e.ld_in, e.ld_out);
    a.in[g] = (const uint8_t*)e.in, a.out[g] = (uint8_t*)e.out;
    a.ld_in[g] = e.ld_in, a.ld_out[g] = e.ld_out, a.rb[g] = e.rb;
    a.upr_div[g] = make_fast_div((uint32_t)(e.rb / 16));
    a.in_contig[g] = (e.ld_in == e.rb || rows == 1) ? 1 : 0;
    a.out_contig[g] = (e.ld_out == e.rb || rows == 1) ? 1 : 0;
    a.off[g + 1] = a.off[g] + (size_t)rows * e.rb;
  }
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  alltoall_rows_kernel<<<blocks, kA2aThreads, 0, st>>>(ch, a, (ch.cap / 4) & ~63u);
  CUDA_CHECK(cudaGetLastError());
}

#ifdef DSGB10_COMM_TEST_HOOKS
void test_stall(uint32_t ns, int block, int piece, cudaStream_t st) {
  const TestStall t{ns, block, piece};
  CUDA_CHECK(cudaMemcpyToSymbolAsync(g_test_stall, &t, sizeof t, 0, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
}
#endif

namespace {
__device__ __forceinline__ bool better_am2(float va, int ia, float vb, int ib) {
  return va > vb || (va == vb && ia < ib);
}
__global__ void __launch_bounds__(256) argmax2_kernel(DevChannel ch, const ArgMax2* in, ArgMax2* out, int rows,
                                                      ArgMax2* raw4_out) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint4* in4 = (const uint4*)in;
  for (int r = threadIdx.x; r < rows; r += blockDim.x) sb[r] = in4[r];
  post_grid(ch, s, rows * sizeof(ArgMax2));
  wait_all(ch, s);
  for (int r = threadIdx.x; r < rows; r += blockDim.x) {
    ArgMax2 best{-__int_as_float(0x7f800000), -__int_as_float(0x7f800000), 0x7fffffff, 0x7fffffff};
    for (int k = 0; k < kRanks; k++) {
      const uint4 w = ld_cv16(src(ch, s, k) + (size_t)r * 16);
      const ArgMax2 a{__uint_as_float(w.x), __uint_as_float(w.y), (int)w.z, (int)w.w};
      if (raw4_out) reinterpret_cast<uint4*>(raw4_out)[(size_t)r * kRanks + k] = w;
      if (better_am2(a.v1, a.i1, best.v1, best.i1)) {
        const float pv1 = best.v1;
        const int pi1 = best.i1;
        best = a;
        if (pi1 != best.i1 && better_am2(pv1, pi1, best.v2, best.i2)) { best.v2 = pv1; best.i2 = pi1; }
      } else {
        if (a.i1 != best.i1 && better_am2(a.v1, a.i1, best.v2, best.i2)) { best.v2 = a.v1; best.i2 = a.i1; }
        if (a.i2 != best.i1 && better_am2(a.v2, a.i2, best.v2, best.i2)) { best.v2 = a.v2; best.i2 = a.i2; }
      }
    }
    out[r] = best;
  }
  finish_grid(ch, s);
}
}  // namespace

void argmax_rows(const DevChannel& ch, const ArgMax* in, ArgMax* out, int rows, cudaStream_t st) {
  check_size(ch, rows * sizeof(ArgMax));
  argmax_kernel<<<1, 256, 0, st>>>(ch, in, out, rows);
  CUDA_CHECK(cudaGetLastError());
}

void argmax_rows_cf(const DevChannel& ch, const ArgMax* in, ArgMax* out, int rows,
                    const void* cf_in, void* cf_grec_out, size_t cf_bytes, cudaStream_t st) {
  const size_t cand_bytes = (rows * sizeof(ArgMax) + 15) & ~(size_t)15;
  check_size(ch, cand_bytes + cf_bytes);
  if (cf_bytes % 16) die("comm: argmax_rows_cf cf_bytes=%zu not 16B aligned", cf_bytes);
  argmax_cf_kernel<<<1, 256, 0, st>>>(ch, in, out, rows, (const uint4*)cf_in, (uint4*)cf_grec_out, (int)(cf_bytes / 16));
  CUDA_CHECK(cudaGetLastError());
}

namespace {
__global__ void __launch_bounds__(256) markov_reduce_kernel(DevChannel ch, const MarkovPkt* in, ArgMax2* cand_out,
                                                            float* cf_grec_out, int cf_nd, int cf_step, int rows,
                                                            int vocab_part) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint4* in4 = (const uint4*)in;
  for (int r = threadIdx.x; r < rows; r += blockDim.x) sb[r] = in4[r];
  post_grid(ch, s, rows * sizeof(MarkovPkt));
  wait_all(ch, s);
  for (int r = threadIdx.x; r < rows; r += blockDim.x) {
    ArgMax2 best{-__int_as_float(0x7f800000), -__int_as_float(0x7f800000), 0x7fffffff, 0x7fffffff};
    for (int k = 0; k < kRanks; ++k) {
      const uint4 w = ld_cv16(src(ch, s, k) + (size_t)r * 16);
      const float v1 = __uint_as_float(w.x);
      const float v2 = __uint_as_float(w.y);
      const float se = __uint_as_float(w.z);
      const uint32_t pk = w.w;
      const int i1 = (pk & (1u << 30)) ? (k * vocab_part + (int)(pk & 0x7FFFu)) : 0x7fffffff;
      const int i2 = (pk & (1u << 31)) ? (k * vocab_part + (int)((pk >> 15) & 0x7FFFu)) : 0x7fffffff;
      if (cf_grec_out) {
        float* dst = cf_grec_out + (size_t)((k * rows + r) * cf_nd + cf_step) * 4;
        dst[0] = v1; dst[1] = v2; dst[2] = se; dst[3] = 0.f;
      }
      if (better_am2(v1, i1, best.v1, best.i1)) {
        const float pv1 = best.v1; const int pi1 = best.i1;
        best = ArgMax2{v1, v2, i1, i2};
        if (pi1 != best.i1 && better_am2(pv1, pi1, best.v2, best.i2)) { best.v2 = pv1; best.i2 = pi1; }
      } else {
        if (i1 != best.i1 && better_am2(v1, i1, best.v2, best.i2)) { best.v2 = v1; best.i2 = i1; }
        if (i2 != best.i1 && better_am2(v2, i2, best.v2, best.i2)) { best.v2 = v2; best.i2 = i2; }
      }
    }
    cand_out[r] = best;
  }
  finish_grid(ch, s);
}
}  // namespace

void argmax2_rows(const DevChannel& ch, const ArgMax2* in, ArgMax2* out, int rows, cudaStream_t st,
                  ArgMax2* raw4_out) {
  check_size(ch, rows * sizeof(ArgMax2));
  argmax2_kernel<<<1, 256, 0, st>>>(ch, in, out, rows, raw4_out);
  CUDA_CHECK(cudaGetLastError());
}

void markov_reduce_rows(const DevChannel& ch, const MarkovPkt* in, ArgMax2* cand_out, float* cf_grec_out,
                        int cf_nd, int cf_step, int rows, int vocab_part, cudaStream_t st) {
  check_size(ch, rows * sizeof(MarkovPkt));
  markov_reduce_kernel<<<1, 256, 0, st>>>(ch, in, cand_out, cf_grec_out, cf_nd, cf_step, rows, vocab_part);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace comm
