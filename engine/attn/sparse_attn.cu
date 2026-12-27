// Sparse attention over a row's window and its selected compressed entries (MQA: one 512-wide latent
// per key serves all 16 local heads as both K and V). Online softmax in blocks of 64 keys as the
// reference's tilelang kernel: running max from -1e30, fp32 P summed, P rounded to bf16 for PV, the
// sink added to the denominator at the end. Keys are dequantised to bf16 in shared memory (exactly:
// e4m3 x 2^k and e2m1 x e4m3 both fit bf16) and multiplied with bf16 mma.sync m16n8k16.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "attn/attn.h"
#include "attn/attn_common.cuh"
#include "attn/launch.h"
#include "common/check.h"

namespace attn {
namespace {

constexpr int kBlk = 64;          // keys per block
constexpr int kRowS = kHead + 8;  // padded smem row (bf16 elements): 16 B shift per row, no ldmatrix conflicts
constexpr int kPS = kBlk + 8;
constexpr int kWinBlocks = kWindow / kBlk;
constexpr int kWinBlocksMax = 3;     // with explicit bounds: up to 192 window keys (DSpark: 128 main + the 5 drafts)
constexpr size_t kAttnSmem = (size_t)(kHeads + kBlk) * kRowS * 2 + kHeads * kPS * 2 + 2 * 4 * kHeads * 4 + kBlk * 4;
// mega10b 2-CTA/SM SMEM layouts (kBlk=64 preserved; 16 B row shift -> zero ldmatrix bank conflicts):
//   d256 (per_split==1 && splits>1): qs[16][264] (8,448 B) + ks[64][264] (33,792 B) + ps (2,304 B) + red (512 B) + kvalid (256 B) = 45,312 B (+1,088 B static = 46,400 B -> 46 KiB aligned -> 2 CTAs/SM on SM121a 100 KiB!)
//   d128 (general per_split>=1):     qs[16][520] (16,640 B) + ks[64][136] (17,408 B) + ps (2,304 B) + red (512 B) + kvalid (256 B) = 37,120 B (+1,088 B static = 38,208 B -> 38 KiB aligned -> 2 CTAs/SM on SM121a 100 KiB!)
constexpr int kHalf = kHead / 2;
constexpr int kHalfS = kHalf + 8;
constexpr size_t kAttnSmem2Cta256 =
    (size_t)(kHeads + kBlk) * kHalfS * 2 + kHeads * kPS * 2 + 2 * 4 * kHeads * 4 + kBlk * 4;
constexpr int kTile = kHead / 4;
constexpr int kTileS = kTile + 8;
constexpr size_t kAttnSmem2Cta128 =
    (size_t)kHeads * kRowS * 2 + (size_t)kBlk * kTileS * 2 + kHeads * kPS * 2 + 2 * 4 * kHeads * 4 + kBlk * 4;
// WAVE36B_SPARSE_ATTN_HPC: 2-CTA/SM head-split SMEM layouts (kBlk=64 preserved; 16 B row shift -> zero bank conflicts):
//   Hc=4: qs[4][520] (4,160 B) + ks[64][264] (33,792 B) + ps[4][72] (576 B) + red[2][4][4] (128 B) + kvalid (256 B) = 38,912 B (~38.0 KiB -> 2 CTAs/SM!)
//   Hc=8: qs[8][520] (8,320 B) + ks[64][264] (33,792 B) + ps[8][72] (1,152 B) + red[2][4][8] (256 B) + kvalid (256 B) = 43,776 B (~42.75 KiB -> 2 CTAs/SM!)
template <int Hc>
constexpr size_t kAttnSmemHpc =
    (size_t)Hc * kRowS * 2 + (size_t)kBlk * kHalfS * 2 + (size_t)Hc * kPS * 2 + 2 * 4 * (size_t)Hc * 4 + kBlk * 4;

__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void mma_bf16_h8(float& d0, float& d1, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  float d2 = 0.f, d3 = 0.f;
  const uint32_t z = 0u;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) { return (uint32_t)f2bf(lo) | (uint32_t)f2bf(hi) << 16; }
// Wave 21C (DSGB10_ATTN_E2M1X8=1): exact hardware e2m1x2 * e4m3 -> bf16x2 (0-ULP across all 4096 pairs).
__device__ __forceinline__ uint32_t e4m3x2_h2_sa(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 lo; cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e2m1x2_h2_sa(uint32_t v) {
  uint32_t r;
  asm("{.reg .b8 lo; cvt.u8.u32 lo, %1; cvt.rn.f16x2.e2m1x2 %0, lo;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e2m1x2_dequant_bf16x2(uint32_t byte_val, uint32_t hs) {
  const uint32_t q = e2m1x2_h2_sa(byte_val);
  const __half2 p = __hmul2(*reinterpret_cast<const __half2*>(&q), *reinterpret_cast<const __half2*>(&hs));
  const float2 f = __half22float2(p);
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(f.y), "f"(f.x));
  return r;
}
// Wave 21C (DSGB10_ATTN_EVICT_FIRST=1): optional __ldcs streaming loads on ckv.kv / ckv.sc.
__device__ __forceinline__ uint2 ld_u2_opt(const uint2* p, bool cs) { return cs ? __ldcs(p) : *p; }
__device__ __forceinline__ uint32_t ld_u32_opt(const uint32_t* p, bool cs) { return cs ? __ldcs(p) : *p; }
__device__ __forceinline__ uint8_t ld_u8_opt(const uint8_t* p, bool cs) { return cs ? __ldcs(p) : *p; }

struct AttnArgs {
  const uint16_t* q;
  const int* pos;
  WinBounds wb;
  const float2* table;
  Window win;
  Compressed ckv;
  const int* topk;
  int kmax;
  const float* sink;
  float scale;
  int nwin, nblocks, per_split, splits;
  int ratio, elide;  // mega19a: DSGB10_ATTN_ELIDE (bits 4, 8, 16)
  int kv_pf;         // mega19a: DSGB10_KV_L2_PREFETCH (0=off, 1=b0+next, 2=next-only)
  int pdl_post;      // mega19a: DSGB10_PDL_ATTN_OPT bit 4 (post-KV-loop pre-epilogue PDL)
  uint16_t* out;
  uint8_t* out_q;
  uint8_t* out_s;
  float* po;
  float* pml;
  const TreeDevMeta* tree;
  int tree_ratio;
};

__device__ __forceinline__ int tree_remap_win(const TreeDevMeta* t, int r, int kp) {
  if (!t || !t->active || kp < t->pos0) return kp;
  const int d = kp - t->pos0;
  const int m = (d >= 0 && d < 8) ? (int)((t->anc[r] >> (4 * d)) & 0xFu) : 0;
  return t->pos0 + m;
}

__device__ __forceinline__ int tree_remap_ckv(const TreeDevMeta* t, int ratio, int r, int jp) {
  if (!t || !t->active || ratio <= 0) return jp;
  const int j_base = t->pos0 / ratio;
  if (jp < j_base) return jp;
  const int d = jp * ratio + (ratio - 1) - t->pos0;
  const int m = (d >= 0 && d < 8) ? (int)((t->anc[r] >> (4 * d)) & 0xFu) : 0;
  return j_base + m;
}

// Wave 19A (MiaAI 7117e9af): analytical empty split detection without touching a.topk DRAM.
__device__ __forceinline__ bool empty_target_split(int split, int p, int ratio, bool win_skip) {
  if (split < 2) return win_skip && split == 1 && p < 64;
  if (ratio <= 0) return false;
  const int len = min(512, (p + 1) / ratio);
  return (split - 2) * 64 >= len;
}

__device__ __forceinline__ void prefetch_l2_line(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
#endif
}

// Wave 19A (clean-room, 0-ULP hint-only): speculative L2 prefetch of one 64-key compressed KV block
// (64 x [256B e2m1 kv + 32B e4m3 sc] = 18 KB). Lanes 0..15 prefetch kv[0..127]+sc; lanes 16..31 prefetch kv[128..255].
__device__ __forceinline__ void prefetch_ckv_block_l2(const Compressed& ckv, const int* topk_row,
                                                      int cblk, int warp, int lane) {
  if (!topk_row || !ckv.kv || !ckv.sc) return;
  const int key = warp * 16 + (lane & 15);
  const int kp = topk_row[cblk * kBlk + key];
  if (kp >= 0) {
    const uint8_t* kvp = ckv.kv + (size_t)kp * (kHead / 2);
    if (lane < 16) {
      prefetch_l2_line(kvp);
      prefetch_l2_line(ckv.sc + (size_t)kp * 32);
    } else {
      prefetch_l2_line(kvp + 128);
    }
  }
}

// o (bf16) of heads h, dims (d, d+1), with the inverse RoPE on dims 448..511 applied to the bf16 values
__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, bool rope, float2 cs) {
  x0 = bfround(x0);
  x1 = bfround(x1);
  if (rope) rope_pair(x0, x1, cs.x, cs.y, true);
  return pack_bf16(x0, x1);
}
__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, int d, const float2* tb) {
  bool rope = d >= kHead - kRope;
  return finish_pair(x0, x1, rope, rope ? tb[(d - (kHead - kRope)) >> 1] : make_float2(0.f, 0.f));
}

// grid (splits, rows), 4 warps. Block b of a row: b < nwin are window positions wlo + 64b + i (up to whi),
// the rest compressed entries topk[r][64(b-nwin) + i]. Warp w scores keys 16w..16w+15 and owns output dims
// 128w..128w+127.
template <bool SkipEmpty, bool E2M1Hw = false, bool EvictFirst = false>
__global__ void __launch_bounds__(128) attn_kernel(AttnArgs a) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ float e2m1_lut[16];  // e2m1_to_f by table: the compressed blocks' decode is ALU-bound otherwise
  if (!a.pdl_post) pdl_trigger();
  if constexpr (!E2M1Hw) {
    if (threadIdx.x < 16) e2m1_lut[threadIdx.x] = e2m1_to_f(threadIdx.x);
  }
  pdl_wait();
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);  // [16][kRowS]
  uint16_t* ks = qs + kHeads * kRowS;                    // [64][kRowS]
  uint16_t* ps = ks + kBlk * kRowS;                      // [16][kPS]
  float* red = reinterpret_cast<float*>(ps + kHeads * kPS);  // [2][4][16]
  int* kvalid = reinterpret_cast<int*>(red + 2 * 4 * kHeads);
  int r = blockIdx.y, split = blockIdx.x;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int p = a.pos[r];
  if ((a.elide & 4) && a.splits > 1 && a.per_split == 1 && !a.wb.lo && !a.wb.hi &&
      empty_target_split(split, p, a.ratio, (a.elide & 16) != 0)) {
    if (a.pdl_post) pdl_trigger();
    const size_t base = ((size_t)r * a.splits + split) * kHeads;
    if (!SkipEmpty && (a.elide & 8) == 0) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int d = warp * 128 + i * 8 + 2 * t;
        *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(0.f, 0.f);
        *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(0.f, 0.f);
      }
    }
    if (warp == 0 && t == 0) {
      *reinterpret_cast<float2*>(a.pml + (base + g) * 2) = make_float2(-1e30f, 0.f);
      *reinterpret_cast<float2*>(a.pml + (base + g + 8) * 2) = make_float2(-1e30f, 0.f);
    }
    return;
  }
  const Window win = win_at(a.win, r);  // the row's session's
  const Compressed ckv = ckv_at(a.ckv, r);
  int whi = a.wb.hi ? a.wb.hi[r] : p, wlo = max(0, a.wb.lo ? a.wb.lo[r] : whi - (kWindow - 1));
  if (a.kv_pf == 1 && a.topk) {
    const int b0_pf = split * a.per_split, b1_pf = min(a.nblocks, b0_pf + a.per_split);
    if (b0_pf >= a.nwin && b0_pf < b1_pf) prefetch_ckv_block_l2(ckv, a.topk + (size_t)r * a.kmax, b0_pf - a.nwin, warp, lane);
  }
  const float2* tb = a.table + (size_t)p * 32;
  const uint16_t* qrow = a.q + (size_t)r * kHeads * kHead;
#pragma unroll
  for (int it = 0; it < kHeads * kHead / 8 / 128; ++it) {  // every load in flight at once
    int i = threadIdx.x + 128 * it;
    int h = i >> 6, c = (i & 63) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qrow + h * kHead + c);
    if (c >= kHead - kRope) {
      uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x0 = __uint_as_float(w[j] << 16), x1 = __uint_as_float(w[j] & 0xffff0000u);
        float2 cs = tb[((c - (kHead - kRope)) >> 1) + j];
        rope_pair(x0, x1, cs.x, cs.y, false);
        w[j] = pack_bf16(x0, x1);
      }
      v = make_uint4(w[0], w[1], w[2], w[3]);
    }
    *reinterpret_cast<uint4*>(qs + h * kRowS + c) = v;
  }
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // heads g and g+8 (every warp keeps the same copy)
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  int b0 = split * a.per_split, b1 = min(a.nblocks, b0 + a.per_split);
  for (int blk = b0; blk < b1; ++blk) {
    if (blk < a.nwin && wlo + blk * kBlk > whi) continue;  // past this row's window (uniform in the CTA)
    __syncthreads();  // the previous block's ks/ps are consumed (and qs is ready)
    // This warp's 16 keys: the positions first (lane k < 16 holds key k's, -1 = none), then every key's
    // codes and scale in flight at once (decode is latency-bound), then dequantised into ks.
    int my_kp = -1;
    if (lane < 16) {
      int key = warp * 16 + lane;
      if (blk < a.nwin) {
        int kp = wlo + blk * kBlk + key;
        my_kp = kp <= whi ? tree_remap_win(a.tree, r, kp) : -1;
      } else {
        int jp = a.topk[(size_t)r * a.kmax + (blk - a.nwin) * kBlk + key];
        my_kp = jp >= 0 ? tree_remap_ckv(a.tree, a.tree_ratio, r, jp) : -1;
      }
      kvalid[key] = my_kp >= 0;
    }
    if (blk >= a.nwin && __syncthreads_count(lane < 16 && my_kp >= 0) == 0) continue;
    if (blk < a.nwin) {  // e4m3 x ue8m0 per 32: lane holds elements 16 lane .. +15
      uint4 c[16];
      uint32_t e[16];
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        int kp = __shfl_sync(0xffffffffu, my_kp, kk), slot = (kp - win.base) & win.mask;
        c[kk] = kp >= 0 ? *reinterpret_cast<const uint4*>(win.kv + (size_t)slot * kHead + lane * 16)
                        : make_uint4(0, 0, 0, 0);
        e[kk] = kp >= 0 ? win.sc[slot * 16 + lane / 2] : 127u;
      }
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        float s = ue8m0_to_f(e[kk]);
        const uint32_t cw[4] = {c[kk].x, c[kk].y, c[kk].z, c[kk].w};
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b = cw[j >> 1] >> (16 * (j & 1));
          w[j] = pack_bf16(__fmul_rn(e4m3_to_f(b & 0xff), s), __fmul_rn(e4m3_to_f((b >> 8) & 0xff), s));
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + kk) * kRowS + lane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    } else {  // e2m1 x e4m3 per 16: lane holds elements 16 lane .. +15
      uint2 c[16];
      uint32_t e[16];
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        int kp = __shfl_sync(0xffffffffu, my_kp, kk);
        c[kk] = kp >= 0 ? ld_u2_opt(reinterpret_cast<const uint2*>(ckv.kv + (size_t)kp * (kHead / 2) + lane * 8), EvictFirst)
                        : make_uint2(0, 0);
        e[kk] = kp >= 0 ? ld_u8_opt(ckv.sc + (size_t)kp * 32 + lane, EvictFirst) : 0u;
      }
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const uint32_t cw[2] = {c[kk].x, c[kk].y};
        uint32_t w[8];
        if constexpr (E2M1Hw) {
          const uint32_t hs = e4m3x2_h2_sa(e[kk] | (e[kk] << 8));
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint32_t b = cw[j >> 2] >> (8 * (j & 3));
            w[j] = e2m1x2_dequant_bf16x2(b, hs);
          }
        } else {
          float s = e4m3_to_f(e[kk]);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint32_t b = cw[j >> 2] >> (8 * (j & 3));
            w[j] = pack_bf16(__fmul_rn(e2m1_lut[b & 15], s), __fmul_rn(e2m1_lut[(b >> 4) & 15], s));
          }
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + kk) * kRowS + lane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
    __syncthreads();
    // mega19a: k+1 KV prefetch in attn_kernel
    if (a.kv_pf && blk + 1 < b1 && blk + 1 >= a.nwin && a.topk)
      prefetch_ckv_block_l2(ckv, a.topk + (size_t)r * a.kmax, blk + 1 - a.nwin, warp, lane);
    // S = q . k for this warp's 16 keys (two n-tiles), all 16 heads
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 8
    for (int kk = 0; kk < kHead / 16; ++kk) {
      uint32_t af[4], bf[4];
      ldsm_x4(af, qs + (lane & 15) * kRowS + kk * 16 + (lane >> 4) * 8);
      ldsm_x4(bf, ks + (warp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kRowS + kk * 16 + ((lane >> 3) & 1) * 8);
      mma_bf16(s[0], af, bf[0], bf[1]);
      mma_bf16(s[1], af, bf[2], bf[3]);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int key = warp * 16 + nt * 8 + 2 * t + (j & 1);
        s[nt][j] = kvalid[key] ? __fmul_rn(s[nt][j], a.scale) : -INFINITY;
        if (j < 2)
          mx0 = fmaxf(mx0, s[nt][j]);
        else
          mx1 = fmaxf(mx1, s[nt][j]);
      }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
    }
    if (t == 0) {
      red[warp * kHeads + g] = mx0;
      red[warp * kHeads + g + 8] = mx1;
    }
    __syncthreads();
    float mn0 = m0, mn1 = m1;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      mn0 = fmaxf(mn0, red[w * kHeads + g]);
      mn1 = fmaxf(mn1, red[w * kHeads + g + 8]);
    }
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      float p0 = expf(__fsub_rn(s[nt][0], mn0)), p1 = expf(__fsub_rn(s[nt][1], mn0));
      float p2 = expf(__fsub_rn(s[nt][2], mn1)), p3 = expf(__fsub_rn(s[nt][3], mn1));
      sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
      sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
      int col = warp * 16 + nt * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_bf16(p0, p1);
      *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_bf16(p2, p3);
    }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, o2));
      sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, o2));
    }
    if (t == 0) {
      red[4 * kHeads + warp * kHeads + g] = sum0;
      red[4 * kHeads + warp * kHeads + g + 8] = sum1;
    }
    __syncthreads();
    float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
    float bs0 = 0.f, bs1 = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      bs0 = __fadd_rn(bs0, red[4 * kHeads + w * kHeads + g]);
      bs1 = __fadd_rn(bs1, red[4 * kHeads + w * kHeads + g + 8]);
    }
    l0 = __fadd_rn(__fmul_rn(l0, al0), bs0);
    l1 = __fadd_rn(__fmul_rn(l1, al1), bs1);
    m0 = mn0;
    m1 = mn1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[i][0] = __fmul_rn(o[i][0], al0);
      o[i][1] = __fmul_rn(o[i][1], al0);
      o[i][2] = __fmul_rn(o[i][2], al1);
      o[i][3] = __fmul_rn(o[i][3], al1);
    }
    // O += P V over the block's 64 keys, this warp's 128 dims
#pragma unroll
    for (int kk = 0; kk < kBlk / 16; ++kk) {
      uint32_t af[4];
      ldsm_x4(af, ps + (lane & 15) * kPS + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, ks + (kk * 16 + (lane & 15)) * kRowS + warp * 128 + np * 16 + (lane >> 4) * 8);
        mma_bf16(o[2 * np], af, bf[0], bf[1]);
        mma_bf16(o[2 * np + 1], af, bf[2], bf[3]);
      }
    }
  }
  // mega19a: post-KV PDL in attn_kernel
  if (a.pdl_post) pdl_trigger();
  if (a.splits == 1) {
    float d0 = __fadd_rn(l0, expf(__fsub_rn(a.sink[g], m0))), d1 = __fadd_rn(l1, expf(__fsub_rn(a.sink[g + 8], m1)));
    uint16_t* orow = a.out ? a.out + (size_t)r * kHeads * kHead : nullptr;
    if (a.out_q) {
      uint8_t* qrow = a.out_q + (size_t)r * kHeads * kHead;
      uint8_t* srow = a.out_s + (size_t)r * kHeads * (kHead / 32);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        uint32_t p0[4], p1[4];
        float v0[8], v1[8];
        float amax0 = 0.f, amax1 = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = b * 4 + k;
          const int d = warp * 128 + i * 8 + 2 * t;
          p0[k] = finish_pair(__fdiv_rn(o[i][0], d0), __fdiv_rn(o[i][1], d0), d, tb);
          p1[k] = finish_pair(__fdiv_rn(o[i][2], d1), __fdiv_rn(o[i][3], d1), d, tb);
          if (orow) {
            *reinterpret_cast<uint32_t*>(orow + g * kHead + d) = p0[k];
            *reinterpret_cast<uint32_t*>(orow + (g + 8) * kHead + d) = p1[k];
          }
          v0[2 * k] = bf2f((uint16_t)(p0[k] & 0xFFFFu));
          v0[2 * k + 1] = bf2f((uint16_t)(p0[k] >> 16));
          v1[2 * k] = bf2f((uint16_t)(p1[k] & 0xFFFFu));
          v1[2 * k + 1] = bf2f((uint16_t)(p1[k] >> 16));
          amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * k]), fabsf(v0[2 * k + 1])));
          amax1 = fmaxf(amax1, fmaxf(fabsf(v1[2 * k]), fabsf(v1[2 * k + 1])));
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
        const float s0 = fp8_block_scale(amax0), s1 = fp8_block_scale(amax1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int d = warp * 128 + (b * 4 + k) * 8 + 2 * t;
          const uint16_t q0 = (uint16_t)fp8_code(v0[2 * k], s0) | ((uint16_t)fp8_code(v0[2 * k + 1], s0) << 8);
          const uint16_t q1 = (uint16_t)fp8_code(v1[2 * k], s1) | ((uint16_t)fp8_code(v1[2 * k + 1], s1) << 8);
          *reinterpret_cast<uint16_t*>(qrow + g * kHead + d) = q0;
          *reinterpret_cast<uint16_t*>(qrow + (g + 8) * kHead + d) = q1;
        }
        if (t == 0 && a.out_s) {
          srow[g * (kHead / 32) + warp * 4 + b] = f_to_ue8m0(s0);
          srow[(g + 8) * (kHead / 32) + warp * 4 + b] = f_to_ue8m0(s1);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        int d = warp * 128 + i * 8 + 2 * t;
        *reinterpret_cast<uint32_t*>(orow + g * kHead + d) =
            finish_pair(__fdiv_rn(o[i][0], d0), __fdiv_rn(o[i][1], d0), d, tb);
        *reinterpret_cast<uint32_t*>(orow + (g + 8) * kHead + d) =
            finish_pair(__fdiv_rn(o[i][2], d1), __fdiv_rn(o[i][3], d1), d, tb);
      }
    }
  } else {
    size_t base = ((size_t)r * a.splits + split) * kHeads;
    if constexpr (SkipEmpty) {
      if (l0 != 0.f) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          int d = warp * 128 + i * 8 + 2 * t;
          *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(o[i][0], o[i][1]);
        }
      }
      if (l1 != 0.f) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          int d = warp * 128 + i * 8 + 2 * t;
          *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        int d = warp * 128 + i * 8 + 2 * t;
        *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(o[i][0], o[i][1]);
        *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
      }
    }
    if (warp == 0 && t == 0) {
      *reinterpret_cast<float2*>(a.pml + (base + g) * 2) = make_float2(m0, l0);
      *reinterpret_cast<float2*>(a.pml + (base + g + 8) * 2) = make_float2(m1, l1);
    }
  }
}

// one CTA per (row, head): merge the splits' (m, l, O), add the sink, normalise, inverse RoPE (the sink loads
// before the PDL wait)
template <bool SkipEmpty, bool HoistRope = false>
__global__ void __launch_bounds__(128) attn_combine_kernel(const float* po, const float* pml, const float* sink,
                                                           const int* pos, const float2* table, int splits,
                                                           uint16_t* out, uint8_t* out_q, uint8_t* out_s,
                                                           int ratio = 0, int elide = 0) {
  int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x * 4;
  pdl_trigger();
  float sk = sink[h];
  bool rope = d >= kHead - kRope;
  float2 cs0 = make_float2(0.f, 0.f), cs1 = cs0;
  int p = 0;
  if constexpr (HoistRope) {
    // Wave 19A (PR #28, DSGB10_PDL_ATTN_OPT bit 1): pos & RoPE table are immutable during attn_kernel.
    p = pos[r];
    if (rope) {
      const float2* tb = table + (size_t)p * 32;
      cs0 = tb[(d - (kHead - kRope)) >> 1];
      cs1 = tb[(d + 2 - (kHead - kRope)) >> 1];
    }
  }
  pdl_wait();
  if constexpr (!HoistRope) {
    p = pos[r];
    if (rope) {
      const float2* tb = table + (size_t)p * 32;
      cs0 = tb[(d - (kHead - kRope)) >> 1];
      cs1 = tb[(d + 2 - (kHead - kRope)) >> 1];
    }
  }
  size_t base = (size_t)r * splits * kHeads + h;
  float m = -1e30f;
  for (int s = 0; s < splits; ++s) m = fmaxf(m, pml[(base + (size_t)s * kHeads) * 2]);
  float l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < splits; ++s) {
    float2 ml = *reinterpret_cast<const float2*>(pml + (base + (size_t)s * kHeads) * 2);
    if constexpr (SkipEmpty) {
      if (ml.y == 0.f) continue;
    }
    float f = expf(__fsub_rn(ml.x, m));
    l = __fadd_rn(l, __fmul_rn(ml.y, f));
    float4 v = (elide && empty_target_split(s, p, ratio, (elide & 16) != 0))
                   ? make_float4(0.f, 0.f, 0.f, 0.f)
                   : *reinterpret_cast<const float4*>(po + (base + (size_t)s * kHeads) * kHead + d);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(v.x, f));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(v.y, f));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(v.z, f));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(v.w, f));
  }
  l = __fadd_rn(l, expf(__fsub_rn(sk, m)));
  uint32_t w0 = finish_pair(__fdiv_rn(acc[0], l), __fdiv_rn(acc[1], l), rope, cs0);
  uint32_t w1 = finish_pair(__fdiv_rn(acc[2], l), __fdiv_rn(acc[3], l), rope, cs1);
  const size_t rh = (size_t)r * kHeads + h;
  if (out) *reinterpret_cast<uint2*>(out + rh * kHead + d) = make_uint2(w0, w1);
  if (out_q) {
    const float f0 = bf2f((uint16_t)(w0 & 0xFFFFu)), f1 = bf2f((uint16_t)(w0 >> 16));
    const float f2 = bf2f((uint16_t)(w1 & 0xFFFFu)), f3 = bf2f((uint16_t)(w1 >> 16));
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc = fp8_block_scale(amax);
    const uint32_t q4 = (uint32_t)fp8_code(f0, sc) | ((uint32_t)fp8_code(f1, sc) << 8) |
                        ((uint32_t)fp8_code(f2, sc) << 16) | ((uint32_t)fp8_code(f3, sc) << 24);
    *reinterpret_cast<uint32_t*>(out_q + rh * kHead + d) = q4;
    if ((threadIdx.x & 7) == 0 && out_s) out_s[rh * (kHead / 32) + (threadIdx.x >> 3)] = f_to_ue8m0(sc);
  }
}

// ===================================================================================================
// mega10b P1: DSGB10_ATTN_HOIST_EMPTY=1 — Sibling kBlk=64 kernel hoisting empty-split detection
// BEFORE the 16 KB Q DRAM load + RoPE + qs SMEM writes. Exact 0-ULP parity with attn_kernel<SkipEmpty>
// on ALL contexts (short p<128, medium, long, DSpark WinBounds) and both D05_SKIP_PO=1 and =0.
// ===================================================================================================
template <bool SkipEmpty, bool E2M1Hw = false, bool EvictFirst = false>
__global__ void __launch_bounds__(128) attn_kernel_hoist(AttnArgs a) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ float e2m1_lut[16];
  if (!a.pdl_post) pdl_trigger();
  if constexpr (!E2M1Hw) {
    if (threadIdx.x < 16) e2m1_lut[threadIdx.x] = e2m1_to_f(threadIdx.x);
  }
  pdl_wait();
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);      // [16][kRowS]
  uint16_t* ks = qs + kHeads * kRowS;                        // [64][kRowS]
  uint16_t* ps = ks + kBlk * kRowS;                          // [16][kPS]
  float* red = reinterpret_cast<float*>(ps + kHeads * kPS);  // [2][4][16]
  int* kvalid = reinterpret_cast<int*>(red + 2 * 4 * kHeads);
  int r = blockIdx.y, split = blockIdx.x;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int p = a.pos[r];
  if ((a.elide & 4) && a.splits > 1 && a.per_split == 1 && !a.wb.lo && !a.wb.hi &&
      empty_target_split(split, p, a.ratio, (a.elide & 16) != 0)) {
    if (a.pdl_post) pdl_trigger();
    const size_t base = ((size_t)r * a.splits + split) * kHeads;
    if (!SkipEmpty && (a.elide & 8) == 0) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int d = warp * 128 + i * 8 + 2 * t;
        *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(0.f, 0.f);
        *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(0.f, 0.f);
      }
    }
    if (threadIdx.x < kHeads) {
      *reinterpret_cast<float2*>(a.pml + (base + threadIdx.x) * 2) = make_float2(-1e30f, 0.f);
    }
    return;
  }
  int whi = a.wb.hi ? a.wb.hi[r] : p, wlo = max(0, a.wb.lo ? a.wb.lo[r] : whi - (kWindow - 1));
  int b0 = split * a.per_split, b1 = min(a.nblocks, b0 + a.per_split);
  // Hoisted empty-split early-exit BEFORE 16 KB Q load + RoPE:
  if (a.splits > 1) {
    const bool has_win = (b0 < a.nwin) && (wlo + b0 * kBlk <= whi);
    if (!has_win) {
      int any_ckv = 0;
      if (b1 > a.nwin && a.topk) {
        const int c0 = (max(b0, a.nwin) - a.nwin) * kBlk;
        const int c1 = (b1 - a.nwin) * kBlk;
        const int* rtopk = a.topk + (size_t)r * a.kmax;
        for (int idx = c0 + threadIdx.x; idx < c1; idx += 128) {
          if (rtopk[idx] >= 0) any_ckv = 1;
        }
      }
      if (__syncthreads_count(any_ckv) == 0) {
        if (a.pdl_post) pdl_trigger();
        size_t base = ((size_t)r * a.splits + split) * kHeads;
        if constexpr (!SkipEmpty) {
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            int d = warp * 128 + i * 8 + 2 * t;
            *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(0.f, 0.f);
            *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(0.f, 0.f);
          }
        }
        if (threadIdx.x < kHeads) {
          *reinterpret_cast<float2*>(a.pml + (base + threadIdx.x) * 2) = make_float2(-1e30f, 0.f);
        }
        return;
      }
    }
  }
  const Window win = win_at(a.win, r);
  const Compressed ckv = ckv_at(a.ckv, r);
  if (a.kv_pf == 1 && b0 >= a.nwin && b0 < b1 && a.topk)
    prefetch_ckv_block_l2(ckv, a.topk + (size_t)r * a.kmax, b0 - a.nwin, warp, lane);
  const float2* tb = a.table + (size_t)p * 32;
  const uint16_t* qrow = a.q + (size_t)r * kHeads * kHead;
#pragma unroll
  for (int it = 0; it < kHeads * kHead / 8 / 128; ++it) {
    int i = threadIdx.x + 128 * it;
    int h = i >> 6, c = (i & 63) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qrow + h * kHead + c);
    if (c >= kHead - kRope) {
      uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x0 = __uint_as_float(w[j] << 16), x1 = __uint_as_float(w[j] & 0xffff0000u);
        float2 cs = tb[((c - (kHead - kRope)) >> 1) + j];
        rope_pair(x0, x1, cs.x, cs.y, false);
        w[j] = pack_bf16(x0, x1);
      }
      v = make_uint4(w[0], w[1], w[2], w[3]);
    }
    *reinterpret_cast<uint4*>(qs + h * kRowS + c) = v;
  }
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  for (int blk = b0; blk < b1; ++blk) {
    if (blk < a.nwin && wlo + blk * kBlk > whi) continue;
    __syncthreads();
    int my_kp = -1;
    if (lane < 16) {
      int key = warp * 16 + lane;
      if (blk < a.nwin) {
        int kp = wlo + blk * kBlk + key;
        my_kp = kp <= whi ? tree_remap_win(a.tree, r, kp) : -1;
      } else {
        int jp = a.topk[(size_t)r * a.kmax + (blk - a.nwin) * kBlk + key];
        my_kp = jp >= 0 ? tree_remap_ckv(a.tree, a.tree_ratio, r, jp) : -1;
      }
      kvalid[key] = my_kp >= 0;
    }
    if (blk >= a.nwin && __syncthreads_count(lane < 16 && my_kp >= 0) == 0) continue;
    if (blk < a.nwin) {
      uint4 c[16];
      uint32_t e[16];
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        int kp = __shfl_sync(0xffffffffu, my_kp, kk), slot = (kp - win.base) & win.mask;
        c[kk] = kp >= 0 ? *reinterpret_cast<const uint4*>(win.kv + (size_t)slot * kHead + lane * 16)
                        : make_uint4(0, 0, 0, 0);
        e[kk] = kp >= 0 ? win.sc[slot * 16 + lane / 2] : 127u;
      }
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        float s = ue8m0_to_f(e[kk]);
        const uint32_t cw[4] = {c[kk].x, c[kk].y, c[kk].z, c[kk].w};
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b = cw[j >> 1] >> (16 * (j & 1));
          w[j] = pack_bf16(__fmul_rn(e4m3_to_f(b & 0xff), s), __fmul_rn(e4m3_to_f((b >> 8) & 0xff), s));
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + kk) * kRowS + lane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    } else {  // Wave 21C: attn_kernel_hoist E2M1Hw & EvictFirst
      uint2 c[16];
      uint32_t e[16];
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        int kp = __shfl_sync(0xffffffffu, my_kp, kk);
        c[kk] = kp >= 0 ? ld_u2_opt(reinterpret_cast<const uint2*>(ckv.kv + (size_t)kp * (kHead / 2) + lane * 8), EvictFirst)
                        : make_uint2(0, 0);
        e[kk] = kp >= 0 ? ld_u8_opt(ckv.sc + (size_t)kp * 32 + lane, EvictFirst) : 0u;
      }
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const uint32_t cw[2] = {c[kk].x, c[kk].y};
        uint32_t w[8];
        if constexpr (E2M1Hw) {
          const uint32_t hs = e4m3x2_h2_sa(e[kk] | (e[kk] << 8));
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint32_t b = cw[j >> 2] >> (8 * (j & 3));
            w[j] = e2m1x2_dequant_bf16x2(b, hs);
          }
        } else {
          float s = e4m3_to_f(e[kk]);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint32_t b = cw[j >> 2] >> (8 * (j & 3));
            w[j] = pack_bf16(__fmul_rn(e2m1_lut[b & 15], s), __fmul_rn(e2m1_lut[(b >> 4) & 15], s));
          }
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + kk) * kRowS + lane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
    __syncthreads();
    // mega19a: k+1 KV prefetch in attn_kernel_hoist
    if (a.kv_pf && blk + 1 < b1 && blk + 1 >= a.nwin && a.topk)
      prefetch_ckv_block_l2(ckv, a.topk + (size_t)r * a.kmax, blk + 1 - a.nwin, warp, lane);
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 8
    for (int kk = 0; kk < kHead / 16; ++kk) {
      uint32_t af[4], bf[4];
      ldsm_x4(af, qs + (lane & 15) * kRowS + kk * 16 + (lane >> 4) * 8);
      ldsm_x4(bf, ks + (warp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kRowS + kk * 16 + ((lane >> 3) & 1) * 8);
      mma_bf16(s[0], af, bf[0], bf[1]);
      mma_bf16(s[1], af, bf[2], bf[3]);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int key = warp * 16 + nt * 8 + 2 * t + (j & 1);
        s[nt][j] = kvalid[key] ? __fmul_rn(s[nt][j], a.scale) : -INFINITY;
        if (j < 2)
          mx0 = fmaxf(mx0, s[nt][j]);
        else
          mx1 = fmaxf(mx1, s[nt][j]);
      }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
    }
    if (t == 0) {
      red[warp * kHeads + g] = mx0;
      red[warp * kHeads + g + 8] = mx1;
    }
    __syncthreads();
    float mn0 = m0, mn1 = m1;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      mn0 = fmaxf(mn0, red[w * kHeads + g]);
      mn1 = fmaxf(mn1, red[w * kHeads + g + 8]);
    }
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      float p0 = expf(__fsub_rn(s[nt][0], mn0)), p1 = expf(__fsub_rn(s[nt][1], mn0));
      float p2 = expf(__fsub_rn(s[nt][2], mn1)), p3 = expf(__fsub_rn(s[nt][3], mn1));
      sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
      sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
      int col = warp * 16 + nt * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_bf16(p0, p1);
      *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_bf16(p2, p3);
    }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, o2));
      sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, o2));
    }
    if (t == 0) {
      red[4 * kHeads + warp * kHeads + g] = sum0;
      red[4 * kHeads + warp * kHeads + g + 8] = sum1;
    }
    __syncthreads();
    float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
    float bs0 = 0.f, bs1 = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      bs0 = __fadd_rn(bs0, red[4 * kHeads + w * kHeads + g]);
      bs1 = __fadd_rn(bs1, red[4 * kHeads + w * kHeads + g + 8]);
    }
    l0 = __fadd_rn(__fmul_rn(l0, al0), bs0);
    l1 = __fadd_rn(__fmul_rn(l1, al1), bs1);
    m0 = mn0;
    m1 = mn1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[i][0] = __fmul_rn(o[i][0], al0);
      o[i][1] = __fmul_rn(o[i][1], al0);
      o[i][2] = __fmul_rn(o[i][2], al1);
      o[i][3] = __fmul_rn(o[i][3], al1);
    }
#pragma unroll
    for (int kk = 0; kk < kBlk / 16; ++kk) {
      uint32_t af[4];
      ldsm_x4(af, ps + (lane & 15) * kPS + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, ks + (kk * 16 + (lane & 15)) * kRowS + warp * 128 + np * 16 + (lane >> 4) * 8);
        mma_bf16(o[2 * np], af, bf[0], bf[1]);
        mma_bf16(o[2 * np + 1], af, bf[2], bf[3]);
      }
    }
  }
  // mega19a: post-KV PDL in attn_kernel_hoist
  if (a.pdl_post) pdl_trigger();
  if (a.splits == 1) {
    float d0 = __fadd_rn(l0, expf(__fsub_rn(a.sink[g], m0))), d1 = __fadd_rn(l1, expf(__fsub_rn(a.sink[g + 8], m1)));
    uint16_t* orow = a.out ? a.out + (size_t)r * kHeads * kHead : nullptr;
    if (a.out_q) {
      uint8_t* qrow = a.out_q + (size_t)r * kHeads * kHead;
      uint8_t* srow = a.out_s + (size_t)r * kHeads * (kHead / 32);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        uint32_t p0[4], p1[4];
        float v0[8], v1[8];
        float amax0 = 0.f, amax1 = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = b * 4 + k;
          const int d = warp * 128 + i * 8 + 2 * t;
          p0[k] = finish_pair(__fdiv_rn(o[i][0], d0), __fdiv_rn(o[i][1], d0), d, tb);
          p1[k] = finish_pair(__fdiv_rn(o[i][2], d1), __fdiv_rn(o[i][3], d1), d, tb);
          if (orow) {
            *reinterpret_cast<uint32_t*>(orow + g * kHead + d) = p0[k];
            *reinterpret_cast<uint32_t*>(orow + (g + 8) * kHead + d) = p1[k];
          }
          v0[2 * k] = bf2f((uint16_t)(p0[k] & 0xFFFFu));
          v0[2 * k + 1] = bf2f((uint16_t)(p0[k] >> 16));
          v1[2 * k] = bf2f((uint16_t)(p1[k] & 0xFFFFu));
          v1[2 * k + 1] = bf2f((uint16_t)(p1[k] >> 16));
          amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * k]), fabsf(v0[2 * k + 1])));
          amax1 = fmaxf(amax1, fmaxf(fabsf(v1[2 * k]), fabsf(v1[2 * k + 1])));
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
        const float s0 = fp8_block_scale(amax0), s1 = fp8_block_scale(amax1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int d = warp * 128 + (b * 4 + k) * 8 + 2 * t;
          const uint16_t q0 = (uint16_t)fp8_code(v0[2 * k], s0) | ((uint16_t)fp8_code(v0[2 * k + 1], s0) << 8);
          const uint16_t q1 = (uint16_t)fp8_code(v1[2 * k], s1) | ((uint16_t)fp8_code(v1[2 * k + 1], s1) << 8);
          *reinterpret_cast<uint16_t*>(qrow + g * kHead + d) = q0;
          *reinterpret_cast<uint16_t*>(qrow + (g + 8) * kHead + d) = q1;
        }
        if (t == 0 && a.out_s) {
          srow[g * (kHead / 32) + warp * 4 + b] = f_to_ue8m0(s0);
          srow[(g + 8) * (kHead / 32) + warp * 4 + b] = f_to_ue8m0(s1);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        int d = warp * 128 + i * 8 + 2 * t;
        *reinterpret_cast<uint32_t*>(orow + g * kHead + d) =
            finish_pair(__fdiv_rn(o[i][0], d0), __fdiv_rn(o[i][1], d0), d, tb);
        *reinterpret_cast<uint32_t*>(orow + (g + 8) * kHead + d) =
            finish_pair(__fdiv_rn(o[i][2], d1), __fdiv_rn(o[i][3], d1), d, tb);
      }
    }
  } else {
    size_t base = ((size_t)r * a.splits + split) * kHeads;
    if constexpr (SkipEmpty) {
      if (l0 != 0.f) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          int d = warp * 128 + i * 8 + 2 * t;
          *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(o[i][0], o[i][1]);
        }
      }
      if (l1 != 0.f) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          int d = warp * 128 + i * 8 + 2 * t;
          *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        int d = warp * 128 + i * 8 + 2 * t;
        *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(o[i][0], o[i][1]);
        *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
      }
    }
    if (warp == 0 && t == 0) {
      *reinterpret_cast<float2*>(a.pml + (base + g) * 2) = make_float2(m0, l0);
      *reinterpret_cast<float2*>(a.pml + (base + g + 8) * 2) = make_float2(m1, l1);
    }
  }
}

// ===================================================================================================
// mega10b P2: DSGB10_ATTN_COMBINE_FAST=1 — 1-RTT parallel pml load + ballot active-split compaction.
// Replaces 2 x splits serialized pml polling across 128 threads with 1 parallel wave across tid < splits,
// precomputes expf(ml.x - m) once per active split, and merges ONLY active splits in strictly ascending
// order -> 100% 0-ULP bit-identical on ALL contexts & arbitrary topk (splits <= 128).
// ===================================================================================================
template <bool SkipEmpty, bool HoistRope = false>
__global__ void __launch_bounds__(128) attn_combine_kernel_fast(const float* po, const float* pml, const float* sink,
                                                                const int* pos, const float2* table, int splits,
                                                                uint16_t* out, uint8_t* out_q, uint8_t* out_s,
                                                                int ratio = 0, int elide = 0) {
  __shared__ float s_wmax[4];
  __shared__ int s_wcnt[4];
  __shared__ int s_act_s[128];
  __shared__ float s_act_f[128];
  __shared__ float s_act_l[128];
  int r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, d = tid * 4;
  int warp = tid >> 5, lane = tid & 31;
  pdl_trigger();
  float sk = sink[h];
  bool rope = d >= kHead - kRope;
  float2 cs0 = make_float2(0.f, 0.f), cs1 = cs0;
  int p = 0;
  if constexpr (HoistRope) {
    // Wave 19A (PR #28, DSGB10_PDL_ATTN_OPT bit 1): pos & RoPE table are immutable during attn_kernel.
    p = pos[r];
    if (rope) {
      const float2* tb = table + (size_t)p * 32;
      cs0 = tb[(d - (kHead - kRope)) >> 1];
      cs1 = tb[(d + 2 - (kHead - kRope)) >> 1];
    }
  }
  pdl_wait();
  if constexpr (!HoistRope) {
    p = pos[r];
    if (rope) {
      const float2* tb = table + (size_t)p * 32;
      cs0 = tb[(d - (kHead - kRope)) >> 1];
      cs1 = tb[(d + 2 - (kHead - kRope)) >> 1];
    }
  }
  size_t base = (size_t)r * splits * kHeads + h;
  const bool elided_s = (elide && tid < splits && empty_target_split(tid, p, ratio, (elide & 16) != 0));
  float2 my_ml = make_float2(-1e30f, 0.f);
  if (tid < splits && !elided_s) {
    my_ml = *reinterpret_cast<const float2*>(pml + (base + (size_t)tid * kHeads) * 2);
  }
  float wm = my_ml.x;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, o));
  if (lane == 0) s_wmax[warp] = wm;
  const bool active = (tid < splits) && !elided_s && (!SkipEmpty || my_ml.y != 0.f);
  const unsigned mask = __ballot_sync(0xffffffffu, active);
  const int w_off = __popc(mask & ((1u << lane) - 1u));
  if (lane == 0) s_wcnt[warp] = __popc(mask);
  __syncthreads();
  float m = -1e30f;
#pragma unroll
  for (int w = 0; w < 4; ++w) m = fmaxf(m, s_wmax[w]);
  const int n_act = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3];
  if (active) {
    int base_w = 0;
    if (warp > 0) base_w += s_wcnt[0];
    if (warp > 1) base_w += s_wcnt[1];
    if (warp > 2) base_w += s_wcnt[2];
    const int idx = base_w + w_off;
    s_act_s[idx] = tid;
    s_act_f[idx] = expf(__fsub_rn(my_ml.x, m));
    s_act_l[idx] = my_ml.y;
  }
  __syncthreads();
  float l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < n_act; ++k) {
    const int s = s_act_s[k];
    const float f = s_act_f[k];
    l = __fadd_rn(l, __fmul_rn(s_act_l[k], f));
    float4 v = *reinterpret_cast<const float4*>(po + (base + (size_t)s * kHeads) * kHead + d);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(v.x, f));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(v.y, f));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(v.z, f));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(v.w, f));
  }
  l = __fadd_rn(l, expf(__fsub_rn(sk, m)));
  uint32_t w0 = finish_pair(__fdiv_rn(acc[0], l), __fdiv_rn(acc[1], l), rope, cs0);
  uint32_t w1 = finish_pair(__fdiv_rn(acc[2], l), __fdiv_rn(acc[3], l), rope, cs1);
  const size_t rh = (size_t)r * kHeads + h;
  if (out) *reinterpret_cast<uint2*>(out + rh * kHead + d) = make_uint2(w0, w1);
  if (out_q) {
    const float f0 = bf2f((uint16_t)(w0 & 0xFFFFu)), f1 = bf2f((uint16_t)(w0 >> 16));
    const float f2 = bf2f((uint16_t)(w1 & 0xFFFFu)), f3 = bf2f((uint16_t)(w1 >> 16));
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc = fp8_block_scale(amax);
    const uint32_t q4 = (uint32_t)fp8_code(f0, sc) | ((uint32_t)fp8_code(f1, sc) << 8) |
                        ((uint32_t)fp8_code(f2, sc) << 16) | ((uint32_t)fp8_code(f3, sc) << 24);
    *reinterpret_cast<uint32_t*>(out_q + rh * kHead + d) = q4;
    if ((threadIdx.x & 7) == 0 && out_s) out_s[rh * (kHead / 32) + (threadIdx.x >> 3)] = f_to_ue8m0(sc);
  }
}

// ===================================================================================================
// mega10b P3a: DSGB10_ATTN_2CTA=1 (per_split == 1 && splits > 1, 100% of decode R<=16 splits=34)
// 2-pass D=256 tiled kBlk=64 kernel: qs[16][264] + ks[64][264] -> 45,312 B dynamic SMEM (46,400 B
// total -> 2 CTAs/SM on SM121a 100 KiB SMEM!). 4-key chunked KV loads + streaming o[8][4] -> REG<=128,
// STACK=0. Includes hoisted empty-split check BEFORE Q load. Exact kk=0..31 QK & kk=0..3 PV -> 0-ULP!
// ===================================================================================================
template <bool SkipEmpty, bool E2M1Hw = false, bool EvictFirst = false>
__global__ void __launch_bounds__(128, 2) attn_kernel_2cta_d256(AttnArgs a) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ float e2m1_lut[16];
  if (!a.pdl_post) pdl_trigger();
  if constexpr (!E2M1Hw) {
    if (threadIdx.x < 16) e2m1_lut[threadIdx.x] = e2m1_to_f(threadIdx.x);
  }
  pdl_wait();
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);      // [16][kHalfS] = 8,448 B
  uint16_t* ks = qs + kHeads * kHalfS;                       // [64][kHalfS] = 33,792 B
  uint16_t* ps = ks + kBlk * kHalfS;                         // [16][kPS]    = 2,304 B
  float* red = reinterpret_cast<float*>(ps + kHeads * kPS);  // [2][4][16]   = 512 B
  int* kvalid = reinterpret_cast<int*>(red + 2 * 4 * kHeads);
  int r = blockIdx.y, split = blockIdx.x;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int p = a.pos[r];
  if ((a.elide & 4) && a.splits > 1 && a.per_split == 1 && !a.wb.lo && !a.wb.hi &&
      empty_target_split(split, p, a.ratio, (a.elide & 16) != 0)) {
    if (a.pdl_post) pdl_trigger();
    const size_t base = ((size_t)r * a.splits + split) * kHeads;
    if (!SkipEmpty && (a.elide & 8) == 0) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int d = warp * 128 + i * 8 + 2 * t;
        *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(0.f, 0.f);
        *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(0.f, 0.f);
      }
    }
    if (threadIdx.x < kHeads) {
      *reinterpret_cast<float2*>(a.pml + (base + threadIdx.x) * 2) = make_float2(-1e30f, 0.f);
    }
    return;
  }
  int whi = a.wb.hi ? a.wb.hi[r] : p, wlo = max(0, a.wb.lo ? a.wb.lo[r] : whi - (kWindow - 1));
  const int blk = split;  // dispatched only when a.per_split == 1 && a.splits > 1
  int my_kp = -1;
  bool is_empty = false;
  if (blk < a.nwin) {
    if (wlo + blk * kBlk > whi) {
      is_empty = true;
    } else if (lane < 16) {
      int key = warp * 16 + lane;
      int kp = wlo + blk * kBlk + key;
      my_kp = kp <= whi ? tree_remap_win(a.tree, r, kp) : -1;
      kvalid[key] = my_kp >= 0;
    }
  } else {
    if (lane < 16) {
      int key = warp * 16 + lane;
      int jp = a.topk[(size_t)r * a.kmax + (blk - a.nwin) * kBlk + key];
      my_kp = jp >= 0 ? tree_remap_ckv(a.tree, a.tree_ratio, r, jp) : -1;
      kvalid[key] = my_kp >= 0;
    }
    if (__syncthreads_count(lane < 16 && my_kp >= 0) == 0) is_empty = true;
  }
  if (is_empty) {
    if (a.pdl_post) pdl_trigger();
    size_t base = ((size_t)r * a.splits + split) * kHeads;
    if constexpr (!SkipEmpty) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        int d = warp * 128 + i * 8 + 2 * t;
        *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(0.f, 0.f);
        *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(0.f, 0.f);
      }
    }
    if (threadIdx.x < kHeads) {
      *reinterpret_cast<float2*>(a.pml + (base + threadIdx.x) * 2) = make_float2(-1e30f, 0.f);
    }
    return;
  }
  const Window win = win_at(a.win, r);
  const Compressed ckv = ckv_at(a.ckv, r);
  if (a.kv_pf == 1 && blk >= a.nwin && a.topk)
    prefetch_ckv_block_l2(ckv, a.topk + (size_t)r * a.kmax, blk - a.nwin, warp, lane);
  const float2* tb = a.table + (size_t)p * 32;
  const uint16_t* qrow = a.q + (size_t)r * kHeads * kHead;

  auto dequant_ks_256 = [&](int half, bool evict) {
    const int d_base = half * kHalf;
    if (blk < a.nwin) {
#pragma unroll
      for (int grp = 0; grp < 16; grp += 4) {
        uint2 c[4];
        uint32_t e[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int kp = __shfl_sync(0xffffffffu, my_kp, grp + j);
          int slot = (kp - win.base) & win.mask;
          c[j] = kp >= 0 ? *reinterpret_cast<const uint2*>(win.kv + (size_t)slot * kHead + d_base + lane * 8)
                         : make_uint2(0, 0);
          e[j] = kp >= 0 ? win.sc[slot * 16 + half * 8 + (lane >> 2)] : 127u;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float s = ue8m0_to_f(e[j]);
          const uint32_t cw[2] = {c[j].x, c[j].y};
          uint32_t w[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            uint32_t b = cw[k >> 1] >> (16 * (k & 1));
            w[k] = pack_bf16(__fmul_rn(e4m3_to_f(b & 0xff), s), __fmul_rn(e4m3_to_f((b >> 8) & 0xff), s));
          }
          *reinterpret_cast<uint4*>(ks + (warp * 16 + grp + j) * kHalfS + lane * 8) =
              make_uint4(w[0], w[1], w[2], w[3]);
        }
      }
    } else {
      const bool cs = EvictFirst && evict;
#pragma unroll
      for (int grp = 0; grp < 16; grp += 4) {
        uint32_t c[4];
        uint32_t e[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int kp = __shfl_sync(0xffffffffu, my_kp, grp + j);
          c[j] = kp >= 0
                     ? ld_u32_opt(reinterpret_cast<const uint32_t*>(ckv.kv + (size_t)kp * (kHead / 2) + half * 128 + lane * 4), cs)
                     : 0u;
          e[j] = kp >= 0 ? ld_u8_opt(ckv.sc + (size_t)kp * 32 + half * 16 + (lane >> 1), cs) : 0u;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t w[4];
          if constexpr (E2M1Hw) {
            const uint32_t hs = e4m3x2_h2_sa(e[j] | (e[j] << 8));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              uint32_t b = c[j] >> (8 * k);
              w[k] = e2m1x2_dequant_bf16x2(b, hs);
            }
          } else {
            float s = e4m3_to_f(e[j]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              uint32_t b = c[j] >> (8 * k);
              w[k] = pack_bf16(__fmul_rn(e2m1_lut[b & 15], s), __fmul_rn(e2m1_lut[(b >> 4) & 15], s));
            }
          }
          *reinterpret_cast<uint4*>(ks + (warp * 16 + grp + j) * kHalfS + lane * 8) =
              make_uint4(w[0], w[1], w[2], w[3]);
        }
      }
    }
  };

  // QK pass 0 (d = 0..255, no RoPE) -> exact kk = 0..15
  float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int it = 0; it < kHeads * kHalf / 8 / 128; ++it) {
    int i = threadIdx.x + 128 * it;
    int h = i >> 5, c_loc = (i & 31) * 8;
    *reinterpret_cast<uint4*>(qs + h * kHalfS + c_loc) = *reinterpret_cast<const uint4*>(qrow + h * kHead + c_loc);
  }
  dequant_ks_256(0, false);
  __syncthreads();
#pragma unroll 8
  for (int kk = 0; kk < kHalf / 16; ++kk) {
    uint32_t af[4], bf[4];
    ldsm_x4(af, qs + (lane & 15) * kHalfS + kk * 16 + (lane >> 4) * 8);
    ldsm_x4(bf, ks + (warp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kHalfS + kk * 16 + ((lane >> 3) & 1) * 8);
    mma_bf16(s[0], af, bf[0], bf[1]);
    mma_bf16(s[1], af, bf[2], bf[3]);
  }
  __syncthreads();

  // QK pass 1 (d = 256..511, RoPE on d >= 448) -> exact kk = 16..31
#pragma unroll
  for (int it = 0; it < kHeads * kHalf / 8 / 128; ++it) {
    int i = threadIdx.x + 128 * it;
    int h = i >> 5, c_loc = (i & 31) * 8, c = kHalf + c_loc;
    uint4 v = *reinterpret_cast<const uint4*>(qrow + h * kHead + c);
    if (c >= kHead - kRope) {
      uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x0 = __uint_as_float(w[j] << 16), x1 = __uint_as_float(w[j] & 0xffff0000u);
        float2 cs = tb[((c - (kHead - kRope)) >> 1) + j];
        rope_pair(x0, x1, cs.x, cs.y, false);
        w[j] = pack_bf16(x0, x1);
      }
      v = make_uint4(w[0], w[1], w[2], w[3]);
    }
    *reinterpret_cast<uint4*>(qs + h * kHalfS + c_loc) = v;
  }
  dequant_ks_256(1, true);
  __syncthreads();
#pragma unroll 8
  for (int kk = 0; kk < kHalf / 16; ++kk) {
    uint32_t af[4], bf[4];
    ldsm_x4(af, qs + (lane & 15) * kHalfS + kk * 16 + (lane >> 4) * 8);
    ldsm_x4(bf, ks + (warp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kHalfS + kk * 16 + ((lane >> 3) & 1) * 8);
    mma_bf16(s[0], af, bf[0], bf[1]);
    mma_bf16(s[1], af, bf[2], bf[3]);
  }

  // Exact kBlk=64 softmax (identical to attn_kernel)
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int key = warp * 16 + nt * 8 + 2 * t + (j & 1);
      s[nt][j] = kvalid[key] ? __fmul_rn(s[nt][j], a.scale) : -INFINITY;
      if (j < 2)
        mx0 = fmaxf(mx0, s[nt][j]);
      else
        mx1 = fmaxf(mx1, s[nt][j]);
    }
#pragma unroll
  for (int o2 = 1; o2 < 4; o2 <<= 1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
  }
  if (t == 0) {
    red[warp * kHeads + g] = mx0;
    red[warp * kHeads + g + 8] = mx1;
  }
  __syncthreads();
  float mn0 = m0, mn1 = m1;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    mn0 = fmaxf(mn0, red[w * kHeads + g]);
    mn1 = fmaxf(mn1, red[w * kHeads + g + 8]);
  }
  float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    float p0 = expf(__fsub_rn(s[nt][0], mn0)), p1 = expf(__fsub_rn(s[nt][1], mn0));
    float p2 = expf(__fsub_rn(s[nt][2], mn1)), p3 = expf(__fsub_rn(s[nt][3], mn1));
    sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
    sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
    int col = warp * 16 + nt * 8 + 2 * t;
    *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_bf16(p0, p1);
    *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_bf16(p2, p3);
  }
#pragma unroll
  for (int o2 = 1; o2 < 4; o2 <<= 1) {
    sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, o2));
    sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, o2));
  }
  if (t == 0) {
    red[4 * kHeads + warp * kHeads + g] = sum0;
    red[4 * kHeads + warp * kHeads + g + 8] = sum1;
  }
  __syncthreads();
  float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
  float bs0 = 0.f, bs1 = 0.f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    bs0 = __fadd_rn(bs0, red[4 * kHeads + w * kHeads + g]);
    bs1 = __fadd_rn(bs1, red[4 * kHeads + w * kHeads + g + 8]);
  }
  l0 = __fadd_rn(__fmul_rn(l0, al0), bs0);
  l1 = __fadd_rn(__fmul_rn(l1, al1), bs1);
  m0 = mn0;
  m1 = mn1;

  // Streaming 2-half PV into o[8][4] (only 32 acc regs!) -> direct coalesced writes to a.po
  const size_t base = ((size_t)r * a.splits + split) * kHeads;
  auto run_pv_half = [&](int half) {
    float o[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < kBlk / 16; ++kk) {
      uint32_t af[4];
      ldsm_x4(af, ps + (lane & 15) * kPS + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, ks + (kk * 16 + (lane & 15)) * kHalfS + warp * 64 + np * 16 + (lane >> 4) * 8);
        mma_bf16(o[2 * np], af, bf[0], bf[1]);
        mma_bf16(o[2 * np + 1], af, bf[2], bf[3]);
      }
    }
    const int d_base = half * kHalf;
    if constexpr (SkipEmpty) {
      if (l0 != 0.f) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          int d = d_base + warp * 64 + i * 8 + 2 * t;
          *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(o[i][0], o[i][1]);
        }
      }
      if (l1 != 0.f) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          int d = d_base + warp * 64 + i * 8 + 2 * t;
          *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int d = d_base + warp * 64 + i * 8 + 2 * t;
        *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(o[i][0], o[i][1]);
        *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
      }
    }
  };

  // Half 1 (d=256..511) is ALREADY in ks (zero reload!)
  run_pv_half(1);
  __syncthreads();
  // Reload Half 0 (d=0..255) from L1/L2 cache
  dequant_ks_256(0, true);
  __syncthreads();
  // mega19a: post-KV PDL in attn_kernel_2cta_d256
  if (a.pdl_post) pdl_trigger();
  run_pv_half(0);

  if (warp == 0 && t == 0) {
    *reinterpret_cast<float2*>(a.pml + (base + g) * 2) = make_float2(m0, l0);
    *reinterpret_cast<float2*>(a.pml + (base + g + 8) * 2) = make_float2(m1, l1);
  }
}

// ===================================================================================================
// mega10b P3b: DSGB10_ATTN_2CTA=1 (per_split > 1 or splits == 1) or =2 (forced)
// 4-pass D=128 tiled kBlk=64 kernel: full qs[16][520] resident across all blocks + ks[64][136] ->
// 37,120 B dynamic SMEM (38,208 B total -> 38 KiB aligned -> 2 CTAs/SM on SM121a 100 KiB SMEM!).
// 4-key chunked KV loads (c[4], e[4]) -> REG<=128, STACK=0. Warp-interleaved 32-dim ownership per
// quarter keeps all 4 warps active on every PV pass and aligns 1:1 with 32-elem FP8 quant blocks.
// Includes hoisted empty-split check. Exact kk=0..31 QK & kk=0..3 PV -> 100% 0-ULP bit-identical!
// ===================================================================================================
template <bool SkipEmpty, bool E2M1Hw = false, bool EvictFirst = false>
__global__ void __launch_bounds__(128, 2) attn_kernel_2cta_d128(AttnArgs a) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ float e2m1_lut[16];
  if (!a.pdl_post) pdl_trigger();
  if constexpr (!E2M1Hw) {
    if (threadIdx.x < 16) e2m1_lut[threadIdx.x] = e2m1_to_f(threadIdx.x);
  }
  pdl_wait();
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);      // [16][kRowS]  = 16,640 B
  uint16_t* ks = qs + kHeads * kRowS;                        // [64][kTileS] = 17,408 B
  uint16_t* ps = ks + kBlk * kTileS;                         // [16][kPS]    = 2,304 B
  float* red = reinterpret_cast<float*>(ps + kHeads * kPS);  // [2][4][16]   = 512 B
  int* kvalid = reinterpret_cast<int*>(red + 2 * 4 * kHeads);
  int r = blockIdx.y, split = blockIdx.x;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int p = a.pos[r];
  if ((a.elide & 4) && a.splits > 1 && a.per_split == 1 && !a.wb.lo && !a.wb.hi &&
      empty_target_split(split, p, a.ratio, (a.elide & 16) != 0)) {
    if (a.pdl_post) pdl_trigger();
    const size_t base = ((size_t)r * a.splits + split) * kHeads;
    if (!SkipEmpty && (a.elide & 8) == 0) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int d = warp * 128 + i * 8 + 2 * t;
        *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(0.f, 0.f);
        *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(0.f, 0.f);
      }
    }
    if (threadIdx.x < kHeads) {
      *reinterpret_cast<float2*>(a.pml + (base + threadIdx.x) * 2) = make_float2(-1e30f, 0.f);
    }
    return;
  }
  int whi = a.wb.hi ? a.wb.hi[r] : p, wlo = max(0, a.wb.lo ? a.wb.lo[r] : whi - (kWindow - 1));
  int b0 = split * a.per_split, b1 = min(a.nblocks, b0 + a.per_split);
  // Hoisted empty-split early-exit BEFORE 16 KB Q load + RoPE:
  if (a.splits > 1) {
    const bool has_win = (b0 < a.nwin) && (wlo + b0 * kBlk <= whi);
    if (!has_win) {
      int any_ckv = 0;
      if (b1 > a.nwin && a.topk) {
        const int c0 = (max(b0, a.nwin) - a.nwin) * kBlk;
        const int c1 = (b1 - a.nwin) * kBlk;
        const int* rtopk = a.topk + (size_t)r * a.kmax;
        for (int idx = c0 + threadIdx.x; idx < c1; idx += 128) {
          if (rtopk[idx] >= 0) any_ckv = 1;
        }
      }
      if (__syncthreads_count(any_ckv) == 0) {
        if (a.pdl_post) pdl_trigger();
        size_t base = ((size_t)r * a.splits + split) * kHeads;
        if constexpr (!SkipEmpty) {
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            int d = warp * 128 + i * 8 + 2 * t;
            *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(0.f, 0.f);
            *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(0.f, 0.f);
          }
        }
        if (threadIdx.x < kHeads) {
          *reinterpret_cast<float2*>(a.pml + (base + threadIdx.x) * 2) = make_float2(-1e30f, 0.f);
        }
        return;
      }
    }
  }
  const Window win = win_at(a.win, r);
  const Compressed ckv = ckv_at(a.ckv, r);
  // mega19a: pre-Q b0 KV prefetch in attn_kernel_2cta_d128
  if (a.kv_pf == 1 && b0 >= a.nwin && b0 < b1 && a.topk)
    prefetch_ckv_block_l2(ckv, a.topk + (size_t)r * a.kmax, b0 - a.nwin, warp, lane);
  const float2* tb = a.table + (size_t)p * 32;
  const uint16_t* qrow = a.q + (size_t)r * kHeads * kHead;
#pragma unroll
  for (int it = 0; it < kHeads * kHead / 8 / 128; ++it) {
    int i = threadIdx.x + 128 * it;
    int h = i >> 6, c = (i & 63) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qrow + h * kHead + c);
    if (c >= kHead - kRope) {
      uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x0 = __uint_as_float(w[j] << 16), x1 = __uint_as_float(w[j] & 0xffff0000u);
        float2 cs = tb[((c - (kHead - kRope)) >> 1) + j];
        rope_pair(x0, x1, cs.x, cs.y, false);
        w[j] = pack_bf16(x0, x1);
      }
      v = make_uint4(w[0], w[1], w[2], w[3]);
    }
    *reinterpret_cast<uint4*>(qs + h * kRowS + c) = v;
  }
  const int subkey = lane >> 3, sublane = lane & 7;
  auto dequant_ks_128 = [&](int blk, int my_kp, int q, bool evict) {
    const int d_base = q * kTile;
    if (blk < a.nwin) {
      uint4 c[4];
      uint32_t e[4];
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        int kp = __shfl_sync(0xffffffffu, my_kp, grp * 4 + subkey);
        int slot = (kp - win.base) & win.mask;
        c[grp] = kp >= 0 ? *reinterpret_cast<const uint4*>(win.kv + (size_t)slot * kHead + d_base + sublane * 16)
                         : make_uint4(0, 0, 0, 0);
        e[grp] = kp >= 0 ? win.sc[slot * 16 + (d_base >> 5) + (sublane >> 1)] : 127u;
      }
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        float s = ue8m0_to_f(e[grp]);
        const uint32_t cw[4] = {c[grp].x, c[grp].y, c[grp].z, c[grp].w};
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b = cw[j >> 1] >> (16 * (j & 1));
          w[j] = pack_bf16(__fmul_rn(e4m3_to_f(b & 0xff), s), __fmul_rn(e4m3_to_f((b >> 8) & 0xff), s));
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + grp * 4 + subkey) * kTileS + sublane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    } else {
      const bool cs = EvictFirst && evict;
      uint2 c[4];
      uint32_t e[4];
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        int kp = __shfl_sync(0xffffffffu, my_kp, grp * 4 + subkey);
        c[grp] = kp >= 0 ? ld_u2_opt(reinterpret_cast<const uint2*>(ckv.kv + (size_t)kp * (kHead / 2) + (d_base >> 1) + sublane * 8), cs)
                         : make_uint2(0, 0);
        e[grp] = kp >= 0 ? ld_u8_opt(ckv.sc + (size_t)kp * 32 + (d_base >> 4) + sublane, cs) : 0u;
      }
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        const uint32_t cw[2] = {c[grp].x, c[grp].y};
        uint32_t w[8];
        if constexpr (E2M1Hw) {
          const uint32_t hs = e4m3x2_h2_sa(e[grp] | (e[grp] << 8));
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint32_t b = cw[j >> 2] >> (8 * (j & 3));
            w[j] = e2m1x2_dequant_bf16x2(b, hs);
          }
        } else {
          float s = e4m3_to_f(e[grp]);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint32_t b = cw[j >> 2] >> (8 * (j & 3));
            w[j] = pack_bf16(__fmul_rn(e2m1_lut[b & 15], s), __fmul_rn(e2m1_lut[(b >> 4) & 15], s));
          }
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + grp * 4 + subkey) * kTileS + sublane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
  };

  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  // Warp-interleaved 32-dim ownership per 128-dim quarter: o[q*4 + k] -> d = q*128 + warp*32 + k*8 + 2*t
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  for (int blk = b0; blk < b1; ++blk) {
    if (blk < a.nwin && wlo + blk * kBlk > whi) continue;
    __syncthreads();
    int my_kp = -1;
    if (lane < 16) {
      int key = warp * 16 + lane;
      if (blk < a.nwin) {
        int kp = wlo + blk * kBlk + key;
        my_kp = kp <= whi ? tree_remap_win(a.tree, r, kp) : -1;
      } else {
        int jp = a.topk[(size_t)r * a.kmax + (blk - a.nwin) * kBlk + key];
        my_kp = jp >= 0 ? tree_remap_ckv(a.tree, a.tree_ratio, r, jp) : -1;
      }
      kvalid[key] = my_kp >= 0;
    }
    if (blk >= a.nwin && __syncthreads_count(lane < 16 && my_kp >= 0) == 0) continue;

    // mega19a: k+1 KV prefetch in attn_kernel_2cta_d128
    if (a.kv_pf && blk + 1 < b1 && blk + 1 >= a.nwin && a.topk)
      prefetch_ckv_block_l2(ckv, a.topk + (size_t)r * a.kmax, blk + 1 - a.nwin, warp, lane);
    // 4-quarter QK in exact kk = 0..31 order -> 0-ULP identical S
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (q > 0) __syncthreads();
      dequant_ks_128(blk, my_kp, q, q == 3);
      __syncthreads();
      const int d_base = q * kTile;
#pragma unroll
      for (int kk = 0; kk < kTile / 16; ++kk) {
        uint32_t af[4], bf[4];
        ldsm_x4(af, qs + (lane & 15) * kRowS + d_base + kk * 16 + (lane >> 4) * 8);
        ldsm_x4(bf, ks + (warp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kTileS + kk * 16 + ((lane >> 3) & 1) * 8);
        mma_bf16(s[0], af, bf[0], bf[1]);
        mma_bf16(s[1], af, bf[2], bf[3]);
      }
    }

    // Exact kBlk=64 softmax
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int key = warp * 16 + nt * 8 + 2 * t + (j & 1);
        s[nt][j] = kvalid[key] ? __fmul_rn(s[nt][j], a.scale) : -INFINITY;
        if (j < 2)
          mx0 = fmaxf(mx0, s[nt][j]);
        else
          mx1 = fmaxf(mx1, s[nt][j]);
      }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
    }
    if (t == 0) {
      red[warp * kHeads + g] = mx0;
      red[warp * kHeads + g + 8] = mx1;
    }
    __syncthreads();
    float mn0 = m0, mn1 = m1;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      mn0 = fmaxf(mn0, red[w * kHeads + g]);
      mn1 = fmaxf(mn1, red[w * kHeads + g + 8]);
    }
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      float p0 = expf(__fsub_rn(s[nt][0], mn0)), p1 = expf(__fsub_rn(s[nt][1], mn0));
      float p2 = expf(__fsub_rn(s[nt][2], mn1)), p3 = expf(__fsub_rn(s[nt][3], mn1));
      sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
      sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
      int col = warp * 16 + nt * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_bf16(p0, p1);
      *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_bf16(p2, p3);
    }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, o2));
      sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, o2));
    }
    if (t == 0) {
      red[4 * kHeads + warp * kHeads + g] = sum0;
      red[4 * kHeads + warp * kHeads + g + 8] = sum1;
    }
    __syncthreads();
    float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
    float bs0 = 0.f, bs1 = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      bs0 = __fadd_rn(bs0, red[4 * kHeads + w * kHeads + g]);
      bs1 = __fadd_rn(bs1, red[4 * kHeads + w * kHeads + g + 8]);
    }
    l0 = __fadd_rn(__fmul_rn(l0, al0), bs0);
    l1 = __fadd_rn(__fmul_rn(l1, al1), bs1);
    m0 = mn0;
    m1 = mn1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[i][0] = __fmul_rn(o[i][0], al0);
      o[i][1] = __fmul_rn(o[i][1], al0);
      o[i][2] = __fmul_rn(o[i][2], al1);
      o[i][3] = __fmul_rn(o[i][3], al1);
    }

    // 4-quarter PV (q=3 already in ks -> 0 reload; then q=0,1,2 from L1/L2), all 4 warps active!
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
      const int q = (qi == 0) ? 3 : (qi - 1);
      if (qi > 0) {
        __syncthreads();
        dequant_ks_128(blk, my_kp, q, true);
        __syncthreads();
      }
#pragma unroll
      for (int kk = 0; kk < kBlk / 16; ++kk) {
        uint32_t af[4];
        ldsm_x4(af, ps + (lane & 15) * kPS + kk * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf[4];
          ldsm_x4_t(bf, ks + (kk * 16 + (lane & 15)) * kTileS + warp * 32 + np * 16 + (lane >> 4) * 8);
          mma_bf16(o[q * 4 + 2 * np], af, bf[0], bf[1]);
          mma_bf16(o[q * 4 + 2 * np + 1], af, bf[2], bf[3]);
        }
      }
    }
  }
  // mega19a: post-KV PDL in attn_kernel_2cta_d128
  if (a.pdl_post) pdl_trigger();
  if (a.splits == 1) {
    float d0 = __fadd_rn(l0, expf(__fsub_rn(a.sink[g], m0))), d1 = __fadd_rn(l1, expf(__fsub_rn(a.sink[g + 8], m1)));
    uint16_t* orow = a.out ? a.out + (size_t)r * kHeads * kHead : nullptr;
    if (a.out_q) {
      uint8_t* qrow = a.out_q + (size_t)r * kHeads * kHead;
      uint8_t* srow = a.out_s + (size_t)r * kHeads * (kHead / 32);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t p0[4], p1[4];
        float v0[8], v1[8];
        float amax0 = 0.f, amax1 = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = q * 4 + k;
          const int d = q * 128 + warp * 32 + k * 8 + 2 * t;
          p0[k] = finish_pair(__fdiv_rn(o[i][0], d0), __fdiv_rn(o[i][1], d0), d, tb);
          p1[k] = finish_pair(__fdiv_rn(o[i][2], d1), __fdiv_rn(o[i][3], d1), d, tb);
          if (orow) {
            *reinterpret_cast<uint32_t*>(orow + g * kHead + d) = p0[k];
            *reinterpret_cast<uint32_t*>(orow + (g + 8) * kHead + d) = p1[k];
          }
          v0[2 * k] = bf2f((uint16_t)(p0[k] & 0xFFFFu));
          v0[2 * k + 1] = bf2f((uint16_t)(p0[k] >> 16));
          v1[2 * k] = bf2f((uint16_t)(p1[k] & 0xFFFFu));
          v1[2 * k + 1] = bf2f((uint16_t)(p1[k] >> 16));
          amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * k]), fabsf(v0[2 * k + 1])));
          amax1 = fmaxf(amax1, fmaxf(fabsf(v1[2 * k]), fabsf(v1[2 * k + 1])));
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
        const float s0 = fp8_block_scale(amax0), s1 = fp8_block_scale(amax1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int d = q * 128 + warp * 32 + k * 8 + 2 * t;
          const uint16_t q0 = (uint16_t)fp8_code(v0[2 * k], s0) | ((uint16_t)fp8_code(v0[2 * k + 1], s0) << 8);
          const uint16_t q1 = (uint16_t)fp8_code(v1[2 * k], s1) | ((uint16_t)fp8_code(v1[2 * k + 1], s1) << 8);
          *reinterpret_cast<uint16_t*>(qrow + g * kHead + d) = q0;
          *reinterpret_cast<uint16_t*>(qrow + (g + 8) * kHead + d) = q1;
        }
        if (t == 0 && a.out_s) {
          srow[g * (kHead / 32) + q * 4 + warp] = f_to_ue8m0(s0);
          srow[(g + 8) * (kHead / 32) + q * 4 + warp] = f_to_ue8m0(s1);
        }
      }
    } else {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = q * 4 + k;
          const int d = q * 128 + warp * 32 + k * 8 + 2 * t;
          *reinterpret_cast<uint32_t*>(orow + g * kHead + d) =
              finish_pair(__fdiv_rn(o[i][0], d0), __fdiv_rn(o[i][1], d0), d, tb);
          *reinterpret_cast<uint32_t*>(orow + (g + 8) * kHead + d) =
              finish_pair(__fdiv_rn(o[i][2], d1), __fdiv_rn(o[i][3], d1), d, tb);
        }
      }
    }
  } else {
    size_t base = ((size_t)r * a.splits + split) * kHeads;
    if constexpr (SkipEmpty) {
      if (l0 != 0.f) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int i = q * 4 + k;
            const int d = q * 128 + warp * 32 + k * 8 + 2 * t;
            *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(o[i][0], o[i][1]);
          }
        }
      }
      if (l1 != 0.f) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int i = q * 4 + k;
            const int d = q * 128 + warp * 32 + k * 8 + 2 * t;
            *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
          }
        }
      }
    } else {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = q * 4 + k;
          const int d = q * 128 + warp * 32 + k * 8 + 2 * t;
          *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(o[i][0], o[i][1]);
          *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
        }
      }
    }
    if (warp == 0 && t == 0) {
      *reinterpret_cast<float2*>(a.pml + (base + g) * 2) = make_float2(m0, l0);
      *reinterpret_cast<float2*>(a.pml + (base + g + 8) * 2) = make_float2(m1, l1);
    }
  }
}

// mega16b (climb1214): DSGB10_ATTN_WIDE_SPLIT=1 — single-CTA wide sparse attention (1 CTA/row, a.nwin==2, kmax<=512).
// Pre-scans topk into live_mask, keeps block 0 (first[16][4]) and the last live block (o[16][4]) in registers,
// stores per-block (m, l) in shared memory ml[10][kHeads] (zero pml traffic), and merges in exact ascending order
// inside the CTA (skipping attn_combine_kernel, 100% 0-ULP bit-identical to 10-split attn_kernel + attn_combine_kernel).
template <bool E2M1Hw = false, bool EvictFirst = false>
__global__ void __launch_bounds__(128) attn_kernel_wide(AttnArgs a) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ float e2m1_lut[16];
  __shared__ unsigned live_mask;
  __shared__ float2 ml[10][kHeads];
  // mega19a: pdl_post in attn_kernel_wide
  if (!a.pdl_post) pdl_trigger();
  if constexpr (!E2M1Hw) {
    if (threadIdx.x < 16) e2m1_lut[threadIdx.x] = e2m1_to_f(threadIdx.x);
  }
  pdl_wait();
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);      // [16][kRowS]
  uint16_t* ks = qs + kHeads * kRowS;                        // [64][kRowS]
  uint16_t* ps = ks + kBlk * kRowS;                          // [16][kPS]
  float* red = reinterpret_cast<float*>(ps + kHeads * kPS);  // [2][4][16]
  int* kvalid = reinterpret_cast<int*>(red + 2 * 4 * kHeads);
  const int r = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int p = a.pos[r];
  const Window win = win_at(a.win, r);
  const Compressed ckv = ckv_at(a.ckv, r);
  const int whi = a.wb.hi ? a.wb.hi[r] : p;
  const int wlo = max(0, a.wb.lo ? a.wb.lo[r] : whi - (kWindow - 1));
  if (!threadIdx.x) live_mask = (whi - wlo >= kBlk) ? 3u : 1u;
  __syncthreads();
  for (int i = threadIdx.x; i < a.kmax; i += 128) {
    const bool valid = a.topk[(size_t)r * a.kmax + i] >= 0;
    if (__any_sync(0xffffffffu, valid) && !lane) atomicOr(&live_mask, 4u << (i / kBlk));
  }
  __syncthreads();
  const unsigned live = live_mask;
  // mega19a: pre-Q first-live KV prefetch in attn_kernel_wide
  if (a.kv_pf == 1 && a.topk) {
    const unsigned c_live = live >> a.nwin;
    if (c_live) prefetch_ckv_block_l2(ckv, a.topk + (size_t)r * a.kmax, __ffs(c_live) - 1, warp, lane);
  }
  const float2* tb = a.table + (size_t)p * 32;
  const uint16_t* qrow = a.q + (size_t)r * kHeads * kHead;
#pragma unroll
  for (int it = 0; it < kHeads * kHead / 8 / 128; ++it) {
    const int i = threadIdx.x + 128 * it;
    const int h = i >> 6, c = (i & 63) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qrow + h * kHead + c);
    if (c >= kHead - kRope) {
      uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x0 = __uint_as_float(w[j] << 16), x1 = __uint_as_float(w[j] & 0xffff0000u);
        const float2 cs = tb[((c - (kHead - kRope)) >> 1) + j];
        rope_pair(x0, x1, cs.x, cs.y, false);
        w[j] = pack_bf16(x0, x1);
      }
      v = make_uint4(w[0], w[1], w[2], w[3]);
    }
    *reinterpret_cast<uint4*>(qs + h * kRowS + c) = v;
  }
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float o[16][4], first[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  for (int blk = 0; blk < a.nblocks; ++blk) {
    if (!(live & (1u << blk))) continue;
    // Each 64-key PV uses its own block-local max before BF16 rounding (0-ULP vs 10-split).
    m0 = m1 = -1e30f;
    l0 = l1 = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    if (blk < a.nwin && wlo + blk * kBlk > whi) continue;
    __syncthreads();
    int my_kp = -1;
    if (lane < 16) {
      const int key = warp * 16 + lane;
      if (blk < a.nwin) {
        const int kp = wlo + blk * kBlk + key;
        my_kp = kp <= whi ? tree_remap_win(a.tree, r, kp) : -1;
      } else {
        const int jp = a.topk[(size_t)r * a.kmax + (blk - a.nwin) * kBlk + key];
        my_kp = jp >= 0 ? tree_remap_ckv(a.tree, a.tree_ratio, r, jp) : -1;
      }
      kvalid[key] = my_kp >= 0;
    }
    if (blk >= a.nwin && __syncthreads_count(lane < 16 && my_kp >= 0) == 0) continue;
    if (blk < a.nwin) {
      uint4 c[16];
      uint32_t e[16];
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const int kp = __shfl_sync(0xffffffffu, my_kp, kk), slot = (kp - win.base) & win.mask;
        c[kk] = kp >= 0 ? *reinterpret_cast<const uint4*>(win.kv + (size_t)slot * kHead + lane * 16)
                        : make_uint4(0, 0, 0, 0);
        e[kk] = kp >= 0 ? win.sc[slot * 16 + lane / 2] : 127u;
      }
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const float s = ue8m0_to_f(e[kk]);
        const uint32_t cw[4] = {c[kk].x, c[kk].y, c[kk].z, c[kk].w};
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t b = cw[j >> 1] >> (16 * (j & 1));
          w[j] = pack_bf16(__fmul_rn(e4m3_to_f(b & 0xff), s), __fmul_rn(e4m3_to_f((b >> 8) & 0xff), s));
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + kk) * kRowS + lane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    } else {
      uint2 c[16];
      uint32_t e[16];
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const int kp = __shfl_sync(0xffffffffu, my_kp, kk);
        c[kk] = kp >= 0 ? ld_u2_opt(reinterpret_cast<const uint2*>(ckv.kv + (size_t)kp * (kHead / 2) + lane * 8), EvictFirst)
                        : make_uint2(0, 0);
        e[kk] = kp >= 0 ? ld_u8_opt(ckv.sc + (size_t)kp * 32 + lane, EvictFirst) : 0u;
      }
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const uint32_t cw[2] = {c[kk].x, c[kk].y};
        uint32_t w[8];
        if constexpr (E2M1Hw) {
          const uint32_t hs = e4m3x2_h2_sa(e[kk] | (e[kk] << 8));
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t b = cw[j >> 2] >> (8 * (j & 3));
            w[j] = e2m1x2_dequant_bf16x2(b, hs);
          }
        } else {
          const float s = e4m3_to_f(e[kk]);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t b = cw[j >> 2] >> (8 * (j & 3));
            w[j] = pack_bf16(__fmul_rn(e2m1_lut[b & 15], s), __fmul_rn(e2m1_lut[(b >> 4) & 15], s));
          }
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + kk) * kRowS + lane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
    __syncthreads();
    // mega19a: next-live k+1 KV prefetch in attn_kernel_wide
    if (a.kv_pf && a.topk && blk + 1 < 32) {
      const unsigned rem = live >> (blk + 1);
      if (rem) {
        const int nblk = blk + 1 + (__ffs(rem) - 1);
        if (nblk >= a.nwin && nblk < a.nblocks)
          prefetch_ckv_block_l2(ckv, a.topk + (size_t)r * a.kmax, nblk - a.nwin, warp, lane);
      }
    }
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 8
    for (int kk = 0; kk < kHead / 16; ++kk) {
      uint32_t af[4], bf[4];
      ldsm_x4(af, qs + (lane & 15) * kRowS + kk * 16 + (lane >> 4) * 8);
      ldsm_x4(bf, ks + (warp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kRowS + kk * 16 + ((lane >> 3) & 1) * 8);
      mma_bf16(s[0], af, bf[0], bf[1]);
      mma_bf16(s[1], af, bf[2], bf[3]);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int key = warp * 16 + nt * 8 + 2 * t + (j & 1);
        s[nt][j] = kvalid[key] ? __fmul_rn(s[nt][j], a.scale) : -INFINITY;
        if (j < 2) mx0 = fmaxf(mx0, s[nt][j]);
        else mx1 = fmaxf(mx1, s[nt][j]);
      }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
    }
    if (t == 0) {
      red[warp * kHeads + g] = mx0;
      red[warp * kHeads + g + 8] = mx1;
    }
    __syncthreads();
    float mn0 = m0, mn1 = m1;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      mn0 = fmaxf(mn0, red[w * kHeads + g]);
      mn1 = fmaxf(mn1, red[w * kHeads + g + 8]);
    }
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float p0 = expf(__fsub_rn(s[nt][0], mn0)), p1 = expf(__fsub_rn(s[nt][1], mn0));
      const float p2 = expf(__fsub_rn(s[nt][2], mn1)), p3 = expf(__fsub_rn(s[nt][3], mn1));
      sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
      sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
      const int col = warp * 16 + nt * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_bf16(p0, p1);
      *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_bf16(p2, p3);
    }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, o2));
      sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, o2));
    }
    if (t == 0) {
      red[4 * kHeads + warp * kHeads + g] = sum0;
      red[4 * kHeads + warp * kHeads + g + 8] = sum1;
    }
    __syncthreads();
    const float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
    float bs0 = 0.f, bs1 = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      bs0 = __fadd_rn(bs0, red[4 * kHeads + w * kHeads + g]);
      bs1 = __fadd_rn(bs1, red[4 * kHeads + w * kHeads + g + 8]);
    }
    l0 = __fadd_rn(__fmul_rn(l0, al0), bs0);
    l1 = __fadd_rn(__fmul_rn(l1, al1), bs1);
    m0 = mn0;
    m1 = mn1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[i][0] = __fmul_rn(o[i][0], al0);
      o[i][1] = __fmul_rn(o[i][1], al0);
      o[i][2] = __fmul_rn(o[i][2], al1);
      o[i][3] = __fmul_rn(o[i][3], al1);
    }
#pragma unroll
    for (int kk = 0; kk < kBlk / 16; ++kk) {
      uint32_t af[4];
      ldsm_x4(af, ps + (lane & 15) * kPS + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, ks + (kk * 16 + (lane & 15)) * kRowS + warp * 128 + np * 16 + (lane >> 4) * 8);
        mma_bf16(o[2 * np], af, bf[0], bf[1]);
        mma_bf16(o[2 * np + 1], af, bf[2], bf[3]);
      }
    }
    if (!warp && !t) {
      ml[blk][g] = make_float2(m0, l0);
      ml[blk][g + 8] = make_float2(m1, l1);
    }
    if (!(live >> (blk + 1))) break;  // keep last live PV in registers
    if (!blk) {
#pragma unroll
      for (int i = 0; i < 16; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) first[i][j] = o[i][j];
      continue;
    }
    float* dst = a.po + ((size_t)r * a.nblocks + blk) * kHeads * kHead;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d = warp * 128 + i * 8 + 2 * t;
      *reinterpret_cast<float2*>(dst + g * kHead + d) = make_float2(o[i][0], o[i][1]);
      *reinterpret_cast<float2*>(dst + (g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
    }
  }
  if (live != 1u) {
    __syncthreads();
    const int last = 31 - __clz(live);
    if (threadIdx.x < kHeads) {
      const int h = threadIdx.x;
      float m = -1e30f, l = 0.f;
      for (unsigned b = live; b; b &= b - 1) m = fmaxf(m, ml[__ffs(b) - 1][h].x);
      for (unsigned b = live; b; b &= b - 1) {
        float2& v = ml[__ffs(b) - 1][h];
        v.x = expf(__fsub_rn(v.x, m));
        l = __fadd_rn(l, __fmul_rn(v.y, v.x));
      }
      red[h] = m;
      red[kHeads + h] = l;
    }
    __syncthreads();
    m0 = red[g], m1 = red[g + 8], l0 = red[kHeads + g], l1 = red[kHeads + g + 8];
    const float f0 = ml[0][g].x, f1 = ml[0][g + 8].x;
#pragma unroll
    for (int i = 0; i < 16; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) first[i][j] = __fmul_rn(first[i][j], j < 2 ? f0 : f1);
    for (unsigned b = live ^ 1u ^ (1u << last); b; b &= b - 1) {
      const int j = __ffs(b) - 1;
      const float* src = a.po + (((size_t)r * a.nblocks + j) * kHeads + g) * kHead + warp * 128 + 2 * t;
      const float xscale = ml[j][g].x, yscale = ml[j][g + 8].x;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float2 x = *reinterpret_cast<const float2*>(src + i * 8);
        const float2 y = *reinterpret_cast<const float2*>(src + i * 8 + 8 * kHead);
        first[i][0] = __fadd_rn(first[i][0], __fmul_rn(x.x, xscale));
        first[i][1] = __fadd_rn(first[i][1], __fmul_rn(x.y, xscale));
        first[i][2] = __fadd_rn(first[i][2], __fmul_rn(y.x, yscale));
        first[i][3] = __fadd_rn(first[i][3], __fmul_rn(y.y, yscale));
      }
    }
    const float z0 = ml[last][g].x, z1 = ml[last][g + 8].x;
#pragma unroll
    for (int i = 0; i < 16; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) o[i][j] = __fadd_rn(first[i][j], __fmul_rn(o[i][j], j < 2 ? z0 : z1));
  }
  // mega19a: post-KV PDL in attn_kernel_wide
  if (a.pdl_post) pdl_trigger();
  const float d0 = __fadd_rn(l0, expf(__fsub_rn(a.sink[g], m0)));
  const float d1 = __fadd_rn(l1, expf(__fsub_rn(a.sink[g + 8], m1)));
  uint16_t* orow = a.out ? a.out + (size_t)r * kHeads * kHead : nullptr;
  if (a.out_q) {
    uint8_t* qrow = a.out_q + (size_t)r * kHeads * kHead;
    uint8_t* srow = a.out_s + (size_t)r * kHeads * (kHead / 32);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t p0[4], p1[4];
      float v0[8], v1[8];
      float amax0 = 0.f, amax1 = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int i = b * 4 + k;
        const int d = warp * 128 + i * 8 + 2 * t;
        p0[k] = finish_pair(__fdiv_rn(o[i][0], d0), __fdiv_rn(o[i][1], d0), d, tb);
        p1[k] = finish_pair(__fdiv_rn(o[i][2], d1), __fdiv_rn(o[i][3], d1), d, tb);
        if (orow) {
          *reinterpret_cast<uint32_t*>(orow + g * kHead + d) = p0[k];
          *reinterpret_cast<uint32_t*>(orow + (g + 8) * kHead + d) = p1[k];
        }
        v0[2 * k] = bf2f((uint16_t)(p0[k] & 0xFFFFu));
        v0[2 * k + 1] = bf2f((uint16_t)(p0[k] >> 16));
        v1[2 * k] = bf2f((uint16_t)(p1[k] & 0xFFFFu));
        v1[2 * k + 1] = bf2f((uint16_t)(p1[k] >> 16));
        amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * k]), fabsf(v0[2 * k + 1])));
        amax1 = fmaxf(amax1, fmaxf(fabsf(v1[2 * k]), fabsf(v1[2 * k + 1])));
      }
      amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
      amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
      amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
      amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
      const float s0 = fp8_block_scale(amax0), s1 = fp8_block_scale(amax1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int d = warp * 128 + (b * 4 + k) * 8 + 2 * t;
        const uint16_t q0 = (uint16_t)fp8_code(v0[2 * k], s0) | ((uint16_t)fp8_code(v0[2 * k + 1], s0) << 8);
        const uint16_t q1 = (uint16_t)fp8_code(v1[2 * k], s1) | ((uint16_t)fp8_code(v1[2 * k + 1], s1) << 8);
        *reinterpret_cast<uint16_t*>(qrow + g * kHead + d) = q0;
        *reinterpret_cast<uint16_t*>(qrow + (g + 8) * kHead + d) = q1;
      }
      if (t == 0 && a.out_s) {
        srow[g * (kHead / 32) + warp * 4 + b] = f_to_ue8m0(s0);
        srow[(g + 8) * (kHead / 32) + warp * 4 + b] = f_to_ue8m0(s1);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d = warp * 128 + i * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(orow + g * kHead + d) =
          finish_pair(__fdiv_rn(o[i][0], d0), __fdiv_rn(o[i][1], d0), d, tb);
      *reinterpret_cast<uint32_t*>(orow + (g + 8) * kHead + d) =
          finish_pair(__fdiv_rn(o[i][2], d1), __fdiv_rn(o[i][3], d1), d, tb);
    }
  }
}

// ===================================================================================================
// WAVE36B_SPARSE_ATTN_HPC: 2-CTA/SM Head-Split Kernel (Hc in {4, 8}) for:
//   1. Low-M Head-Split (DSGB10_ATTN_HPC=1, M <= 12): 4 CTAs/row-split (Hc=4, ~38 KiB SMEM) or
//      2 CTAs/row-split (Hc=8, ~43 KiB SMEM), 0-ULP identical to split-K attn_kernel + combine!
//   2. Single-CTA Serial-Split (DSGB10_ATTN_SERIAL_SPLIT=1, M = 16..64): splits=1 serial loop across
//      all KV blocks with Hc=4 (M=16..24, 64..96 CTAs) or Hc=8 (M=25..64, 50..128 CTAs), computing
//      Q-RoPE ONCE and eliminating po/pml DRAM traffic + attn_combine_kernel launch completely!
// Full resident qs[Hc][520] + 2-half ks[64][264] (Half 1 PV resident -> zero reload; Half 0 reloaded
// from L1/L2) + ldsm_x2 + mma_bf16_h8 -> only 32 FP32 acc regs (o[16][2]), STACK=0, LOCAL=0!
// Full support for sparse_attn_tree (a.tree), DSGB10_ATTN_ELIDE=127, E2M1X8, EVICT_FIRST, PDL, FP8 out.
// ===================================================================================================
template <int Hc, bool SkipEmpty, bool E2M1Hw = false, bool EvictFirst = false>
__global__ void __launch_bounds__(128, 2) attn_kernel_hpc(AttnArgs a) {
  static_assert(Hc == 4 || Hc == 8, "attn_kernel_hpc requires Hc in {4, 8}");
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ float e2m1_lut[16];
  if (!a.pdl_post) pdl_trigger();
  if constexpr (!E2M1Hw) {
    if (threadIdx.x < 16) e2m1_lut[threadIdx.x] = e2m1_to_f(threadIdx.x);
  }
  pdl_wait();
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);    // [Hc][kRowS]
  uint16_t* ks = qs + Hc * kRowS;                          // [64][kHalfS]
  uint16_t* ps = ks + kBlk * kHalfS;                       // [Hc][kPS]
  float* red = reinterpret_cast<float*>(ps + Hc * kPS);    // [2][4][Hc]
  int* kvalid = reinterpret_cast<int*>(red + 2 * 4 * Hc);  // [64]
  const int r = blockIdx.y, split = blockIdx.x, h_base = (int)blockIdx.z * Hc;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const bool g_valid = (Hc == 8) || (g < Hc);
  const int p = a.pos[r];
  if ((a.elide & 4) && a.splits > 1 && a.per_split == 1 && !a.wb.lo && !a.wb.hi &&
      empty_target_split(split, p, a.ratio, (a.elide & 16) != 0)) {
    if (a.pdl_post) pdl_trigger();
    const size_t base = ((size_t)r * a.splits + split) * kHeads + h_base;
    if constexpr (!SkipEmpty) {
      if ((a.elide & 8) == 0 && g_valid) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int d = warp * 128 + i * 8 + 2 * t;
          *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(0.f, 0.f);
        }
      }
    }
    if (threadIdx.x < Hc) {
      *reinterpret_cast<float2*>(a.pml + (base + threadIdx.x) * 2) = make_float2(-1e30f, 0.f);
    }
    return;
  }
  const int whi = a.wb.hi ? a.wb.hi[r] : p;
  const int wlo = max(0, a.wb.lo ? a.wb.lo[r] : whi - (kWindow - 1));
  const int b0 = split * a.per_split, b1 = min(a.nblocks, b0 + a.per_split);
  // Hoisted empty-split early-exit BEFORE Q load + RoPE:
  if (a.splits > 1) {
    const bool has_win = (b0 < a.nwin) && (wlo + b0 * kBlk <= whi);
    if (!has_win) {
      int any_ckv = 0;
      if (b1 > a.nwin && a.topk) {
        const int c0 = (max(b0, a.nwin) - a.nwin) * kBlk;
        const int c1 = (b1 - a.nwin) * kBlk;
        const int* rtopk = a.topk + (size_t)r * a.kmax;
        for (int idx = c0 + threadIdx.x; idx < c1; idx += 128) {
          if (rtopk[idx] >= 0) any_ckv = 1;
        }
      }
      if (__syncthreads_count(any_ckv) == 0) {
        if (a.pdl_post) pdl_trigger();
        const size_t base = ((size_t)r * a.splits + split) * kHeads + h_base;
        if constexpr (!SkipEmpty) {
          if (g_valid) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int d = warp * 128 + i * 8 + 2 * t;
              *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(0.f, 0.f);
            }
          }
        }
        if (threadIdx.x < Hc) {
          *reinterpret_cast<float2*>(a.pml + (base + threadIdx.x) * 2) = make_float2(-1e30f, 0.f);
        }
        return;
      }
    }
  }
  const Window win = win_at(a.win, r);
  const Compressed ckv = ckv_at(a.ckv, r);
  if (a.kv_pf == 1 && b0 >= a.nwin && b0 < b1 && a.topk)
    prefetch_ckv_block_l2(ckv, a.topk + (size_t)r * a.kmax, b0 - a.nwin, warp, lane);
  const float2* tb = a.table + (size_t)p * 32;
  const uint16_t* qrow = a.q + ((size_t)r * kHeads + h_base) * kHead;
#pragma unroll
  for (int it = 0; it < Hc * kHead / 8 / 128; ++it) {
    const int i = threadIdx.x + 128 * it;
    const int h = i >> 6, c = (i & 63) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qrow + h * kHead + c);
    if (c >= kHead - kRope) {
      uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x0 = __uint_as_float(w[j] << 16), x1 = __uint_as_float(w[j] & 0xffff0000u);
        const float2 cs = tb[((c - (kHead - kRope)) >> 1) + j];
        rope_pair(x0, x1, cs.x, cs.y, false);
        w[j] = pack_bf16(x0, x1);
      }
      v = make_uint4(w[0], w[1], w[2], w[3]);
    }
    *reinterpret_cast<uint4*>(qs + h * kRowS + c) = v;
  }

  auto dequant_ks_256 = [&](int blk, int my_kp, int half, bool evict) {
    const int d_base = half * kHalf;
    if (blk < a.nwin) {
#pragma unroll
      for (int grp = 0; grp < 16; grp += 4) {
        uint2 c[4];
        uint32_t e[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kp = __shfl_sync(0xffffffffu, my_kp, grp + j);
          const int slot = (kp - win.base) & win.mask;
          c[j] = kp >= 0 ? *reinterpret_cast<const uint2*>(win.kv + (size_t)slot * kHead + d_base + lane * 8)
                         : make_uint2(0, 0);
          e[j] = kp >= 0 ? win.sc[slot * 16 + half * 8 + (lane >> 2)] : 127u;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float s = ue8m0_to_f(e[j]);
          const uint32_t cw[2] = {c[j].x, c[j].y};
          uint32_t w[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const uint32_t b = cw[k >> 1] >> (16 * (k & 1));
            w[k] = pack_bf16(__fmul_rn(e4m3_to_f(b & 0xff), s), __fmul_rn(e4m3_to_f((b >> 8) & 0xff), s));
          }
          *reinterpret_cast<uint4*>(ks + (warp * 16 + grp + j) * kHalfS + lane * 8) =
              make_uint4(w[0], w[1], w[2], w[3]);
        }
      }
    } else {
      const bool cs = EvictFirst && evict;
#pragma unroll
      for (int grp = 0; grp < 16; grp += 4) {
        uint32_t c[4];
        uint32_t e[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kp = __shfl_sync(0xffffffffu, my_kp, grp + j);
          c[j] = kp >= 0
                     ? ld_u32_opt(reinterpret_cast<const uint32_t*>(ckv.kv + (size_t)kp * (kHead / 2) + half * 128 + lane * 4), cs)
                     : 0u;
          e[j] = kp >= 0 ? ld_u8_opt(ckv.sc + (size_t)kp * 32 + half * 16 + (lane >> 1), cs) : 0u;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t w[4];
          if constexpr (E2M1Hw) {
            const uint32_t hs = e4m3x2_h2_sa(e[j] | (e[j] << 8));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const uint32_t b = c[j] >> (8 * k);
              w[k] = e2m1x2_dequant_bf16x2(b, hs);
            }
          } else {
            const float s = e4m3_to_f(e[j]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const uint32_t b = c[j] >> (8 * k);
              w[k] = pack_bf16(__fmul_rn(e2m1_lut[b & 15], s), __fmul_rn(e2m1_lut[(b >> 4) & 15], s));
            }
          }
          *reinterpret_cast<uint4*>(ks + (warp * 16 + grp + j) * kHalfS + lane * 8) =
              make_uint4(w[0], w[1], w[2], w[3]);
        }
      }
    }
  };

  const int q_ld_row = (Hc == 4) ? (lane & 3) : (lane & 7);
  const int q_ld_c1 = (lane >> 3) & 1;
  float m0 = -1e30f, l0 = 0.f;
  // Warp-interleaved 64-dim ownership per 256-dim half: o[half * 8 + i] -> d = half * 256 + warp * 64 + i * 8 + 2 * t
  float o[16][2];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = 0.f;

  for (int blk = b0; blk < b1; ++blk) {
    if (blk < a.nwin && wlo + blk * kBlk > whi) continue;
    if ((a.elide & 4) && a.splits == 1 && a.nwin == 2 && !a.wb.lo && !a.wb.hi && blk >= a.nwin &&
        empty_target_split(blk, p, a.ratio, false))
      break;
    __syncthreads();
    int my_kp = -1;
    if (lane < 16) {
      const int key = warp * 16 + lane;
      if (blk < a.nwin) {
        const int kp = wlo + blk * kBlk + key;
        my_kp = kp <= whi ? tree_remap_win(a.tree, r, kp) : -1;
      } else {
        const int jp = a.topk[(size_t)r * a.kmax + (blk - a.nwin) * kBlk + key];
        my_kp = jp >= 0 ? tree_remap_ckv(a.tree, a.tree_ratio, r, jp) : -1;
      }
      kvalid[key] = my_kp >= 0;
    }
    if (blk >= a.nwin && __syncthreads_count(lane < 16 && my_kp >= 0) == 0) continue;
    if (a.kv_pf && blk + 1 < b1 && blk + 1 >= a.nwin && a.topk)
      prefetch_ckv_block_l2(ckv, a.topk + (size_t)r * a.kmax, blk + 1 - a.nwin, warp, lane);

    // 2-half QK in exact kk = 0..31 order -> 0-ULP identical S
    float s[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (half > 0) __syncthreads();
      dequant_ks_256(blk, my_kp, half, half == 1);
      __syncthreads();
      const int d_base = half * kHalf;
#pragma unroll 8
      for (int kk = 0; kk < kHalf / 16; ++kk) {
        uint32_t a0, a2, bf[4];
        ldsm_x2(a0, a2, qs + q_ld_row * kRowS + d_base + kk * 16 + q_ld_c1 * 8);
        ldsm_x4(bf, ks + (warp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kHalfS + kk * 16 + ((lane >> 3) & 1) * 8);
        mma_bf16_h8(s[0][0], s[0][1], a0, a2, bf[0], bf[1]);
        mma_bf16_h8(s[1][0], s[1][1], a0, a2, bf[2], bf[3]);
      }
    }

    // Exact kBlk=64 softmax
    float mx0 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int key = warp * 16 + nt * 8 + 2 * t + j;
        s[nt][j] = kvalid[key] ? __fmul_rn(s[nt][j], a.scale) : -INFINITY;
        mx0 = fmaxf(mx0, s[nt][j]);
      }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
    if (t == 0 && g_valid) red[warp * Hc + g] = mx0;
    __syncthreads();
    float mn0 = m0;
    if (g_valid) {
#pragma unroll
      for (int w = 0; w < 4; ++w) mn0 = fmaxf(mn0, red[w * Hc + g]);
    }
    float sum0 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float p0 = expf(__fsub_rn(s[nt][0], mn0)), p1 = expf(__fsub_rn(s[nt][1], mn0));
      sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
      if (g_valid) {
        const int col = warp * 16 + nt * 8 + 2 * t;
        *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_bf16(p0, p1);
      }
    }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, o2));
    if (t == 0 && g_valid) red[4 * Hc + warp * Hc + g] = sum0;
    __syncthreads();
    const float al0 = expf(__fsub_rn(m0, mn0));
    float bs0 = 0.f;
    if (g_valid) {
#pragma unroll
      for (int w = 0; w < 4; ++w) bs0 = __fadd_rn(bs0, red[4 * Hc + w * Hc + g]);
    }
    l0 = __fadd_rn(__fmul_rn(l0, al0), bs0);
    m0 = mn0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[i][0] = __fmul_rn(o[i][0], al0);
      o[i][1] = __fmul_rn(o[i][1], al0);
    }

    // 2-half PV: Half 1 (d=256..511) is ALREADY in ks (zero reload!), then Half 0 (d=0..255) from L1/L2
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const int half = 1 - hi;
      if (hi > 0) {
        __syncthreads();
        dequant_ks_256(blk, my_kp, 0, true);
        __syncthreads();
      }
#pragma unroll
      for (int kk = 0; kk < kBlk / 16; ++kk) {
        uint32_t a0, a2;
        ldsm_x2(a0, a2, ps + q_ld_row * kPS + kk * 16 + q_ld_c1 * 8);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf[4];
          ldsm_x4_t(bf, ks + (kk * 16 + (lane & 15)) * kHalfS + warp * 64 + np * 16 + (lane >> 4) * 8);
          mma_bf16_h8(o[half * 8 + 2 * np][0], o[half * 8 + 2 * np][1], a0, a2, bf[0], bf[1]);
          mma_bf16_h8(o[half * 8 + 2 * np + 1][0], o[half * 8 + 2 * np + 1][1], a0, a2, bf[2], bf[3]);
        }
      }
    }
  }
  if (a.pdl_post) pdl_trigger();
  if (a.splits == 1) {
    const int hg = h_base + g;
    const float sk = g_valid ? a.sink[hg] : 0.f;
    const float d0 = __fadd_rn(l0, expf(__fsub_rn(sk, m0)));
    uint16_t* orow = (a.out && g_valid) ? a.out + ((size_t)r * kHeads + hg) * kHead : nullptr;
    if (a.out_q) {
      uint8_t* qrow = g_valid ? a.out_q + ((size_t)r * kHeads + hg) * kHead : nullptr;
      uint8_t* srow = (a.out_s && g_valid) ? a.out_s + ((size_t)r * kHeads + hg) * (kHead / 32) : nullptr;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          uint32_t p0[4];
          float v0[8];
          float amax0 = 0.f;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int i = half * 8 + b * 4 + k;
            const int d = half * kHalf + warp * 64 + (b * 4 + k) * 8 + 2 * t;
            p0[k] = finish_pair(__fdiv_rn(o[i][0], d0), __fdiv_rn(o[i][1], d0), d, tb);
            if (orow) *reinterpret_cast<uint32_t*>(orow + d) = p0[k];
            v0[2 * k] = bf2f((uint16_t)(p0[k] & 0xFFFFu));
            v0[2 * k + 1] = bf2f((uint16_t)(p0[k] >> 16));
            amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * k]), fabsf(v0[2 * k + 1])));
          }
          amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
          amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
          const float s0 = fp8_block_scale(amax0);
          if (qrow) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int d = half * kHalf + warp * 64 + (b * 4 + k) * 8 + 2 * t;
              const uint16_t q0 = (uint16_t)fp8_code(v0[2 * k], s0) | ((uint16_t)fp8_code(v0[2 * k + 1], s0) << 8);
              *reinterpret_cast<uint16_t*>(qrow + d) = q0;
            }
          }
          if (t == 0 && srow) srow[half * 8 + warp * 2 + b] = f_to_ue8m0(s0);
        }
      }
    } else if (orow) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int d = half * kHalf + warp * 64 + i * 8 + 2 * t;
          *reinterpret_cast<uint32_t*>(orow + d) =
              finish_pair(__fdiv_rn(o[half * 8 + i][0], d0), __fdiv_rn(o[half * 8 + i][1], d0), d, tb);
        }
      }
    }
  } else {
    const size_t base = ((size_t)r * a.splits + split) * kHeads + h_base;
    if (g_valid) {
      if (!SkipEmpty || l0 != 0.f) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int d = half * kHalf + warp * 64 + i * 8 + 2 * t;
            *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) =
                make_float2(o[half * 8 + i][0], o[half * 8 + i][1]);
          }
        }
      }
      if (warp == 0 && t == 0) {
        *reinterpret_cast<float2*>(a.pml + (base + g) * 2) = make_float2(m0, l0);
      }
    }
  }
}

int g_w36b_hpc_override = -1;
int g_w36b_serial_split_override = -1;

template <bool E2, bool EV>
void reg_attn_combo() {
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel<false, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel<true, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel_hoist<false, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel_hoist<true, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel_2cta_d256<false, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem2Cta256));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel_2cta_d256<true, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem2Cta256));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel_2cta_d128<false, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem2Cta128));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel_2cta_d128<true, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem2Cta128));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel_wide<E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel_hpc<4, false, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmemHpc<4>));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel_hpc<4, true, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmemHpc<4>));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel_hpc<8, false, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmemHpc<8>));
  CUDA_CHECK(cudaFuncSetAttribute(attn_kernel_hpc<8, true, E2, EV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmemHpc<8>));
}

template <bool Skip, bool E2, bool EV>
void launch_attn_main(bool use_2cta, bool use_2cta_d256, bool hoist_empty, int hpc_heads, const AttnArgs& a, int rows,
                      cudaStream_t s, bool pdl) {
  if (hpc_heads == 4) {
    launch(attn_kernel_hpc<4, Skip, E2, EV>, dim3(a.splits, rows, kHeads / 4), dim3(128), kAttnSmemHpc<4>, s, pdl, a);
  } else if (hpc_heads == 8) {
    launch(attn_kernel_hpc<8, Skip, E2, EV>, dim3(a.splits, rows, kHeads / 8), dim3(128), kAttnSmemHpc<8>, s, pdl, a);
  } else if (use_2cta) {
    if (use_2cta_d256)
      launch(attn_kernel_2cta_d256<Skip, E2, EV>, dim3(a.splits, rows), dim3(128), kAttnSmem2Cta256, s, pdl, a);
    else
      launch(attn_kernel_2cta_d128<Skip, E2, EV>, dim3(a.splits, rows), dim3(128), kAttnSmem2Cta128, s, pdl, a);
  } else if (hoist_empty) {
    launch(attn_kernel_hoist<Skip, E2, EV>, dim3(a.splits, rows), dim3(128), kAttnSmem, s, pdl, a);
  } else {
    launch(attn_kernel<Skip, E2, EV>, dim3(a.splits, rows), dim3(128), kAttnSmem, s, pdl, a);
  }
}

template <bool Skip>
void launch_attn_main_opt(bool e2m1x8, bool evict_first, bool use_2cta, bool use_2cta_d256, bool hoist_empty,
                          int hpc_heads, const AttnArgs& a, int rows, cudaStream_t s, bool pdl) {
  if (e2m1x8 && evict_first)
    launch_attn_main<Skip, true, true>(use_2cta, use_2cta_d256, hoist_empty, hpc_heads, a, rows, s, pdl);
  else if (e2m1x8)
    launch_attn_main<Skip, true, false>(use_2cta, use_2cta_d256, hoist_empty, hpc_heads, a, rows, s, pdl);
  else if (evict_first)
    launch_attn_main<Skip, false, true>(use_2cta, use_2cta_d256, hoist_empty, hpc_heads, a, rows, s, pdl);
  else
    launch_attn_main<Skip, false, false>(use_2cta, use_2cta_d256, hoist_empty, hpc_heads, a, rows, s, pdl);
}

}  // namespace

static void sparse_attn_impl(const uint16_t* q_pre, const int* pos, WinBounds wb, int rows, const float2* table,
                             Window win, Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out,
                             int splits, AttnScratch scratch, const TreeDevMeta* tree, int tree_ratio, cudaStream_t s,
                             bool pdl, uint8_t* out_q, uint8_t* out_s, int ratio, int elide_flags) {
  static const bool attn_e2m1x8 = [] {
    const char* e = std::getenv("DSGB10_ATTN_E2M1X8");
    const bool v = e && std::atoi(e) != 0;
    if (v) std::fprintf(stderr, "attn: DSGB10_ATTN_E2M1X8=1 (hardware cvt.rn.f16x2.e2m1x2 + __hmul2 dequant, 0-ULP)\n");
    return v;
  }();
  static const bool attn_evict_first = [] {
    const char* e = std::getenv("DSGB10_ATTN_EVICT_FIRST");
    const bool v = e && std::atoi(e) != 0;
    if (v) std::fprintf(stderr, "attn: DSGB10_ATTN_EVICT_FIRST=1 (__ldcs streaming KV loads on ckv.kv/ckv.sc)\n");
    return v;
  }();
  static bool once = [] {
    reg_attn_combo<false, false>();
    reg_attn_combo<true, false>();
    reg_attn_combo<false, true>();
    reg_attn_combo<true, true>();
    return true;
  }();
  (void)once;
  if (kmax % kBlk) die("sparse_attn: kmax %d", kmax);
  check_slots(win, "sparse_attn");
  check_slots(ckv, "sparse_attn");
  AttnArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.wb = wb;
  a.nwin = wb.lo || wb.hi ? kWinBlocksMax : kWinBlocks;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.nblocks = a.nwin + kmax / kBlk;
  splits = std::max(1, std::min(splits, a.nblocks));
  a.out = out;
  a.out_q = out_q;
  a.out_s = out_s;
  a.po = scratch.o;
  a.pml = scratch.ml;
  a.tree = tree;
  a.tree_ratio = tree_ratio;
  static const int wide_split = getenv("DSGB10_ATTN_WIDE_SPLIT") ? atoi(getenv("DSGB10_ATTN_WIDE_SPLIT")) : 0;
  static const int wide_split_minr = [] {
    const char* e = getenv("DSGB10_ATTN_WIDE_SPLIT_MINR");
    const int v = (e && *e) ? atoi(e) : 17;
    return v < 17 ? 17 : v;
  }();
  static const int kv_pf_mode = [] {
    const char* e = getenv("DSGB10_KV_L2_PREFETCH");
    const int v = (e && *e) ? atoi(e) : 0;
    return (v == 1 || v == 2) ? v : 0;
  }();
  static const int pdl_attn_opt = getenv("DSGB10_PDL_ATTN_OPT") ? atoi(getenv("DSGB10_PDL_ATTN_OPT")) : 0;
  a.kv_pf = kv_pf_mode;
  a.pdl_post = (pdl && (pdl_attn_opt & 4) != 0) ? 1 : 0;
  a.ratio = ratio;
  if (wide_split == 1 && rows >= wide_split_minr && a.nwin == 2 && kmax <= 512 &&
      scratch.o && scratch.max_splits >= a.nblocks) {
    a.per_split = a.nblocks;
    a.splits = 1;
    a.elide = 0;
    if (attn_e2m1x8 && attn_evict_first)
      launch(attn_kernel_wide<true, true>, dim3(1, rows), dim3(128), kAttnSmem, s, pdl, a);
    else if (attn_e2m1x8)
      launch(attn_kernel_wide<true, false>, dim3(1, rows), dim3(128), kAttnSmem, s, pdl, a);
    else if (attn_evict_first)
      launch(attn_kernel_wide<false, true>, dim3(1, rows), dim3(128), kAttnSmem, s, pdl, a);
    else
      launch(attn_kernel_wide<false, false>, dim3(1, rows), dim3(128), kAttnSmem, s, pdl, a);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  static const int attn_hpc_env = [] {
    const char* e = std::getenv("DSGB10_ATTN_HPC");
    const int v = (e && *e) ? std::atoi(e) : 0;
    if (v != 0)
      std::fprintf(stderr, "attn: DSGB10_ATTN_HPC=%d (2-CTA/SM head-split Hc=4/8 for M<=12, 0-ULP)\n", v);
    return v;
  }();
  static const int attn_serial_env = [] {
    const char* e = std::getenv("DSGB10_ATTN_SERIAL_SPLIT");
    const int v = (e && *e) ? std::atoi(e) : 0;
    if (v != 0)
      std::fprintf(stderr,
                   "attn: DSGB10_ATTN_SERIAL_SPLIT=%d (single-CTA serial-split Hc=4/8 for M=16..64, 0-po/0-combine)\n",
                   v);
    return v;
  }();
  const int hpc_mode = (g_w36b_hpc_override >= 0) ? g_w36b_hpc_override : attn_hpc_env;
  const int serial_split_mode = (g_w36b_serial_split_override >= 0) ? g_w36b_serial_split_override : attn_serial_env;
  const bool use_serial_split = (serial_split_mode > 0 && rows >= 16 && rows <= 64 && wide_split != 1);
  if (use_serial_split) splits = 1;
  a.per_split = (a.nblocks + splits - 1) / splits;
  a.splits = (a.nblocks + a.per_split - 1) / a.per_split;
  a.elide = ((a.splits > 1 && a.per_split == 1) || (use_serial_split && a.nwin == 2)) && !wb.lo && !wb.hi && kmax <= 512
                ? (elide_flags & 28)
                : 0;
  if (a.splits > 1 && a.splits > scratch.max_splits) die("sparse_attn: %d splits, scratch for %d", a.splits, scratch.max_splits);
  static const bool d05_skip = !getenv("DSGB10_D05_SKIP_PO") || atoi(getenv("DSGB10_D05_SKIP_PO")) != 0;
  static const bool hoist_empty = getenv("DSGB10_ATTN_HOIST_EMPTY") && atoi(getenv("DSGB10_ATTN_HOIST_EMPTY")) != 0;
  static const bool combine_fast = getenv("DSGB10_ATTN_COMBINE_FAST") && atoi(getenv("DSGB10_ATTN_COMBINE_FAST")) != 0;
  static const int attn_2cta = getenv("DSGB10_ATTN_2CTA") ? atoi(getenv("DSGB10_ATTN_2CTA")) : 0;
  static const int attn_2cta_minr = [] {
    const char* e = getenv("DSGB10_ATTN_2CTA_MINR");
    const int v = (e && *e) ? atoi(e) : 0;
    return v > 0 ? v : 0;
  }();
  int hpc_heads = 0;
  if (use_serial_split) {
    hpc_heads = (serial_split_mode == 4) ? 4 : (serial_split_mode == 8) ? 8 : (rows <= 24 ? 4 : 8);
  } else if (hpc_mode > 0 && rows <= 12) {
    hpc_heads = (hpc_mode == 4) ? 4 : (hpc_mode == 8) ? 8 : (rows <= 4 ? 4 : 8);
  }
  const bool use_2cta = attn_2cta_minr > 0 ? (rows >= attn_2cta_minr) : (attn_2cta != 0);
  const bool use_2cta_d256 = (attn_2cta == 1 && attn_2cta_minr == 0 && a.per_split == 1 && a.splits > 1);
  const int comb_elide = (a.splits > 1 && a.per_split == 1 && (a.elide & 12) == 12) ? a.elide : 0;
  const bool hoist_rope = pdl && ((pdl_attn_opt & 1) != 0);
  if (d05_skip) {
    launch_attn_main_opt<true>(attn_e2m1x8, attn_evict_first, use_2cta, use_2cta_d256, hoist_empty, hpc_heads, a, rows,
                               s, pdl);
    CUDA_CHECK(cudaGetLastError());
    if (a.splits > 1) {
      if (combine_fast && a.splits <= 128) {
        if (hoist_rope)
          launch(attn_combine_kernel_fast<true, true>, dim3(rows, kHeads), dim3(kHead / 4), 0, s, pdl,
                 (const float*)scratch.o, (const float*)scratch.ml, sink, pos, table, a.splits, out, out_q, out_s,
                 ratio, comb_elide);
        else
          launch(attn_combine_kernel_fast<true, false>, dim3(rows, kHeads), dim3(kHead / 4), 0, s, pdl,
                 (const float*)scratch.o, (const float*)scratch.ml, sink, pos, table, a.splits, out, out_q, out_s,
                 ratio, comb_elide);
      } else {
        if (hoist_rope)
          launch(attn_combine_kernel<true, true>, dim3(rows, kHeads), dim3(kHead / 4), 0, s, pdl,
                 (const float*)scratch.o, (const float*)scratch.ml, sink, pos, table, a.splits, out, out_q, out_s,
                 ratio, comb_elide);
        else
          launch(attn_combine_kernel<true, false>, dim3(rows, kHeads), dim3(kHead / 4), 0, s, pdl,
                 (const float*)scratch.o, (const float*)scratch.ml, sink, pos, table, a.splits, out, out_q, out_s,
                 ratio, comb_elide);
      }
      CUDA_CHECK(cudaGetLastError());
    }
  } else {
    launch_attn_main_opt<false>(attn_e2m1x8, attn_evict_first, use_2cta, use_2cta_d256, hoist_empty, hpc_heads, a, rows,
                                s, pdl);
    CUDA_CHECK(cudaGetLastError());
    if (a.splits > 1) {
      if (combine_fast && a.splits <= 128) {
        if (hoist_rope)
          launch(attn_combine_kernel_fast<false, true>, dim3(rows, kHeads), dim3(kHead / 4), 0, s, pdl,
                 (const float*)scratch.o, (const float*)scratch.ml, sink, pos, table, a.splits, out, out_q, out_s,
                 ratio, comb_elide);
        else
          launch(attn_combine_kernel_fast<false, false>, dim3(rows, kHeads), dim3(kHead / 4), 0, s, pdl,
                 (const float*)scratch.o, (const float*)scratch.ml, sink, pos, table, a.splits, out, out_q, out_s,
                 ratio, comb_elide);
      } else {
        if (hoist_rope)
          launch(attn_combine_kernel<false, true>, dim3(rows, kHeads), dim3(kHead / 4), 0, s, pdl,
                 (const float*)scratch.o, (const float*)scratch.ml, sink, pos, table, a.splits, out, out_q, out_s,
                 ratio, comb_elide);
        else
          launch(attn_combine_kernel<false, false>, dim3(rows, kHeads), dim3(kHead / 4), 0, s, pdl,
                 (const float*)scratch.o, (const float*)scratch.ml, sink, pos, table, a.splits, out, out_q, out_s,
                 ratio, comb_elide);
      }
      CUDA_CHECK(cudaGetLastError());
    }
  }
}

void sparse_attn_elide(const uint16_t* q_pre, const int* pos, WinBounds wb, int rows, const float2* table, Window win,
                       Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out, int splits,
                       AttnScratch scratch, cudaStream_t s, bool pdl, uint8_t* out_q, uint8_t* out_s, int ratio,
                       int elide_flags) {
  sparse_attn_impl(q_pre, pos, wb, rows, table, win, ckv, topk, kmax, sink, out, splits, scratch, nullptr, 0, s, pdl,
                   out_q, out_s, ratio, elide_flags);
}

void sparse_attn(const uint16_t* q_pre, const int* pos, WinBounds wb, int rows, const float2* table, Window win,
                 Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out, int splits,
                 AttnScratch scratch, cudaStream_t s, bool pdl, uint8_t* out_q, uint8_t* out_s) {
  sparse_attn_impl(q_pre, pos, wb, rows, table, win, ckv, topk, kmax, sink, out, splits, scratch, nullptr, 0, s, pdl,
                   out_q, out_s, 0, 0);
}

void sparse_attn_tree(const uint16_t* q_pre, const int* pos, WinBounds wb, int rows, const float2* table, Window win,
                      Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out, int splits,
                      AttnScratch scratch, const TreeDevMeta* tree, int tree_ratio, cudaStream_t s, bool pdl,
                      uint8_t* out_q, uint8_t* out_s, int elide_flags) {
  sparse_attn_impl(q_pre, pos, wb, rows, table, win, ckv, topk, kmax, sink, out, splits, scratch, tree, tree_ratio, s,
                   pdl, out_q, out_s, tree_ratio, elide_flags);
}

void w36b_set_attn_flags(int hpc_mode, int serial_split) {
  g_w36b_hpc_override = hpc_mode;
  g_w36b_serial_split_override = serial_split;
}

}  // namespace attn
