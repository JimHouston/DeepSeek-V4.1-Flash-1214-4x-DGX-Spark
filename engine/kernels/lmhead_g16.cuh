#pragma once
// WAVE36B_LMHEAD_G16_CUH
// Two-plane 4-bit group-16 exact 0-ULP certified LM head (knapcio/ds41-fast codec & layout),
// adapted to exp-rd-mega36 (K=5120, V=32320/rank, L2 raw BF16 & BF16X coded exact rescore,
// R=1..64, chead wk=16 bit-exact 0-ULP accumulation order, HeadCtaPart fused reduction).
//
//   w = A1 + A2 + r2      A1: coarse 4-bit plane (93.08 MB/rank, 2,880 B/row)
//                         A2: residual 4-bit plane of w - A1 (93.08 MB/rank, 2,880 B/row)
//   Stage 1: |y_exact - x.A1|        <= B1 * ||x||_2  + exact top-8 BF16 seeds
//   Stage 2: |y_exact - x.A1 - x.A2| <= B2 * ||x||_2  on Stage-1 survivors
//   Stage 3: exact individual-row BF16/BF16X dot product (chead wk=16 order -> 0-ULP!)

#include "kernels/dsk.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define DSK_G16_HD __host__ __device__ __forceinline__
#else
#define DSK_G16_HD inline
#endif

namespace dsk {
namespace lmhead_g16 {

inline constexpr int kHidden = 5120;
inline constexpr int kGroup = 16;
inline constexpr int kGroups = kHidden / kGroup;         // 320 scales per row and plane
inline constexpr int kTileRows = 8;                      // columns of one mma.m16n8k16
inline constexpr int kSupers = kHidden / 256;            // 20 x 256-column super-steps
inline constexpr int kSuperBytes = 8 * 16 + 2 * 512;     // 1,152 B per super-step of an 8-row tile
inline constexpr int kTileBytes = kSupers * kSuperBytes; // 23,040 B per 8-row tile
inline constexpr int kRowBytes = kGroups + kHidden / 2;  // 2,880 B per row
inline constexpr int kBlocks = kHidden / 32;             // 160 x 32-column encoder blocks
inline constexpr int kMaxRows = 64;                      // supports R = 1..64 (C=1 solo + C=4/C=8 batch)
inline constexpr int kSeeds = 8;                         // exact BF16 seeds per row of X
inline constexpr int kScanWarps = 16;                    // 512 threads/CTA (128 regs/thread on sm_121a)
inline constexpr int kMaxSms = 128;
inline constexpr uint32_t kScaleBase = 0x2F80u;          // BF16 bits of 2^-32
static_assert(kTileBytes == kTileRows * kRowBytes, "g16 tile size");

// Layout-compatible with comm::ArgMax { float v; int i; }.
struct alignas(8) ArgMax {
  float v;
  int32_t i;
};
static_assert(sizeof(ArgMax) == 8, "ArgMax");

inline constexpr uint32_t kRowFlagGumbel = 1u << 0;
inline constexpr uint32_t kRowFlagFiniteOk = 1u << 1;

struct alignas(16) RowMeta {
  uint64_t gumbel_base;  // mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull)
  float invT;            // greedy ? 1.f : 1.f / T
  float nscale;          // xn * invT * 1.0001f
  float eps;             // greedy ? 1e-3f : fmaxf(2e-3f, 2e-3f * invT)
  int32_t draft_col;     // local vocab col [0, V) to force-keep for relax_ok, else -1
  uint32_t flags;        // kRowFlagGumbel | kRowFlagFiniteOk
  uint32_t pad0;
};
static_assert(sizeof(RowMeta) == 32 && sizeof(RowMeta) % 16 == 0, "RowMeta");

struct Planes {
  uint8_t* a1 = nullptr;   // [V / 8][kTileBytes]  (93.08 MB for V = 32320)
  uint8_t* a2 = nullptr;   // [V][kRowBytes]       (93.08 MB for V = 32320)
  float* b1 = nullptr;     // [V] exact Stage-1 per-row Cauchy-Schwarz + Higham bound
  float* b2 = nullptr;     // [V] exact Stage-2 per-row Cauchy-Schwarz + Higham bound
  int vocab_local = 0;     // V (must be a multiple of 16)
};

struct Scratch {
  float* y1 = nullptr;          // [kMaxRows][V] Stage-1 coarse logits (may alias cert.clog)
  float* ub1 = nullptr;         // [kMaxRows][V] Stage-1 upper bounds (reused as surv_logits in Stage 3)
  uint64_t* cand_u64 = nullptr; // [kMaxRows][sms * kScanWarps] per-warp best seed candidates
  int32_t* ids1 = nullptr;      // [V] Stage-1 surviving vocab row indices
  int32_t* ids2 = nullptr;      // [V] Stage-2 surviving vocab row indices
  uint64_t* masks1 = nullptr;   // [V] Stage-1 active-row bitmasks (uint32_t for R<=16, uint64_t for R>16)
  uint64_t* masks2 = nullptr;   // [V] Stage-2 active-row bitmasks
  int32_t* n_surv = nullptr;    // [4] device counters ([0]=n_surv1, [1]=n_surv2)
  RowMeta* meta = nullptr;      // [kMaxRows] per-row sampling & bound parameters
  int sms = 48;
};

// ---- host+device codec & exact bound helpers ---------------------------------------------------
DSK_G16_HD uint32_t f32_bits(float f) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}
DSK_G16_HD float bits_f32(uint32_t u) noexcept {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
DSK_G16_HD float d2f_ru(double x) noexcept {
#if defined(__CUDA_ARCH__)
  return __double2float_ru(x);
#else
  float f = static_cast<float>(x);
  if (static_cast<double>(f) < x) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) < 0x7F800000u) u = (u & 0x80000000u) ? (u - 1u) : (u + 1u);
    f = bits_f32(u);
  }
  return f;
#endif
}
DSK_G16_HD float f32_next_up(float x) noexcept {
  const uint32_t u = f32_bits(x);
  if ((u & 0x7FFFFFFFu) >= 0x7F800000u) return x;
  if (u == 0x80000000u || u == 0x00000000u) return bits_f32(0x00000001u);
  return bits_f32((u & 0x80000000u) ? (u - 1u) : (u + 1u));
}

DSK_G16_HD uint32_t prmt32(uint32_t a, uint32_t b, uint32_t sel) noexcept {
#if defined(__CUDA_ARCH__)
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
#else
  const uint64_t v = (static_cast<uint64_t>(b) << 32) | a;
  uint32_t d = 0u;
  for (int i = 0; i < 4; ++i)
    d |= static_cast<uint32_t>((v >> (8u * ((sel >> (4 * i)) & 7u))) & 0xFFu) << (8 * i);
  return d;
#endif
}

// 8-bit scale code c -> s = (8 + (c & 7)) * 2^((c >> 3) - 35), exact BF16 with <= 4 sig bits.
DSK_G16_HD uint32_t scale_bf16x2(uint32_t code) noexcept {
  return code * 0x00100010u + (kScaleBase * 0x00010001u);
}
DSK_G16_HD float scale_f32(uint32_t code) noexcept {
  return bits_f32(((code << 4) + kScaleBase) << 16);
}

// Levels {1, 3, 5, 7, 9, 11, 14, 18} (<= 4 sig bits -> level * s is bit-exact in BF16!).
DSK_G16_HD float level_f32(uint32_t idx) noexcept {
  return static_cast<float>((idx < 6u) ? (2u * idx + 1u) : (idx == 6u ? 14u : 18u));
}
DSK_G16_HD uint32_t nearest_level(float a) noexcept {
  return static_cast<uint32_t>(a > 2.0f) + static_cast<uint32_t>(a > 4.0f) +
         static_cast<uint32_t>(a > 6.0f) + static_cast<uint32_t>(a > 8.0f) +
         static_cast<uint32_t>(a > 10.0f) + static_cast<uint32_t>(a > 12.5f) +
         static_cast<uint32_t>(a > 16.0f);
}

DSK_G16_HD uint32_t pack_weight(int pair, int elem, uint32_t level, uint32_t negative) noexcept {
  return (level << (4 * (2 * pair + elem))) | (negative << (4 * pair + 3 + 16 * elem));
}

DSK_G16_HD void unpack_word(uint32_t w, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) noexcept {
  constexpr uint32_t lo0 = 0xE0A04080u, lo1 = 0x90603010u;
  constexpr uint32_t hi0 = 0x4040403Fu, hi1 = 0x41414141u;
  const uint32_t c = w & 0x77777777u, d = c >> 16;
  const uint32_t l0 = prmt32(lo0, lo1, c), h0 = prmt32(hi0, hi1, c);
  const uint32_t l1 = prmt32(lo0, lo1, d), h1 = prmt32(hi0, hi1, d);
  p0 = prmt32(l0, h0, 0x5140u) | ((w << 12) & 0x80008000u);
  p1 = prmt32(l0, h0, 0x7362u) | ((w << 8) & 0x80008000u);
  p2 = prmt32(l1, h1, 0x5140u) | ((w << 4) & 0x80008000u);
  p3 = prmt32(l1, h1, 0x7362u) | (w & 0x80008000u);
}

DSK_G16_HD int tile_scale_offset(int c, int s) noexcept { return s * kSuperBytes + c * 16; }
DSK_G16_HD int tile_nibble_offset(int c, int s, int j, int t) noexcept {
  return s * kSuperBytes + 128 + j * 512 + (c * 4 + t) * 16;
}
DSK_G16_HD int row_scale_offset(int s) noexcept { return s * 16; }
DSK_G16_HD int row_nibble_offset(int s, int j, int t) noexcept {
  return kGroups + (2 * s + j) * 64 + t * 16;
}
DSK_G16_HD int xfrag_index(int words, int m, int step, int half, int t) noexcept {
  return (step * 32 + (m & 7) * 4 + t) * words + half * (words / 2) + (m >> 3);
}

// Certified Cauchy-Schwarz + Higham FP32 rounding bounds (gamma_5120 = 3.0527e-4):
//   Stage 1: |y_exact - x.A1|        <= ||x|| * (1.001 * ||r1|| + 6.5e-4 * ||w||)
//   Stage 2: |y_exact - x.A1 - x.A2| <= ||x|| * (1.001 * ||r2|| + 6.5e-4 * (||w|| + ||r1||))
DSK_G16_HD float row_bound1(double w_norm, double r1_norm) noexcept {
  return f32_next_up(d2f_ru(1.001 * r1_norm + 6.5e-4 * w_norm + 1e-35));
}
DSK_G16_HD float row_bound2(double w_norm, double r1_norm, double r2_norm) noexcept {
  return f32_next_up(d2f_ru(1.001 * r2_norm + 6.5e-4 * (w_norm + r1_norm) + 1e-35));
}

// ---- host entry points (implemented in kernels/lmhead_g16.cu) ----------------------------------
// Sets MaxDynamicSharedMemorySize on Stage-1 / Stage-2 kernels (must run before CUDA graph capture).
// Returns device SM count clamped to [1, kMaxSms].
int configure();

// Boot-time repacking of L2-tiled BF16 head [N/8][K/32][8][32] into A1, A2, B1, B2.
// If stats_out != nullptr (double[4]), syncs stream and writes {mean_b1, max_b1, mean_b2, max_b2}.
void encode_bf16_l2(const uint8_t* head_l2, int N, int K, Planes& out, double* stats_out, cudaStream_t st);

// Stage 1 (A1 93.08 MB scan) + Stage 1b (exact top-8 BF16/BF16X seeds) -> cand_out[0..R-1].
void stage1_and_seed(const __nv_bfloat16* x, int R, const Planes& pl, const uint8_t* head, bool head_coded,
                     int vocab0, const RowMeta* meta, Scratch& sc, ArgMax* cand_out, cudaStream_t st);

// Stage 1d (filter) + Stage 2 (A2 residual scan) + Stage 3 (exact individual-row rescore)
// + optional fused HeadCtaPart finalize (when use_hred == true).
void filter_stage2_exact(const __nv_bfloat16* x, int R, const Planes& pl, const uint8_t* head, bool head_coded,
                         int vocab0, const RowMeta* meta, const ArgMax* gcand, Scratch& sc, float* logits,
                         uint32_t* stats, int force, bool relax_ok, bool use_hred, const HeadRedArgs& hred,
                         int hred_ctas, cudaStream_t st);

// Standalone single-plane A1 4-bit G16 coarse GEMM (DSPARK_HEAD_G16 ready: 93.08 MB vs 165.5 MB FP8).
void gemm_a1_f32(const __nv_bfloat16* x, int M, const uint8_t* a1, int N, int K, float* yf, cudaStream_t st);

}  // namespace lmhead_g16
}  // namespace dsk
