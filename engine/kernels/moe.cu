// MoE of one decode / verify step, per rank at TP=4: the routed MXFP4 experts (576-row slices of
// w1/w3, 576-column slices of w2) and the FP8 shared expert, for M <= 16 rows (from 9 rows the _r16
// kernels: the MMAs' upper half carries rows 8..15, the union holds up to 96 experts).
//
// Two kernels. moe_up: for every expert in the union of the rows' picks (each read once), w1 and w3
// in one task per 32 intermediate rows, then SwiGLU (up clamped to +-10, gate to <= 10), the routing
// weight, bf16, and the per-32 activation quantisation w2's Linear would do. moe_down: per 16 output
// rows, w2 of every expert in the union, each output rounded to bf16, summed in fp32 in expert-id
// order for the rows that picked it, then the shared expert's output added: the reference's order.
//
// Both compute the union themselves from the router's output, so moe_down can stream its weights
// while moe_up finishes (PDL), and moe_up's shared-expert tasks start before the router is done.
// moe_routed: both also run the router's selection themselves, from the gate's logits.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/dsk_w35.h"
#include "kernels/dsk_w36b_ra.h"  // WAVE36B_MOE_REDASYNC_R64
#define W38_C32_INCLUDE_MOE_TETRIS
#include "kernels/w38_c32_kernels.cuh"  // W38_3_MOE_INCLUDE

#include <algorithm>

namespace dsk {

namespace {

constexpr int kDim = 5120, kInter = 576;  // per rank
constexpr int kJB = kInter / 32;          // 18 blocks of 32 intermediate rows
constexpr int kKB1 = kDim / 32, kKB2 = kInter / 32;
constexpr int kP1 = kDim / 64, kP2 = kInter / 64;  // steps of two k-blocks: 80 (w1/w3), 9 (w2)
constexpr size_t kW13 = (size_t)kInter * kDim / 2, kS13 = (size_t)kInter * kKB1;  // bytes per expert
constexpr size_t kW2 = (size_t)kDim * kInter / 2, kS2 = (size_t)kDim * kKB2;
constexpr int kT13 = kInter / 16, kT2 = kDim / 16;  // 16-row tiles a matrix: 36 (w1/w3), 320 (w2)
constexpr int kB13 = code_block_words(kP1), kB2 = code_block_words(kP2);  // scale_code's words a tile: 84, 12
constexpr int kMaskWords = 16;      // expert-id bitmap: up to 512 experts
// workspace of a call with row budget RB (8 up to 8 rows, 16 above): hq [RB * kTopK + 1][RB][kInter] (the
// union's slots, then the shared expert's), hs [..][..][kJB]; moe_up's task counters after the larger one
constexpr size_t kCtrOff = (size_t)(kMaxUnion + 1) * kMaxRows * (kInter + kJB);
// Wave 21B (DSGB10_MOE_FUSED_LPT): [0]=up_ctr, [1]=exit_ctr, [2]=dn_ctr, [3]=rsv, [4..4+kMaxUnion]=up_done[]
constexpr int kFusedSyncInts = 4 + (kMaxUnion + 1);

__device__ __forceinline__ void gpu_signal_inc_ra(uint32_t* p) {
  __threadfence();
  asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory");
}
__device__ __forceinline__ uint32_t gpu_load_acquire_ra(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// WAVE36A_MOE_UP2CTA_LPT: Blackwell GPU-scope acquire-release atomic add for last-CTA counter reset.
// Ensures all earlier CTAs' counter reads/writes happen-before the last departing CTA zeros a.ctr[0..].
__device__ __forceinline__ uint32_t gpu_atomic_add_acq_rel(int* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(p), "r"(v)
               : "memory");
  return old;
#else
  return (uint32_t)atomicAdd(p, (int)v);
#endif
}
// WAVE36A_MOE_UP2CTA_LPT: zero-initialized device counter for moe_rows dynamic work-stealing
// (CUDA Graph capture/replay safe and immune to uninitialized/reused moe_rows workspace).
__device__ int g_moe_rows_ctr[2] = {0, 0};
inline int* moe_rows_dyn_ctr() {
  static int* ptrs[16] = {};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 16) die("moe_rows_dyn_ctr: dev=%d", dev);
  if (!ptrs[dev]) {
    void* sym = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(&sym, g_moe_rows_ctr));
    ptrs[dev] = static_cast<int*>(sym);
  }
  return ptrs[dev];
}

// WAVE36B_MOE_REDASYNC_R64: Strip-Aware RedAsync Up->Down Overlap helpers (R=9..64, 0-ULP).
// Per-expert-ID completion array [0..511] (routed expert ID e) + [512] (shared expert).
// Zero-initialized in .bss and cleanly reset inside the CUDA Graph by the last Strip-0 Down CTA via
// atom.acq_rel.gpu so step 1, 2, ..., inf replays are bit-identical with zero host memset.
constexpr int kRaMaxExperts = 32 * kMaskWords;  // 512
constexpr int kRaSharedSlot = kRaMaxExperts;    // 512

__device__ __forceinline__ uint32_t gpu_signal_inc_ra_atom(uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t old;
  asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
  return old;
#else
  return atomicAdd(p, 1u);
#endif
}

__device__ uint32_t g_w36b_ra_done[kRaMaxExperts + 1] = {};
__device__ int g_w36b_ra_exit[1] = {0};

inline uint32_t* w36b_ra_done_ptr() {
  static uint32_t* ptrs[16] = {};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 16) die("w36b_ra_done_ptr: dev=%d", dev);
  if (!ptrs[dev]) {
    void* sym = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(&sym, g_w36b_ra_done));
    ptrs[dev] = static_cast<uint32_t*>(sym);
  }
  return ptrs[dev];
}

inline int* w36b_ra_exit_ptr() {
  static int* ptrs[16] = {};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 16) die("w36b_ra_exit_ptr: dev=%d", dev);
  if (!ptrs[dev]) {
    void* sym = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(&sym, g_w36b_ra_exit));
    ptrs[dev] = static_cast<int*>(sym);
  }
  return ptrs[dev];
}

struct W36bRaFlags {
  bool inited = false;
  bool strip_on = false;
  int up_grid = 0;
};
W36bRaFlags g_w36b_ra_flags;

inline void w36b_ensure_flags() {
  if (!g_w36b_ra_flags.inited) {
    const char* e_s = getenv("DSGB10_MOE_REDASYNC_STRIP");
    const char* e_g = getenv("DSGB10_MOE_REDASYNC_UPGRID");
    g_w36b_ra_flags.strip_on = e_s && atoi(e_s) != 0;
    g_w36b_ra_flags.up_grid = (e_g && atoi(e_g) > 0) ? atoi(e_g) : 0;
    g_w36b_ra_flags.inited = true;
    if (g_w36b_ra_flags.strip_on) {
      fprintf(stderr, "moe: DSGB10_MOE_REDASYNC_STRIP=1 (Wave 36B Strip-Aware RedAsync Up->Down overlap R=9..64, up_grid=%d, 0-ULP)\n",
              g_w36b_ra_flags.up_grid);
    }
  }
}



// WAVE35B_MOE_C8_FASTM8: SM121a uniform-register L2 cache policy helpers (0 extra GPRs, 0-ULP).
// evict_first on single/last pass, evict_normal on non-final passes of hot multi-pass experts.
__device__ __forceinline__ uint64_t w35_l2_evict_normal_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return 0ull;
#endif
}
__device__ __forceinline__ uint64_t w35_l2_pol(bool ef) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  return ef ? l2_evict_first_pol() : w35_l2_evict_normal_pol();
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
__device__ __forceinline__ uint32_t ldg_stream32_sel_pol(uint32_t flags, uint32_t mask, const void* a, const void* b,
                                                         uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm volatile(
      "{\n .reg .pred q;\n .reg .b32 m;\n and.b32 m, %1, %2;\n setp.ne.b32 q, m, 0;\n mov.u32 %0, 0;\n"
      " @q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%3], %5;\n"
      " @!q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%4], %5;\n}"
      : "=r"(r)
      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));
  return r;
#else
  (void)pol;
  return ldg_stream32_sel(flags, mask, a, b);
#endif
}

struct W35FlagsState {
  bool inited = false;
  bool down_r2 = false;
  bool weight_ef = false;
  int fast_m8 = 0;
};
static W35FlagsState g_w35_flags{};

static inline void w35_ensure_init_impl() {
  if (!g_w35_flags.inited) {
    const char* e_r2 = getenv("DSGB10_MOE_DOWN_R2");
    const char* e_ef = getenv("DSGB10_MOE_WEIGHT_EF");
    const char* e_m8 = getenv("DSGB10_MOE_FAST_M8");
    g_w35_flags.down_r2 = (e_r2 && atoi(e_r2) != 0);
    g_w35_flags.weight_ef = (e_ef && atoi(e_ef) != 0);
    g_w35_flags.fast_m8 = e_m8 ? (atoi(e_m8) & 3) : 0;
    g_w35_flags.inited = true;
    if (g_w35_flags.down_r2 || g_w35_flags.weight_ef || g_w35_flags.fast_m8) {
      fprintf(stderr, "moe: Wave 35B flags: DOWN_R2=%d WEIGHT_EF=%d FAST_M8=%d (0-ULP)\n",
              (int)g_w35_flags.down_r2, (int)g_w35_flags.weight_ef, g_w35_flags.fast_m8);
    }
  }
}

struct Params {
  const uint8_t *xq, *xs;
  const int* idx;
  const float* wts;
  int M;
  MoeWeights w;
  uint8_t *hq, *hs;  // [RB * kTopK + 1][RB][kInter], [..][..][kJB]
  float* y;
  // moe_routed: select from logits [M][E] (fp32) + bias instead of reading idx/wts; moe_up's CTA 0
  // writes the selection to idx_out/wts_out when given
  const float *logits, *bias;
  int E;
  float route_scale;
  int* idx_out;
  float* wts_out;
  // moe_up's task queue in the workspace: [0] tasks claimed past the first wave, [1] CTAs done; both
  // zero between launches (the last CTA out resets them). Null: CTA b takes tasks b, b + grid, ...
  int* ctr;
  // night T3 (EXPERIMENT): batch-aware re-routing (common.cuh router_row_oea) for calls of at least oea_min rows
  int oea_k0 = 0, oea_kp = 0, oea_min = 1 << 30;
  // exact: the step's row -> session table and row count (device memory, read when the kernel runs); given, the
  // re-routing applies only to a call whose rows are of two or more sessions (rows [oea_row0, ..) of the step)
  const int* oea_sess = nullptr;
  const int* oea_rows = nullptr;
  int oea_row0 = 0;
  float prune_tau = 0.f;
  int prune_mink = kTopK;
  float sing_tau = 0.f;
  int sing_mink = kTopK;
  int sing_row0 = 0;
  // DSML tool-call exact MoE guard: bypasses solo MoE pruning once token 128825 (｜DSML｜) enters a session's turn
  const int32_t* dsml_tokens = nullptr;
  const int32_t* dsml_pos_in = nullptr;
  const int32_t* dsml_slot_in = nullptr;
  const int32_t* dsml_sess_in = nullptr;
  const int32_t* dsml_state = nullptr;
  int dsml_max_units = 0;
  int dsml_mink = kTopK;
  int think_mink = kTopK;
  bool dsml_guard = false;
  bool think_guard = false;
  float fq_alpha = 1.f;       // fq: DSGB10_FQ_RENORM (common.cuh fq_renorm)
  int fq_row0_k0 = 0;         // fq: DSGB10_FQ_ROW0_K0 (norm_router.cu fq_row_k0)
  bool fq_sess_row0 = false;  // fq: DSGB10_FQ_SESS_ROW0=1: every session's first row, not only the call's, is spared
                              // the singleton prune
  int fq_adapt_k = 0;         // fq: DSGB10_FQ_OEA_ADAPT=K,T (common.cuh fq_core_lane)
  float fq_adapt_th = 2.f;
  int fq_think_k0 = 0;
  bool think_row0_exact = false;
  float think_sing_tau = -1.f;
  float think_alpha = -1.f;        // fq: DSGB10_FQ_THINK_K0 (norm_router.cu fq_row_k0): <think> rows re-routed past their top K
  int tile_off = 0;           // starting 16-col tile offset for strip-pipelined moe_down (0 = full kDim)
  bool sh_early = false;      // C1-WaveA DSGB10_MOE_UP_SH_EARLY: hoist 18 shared-expert tasks before pdl_wait()
  bool lpt_up = false;        // Wave 21B DSGB10_LPT_UP: descending-popc LPT expert ordering in build_union*
  bool tetris_up = false;     // W38_3_MOE_PARAMS: DSGB10_MOE_TETRIS O(n) 4-tier Tetris packing in build_union_w
  bool post_k = false;        // Wave 21B DSGB10_PDL_POST_K: defer pdl_launch_dependents() past K-loop
  bool weight_ef = false;     // Wave 35B DSGB10_MOE_WEIGHT_EF: L2::evict_first on single/last-pass weights
  uint8_t fast_m8 = 0;        // Wave 35B DSGB10_MOE_FAST_M8: bit 0 (1)=Up, bit 1 (2)=Down (cnt<=8)
  uint32_t* up_done = nullptr; // Wave 36B: [513] per-expert-ID completion counts (0..511=e, 512=shared)
  int* ra_exit = nullptr;      // Wave 36B: [1] last-CTA barrier for graph-safe up_done[] zeroing
  int ra_ntiles = 0;           // Wave 36B: strip tile count for deadlock-free grid-stride Strip-0 Down
};

// fq: row r inside <think> (the think guard's test, as build_union's)
__device__ __forceinline__ bool fq_row_think(const Params& a, int r) {
  if (!a.think_guard || !a.dsml_tokens || !a.dsml_pos_in || !a.dsml_slot_in || !a.dsml_state || a.dsml_max_units <= 0) return false;
  const int live_end = a.oea_rows ? *a.oea_rows : (a.oea_row0 + (1 << 20));
  const int gr = a.oea_row0 + r;
  if (gr >= live_end) return false;
  int r0 = gr;
  if (a.dsml_sess_in) {
    const int my_sess = a.dsml_sess_in[gr];
    while (r0 > 0 && a.dsml_sess_in[r0 - 1] == my_sess) --r0;
  } else {
    r0 = 0;
  }
  const int u = min(max(a.dsml_slot_in[r0], 0), a.dsml_max_units - 1);
  const int tp = a.dsml_state[2 * a.dsml_max_units + u];
  bool th = (tp >= 0 && tp == a.dsml_pos_in[r0] && a.dsml_state[3 * a.dsml_max_units + u] == a.dsml_tokens[r0]);
  for (int j = r0; j <= gr; ++j) {
    const int tj = a.dsml_tokens[j];
    if (tj == 128821) th = true;
    else if (tj == 128822 || tj == 1) th = false;
  }
  return th;
}

// fq: row r's top-k0 for the core (DSGB10_FQ_ROW0_K0: more for a session's first row; DSGB10_FQ_THINK_K0: for a
// <think> row)
__device__ __forceinline__ int fq_k0_of(const Params& a, int r, bool think = false) {
  int k = a.oea_k0;
  if (a.fq_row0_k0 > k) {
    const int gr = a.oea_row0 + r;
    if (gr == 0 || (a.oea_sess && a.oea_sess[gr - 1] != a.oea_sess[gr])) k = a.fq_row0_k0;
  }
  if (think && a.fq_think_k0 > k) k = a.fq_think_k0;
  return k;
}

// The sorted union of the experts picked by M <= RB rows, with each row's routing weight.
template <int RB, bool FusedRouter = true, bool AllowOea = true>
struct Union {
  int n;
  int id[RB * kTopK];
  uint32_t rows[RB * kTopK];  // bit m: row m picked it
  float rw[RB * kTopK][RB];
  uint32_t mask[kMaskWords];
  int pre[kMaskWords];
  int sel_id[FusedRouter ? RB * kTopK : 1];
  float sel_w[FusedRouter ? RB * kTopK : 1];
  uint32_t cmask[(FusedRouter && AllowOea) ? kMaskWords : 1];
};

template <int RB, bool FusedRouter = true, bool AllowOea = true>
__device__ void build_union(Union<RB, FusedRouter, AllowOea>& U, const Params& a, int M) {
  const int tid = threadIdx.x, ne = M * kTopK;
  if (tid < kMaskWords) U.mask[tid] = 0;
  if (tid < RB * kTopK) U.rows[tid] = 0;
  if constexpr (FusedRouter) {
  bool oea = AllowOea && a.logits && a.oea_k0 > 0 && M >= a.oea_min;
  if (oea && a.oea_sess) {  // exact: one session's rows are never re-routed (its text must not depend on its step's width)
    const int n = min(max(*a.oea_rows - a.oea_row0, 1), M);
    oea = a.oea_sess[a.oea_row0 + n - 1] != a.oea_sess[a.oea_row0];
  }
  if constexpr (AllowOea) {
  if (oea) {
    if (tid < kMaskWords) U.cmask[tid] = 0;
    __syncthreads();
    for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
      int id;
      float w;
      router_row(a.logits + (size_t)r * a.E, a.bias, a.E, a.route_scale, id, w);
      if (fq_core_lane(tid & 31, fq_k0_of(a, r, a.fq_think_k0 > 0 && fq_row_think(a, r)), w, a.fq_adapt_k, a.fq_adapt_th))
        atomicOr(&U.cmask[id >> 5], 1u << (id & 31));
    }
    __syncthreads();
  }
  }
  if (a.logits)
    for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
      bool row_exact_route = false;
      bool row_think_oea = false;  // fq: a <think> row re-routed past its top DSGB10_FQ_THINK_K0
      if (oea && (a.dsml_guard || a.think_guard) && a.dsml_tokens && a.dsml_pos_in && a.dsml_slot_in && a.dsml_state && a.dsml_max_units > 0) {
        const int live_end = a.oea_rows ? *a.oea_rows : (a.oea_row0 + M);
        const int gr = a.oea_row0 + r;
        if (gr < live_end) {
          const int my_sess = a.dsml_sess_in ? a.dsml_sess_in[gr] : 0;
          int r0 = gr;
          if (a.dsml_sess_in) {
            while (r0 > 0 && a.dsml_sess_in[r0 - 1] == my_sess) --r0;
          } else {
            r0 = 0;
          }
          const int u = min(max(a.dsml_slot_in[r0], 0), a.dsml_max_units - 1);
          if (a.dsml_state[4 * a.dsml_max_units + u] == 1) row_exact_route = true;  // fq: an exact session
          if (a.dsml_guard && !row_exact_route) {
            const int dp = a.dsml_state[u];
            if (dp >= 0 && dp == a.dsml_pos_in[r0] && a.dsml_state[a.dsml_max_units + u] == a.dsml_tokens[r0]) {
              row_exact_route = true;
            } else {
              for (int j = r0; j <= gr; ++j) {
                if (a.dsml_tokens[j] == 128825) { row_exact_route = true; break; }
              }
            }
          }
          if (!row_exact_route && a.think_guard) {
            const int tp = a.dsml_state[2 * a.dsml_max_units + u];
            bool th = (tp >= 0 && tp == a.dsml_pos_in[r0] && a.dsml_state[3 * a.dsml_max_units + u] == a.dsml_tokens[r0]);
            for (int j = r0; j <= gr; ++j) {
              const int tj = a.dsml_tokens[j];
              if (tj == 128821) th = true;
              else if (tj == 128822 || tj == 1) th = false;
            }
            if (th) {
              if (a.fq_think_k0 > 0) row_think_oea = true;
              else row_exact_route = true;
            }
          }
        }
      }
      int id;
      float w;
      if constexpr (AllowOea) {
        if (oea && !row_exact_route) router_row_oea(a.logits + (size_t)r * a.E, a.bias, a.E, a.route_scale, U.cmask, fq_k0_of(a, r, row_think_oea), a.oea_kp, id, w, a.fq_alpha);
        else router_row(a.logits + (size_t)r * a.E, a.bias, a.E, a.route_scale, id, w);
      } else {
        router_row(a.logits + (size_t)r * a.E, a.bias, a.E, a.route_scale, id, w);
      }
      if ((tid & 31) < kTopK) U.sel_id[r * kTopK + (tid & 31)] = id, U.sel_w[r * kTopK + (tid & 31)] = w;
    }
  __syncthreads();
  if (a.logits && ((a.prune_tau > 0.f && a.prune_mink < kTopK) || (a.sing_tau > 0.f && a.sing_mink < kTopK))) {
    __shared__ uint32_t seen_m[kMaskWords], shared_m[kMaskWords];
    const bool use_sing = (M >= 2) && (a.sing_tau > 0.f) && (a.sing_mink < kTopK);
    if (use_sing) {
      if (tid < kMaskWords) seen_m[tid] = 0, shared_m[tid] = 0;
      __syncthreads();
      if (tid < ne) {
        const int eid = U.sel_id[tid];
        const uint32_t bit = 1u << (eid & 31);
        if (atomicOr(&seen_m[eid >> 5], bit) & bit) atomicOr(&shared_m[eid >> 5], bit);
      }
      __syncthreads();
    }
    for (int r = tid; r < M; r += blockDim.x) {
      bool row_dsml = false;
      bool row_think = false;
      bool row_x = false;  // fq: an exact session's row (Model::guard_seed): no pruning
      if ((a.dsml_guard || a.think_guard) && a.dsml_tokens && a.dsml_pos_in && a.dsml_slot_in && a.dsml_state && a.dsml_max_units > 0) {
        const int live_end = a.oea_rows ? *a.oea_rows : (a.oea_row0 + M);
        const int gr = a.oea_row0 + r;
        if (gr < live_end) {
          const int my_sess = a.dsml_sess_in ? a.dsml_sess_in[gr] : 0;
          int r0 = gr;
          if (a.dsml_sess_in) {
            while (r0 > 0 && a.dsml_sess_in[r0 - 1] == my_sess) --r0;
          } else {
            r0 = 0;
          }
          const int u = min(max(a.dsml_slot_in[r0], 0), a.dsml_max_units - 1);
          row_x = a.dsml_state[4 * a.dsml_max_units + u] == 1;
          if (a.dsml_guard) {
            const int dp = a.dsml_state[u];
            if (dp >= 0 && dp == a.dsml_pos_in[r0] && a.dsml_state[a.dsml_max_units + u] == a.dsml_tokens[r0]) {
              row_dsml = true;
            } else {
              for (int j = r0; j < live_end; ++j) {
                if (a.dsml_sess_in && a.dsml_sess_in[j] != my_sess) break;
                if (a.dsml_tokens[j] == 128825) { row_dsml = true; break; }
              }
            }
          }
          if (a.think_guard) {
            const int tp = a.dsml_state[2 * a.dsml_max_units + u];
            bool th = (tp >= 0 && tp == a.dsml_pos_in[r0] && a.dsml_state[3 * a.dsml_max_units + u] == a.dsml_tokens[r0]);
            for (int j = r0; j <= gr; ++j) {
              const int tj = a.dsml_tokens[j];
              if (tj == 128821) th = true;
              else if (tj == 128822 || tj == 1) th = false;
            }
            if (th) row_think = true;
          }
        }
      }
      if (row_x || (row_think && a.think_mink >= kTopK) || (row_dsml && a.dsml_mink >= kTopK)) continue;
      float ws[kTopK];
      int eids[kTopK], ord[kTopK];
      float sum_all = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        ws[k] = U.sel_w[r * kTopK + k];
        eids[k] = U.sel_id[r * kTopK + k];
        ord[k] = k;
        sum_all += ws[k];
      }
      for (int i = 1; i < kTopK; ++i) {
        int key = ord[i], j = i - 1;
        while (j >= 0 && ws[ord[j]] < ws[key]) { ord[j + 1] = ord[j]; --j; }
        ord[j + 1] = key;
      }
      bool is_sess_first = false;  // first row of its session
      if ((a.fq_sess_row0 || a.think_row0_exact) && a.dsml_sess_in) {
        const int gr = a.oea_row0 + r;
        is_sess_first = gr == 0 || a.dsml_sess_in[gr - 1] != a.dsml_sess_in[gr];
      }
      const bool think_r0 = a.dsml_sess_in ? is_sess_first : (a.oea_row0 == 0 && r == 0);
      if (row_think && a.think_row0_exact && think_r0) continue;
      const bool fq_sess_first = a.fq_sess_row0 && is_sess_first;
      const float thr = a.prune_tau * sum_all;
      const float sthr = ((row_think && a.think_sing_tau >= 0.f) ? a.think_sing_tau : a.sing_tau) * sum_all;
      const bool row_sing = !row_dsml && use_sing && (r >= 1 || a.sing_row0 != 0) && !fq_sess_first;
      const int eff_mink = row_dsml ? a.dsml_mink : (row_think ? max(a.prune_mink, a.think_mink) : a.prune_mink);
      const int eff_smink = row_think ? max(a.sing_mink, a.think_mink) : a.sing_mink;
      float sum_kept = 0.f;
      for (int i = 0; i < kTopK; ++i) {
        const int k = ord[i];
        const int eid = eids[k];
        const bool is_shared = use_sing && ((shared_m[eid >> 5] >> (eid & 31)) & 1u);
        bool drop = false;
        if (row_sing) {
          if (is_shared) drop = false;  // FREE: already loaded from DRAM by another row in this step
          else drop = (i >= eff_smink && ws[k] < sthr) || (a.prune_tau > 0.f && i >= eff_mink && ws[k] < thr);
        } else {
          drop = (a.prune_tau > 0.f) && (i >= eff_mink) && (ws[k] < thr);
        }
        if (drop) ws[k] = 0.f;
        else sum_kept += ws[k];
      }
      const float ralpha = (row_think && a.think_alpha >= 0.f) ? a.think_alpha : a.fq_alpha;
      const float renorm = sum_kept > 0.f ? fq_renorm(sum_all / sum_kept, ralpha) : 1.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) U.sel_w[r * kTopK + k] = ws[k] * renorm;
    }
    __syncthreads();
  }
  }  // if constexpr (FusedRouter)
  __syncthreads();
  int id = 0;
  float w = 0.f;
  bool keep = false;
  if (tid < ne) {
    if constexpr (FusedRouter) {
      if (a.logits) { id = U.sel_id[tid], w = U.sel_w[tid]; }
      else { id = __ldcg(a.idx + tid); w = __ldcg(a.wts + tid); }
    } else {
      id = __ldcg(a.idx + tid);
      w = __ldcg(a.wts + tid);
    }
    keep = (id >= 0) && ((!(a.prune_tau > 0.f) && !(a.sing_tau > 0.f)) || (w > 0.f));
    if (keep) atomicOr(&U.mask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  if (tid < 32) {
    int c = tid < kMaskWords ? __popc(U.mask[tid]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < kMaskWords) U.pre[tid] = incl - c;
    if (tid == 31) U.n = incl;
  }
  __syncthreads();
  if (tid < ne && keep) {
    int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    int m = tid / kTopK;
    U.id[r] = id;
    U.rw[r][m] = w;
    atomicOr(&U.rows[r], 1u << m);
  }
  __syncthreads();
  // Wave 21B (DSGB10_LPT_UP=1): sort U.n experts by descending __popc(U.rows[u]) (tie-break: ascending U.id[u]).
  // Zero extra SMEM, zero local arrays (STACK:0); permutes U.id, U.rows, and U.rw together.
  if (a.lpt_up && U.n > 1) {
    const int n = U.n;
    int pos = 0, my_id = 0;
    uint32_t my_rows = 0;
    if (tid < n) {
      my_id = U.id[tid];
      my_rows = U.rows[tid];
      const int my_c = __popc(my_rows);
      for (int v = 0; v < n; ++v) {
        const int cv = __popc(U.rows[v]);
        pos += (cv > my_c) || (cv == my_c && v < tid);
      }
    }
    __syncthreads();
    if (tid < n) {
      U.id[pos] = my_id;
      U.rows[pos] = my_rows;
    }
    for (int m = 0; m < M; ++m) {
      float my_w = 0.f;
      if (tid < n) my_w = U.rw[tid][m];
      __syncthreads();
      if (tid < n) U.rw[pos][m] = my_w;
      __syncthreads();
    }
  }
}

// Single-CTA router for M = 9..16: executes 16-row OEA+prune build_union ONCE and writes idx_out/wts_out
// so downstream k_moe_up_r16 runs with FusedRouter=false (STACK:0, zero redundant OEA across 48-96 CTAs).
template <bool EarlyPdl = false, bool ZeroSync = false>
__global__ void __launch_bounds__(512) k_moe_route_r16(Params a) {
  __shared__ Union<kMaxRows, true, true> U;
  pdl_wait();
  if constexpr (ZeroSync) {
    if (threadIdx.x < kFusedSyncInts) a.ctr[threadIdx.x] = 0;
    __threadfence();
    __syncthreads();
  }
  // Mega6C DSGB10_MOE_UP_R16_SH_EARLY: predecessor norm+gate kernel has 100% finished writing a.xq/a.xs once
  // pdl_wait() returns; trigger k_moe_up_r16 immediately so 18 SMs execute the router-independent shared expert
  // while this 1 CTA runs 16-row OEA+prune build_union (k_moe_up_r16 still calls pdl_wait() before reading
  // a.idx/a.wts or a.ctr).
  if constexpr (EarlyPdl) pdl_launch_dependents();
  build_union<kMaxRows, true, true>(U, a, a.M);
  if (threadIdx.x < a.M * kTopK) {
    a.idx_out[threadIdx.x] = U.sel_id[threadIdx.x];
    a.wts_out[threadIdx.x] = U.sel_w[threadIdx.x];
  }
  if constexpr (!EarlyPdl) pdl_launch_dependents();
}

// R3-SPLIT-ROUTE: Lightweight 1-CTA router for M = 2..8 (256 threads = 8 warps = 1 warp/row, ~2.4 KB SMEM).
// Executes exact build_union<kLowRows, true, AllowOea> ONCE and writes idx_out/wts_out so downstream
// k_moe_up runs with FusedRouter=false (REG:127, STACK:0 B, zero 48x redundant routing; 100% 0-ULP).
template <bool AllowOea, bool EarlyPdl = false>
__global__ void __launch_bounds__(256) k_moe_route_r8(Params a) {
  __shared__ Union<kLowRows, true, AllowOea> U;
  pdl_wait();
  // C1-WaveA DSGB10_MOE_UP_SH_EARLY: gemv_fp8w_f32_norm has 100% finished writing a.xq/a.xs once pdl_wait()
  // returns; trigger k_moe_up immediately so 18 SMs compute the router-independent shared expert while this
  // 1 CTA runs build_union (k_moe_up still calls pdl_wait() before reading a.idx_out/a.wts_out).
  if constexpr (EarlyPdl) pdl_launch_dependents();
  build_union<kLowRows, true, AllowOea>(U, a, a.M);
  if (threadIdx.x < a.M * kTopK) {
    a.idx_out[threadIdx.x] = U.sel_id[threadIdx.x];
    a.wts_out[threadIdx.x] = U.sel_w[threadIdx.x];
  }
  if constexpr (!EarlyPdl) pdl_launch_dependents();
}

// One m16n8k32 step on a packed e2m1 word of a tiled FP4 row: word = 8 values (k = 8t..8t+7 of a
// block), A = the matching 8 activation bytes. The k order inside the block is permuted the same
// way for A and B, which the per-block scales make invisible.
__device__ __forceinline__ void mma4(float c[4], uint2 a, uint32_t word, uint32_t sfa, uint32_t sfb) {
  mma_e4m3_e2m1(c, a.x, 0u, a.y, 0u, e2m1x4_expand(word & 0xFFFFu), e2m1x4_expand(word >> 16), sfa, sfb);
}

// tile_fp8 layout (8-row tiles, 64-byte steps): trade halves with lane t^2, two MMAs (blocks 2p, 2p+1).
__device__ __forceinline__ void mma8(float c[4], const uint2 (&a)[2], const uint32_t (&sfa)[2], uint4 w, uint32_t sc,
                                     bool lo) {
  uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
  uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
  mma_e4m3_e4m3(c, a[0].x, 0u, a[0].y, 0u, lo ? w.x : r0, lo ? w.y : r1, sfa[0], sc & 0xFFu);
  mma_e4m3_e4m3(c, a[1].x, 0u, a[1].y, 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa[1], (sc >> 8) & 0xFFu);
}

// Two e2m1 values (one byte, low nibble first) -> fp32.
__device__ __forceinline__ float2 e2m1x2_to_f2(uint32_t byte) {
  uint32_t h2;
  asm("{ .reg .b8 b, z;\n mov.b16 {b, z}, %1;\n cvt.rn.f16x2.e2m1x2 %0, b;\n}" : "=r"(h2) : "h"((uint16_t)byte));
  return __half22float2(*reinterpret_cast<__half2*>(&h2));
}
__device__ __forceinline__ float2 e4m3x2_to_f2(uint32_t v16) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v16, __NV_E4M3);
  return __half22float2(*reinterpret_cast<__half2*>(&h));
}

// Activation fragments of step p (blocks 2p, 2p+1) for this lane's row; zero rows past M.
__device__ __forceinline__ void act_frag(uint2 (&a)[2], uint32_t (&sfa)[2], const uint8_t* arow, const uint8_t* srow,
                                         int p, bool live, bool odd) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
    sfa[h] = (odd || !live) ? 127u : __ldg(srow + 2 * p + h);
  }
}

// 9..16 rows: rows g (a, the MMA's lower half) and g + 8 (a2, its upper half); the scale row srowm is the
// one this lane gives the MMA (row g + 8's for odd lanes), slive whether that row is live.
__device__ __forceinline__ void act_frag2(uint2 (&a)[2], uint2 (&a2)[2], uint32_t (&sfa)[2], const uint8_t* arow,
                                          const uint8_t* arow2, const uint8_t* srowm, int p, bool live, bool live2,
                                          bool slive) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
    a2[h] = live2 ? __ldg(reinterpret_cast<const uint2*>(arow2 + (2 * p + h) * 32)) : make_uint2(0, 0);
    sfa[h] = slive ? __ldg(srowm + 2 * p + h) : 127u;
  }
}
__device__ __forceinline__ void mma4h(float c[4], uint2 a, uint2 a2, uint32_t word, uint32_t sfa, uint32_t sfb) {
  mma_e4m3_e2m1(c, a.x, a2.x, a.y, a2.y, e2m1x4_expand(word & 0xFFFFu), e2m1x4_expand(word >> 16), sfa, sfb);
}
__device__ __forceinline__ void mma8h(float c[4], const uint2 (&a)[2], const uint2 (&a2)[2], const uint32_t (&sfa)[2],
                                      uint4 w, uint32_t sc, bool lo) {
  uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
  uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
  mma_e4m3_e4m3(c, a[0].x, a2[0].x, a[0].y, a2[0].y, lo ? w.x : r0, lo ? w.y : r1, sfa[0], sc & 0xFFu);
  mma_e4m3_e4m3(c, a[1].x, a2[1].x, a[1].y, a2[1].y, lo ? r0 : w.z, lo ? r1 : w.w, sfa[1], (sc >> 8) & 0xFFu);
}

// The 1-bit scale code (dsk.h, ScaleCode; made by scale_code below), read by the decode kernels' CS builds.
// moe_up: a warp's raw flags of steps p0 .. p0 + 31 (bit 0: step p0) from its tile's code block blk.
__device__ __forceinline__ uint32_t code_flags_up(const uint32_t* blk, int p0) {
  const uint4 f = __ldg(reinterpret_cast<const uint4*>(blk + kP1));
  const int f0 = p0 >> 5;
  return __funnelshift_r(f0 == 0 ? f.x : f0 == 1 ? f.y : f.z, f0 == 0 ? f.y : f0 == 1 ? f.z : f.w, p0 & 31);
}
// moe_down, a routed unit's scale loads beside its weights: x its code words (lane p: step p's; lanes past
// 8: step 8's), and with raw flags f, y: raw group lane / 8 of the unit's (its lowest flags dropped), word
// lane % 8, from sr, the tile's raw scales.
// Wave 2E (mega16e): isolate 3-in-a-million r>=4 fallback out of hot MMA K-loop so nvcc keeps STACK:0.
__device__ __noinline__ uint32_t code_load_down_r4(const uint8_t* sr, uint32_t cx, int p, int g, bool compact) {
  return __ldg(reinterpret_cast<const uint32_t*>(sr + (compact ? (size_t)cx : (size_t)p * 32) + g * 4));
}
template <bool Compact>
__device__ __forceinline__ void code_load_down_t(const uint32_t* blk, const uint8_t* sr, uint32_t f, int lane,
                                                 uint32_t& x, uint32_t& y) {
  x = ldg_stream32(blk + min(lane, kP2 - 1));
  if (f) {
    const int r = lane >> 3;
    if (r > 0) f &= f - 1;
    if (r > 1) f &= f - 1;
    if (r > 2) f &= f - 1;
    if constexpr (Compact) {
      const int p = f ? (__ffs(f) - 1) : 0;
      const uint32_t off = __shfl_sync(0xffffffffu, x, p);
      if (f) y = ldg_stream32(sr + (size_t)off + (lane & 7) * 4);
    } else {
      if (f) y = ldg_stream32(sr + (__ffs(f) - 1) * 32 + (lane & 7) * 4);
    }
  }
}
__device__ __forceinline__ void code_load_down(const uint32_t* blk, const uint8_t* sr, uint32_t f, int lane,
                                               uint32_t& x, uint32_t& y, bool compact = false) {
  if (compact)
    code_load_down_t<true>(blk, sr, f, lane, x, y);
  else
    code_load_down_t<false>(blk, sr, f, lane, x, y);
}
template <bool Compact>
__device__ __forceinline__ void code_load_down_pol(const uint32_t* blk, const uint8_t* sr, uint32_t f, int lane,
                                                   uint32_t& x, uint32_t& y, uint64_t pol) {
  x = ldg_stream32_pol(blk + min(lane, kP2 - 1), pol);
  if (f) {
    const int r = lane >> 3;
    if (r > 0) f &= f - 1;
    if (r > 1) f &= f - 1;
    if (r > 2) f &= f - 1;
    if constexpr (Compact) {
      const int p = f ? (__ffs(f) - 1) : 0;
      const uint32_t off = __shfl_sync(0xffffffffu, x, p);
      if (f) y = ldg_stream32_pol(sr + (size_t)off + (lane & 7) * 4, pol);
    } else {
      if (f) y = ldg_stream32_pol(sr + (__ffs(f) - 1) * 32 + (lane & 7) * 4, pol);
    }
  }
}
// moe_down: step(p, scale word) over a routed unit's 9 steps, each word rebuilt from its code word or,
// flagged in fi, its raw group: from y (the unit's first four) or loaded from sr (beyond). fi is
// warp-uniform: most units take the first branch.
template <bool Compact, class F>
__device__ __forceinline__ void code_steps_down_t(uint32_t fi, uint32_t x, uint32_t y, int g, uint32_t base4,
                                                  const uint8_t* sr, F&& step) {
  if (fi == 0) {
#pragma unroll
    for (int p = 0; p < kP2; ++p) step(p, ((__shfl_sync(~0u, x, p) >> g) & 0x01010101u) + base4);
  } else {
#pragma unroll
    for (int p = 0; p < kP2; ++p) {
      const int r = __popc(fi & ((1u << p) - 1u));  // the unit's raw group r, if flagged
      const uint32_t cx = __shfl_sync(~0u, x, p), cy = __shfl_sync(~0u, y, (r & 3) * 8 + g);
      uint32_t sc = ((cx >> g) & 0x01010101u) + base4;
      if (fi >> p & 1u) sc = r < 4 ? cy : code_load_down_r4(sr, cx, p, g, Compact);
      step(p, sc);
    }
  }
}
template <class F>
__device__ __forceinline__ void code_steps_down(uint32_t fi, uint32_t x, uint32_t y, int g, uint32_t base4,
                                                const uint8_t* sr, F&& step, bool compact = false) {
  if (fi == 0) {
#pragma unroll
    for (int p = 0; p < kP2; ++p) step(p, ((__shfl_sync(~0u, x, p) >> g) & 0x01010101u) + base4);
  } else {
#pragma unroll
    for (int p = 0; p < kP2; ++p) {
      const int r = __popc(fi & ((1u << p) - 1u));  // the unit's raw group r, if flagged
      const uint32_t cx = __shfl_sync(~0u, x, p), cy = __shfl_sync(~0u, y, (r & 3) * 8 + g);
      uint32_t sc = ((cx >> g) & 0x01010101u) + base4;
      if (fi >> p & 1u) sc = r < 4 ? cy : code_load_down_r4(sr, cx, p, g, compact);
      step(p, sc);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// moe_up. Task = (expert, 32 intermediate rows): 4 tiles of 16 rows (w1 2jb, 2jb+1, w3 2jb, 2jb+1),
// all of K. Warps: WN = 4/NT along the tiles, WK along K; the partials meet in shared memory.
// Tasks 0..17 are the shared expert's (FP8, tile_fp8 layout), then 18 per routed expert. A
// persistent grid walks the tasks in a fixed order. CC: the routed experts' dot products on CUDA
// cores (fp32 FMAs) instead of tensor cores, for comparison. CS: the routed scales from their 1-bit
__device__ __forceinline__ int moe_red_col(int m, int c) { return c ^ ((m & 3) << 3); }

// Mega10C DSGB10_MOE_UP_R8_SH4: compile-time empty-struct guards so Sh4=true drops all dead FP8
// shared-expert registers (arow8, lo, c8a/c8b, s8a/s8b, w8/sr8, pre, sh4) -> REG<=120, STACK:0.
template <bool Active, int KH, int NT>
struct MoeUpFp8 {
  uint4 c8a[KH][NT][2], c8b[KH][NT][2];
  uint32_t s8a[KH][NT], s8b[KH][NT];
  const uint8_t* w8[NT][2];
  const uint8_t* sr8[NT];
};
template <int KH, int NT>
struct MoeUpFp8<false, KH, NT> {};

template <bool Active, int NT, int MR>
struct MoeUpAcc {
  float acc[NT][2][MR];
};
template <int NT, int MR>
struct MoeUpAcc<false, NT, MR> {};

// code (a.w.c1, c3). Up to 8 rows. Sh4=true compiles out the dead FP8 shared-expert path (0-ULP).
template <int NT, int WK, int KU, bool CC, bool CS = false, bool FusedRouter = true, bool AllowOea = true, int Pred = 0,
          bool ShEarly = false, bool Sh4 = false, bool Compact = false, bool PostK = false>
__global__ void __launch_bounds__(32 * (4 / NT) * WK) k_moe_up(Params a) {
  static_assert(!CS || (!CC && kP1 % WK == 0 && kP1 / WK <= 32 && 2 * KU < 32), "no scale-code build");
  static_assert(!ShEarly || !FusedRouter, "ShEarly requires FusedRouter=false (split route)");
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;  // up to 8 rows (k_moe_up_r16 below)
  constexpr int WN = 4 / NT, KH = KU / 2 > 0 ? KU / 2 : 1;
  __shared__ Union<kLowRows, FusedRouter, AllowOea> U;
  __shared__ float red[WK][kMaxRows][64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1;

  // shared expert (FP8): compiled out completely when Sh4=true (zero live regs / zero CFG merge)
  MoeUpFp8<!Sh4, KH, NT> fp8;
  auto setup8 = [&](int jb) {
    if constexpr (!Sh4) {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
        const uint8_t* W = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
        fp8.w8[i][0] = W + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
        fp8.w8[i][1] = fp8.w8[i][0] + 8 * kDim;
        fp8.sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
      }
    }
  };
  auto load8 = [&](int which, int p) {
    if constexpr (!Sh4) {
      auto& b = which == 0 ? fp8.c8a : fp8.c8b;
      auto& s = which == 0 ? fp8.s8a : fp8.s8b;
#pragma unroll
      for (int u = 0; u < KH; ++u)
        if (p + u < p1)
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            b[u][i][0] = ldg_stream128(fp8.w8[i][0] + (p + u) * 512);
            b[u][i][1] = ldg_stream128(fp8.w8[i][1] + (p + u) * 512);
            s[u][i] = __ldg(reinterpret_cast<const uint16_t*>(fp8.sr8[i] + 2 * (p + u)));
          }
    }
  };
  float c[NT][2][4];
  MoeUpAcc<CC, NT, kMaxRows> acc_s;  // CC: rows g, g+8 of each tile, per activation row (partial over t)

  int task = blockIdx.x;
  const bool sh4 = Sh4 ? true : (a.w.sh_w1_4 != nullptr);
  bool pre = (!ShEarly && !Sh4) && task < kJB && !sh4;  // the first task is the shared expert's: its weights need nothing upstream
  bool waited = true;
  int ntask = kJB;
  if constexpr (!ShEarly) {
    if constexpr (!Sh4) {
      if (pre) {
        setup8(task);
        load8(0, p0);
      }
    }
    if (!pre && task < kJB && sh4) {
      // PDL-overlapped L2 prefetch of MXFP4 shared-expert first steps before pdl_wait() (0 live regs)
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * task + (ti & 1);
        const uint8_t* wp = (ti < 2 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)tile * (kP1 * 512) + (lane & 3) * 128;
        if (lane < 4) {
#pragma unroll
          for (int q = 0; q < 2 * KU; ++q)
            if (p0 + q < p1) asm volatile("prefetch.global.L2 [%0];" ::"l"(wp + (size_t)(p0 + q) * 512));
        }
      }
    }
    pdl_wait();
    build_union<kLowRows, FusedRouter, AllowOea>(U, a, M);
    if constexpr (FusedRouter) {
      if (a.logits && a.idx_out && blockIdx.x == 0 && threadIdx.x < M * kTopK)
        a.idx_out[threadIdx.x] = U.sel_id[threadIdx.x], a.wts_out[threadIdx.x] = U.sel_w[threadIdx.x];
    }
    if constexpr (!PostK) pdl_launch_dependents();  // k_moe_up !ShEarly
    ntask = kJB * (1 + U.n);
  } else {
    // C1-WaveA DSGB10_MOE_UP_SH_EARLY: CTAs 0..kJB-1 execute their router-independent shared-expert task
    // immediately (writing a.hq[kSlotSh]/a.hs[kSlotSh], zero reads of U or a.ctr), then wait on k_moe_route_r8.
    // CTAs >= kJB wait immediately on k_moe_route_r8, build U, and launch routed static tasks kJB..gridDim.x-1.
    if (task < kJB) {
      waited = false;
    } else {
      pdl_wait();
      build_union<kLowRows, FusedRouter, AllowOea>(U, a, M);
      if constexpr (!PostK) pdl_launch_dependents();  // k_moe_up ShEarly >= kJB
      ntask = kJB * (1 + U.n);
    }
  }

  // Computed post-build_union so arow4/srowa are never live across FusedRouter build_union (-4 live regs).
  const uint8_t* arow4 = a.xq + (size_t)(live ? g : 0) * kDim + 8 * t;
  const uint8_t* srowa = a.xs + (size_t)(live ? g : 0) * kKB1;

  // The first wave is static (CTA b: task b, so the shared expert's tasks can load before the wait);
  // then each CTA claims the next task in order when it starts one, so a CTA that starts late (its SM
  // held by another kernel) takes fewer.
  __shared__ int s_next[2];
#pragma unroll 1
  for (int it = 0; task < ntask; ++it) {
    if (a.ctr && (!ShEarly || waited) && threadIdx.x == 0) s_next[it & 1] = (int)gridDim.x + atomicAdd(a.ctr, 1);
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
        if constexpr (CC) {
#pragma unroll
          for (int m = 0; m < kMaxRows; ++m) acc_s.acc[i][h][m] = 0.f;
        }
      }
    const bool sh = task < kJB;
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    const bool live_u = (Pred > 0 && !sh) ? (live && (((U.rows[u] >> g) & 1u) != 0)) : live;
    bool done_fp8 = false;
    if constexpr (!Sh4) {
      if (sh && !sh4) {
        done_fp8 = true;
        const bool lo = t < 2;
        const uint8_t* arow8 = a.xq + (size_t)(live ? g : 0) * kDim + 16 * (t & 1) + 8 * (t >> 1);
        auto comp8 = [&](int which, int p) {
          const auto& b = which == 0 ? fp8.c8a : fp8.c8b;
          const auto& s = which == 0 ? fp8.s8a : fp8.s8b;
#pragma unroll
          for (int u8 = 0; u8 < KH; ++u8)
            if (p + u8 < p1) {
              uint2 av[2];
              uint32_t sfa[2];
              act_frag(av, sfa, arow8, srowa, p + u8, live, odd);
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                mma8(c[i][0], av, sfa, b[u8][i][0], s[u8][i], lo);
                mma8(c[i][1], av, sfa, b[u8][i][1], s[u8][i], lo);
              }
            }
        };
        if (!pre) {
          setup8(jb);
          load8(0, p0);
        }
        for (int p = p0; p < p1; p += 2 * KH) {
          if (p + KH < p1) load8(1, p + KH);
          comp8(0, p);
          if (p + KH >= p1) break;
          if (p + 2 * KH < p1) load8(0, p + 2 * KH);
          comp8(1, p + KH);
        }
      }
    }
    if (!done_fp8) {
      const int e = sh ? 0 : U.id[u];
      const uint8_t* w4[NT];
      const uint8_t* sr4[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
        if (sh) {
          w4[i] = (ti < 2 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4) + (size_t)tile * (kP1 * 32) + g * 4;
        } else {
          w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + ((CS && Compact) ? 0 : (size_t)e * kS13 + (size_t)tile * (kP1 * 32)) + g * 4;
        }
      }
      uint4 ba[KU][NT], bb[KU][NT];
      uint32_t sa[KU][NT], sb[KU][NT];
      auto load4 = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1)
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              b[q][i] = ldg_stream128(w4[i] + (p + q) * 512);
              s[q][i] = ldg_stream32(sr4[i] + (p + q) * 32);
            }
      };
      auto comp4 = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1) {
            uint2 av[2];
            uint32_t sfa[2];
            act_frag(av, sfa, arow4, srowa, p + q, Pred > 0 ? live_u : live, odd);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const uint4 w = b[q][i];
              const uint32_t sc = s[q][i];
              mma4(c[i][0], av[0], w.x, sfa[0], sc & 0xFFu);
              mma4(c[i][0], av[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
              mma4(c[i][1], av[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
              mma4(c[i][1], av[1], w.w, sfa[1], sc >> 24);
            }
          }
      };
      // CUDA cores: weights decoded to fp32 once per step, then 8-term dot products per
      // (row, block, activation row), each scaled by both block scales and accumulated in fp32.
      auto comp4cc = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
        if constexpr (CC) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1) {
              const int pp = p + q;
              float wf[NT][4][8], sw[NT][4];
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                const uint32_t* wv = &b[q][i].x;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                  for (int v = 0; v < 4; ++v) {
                    float2 f = e2m1x2_to_f2(wv[j] >> (8 * v));
                    wf[i][j][2 * v] = f.x, wf[i][j][2 * v + 1] = f.y;
                  }
                  sw[i][j] = ue8m0_to_f32((s[q][i] >> (8 * j)) & 0xFFu);
                }
              }
#pragma unroll
              for (int m = 0; m < kMaxRows; ++m) {
                if (m >= M) break;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                  const uint2 xa = __ldg(reinterpret_cast<const uint2*>(a.xq + (size_t)m * kDim + 32 * (2 * pp + h) + 8 * t));
                  const float sx = ue8m0_to_f32(__ldg(a.xs + (size_t)m * kKB1 + 2 * pp + h));
                  float xf[8];
#pragma unroll
                  for (int v = 0; v < 4; ++v) {
                    float2 f = e4m3x2_to_f2((v < 2 ? xa.x : xa.y) >> (16 * (v & 1)));
                    xf[2 * v] = f.x, xf[2 * v + 1] = f.y;
                  }
#pragma unroll
                  for (int i = 0; i < NT; ++i)
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                      float d = 0.f;
#pragma unroll
                      for (int v = 0; v < 8; ++v) d = fmaf(xf[v], wf[i][2 * r + h][v], d);
                      acc_s.acc[i][r][m] = fmaf(d, sx * sw[i][2 * r + h], acc_s.acc[i][r][m]);
                    }
                }
              }
            }
        }
      };
      if constexpr (CS) {
        // The 1-bit scale code: a step's group comes from its code word (scale_code) or, flagged raw, from sr4
        // as above, into today's MMAs in today's order. A tile's flags follow its kP1 code words; fl holds this
        // warp's steps p0 .. p1 - 1 as bits 0 ... The first two load groups go out before the flags are in,
        // every step taking its code word, and fetch their raw groups once the flags arrive (warp-uniform,
        // once a task); later loads take the group the flags name, so the loop has no branch.
        const uint32_t* cw[NT];
        uint32_t fl[NT], b4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          const ScaleCode& k = sh ? (ti < 2 ? a.w.sh_c1 : a.w.sh_c3) : (ti < 2 ? a.w.c1 : a.w.c3);
          cw[i] = k.code + ((sh ? 0 : (size_t)e * kT13) + tile) * kB13;
          b4[i] = k.base4;
          fl[i] = code_flags_up(cw[i], p0);
        }
        // steps p .. p + KU - 1 with the flags f: the weights first, then each step's code word or raw group
        auto load4c = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p, const uint32_t (&f)[NT]) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i) b[q][i] = ldg_stream128(w4[i] + (p + q) * 512);
          if constexpr (Compact) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) s[q][i] = ldg_stream32(cw[i] + p + q);
#pragma unroll
            for (int i = 0; i < NT; ++i)
              if ((f[i] >> (p - p0)) & ((1u << KU) - 1u))
#pragma unroll
                for (int q = 0; q < KU; ++q)
                  if (p + q < p1 && ((f[i] >> (p - p0)) & (1u << q)))
                    s[q][i] = ldg_stream32(sr4[i] + (sh ? (size_t)(p + q) * 32 : (size_t)s[q][i]));
          } else {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i)
                  s[q][i] = ldg_stream32_sel(f[i] >> (p - p0), 1u << q, sr4[i] + (p + q) * 32, cw[i] + p + q);
          }
        };
        auto comp4c = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1) {
              uint2 av[2];
              uint32_t sfa[2];
              act_frag(av, sfa, arow4, srowa, p + q, Pred > 0 ? live_u : live, odd);
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                const uint4 w = b[q][i];
                const uint32_t sc = fl[i] >> (p + q - p0) & 1u ? s[q][i] : ((s[q][i] >> g) & 0x01010101u) + b4[i];
                mma4(c[i][0], av[0], w.x, sfa[0], sc & 0xFFu);
                mma4(c[i][0], av[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
                mma4(c[i][1], av[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
                mma4(c[i][1], av[1], w.w, sfa[1], sc >> 24);
              }
            }
        };
        const uint32_t none[NT] = {};
        load4c(ba, sa, p0, none);
        if (p0 + KU < p1) load4c(bb, sb, p0 + KU, none);
#pragma unroll
        for (int i = 0; i < NT; ++i)
          if (fl[i] & ((1u << 2 * KU) - 1u))
#pragma unroll
            for (int q = 0; q < 2 * KU; ++q)
              if (p0 + q < p1 && (fl[i] >> q & 1u)) {
                const uint32_t cur = q < KU ? sa[q][i] : sb[q - KU][i];
                const uint32_t v = ldg_stream32(sr4[i] + ((Compact && !sh) ? (size_t)cur : (size_t)(p0 + q) * 32));
                if (q < KU) sa[q][i] = v;
                else sb[q - KU][i] = v;
              }
        for (int p = p0; p < p1; p += 2 * KU) {
          comp4c(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4c(ba, sa, p + 2 * KU, fl);
          comp4c(bb, sb, p + KU);
          if (p + 3 * KU < p1) load4c(bb, sb, p + 3 * KU, fl);
        }
      } else {
        load4(ba, sa, p0);
        for (int p = p0; p < p1; p += 2 * KU) {
          if (p + KU < p1) load4(bb, sb, p + KU);
          if constexpr (CC) comp4cc(ba, sa, p); else comp4(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4(ba, sa, p + 2 * KU);
          if constexpr (CC) comp4cc(bb, sb, p + KU); else comp4(bb, sb, p + KU);
        }
      }
    }
    pre = false;

    // partials -> smem; rows 0..31 of the task are w1 (gate), 32..63 w3 (up)
    bool wrote_cc = false;
    if constexpr (CC) {
      if (!sh) {
        wrote_cc = true;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int m = 0; m < kMaxRows; ++m) {
              if (m >= M) break;
              float v = acc_s.acc[i][r][m];
              v += __shfl_xor_sync(0xffffffffu, v, 1);
              v += __shfl_xor_sync(0xffffffffu, v, 2);
              if (t == 0) red[wi_k][m][moe_red_col(m, 16 * (wi_n * NT + i) + 8 * r + g)] = v;
            }
      }
    }
    if (!wrote_cc && live) {
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
          red[wi_k][g][rc] = c[i][h][0];
          red[wi_k][g][rc + 1] = c[i][h][1];
        }
    }
    __syncthreads();
    if (warp < M && (sh || (U.rows[u] >> warp & 1))) {
      const int m = warp;
      const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < WK; ++k) gs += red[k][m][c0], us += red[k][m][c1];
      float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
      up = fminf(fmaxf(up, -10.f), 10.f);
      gt = fminf(gt, 10.f);
      float h = gt / (1.0f + expf(-gt)) * up;
      if (!sh) h = U.rw[u][m] * h;
      h = __bfloat162float(__float2bfloat16_rn(h));
      const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
      const int slot = sh ? kSlotSh : u;
      a.hq[((size_t)slot * kMaxRows + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
      if (lane == 0) a.hs[((size_t)slot * kMaxRows + m) * kJB + jb] = (uint8_t)e;
    }
    __syncthreads();
    if constexpr (ShEarly) {
      if (!waited) {
        pdl_wait();
        build_union<kLowRows, FusedRouter, AllowOea>(U, a, M);
        if constexpr (!PostK) pdl_launch_dependents();
        waited = true;
        ntask = kJB * (1 + U.n);
        if (a.ctr) {
          if (threadIdx.x == 0) s_next[0] = (int)gridDim.x + atomicAdd(a.ctr, 1);
          __syncthreads();
          task = s_next[0];
          __syncthreads();
        } else {
          task += (int)gridDim.x;
        }
        continue;
      }
    }
    task = a.ctr ? s_next[it & 1] : task + (int)gridDim.x;  // s_next[it & 1] is rewritten two tasks on
  }
  if constexpr (PostK) pdl_launch_dependents();  // k_moe_up PostK
  if (a.ctr && threadIdx.x == 0) {
    if (gpu_atomic_add_acq_rel(a.ctr + 1, 1u) == (uint32_t)gridDim.x - 1u) atomicExch(a.ctr, 0), atomicExch(a.ctr + 1, 0);
  }
}

// moe_up for 9..16 rows: k_moe_up's tasks and weight loads, rows g and g + 8 in the MMAs' two halves; in
// the epilogue one warp per row, or two rows per warp when there are fewer warps. Tensor cores only.
// srowm: the scale row this lane gives the MMAs (row g + 8's for odd lanes), slive whether it is live.
// CS: the routed scales from their 1-bit code, as in k_moe_up.
template <int NT, int WK, int KU, bool CS = false, bool FusedRouter = true, int Pred = 0, bool ShEarly = false, bool Compact = false, bool PostK = false, bool RedAsync = false>
__global__ void __launch_bounds__(32 * (4 / NT) * WK, 1) k_moe_up_r16(Params a) {
  static_assert(!CS || (kP1 % WK == 0 && kP1 / WK <= 32 && 2 * KU < 32), "no scale-code build");
  static_assert(!ShEarly || !FusedRouter, "ShEarly requires FusedRouter=false (split route)");
  constexpr int RB = kMaxRows, WN = 4 / NT, KH = KU / 2 > 0 ? KU / 2 : 1;
  __shared__ Union<RB, FusedRouter> U;
  __shared__ float red[WK][RB][64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const int M = a.M;
  const uint64_t wpol = w35_l2_pol(a.weight_ef);
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1, lo = t < 2, slive = odd ? live2 : live;
  const size_t r1 = live ? g : 0, r2 = live2 ? g + 8 : 0;
  const uint8_t* arow4 = a.xq + r1 * kDim + 8 * t;
  const uint8_t* arow4_2 = a.xq + r2 * kDim + 8 * t;
  const uint8_t* arow8 = a.xq + r1 * kDim + 16 * (t & 1) + 8 * (t >> 1);
  const uint8_t* arow8_2 = a.xq + r2 * kDim + 16 * (t & 1) + 8 * (t >> 1);
  const uint8_t* srowm = a.xs + (odd ? r2 : r1) * kKB1;

  // shared expert (FP8): this warp's tiles of task jb
  uint4 c8a[KH][NT][2], c8b[KH][NT][2];
  uint32_t s8a[KH][NT], s8b[KH][NT];
  const uint8_t* w8[NT][2];
  const uint8_t* sr8[NT];
  auto setup8 = [&](int jb) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
      const uint8_t* W = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
      w8[i][0] = W + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
      w8[i][1] = w8[i][0] + 8 * kDim;
      sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
    }
  };
  auto load8 = [&](uint4 (&b)[KH][NT][2], uint32_t (&s)[KH][NT], int p) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          b[u][i][0] = ldg_stream128_pol(w8[i][0] + (p + u) * 512, wpol);
          b[u][i][1] = ldg_stream128_pol(w8[i][1] + (p + u) * 512, wpol);
          s[u][i] = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * (p + u)));
        }
  };
  float c[NT][2][4];
  auto comp8 = [&](const uint4 (&b)[KH][NT][2], const uint32_t (&s)[KH][NT], int p) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow8, arow8_2, srowm, p + u, live, live2, slive);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          mma8h(c[i][0], av, av2, sfa, b[u][i][0], s[u][i], lo);
          mma8h(c[i][1], av, av2, sfa, b[u][i][1], s[u][i], lo);
        }
      }
  };

  int task = blockIdx.x;
  const bool sh4 = a.w.sh_w1_4 != nullptr;
  bool pre = !ShEarly && task < kJB && !sh4;  // the first task is the shared expert's: its weights need nothing upstream
  bool waited = true;
  int ntask = kJB;
  if constexpr (!ShEarly) {
    if (pre) {
      setup8(task);
      load8(c8a, s8a, p0);
    } else if (task < kJB && sh4) {
      // PDL-overlapped L2 prefetch of MXFP4 shared-expert first steps before pdl_wait() (0 live regs)
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * task + (ti & 1);
        const uint8_t* wp = (ti < 2 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)tile * (kP1 * 512) + (lane & 3) * 128;
        if (lane < 4) {
#pragma unroll
          for (int q = 0; q < 2 * KU; ++q)
            if (p0 + q < p1) asm volatile("prefetch.global.L2 [%0];" ::"l"(wp + (size_t)(p0 + q) * 512));
        }
      }
    }
    pdl_wait();
    build_union<RB, FusedRouter>(U, a, M);
    if constexpr (FusedRouter) {
      if (a.logits && a.idx_out && blockIdx.x == 0 && threadIdx.x < M * kTopK)
        a.idx_out[threadIdx.x] = U.sel_id[threadIdx.x], a.wts_out[threadIdx.x] = U.sel_w[threadIdx.x];
    }
    if constexpr (RedAsync) {
      pdl_launch_dependents();  // ALL blocks signal -> HW PDL launches k_moe_down only after all up-blocks are resident & past pdl_wait()
    } else if constexpr (!PostK) pdl_launch_dependents();  // k_moe_up_r16 !ShEarly
    ntask = kJB * (1 + U.n);
  } else {
    // Mega6C DSGB10_MOE_UP_R16_SH_EARLY: CTAs 0..kJB-1 execute their router-independent shared-expert task
    // immediately (writing a.hq[RB * kTopK]/a.hs[RB * kTopK], zero reads of U or a.ctr), then wait on
    // k_moe_route_r16. CTAs >= kJB wait immediately on k_moe_route_r16, build U, and run routed static tasks.
    if (task < kJB) {
      waited = false;
    } else {
      pdl_wait();
      build_union<RB, FusedRouter>(U, a, M);
      if constexpr (RedAsync) {
        pdl_launch_dependents();  // ALL blocks signal -> HW PDL launches k_moe_down only after all up-blocks are resident & past pdl_wait()
      } else if constexpr (!PostK) pdl_launch_dependents();  // k_moe_up_r16 ShEarly >= kJB
      ntask = kJB * (1 + U.n);
    }
  }

  __shared__ int s_next[2];  // k_moe_up's schedule
#pragma unroll 1
  for (int it = 0; task < ntask; ++it) {
    if (a.ctr && (!ShEarly || waited) && threadIdx.x == 0) s_next[it & 1] = (int)gridDim.x + atomicAdd(a.ctr, 1);
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
    const bool sh = task < kJB;
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    const uint32_t rm_u = (Pred > 0 && !sh) ? U.rows[u] : 0xffffu;
    const bool live_u = (Pred > 0 && !sh) ? (live && (((rm_u >> g) & 1u) != 0)) : live;
    const bool live2_u = (Pred > 0 && !sh) ? (live2 && (((rm_u >> (g + 8)) & 1u) != 0)) : live2;
    const bool slive_u = (Pred > 0 && !sh) ? (odd ? live2_u : live_u) : slive;
    if (sh && !sh4) {
      if (!pre) {
        setup8(jb);
        load8(c8a, s8a, p0);
      }
      for (int p = p0; p < p1; p += 2 * KH) {
        if (p + KH < p1) load8(c8b, s8b, p + KH);
        comp8(c8a, s8a, p);
        if (p + KH >= p1) break;
        if (p + 2 * KH < p1) load8(c8a, s8a, p + 2 * KH);
        comp8(c8b, s8b, p + KH);
      }
    } else {
      const int e = sh ? 0 : U.id[u];
      const uint8_t* w4[NT];
      const uint8_t* sr4[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
        if (sh) {
          w4[i] = (ti < 2 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4) + (size_t)tile * (kP1 * 32) + g * 4;
        } else {
          w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + ((CS && Compact) ? 0 : (size_t)e * kS13 + (size_t)tile * (kP1 * 32)) + g * 4;
        }
      }
      uint4 ba[KU][NT], bb[KU][NT];
      uint32_t sa[KU][NT], sb[KU][NT];
      auto load4 = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1)
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              b[q][i] = ldg_stream128_pol(w4[i] + (p + q) * 512, wpol);
              s[q][i] = ldg_stream32_pol(sr4[i] + (p + q) * 32, wpol);
            }
      };
      auto comp4 = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1) {
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p + q, Pred > 0 ? live_u : live, Pred > 0 ? live2_u : live2, Pred > 0 ? slive_u : slive);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const uint4 w = b[q][i];
              const uint32_t sc = s[q][i];
              mma4h(c[i][0], av[0], av2[0], w.x, sfa[0], sc & 0xFFu);
              mma4h(c[i][0], av[1], av2[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
              mma4h(c[i][1], av[0], av2[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
              mma4h(c[i][1], av[1], av2[1], w.w, sfa[1], sc >> 24);
            }
          }
      };
      if constexpr (CS) {  // k_moe_up's
        const uint32_t* cw[NT];
        uint32_t fl[NT], b4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          const ScaleCode& k = sh ? (ti < 2 ? a.w.sh_c1 : a.w.sh_c3) : (ti < 2 ? a.w.c1 : a.w.c3);
          cw[i] = k.code + ((sh ? 0 : (size_t)e * kT13) + tile) * kB13;
          b4[i] = k.base4;
          fl[i] = code_flags_up(cw[i], p0);
        }
        auto load4c = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p, const uint32_t (&f)[NT]) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i) b[q][i] = ldg_stream128_pol(w4[i] + (p + q) * 512, wpol);
          if constexpr (Compact) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) s[q][i] = ldg_stream32_pol(cw[i] + p + q, wpol);
#pragma unroll
            for (int i = 0; i < NT; ++i)
              if ((f[i] >> (p - p0)) & ((1u << KU) - 1u))
#pragma unroll
                for (int q = 0; q < KU; ++q)
                  if (p + q < p1 && ((f[i] >> (p - p0)) & (1u << q)))
                    s[q][i] = ldg_stream32_pol(sr4[i] + (sh ? (size_t)(p + q) * 32 : (size_t)s[q][i]), wpol);
          } else {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i)
                  s[q][i] = ldg_stream32_sel_pol(f[i] >> (p - p0), 1u << q, sr4[i] + (p + q) * 32, cw[i] + p + q, wpol);
          }
        };
        auto comp4c = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1) {
              uint2 av[2], av2[2];
              uint32_t sfa[2];
              act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p + q, Pred > 0 ? live_u : live, Pred > 0 ? live2_u : live2, Pred > 0 ? slive_u : slive);
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                const uint4 w = b[q][i];
                const uint32_t sc = fl[i] >> (p + q - p0) & 1u ? s[q][i] : ((s[q][i] >> g) & 0x01010101u) + b4[i];
                mma4h(c[i][0], av[0], av2[0], w.x, sfa[0], sc & 0xFFu);
                mma4h(c[i][0], av[1], av2[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
                mma4h(c[i][1], av[0], av2[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
                mma4h(c[i][1], av[1], av2[1], w.w, sfa[1], sc >> 24);
              }
            }
        };
        const uint32_t none[NT] = {};
        load4c(ba, sa, p0, none);
        if (p0 + KU < p1) load4c(bb, sb, p0 + KU, none);
#pragma unroll
        for (int i = 0; i < NT; ++i)
          if (fl[i] & ((1u << 2 * KU) - 1u))
#pragma unroll
            for (int q = 0; q < 2 * KU; ++q)
              if (p0 + q < p1 && (fl[i] >> q & 1u)) {
                const uint32_t cur = q < KU ? sa[q][i] : sb[q - KU][i];
                const uint32_t v = ldg_stream32_pol(sr4[i] + ((Compact && !sh) ? (size_t)cur : (size_t)(p0 + q) * 32), wpol);
                if (q < KU) sa[q][i] = v;
                else sb[q - KU][i] = v;
              }
        for (int p = p0; p < p1; p += 2 * KU) {
          comp4c(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4c(ba, sa, p + 2 * KU, fl);
          comp4c(bb, sb, p + KU);
          if (p + 3 * KU < p1) load4c(bb, sb, p + 3 * KU, fl);
        }
      } else {
        load4(ba, sa, p0);
        for (int p = p0; p < p1; p += 2 * KU) {
          if (p + KU < p1) load4(bb, sb, p + KU);
          comp4(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4(ba, sa, p + 2 * KU);
          comp4(bb, sb, p + KU);
        }
      }
    }
    pre = false;

    // partials -> smem (rows g and g + 8); rows 0..31 of the task are w1 (gate), 32..63 w3 (up)
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
        if (live) red[wi_k][g][rc] = c[i][h][0], red[wi_k][g][rc + 1] = c[i][h][1];
        if (live2) red[wi_k][g + 8][rc] = c[i][h][2], red[wi_k][g + 8][rc + 1] = c[i][h][3];
      }
    __syncthreads();
    for (int m = warp; m < M; m += WN * WK) {
      if (!sh && !(U.rows[u] >> m & 1)) continue;
      const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < WK; ++k) gs += red[k][m][c0], us += red[k][m][c1];
      float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
      up = fminf(fmaxf(up, -10.f), 10.f);
      gt = fminf(gt, 10.f);
      float h = gt / (1.0f + expf(-gt)) * up;
      if (!sh) h = U.rw[u][m] * h;
      h = __bfloat162float(__float2bfloat16_rn(h));
      const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
      const int slot = sh ? RB * kTopK : u;
      a.hq[((size_t)slot * RB + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
      if (lane == 0) a.hs[((size_t)slot * RB + m) * kJB + jb] = (uint8_t)e;
    }
    __syncthreads();
    if constexpr (RedAsync) {
      const int sig_slot = sh ? RB * kTopK : u;
      if (threadIdx.x == 0) gpu_signal_inc_ra(reinterpret_cast<uint32_t*>(a.ctr + 4) + sig_slot);
    }
    if constexpr (ShEarly) {
      if (!waited) {
        pdl_wait();
        build_union<RB, FusedRouter>(U, a, M);
        if constexpr (RedAsync) {
          pdl_launch_dependents();  // ALL blocks signal -> HW PDL launches k_moe_down only after all up-blocks are resident & past pdl_wait()
        } else if constexpr (!PostK) pdl_launch_dependents();
        waited = true;
        ntask = kJB * (1 + U.n);
        if (a.ctr) {
          if (threadIdx.x == 0) s_next[0] = (int)gridDim.x + atomicAdd(a.ctr, 1);
          __syncthreads();
          task = s_next[0];
          __syncthreads();
        } else {
          task += (int)gridDim.x;
        }
        continue;
      }
    }
    task = a.ctr ? s_next[it & 1] : task + (int)gridDim.x;
  }
  if constexpr (PostK && !RedAsync) pdl_launch_dependents();  // k_moe_up_r16 PostK
  if (a.ctr && threadIdx.x == 0) {
    if (gpu_atomic_add_acq_rel(a.ctr + 1, 1u) == (uint32_t)gridDim.x - 1u) atomicExch(a.ctr, 0), atomicExch(a.ctr + 1, 0);
  }
}

// DSGB10_MOE_UP_2CTA: 2-CTA/SM (16 warps/SM, <=128 regs, STACK:0, ~24.5 KB x 2 = 49 KB SMEM <= 100 KB)
// moe_up for M = 9..16 (FusedRouter=false, NT=2, WN=2, WK=4, KU=1 ping-pong, Sh4 compile-time specialized).
// Adjacent-tile base pointer folding (w4_0 + i*kP1*512, sr4_0 + i*kP1*32, cw0 + i*kB13, single b4) +
// dead FP8 shared-expert elimination when Sh4=true. Identical ascending p=p0..p1-1 MMA order (0-ULP bit-exact).
template <bool CS = false, int Pred = 0, bool Sh4 = true, bool ShEarly = false, bool Compact = false, bool PostK = false, bool RedAsync = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_r16_2cta(Params a) {
  constexpr int NT = 2, WN = 2, WK = 4, RB = kMaxRows;
  static_assert(!CS || (kP1 % WK == 0 && kP1 / WK <= 32), "no scale-code build");
  __shared__ Union<RB, false> U;
  __shared__ float red[WK][RB][64];
  __shared__ int s_next[2];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const int M = a.M;
  const uint64_t wpol = w35_l2_pol(a.weight_ef);
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1, slive = odd ? live2 : live;
  const size_t r1 = live ? g : 0, r2 = live2 ? g + 8 : 0;
  const uint8_t* arow4 = a.xq + r1 * kDim + 8 * t;
  const uint8_t* arow4_2 = a.xq + r2 * kDim + 8 * t;
  const uint8_t* srowm = a.xs + (odd ? r2 : r1) * kKB1;

  int task = blockIdx.x;
  if constexpr (ShEarly) {
    // Mega10C DSGB10_MOE_UP_R16_2CTA_SH: Phase 1 executes all router-independent shared-expert tasks
    // (0..kJB-1) BEFORE pdl_wait() (writing a.hq[RB*kTopK]/a.hs[RB*kTopK], zero reads of U or a.ctr).
    // Phase 2 runs after the single top-level pdl_wait()+build_union with sh=false compile-time:
    // zero register overlap between Phase 1 & Phase 2 and zero sh/? muxes -> REG<=128, STACK:0 (2 CTAs/SM).
#pragma unroll 1
    for (int jb = (int)blockIdx.x; jb < kJB; jb += (int)gridDim.x) {
      float c[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
      if constexpr (!Sh4) {
        const bool lo = t < 2;
        const uint8_t* arow8 = a.xq + r1 * kDim + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* arow8_2 = a.xq + r2 * kDim + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* w8_0 = (wi_n == 0 ? a.w.sh_w1 : a.w.sh_w3) + (size_t)(4 * jb) * 8 * kDim + g * 64 + 16 * t;
        const uint8_t* sr8 = (wi_n == 0 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
        uint4 c8a[NT][2], c8b[NT][2];
        uint32_t s8a, s8b;
        auto load8 = [&](uint4 (&b)[NT][2], uint32_t& sc, int p) {
          sc = __ldg(reinterpret_cast<const uint16_t*>(sr8 + 2 * p));
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const uint8_t* wp = w8_0 + (size_t)i * 16 * kDim + p * 512;
            b[i][0] = ldg_stream128_pol(wp, wpol);
            b[i][1] = ldg_stream128_pol(wp + 8 * kDim, wpol);
          }
        };
        auto comp8 = [&](const uint4 (&b)[NT][2], uint32_t sc, int p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow8, arow8_2, srowm, p, live, live2, slive);
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            mma8h(c[i][0], av, av2, sfa, b[i][0], sc, lo);
            mma8h(c[i][1], av, av2, sfa, b[i][1], sc, lo);
          }
        };
        load8(c8a, s8a, p0);
#pragma unroll 1
        for (int p = p0; p < p1; p += 2) {
          if (p + 1 < p1) load8(c8b, s8b, p + 1);
          comp8(c8a, s8a, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load8(c8a, s8a, p + 2);
          comp8(c8b, s8b, p + 1);
        }
      } else {
        const size_t tile0 = (size_t)(2 * jb);
        const uint8_t* w4_0 = (wi_n == 0 ? a.w.sh_w1_4 : a.w.sh_w3_4) + tile0 * (kP1 * 512) + lane * 16;
        const uint8_t* sr4_0 = (wi_n == 0 ? a.w.sh_s1_4 : a.w.sh_s3_4) + tile0 * (kP1 * 32) + g * 4;
        uint4 ba[NT], bb[NT];
        uint32_t sa[NT], sb[NT];
        if constexpr (CS) {
          const ScaleCode& kc = wi_n == 0 ? a.w.sh_c1 : a.w.sh_c3;
          const uint32_t* cw0 = kc.code + tile0 * kB13;
          const uint32_t b4 = kc.base4;
          const uint32_t fl0 = code_flags_up(cw0, p0);
          const uint32_t fl1 = code_flags_up(cw0 + kB13, p0);
          auto load4c = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p, uint32_t f0, uint32_t f1) {
            b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
            b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
            s[0] = ldg_stream32_sel_pol(f0 >> (p - p0), 1u, sr4_0 + p * 32, cw0 + p, wpol);
            s[1] = ldg_stream32_sel_pol(f1 >> (p - p0), 1u, sr4_0 + (kP1 + p) * 32, cw0 + kB13 + p, wpol);
          };
          auto comp4c = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p, live, live2, slive);
            const uint32_t sc0 = ((fl0 >> (p - p0)) & 1u) ? s[0] : ((s[0] >> g) & 0x01010101u) + b4;
            mma4h(c[0][0], av[0], av2[0], b[0].x, sfa[0], sc0 & 0xFFu);
            mma4h(c[0][0], av[1], av2[1], b[0].y, sfa[1], (sc0 >> 8) & 0xFFu);
            mma4h(c[0][1], av[0], av2[0], b[0].z, sfa[0], (sc0 >> 16) & 0xFFu);
            mma4h(c[0][1], av[1], av2[1], b[0].w, sfa[1], sc0 >> 24);
            const uint32_t sc1 = ((fl1 >> (p - p0)) & 1u) ? s[1] : ((s[1] >> g) & 0x01010101u) + b4;
            mma4h(c[1][0], av[0], av2[0], b[1].x, sfa[0], sc1 & 0xFFu);
            mma4h(c[1][0], av[1], av2[1], b[1].y, sfa[1], (sc1 >> 8) & 0xFFu);
            mma4h(c[1][1], av[0], av2[0], b[1].z, sfa[0], (sc1 >> 16) & 0xFFu);
            mma4h(c[1][1], av[1], av2[1], b[1].w, sfa[1], sc1 >> 24);
          };
          load4c(ba, sa, p0, 0u, 0u);
          if (p0 + 1 < p1) load4c(bb, sb, p0 + 1, 0u, 0u);
          if ((fl0 | fl1) & 3u) {
            if (fl0 & 1u) sa[0] = ldg_stream32_pol(sr4_0 + p0 * 32, wpol);
            if (fl1 & 1u) sa[1] = ldg_stream32_pol(sr4_0 + (kP1 + p0) * 32, wpol);
            if (p0 + 1 < p1 && (fl0 & 2u)) sb[0] = ldg_stream32_pol(sr4_0 + (p0 + 1) * 32, wpol);
            if (p0 + 1 < p1 && (fl1 & 2u)) sb[1] = ldg_stream32_pol(sr4_0 + (kP1 + p0 + 1) * 32, wpol);
          }
#pragma unroll 1
          for (int p = p0; p < p1; p += 2) {
            comp4c(ba, sa, p);
            if (p + 1 >= p1) break;
            if (p + 2 < p1) load4c(ba, sa, p + 2, fl0, fl1);
            comp4c(bb, sb, p + 1);
            if (p + 3 < p1) load4c(bb, sb, p + 3, fl0, fl1);
          }
        } else {
          auto load4 = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p) {
            b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
            s[0] = ldg_stream32_pol(sr4_0 + p * 32, wpol);
            b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
            s[1] = ldg_stream32_pol(sr4_0 + (kP1 + p) * 32, wpol);
          };
          auto comp4 = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p, live, live2, slive);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const uint4 w = b[i];
              const uint32_t sc = s[i];
              mma4h(c[i][0], av[0], av2[0], w.x, sfa[0], sc & 0xFFu);
              mma4h(c[i][0], av[1], av2[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
              mma4h(c[i][1], av[0], av2[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
              mma4h(c[i][1], av[1], av2[1], w.w, sfa[1], sc >> 24);
            }
          };
          load4(ba, sa, p0);
#pragma unroll 1
          for (int p = p0; p < p1; p += 2) {
            if (p + 1 < p1) load4(bb, sb, p + 1);
            comp4(ba, sa, p);
            if (p + 1 >= p1) break;
            if (p + 2 < p1) load4(ba, sa, p + 2);
            comp4(bb, sb, p + 1);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
          if (live) red[wi_k][g][rc] = c[i][h][0], red[wi_k][g][rc + 1] = c[i][h][1];
          if (live2) red[wi_k][g + 8][rc] = c[i][h][2], red[wi_k][g + 8][rc + 1] = c[i][h][3];
        }
      __syncthreads();
      for (int m = warp; m < M; m += WN * WK) {
        const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) gs += red[k][m][c0], us += red[k][m][c1];
        float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
        up = fminf(fmaxf(up, -10.f), 10.f);
        gt = fminf(gt, 10.f);
        float h = gt / (1.0f + expf(-gt)) * up;
        h = __bfloat162float(__float2bfloat16_rn(h));
        const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
        constexpr int slot = RB * kTopK;
        a.hq[((size_t)slot * RB + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
        if (lane == 0) a.hs[((size_t)slot * RB + m) * kJB + jb] = (uint8_t)e;
      }
      __syncthreads();
      if constexpr (RedAsync) {
        if (threadIdx.x == 0) gpu_signal_inc_ra(reinterpret_cast<uint32_t*>(a.ctr + 4) + (RB * kTopK));
      }
      if (a.up_done && threadIdx.x == 0) gpu_signal_inc_ra_atom(a.up_done + kRaSharedSlot);
    }
  } else if (task < kJB && lane < 4) {
    // PDL-overlapped L2 prefetch of shared-expert first steps before pdl_wait() (0 live regs)
    if constexpr (Sh4) {
      const uint8_t* wp0 = (wi_n == 0 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)(2 * task) * (kP1 * 512) + lane * 128;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const uint8_t* wp = wp0 + (size_t)i * (kP1 * 512);
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (p0 + q < p1) asm volatile("prefetch.global.L2 [%0];" ::"l"(wp + (size_t)(p0 + q) * 512));
      }
    } else {
      const uint8_t* wp0 = (wi_n == 0 ? a.w.sh_w1 : a.w.sh_w3) + (size_t)(4 * task) * 8 * kDim + lane * 128;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const uint8_t* wp = wp0 + (size_t)i * 16 * kDim;
#pragma unroll
        for (int q = 0; q < 2; ++q)
          if (p0 + q < p1) asm volatile("prefetch.global.L2 [%0];" ::"l"(wp + (size_t)(p0 + q) * 512));
      }
    }
  }
  pdl_wait();
  build_union<RB, false>(U, a, M);
  if constexpr (RedAsync) {
    pdl_launch_dependents();  // ALL blocks signal -> HW PDL launches k_moe_down only after all up-blocks are resident & past pdl_wait()
  } else if constexpr (!PostK) pdl_launch_dependents();  // k_moe_up_r16_2cta
  const int ntask = kJB * (1 + U.n);
  const int ctr_base = ShEarly ? (((int)gridDim.x >= kJB) ? (int)gridDim.x : kJB) : (int)gridDim.x;
  if constexpr (ShEarly) {
    if ((int)blockIdx.x < kJB) {
      if (a.ctr) {
        if (threadIdx.x == 0) s_next[0] = ctr_base + atomicAdd(a.ctr, 1);
        __syncthreads();
        task = s_next[0];
        __syncthreads();
      } else {
        task = ((int)gridDim.x >= kJB) ? ((int)blockIdx.x + (int)gridDim.x) : (kJB + (int)blockIdx.x);
      }
    }
  }

#pragma unroll 1
  for (int it = 0; task < ntask; ++it) {
    if (a.ctr && threadIdx.x == 0) s_next[it & 1] = ctr_base + atomicAdd(a.ctr, 1);
    float c[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
    const bool sh = ShEarly ? false : (task < kJB);
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    const uint32_t rm_u = (Pred > 0 && !sh) ? U.rows[u] : 0xffffu;
    const bool live_u = (Pred > 0 && !sh) ? (live && (((rm_u >> g) & 1u) != 0)) : live;
    const bool live2_u = (Pred > 0 && !sh) ? (live2 && (((rm_u >> (g + 8)) & 1u) != 0)) : live2;
    const bool slive_u = (Pred > 0 && !sh) ? (odd ? live2_u : live_u) : slive;

    if (!Sh4 && !ShEarly && sh) {
      if constexpr (!Sh4 && !ShEarly) {
        const bool lo = t < 2;
        const uint8_t* arow8 = a.xq + r1 * kDim + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* arow8_2 = a.xq + r2 * kDim + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* w8_0 = (wi_n == 0 ? a.w.sh_w1 : a.w.sh_w3) + (size_t)(4 * jb) * 8 * kDim + g * 64 + 16 * t;
        const uint8_t* sr8 = (wi_n == 0 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
        uint4 c8a[NT][2], c8b[NT][2];
        uint32_t s8a, s8b;
        auto load8 = [&](uint4 (&b)[NT][2], uint32_t& sc, int p) {
          sc = __ldg(reinterpret_cast<const uint16_t*>(sr8 + 2 * p));
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const uint8_t* wp = w8_0 + (size_t)i * 16 * kDim + p * 512;
            b[i][0] = ldg_stream128_pol(wp, wpol);
            b[i][1] = ldg_stream128_pol(wp + 8 * kDim, wpol);
          }
        };
        auto comp8 = [&](const uint4 (&b)[NT][2], uint32_t sc, int p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow8, arow8_2, srowm, p, live, live2, slive);
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            mma8h(c[i][0], av, av2, sfa, b[i][0], sc, lo);
            mma8h(c[i][1], av, av2, sfa, b[i][1], sc, lo);
          }
        };
        load8(c8a, s8a, p0);
#pragma unroll 1
        for (int p = p0; p < p1; p += 2) {
          if (p + 1 < p1) load8(c8b, s8b, p + 1);
          comp8(c8a, s8a, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load8(c8a, s8a, p + 2);
          comp8(c8b, s8b, p + 1);
        }
      }
    } else {
      const bool is_sh4 = (Sh4 && !ShEarly) ? sh : false;
      const size_t e = is_sh4 ? 0 : (size_t)U.id[u];
      const size_t tile0 = (size_t)(2 * jb);
      const uint8_t* w4_0 = (is_sh4 ? (wi_n == 0 ? a.w.sh_w1_4 : a.w.sh_w3_4)
                                    : ((wi_n == 0 ? a.w.w1 : a.w.w3) + e * kW13)) +
                            tile0 * (kP1 * 512) + lane * 16;
      const uint8_t* sr4_0 =
          (is_sh4 ? ((wi_n == 0 ? a.w.sh_s1_4 : a.w.sh_s3_4) + tile0 * (kP1 * 32))
                  : ((wi_n == 0 ? a.w.s1 : a.w.s3) + ((CS && Compact) ? 0 : (e * kS13 + tile0 * (kP1 * 32))))) +
          g * 4;
      uint4 ba[NT], bb[NT];
      uint32_t sa[NT], sb[NT];
      if constexpr (CS) {
        const ScaleCode& kc = is_sh4 ? (wi_n == 0 ? a.w.sh_c1 : a.w.sh_c3) : (wi_n == 0 ? a.w.c1 : a.w.c3);
        const uint32_t* cw0 = kc.code + ((is_sh4 ? 0 : e * kT13) + tile0) * kB13;
        const uint32_t b4 = kc.base4;
        const uint32_t fl0 = code_flags_up(cw0, p0);
        const uint32_t fl1 = code_flags_up(cw0 + kB13, p0);
        auto load4c = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p, uint32_t f0, uint32_t f1) {
          b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
          b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
          if constexpr (Compact) {
            s[0] = ldg_stream32_pol(cw0 + p, wpol);
            s[1] = ldg_stream32_pol(cw0 + kB13 + p, wpol);
            if ((f0 >> (p - p0)) & 1u) s[0] = ldg_stream32_pol(sr4_0 + (is_sh4 ? (size_t)p * 32 : (size_t)s[0]), wpol);
            if ((f1 >> (p - p0)) & 1u) s[1] = ldg_stream32_pol(sr4_0 + (is_sh4 ? (size_t)(kP1 + p) * 32 : (size_t)s[1]), wpol);
          } else {
            s[0] = ldg_stream32_sel_pol(f0 >> (p - p0), 1u, sr4_0 + p * 32, cw0 + p, wpol);
            s[1] = ldg_stream32_sel_pol(f1 >> (p - p0), 1u, sr4_0 + (kP1 + p) * 32, cw0 + kB13 + p, wpol);
          }
        };
        auto comp4c = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p, Pred > 0 ? live_u : live,
                    Pred > 0 ? live2_u : live2, Pred > 0 ? slive_u : slive);
          const uint32_t sc0 = ((fl0 >> (p - p0)) & 1u) ? s[0] : ((s[0] >> g) & 0x01010101u) + b4;
          mma4h(c[0][0], av[0], av2[0], b[0].x, sfa[0], sc0 & 0xFFu);
          mma4h(c[0][0], av[1], av2[1], b[0].y, sfa[1], (sc0 >> 8) & 0xFFu);
          mma4h(c[0][1], av[0], av2[0], b[0].z, sfa[0], (sc0 >> 16) & 0xFFu);
          mma4h(c[0][1], av[1], av2[1], b[0].w, sfa[1], sc0 >> 24);
          const uint32_t sc1 = ((fl1 >> (p - p0)) & 1u) ? s[1] : ((s[1] >> g) & 0x01010101u) + b4;
          mma4h(c[1][0], av[0], av2[0], b[1].x, sfa[0], sc1 & 0xFFu);
          mma4h(c[1][0], av[1], av2[1], b[1].y, sfa[1], (sc1 >> 8) & 0xFFu);
          mma4h(c[1][1], av[0], av2[0], b[1].z, sfa[0], (sc1 >> 16) & 0xFFu);
          mma4h(c[1][1], av[1], av2[1], b[1].w, sfa[1], sc1 >> 24);
        };
        load4c(ba, sa, p0, 0u, 0u);
        if (p0 + 1 < p1) load4c(bb, sb, p0 + 1, 0u, 0u);
        if ((fl0 | fl1) & 3u) {
          if (fl0 & 1u) sa[0] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sa[0] : (size_t)p0 * 32), wpol);
          if (fl1 & 1u) sa[1] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sa[1] : (size_t)(kP1 + p0) * 32), wpol);
          if (p0 + 1 < p1 && (fl0 & 2u)) sb[0] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sb[0] : (size_t)(p0 + 1) * 32), wpol);
          if (p0 + 1 < p1 && (fl1 & 2u)) sb[1] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sb[1] : (size_t)(kP1 + p0 + 1) * 32), wpol);
        }
#pragma unroll 1
        for (int p = p0; p < p1; p += 2) {
          comp4c(ba, sa, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load4c(ba, sa, p + 2, fl0, fl1);
          comp4c(bb, sb, p + 1);
          if (p + 3 < p1) load4c(bb, sb, p + 3, fl0, fl1);
        }
      } else {
        auto load4 = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p) {
          b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
          s[0] = ldg_stream32_pol(sr4_0 + p * 32, wpol);
          b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
          s[1] = ldg_stream32_pol(sr4_0 + (kP1 + p) * 32, wpol);
        };
        auto comp4 = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p, Pred > 0 ? live_u : live,
                    Pred > 0 ? live2_u : live2, Pred > 0 ? slive_u : slive);
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const uint4 w = b[i];
            const uint32_t sc = s[i];
            mma4h(c[i][0], av[0], av2[0], w.x, sfa[0], sc & 0xFFu);
            mma4h(c[i][0], av[1], av2[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4h(c[i][1], av[0], av2[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4h(c[i][1], av[1], av2[1], w.w, sfa[1], sc >> 24);
          }
        };
        load4(ba, sa, p0);
#pragma unroll 1
        for (int p = p0; p < p1; p += 2) {
          if (p + 1 < p1) load4(bb, sb, p + 1);
          comp4(ba, sa, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load4(ba, sa, p + 2);
          comp4(bb, sb, p + 1);
        }
      }
    }

    // partials -> smem (rows g and g + 8); rows 0..31 of the task are w1 (gate), 32..63 w3 (up)
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
        if (live) red[wi_k][g][rc] = c[i][h][0], red[wi_k][g][rc + 1] = c[i][h][1];
        if (live2) red[wi_k][g + 8][rc] = c[i][h][2], red[wi_k][g + 8][rc + 1] = c[i][h][3];
      }
    __syncthreads();
    for (int m = warp; m < M; m += WN * WK) {
      if (!sh && !(U.rows[u] >> m & 1)) continue;
      const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < WK; ++k) gs += red[k][m][c0], us += red[k][m][c1];
      float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
      up = fminf(fmaxf(up, -10.f), 10.f);
      gt = fminf(gt, 10.f);
      float h = gt / (1.0f + expf(-gt)) * up;
      if (!sh) h = U.rw[u][m] * h;
      h = __bfloat162float(__float2bfloat16_rn(h));
      const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
      const int slot = sh ? RB * kTopK : u;
      a.hq[((size_t)slot * RB + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
      if (lane == 0) a.hs[((size_t)slot * RB + m) * kJB + jb] = (uint8_t)e;
    }
    __syncthreads();
    if constexpr (RedAsync) {
      const int sig_slot = sh ? RB * kTopK : u;
      if (threadIdx.x == 0) gpu_signal_inc_ra(reinterpret_cast<uint32_t*>(a.ctr + 4) + sig_slot);
    }
    if (a.up_done && threadIdx.x == 0) {
      gpu_signal_inc_ra_atom(a.up_done + (sh ? kRaSharedSlot : U.id[u]));
    }
    task = a.ctr ? s_next[it & 1] : task + (int)gridDim.x;
  }
  if constexpr (PostK && !RedAsync) pdl_launch_dependents();  // k_moe_up_r16_2cta PostK
  if (a.ctr && threadIdx.x == 0) {
    if (gpu_atomic_add_acq_rel(a.ctr + 1, 1u) == (uint32_t)gridDim.x - 1u) atomicExch(a.ctr, 0), atomicExch(a.ctr + 1, 0);
  }
}  // end k_moe_up_r16_2cta

// ---------------------------------------------------------------------------------------------
// moe_down. CTA = R tiles of 16 output rows. Units: (routed expert, tile) with w2 FP4-tiled (one
// uint4 per step), then the shared expert as (tile, 8-row half) units in the tile_fp8 layout; each
// unit is 9 steps. Units go round-robin to the W warps, outputs (bf16-rounded) to shared memory,
// then one fixed-order fold per output. CS: w2's scales from their 1-bit code (a.w.c2).
template <int W, int R, bool CS = false, bool FusedRouter = true>
__global__ void __launch_bounds__(32 * W) k_moe_down(Params a) {
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;  // up to 8 rows (k_moe_down_r16 above)
  extern __shared__ __nv_bfloat16 outs[];  // [U.n + 1][M][16R]
  __shared__ Union<kLowRows, FusedRouter> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  const int tile0 = blockIdx.x * R;
  build_union<kLowRows, FusedRouter>(U, a, M);  // the router (gate) finished before moe_up let this grid start
  const bool sh4 = a.w.sh_w2_4 != nullptr;
  const int nr = U.n * R, nunits = nr + (sh4 ? R : 2 * R);

  __shared__ uint32_t sfl[CS ? (kLowRows * kTopK + 1) * R : 1];
  if constexpr (CS) {
    const int nfl = nr + (sh4 ? R : 0);
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr) sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
      else sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }
  auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      const bool cmp = a.w.c2.compact != 0;
      const uint8_t* raw_s = cmp ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32));
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[q], lane, x, y, cmp);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32), sfl[q], lane, x, y);
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
    }
  };
  auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q) {
    float c[2][4] = {};
    int slot, col;
    if (q < nr || sh4) {
      const bool is_sh = q >= nr;
      const bool cmp = !is_sh && a.w.c2.compact;
      const int u = is_sh ? 0 : q / R;
      slot = is_sh ? U.n : u;
      col = 16 * (is_sh ? (q - nr) : (q % R));
      const uint8_t* arow = a.hq + ((size_t)(is_sh ? kSlotSh : u) * kMaxRows + (live ? g : 0)) * kInter + 8 * t;
      const uint8_t* srow = a.hs + ((size_t)(is_sh ? kSlotSh : u) * kMaxRows + (live ? g : 0)) * kJB;
      const uint32_t base4 = is_sh ? a.w.sh_c2.base4 : a.w.c2.base4;
      const uint8_t* sr = is_sh ? (a.w.sh_s2_4 + (size_t)(tile0 + (q - nr)) * (kP2 * 32))
                                : (cmp ? a.w.s2 : (a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)(tile0 + q % R) * (kP2 * 32)));
      code_steps_down(sfl[q], x, y, g, base4, sr, [&](int p, uint32_t sc) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow, srow, p, live, odd);
        mma4(c[0], av[0], b[p].x, sfa[0], sc & 0xFFu);
        mma4(c[0], av[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
        mma4(c[1], av[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
        mma4(c[1], av[1], b[p].w, sfa[1], sc >> 24);
      }, cmp);
    } else {
      const int qq = q - nr;
      slot = U.n;
      col = 16 * (qq / 2) + 8 * (qq & 1);
      const uint8_t* arow =
          a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
      const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow, srow, p, live, odd);
        mma8(c[0], av, sfa, b[p], __shfl_sync(~0u, x, p), lo);
      }
    }
    if (live) {
      __nv_bfloat16* o = outs + ((size_t)slot * M + g) * (16 * R) + col + 2 * t;
      o[0] = __float2bfloat16_rn(c[0][0]);
      o[1] = __float2bfloat16_rn(c[0][1]);
      if (q < nr || sh4) {
        o[8] = __float2bfloat16_rn(c[1][0]);
        o[9] = __float2bfloat16_rn(c[1][1]);
      }
    }
  };
  auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* sr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p)
        b[p] = ldg_stream128(w + p * 512), s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };
  auto comp = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q) {
    float c[2][4] = {};
    int slot, col;
    if (q < nr || sh4) {
      const bool is_sh = q >= nr;
      const int u = is_sh ? 0 : q / R;
      slot = is_sh ? U.n : u;
      col = 16 * (is_sh ? (q - nr) : (q % R));
      const uint8_t* arow = a.hq + ((size_t)(is_sh ? kSlotSh : u) * kMaxRows + (live ? g : 0)) * kInter + 8 * t;
      const uint8_t* srow = a.hs + ((size_t)(is_sh ? kSlotSh : u) * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow, srow, p, live, odd);
        mma4(c[0], av[0], b[p].x, sfa[0], s[p] & 0xFFu);
        mma4(c[0], av[1], b[p].y, sfa[1], (s[p] >> 8) & 0xFFu);
        mma4(c[1], av[0], b[p].z, sfa[0], (s[p] >> 16) & 0xFFu);
        mma4(c[1], av[1], b[p].w, sfa[1], s[p] >> 24);
      }
    } else {
      const int qq = q - nr;
      slot = U.n;
      col = 16 * (qq / 2) + 8 * (qq & 1);
      const uint8_t* arow =
          a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
      const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow, srow, p, live, odd);
        mma8(c[0], av, sfa, b[p], s[p], lo);
      }
    }
    if (live) {
      __nv_bfloat16* o = outs + ((size_t)slot * M + g) * (16 * R) + col + 2 * t;
      o[0] = __float2bfloat16_rn(c[0][0]);
      o[1] = __float2bfloat16_rn(c[0][1]);
      if (q < nr || sh4) {
        o[8] = __float2bfloat16_rn(c[1][0]);
        o[9] = __float2bfloat16_rn(c[1][1]);
      }
    }
  };

  uint4 ba[kP2], bb[kP2];
  int q = warp;
  if constexpr (CS) {
    uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
    if (q < nunits) load_cs(ba, xa, ya, q);
    pdl_wait();
    pdl_launch_dependents();
    for (; q < nunits; q += 2 * W) {
      if (q + W < nunits) load_cs(bb, xb, yb, q + W);
      comp_cs(ba, xa, ya, q);
      if (q + W >= nunits) break;
      if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
      comp_cs(bb, xb, yb, q + W);
    }
  } else {
    uint32_t sa[kP2], sb[kP2];
    if (q < nunits) load(ba, sa, q);
    pdl_wait();
    pdl_launch_dependents();
    for (; q < nunits; q += 2 * W) {
      if (q + W < nunits) load(bb, sb, q + W);
      comp(ba, sa, q);
      if (q + W >= nunits) break;
      if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
      comp(bb, sb, q + W);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < M * 16 * R; i += blockDim.x) {
    const int m = i / (16 * R), r = i % (16 * R);
    float v = 0.f;
    for (int u = 0; u < U.n; ++u)
      if (U.rows[u] >> m & 1) v += __bfloat162float(outs[((size_t)u * M + m) * (16 * R) + r]);
    v += __bfloat162float(outs[((size_t)U.n * M + m) * (16 * R) + r]);
    a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
  }
}


// Slim union for compact (K+1)-slot single-fold moe_down (K=6 main model, K=3 DSpark top-3):
// omits rw/sel_id/sel_w/cmask and computes ascending expert-ID slot ordinal[u][m] in 0..K-1.
// Safely skips pruned lanes (id < 0 or w <= 0 when pruning active).
template <int RB, int K = kTopK>
struct UnionDown {
  int n;
  int id[RB * K];
  uint32_t rows[RB * K];
  uint8_t ordinal[RB * K][RB];
  uint32_t mask[kMaskWords];
  int pre[kMaskWords];
  int16_t row_ids[RB][K];
};

template <int RB, int K = kTopK>
__device__ void build_union_down(UnionDown<RB, K>& U, const Params& a, int M) {
  const int tid = threadIdx.x, ne = M * K;
  if (tid < kMaskWords) U.mask[tid] = 0;
  if (tid < RB * K) U.rows[tid] = 0;
  __syncthreads();
  int id = -1;
  bool keep = false;
  if (tid < ne) {
    const int m = tid / K, k = tid % K;
    id = __ldcg(a.idx + m * kTopK + k);
    const float w = a.wts ? __ldcg(a.wts + m * kTopK + k) : 1.f;
    keep = (id >= 0) && ((!(a.prune_tau > 0.f) && !(a.sing_tau > 0.f)) || (w > 0.f));
    U.row_ids[m][k] = keep ? (int16_t)id : (int16_t)32767;
    if (keep) atomicOr(&U.mask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  if (tid < 32) {
    int c = tid < kMaskWords ? __popc(U.mask[tid]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < kMaskWords) U.pre[tid] = incl - c;
    if (tid == 31) U.n = incl;
  }
  __syncthreads();
  if (tid < ne && keep) {
    const int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = tid / K;
    U.id[r] = id;
    atomicOr(&U.rows[r], 1u << m);
    int ord = 0;
#pragma unroll
    for (int j = 0; j < K; ++j) ord += ((int)U.row_ids[m][j] < id);
    U.ordinal[r][m] = (uint8_t)ord;
  }
  __syncthreads();
  // Wave 21B (DSGB10_LPT_UP=1): exact matching LPT permutation on UnionDown (U.id, U.rows, U.ordinal).
  // Every row's ascending-ID ordinal slot 0..K-1 travels with its expert -> guaranteed 0-ULP bit-exact.
  if (a.lpt_up && U.n > 1) {
    const int n = U.n;
    int pos = 0, my_id = 0;
    uint32_t my_rows = 0, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    if (tid < n) {
      my_id = U.id[tid];
      my_rows = U.rows[tid];
      const int my_c = __popc(my_rows);
      for (int v = 0; v < n; ++v) {
        const int cv = __popc(U.rows[v]);
        pos += (cv > my_c) || (cv == my_c && v < tid);
      }
      o0 = (uint32_t)U.ordinal[tid][0] | ((uint32_t)U.ordinal[tid][1] << 8) |
           ((uint32_t)U.ordinal[tid][2] << 16) | ((uint32_t)U.ordinal[tid][3] << 24);
      o1 = (uint32_t)U.ordinal[tid][4] | ((uint32_t)U.ordinal[tid][5] << 8) |
           ((uint32_t)U.ordinal[tid][6] << 16) | ((uint32_t)U.ordinal[tid][7] << 24);
      if constexpr (RB > 8) {
        o2 = (uint32_t)U.ordinal[tid][8] | ((uint32_t)U.ordinal[tid][9] << 8) |
             ((uint32_t)U.ordinal[tid][10] << 16) | ((uint32_t)U.ordinal[tid][11] << 24);
        o3 = (uint32_t)U.ordinal[tid][12] | ((uint32_t)U.ordinal[tid][13] << 8) |
             ((uint32_t)U.ordinal[tid][14] << 16) | ((uint32_t)U.ordinal[tid][15] << 24);
      }
    }
    __syncthreads();
    if (tid < n) {
      U.id[pos] = my_id;
      U.rows[pos] = my_rows;
      U.ordinal[pos][0] = (uint8_t)(o0 & 0xFFu);
      U.ordinal[pos][1] = (uint8_t)((o0 >> 8) & 0xFFu);
      U.ordinal[pos][2] = (uint8_t)((o0 >> 16) & 0xFFu);
      U.ordinal[pos][3] = (uint8_t)(o0 >> 24);
      U.ordinal[pos][4] = (uint8_t)(o1 & 0xFFu);
      U.ordinal[pos][5] = (uint8_t)((o1 >> 8) & 0xFFu);
      U.ordinal[pos][6] = (uint8_t)((o1 >> 16) & 0xFFu);
      U.ordinal[pos][7] = (uint8_t)(o1 >> 24);
      if constexpr (RB > 8) {
        U.ordinal[pos][8] = (uint8_t)(o2 & 0xFFu);
        U.ordinal[pos][9] = (uint8_t)((o2 >> 8) & 0xFFu);
        U.ordinal[pos][10] = (uint8_t)((o2 >> 16) & 0xFFu);
        U.ordinal[pos][11] = (uint8_t)(o2 >> 24);
        U.ordinal[pos][12] = (uint8_t)(o3 & 0xFFu);
        U.ordinal[pos][13] = (uint8_t)((o3 >> 8) & 0xFFu);
        U.ordinal[pos][14] = (uint8_t)((o3 >> 16) & 0xFFu);
        U.ordinal[pos][15] = (uint8_t)(o3 >> 24);
      }
    }
    __syncthreads();
  }
}

// MXFP4-aware compact (K+1)-slot single-fold moe_down for M <= 8 (K=6 main model, K=3 DSpark top-3):
// static [8][K+1][16R+2] SMEM (~4-7 KB vs up to 50 KB dynamic), sh4 + sh_c2 support, live_u gated loads,
// zero-initialized slots for pruned-lane safety, and unrolled (K+1)-term ascending-ID fold.
template <int W, int R, bool CS = false, int K = kTopK, bool WaitPdlFirst = false, int MinCtas = 1, bool Compact = false, bool PostK = false>
__global__ void __launch_bounds__(32 * W, MinCtas) k_moe_down_compact(Params a) {
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;
  constexpr int kCols = 16 * R, kStride = kCols + 2;
  __shared__ __align__(16) __nv_bfloat16 outs[kLowRows][K + 1][kStride];
  __shared__ UnionDown<kLowRows, K> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  constexpr bool kOverlap = (kT2 % R) != 0;
  constexpr int kLastCta = (kT2 + R - 1) / R - 1;
  constexpr int kOverlapCols = kOverlap ? (kLastCta * R - (kT2 - R)) * 16 : 0;
  const int tile0 = kOverlap ? min(int(blockIdx.x) * R, kT2 - R) : int(blockIdx.x) * R;
  for (int i = threadIdx.x; i < M * K * kCols; i += blockDim.x) {
    const int m = i / (K * kCols), rem = i - m * (K * kCols), s = rem / kCols, r = rem - s * kCols;
    outs[m][s][r] = __float2bfloat16_rn(0.f);
  }
  if constexpr (WaitPdlFirst) {
    pdl_wait();
    if constexpr (!PostK) pdl_launch_dependents();  // k_moe_down_compact WaitPdlFirst
  }
  build_union_down<kLowRows, K>(U, a, M);
  const bool sh4 = a.w.sh_w2_4 != nullptr;
  const int nr = U.n * R, nunits = nr + (sh4 ? R : 2 * R);

  auto q_div = [](int qv) -> int {
    if constexpr (R == 4) return qv >> 2;
    else if constexpr (R == 2) return qv >> 1;
    else if constexpr (R == 1) return qv;
    else return qv / R;
  };
  auto q_mod = [](int qv) -> int {
    if constexpr (R == 4) return qv & 3;
    else if constexpr (R == 2) return qv & 1;
    else if constexpr (R == 1) return 0;
    else return qv % R;
  };
  __shared__ uint32_t sfl[CS ? (kLowRows * K + 1) * R : 1];
  if constexpr (CS) {
    const int nfl = nr + (sh4 ? R : 0);
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr)
        sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q_div(q)] * kT2 + tile0 + q_mod(q)) * kB2 + kP2);
      else
        sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }
  auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
    if (q < nr) {
      const int u = q_div(q), tile = tile0 + q_mod(q);
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      const uint8_t* raw_s = Compact ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32));
      code_load_down_t<Compact>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[q], lane, x, y);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32), sfl[q], lane, x, y);
    } else {
      const int qq = q - nr, tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile >> 1) * kKB2) + min(lane, kP2 - 1));
    }
  };
  auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q) {
    float c[2][4] = {};
    if (q < nr || sh4) {
      const bool sh = q >= nr;
      const int u = sh ? 0 : q_div(q);
      const int rem = sh ? (q - nr) : q_mod(q);
      const int col = 16 * rem;
      const bool live_u = sh ? live : (((U.rows[u] >> g) & 1u) != 0);
      const int slot = sh ? kSlotSh : u;
      const uint8_t* arow = a.hq + ((size_t)slot * kMaxRows + (live_u ? g : 0)) * kInter + 8 * t;
      const uint8_t* srow = a.hs + ((size_t)slot * kMaxRows + (live_u ? g : 0)) * kJB;
      const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
      const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)(tile0 + rem) * (kP2 * 32))
                                : (Compact ? a.w.s2 : (a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)(tile0 + rem) * (kP2 * 32)));
      auto mma_step = [&](int p, uint32_t sc) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow, srow, p, live_u, odd);
        mma4(c[0], av[0], b[p].x, sfa[0], sc & 0xFFu);
        mma4(c[0], av[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
        mma4(c[1], av[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
        mma4(c[1], av[1], b[p].w, sfa[1], sc >> 24);
      };
      if (sh)
        code_steps_down_t<false>(sfl[q], x, y, g, base4, raw_s, mma_step);
      else
        code_steps_down_t<Compact>(sfl[q], x, y, g, base4, raw_s, mma_step);
      if (live_u) {
        __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col + 2 * t];
        *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
        *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
      }
    } else {
      const int qq = q - nr, col = 16 * (qq >> 1) + 8 * (qq & 1);
      const uint8_t* arow = a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
      const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow, srow, p, live, odd);
        mma8(c[0], av, sfa, b[p], __shfl_sync(~0u, x, p), lo);
      }
      if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col + 2 * t]) = pack_bf16x2(c[0][0], c[0][1]);
    }
  };
  auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
    if (q < nr) {
      const int u = q_div(q), tile = tile0 + q_mod(q);
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* sr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
    } else {
      const int qq = q - nr, tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p)
        b[p] = ldg_stream128(w + p * 512), s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };
  auto comp = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q) {
    float c[2][4] = {};
    if (q < nr || sh4) {
      const bool sh = q >= nr;
      const int u = sh ? 0 : q_div(q);
      const int col = 16 * (sh ? (q - nr) : q_mod(q));
      const bool live_u = sh ? live : (((U.rows[u] >> g) & 1u) != 0);
      const int slot = sh ? kSlotSh : u;
      const uint8_t* arow = a.hq + ((size_t)slot * kMaxRows + (live_u ? g : 0)) * kInter + 8 * t;
      const uint8_t* srow = a.hs + ((size_t)slot * kMaxRows + (live_u ? g : 0)) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow, srow, p, live_u, odd);
        mma4(c[0], av[0], b[p].x, sfa[0], s[p] & 0xFFu);
        mma4(c[0], av[1], b[p].y, sfa[1], (s[p] >> 8) & 0xFFu);
        mma4(c[1], av[0], b[p].z, sfa[0], (s[p] >> 16) & 0xFFu);
        mma4(c[1], av[1], b[p].w, sfa[1], s[p] >> 24);
      }
      if (live_u) {
        __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col + 2 * t];
        *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
        *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
      }
    } else {
      const int qq = q - nr, col = 16 * (qq / 2) + 8 * (qq & 1);
      const uint8_t* arow = a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
      const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow, srow, p, live, odd);
        mma8(c[0], av, sfa, b[p], s[p], lo);
      }
      if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col + 2 * t]) = pack_bf16x2(c[0][0], c[0][1]);
    }
  };

  uint4 ba[kP2], bb[kP2];
  int q = warp;
  if constexpr (CS) {
    uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
    if (q < nunits) load_cs(ba, xa, ya, q);
    if constexpr (!WaitPdlFirst) { pdl_wait(); if constexpr (!PostK) pdl_launch_dependents(); }
    for (; q < nunits; q += 2 * W) {
      if (q + W < nunits) load_cs(bb, xb, yb, q + W);
      comp_cs(ba, xa, ya, q);
      if (q + W >= nunits) break;
      if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
      comp_cs(bb, xb, yb, q + W);
    }
  } else {
    uint32_t sa[kP2], sb[kP2];
    if (q < nunits) load(ba, sa, q);
    if constexpr (!WaitPdlFirst) { pdl_wait(); if constexpr (!PostK) pdl_launch_dependents(); }
    for (; q < nunits; q += 2 * W) {
      if (q + W < nunits) load(bb, sb, q + W);
      comp(ba, sa, q);
      if (q + W >= nunits) break;
      if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
      comp(bb, sb, q + W);
    }
  }
  __syncthreads();
  if constexpr (PostK) pdl_launch_dependents();  // k_moe_down_compact PostK
  for (int i = threadIdx.x; i < M * kCols; i += blockDim.x) {
    const int m = i / kCols, r = i % kCols;
    if constexpr (kOverlap) {
      if (int(blockIdx.x) == kLastCta && r < kOverlapCols) continue;
    }
    float v = 0.f;
#pragma unroll
    for (int s = 0; s <= K; ++s) v += __bfloat162float(outs[m][s][r]);
    a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
  }
}

// Mega10C DSGB10_MOE_DOWN_R8_2CTA=1: sibling Sh4-specialized W=8, R=2 (256t, 32 cols/CTA, SMEM ~5.8 KB,
// __launch_bounds__(256, 2) -> 2 CTAs/SM = 96 CTAs/wave on 48 SMs, REG<=128, STACK:0 for both CS=true and CS=false).
// Replaces ba[9], bb[9] (72 regs) + sa[9], sb[9] (18 regs) with 3-step rolling pipeline bw[3] (12 regs) + sw[3] (3 regs)
// across p = 0..8 in exact ascending order, and runs persistently over nblks = kDim/(16*R) = 160 R=2 blocks with single
// build_union_down per CTA: identical 8 warps/32 cols and ascending s=0..K fold (100% 0-ULP), cuts SM imbalance 2.0x -> 1.33x.
template <int W, int R, bool CS = false, int K = kTopK, bool WaitPdlFirst = false, bool Sh4 = true, bool Compact = false, bool PostK = false>
__global__ void __launch_bounds__(32 * W, 2) k_moe_down_compact_2cta(Params a) {
  static_assert(W <= 8, "k_moe_down_compact_2cta requires W <= 8 (<=256 threads for 2 CTAs/SM)");
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;
  constexpr int kCols = 16 * R, kStride = kCols + 2;
  constexpr int nblks = kDim / 16 / R;
  __shared__ __align__(16) __nv_bfloat16 outs[kLowRows][K + 1][kStride];
  __shared__ UnionDown<kLowRows, K> U;
  __shared__ uint32_t sfl[CS ? (kLowRows * K + 1) * R : 1];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1;
  const uint64_t wpol = w35_l2_pol(a.weight_ef);

  if constexpr (WaitPdlFirst) {
    pdl_wait();
    if constexpr (!PostK) pdl_launch_dependents();  // k_moe_down_compact_2cta WaitPdlFirst
  }
  build_union_down<kLowRows, K>(U, a, M);
  const int nr = U.n * R, nunits = nr + (Sh4 ? R : 2 * R);

  auto q_div = [](int qv) -> int {
    if constexpr (R == 4) return qv >> 2;
    else if constexpr (R == 2) return qv >> 1;
    else if constexpr (R == 1) return qv;
    else return qv / R;
  };
  auto q_mod = [](int qv) -> int {
    if constexpr (R == 4) return qv & 3;
    else if constexpr (R == 2) return qv & 1;
    else if constexpr (R == 1) return 0;
    else return qv % R;
  };

  if constexpr (!WaitPdlFirst) {
    if ((int)blockIdx.x < nblks && warp < nr && (lane & 7) == 0) {
      const int tile0_first = (int)blockIdx.x * R;
      const uint8_t* wp = a.w.w2 + (size_t)U.id[q_div(warp)] * kW2 +
                          (size_t)(tile0_first + q_mod(warp)) * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < 3; ++p) asm volatile("prefetch.global.L2 [%0];" ::"l"(wp + p * 512));
    }
    pdl_wait();
    if constexpr (!PostK) pdl_launch_dependents();  // k_moe_down_compact_2cta !WaitPdlFirst
  }

#pragma unroll 1
  for (int blk = (int)blockIdx.x; blk < nblks; blk += (int)gridDim.x) {
    const int tile0 = blk * R;
    for (int i = threadIdx.x; i < M * K * kCols; i += blockDim.x) {
      const int m = i / (K * kCols), rem = i - m * (K * kCols), s = rem / kCols, r = rem - s * kCols;
      outs[m][s][r] = __float2bfloat16_rn(0.f);
    }
    if constexpr (CS) {
      const int nfl = nr + (Sh4 ? R : 0);
#pragma unroll 1
      for (int q = warp + W * lane; q < nfl; q += 32 * W) {
        if (q < nr)
          sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q_div(q)] * kT2 + tile0 + q_mod(q)) * kB2 + kP2);
        else if constexpr (Sh4)
          sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
      }
    }
    __syncthreads();

#pragma unroll 1
    for (int q = warp; q < nunits; q += W) {
      float c[2][4] = {};
      if (!Sh4 && q >= nr) {
        if constexpr (!Sh4) {
          const bool lo = t < 2;
          const int qq = q - nr, tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
          const int col = 16 * (qq >> 1) + 8 * (qq & 1) + 2 * t;
          const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
          const uint8_t* sr = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
          uint4 bw[3];
          bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
          bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
          bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
          const uint32_t xs = __ldg(reinterpret_cast<const uint16_t*>(sr) + min(lane, kP2 - 1));
          const uint8_t* arow = a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
          const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = bw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag(av, sfa, arow, srow, p, live, odd);
            mma8(c[0], av, sfa, wv, __shfl_sync(~0u, xs, p), lo);
            if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          }
          if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col]) = pack_bf16x2(c[0][0], c[0][1]);
        }
      } else {
        const bool sh = Sh4 ? (q >= nr) : false;
        const int u = sh ? 0 : q_div(q);
        const int rem = sh ? (q - nr) : q_mod(q);
        const int tile = tile0 + rem;
        const int col = 16 * rem + 2 * t;
        const size_t e = sh ? 0 : (size_t)U.id[u];
        const uint8_t* w = (sh ? a.w.sh_w2_4 : (a.w.w2 + e * kW2)) + (size_t)tile * (kP2 * 512) + lane * 16;
        const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                                  : ((CS && Compact) ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32)));
        uint4 bw[3];
        bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
        bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
        bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
        [[maybe_unused]] uint32_t xc = 0, yc = 0;
        [[maybe_unused]] uint32_t sw[CS ? 1 : 3];
        if constexpr (CS) {
          if constexpr (Compact) {
            if (sh)
              code_load_down_pol<false>(a.w.sh_c2.code + (size_t)tile * kB2, raw_s, sfl[q], lane, xc, yc, wpol);
            else
              code_load_down_pol<true>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[q], lane, xc, yc, wpol);
          } else {
            const uint32_t* cblk = sh ? (a.w.sh_c2.code + (size_t)tile * kB2)
                                      : (a.w.c2.code + (e * kT2 + tile) * kB2);
            code_load_down_pol<false>(cblk, raw_s, sfl[q], lane, xc, yc, wpol);
          }
        } else {
          const uint8_t* sr = raw_s + g * 4;
          sw[0] = ldg_stream32_pol(sr + 0 * 32, wpol);
          sw[1] = ldg_stream32_pol(sr + 1 * 32, wpol);
          sw[2] = ldg_stream32_pol(sr + 2 * 32, wpol);
        }
        const bool live_u = sh ? live : (((U.rows[u] >> g) & 1u) != 0);
        const int slot = sh ? kSlotSh : u;
        const uint8_t* arow = a.hq + ((size_t)slot * kMaxRows + (live_u ? g : 0)) * kInter + 8 * t;
        const uint8_t* srow = a.hs + ((size_t)slot * kMaxRows + (live_u ? g : 0)) * kJB;
        if constexpr (CS) {
          const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
          auto mma_step = [&](int p, uint32_t sc) {
            const uint4 wv = bw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag(av, sfa, arow, srow, p, live_u, odd);
            mma4(c[0], av[0], wv.x, sfa[0], sc & 0xFFu);
            mma4(c[0], av[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[1], av[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[1], av[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          };
          if constexpr (!Compact)
            code_steps_down_t<false>(sfl[q], xc, yc, g, base4, raw_s, mma_step);
          else if constexpr (!Sh4)
            code_steps_down_t<true>(sfl[q], xc, yc, g, base4, raw_s, mma_step);
          else
            code_steps_down(sfl[q], xc, yc, g, base4, raw_s, mma_step, !sh);
        } else {
          const uint8_t* sr = raw_s + g * 4;
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = bw[p % 3];
            const uint32_t sc = sw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag(av, sfa, arow, srow, p, live_u, odd);
            mma4(c[0], av[0], wv.x, sfa[0], sc & 0xFFu);
            mma4(c[0], av[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[1], av[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[1], av[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) {
              bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
              sw[p % 3] = ldg_stream32_pol(sr + (p + 3) * 32, wpol);
            }
          }
        }
        if (live_u) {
          __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col];
          *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
          *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
        }
      }
    }
    __syncthreads();
    if constexpr (PostK) {
      if (blk + (int)gridDim.x >= nblks) pdl_launch_dependents();  // k_moe_down_compact_2cta PostK
    }
    for (int i = threadIdx.x; i < M * kCols; i += blockDim.x) {
      const int m = i / kCols, r = i % kCols;
      float v = 0.f;
#pragma unroll
      for (int s = 0; s <= K; ++s) v += __bfloat162float(outs[m][s][r]);
      a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
    }
    if (blk + (int)gridDim.x < nblks) __syncthreads();
  }
  if constexpr (PostK) {
    if ((int)blockIdx.x >= nblks) pdl_launch_dependents();
  }
}  // end k_moe_down_compact_2cta

// DSGB10_WAVE48_MOEDN=1: 48-CTA persistent 2-pass contiguous tile-partitioned compact moe_down (M <= 8).
// Partitions kT2=320 16-col tiles across gridDim.x (=48) CTAs: 32 CTAs take 4+3=7 tiles, 16 CTAs take 4+2=6 tiles.
// SM efficiency: 83.33% -> 95.24%; build_union_down runs ONCE per CTA (-40%); zero integer division; 100% 0-ULP!
template <int W, int R, bool CS = false, int K = kTopK, bool WaitPdlFirst = true>
__global__ void __launch_bounds__(32 * W) k_moe_down_compact_p(Params a) {
  static_assert(R <= 4 && WaitPdlFirst, "k_moe_down_compact_p expects R <= 4 and WaitPdlFirst");
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;
  constexpr int kCols = 16 * R, kStride = kCols + 2;
  __shared__ __align__(16) __nv_bfloat16 outs[kLowRows][K + 1][kStride];
  __shared__ UnionDown<kLowRows, K> U;
  __shared__ uint32_t sfl[CS ? (kLowRows * K + 1) * R : 1];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  for (int i = threadIdx.x; i < M * K * kCols; i += blockDim.x) {
    const int m = i / (K * kCols), rem = i - m * (K * kCols), s = rem / kCols, r = rem - s * kCols;
    outs[m][s][r] = __float2bfloat16_rn(0.f);
  }
  pdl_wait();
  pdl_launch_dependents();
  build_union_down<kLowRows, K>(U, a, M);
  const bool sh4 = a.w.sh_w2_4 != nullptr;
  const int t_beg = (kT2 * (int)blockIdx.x) / (int)gridDim.x;
  const int t_end = (kT2 * ((int)blockIdx.x + 1)) / (int)gridDim.x;

  uint4 ba[kP2], bb[kP2];
  for (int tile0 = t_beg; tile0 < t_end; tile0 += R) {
    const int r_cnt = min(R, t_end - tile0);
    const int kColsPass = 16 * r_cnt;
    const uint32_t inv_r = (r_cnt == 4) ? 16384u : (r_cnt == 3) ? 21846u : (r_cnt == 2) ? 32768u : 65536u;
    const int nr = U.n * r_cnt, nunits = nr + (sh4 ? r_cnt : 2 * r_cnt);

    if constexpr (CS) {
      const int nfl = nr + (sh4 ? r_cnt : 0);
#pragma unroll 1
      for (int q = warp + W * lane; q < nfl; q += 32 * W) {
        if (q < nr) {
          const int u = (int)(((uint32_t)q * inv_r) >> 16), rem = q - u * r_cnt;
          sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[u] * kT2 + tile0 + rem) * kB2 + kP2);
        } else {
          sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
        }
      }
      __syncwarp();
    }
    auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
      if (q < nr) {
        const int u = (int)(((uint32_t)q * inv_r) >> 16), tile = tile0 + (q - u * r_cnt);
        const size_t e = U.id[u];
        const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
        const bool cmp = a.w.c2.compact != 0;
        const uint8_t* raw_s = cmp ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32));
        code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[q], lane, x, y, cmp);
      } else if (sh4) {
        const int tile = tile0 + (q - nr);
        const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
        code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32), sfl[q], lane, x, y);
      } else {
        const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
        const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
        x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
      }
    };
    auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q) {
      float c[2][4] = {};
      if (q < nr || sh4) {
        const bool sh = q >= nr;
        const bool cmp = !sh && a.w.c2.compact;
        const int u = sh ? 0 : (int)(((uint32_t)q * inv_r) >> 16);
        const int rem = sh ? (q - nr) : (q - u * r_cnt);
        const int col = 16 * rem;
        const bool live_u = sh ? live : (((U.rows[u] >> g) & 1u) != 0);
        const int slot = sh ? kSlotSh : u;
        const uint8_t* arow = a.hq + ((size_t)slot * kMaxRows + (live_u ? g : 0)) * kInter + 8 * t;
        const uint8_t* srow = a.hs + ((size_t)slot * kMaxRows + (live_u ? g : 0)) * kJB;
        const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
        const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)(tile0 + rem) * (kP2 * 32))
                                  : (cmp ? a.w.s2 : (a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)(tile0 + rem) * (kP2 * 32)));
        code_steps_down(sfl[q], x, y, g, base4, raw_s, [&](int p, uint32_t sc) {
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live_u, odd);
          mma4(c[0], av[0], b[p].x, sfa[0], sc & 0xFFu);
          mma4(c[0], av[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
          mma4(c[1], av[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
          mma4(c[1], av[1], b[p].w, sfa[1], sc >> 24);
        }, cmp);
        if (live_u) {
          __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col + 2 * t];
          *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
          *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
        }
      } else {
        const int qq = q - nr, col = 16 * (qq / 2) + 8 * (qq & 1);
        const uint8_t* arow = a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live, odd);
          mma8(c[0], av, sfa, b[p], __shfl_sync(~0u, x, p), lo);
        }
        if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col + 2 * t]) = pack_bf16x2(c[0][0], c[0][1]);
      }
    };
    auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
      if (q < nr) {
        const int u = (int)(((uint32_t)q * inv_r) >> 16), tile = tile0 + (q - u * r_cnt);
        const size_t e = U.id[u];
        const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
        const uint8_t* sr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
      } else if (sh4) {
        const int tile = tile0 + (q - nr);
        const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
        const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
      } else {
        const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
        const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
        const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
        for (int p = 0; p < kP2; ++p)
          b[p] = ldg_stream128(w + p * 512), s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
      }
    };
    auto comp = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q) {
      float c[2][4] = {};
      if (q < nr || sh4) {
        const bool sh = q >= nr;
        const int u = sh ? 0 : (int)(((uint32_t)q * inv_r) >> 16);
        const int rem = sh ? (q - nr) : (q - u * r_cnt);
        const int col = 16 * rem;
        const bool live_u = sh ? live : (((U.rows[u] >> g) & 1u) != 0);
        const int slot = sh ? kSlotSh : u;
        const uint8_t* arow = a.hq + ((size_t)slot * kMaxRows + (live_u ? g : 0)) * kInter + 8 * t;
        const uint8_t* srow = a.hs + ((size_t)slot * kMaxRows + (live_u ? g : 0)) * kJB;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live_u, odd);
          mma4(c[0], av[0], b[p].x, sfa[0], s[p] & 0xFFu);
          mma4(c[0], av[1], b[p].y, sfa[1], (s[p] >> 8) & 0xFFu);
          mma4(c[1], av[0], b[p].z, sfa[0], (s[p] >> 16) & 0xFFu);
          mma4(c[1], av[1], b[p].w, sfa[1], s[p] >> 24);
        }
        if (live_u) {
          __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col + 2 * t];
          *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
          *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
        }
      } else {
        const int qq = q - nr, col = 16 * (qq / 2) + 8 * (qq & 1);
        const uint8_t* arow = a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live, odd);
          mma8(c[0], av, sfa, b[p], s[p], lo);
        }
        if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col + 2 * t]) = pack_bf16x2(c[0][0], c[0][1]);
      }
    };

    int q = warp;
    if constexpr (CS) {
      uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
      if (q < nunits) load_cs(ba, xa, ya, q);
      for (; q < nunits; q += 2 * W) {
        if (q + W < nunits) load_cs(bb, xb, yb, q + W);
        comp_cs(ba, xa, ya, q);
        if (q + W >= nunits) break;
        if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
        comp_cs(bb, xb, yb, q + W);
      }
    } else {
      uint32_t sa[kP2], sb[kP2];
      if (q < nunits) load(ba, sa, q);
      for (; q < nunits; q += 2 * W) {
        if (q + W < nunits) load(bb, sb, q + W);
        comp(ba, sa, q);
        if (q + W >= nunits) break;
        if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
        comp(bb, sb, q + W);
      }
    }
    __syncthreads();
    const bool more = (tile0 + R < t_end);
    for (int i = threadIdx.x; i < M * kColsPass; i += blockDim.x) {
      const int m = (int)(((uint32_t)(i >> 4) * inv_r) >> 16), r = i - m * kColsPass;
      float v = 0.f;
#pragma unroll
      for (int s = 0; s <= K; ++s) v += __bfloat162float(outs[m][s][r]);
      a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
      if (more) {
#pragma unroll
        for (int s = 0; s < K; ++s) outs[m][s][r] = __float2bfloat16_rn(0.f);
      }
    }
    if (more) __syncthreads();
  }
}


// MXFP4-aware compact (K+1)-slot single-fold moe_down for M = 9..16 (K=6 main model, K=3 DSpark top-3):
// replaces round-buffered outs[2][W][RB][16] (~37 syncthreads+fold passes) with static [16][K+1][16R+2] (~15 KB SMEM),
// asynchronous barrier-free warp streaming, sh4 + sh_c2 support, live_u/live2_u activation gating,
// pruned-lane zero-init safety, and 1 single unrolled (K+1)-term fold.
template <int W, int R, bool CS = false, int K = kTopK, bool WaitPdlFirst = false, int MinBlocks = 1, bool Compact = false>
__global__ void __launch_bounds__(32 * W, MinBlocks) k_moe_down_r16_compact(Params a) {
  constexpr int RB = kMaxRows, kCols = 16 * R, kStride = kCols + 2;
  __shared__ __align__(16) __nv_bfloat16 outs[RB][K + 1][kStride];
  __shared__ UnionDown<RB, K> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1, lo = t < 2, slive = odd ? live2 : live;
  constexpr bool kOverlap = (kT2 % R) != 0;
  constexpr int kLastCta = (kT2 + R - 1) / R - 1;
  constexpr int kOverlapCols = kOverlap ? (kLastCta * R - (kT2 - R)) * 16 : 0;
  const int tile0 = kOverlap ? min(int(blockIdx.x) * R, kT2 - R) : (a.tile_off + int(blockIdx.x) * R);
  for (int i = threadIdx.x; i < M * K * kCols; i += blockDim.x) {
    const int m = i / (K * kCols), rem = i - m * (K * kCols), s = rem / kCols, r = rem - s * kCols;
    outs[m][s][r] = __float2bfloat16_rn(0.f);
  }
  if constexpr (WaitPdlFirst) {
    pdl_wait();
    pdl_launch_dependents();
  }
  build_union_down<RB, K>(U, a, M);
  const bool sh4 = a.w.sh_w2_4 != nullptr;
  const int nr = U.n * R, nunits = nr + (sh4 ? R : 2 * R);
  auto q_div = [](int qv) -> int {
    if constexpr (R == 4) return qv >> 2;
    else if constexpr (R == 2) return qv >> 1;
    else if constexpr (R == 1) return qv;
    else return qv / R;
  };
  auto q_mod = [](int qv) -> int {
    if constexpr (R == 4) return qv & 3;
    else if constexpr (R == 2) return qv & 1;
    else if constexpr (R == 1) return 0;
    else return qv % R;
  };

  __shared__ uint32_t sfl[CS ? (RB * K + 1) * R : 1];
  if constexpr (CS) {
    const int nfl = nr + (sh4 ? R : 0);
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr)
        sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q_div(q)] * kT2 + tile0 + q_mod(q)) * kB2 + kP2);
      else
        sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }
  auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
    if (q < nr) {
      const int u = q_div(q), tile = tile0 + q_mod(q);
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* sr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
    } else {
      const int qq = q - nr, tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p)
        b[p] = ldg_stream128(w + p * 512), s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };
  auto comp = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q) {
    float c[2][4] = {};
    if (q < nr || sh4) {
      const bool sh = q >= nr;
      const int u = sh ? 0 : q_div(q);
      const int col = 16 * (sh ? (q - nr) : q_mod(q)) + 2 * t;
      const uint32_t rmask = sh ? 0xFFFFu : U.rows[u];
      const bool live_u = sh ? live : (((rmask >> g) & 1u) != 0);
      const bool live2_u = sh ? live2 : (((rmask >> (g + 8)) & 1u) != 0);
      const bool slive_u = odd ? live2_u : live_u;
      const int slot = sh ? RB * kTopK : u;
      const uint8_t* base = a.hq + (size_t)slot * RB * kInter + 8 * t;
      const uint8_t* arow = base + (size_t)(live_u ? g : 0) * kInter;
      const uint8_t* arow2 = base + (size_t)(live2_u ? g + 8 : 0) * kInter;
      const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2_u ? g + 8 : 0) : (live_u ? g : 0))) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live_u, live2_u, slive_u);
        mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], s[p] & 0xFFu);
        mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (s[p] >> 8) & 0xFFu);
        mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (s[p] >> 16) & 0xFFu);
        mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], s[p] >> 24);
      }
      if (live_u) {
        __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col];
        *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
        *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
      }
      if (live2_u) {
        __nv_bfloat16* o = &outs[g + 8][sh ? K : (int)U.ordinal[u][g + 8]][col];
        *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][2], c[0][3]);
        *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][2], c[1][3]);
      }
    } else {
      const int qq = q - nr, col = 16 * (qq / 2) + 8 * (qq & 1) + 2 * t;
      const uint8_t* base = a.hq + (size_t)RB * kTopK * RB * kInter + 16 * (t & 1) + 8 * (t >> 1);
      const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
      const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
      const uint8_t* srowm = a.hs + ((size_t)RB * kTopK * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma8h(c[0], av, av2, sfa, b[p], s[p], lo);
      }
      if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col]) = pack_bf16x2(c[0][0], c[0][1]);
      if (live2) *reinterpret_cast<uint32_t*>(&outs[g + 8][K][col]) = pack_bf16x2(c[0][2], c[0][3]);
    }
  };
  auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
    if (q < nr) {
      const int u = q_div(q), tile = tile0 + q_mod(q);
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      const uint8_t* raw_s = Compact ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32));
      code_load_down_t<Compact>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[q], lane, x, y);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      code_load_down_t<false>(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32), sfl[q], lane, x, y);
    } else {
      const int qq = q - nr, tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile >> 1) * kKB2) + min(lane, kP2 - 1));
    }
  };
  auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q) {
    float c[2][4] = {};
    if (q < nr || sh4) {
      const bool sh = q >= nr;
      const int u = sh ? 0 : q_div(q);
      const int rem = sh ? (q - nr) : q_mod(q);
      const int col = 16 * rem + 2 * t;
      const uint32_t rmask = sh ? 0xFFFFu : U.rows[u];
      const bool live_u = sh ? live : (((rmask >> g) & 1u) != 0);
      const bool live2_u = sh ? live2 : (((rmask >> (g + 8)) & 1u) != 0);
      const bool slive_u = odd ? live2_u : live_u;
      const int slot = sh ? RB * kTopK : u;
      const uint8_t* base = a.hq + (size_t)slot * RB * kInter + 8 * t;
      const uint8_t* arow = base + (size_t)(live_u ? g : 0) * kInter;
      const uint8_t* arow2 = base + (size_t)(live2_u ? g + 8 : 0) * kInter;
      const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2_u ? g + 8 : 0) : (live_u ? g : 0))) * kJB;
      const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
      const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)(tile0 + rem) * (kP2 * 32))
                                : (Compact ? a.w.s2 : (a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)(tile0 + rem) * (kP2 * 32)));
      auto mma_step = [&](int p, uint32_t sc) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live_u, live2_u, slive_u);
        mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], sc & 0xFFu);
        mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
        mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
        mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], sc >> 24);
      };
      if constexpr (!Compact)
        code_steps_down_t<false>(sfl[q], x, y, g, base4, raw_s, mma_step);
      else
        code_steps_down(sfl[q], x, y, g, base4, raw_s, mma_step, !sh);
      if (live_u) {
        __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col];
        *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
        *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
      }
      if (live2_u) {
        __nv_bfloat16* o = &outs[g + 8][sh ? K : (int)U.ordinal[u][g + 8]][col];
        *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][2], c[0][3]);
        *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][2], c[1][3]);
      }
    } else {
      const int qq = q - nr, col = 16 * (qq / 2) + 8 * (qq & 1) + 2 * t;
      const uint8_t* base = a.hq + (size_t)RB * kTopK * RB * kInter + 16 * (t & 1) + 8 * (t >> 1);
      const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
      const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
      const uint8_t* srowm = a.hs + ((size_t)RB * kTopK * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma8h(c[0], av, av2, sfa, b[p], __shfl_sync(~0u, x, p), lo);
      }
      if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col]) = pack_bf16x2(c[0][0], c[0][1]);
      if (live2) *reinterpret_cast<uint32_t*>(&outs[g + 8][K][col]) = pack_bf16x2(c[0][2], c[0][3]);
    }
  };

  uint4 ba[kP2], bb[kP2];
  int q = warp;
  if constexpr (CS) {
    uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
    if (q < nunits) load_cs(ba, xa, ya, q);
    if constexpr (!WaitPdlFirst) { pdl_wait(); pdl_launch_dependents(); }
    for (; q < nunits; q += 2 * W) {
      if (q + W < nunits) load_cs(bb, xb, yb, q + W);
      comp_cs(ba, xa, ya, q);
      if (q + W >= nunits) break;
      if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
      comp_cs(bb, xb, yb, q + W);
    }
  } else {
    uint32_t sa[kP2], sb[kP2];
    if (q < nunits) load(ba, sa, q);
    if constexpr (!WaitPdlFirst) { pdl_wait(); pdl_launch_dependents(); }
    for (; q < nunits; q += 2 * W) {
      if (q + W < nunits) load(bb, sb, q + W);
      comp(ba, sa, q);
      if (q + W >= nunits) break;
      if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
      comp(bb, sb, q + W);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < M * kCols; i += blockDim.x) {
    const int m = i / kCols, r = i % kCols;
    if constexpr (kOverlap) {
      if (int(blockIdx.x) == kLastCta && r < kOverlapCols) continue;
    }
    float v = 0.f;
#pragma unroll
    for (int s = 0; s <= K; ++s) v += __bfloat162float(outs[m][s][r]);
    a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
  }
}

// DSGB10_MOE_DOWN_2CTA: 2-CTA/SM (16 warps/SM, <=128 regs, STACK:0, ~20 KB x 2 = 40 KB SMEM <= 100 KB)
// compact moe_down for M = 9..16. Replaces ba[9], bb[9] (72 regs) + sa[9], sb[9] (18 regs) with a
// 3-step rolling weight pipeline (bw[3] = 12 regs, sw[3] = 3 regs) across p = 0..8 in exact ascending
// order (0-ULP bit-exact), plus compile-time Sh4 specialization. Fits all 80 CTAs in ONE wave on 48 SMs (80 <= 96)!
template <int W, int R, bool CS = false, int K = kTopK, bool WaitPdlFirst = false, bool Sh4 = true, bool Compact = false, bool PostK = false>
__global__ void __launch_bounds__(32 * W, 2) k_moe_down_r16_compact_2cta(Params a) {
  static_assert(W <= 8, "k_moe_down_r16_compact_2cta requires W <= 8 (<=256 threads for 2 CTAs/SM)");
  constexpr int RB = kMaxRows, kCols = 16 * R, kStride = kCols + 2;
  __shared__ __align__(16) __nv_bfloat16 outs[RB][K + 1][kStride];
  __shared__ UnionDown<RB, K> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const uint64_t wpol = w35_l2_pol(a.weight_ef);
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1;
  const int tile0 = a.tile_off + blockIdx.x * R;
  for (int i = threadIdx.x; i < M * K * kCols; i += blockDim.x) {
    const int m = i / (K * kCols), rem = i - m * (K * kCols), s = rem / kCols, r = rem - s * kCols;
    outs[m][s][r] = __float2bfloat16_rn(0.f);
  }
  if constexpr (WaitPdlFirst) {
    pdl_wait();
    if constexpr (!PostK) pdl_launch_dependents();  // k_moe_down_r16_compact_2cta WaitPdlFirst
  }
  build_union_down<RB, K>(U, a, M);
  const int nr = U.n * R, nunits = nr + (Sh4 ? R : 2 * R);
  auto q_div = [](int qv) -> int {
    if constexpr (R == 4) return qv >> 2;
    else if constexpr (R == 2) return qv >> 1;
    else if constexpr (R == 1) return qv;
    else return qv / R;
  };
  auto q_mod = [](int qv) -> int {
    if constexpr (R == 4) return qv & 3;
    else if constexpr (R == 2) return qv & 1;
    else if constexpr (R == 1) return 0;
    else return qv % R;
  };

  __shared__ uint32_t sfl[CS ? (RB * K + 1) * R : 1];
  if constexpr (CS) {
    const int nfl = nr + (Sh4 ? R : 0);
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr) {
        sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q_div(q)] * kT2 + tile0 + q_mod(q)) * kB2 + kP2);
      } else if constexpr (Sh4) {
        sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
      }
    }
    __syncwarp();
  }
  if constexpr (!WaitPdlFirst) {
    if (warp < nr && (lane & 7) == 0) {
      const uint8_t* wp = a.w.w2 + (size_t)U.id[q_div(warp)] * kW2 +
                          (size_t)(tile0 + q_mod(warp)) * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < 3; ++p) asm volatile("prefetch.global.L2 [%0];" ::"l"(wp + p * 512));
    }
    pdl_wait();
    if constexpr (!PostK) pdl_launch_dependents();  // k_moe_down_r16_compact_2cta !WaitPdlFirst
  }

#pragma unroll 1
  for (int q = warp; q < nunits; q += W) {
    float c[2][4] = {};
    if (!Sh4 && q >= nr) {
      if constexpr (!Sh4) {
        const bool lo = t < 2, slive = odd ? live2 : live;
        const int qq = q - nr, tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
        const int col = 16 * (qq >> 1) + 8 * (qq & 1) + 2 * t;
        const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
        const uint8_t* sr = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
        uint4 bw[3];
        bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
        bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
        bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
        const uint32_t xs = __ldg(reinterpret_cast<const uint16_t*>(sr) + min(lane, kP2 - 1));
        const uint8_t* base = a.hq + (size_t)RB * kTopK * RB * kInter + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
        const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
        const uint8_t* srowm = a.hs + ((size_t)RB * kTopK * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          const uint4 wv = bw[p % 3];
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma8h(c[0], av, av2, sfa, wv, __shfl_sync(~0u, xs, p), lo);
          if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
        }
        if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col]) = pack_bf16x2(c[0][0], c[0][1]);
        if (live2) *reinterpret_cast<uint32_t*>(&outs[g + 8][K][col]) = pack_bf16x2(c[0][2], c[0][3]);
      }
    } else {
      const bool sh = Sh4 ? (q >= nr) : false;
      const int u = sh ? 0 : q_div(q);
      const int rem = sh ? (q - nr) : q_mod(q);
      const int tile = tile0 + rem;
      const int col = 16 * rem + 2 * t;
      const size_t e = sh ? 0 : (size_t)U.id[u];
      const uint8_t* w = (sh ? a.w.sh_w2_4 : (a.w.w2 + e * kW2)) + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                                : ((CS && Compact) ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32)));
      uint4 bw[3];
      bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
      bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
      bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
      [[maybe_unused]] uint32_t xc = 0, yc = 0;
      [[maybe_unused]] uint32_t sw[CS ? 1 : 3];
      if constexpr (CS) {
        if constexpr (Compact) {
          if (sh)
            code_load_down_pol<false>(a.w.sh_c2.code + (size_t)tile * kB2, raw_s, sfl[q], lane, xc, yc, wpol);
          else
            code_load_down_pol<true>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[q], lane, xc, yc, wpol);
        } else {
          const uint32_t* cblk = sh ? (a.w.sh_c2.code + (size_t)tile * kB2)
                                    : (a.w.c2.code + (e * kT2 + tile) * kB2);
          code_load_down_pol<false>(cblk, raw_s, sfl[q], lane, xc, yc, wpol);
        }
      } else {
        const uint8_t* sr = raw_s + g * 4;
        sw[0] = ldg_stream32_pol(sr + 0 * 32, wpol);
        sw[1] = ldg_stream32_pol(sr + 1 * 32, wpol);
        sw[2] = ldg_stream32_pol(sr + 2 * 32, wpol);
      }
      const uint32_t rmask = sh ? 0xFFFFu : U.rows[u];
      const bool live_u = sh ? live : (((rmask >> g) & 1u) != 0);
      const bool live2_u = sh ? live2 : (((rmask >> (g + 8)) & 1u) != 0);
      const bool slive_u = odd ? live2_u : live_u;
      const int slot = sh ? RB * kTopK : u;
      const uint8_t* base = a.hq + (size_t)slot * RB * kInter + 8 * t;
      const uint8_t* arow = base + (size_t)(live_u ? g : 0) * kInter;
      const uint8_t* arow2 = base + (size_t)(live2_u ? g + 8 : 0) * kInter;
      const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2_u ? g + 8 : 0) : (live_u ? g : 0))) * kJB;
      if constexpr (CS) {
        const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
        auto mma_step = [&](int p, uint32_t sc) {
          const uint4 wv = bw[p % 3];
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live_u, live2_u, slive_u);
          mma4h(c[0], av[0], av2[0], wv.x, sfa[0], sc & 0xFFu);
          mma4h(c[0], av[1], av2[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
          mma4h(c[1], av[0], av2[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
          mma4h(c[1], av[1], av2[1], wv.w, sfa[1], sc >> 24);
          if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
        };
        if constexpr (!Compact)
          code_steps_down_t<false>(sfl[q], xc, yc, g, base4, raw_s, mma_step);
        else if constexpr (!Sh4)
          code_steps_down_t<true>(sfl[q], xc, yc, g, base4, raw_s, mma_step);
        else
          code_steps_down(sfl[q], xc, yc, g, base4, raw_s, mma_step, !sh);
      } else {
        const uint8_t* sr = raw_s + g * 4;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          const uint4 wv = bw[p % 3];
          const uint32_t sc = sw[p % 3];
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live_u, live2_u, slive_u);
          mma4h(c[0], av[0], av2[0], wv.x, sfa[0], sc & 0xFFu);
          mma4h(c[0], av[1], av2[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
          mma4h(c[1], av[0], av2[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
          mma4h(c[1], av[1], av2[1], wv.w, sfa[1], sc >> 24);
          if (p + 3 < kP2) {
            bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
            sw[p % 3] = ldg_stream32_pol(sr + (p + 3) * 32, wpol);
          }
        }
      }
      if (live_u) {
        __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col];
        *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
        *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
      }
      if (live2_u) {
        __nv_bfloat16* o = &outs[g + 8][sh ? K : (int)U.ordinal[u][g + 8]][col];
        *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][2], c[0][3]);
        *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][2], c[1][3]);
      }
    }
  }
  __syncthreads();
  if constexpr (PostK) pdl_launch_dependents();  // k_moe_down_r16_compact_2cta PostK
  for (int i = threadIdx.x; i < M * kCols; i += blockDim.x) {
    const int m = i / kCols, r = i % kCols;
    float v = 0.f;
#pragma unroll
    for (int s = 0; s <= K; ++s) v += __bfloat162float(outs[m][s][r]);
    a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
  }
}  // end k_moe_down_r16_compact_2cta

// Wave 28E (DSGB10_MOE_REDASYNC): 2-CTA/SM RedAsync moe_down for M = 9..16 (W=8, R=4, CS=1, Sh4=1).
// Launches via PDL once all k_moe_up CTAs are resident; processes ready experts immediately without stall,
// then prefetches W2 weights of pending experts before polling up_done[slot] >= kJB, using coherent __ldcg loads.
template <bool Compact = true, bool PostK = true>
__global__ void __launch_bounds__(256, 2) k_moe_down_r16_redasync_2cta(Params a) {
  constexpr int W = 8, R = 4, RB = kMaxRows, K = kTopK, kCols = 16 * R, kStride = kCols + 2;
  constexpr int kSlotSh = RB * K;
  __shared__ __align__(16) __nv_bfloat16 outs[RB][K + 1][kStride];
  __shared__ UnionDown<RB, K> U;
  __shared__ uint32_t sfl[(RB * K + 1) * R];
  __shared__ uint8_t s_rdy[RB * K + 1], s_pend[RB * K + 1];
  __shared__ int s_nrdy, s_npend;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1;
  const int tile0 = a.tile_off + blockIdx.x * R;
  for (int i = threadIdx.x; i < M * K * kCols; i += blockDim.x) {
    const int m = i / (K * kCols), rem = i - m * (K * kCols), s = rem / kCols, r = rem - s * kCols;
    outs[m][s][r] = __float2bfloat16_rn(0.f);
  }
  if (threadIdx.x == 0) { s_nrdy = 0; s_npend = 0; }
  build_union_down<RB, K>(U, a, M);
  const int nr = U.n * R, nfl = nr + R;
#pragma unroll 1
  for (int q = warp + W * lane; q < nfl; q += 32 * W) {
    if (q < nr) sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q >> 2] * kT2 + tile0 + (q & 3)) * kB2 + kP2);
    else sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
  }
  const uint32_t* up_done = reinterpret_cast<const uint32_t*>(a.ctr + 4);
  const int nexp = U.n + 1;
  if ((int)threadIdx.x < nexp) {
    const int slot = ((int)threadIdx.x == U.n) ? kSlotSh : (int)threadIdx.x;
    if (gpu_load_acquire_ra(up_done + slot) >= (uint32_t)kJB)
      s_rdy[atomicAdd(&s_nrdy, 1)] = (uint8_t)threadIdx.x;
    else
      s_pend[atomicAdd(&s_npend, 1)] = (uint8_t)threadIdx.x;
  }
  __syncthreads();
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const int n_units = (pass == 0 ? s_nrdy : s_npend) * R;
    const uint8_t* elist = (pass == 0) ? s_rdy : s_pend;
#pragma unroll 1
    for (int q = warp; q < n_units; q += W) {
      const int exp_i = (int)elist[q >> 2];
      const int rem = q & 3;
      const bool sh = (exp_i == U.n);
      const int u = sh ? 0 : exp_i;
      const int sfl_idx = sh ? (nr + rem) : (u * R + rem);
      const int tile = tile0 + rem;
      const int col = 16 * rem + 2 * t;
      const size_t e = sh ? 0 : (size_t)U.id[u];
      const uint8_t* w = (sh ? a.w.sh_w2_4 : (a.w.w2 + e * kW2)) + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                                : (Compact ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32)));
      uint4 bw[3];
      bw[0] = ldg_stream128(w + 0 * 512);
      bw[1] = ldg_stream128(w + 1 * 512);
      bw[2] = ldg_stream128(w + 2 * 512);
      uint32_t xc = 0, yc = 0;
      if constexpr (Compact) {
        if (sh) code_load_down_t<false>(a.w.sh_c2.code + (size_t)tile * kB2, raw_s, sfl[sfl_idx], lane, xc, yc);
        else code_load_down_t<true>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[sfl_idx], lane, xc, yc);
      } else {
        const uint32_t* cblk = sh ? (a.w.sh_c2.code + (size_t)tile * kB2) : (a.w.c2.code + (e * kT2 + tile) * kB2);
        code_load_down_t<false>(cblk, raw_s, sfl[sfl_idx], lane, xc, yc);
      }
      const int slot = sh ? kSlotSh : u;
      if (pass == 1) {
        if (lane == 0) {
          while (gpu_load_acquire_ra(up_done + slot) < (uint32_t)kJB) __nanosleep(32);
        }
        __syncwarp();
      }
      float c[2][4] = {};
      const uint32_t rmask = sh ? 0xFFFFu : U.rows[u];
      const bool live_u = sh ? live : (((rmask >> g) & 1u) != 0);
      const bool live2_u = sh ? live2 : (((rmask >> (g + 8)) & 1u) != 0);
      const bool slive_u = odd ? live2_u : live_u;
      const uint8_t* base = a.hq + (size_t)slot * RB * kInter + 8 * t;
      const uint8_t* arow = base + (size_t)(live_u ? g : 0) * kInter;
      const uint8_t* arow2 = base + (size_t)(live2_u ? g + 8 : 0) * kInter;
      const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2_u ? g + 8 : 0) : (live_u ? g : 0))) * kJB;
      const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
      auto mma_step = [&](int p, uint32_t sc) {
        const uint4 wv = bw[p % 3];
        uint2 av[2], av2[2];
        uint32_t sfa[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          av[h] = live_u ? __ldcg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
          av2[h] = live2_u ? __ldcg(reinterpret_cast<const uint2*>(arow2 + (2 * p + h) * 32)) : make_uint2(0, 0);
          sfa[h] = slive_u ? __ldcg(srowm + 2 * p + h) : 127u;
        }
        mma4h(c[0], av[0], av2[0], wv.x, sfa[0], sc & 0xFFu);
        mma4h(c[0], av[1], av2[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
        mma4h(c[1], av[0], av2[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
        mma4h(c[1], av[1], av2[1], wv.w, sfa[1], sc >> 24);
        if (p + 3 < kP2) bw[p % 3] = ldg_stream128(w + (p + 3) * 512);
      };
      if constexpr (!Compact) code_steps_down_t<false>(sfl[sfl_idx], xc, yc, g, base4, raw_s, mma_step);
      else code_steps_down(sfl[sfl_idx], xc, yc, g, base4, raw_s, mma_step, !sh);
      if (live_u) {
        __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col];
        *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
        *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
      }
      if (live2_u) {
        __nv_bfloat16* o = &outs[g + 8][sh ? K : (int)U.ordinal[u][g + 8]][col];
        *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][2], c[0][3]);
        *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][2], c[1][3]);
      }
    }
  }
  __syncthreads();
  if constexpr (PostK) pdl_launch_dependents();
  for (int i = threadIdx.x; i < M * kCols; i += blockDim.x) {
    const int m = i / kCols, r = i % kCols;
    float v = 0.f;
#pragma unroll
    for (int s = 0; s <= K; ++s) v += __bfloat162float(outs[m][s][r]);
    a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
  }
}  // end k_moe_down_r16_redasync_2cta

// =============================================================================================
// Wave 21B (DSGB10_MOE_FUSED_LPT=1/2): Single Persistent 96-CTA Fused Up->Down Decode MoE
// (k_moe_fused_lpt_r8 for R=2..8, k_moe_fused_lpt_r16 for R=9..16; 256t, 2 CTAs/SM, STACK:0,
// REG<=128, 100% 0-ULP bit-exact, CUDA-graph replay safe with zero host memset).
// =============================================================================================

__device__ __forceinline__ void gpu_signal_inc(uint32_t* p) {
  __threadfence();
  asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory");
}

__device__ __forceinline__ uint32_t gpu_load_acquire(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// Coherent L2-cached activation fragment loads for intra-kernel fused Up->Down handoff
// (avoids non-coherent __ldg L1 staleness across 144B/288B a.hs cache-line boundaries).
__device__ __forceinline__ void act_frag_cg(uint2 (&a)[2], uint32_t (&sfa)[2], const uint8_t* arow,
                                            const uint8_t* srow, int p, bool live, bool odd) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? __ldcg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
    sfa[h] = (odd || !live) ? 127u : __ldcg(srow + 2 * p + h);
  }
}

__device__ __forceinline__ void act_frag2_cg(uint2 (&a)[2], uint2 (&a2)[2], uint32_t (&sfa)[2],
                                             const uint8_t* arow, const uint8_t* arow2, const uint8_t* srowm,
                                             int p, bool live, bool live2, bool slive) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? __ldcg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
    a2[h] = live2 ? __ldcg(reinterpret_cast<const uint2*>(arow2 + (2 * p + h) * 32)) : make_uint2(0, 0);
    sfa[h] = slive ? __ldcg(srowm + 2 * p + h) : 127u;
  }
}

// WAVE36B_MOE_REDASYNC_R64: Strip-Aware 2-CTA/SM RedAsync moe_down for M = 9..16 (W=8, R in {2, 4}).
// Runs concurrently on secondary stream (sb) alongside k_moe_up_r16_2cta on st:
// - Per-expert-ID up_done[U.id[u]] + up_done[kRaSharedSlot] (invariant to LPT_UP order!)
// - Two-pass Ready-First on b_it == 0 (ready experts run immediately; pending prefetch W2+scales then spin)
// - Coherent __ldcg activation loads (act_frag2_cg) for strict 0-ULP Blackwell memory ordering
// - Loops over a.ra_ntiles with grid <= res/2 (48 CTAs on GB10 -> 100% deadlock-free even for R=2 96 tiles!)
// - Last departing CTA cleanly resets up_done[U.id[0..U.n-1]], up_done[kRaSharedSlot], and ra_exit inside graph.
template <int R, bool CS, bool Sh4, bool Compact>
__global__ void __launch_bounds__(256, 2) k_moe_down_r16_strip_ra_2cta(Params a) {
  static_assert(R == 2 || R == 4, "k_moe_down_r16_strip_ra_2cta expects R == 2 or R == 4");
  constexpr int W = 8, RB = kMaxRows, K = kTopK, kCols = 16 * R, kStride = kCols + 2;
  constexpr int kSlotSh = RB * K;
  __shared__ __align__(16) __nv_bfloat16 outs[RB][K + 1][kStride];
  __shared__ UnionDown<RB, K> U;
  __shared__ uint32_t sfl[CS ? (RB * K + 1) * R : 1];
  __shared__ uint8_t s_rdy[RB * K + 1], s_pend[RB * K + 1];
  __shared__ int s_nrdy, s_npend, s_last_cta;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const uint64_t wpol = w35_l2_pol(a.weight_ef);
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1;
  auto q_div = [](int qv) -> int {
    if constexpr (R == 4) return qv >> 2;
    else return qv >> 1;
  };
  auto q_mod = [](int qv) -> int {
    if constexpr (R == 4) return qv & 3;
    else return qv & 1;
  };
  build_union_down<RB, K>(U, a, M);
  const int nr = U.n * R, nfl = nr + (Sh4 ? R : 0);
  const int nexp = Sh4 ? (U.n + 1) : U.n;
  const int n_tiles = a.ra_ntiles;

#pragma unroll 1
  for (int blk = (int)blockIdx.x, b_it = 0; blk < n_tiles; blk += (int)gridDim.x, ++b_it) {
    if (b_it > 0) __syncthreads();
    const int tile0 = a.tile_off + blk * R;
    for (int i = (int)threadIdx.x; i < M * K * kCols; i += 256) {
      const int m = i / (K * kCols), rem = i - m * (K * kCols), s = rem / kCols, r = rem - s * kCols;
      outs[m][s][r] = __float2bfloat16_rn(0.f);
    }
    if constexpr (CS) {
#pragma unroll 1
      for (int q = warp + W * lane; q < nfl; q += 32 * W) {
        if (q < nr) sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q_div(q)] * kT2 + tile0 + q_mod(q)) * kB2 + kP2);
        else if constexpr (Sh4) sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
      }
    }
    if (b_it == 0) {
      if (threadIdx.x == 0) { s_nrdy = 0; s_npend = 0; }
      __syncthreads();
      for (int i = (int)threadIdx.x; i < nexp; i += 256) {
        const int sig_e = (Sh4 && i == U.n) ? kRaSharedSlot : U.id[i];
        if (gpu_load_acquire_ra(a.up_done + sig_e) >= (uint32_t)kJB)
          s_rdy[atomicAdd(&s_nrdy, 1)] = (uint8_t)i;
        else
          s_pend[atomicAdd(&s_npend, 1)] = (uint8_t)i;
      }
    }
    __syncthreads();
    const int npass = (b_it == 0) ? 2 : 1;
#pragma unroll 1
    for (int pass = 0; pass < npass; ++pass) {
      const int n_units = (b_it == 0 ? (pass == 0 ? s_nrdy : s_npend) : nexp) * R;
      const uint8_t* elist = (pass == 0) ? s_rdy : s_pend;
      const bool need_wait = (b_it == 0) && (pass == 1);
#pragma unroll 1
      for (int q = warp; q < n_units; q += W) {
        const int exp_i = (b_it == 0) ? (int)elist[q_div(q)] : q_div(q);
        const int rem = q_mod(q);
        const bool sh = Sh4 ? (exp_i == U.n) : false;
        const int u = sh ? 0 : exp_i;
        const int sfl_idx = sh ? (nr + rem) : (u * R + rem);
        const int tile = tile0 + rem;
        const int col = 16 * rem + 2 * t;
        const size_t e = sh ? 0 : (size_t)U.id[u];
        const uint8_t* w = (sh ? a.w.sh_w2_4 : (a.w.w2 + e * kW2)) + (size_t)tile * (kP2 * 512) + lane * 16;
        const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                                  : ((CS && Compact) ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32)));
        uint4 bw[3];
        bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
        bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
        bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
        [[maybe_unused]] uint32_t xc = 0, yc = 0;
        [[maybe_unused]] uint32_t sw[CS ? 1 : 3];
        if constexpr (CS) {
          if constexpr (Compact) {
            if (sh)
              code_load_down_pol<false>(a.w.sh_c2.code + (size_t)tile * kB2, raw_s, sfl[sfl_idx], lane, xc, yc, wpol);
            else
              code_load_down_pol<true>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[sfl_idx], lane, xc, yc, wpol);
          } else {
            const uint32_t* cblk = sh ? (a.w.sh_c2.code + (size_t)tile * kB2)
                                      : (a.w.c2.code + (e * kT2 + tile) * kB2);
            code_load_down_pol<false>(cblk, raw_s, sfl[sfl_idx], lane, xc, yc, wpol);
          }
        } else {
          const uint8_t* sr = raw_s + g * 4;
          sw[0] = ldg_stream32_pol(sr + 0 * 32, wpol);
          sw[1] = ldg_stream32_pol(sr + 1 * 32, wpol);
          sw[2] = ldg_stream32_pol(sr + 2 * 32, wpol);
        }
        if (need_wait) {
          const int sig_e = sh ? kRaSharedSlot : (int)e;
          if (lane == 0) {
            while (gpu_load_acquire_ra(a.up_done + sig_e) < (uint32_t)kJB) __nanosleep(32);
          }
          __syncwarp();
        }
        float c[2][4] = {};
        const uint32_t rmask = sh ? 0xFFFFu : U.rows[u];
        const bool live_u = sh ? live : (((rmask >> g) & 1u) != 0);
        const bool live2_u = sh ? live2 : (((rmask >> (g + 8)) & 1u) != 0);
        const bool slive_u = odd ? live2_u : live_u;
        const int slot = sh ? kSlotSh : u;
        const uint8_t* base = a.hq + (size_t)slot * RB * kInter + 8 * t;
        const uint8_t* arow = base + (size_t)(live_u ? g : 0) * kInter;
        const uint8_t* arow2 = base + (size_t)(live2_u ? g + 8 : 0) * kInter;
        const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2_u ? g + 8 : 0) : (live_u ? g : 0))) * kJB;
        if constexpr (CS) {
          const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
          auto mma_step = [&](int p, uint32_t sc) {
            const uint4 wv = bw[p % 3];
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2_cg(av, av2, sfa, arow, arow2, srowm, p, live_u, live2_u, slive_u);
            mma4h(c[0], av[0], av2[0], wv.x, sfa[0], sc & 0xFFu);
            mma4h(c[0], av[1], av2[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4h(c[1], av[0], av2[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4h(c[1], av[1], av2[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          };
          if constexpr (!Compact)
            code_steps_down_t<false>(sfl[sfl_idx], xc, yc, g, base4, raw_s, mma_step);
          else if constexpr (!Sh4)
            code_steps_down_t<true>(sfl[sfl_idx], xc, yc, g, base4, raw_s, mma_step);
          else
            code_steps_down(sfl[sfl_idx], xc, yc, g, base4, raw_s, mma_step, !sh);
        } else {
          const uint8_t* sr = raw_s + g * 4;
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = bw[p % 3];
            const uint32_t sc = sw[p % 3];
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2_cg(av, av2, sfa, arow, arow2, srowm, p, live_u, live2_u, slive_u);
            mma4h(c[0], av[0], av2[0], wv.x, sfa[0], sc & 0xFFu);
            mma4h(c[0], av[1], av2[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4h(c[1], av[0], av2[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4h(c[1], av[1], av2[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) {
              bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
              sw[p % 3] = ldg_stream32_pol(sr + (p + 3) * 32, wpol);
            }
          }
        }
        if (live_u) {
          __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col];
          *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
          *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
        }
        if (live2_u) {
          __nv_bfloat16* o = &outs[g + 8][sh ? K : (int)U.ordinal[u][g + 8]][col];
          *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][2], c[0][3]);
          *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][2], c[1][3]);
        }
      }
    }
    if constexpr (!Sh4) {
      const bool lo = t < 2, slive = odd ? live2 : live;
#pragma unroll 1
      for (int qq = warp; qq < 2 * R; qq += W) {
        const int tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
        const int col = 16 * (qq >> 1) + 8 * (qq & 1) + 2 * t;
        const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
        const uint8_t* sr = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
        uint4 bw[3];
        bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
        bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
        bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
        const uint32_t xs = __ldg(reinterpret_cast<const uint16_t*>(sr) + min(lane, kP2 - 1));
        if (b_it == 0) {
          if (lane == 0) {
            while (gpu_load_acquire_ra(a.up_done + kRaSharedSlot) < (uint32_t)kJB) __nanosleep(32);
          }
          __syncwarp();
        }
        float c[4] = {};
        const uint8_t* base = a.hq + (size_t)kSlotSh * RB * kInter + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
        const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
        const uint8_t* srowm = a.hs + ((size_t)kSlotSh * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          const uint4 wv = bw[p % 3];
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2_cg(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma8h(c, av, av2, sfa, wv, __shfl_sync(~0u, xs, p), lo);
          if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
        }
        if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col]) = pack_bf16x2(c[0], c[1]);
        if (live2) *reinterpret_cast<uint32_t*>(&outs[g + 8][K][col]) = pack_bf16x2(c[2], c[3]);
      }
    }
    __syncthreads();
    for (int i = (int)threadIdx.x; i < M * kCols; i += 256) {
      const int m = i / kCols, r = i % kCols;
      float v = 0.f;
#pragma unroll
      for (int s = 0; s <= K; ++s) v += __bfloat162float(outs[m][s][r]);
      a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    s_last_cta = (gpu_atomic_add_acq_rel(a.ra_exit, 1u) == (uint32_t)gridDim.x - 1u) ? 1 : 0;
  }
  __syncthreads();
  if (s_last_cta) {
    for (int i = (int)threadIdx.x; i < U.n; i += 256) a.up_done[U.id[i]] = 0u;
    if (threadIdx.x == 0) a.up_done[kRaSharedSlot] = 0u;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicExch(a.ra_exit, 0);
  }
}  // end k_moe_down_r16_strip_ra_2cta


template <int RB, int K = kTopK>
struct UnionFused {
  int n;
  int id[RB * K];
  uint32_t rows[RB * K];
  float rw[RB * K][RB];
  uint8_t ordinal[RB * K][RB];
  uint32_t mask[kMaskWords];
  int pre[kMaskWords];
  int16_t row_ids[RB][K];
};

template <int RB, int K = kTopK>
__device__ void build_union_fused(UnionFused<RB, K>& U, const Params& a, int M) {
  const int tid = threadIdx.x, ne = M * K;
  if (tid < kMaskWords) U.mask[tid] = 0;
  if (tid < RB * K) U.rows[tid] = 0;
  __syncthreads();
  int id = -1;
  float w = 0.f;
  bool keep = false;
  if (tid < ne) {
    const int m = tid / K, k = tid % K;
    id = __ldcg(a.idx + m * kTopK + k);
    w = __ldcg(a.wts + m * kTopK + k);
    keep = (id >= 0) && ((!(a.prune_tau > 0.f) && !(a.sing_tau > 0.f)) || (w > 0.f));
    U.row_ids[m][k] = keep ? (int16_t)id : (int16_t)32767;
    if (keep) atomicOr(&U.mask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  if (tid < 32) {
    int c = tid < kMaskWords ? __popc(U.mask[tid]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < kMaskWords) U.pre[tid] = incl - c;
    if (tid == 31) U.n = incl;
  }
  __syncthreads();
  if (tid < ne && keep) {
    const int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = tid / K;
    U.id[r] = id;
    U.rw[r][m] = w;
    atomicOr(&U.rows[r], 1u << m);
    int ord = 0;
#pragma unroll
    for (int j = 0; j < K; ++j) ord += ((int)U.row_ids[m][j] < id);
    U.ordinal[r][m] = (uint8_t)ord;
  }
  __syncthreads();
  if (a.lpt_up && U.n > 1) {
    const int n = U.n;
    int pos = 0, my_id = 0;
    uint32_t my_rows = 0, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    if (tid < n) {
      my_id = U.id[tid];
      my_rows = U.rows[tid];
      const int my_c = __popc(my_rows);
      for (int v = 0; v < n; ++v) {
        const int cv = __popc(U.rows[v]);
        pos += (cv > my_c) || (cv == my_c && v < tid);
      }
      o0 = (uint32_t)U.ordinal[tid][0] | ((uint32_t)U.ordinal[tid][1] << 8) |
           ((uint32_t)U.ordinal[tid][2] << 16) | ((uint32_t)U.ordinal[tid][3] << 24);
      o1 = (uint32_t)U.ordinal[tid][4] | ((uint32_t)U.ordinal[tid][5] << 8) |
           ((uint32_t)U.ordinal[tid][6] << 16) | ((uint32_t)U.ordinal[tid][7] << 24);
      if constexpr (RB > 8) {
        o2 = (uint32_t)U.ordinal[tid][8] | ((uint32_t)U.ordinal[tid][9] << 8) |
             ((uint32_t)U.ordinal[tid][10] << 16) | ((uint32_t)U.ordinal[tid][11] << 24);
        o3 = (uint32_t)U.ordinal[tid][12] | ((uint32_t)U.ordinal[tid][13] << 8) |
             ((uint32_t)U.ordinal[tid][14] << 16) | ((uint32_t)U.ordinal[tid][15] << 24);
      }
    }
    __syncthreads();
    if (tid < n) {
      U.id[pos] = my_id;
      U.rows[pos] = my_rows;
      U.ordinal[pos][0] = (uint8_t)(o0 & 0xFFu);
      U.ordinal[pos][1] = (uint8_t)((o0 >> 8) & 0xFFu);
      U.ordinal[pos][2] = (uint8_t)((o0 >> 16) & 0xFFu);
      U.ordinal[pos][3] = (uint8_t)(o0 >> 24);
      U.ordinal[pos][4] = (uint8_t)(o1 & 0xFFu);
      U.ordinal[pos][5] = (uint8_t)((o1 >> 8) & 0xFFu);
      U.ordinal[pos][6] = (uint8_t)((o1 >> 16) & 0xFFu);
      U.ordinal[pos][7] = (uint8_t)(o1 >> 24);
      if constexpr (RB > 8) {
        U.ordinal[pos][8] = (uint8_t)(o2 & 0xFFu);
        U.ordinal[pos][9] = (uint8_t)((o2 >> 8) & 0xFFu);
        U.ordinal[pos][10] = (uint8_t)((o2 >> 16) & 0xFFu);
        U.ordinal[pos][11] = (uint8_t)(o2 >> 24);
        U.ordinal[pos][12] = (uint8_t)(o3 & 0xFFu);
        U.ordinal[pos][13] = (uint8_t)((o3 >> 8) & 0xFFu);
        U.ordinal[pos][14] = (uint8_t)((o3 >> 16) & 0xFFu);
        U.ordinal[pos][15] = (uint8_t)(o3 >> 24);
      }
    }
    for (int m = 0; m < M; ++m) {
      float my_w = 0.f;
      if (tid < n) my_w = U.rw[tid][m];
      __syncthreads();
      if (tid < n) U.rw[pos][m] = my_w;
      __syncthreads();
    }
  }
}

template <bool Sh4, bool Compact>
__global__ void __launch_bounds__(256, 2) k_moe_fused_lpt_r8(Params a) {
  constexpr int RB = kLowRows, K = kTopK, kSlotSh = RB * K;
  constexpr int NT = 2, WN = 2, WK = 4;
  constexpr int W = 8, R = 2, kCols = 16 * R, kStride = kCols + 2, nblks = kDim / 16 / R;
  __shared__ UnionFused<RB, K> U;
  __shared__ union {
    struct {
      float red[WK][RB][64];
    } up;
    struct {
      alignas(16) uint16_t outs_raw[RB][K + 1][kStride];
      uint32_t sfl[(RB * K + 1) * R];
      uint8_t rdy[RB * K + 1];
      uint8_t pend[RB * K + 1];
      int nrdy;
      int npend;
    } dn;
  } S;
  __shared__ int s_task, s_blk, s_last;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1;
  uint32_t* const up_done = reinterpret_cast<uint32_t*>(a.ctr + 4);
  const uint64_t wpol = w35_l2_pol(a.weight_ef);

  if (!a.sh_early) pdl_wait();

  // ---- Phase 0: Shared Expert Up (runs pre-pdl_wait() when a.sh_early == true) ----
  {
    const uint8_t* arow4 = a.xq + (size_t)(live ? g : 0) * kDim + 8 * t;
    const uint8_t* srowa = a.xs + (size_t)(live ? g : 0) * kKB1;
#pragma unroll 1
    for (int jb = (int)blockIdx.x; jb < kJB; jb += (int)gridDim.x) {
      float c[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
      if constexpr (!Sh4) {
        const bool lo = t < 2;
        const uint8_t* arow8 = a.xq + (size_t)(live ? g : 0) * kDim + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* w8_0 = (wi_n == 0 ? a.w.sh_w1 : a.w.sh_w3) + (size_t)(4 * jb) * 8 * kDim + g * 64 + 16 * t;
        const uint8_t* sr8 = (wi_n == 0 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
        uint4 c8a[NT][2], c8b[NT][2];
        uint32_t s8a, s8b;
        auto load8 = [&](uint4 (&b)[NT][2], uint32_t& sc, int p) {
          sc = __ldg(reinterpret_cast<const uint16_t*>(sr8 + 2 * p));
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const uint8_t* wp = w8_0 + (size_t)i * 16 * kDim + p * 512;
            b[i][0] = ldg_stream128_pol(wp, wpol);
            b[i][1] = ldg_stream128_pol(wp + 8 * kDim, wpol);
          }
        };
        auto comp8 = [&](const uint4 (&b)[NT][2], uint32_t sc, int p) {
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow8, srowa, p, live, odd);
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            mma8(c[i][0], av, sfa, b[i][0], sc, lo);
            mma8(c[i][1], av, sfa, b[i][1], sc, lo);
          }
        };
        load8(c8a, s8a, p0);
#pragma unroll 1
        for (int p = p0; p < p1; p += 2) {
          if (p + 1 < p1) load8(c8b, s8b, p + 1);
          comp8(c8a, s8a, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load8(c8a, s8a, p + 2);
          comp8(c8b, s8b, p + 1);
        }
      } else {
        const size_t tile0 = (size_t)(2 * jb);
        const uint8_t* w4_0 = (wi_n == 0 ? a.w.sh_w1_4 : a.w.sh_w3_4) + tile0 * (kP1 * 512) + lane * 16;
        const uint8_t* sr4_0 = (wi_n == 0 ? a.w.sh_s1_4 : a.w.sh_s3_4) + tile0 * (kP1 * 32) + g * 4;
        const ScaleCode& kc = wi_n == 0 ? a.w.sh_c1 : a.w.sh_c3;
        const uint32_t* cw0 = kc.code + tile0 * kB13;
        const uint32_t b4 = kc.base4;
        const uint32_t fl0 = code_flags_up(cw0, p0);
        const uint32_t fl1 = code_flags_up(cw0 + kB13, p0);
        uint4 ba[NT], bb[NT];
        uint32_t sa[NT], sb[NT];
        auto load4c = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p, uint32_t f0, uint32_t f1) {
          b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
          b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
          s[0] = ldg_stream32_sel_pol(f0 >> (p - p0), 1u, sr4_0 + p * 32, cw0 + p, wpol);
          s[1] = ldg_stream32_sel_pol(f1 >> (p - p0), 1u, sr4_0 + (kP1 + p) * 32, cw0 + kB13 + p, wpol);
        };
        auto comp4c = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow4, srowa, p, live, odd);
          const uint32_t sc0 = ((fl0 >> (p - p0)) & 1u) ? s[0] : ((s[0] >> g) & 0x01010101u) + b4;
          mma4(c[0][0], av[0], b[0].x, sfa[0], sc0 & 0xFFu);
          mma4(c[0][0], av[1], b[0].y, sfa[1], (sc0 >> 8) & 0xFFu);
          mma4(c[0][1], av[0], b[0].z, sfa[0], (sc0 >> 16) & 0xFFu);
          mma4(c[0][1], av[1], b[0].w, sfa[1], sc0 >> 24);
          const uint32_t sc1 = ((fl1 >> (p - p0)) & 1u) ? s[1] : ((s[1] >> g) & 0x01010101u) + b4;
          mma4(c[1][0], av[0], b[1].x, sfa[0], sc1 & 0xFFu);
          mma4(c[1][0], av[1], b[1].y, sfa[1], (sc1 >> 8) & 0xFFu);
          mma4(c[1][1], av[0], b[1].z, sfa[0], (sc1 >> 16) & 0xFFu);
          mma4(c[1][1], av[1], b[1].w, sfa[1], sc1 >> 24);
        };
        load4c(ba, sa, p0, 0u, 0u);
        if (p0 + 1 < p1) load4c(bb, sb, p0 + 1, 0u, 0u);
        if ((fl0 | fl1) & 3u) {
          if (fl0 & 1u) sa[0] = ldg_stream32_pol(sr4_0 + p0 * 32, wpol);
          if (fl1 & 1u) sa[1] = ldg_stream32_pol(sr4_0 + (kP1 + p0) * 32, wpol);
          if (p0 + 1 < p1 && (fl0 & 2u)) sb[0] = ldg_stream32_pol(sr4_0 + (p0 + 1) * 32, wpol);
          if (p0 + 1 < p1 && (fl1 & 2u)) sb[1] = ldg_stream32_pol(sr4_0 + (kP1 + p0 + 1) * 32, wpol);
        }
#pragma unroll 1
        for (int p = p0; p < p1; p += 2) {
          comp4c(ba, sa, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load4c(ba, sa, p + 2, fl0, fl1);
          comp4c(bb, sb, p + 1);
          if (p + 3 < p1) load4c(bb, sb, p + 3, fl0, fl1);
        }
      }
      if (live) {
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
            S.up.red[wi_k][g][rc] = c[i][h][0];
            S.up.red[wi_k][g][rc + 1] = c[i][h][1];
          }
      }
      __syncthreads();
      if (warp < M) {
        const int m = warp;
        const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) gs += S.up.red[k][m][c0], us += S.up.red[k][m][c1];
        float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
        up = fminf(fmaxf(up, -10.f), 10.f);
        gt = fminf(gt, 10.f);
        float h = gt / (1.0f + expf(-gt)) * up;
        h = __bfloat162float(__float2bfloat16_rn(h));
        const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
        a.hq[((size_t)kSlotSh * RB + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
        if (lane == 0) a.hs[((size_t)kSlotSh * RB + m) * kJB + jb] = (uint8_t)e;
      }
      __syncthreads();
      if (threadIdx.x == 0) gpu_signal_inc(up_done + kSlotSh);
    }
  }

  if (a.sh_early) pdl_wait();
  build_union_fused<RB, K>(U, a, M);

  // ---- Phase 1: Dynamic LPT Routed Expert Up ----
  {
    const uint8_t* arow4 = a.xq + (size_t)(live ? g : 0) * kDim + 8 * t;
    const uint8_t* srowa = a.xs + (size_t)(live ? g : 0) * kKB1;
    const int nup = U.n * kJB;
#pragma unroll 1
    for (;;) {
      if (threadIdx.x == 0) s_task = atomicAdd(a.ctr, 1);
      __syncthreads();
      const int tk = s_task;
      if (tk >= nup) break;
      const int u = tk / kJB, jb = tk % kJB;
      const uint32_t rm_u = U.rows[u];
      const bool live_u = live && (((rm_u >> g) & 1u) != 0);
      float c[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
      const size_t e = (size_t)U.id[u], tile0 = (size_t)(2 * jb);
      const uint8_t* w4_0 = (wi_n == 0 ? a.w.w1 : a.w.w3) + e * kW13 + tile0 * (kP1 * 512) + lane * 16;
      const uint8_t* sr4_0 =
          (wi_n == 0 ? a.w.s1 : a.w.s3) + (Compact ? 0 : (e * kS13 + tile0 * (kP1 * 32))) + g * 4;
      const ScaleCode& kc = wi_n == 0 ? a.w.c1 : a.w.c3;
      const uint32_t* cw0 = kc.code + (e * kT13 + tile0) * kB13;
      const uint32_t b4 = kc.base4;
      const uint32_t fl0 = code_flags_up(cw0, p0);
      const uint32_t fl1 = code_flags_up(cw0 + kB13, p0);
      uint4 ba[NT], bb[NT];
      uint32_t sa[NT], sb[NT];
      auto load4c = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p, uint32_t f0, uint32_t f1) {
        b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
        b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
        if constexpr (Compact) {
          s[0] = ldg_stream32_pol(cw0 + p, wpol);
          s[1] = ldg_stream32_pol(cw0 + kB13 + p, wpol);
          if ((f0 >> (p - p0)) & 1u) s[0] = ldg_stream32_pol(sr4_0 + (size_t)s[0], wpol);
          if ((f1 >> (p - p0)) & 1u) s[1] = ldg_stream32_pol(sr4_0 + (size_t)s[1], wpol);
        } else {
          s[0] = ldg_stream32_sel_pol(f0 >> (p - p0), 1u, sr4_0 + p * 32, cw0 + p, wpol);
          s[1] = ldg_stream32_sel_pol(f1 >> (p - p0), 1u, sr4_0 + (kP1 + p) * 32, cw0 + kB13 + p, wpol);
        }
      };
      auto comp4c = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow4, srowa, p, live_u, odd);
        const uint32_t sc0 = ((fl0 >> (p - p0)) & 1u) ? s[0] : ((s[0] >> g) & 0x01010101u) + b4;
        mma4(c[0][0], av[0], b[0].x, sfa[0], sc0 & 0xFFu);
        mma4(c[0][0], av[1], b[0].y, sfa[1], (sc0 >> 8) & 0xFFu);
        mma4(c[0][1], av[0], b[0].z, sfa[0], (sc0 >> 16) & 0xFFu);
        mma4(c[0][1], av[1], b[0].w, sfa[1], sc0 >> 24);
        const uint32_t sc1 = ((fl1 >> (p - p0)) & 1u) ? s[1] : ((s[1] >> g) & 0x01010101u) + b4;
        mma4(c[1][0], av[0], b[1].x, sfa[0], sc1 & 0xFFu);
        mma4(c[1][0], av[1], b[1].y, sfa[1], (sc1 >> 8) & 0xFFu);
        mma4(c[1][1], av[0], b[1].z, sfa[0], (sc1 >> 16) & 0xFFu);
        mma4(c[1][1], av[1], b[1].w, sfa[1], sc1 >> 24);
      };
      load4c(ba, sa, p0, 0u, 0u);
      if (p0 + 1 < p1) load4c(bb, sb, p0 + 1, 0u, 0u);
      if ((fl0 | fl1) & 3u) {
        if (fl0 & 1u) sa[0] = ldg_stream32_pol(sr4_0 + (Compact ? (size_t)sa[0] : (size_t)p0 * 32), wpol);
        if (fl1 & 1u) sa[1] = ldg_stream32_pol(sr4_0 + (Compact ? (size_t)sa[1] : (size_t)(kP1 + p0) * 32), wpol);
        if (p0 + 1 < p1 && (fl0 & 2u)) sb[0] = ldg_stream32_pol(sr4_0 + (Compact ? (size_t)sb[0] : (size_t)(p0 + 1) * 32), wpol);
        if (p0 + 1 < p1 && (fl1 & 2u)) sb[1] = ldg_stream32_pol(sr4_0 + (Compact ? (size_t)sb[1] : (size_t)(kP1 + p0 + 1) * 32), wpol);
      }
#pragma unroll 1
      for (int p = p0; p < p1; p += 2) {
        comp4c(ba, sa, p);
        if (p + 1 >= p1) break;
        if (p + 2 < p1) load4c(ba, sa, p + 2, fl0, fl1);
        comp4c(bb, sb, p + 1);
        if (p + 3 < p1) load4c(bb, sb, p + 3, fl0, fl1);
      }
      if (live_u) {
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
            S.up.red[wi_k][g][rc] = c[i][h][0];
            S.up.red[wi_k][g][rc + 1] = c[i][h][1];
          }
      }
      __syncthreads();
      if (warp < M && ((rm_u >> warp) & 1u)) {
        const int m = warp;
        const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) gs += S.up.red[k][m][c0], us += S.up.red[k][m][c1];
        float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
        up = fminf(fmaxf(up, -10.f), 10.f);
        gt = fminf(gt, 10.f);
        float h = U.rw[u][m] * (gt / (1.0f + expf(-gt)) * up);
        h = __bfloat162float(__float2bfloat16_rn(h));
        const uint32_t ex = act_scale_byte(warp_max(fabsf(h)));
        a.hq[((size_t)u * RB + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, ex);
        if (lane == 0) a.hs[((size_t)u * RB + m) * kJB + jb] = (uint8_t)ex;
      }
      __syncthreads();
      if (threadIdx.x == 0) gpu_signal_inc(up_done + u);
    }
  }

  // ---- Phase 2: Pipelined Dynamic Down (Zero Grid Barrier, 0-ULP Fixed Ordinal Fold) ----
  if (!a.post_k) pdl_launch_dependents();
  {
    auto* outs = reinterpret_cast<__nv_bfloat16 (*)[K + 1][kStride]>(S.dn.outs_raw);
    const int nexp = U.n + 1, nr = U.n * R, nfl = nr + (Sh4 ? R : 0);
#pragma unroll 1
    for (;;) {
      if (threadIdx.x == 0) {
        s_blk = atomicAdd(a.ctr + 2, 1);
        S.dn.nrdy = 0;
        S.dn.npend = 0;
      }
      __syncthreads();
      const int blk = s_blk;
      if (blk >= nblks) break;
      const int tile0 = blk * R;
      for (int i = threadIdx.x; i < M * K * kCols; i += blockDim.x) {
        const int m = i / (K * kCols), rem = i - m * (K * kCols), s = rem / kCols, r = rem - s * kCols;
        outs[m][s][r] = __float2bfloat16_rn(0.f);
      }
#pragma unroll 1
      for (int q = warp + W * lane; q < nfl; q += 32 * W) {
        if (q < nr)
          S.dn.sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q >> 1] * kT2 + tile0 + (q & 1)) * kB2 + kP2);
        else if constexpr (Sh4)
          S.dn.sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
      }
      if ((int)threadIdx.x < nexp) {
        const int slot = ((int)threadIdx.x == U.n) ? kSlotSh : (int)threadIdx.x;
        if (gpu_load_acquire(up_done + slot) >= (uint32_t)kJB)
          S.dn.rdy[atomicAdd(&S.dn.nrdy, 1)] = (uint8_t)threadIdx.x;
        else
          S.dn.pend[atomicAdd(&S.dn.npend, 1)] = (uint8_t)threadIdx.x;
      }
      __syncthreads();

#pragma unroll 1
      for (int pass = 0; pass < 2; ++pass) {
        const int n_units = (pass == 0 ? S.dn.nrdy : S.dn.npend) * R;
        const uint8_t* elist = (pass == 0) ? S.dn.rdy : S.dn.pend;
#pragma unroll 1
        for (int q = warp; q < n_units; q += W) {
          const int exp_i = (int)elist[q >> 1];
          const int rem = q & 1;
          const bool sh = (exp_i == U.n);
          if (pass == 1) {
            const int slot_chk = sh ? kSlotSh : exp_i;
            if (lane == 0) {
              while (gpu_load_acquire(up_done + slot_chk) < (uint32_t)kJB) {
                __nanosleep(32);
              }
            }
            __syncwarp();
          }
          if constexpr (!Sh4) {
            if (sh) {
              const bool lo = t < 2;
              const int tile = tile0 + rem;
              const uint8_t* sr = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
              const uint32_t xs = __ldg(reinterpret_cast<const uint16_t*>(sr) + min(lane, kP2 - 1));
              const uint8_t* arow = a.hq + ((size_t)kSlotSh * RB + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
              const uint8_t* srow = a.hs + ((size_t)kSlotSh * RB + (live ? g : 0)) * kJB;
#pragma unroll 1
              for (int half = 0; half < 2; ++half) {
                float c0[4] = {};
                const int nt = 2 * tile + half;
                const int col = 16 * rem + 8 * half + 2 * t;
                const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
                uint4 bw[3];
                bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
                bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
                bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
#pragma unroll
                for (int p = 0; p < kP2; ++p) {
                  const uint4 wv = bw[p % 3];
                  uint2 av[2];
                  uint32_t sfa[2];
                  act_frag_cg(av, sfa, arow, srow, p, live, odd);
                  mma8(c0, av, sfa, wv, __shfl_sync(~0u, xs, p), lo);
                  if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
                }
                if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col]) = pack_bf16x2(c0[0], c0[1]);
              }
              continue;
            }
          }
          float c[2][4] = {};
          const bool is_sh4 = Sh4 ? sh : false;
          const int u = is_sh4 ? 0 : exp_i;
          const int tile = tile0 + rem;
          const int col = 16 * rem + 2 * t;
          const uint32_t fl_q = S.dn.sfl[(exp_i << 1) | rem];
          const size_t e = is_sh4 ? 0 : (size_t)U.id[u];
          const uint8_t* w = (is_sh4 ? a.w.sh_w2_4 : (a.w.w2 + e * kW2)) + (size_t)tile * (kP2 * 512) + lane * 16;
          const uint8_t* raw_s = is_sh4 ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                                        : (Compact ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32)));
          uint4 bw[3];
          bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
          bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
          bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
          uint32_t xc = 0, yc = 0;
          if constexpr (Compact) {
            if (is_sh4)
              code_load_down_pol<false>(a.w.sh_c2.code + (size_t)tile * kB2, raw_s, fl_q, lane, xc, yc, wpol);
            else
              code_load_down_pol<true>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, fl_q, lane, xc, yc, wpol);
          } else {
            const uint32_t* cblk = is_sh4 ? (a.w.sh_c2.code + (size_t)tile * kB2)
                                          : (a.w.c2.code + (e * kT2 + tile) * kB2);
            code_load_down_pol<false>(cblk, raw_s, fl_q, lane, xc, yc, wpol);
          }
          const bool live_u = is_sh4 ? live : (((U.rows[u] >> g) & 1u) != 0);
          const int slot = is_sh4 ? kSlotSh : u;
          const uint8_t* arow = a.hq + ((size_t)slot * RB + (live_u ? g : 0)) * kInter + 8 * t;
          const uint8_t* srow = a.hs + ((size_t)slot * RB + (live_u ? g : 0)) * kJB;
          const uint32_t base4 = is_sh4 ? a.w.sh_c2.base4 : a.w.c2.base4;
          auto mma_step = [&](int p, uint32_t sc) {
            const uint4 wv = bw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag_cg(av, sfa, arow, srow, p, live_u, odd);
            mma4(c[0], av[0], wv.x, sfa[0], sc & 0xFFu);
            mma4(c[0], av[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[1], av[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[1], av[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          };
          if constexpr (!Compact)
            code_steps_down_t<false>(fl_q, xc, yc, g, base4, raw_s, mma_step);
          else if constexpr (!Sh4)
            code_steps_down_t<true>(fl_q, xc, yc, g, base4, raw_s, mma_step);
          else
            code_steps_down(fl_q, xc, yc, g, base4, raw_s, mma_step, !is_sh4);
          if (live_u) {
            __nv_bfloat16* o = &outs[g][is_sh4 ? K : (int)U.ordinal[u][g]][col];
            *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
            *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
          }
        }
      }
      __syncthreads();
      for (int i = threadIdx.x; i < M * kCols; i += blockDim.x) {
        const int m = i / kCols, r = i % kCols;
        float v = 0.f;
#pragma unroll
        for (int s = 0; s <= K; ++s) v += __bfloat162float(outs[m][s][r]);
        a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
      }
      __syncthreads();
    }
  }

  // ---- Phase 3: Clean Exit & Last-CTA Counter Reset (CUDA Graph Replay Safe) ----
  if (a.post_k) pdl_launch_dependents();
  __syncthreads();
  if (threadIdx.x == 0) {
    s_last = (gpu_atomic_add_acq_rel(a.ctr + 1, 1u) == (uint32_t)gridDim.x - 1u) ? 1 : 0;
  }
  __syncthreads();
  if (s_last) {
    constexpr int kClrInts = 4 + kSlotSh + 1;
    for (int i = threadIdx.x; i < kClrInts; i += blockDim.x) a.ctr[i] = 0;
    __threadfence();
  }
}  // end k_moe_fused_lpt_r8

template <bool Sh4, bool Compact>
__global__ void __launch_bounds__(256, 2) k_moe_fused_lpt_r16(Params a) {
  constexpr int RB = kMaxRows, K = kTopK, kSlotSh = RB * K;
  constexpr int NT = 2, WN = 2, WK = 4;
  constexpr int W = 8, R = 2, kCols = 16 * R, kStride = kCols + 2, nblks = kDim / 16 / R;
  __shared__ UnionFused<RB, K> U;
  __shared__ union {
    struct {
      float red[WK][RB][64];
    } up;
    struct {
      alignas(16) uint16_t outs_raw[RB][K + 1][kStride];
      uint32_t sfl[(RB * K + 1) * R];
      uint8_t rdy[RB * K + 1];
      uint8_t pend[RB * K + 1];
      int nrdy;
      int npend;
    } dn;
  } S;
  __shared__ int s_task, s_blk, s_last;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const int M = a.M;
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1, slive = odd ? live2 : live;
  const size_t r1 = live ? g : 0, r2 = live2 ? g + 8 : 0;
  uint32_t* const up_done = reinterpret_cast<uint32_t*>(a.ctr + 4);
  const uint64_t wpol = w35_l2_pol(a.weight_ef);

  if (!a.sh_early) pdl_wait();

  // ---- Phase 0: Shared Expert Up (runs pre-pdl_wait() when a.sh_early == true) ----
  {
    const uint8_t* srowm = a.xs + (odd ? r2 : r1) * kKB1;
#pragma unroll 1
    for (int jb = (int)blockIdx.x; jb < kJB; jb += (int)gridDim.x) {
      float c[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
      if constexpr (!Sh4) {
        const bool lo = t < 2;
        const uint8_t* arow8 = a.xq + r1 * kDim + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* arow8_2 = a.xq + r2 * kDim + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* w8_0 = (wi_n == 0 ? a.w.sh_w1 : a.w.sh_w3) + (size_t)(4 * jb) * 8 * kDim + g * 64 + 16 * t;
        const uint8_t* sr8 = (wi_n == 0 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
        uint4 c8a[NT][2], c8b[NT][2];
        uint32_t s8a, s8b;
        auto load8 = [&](uint4 (&b)[NT][2], uint32_t& sc, int p) {
          sc = __ldg(reinterpret_cast<const uint16_t*>(sr8 + 2 * p));
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const uint8_t* wp = w8_0 + (size_t)i * 16 * kDim + p * 512;
            b[i][0] = ldg_stream128_pol(wp, wpol);
            b[i][1] = ldg_stream128_pol(wp + 8 * kDim, wpol);
          }
        };
        auto comp8 = [&](const uint4 (&b)[NT][2], uint32_t sc, int p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow8, arow8_2, srowm, p, live, live2, slive);
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            mma8h(c[i][0], av, av2, sfa, b[i][0], sc, lo);
            mma8h(c[i][1], av, av2, sfa, b[i][1], sc, lo);
          }
        };
        load8(c8a, s8a, p0);
#pragma unroll 1
        for (int p = p0; p < p1; p += 2) {
          if (p + 1 < p1) load8(c8b, s8b, p + 1);
          comp8(c8a, s8a, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load8(c8a, s8a, p + 2);
          comp8(c8b, s8b, p + 1);
        }
      } else {
        const uint8_t* arow4 = a.xq + r1 * kDim + 8 * t;
        const uint8_t* arow4_2 = a.xq + r2 * kDim + 8 * t;
        const size_t tile0 = (size_t)(2 * jb);
        const uint8_t* w4_0 = (wi_n == 0 ? a.w.sh_w1_4 : a.w.sh_w3_4) + tile0 * (kP1 * 512) + lane * 16;
        const uint8_t* sr4_0 = (wi_n == 0 ? a.w.sh_s1_4 : a.w.sh_s3_4) + tile0 * (kP1 * 32) + g * 4;
        const ScaleCode& kc = wi_n == 0 ? a.w.sh_c1 : a.w.sh_c3;
        const uint32_t* cw0 = kc.code + tile0 * kB13;
        const uint32_t b4 = kc.base4;
        const uint32_t fl0 = code_flags_up(cw0, p0);
        const uint32_t fl1 = code_flags_up(cw0 + kB13, p0);
        uint4 ba[NT], bb[NT];
        uint32_t sa[NT], sb[NT];
        auto load4c = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p, uint32_t f0, uint32_t f1) {
          b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
          b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
          s[0] = ldg_stream32_sel_pol(f0 >> (p - p0), 1u, sr4_0 + p * 32, cw0 + p, wpol);
          s[1] = ldg_stream32_sel_pol(f1 >> (p - p0), 1u, sr4_0 + (kP1 + p) * 32, cw0 + kB13 + p, wpol);
        };
        auto comp4c = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p, live, live2, slive);
          const uint32_t sc0 = ((fl0 >> (p - p0)) & 1u) ? s[0] : ((s[0] >> g) & 0x01010101u) + b4;
          mma4h(c[0][0], av[0], av2[0], b[0].x, sfa[0], sc0 & 0xFFu);
          mma4h(c[0][0], av[1], av2[1], b[0].y, sfa[1], (sc0 >> 8) & 0xFFu);
          mma4h(c[0][1], av[0], av2[0], b[0].z, sfa[0], (sc0 >> 16) & 0xFFu);
          mma4h(c[0][1], av[1], av2[1], b[0].w, sfa[1], sc0 >> 24);
          const uint32_t sc1 = ((fl1 >> (p - p0)) & 1u) ? s[1] : ((s[1] >> g) & 0x01010101u) + b4;
          mma4h(c[1][0], av[0], av2[0], b[1].x, sfa[0], sc1 & 0xFFu);
          mma4h(c[1][0], av[1], av2[1], b[1].y, sfa[1], (sc1 >> 8) & 0xFFu);
          mma4h(c[1][1], av[0], av2[0], b[1].z, sfa[0], (sc1 >> 16) & 0xFFu);
          mma4h(c[1][1], av[1], av2[1], b[1].w, sfa[1], sc1 >> 24);
        };
        load4c(ba, sa, p0, 0u, 0u);
        if (p0 + 1 < p1) load4c(bb, sb, p0 + 1, 0u, 0u);
        if ((fl0 | fl1) & 3u) {
          if (fl0 & 1u) sa[0] = ldg_stream32_pol(sr4_0 + p0 * 32, wpol);
          if (fl1 & 1u) sa[1] = ldg_stream32_pol(sr4_0 + (kP1 + p0) * 32, wpol);
          if (p0 + 1 < p1 && (fl0 & 2u)) sb[0] = ldg_stream32_pol(sr4_0 + (p0 + 1) * 32, wpol);
          if (p0 + 1 < p1 && (fl1 & 2u)) sb[1] = ldg_stream32_pol(sr4_0 + (kP1 + p0 + 1) * 32, wpol);
        }
#pragma unroll 1
        for (int p = p0; p < p1; p += 2) {
          comp4c(ba, sa, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load4c(ba, sa, p + 2, fl0, fl1);
          comp4c(bb, sb, p + 1);
          if (p + 3 < p1) load4c(bb, sb, p + 3, fl0, fl1);
        }
      }
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
          if (live) S.up.red[wi_k][g][rc] = c[i][h][0], S.up.red[wi_k][g][rc + 1] = c[i][h][1];
          if (live2) S.up.red[wi_k][g + 8][rc] = c[i][h][2], S.up.red[wi_k][g + 8][rc + 1] = c[i][h][3];
        }
      __syncthreads();
      for (int m = warp; m < M; m += WN * WK) {
        const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) gs += S.up.red[k][m][c0], us += S.up.red[k][m][c1];
        float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
        up = fminf(fmaxf(up, -10.f), 10.f);
        gt = fminf(gt, 10.f);
        float h = gt / (1.0f + expf(-gt)) * up;
        h = __bfloat162float(__float2bfloat16_rn(h));
        const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
        a.hq[((size_t)kSlotSh * RB + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
        if (lane == 0) a.hs[((size_t)kSlotSh * RB + m) * kJB + jb] = (uint8_t)e;
      }
      __syncthreads();
      if (threadIdx.x == 0) gpu_signal_inc(up_done + kSlotSh);
    }
  }

  if (a.sh_early) pdl_wait();
  build_union_fused<RB, K>(U, a, M);

  // ---- Phase 1: Dynamic LPT Routed Expert Up ----
  {
    const uint8_t* arow4 = a.xq + r1 * kDim + 8 * t;
    const uint8_t* arow4_2 = a.xq + r2 * kDim + 8 * t;
    const uint8_t* srowm = a.xs + (odd ? r2 : r1) * kKB1;
    const int nup = U.n * kJB;
#pragma unroll 1
    for (;;) {
      if (threadIdx.x == 0) s_task = atomicAdd(a.ctr, 1);
      __syncthreads();
      const int tk = s_task;
      if (tk >= nup) break;
      const int u = tk / kJB, jb = tk % kJB;
      const uint32_t rm_u = U.rows[u];
      const bool live_u = live && (((rm_u >> g) & 1u) != 0);
      const bool live2_u = live2 && (((rm_u >> (g + 8)) & 1u) != 0);
      const bool slive_u = odd ? live2_u : live_u;
      float c[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
      const size_t e = (size_t)U.id[u], tile0 = (size_t)(2 * jb);
      const uint8_t* w4_0 = (wi_n == 0 ? a.w.w1 : a.w.w3) + e * kW13 + tile0 * (kP1 * 512) + lane * 16;
      const uint8_t* sr4_0 =
          (wi_n == 0 ? a.w.s1 : a.w.s3) + (Compact ? 0 : (e * kS13 + tile0 * (kP1 * 32))) + g * 4;
      const ScaleCode& kc = wi_n == 0 ? a.w.c1 : a.w.c3;
      const uint32_t* cw0 = kc.code + (e * kT13 + tile0) * kB13;
      const uint32_t b4 = kc.base4;
      const uint32_t fl0 = code_flags_up(cw0, p0);
      const uint32_t fl1 = code_flags_up(cw0 + kB13, p0);
      uint4 ba[NT], bb[NT];
      uint32_t sa[NT], sb[NT];
      auto load4c = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p, uint32_t f0, uint32_t f1) {
        b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
        b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
        if constexpr (Compact) {
          s[0] = ldg_stream32_pol(cw0 + p, wpol);
          s[1] = ldg_stream32_pol(cw0 + kB13 + p, wpol);
          if ((f0 >> (p - p0)) & 1u) s[0] = ldg_stream32_pol(sr4_0 + (size_t)s[0], wpol);
          if ((f1 >> (p - p0)) & 1u) s[1] = ldg_stream32_pol(sr4_0 + (size_t)s[1], wpol);
        } else {
          s[0] = ldg_stream32_sel_pol(f0 >> (p - p0), 1u, sr4_0 + p * 32, cw0 + p, wpol);
          s[1] = ldg_stream32_sel_pol(f1 >> (p - p0), 1u, sr4_0 + (kP1 + p) * 32, cw0 + kB13 + p, wpol);
        }
      };
      auto comp4c = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p, live_u, live2_u, slive_u);
        const uint32_t sc0 = ((fl0 >> (p - p0)) & 1u) ? s[0] : ((s[0] >> g) & 0x01010101u) + b4;
        mma4h(c[0][0], av[0], av2[0], b[0].x, sfa[0], sc0 & 0xFFu);
        mma4h(c[0][0], av[1], av2[1], b[0].y, sfa[1], (sc0 >> 8) & 0xFFu);
        mma4h(c[0][1], av[0], av2[0], b[0].z, sfa[0], (sc0 >> 16) & 0xFFu);
        mma4h(c[0][1], av[1], av2[1], b[0].w, sfa[1], sc0 >> 24);
        const uint32_t sc1 = ((fl1 >> (p - p0)) & 1u) ? s[1] : ((s[1] >> g) & 0x01010101u) + b4;
        mma4h(c[1][0], av[0], av2[0], b[1].x, sfa[0], sc1 & 0xFFu);
        mma4h(c[1][0], av[1], av2[1], b[1].y, sfa[1], (sc1 >> 8) & 0xFFu);
        mma4h(c[1][1], av[0], av2[0], b[1].z, sfa[0], (sc1 >> 16) & 0xFFu);
        mma4h(c[1][1], av[1], av2[1], b[1].w, sfa[1], sc1 >> 24);
      };
      load4c(ba, sa, p0, 0u, 0u);
      if (p0 + 1 < p1) load4c(bb, sb, p0 + 1, 0u, 0u);
      if ((fl0 | fl1) & 3u) {
        if (fl0 & 1u) sa[0] = ldg_stream32_pol(sr4_0 + (Compact ? (size_t)sa[0] : (size_t)p0 * 32), wpol);
        if (fl1 & 1u) sa[1] = ldg_stream32_pol(sr4_0 + (Compact ? (size_t)sa[1] : (size_t)(kP1 + p0) * 32), wpol);
        if (p0 + 1 < p1 && (fl0 & 2u)) sb[0] = ldg_stream32_pol(sr4_0 + (Compact ? (size_t)sb[0] : (size_t)(p0 + 1) * 32), wpol);
        if (p0 + 1 < p1 && (fl1 & 2u)) sb[1] = ldg_stream32_pol(sr4_0 + (Compact ? (size_t)sb[1] : (size_t)(kP1 + p0 + 1) * 32), wpol);
      }
#pragma unroll 1
      for (int p = p0; p < p1; p += 2) {
        comp4c(ba, sa, p);
        if (p + 1 >= p1) break;
        if (p + 2 < p1) load4c(ba, sa, p + 2, fl0, fl1);
        comp4c(bb, sb, p + 1);
        if (p + 3 < p1) load4c(bb, sb, p + 3, fl0, fl1);
      }
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
          if (live_u) S.up.red[wi_k][g][rc] = c[i][h][0], S.up.red[wi_k][g][rc + 1] = c[i][h][1];
          if (live2_u) S.up.red[wi_k][g + 8][rc] = c[i][h][2], S.up.red[wi_k][g + 8][rc + 1] = c[i][h][3];
        }
      __syncthreads();
      for (int m = warp; m < M; m += WN * WK) {
        if (!((rm_u >> m) & 1u)) continue;
        const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) gs += S.up.red[k][m][c0], us += S.up.red[k][m][c1];
        float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
        up = fminf(fmaxf(up, -10.f), 10.f);
        gt = fminf(gt, 10.f);
        float h = U.rw[u][m] * (gt / (1.0f + expf(-gt)) * up);
        h = __bfloat162float(__float2bfloat16_rn(h));
        const uint32_t ex = act_scale_byte(warp_max(fabsf(h)));
        a.hq[((size_t)u * RB + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, ex);
        if (lane == 0) a.hs[((size_t)u * RB + m) * kJB + jb] = (uint8_t)ex;
      }
      __syncthreads();
      if (threadIdx.x == 0) gpu_signal_inc(up_done + u);
    }
  }

  // ---- Phase 2: Pipelined Dynamic Down (Zero Grid Barrier, 0-ULP Fixed Ordinal Fold) ----
  if (!a.post_k) pdl_launch_dependents();
  {
    auto* outs = reinterpret_cast<__nv_bfloat16 (*)[K + 1][kStride]>(S.dn.outs_raw);
    const int nexp = U.n + 1, nr = U.n * R, nfl = nr + (Sh4 ? R : 0);
#pragma unroll 1
    for (;;) {
      if (threadIdx.x == 0) {
        s_blk = atomicAdd(a.ctr + 2, 1);
        S.dn.nrdy = 0;
        S.dn.npend = 0;
      }
      __syncthreads();
      const int blk = s_blk;
      if (blk >= nblks) break;
      const int tile0 = blk * R;
      for (int i = threadIdx.x; i < M * K * kCols; i += blockDim.x) {
        const int m = i / (K * kCols), rem = i - m * (K * kCols), s = rem / kCols, r = rem - s * kCols;
        outs[m][s][r] = __float2bfloat16_rn(0.f);
      }
#pragma unroll 1
      for (int q = warp + W * lane; q < nfl; q += 32 * W) {
        if (q < nr)
          S.dn.sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q >> 1] * kT2 + tile0 + (q & 1)) * kB2 + kP2);
        else if constexpr (Sh4)
          S.dn.sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
      }
      if ((int)threadIdx.x < nexp) {
        const int slot = ((int)threadIdx.x == U.n) ? kSlotSh : (int)threadIdx.x;
        if (gpu_load_acquire(up_done + slot) >= (uint32_t)kJB)
          S.dn.rdy[atomicAdd(&S.dn.nrdy, 1)] = (uint8_t)threadIdx.x;
        else
          S.dn.pend[atomicAdd(&S.dn.npend, 1)] = (uint8_t)threadIdx.x;
      }
      __syncthreads();

#pragma unroll 1
      for (int pass = 0; pass < 2; ++pass) {
        const int n_units = (pass == 0 ? S.dn.nrdy : S.dn.npend) * R;
        const uint8_t* elist = (pass == 0) ? S.dn.rdy : S.dn.pend;
#pragma unroll 1
        for (int q = warp; q < n_units; q += W) {
          const int exp_i = (int)elist[q >> 1];
          const int rem = q & 1;
          const bool sh = (exp_i == U.n);
          if (pass == 1) {
            const int slot_chk = sh ? kSlotSh : exp_i;
            if (lane == 0) {
              while (gpu_load_acquire(up_done + slot_chk) < (uint32_t)kJB) {
                __nanosleep(32);
              }
            }
            __syncwarp();
          }
          if constexpr (!Sh4) {
            if (sh) {
              const bool lo = t < 2;
              const int tile = tile0 + rem;
              const uint8_t* sr = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
              const uint32_t xs = __ldg(reinterpret_cast<const uint16_t*>(sr) + min(lane, kP2 - 1));
              const uint8_t* base = a.hq + (size_t)kSlotSh * RB * kInter + 16 * (t & 1) + 8 * (t >> 1);
              const uint8_t* arow = base + r1 * kInter;
              const uint8_t* arow2 = base + r2 * kInter;
              const uint8_t* srowm = a.hs + ((size_t)kSlotSh * RB + (odd ? r2 : r1)) * kJB;
#pragma unroll 1
              for (int half = 0; half < 2; ++half) {
                float c0[4] = {};
                const int nt = 2 * tile + half;
                const int col = 16 * rem + 8 * half + 2 * t;
                const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
                uint4 bw[3];
                bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
                bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
                bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
#pragma unroll
                for (int p = 0; p < kP2; ++p) {
                  const uint4 wv = bw[p % 3];
                  uint2 av[2], av2[2];
                  uint32_t sfa[2];
                  act_frag2_cg(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
                  mma8h(c0, av, av2, sfa, wv, __shfl_sync(~0u, xs, p), lo);
                  if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
                }
                if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col]) = pack_bf16x2(c0[0], c0[1]);
                if (live2) *reinterpret_cast<uint32_t*>(&outs[g + 8][K][col]) = pack_bf16x2(c0[2], c0[3]);
              }
              continue;
            }
          }
          float c[2][4] = {};
          const bool is_sh4 = Sh4 ? sh : false;
          const int u = is_sh4 ? 0 : exp_i;
          const int tile = tile0 + rem;
          const int col = 16 * rem + 2 * t;
          const uint32_t fl_q = S.dn.sfl[(exp_i << 1) | rem];
          const size_t e = is_sh4 ? 0 : (size_t)U.id[u];
          const uint8_t* w = (is_sh4 ? a.w.sh_w2_4 : (a.w.w2 + e * kW2)) + (size_t)tile * (kP2 * 512) + lane * 16;
          const uint8_t* raw_s = is_sh4 ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                                        : (Compact ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32)));
          uint4 bw[3];
          bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
          bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
          bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
          uint32_t xc = 0, yc = 0;
          if constexpr (Compact) {
            if (is_sh4)
              code_load_down_pol<false>(a.w.sh_c2.code + (size_t)tile * kB2, raw_s, fl_q, lane, xc, yc, wpol);
            else
              code_load_down_pol<true>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, fl_q, lane, xc, yc, wpol);
          } else {
            const uint32_t* cblk = is_sh4 ? (a.w.sh_c2.code + (size_t)tile * kB2)
                                          : (a.w.c2.code + (e * kT2 + tile) * kB2);
            code_load_down_pol<false>(cblk, raw_s, fl_q, lane, xc, yc, wpol);
          }
          const uint32_t rmask = is_sh4 ? 0xFFFFu : U.rows[u];
          const bool live_u = is_sh4 ? live : (((rmask >> g) & 1u) != 0);
          const bool live2_u = is_sh4 ? live2 : (((rmask >> (g + 8)) & 1u) != 0);
          const bool slive_u = odd ? live2_u : live_u;
          const int slot = is_sh4 ? kSlotSh : u;
          const uint8_t* base = a.hq + (size_t)slot * RB * kInter + 8 * t;
          const uint8_t* arow = base + (size_t)(live_u ? g : 0) * kInter;
          const uint8_t* arow2 = base + (size_t)(live2_u ? g + 8 : 0) * kInter;
          const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2_u ? g + 8 : 0) : (live_u ? g : 0))) * kJB;
          const uint32_t base4 = is_sh4 ? a.w.sh_c2.base4 : a.w.c2.base4;
          auto mma_step = [&](int p, uint32_t sc) {
            const uint4 wv = bw[p % 3];
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2_cg(av, av2, sfa, arow, arow2, srowm, p, live_u, live2_u, slive_u);
            mma4h(c[0], av[0], av2[0], wv.x, sfa[0], sc & 0xFFu);
            mma4h(c[0], av[1], av2[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4h(c[1], av[0], av2[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4h(c[1], av[1], av2[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          };
          if constexpr (!Compact)
            code_steps_down_t<false>(fl_q, xc, yc, g, base4, raw_s, mma_step);
          else if constexpr (!Sh4)
            code_steps_down_t<true>(fl_q, xc, yc, g, base4, raw_s, mma_step);
          else
            code_steps_down(fl_q, xc, yc, g, base4, raw_s, mma_step, !is_sh4);
          if (live_u) {
            __nv_bfloat16* o = &outs[g][is_sh4 ? K : (int)U.ordinal[u][g]][col];
            *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
            *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
          }
          if (live2_u) {
            __nv_bfloat16* o = &outs[g + 8][is_sh4 ? K : (int)U.ordinal[u][g + 8]][col];
            *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][2], c[0][3]);
            *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][2], c[1][3]);
          }
        }
      }
      __syncthreads();
      for (int i = threadIdx.x; i < M * kCols; i += blockDim.x) {
        const int m = i / kCols, r = i % kCols;
        float v = 0.f;
#pragma unroll
        for (int s = 0; s <= K; ++s) v += __bfloat162float(outs[m][s][r]);
        a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
      }
      __syncthreads();
    }
  }

  // ---- Phase 3: Clean Exit & Last-CTA Counter Reset (CUDA Graph Replay Safe) ----
  if (a.post_k) pdl_launch_dependents();
  __syncthreads();
  if (threadIdx.x == 0) {
    s_last = (gpu_atomic_add_acq_rel(a.ctr + 1, 1u) == (uint32_t)gridDim.x - 1u) ? 1 : 0;
  }
  __syncthreads();
  if (s_last) {
    constexpr int kClrInts = 4 + kSlotSh + 1;
    for (int i = threadIdx.x; i < kClrInts; i += blockDim.x) a.ctr[i] = 0;
    __threadfence();
  }
}  // end k_moe_fused_lpt_r16


// DSGB10_WAVE48_MOEDN=1: 48-CTA persistent 2-pass contiguous tile-partitioned compact moe_down (M = 9..16).
// Same exact [t_beg, t_end) 4+3 / 4+2 partition (95.24% SM balance vs 83.33%), single build_union_down,
// uniform-register inv_r (zero extra R regs, REG <= 248, STACK: 0 B), 100% 0-ULP!
template <int W, int R, bool CS = false, int K = kTopK, bool WaitPdlFirst = true>
__global__ void __launch_bounds__(32 * W, 1) k_moe_down_r16_compact_p(Params a) {
  static_assert(R <= 4 && WaitPdlFirst, "k_moe_down_r16_compact_p expects R <= 4 and WaitPdlFirst");
  constexpr int RB = kMaxRows, kCols = 16 * R, kStride = kCols + 2;
  __shared__ __align__(16) __nv_bfloat16 outs[RB][K + 1][kStride];
  __shared__ UnionDown<RB, K> U;
  __shared__ uint32_t sfl[CS ? (RB * K + 1) * R : 1];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1, lo = t < 2, slive = odd ? live2 : live;
  for (int i = threadIdx.x; i < M * K * kCols; i += blockDim.x) {
    const int m = i / (K * kCols), rem = i - m * (K * kCols), s = rem / kCols, r = rem - s * kCols;
    outs[m][s][r] = __float2bfloat16_rn(0.f);
  }
  pdl_wait();
  pdl_launch_dependents();
  build_union_down<RB, K>(U, a, M);
  const bool sh4 = a.w.sh_w2_4 != nullptr;
  const int t_beg = (kT2 * (int)blockIdx.x) / (int)gridDim.x;
  const int t_end = (kT2 * ((int)blockIdx.x + 1)) / (int)gridDim.x;

  uint4 ba[kP2], bb[kP2];
  for (int tile0 = t_beg; tile0 < t_end; tile0 += R) {
    const int r_cnt = min(R, t_end - tile0);
    const int kColsPass = 16 * r_cnt;
    const uint32_t inv_r = (r_cnt == 4) ? 16384u : (r_cnt == 3) ? 21846u : (r_cnt == 2) ? 32768u : 65536u;
    const int nr = U.n * r_cnt, nunits = nr + (sh4 ? r_cnt : 2 * r_cnt);

    if constexpr (CS) {
      const int nfl = nr + (sh4 ? r_cnt : 0);
#pragma unroll 1
      for (int q = warp + W * lane; q < nfl; q += 32 * W) {
        if (q < nr) {
          const int u = (int)(((uint32_t)q * inv_r) >> 16), rem = q - u * r_cnt;
          sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[u] * kT2 + tile0 + rem) * kB2 + kP2);
        } else {
          sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
        }
      }
      __syncwarp();
    }
    auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
      if (q < nr) {
        const int u = (int)(((uint32_t)q * inv_r) >> 16), tile = tile0 + (q - u * r_cnt);
        const size_t e = U.id[u];
        const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
        const uint8_t* sr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
      } else if (sh4) {
        const int tile = tile0 + (q - nr);
        const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
        const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
      } else {
        const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
        const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
        const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
        for (int p = 0; p < kP2; ++p)
          b[p] = ldg_stream128(w + p * 512), s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
      }
    };
    auto comp = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q) {
      float c[2][4] = {};
      if (q < nr || sh4) {
        const bool sh = q >= nr;
        const int u = sh ? 0 : (int)(((uint32_t)q * inv_r) >> 16);
        const int rem = sh ? (q - nr) : (q - u * r_cnt);
        const int col = 16 * rem + 2 * t;
        const uint32_t rmask = sh ? 0xFFFFu : U.rows[u];
        const bool live_u = sh ? live : (((rmask >> g) & 1u) != 0);
        const bool live2_u = sh ? live2 : (((rmask >> (g + 8)) & 1u) != 0);
        const bool slive_u = odd ? live2_u : live_u;
        const int slot = sh ? RB * kTopK : u;
        const uint8_t* base = a.hq + (size_t)slot * RB * kInter + 8 * t;
        const uint8_t* arow = base + (size_t)(live_u ? g : 0) * kInter;
        const uint8_t* arow2 = base + (size_t)(live2_u ? g + 8 : 0) * kInter;
        const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2_u ? g + 8 : 0) : (live_u ? g : 0))) * kJB;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live_u, live2_u, slive_u);
          mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], s[p] & 0xFFu);
          mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (s[p] >> 8) & 0xFFu);
          mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (s[p] >> 16) & 0xFFu);
          mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], s[p] >> 24);
        }
        if (live_u) {
          __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col];
          *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
          *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
        }
        if (live2_u) {
          __nv_bfloat16* o = &outs[g + 8][sh ? K : (int)U.ordinal[u][g + 8]][col];
          *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][2], c[0][3]);
          *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][2], c[1][3]);
        }
      } else {
        const int qq = q - nr, col = 16 * (qq / 2) + 8 * (qq & 1) + 2 * t;
        const uint8_t* base = a.hq + (size_t)RB * kTopK * RB * kInter + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
        const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
        const uint8_t* srowm = a.hs + ((size_t)RB * kTopK * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma8h(c[0], av, av2, sfa, b[p], s[p], lo);
        }
        if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col]) = pack_bf16x2(c[0][0], c[0][1]);
        if (live2) *reinterpret_cast<uint32_t*>(&outs[g + 8][K][col]) = pack_bf16x2(c[0][2], c[0][3]);
      }
    };
    auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
      if (q < nr) {
        const int u = (int)(((uint32_t)q * inv_r) >> 16), tile = tile0 + (q - u * r_cnt);
        const size_t e = U.id[u];
        const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
        const bool cmp = a.w.c2.compact != 0;
        const uint8_t* raw_s = cmp ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32));
        code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[q], lane, x, y, cmp);
      } else if (sh4) {
        const int tile = tile0 + (q - nr);
        const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
        code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32), sfl[q], lane, x, y);
      } else {
        const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
        const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
        x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
      }
    };
    auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q) {
      float c[2][4] = {};
      if (q < nr || sh4) {
        const bool sh = q >= nr;
        const bool cmp = !sh && a.w.c2.compact;
        const int u = sh ? 0 : (int)(((uint32_t)q * inv_r) >> 16);
        const int rem = sh ? (q - nr) : (q - u * r_cnt);
        const int col = 16 * rem + 2 * t;
        const uint32_t rmask = sh ? 0xFFFFu : U.rows[u];
        const bool live_u = sh ? live : (((rmask >> g) & 1u) != 0);
        const bool live2_u = sh ? live2 : (((rmask >> (g + 8)) & 1u) != 0);
        const bool slive_u = odd ? live2_u : live_u;
        const int slot = sh ? RB * kTopK : u;
        const uint8_t* base = a.hq + (size_t)slot * RB * kInter + 8 * t;
        const uint8_t* arow = base + (size_t)(live_u ? g : 0) * kInter;
        const uint8_t* arow2 = base + (size_t)(live2_u ? g + 8 : 0) * kInter;
        const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2_u ? g + 8 : 0) : (live_u ? g : 0))) * kJB;
        const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
        const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)(tile0 + rem) * (kP2 * 32))
                                  : (cmp ? a.w.s2 : (a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)(tile0 + rem) * (kP2 * 32)));
        code_steps_down(sfl[q], x, y, g, base4, raw_s, [&](int p, uint32_t sc) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live_u, live2_u, slive_u);
          mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], sc & 0xFFu);
          mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
          mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
          mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], sc >> 24);
        }, cmp);
        if (live_u) {
          __nv_bfloat16* o = &outs[g][sh ? K : (int)U.ordinal[u][g]][col];
          *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][0], c[0][1]);
          *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][0], c[1][1]);
        }
        if (live2_u) {
          __nv_bfloat16* o = &outs[g + 8][sh ? K : (int)U.ordinal[u][g + 8]][col];
          *reinterpret_cast<uint32_t*>(o) = pack_bf16x2(c[0][2], c[0][3]);
          *reinterpret_cast<uint32_t*>(o + 8) = pack_bf16x2(c[1][2], c[1][3]);
        }
      } else {
        const int qq = q - nr, col = 16 * (qq / 2) + 8 * (qq & 1) + 2 * t;
        const uint8_t* base = a.hq + (size_t)RB * kTopK * RB * kInter + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
        const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
        const uint8_t* srowm = a.hs + ((size_t)RB * kTopK * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma8h(c[0], av, av2, sfa, b[p], __shfl_sync(~0u, x, p), lo);
        }
        if (live) *reinterpret_cast<uint32_t*>(&outs[g][K][col]) = pack_bf16x2(c[0][0], c[0][1]);
        if (live2) *reinterpret_cast<uint32_t*>(&outs[g + 8][K][col]) = pack_bf16x2(c[0][2], c[0][3]);
      }
    };

    int q = warp;
    if constexpr (CS) {
      uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
      if (q < nunits) load_cs(ba, xa, ya, q);
      for (; q < nunits; q += 2 * W) {
        if (q + W < nunits) load_cs(bb, xb, yb, q + W);
        comp_cs(ba, xa, ya, q);
        if (q + W >= nunits) break;
        if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
        comp_cs(bb, xb, yb, q + W);
      }
    } else {
      uint32_t sa[kP2], sb[kP2];
      if (q < nunits) load(ba, sa, q);
      for (; q < nunits; q += 2 * W) {
        if (q + W < nunits) load(bb, sb, q + W);
        comp(ba, sa, q);
        if (q + W >= nunits) break;
        if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
        comp(bb, sb, q + W);
      }
    }
    __syncthreads();
    const bool more = (tile0 + R < t_end);
    for (int i = threadIdx.x; i < M * kColsPass; i += blockDim.x) {
      const int m = (int)(((uint32_t)(i >> 4) * inv_r) >> 16), r = i - m * kColsPass;
      float v = 0.f;
#pragma unroll
      for (int s = 0; s <= K; ++s) v += __bfloat162float(outs[m][s][r]);
      a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
      if (more) {
#pragma unroll
        for (int s = 0; s < K; ++s) outs[m][s][r] = __float2bfloat16_rn(0.f);
      }
    }
    if (more) __syncthreads();
  }
}

// moe_down for 9..16 rows: k_moe_down's units (the MMAs' upper half carrying rows 8..15) in rounds of W,
// one per warp, whose outputs (bf16) meet in shared memory and are folded into fp32 sums (one or two
// per thread) in unit order, i.e. in expert-id order with the shared expert last: k_moe_down's fold,
// so the same bits, without keeping every unit's outputs (97 experts x 16 rows would not fit). CS: w2's
// scales from their 1-bit code, as in k_moe_down.
template <int W, int R, bool CS = false, bool FusedRouter = true>
__global__ void __launch_bounds__(32 * W, 1) k_moe_down_r16(Params a) {
  constexpr int RB = kMaxRows, kOut = (RB * 16 * R + 32 * W - 1) / (32 * W);  // outputs per thread
  static_assert(W % R == 0, "a round holds whole experts");
  __shared__ __nv_bfloat16 outs[2][W][RB][16];  // a round's outputs: [its units][row][the unit's tile's columns]
  __shared__ Union<RB, FusedRouter> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1, lo = t < 2, slive = odd ? live2 : live;
  const int tile0 = blockIdx.x * R;
  build_union<RB, FusedRouter>(U, a, M);  // the router (gate) finished before moe_up let this grid start
  const bool sh4 = a.w.sh_w2_4 != nullptr;
  const int nr = U.n * R, nunits = nr + (sh4 ? R : 2 * R), nround = (nunits + W - 1) / W;
  __shared__ uint32_t sfl[CS ? (RB * kTopK + 1) * R : 1];  // CS: k_moe_down's flags
  if constexpr (CS) {
    const int nfl = nr + (sh4 ? R : 0);
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr) sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
      else sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }

  auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* sr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512), s[p] = ldg_stream32(sr + p * 32);
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p)
        b[p] = ldg_stream128(w + p * 512), s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };
  // unit q's outputs (bf16) into o [row][column of its tile]
  auto comp = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q, __nv_bfloat16 (&o)[RB][16]) {
    float c[2][4] = {};
    const bool sh = q >= nr, sh_fp8 = sh && !sh4;
    const int slot = sh ? RB * kTopK : q / R;
    const uint8_t* base = a.hq + (size_t)slot * RB * kInter + (sh_fp8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t);
    const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
    const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
    const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
    if (!sh_fp8) {
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], s[p] & 0xFFu);
        mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (s[p] >> 8) & 0xFFu);
        mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (s[p] >> 16) & 0xFFu);
        mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], s[p] >> 24);
      }
    } else {
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma8h(c[0], av, av2, sfa, b[p], s[p], lo);
      }
    }
    const int col = sh_fp8 ? 8 * ((q - nr) & 1) + 2 * t : 2 * t;
    if (live) {
      o[g][col] = __float2bfloat16_rn(c[0][0]), o[g][col + 1] = __float2bfloat16_rn(c[0][1]);
      if (!sh_fp8) o[g][col + 8] = __float2bfloat16_rn(c[1][0]), o[g][col + 9] = __float2bfloat16_rn(c[1][1]);
    }
    if (live2) {
      o[g + 8][col] = __float2bfloat16_rn(c[0][2]), o[g + 8][col + 1] = __float2bfloat16_rn(c[0][3]);
      if (!sh_fp8) o[g + 8][col + 8] = __float2bfloat16_rn(c[1][2]), o[g + 8][col + 9] = __float2bfloat16_rn(c[1][3]);
    }
  };
  auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      const bool cmp = a.w.c2.compact != 0;
      const uint8_t* raw_s = cmp ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32));
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[q], lane, x, y, cmp);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32), sfl[q], lane, x, y);
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
    }
  };
  auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q, __nv_bfloat16 (&o)[RB][16]) {
    float c[2][4] = {};
    const bool sh = q >= nr, sh_fp8 = sh && !sh4;
    const int slot = sh ? RB * kTopK : q / R;
    const uint8_t* base = a.hq + (size_t)slot * RB * kInter + (sh_fp8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t);
    const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
    const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
    const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
    if (!sh_fp8) {
      const bool cmp = !sh && a.w.c2.compact;
      const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
      const uint8_t* sr = sh ? (a.w.sh_s2_4 + (size_t)(tile0 + (q - nr)) * (kP2 * 32))
                             : (cmp ? a.w.s2 : (a.w.s2 + (size_t)U.id[q / R] * kS2 + (size_t)(tile0 + q % R) * (kP2 * 32)));
      code_steps_down(sfl[q], x, y, g, base4, sr, [&](int p, uint32_t sc) {
                        uint2 av[2], av2[2];
                        uint32_t sfa[2];
                        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
                        mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], sc & 0xFFu);
                        mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
                        mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
                        mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], sc >> 24);
                      }, cmp);
    } else {
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma8h(c[0], av, av2, sfa, b[p], __shfl_sync(~0u, x, p), lo);
      }
    }
    const int col = sh_fp8 ? 8 * ((q - nr) & 1) + 2 * t : 2 * t;
    if (live) {
      o[g][col] = __float2bfloat16_rn(c[0][0]), o[g][col + 1] = __float2bfloat16_rn(c[0][1]);
      if (!sh_fp8) o[g][col + 8] = __float2bfloat16_rn(c[1][0]), o[g][col + 9] = __float2bfloat16_rn(c[1][1]);
    }
    if (live2) {
      o[g + 8][col] = __float2bfloat16_rn(c[0][2]), o[g + 8][col + 1] = __float2bfloat16_rn(c[0][3]);
      if (!sh_fp8) o[g + 8][col + 8] = __float2bfloat16_rn(c[1][2]), o[g + 8][col + 9] = __float2bfloat16_rn(c[1][3]);
    }
  };
  // round k's units folded into this thread's sums: per output, its tile's routed units of the round in
  // order (rows that picked the expert), then the shared expert's unit if it is in the round
  float v[kOut];
#pragma unroll
  for (int j = 0; j < kOut; ++j) v[j] = 0.f;
  auto fold = [&](int k, const __nv_bfloat16 (&ob)[W][RB][16]) {
#pragma unroll
    for (int j = 0; j < kOut; ++j) {
      const int o = threadIdx.x + 32 * W * j;
      if (o >= M * 16 * R) break;
      const int m = o / (16 * R), col = o % (16 * R), tile = col / 16, c16 = col % 16;
      float x = v[j];
      for (int jj = tile; jj < W; jj += R) {
        const int q = k * W + jj;
        if (q >= nr) break;
        if (U.rows[q / R] >> m & 1) x += __bfloat162float(ob[jj][m][c16]);
      }
      const int js = nr + (sh4 ? tile : (2 * tile + (c16 >> 3))) - k * W;
      if (js >= 0 && js < W) x += __bfloat162float(ob[js][m][c16]);
      v[j] = x;
    }
  };

  uint4 ba[kP2], bb[kP2];
  int q = warp;
  if constexpr (CS) {
    uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
    if (q < nunits) load_cs(ba, xa, ya, q);
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; k += 2, q += 2 * W) {
      if (q + W < nunits) load_cs(bb, xb, yb, q + W);
      if (q < nunits) comp_cs(ba, xa, ya, q, outs[0][warp]);
      __syncthreads();
      fold(k, outs[0]);
      if (k + 1 >= nround) break;
      if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
      if (q + W < nunits) comp_cs(bb, xb, yb, q + W, outs[1][warp]);
      __syncthreads();
      fold(k + 1, outs[1]);
    }
  } else {
    uint32_t sa[kP2], sb[kP2];
    if (q < nunits) load(ba, sa, q);
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; k += 2, q += 2 * W) {
      if (q + W < nunits) load(bb, sb, q + W);
      if (q < nunits) comp(ba, sa, q, outs[0][warp]);
      __syncthreads();
      fold(k, outs[0]);
      if (k + 1 >= nround) break;
      if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
      if (q + W < nunits) comp(bb, sb, q + W, outs[1][warp]);
      __syncthreads();  // also: every thread's fold of round k is done before round k + 2 rewrites outs[0]
      fold(k + 1, outs[1]);
    }
  }
#pragma unroll
  for (int j = 0; j < kOut; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= M * 16 * R) break;
    a.y[(size_t)(o / (16 * R)) * kDim + 16 * tile0 + o % (16 * R)] = v[j];
  }
}

// ---------------------------------------------------------------------------------------------
// exact wide: the MoE of a wide step (17..64 rows) with the decode kernels' arithmetic and one read of every expert.
// The union is taken over all the step's rows; an expert's rows (those that picked it) are packed into the MMAs' 16
// row slots, in groups of 16 when more than 16 rows picked it, each group's MMAs on the weights already in registers.
// Per (row, expert) the sums are k_moe_up_r16's (WK = 4 slices of w1 / w3 in step order, the fixed-order sum, bf16,
// SwiGLU, the routing weight, bf16, act_quant per 32) and k_moe_down_r16's (one chain of 9 steps, bf16; per row the
// experts folded in fp32 in expert-id order, the shared expert last): the bits of moe() on any 1..16 of the rows.
// The router's picks come in idx / wts (router_topk). Workspace: hq [kWPicks + kWRows][576] (slot = the pick's index
// row * 6 + k; the shared expert's row m at kWPicks + m), then hs [..][18].
constexpr int kWRows = 64, kWPicks = kWRows * kTopK;

struct UnionW {
  int n;                                 // experts in the union
  int id[kWPicks];                       // sorted
  int off[kWPicks + 1];                  // expert r's picks: pk[off[r] .. off[r + 1])
  uint16_t pk[kWPicks];                  // pick indices (row * 6 + k) by expert, rows ascending
  uint32_t rlo[kWPicks], rhi[kWPicks];   // bit m: row m picked the expert
  uint32_t mask[kMaskWords];
  int pre[kMaskWords];
  float w[kWPicks];                      // routing weights by pick index
};

// All threads of the CTA (a multiple of 32). idx / wts through L2 (an earlier kernel wrote them).
template <bool DraftTop3 = false, bool AllowLpt = false>
__device__ __forceinline__ void build_union_w(UnionW& U, const Params& a, int M) {
  const int tid = threadIdx.x, nt = blockDim.x, ne = M * kTopK;
  if (tid < kMaskWords) U.mask[tid] = 0;
  for (int i = tid; i < kWPicks; i += nt) U.rlo[i] = 0, U.rhi[i] = 0, U.off[i + 1] = 0;
  if (tid == 0) U.off[0] = 0;
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    if constexpr (DraftTop3) if (i % kTopK >= 3) continue;
    const int id = __ldcg(a.idx + i);
    if (id < 0) continue;
    U.w[i] = __ldcg(a.wts + i);
    atomicOr(&U.mask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  if (tid < 32) {
    int c = tid < kMaskWords ? __popc(U.mask[tid]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < kMaskWords) U.pre[tid] = incl - c;
    if (tid == 31) U.n = incl;
  }
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    if constexpr (DraftTop3) if (i % kTopK >= 3) continue;
    const int id = __ldcg(a.idx + i);
    if (id < 0) continue;
    const int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = i / kTopK;
    U.id[r] = id;
    atomicAdd(&U.off[r + 1], 1);
    if (m < 32) atomicOr(&U.rlo[r], 1u << m);
    else atomicOr(&U.rhi[r], 1u << (m - 32));
  }
  __syncthreads();
  if (tid == 0)
    for (int r = 0; r < U.n; ++r) U.off[r + 1] += U.off[r];
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    if constexpr (DraftTop3) if (i % kTopK >= 3) continue;
    const int id = __ldcg(a.idx + i);
    if (id < 0) continue;
    const int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = i / kTopK;
    const int below = m < 32 ? __popc(U.rlo[r] & ((1u << m) - 1)) : __popc(U.rlo[r]) + __popc(U.rhi[r] & ((1u << (m - 32)) - 1));
    U.pk[U.off[r] + below] = (uint16_t)i;
  }
  __syncthreads();
  // WAVE36A_MOE_UP2CTA_LPT: DSGB10_LPT_UP=1 descending-cnt LPT expert sort for Up kernels.
  // Reuses dead U.rlo/U.rhi scratch (0 extra SMEM) while preserving U.id/U.off/U.pk invariants.
  // Strictly AllowLpt=true (Up only); Down kernels keep AllowLpt=false (ascending expert-id 0-ULP fold).
  if constexpr (AllowLpt) {
    if (a.tetris_up && U.n > 1) {  // W38_3_MOE_BUILD_UNION_W
      dsk::w38::tetris_pack_union_w(U, tid, nt);
    } else if (a.lpt_up && U.n > 1) {
      const int n = U.n;
      const int n_pk = U.off[n];
      for (int r = tid; r < n; r += nt) {
        const int o0 = U.off[r];
        const int my_c = U.off[r + 1] - o0;
        int pos = 0;
        for (int v = 0; v < n; ++v) {
          const int cv = U.off[v + 1] - U.off[v];
          pos += (cv > my_c) || (cv == my_c && v < r);
        }
        U.rlo[pos] = (uint32_t)U.id[r];
        U.rhi[pos] = ((uint32_t)o0 << 16) | (uint32_t)my_c;
      }
      __syncthreads();
      for (int r = tid; r < n; r += nt) {
        U.id[r] = (int)U.rlo[r];
        U.off[r + 1] = (int)(U.rhi[r] & 0xFFFFu);
      }
      __syncthreads();
      for (int i = tid; i < n_pk; i += nt) U.rlo[i] = (uint32_t)U.pk[i];
      if (tid == 0) {
        U.off[0] = 0;
        for (int r = 0; r < n; ++r) U.off[r + 1] += U.off[r];
      }
      __syncthreads();
      for (int r = tid; r < n; r += nt) {
        const int old_o0 = (int)(U.rhi[r] >> 16);
        const int cnt = (int)(U.rhi[r] & 0xFFFFu);
        const int new_o0 = U.off[r];
        for (int j = 0; j < cnt; ++j) U.pk[new_o0 + j] = (uint16_t)U.rlo[old_o0 + j];
      }
      __syncthreads();
    }
  }
}

// moe_up: k_moe_up_r16<2, 4, 2>'s tasks (expert, 32 intermediate rows), weight loads and MMAs. GQ: the groups of 16
// row slots whose sums a pass over the task's weights keeps in registers (an expert picked by more rows takes another
// pass over its weights, from L2).
template <int GQ, bool CS, bool DraftTop3 = false, bool ShEarly = false, bool Compact = false>
__global__ void __launch_bounds__(256, 1) k_moe_up_rg(Params a) {
  constexpr int NT = 2, WN = 2, WK = 4, KU = 2, RB = kMaxRows;
  static_assert(!CS || (kP1 % WK == 0 && kP1 / WK <= 32 && 2 * KU < 32), "no scale-code build");
  __shared__ UnionW U;
  __shared__ float red[WK][RB][64];
  __shared__ int s_next[2];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const int M = a.M;
  const bool odd = lane & 1, lo = t < 2;
  bool waited = true;
  int ntask = kJB;
  if constexpr (!ShEarly) {
    pdl_wait();
    build_union_w<DraftTop3, true>(U, a, M);
    pdl_launch_dependents();
    ntask = kJB * (1 + U.n);
  } else {
    // Mega6C DSGB10_MOE_UP_RG_SH_EARLY: CTAs 0..kJB-1 execute their router-independent shared-expert task
    // immediately (writing a.hq[kWPicks..]/a.hs[kWPicks..], zero reads of U), then wait on the router.
    // CTAs >= kJB wait immediately on the router, build U, and run routed static tasks.
    if ((int)blockIdx.x < kJB) {
      waited = false;
    } else {
      pdl_wait();
      build_union_w<DraftTop3, true>(U, a, M);
      pdl_launch_dependents();
      ntask = kJB * (1 + U.n);
    }
  }
#pragma unroll 1
  for (int task = (int)blockIdx.x, it = 0; task < ntask; ++it) {
    if (a.ctr && (!ShEarly || waited) && threadIdx.x == 0) s_next[it & 1] = (int)gridDim.x + atomicAdd(a.ctr, 1);
    const bool sh = task < kJB;
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
    const bool sh4_fast = a.w.sh_w1_4 != nullptr;
    if ((a.fast_m8 & 1u) && cnt <= 8 && !(sh && !sh4_fast)) {
      const uint64_t wpol = w35_l2_pol(a.weight_ef);
      const bool live = g < cnt;
      const int r0 = live ? (sh ? g : (int)U.pk[o0 + g] / kTopK) : 0;
      const uint8_t* arow = a.xq + (size_t)r0 * kDim + 8 * t;
      const uint8_t* srow = a.xs + (size_t)r0 * kKB1;
      float c[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
      const int e = sh ? 0 : U.id[u];
      const uint8_t* w4[NT];
      const uint8_t* sr4[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
        if (sh) {
          w4[i] = (ti < 2 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4) + (size_t)tile * (kP1 * 32) + g * 4;
        } else {
          w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + ((CS && Compact) ? 0 : (size_t)e * kS13 + (size_t)tile * (kP1 * 32)) + g * 4;
        }
      }
      uint4 ba[KU][NT], bb[KU][NT];
      uint32_t sa[KU][NT], sb[KU][NT];
      const uint32_t* cw[NT];
      uint32_t fl[NT], b4[NT];
      if constexpr (CS) {
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          const ScaleCode& kc = sh ? (ti < 2 ? a.w.sh_c1 : a.w.sh_c3) : (ti < 2 ? a.w.c1 : a.w.c3);
          cw[i] = kc.code + ((sh ? 0 : (size_t)e * kT13) + tile) * kB13;
          b4[i] = kc.base4;
          fl[i] = code_flags_up(cw[i], p0);
        }
      }
      auto comp4 = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int x = 0; x < KU; ++x)
          if (p + x < p1) {
            uint2 av[2];
            uint32_t sfa[2];
            act_frag(av, sfa, arow, srow, p + x, live, odd);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const uint4 w = b[x][i];
              uint32_t sc = s[x][i];
              if constexpr (CS) sc = fl[i] >> (p + x - p0) & 1u ? sc : ((sc >> g) & 0x01010101u) + b4[i];
              mma4(c[i][0], av[0], w.x, sfa[0], sc & 0xFFu);
              mma4(c[i][0], av[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
              mma4(c[i][1], av[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
              mma4(c[i][1], av[1], w.w, sfa[1], sc >> 24);
            }
          }
      };
      if constexpr (CS) {
        auto load4c = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p, const uint32_t (&f)[NT]) {
#pragma unroll
          for (int x = 0; x < KU; ++x)
            if (p + x < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i) b[x][i] = ldg_stream128_pol(w4[i] + (p + x) * 512, wpol);
          if constexpr (Compact) {
#pragma unroll
            for (int x = 0; x < KU; ++x)
              if (p + x < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) s[x][i] = ldg_stream32_pol(cw[i] + p + x, wpol);
#pragma unroll
            for (int i = 0; i < NT; ++i)
              if ((f[i] >> (p - p0)) & ((1u << KU) - 1u))
#pragma unroll
                for (int x = 0; x < KU; ++x)
                  if (p + x < p1 && ((f[i] >> (p - p0)) & (1u << x)))
                    s[x][i] = ldg_stream32_pol(sr4[i] + (sh ? (size_t)(p + x) * 32 : (size_t)s[x][i]), wpol);
          } else {
#pragma unroll
            for (int x = 0; x < KU; ++x)
              if (p + x < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i)
                  s[x][i] = ldg_stream32_sel_pol(f[i] >> (p - p0), 1u << x, sr4[i] + (p + x) * 32, cw[i] + p + x, wpol);
          }
        };
        const uint32_t none[NT] = {};
        load4c(ba, sa, p0, none);
        if (p0 + KU < p1) load4c(bb, sb, p0 + KU, none);
#pragma unroll
        for (int i = 0; i < NT; ++i)
          if (fl[i] & ((1u << 2 * KU) - 1u))
#pragma unroll
            for (int x = 0; x < 2 * KU; ++x)
              if (p0 + x < p1 && (fl[i] >> x & 1u)) {
                const uint32_t cur = x < KU ? sa[x][i] : sb[x - KU][i];
                const uint32_t v = ldg_stream32_pol(sr4[i] + ((Compact && !sh) ? (size_t)cur : (size_t)(p0 + x) * 32), wpol);
                if (x < KU) sa[x][i] = v;
                else sb[x - KU][i] = v;
              }
        for (int p = p0; p < p1; p += 2 * KU) {
          comp4(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4c(ba, sa, p + 2 * KU, fl);
          comp4(bb, sb, p + KU);
          if (p + 3 * KU < p1) load4c(bb, sb, p + 3 * KU, fl);
        }
      } else {
        auto load4 = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p) {
#pragma unroll
          for (int x = 0; x < KU; ++x)
            if (p + x < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                b[x][i] = ldg_stream128_pol(w4[i] + (p + x) * 512, wpol);
                s[x][i] = ldg_stream32_pol(sr4[i] + (p + x) * 32, wpol);
              }
        };
        load4(ba, sa, p0);
        for (int p = p0; p < p1; p += 2 * KU) {
          if (p + KU < p1) load4(bb, sb, p + KU);
          comp4(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4(ba, sa, p + 2 * KU);
          comp4(bb, sb, p + KU);
        }
      }
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
          if (live) red[wi_k][g][rc] = c[i][h][0], red[wi_k][g][rc + 1] = c[i][h][1];
        }
      __syncthreads();
      if (warp < cnt) {
        const int m = warp;
        const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) gs += red[k][m][c0], us += red[k][m][c1];
        float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
        up = fminf(fmaxf(up, -10.f), 10.f);
        gt = fminf(gt, 10.f);
        float h = gt / (1.0f + expf(-gt)) * up;
        int slot = kWPicks + m;
        if (!sh) {
          slot = U.pk[o0 + m];
          h = U.w[slot] * h;
        }
        h = __bfloat162float(__float2bfloat16_rn(h));
        const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
        a.hq[(size_t)slot * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
        if (lane == 0) a.hs[(size_t)slot * kJB + jb] = (uint8_t)e;
      }
      __syncthreads();
    } else
#pragma unroll 1
    for (int s0 = 0; s0 < cnt; s0 += GQ * RB) {
      const uint64_t wpol = w35_l2_pol(a.weight_ef && (s0 + GQ * RB >= cnt));
      int ra[GQ], rb[GQ];  // this lane's rows of each group (slots s0 + 16 q + g and + 8), -1: none
#pragma unroll
      for (int q = 0; q < GQ; ++q) {
        const int sa = s0 + RB * q + g, sb = sa + 8;
        ra[q] = sa < cnt ? (sh ? sa : U.pk[o0 + sa] / kTopK) : -1;
        rb[q] = sb < cnt ? (sh ? sb : U.pk[o0 + sb] / kTopK) : -1;
      }
      const int ng = min(GQ, (cnt - s0 + RB - 1) / RB);  // groups of this pass
      float c[GQ][NT][2][4];
#pragma unroll
      for (int q = 0; q < GQ; ++q)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) c[q][i][h][0] = c[q][i][h][1] = c[q][i][h][2] = c[q][i][h][3] = 0.f;
      // activation fragments of step p for group q: rows ra (the MMA's lower half) and rb (upper); o8: FP8 k order
      auto frag = [&](uint2 (&av)[2], uint2 (&av2)[2], uint32_t (&sfa)[2], int q, int p, bool o8) {
        const int ko = o8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t;
        const bool live = ra[q] >= 0, live2 = rb[q] >= 0, slive = odd ? live2 : live;
        const uint8_t* arow = a.xq + (size_t)(live ? ra[q] : 0) * kDim + ko;
        const uint8_t* arow2 = a.xq + (size_t)(live2 ? rb[q] : 0) * kDim + ko;
        const uint8_t* srowm = a.xs + (size_t)(odd ? (live2 ? rb[q] : 0) : (live ? ra[q] : 0)) * kKB1;
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
      };
      const bool sh4 = a.w.sh_w1_4 != nullptr;
      if (sh && !sh4) {
        const uint8_t* w8[NT][2];
        const uint8_t* sr8[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          const uint8_t* Wm = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
          w8[i][0] = Wm + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
          w8[i][1] = w8[i][0] + 8 * kDim;
          sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
        }
        uint4 c8a[NT][2], c8b[NT][2];
        uint32_t s8a[NT], s8b[NT];
        auto load8 = [&](uint4 (&b)[NT][2], uint32_t (&s)[NT], int p) {
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            b[i][0] = ldg_stream128_pol(w8[i][0] + p * 512, wpol);
            b[i][1] = ldg_stream128_pol(w8[i][1] + p * 512, wpol);
            s[i] = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * p));
          }
        };
        auto comp8 = [&](const uint4 (&b)[NT][2], const uint32_t (&s)[NT], int p) {
#pragma unroll
          for (int q = 0; q < GQ; ++q) {
            if (q >= ng) break;
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            frag(av, av2, sfa, q, p, true);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              mma8h(c[q][i][0], av, av2, sfa, b[i][0], s[i], lo);
              mma8h(c[q][i][1], av, av2, sfa, b[i][1], s[i], lo);
            }
          }
        };
        load8(c8a, s8a, p0);
        for (int p = p0; p < p1; p += 2) {
          if (p + 1 < p1) load8(c8b, s8b, p + 1);
          comp8(c8a, s8a, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load8(c8a, s8a, p + 2);
          comp8(c8b, s8b, p + 1);
        }
      } else {
        const int e = sh ? 0 : U.id[u];
        const uint8_t* w4[NT];
        const uint8_t* sr4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          if (sh) {
            w4[i] = (ti < 2 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)tile * (kP1 * 512) + lane * 16;
            sr4[i] = (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4) + (size_t)tile * (kP1 * 32) + g * 4;
          } else {
            w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
            sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + ((CS && Compact) ? 0 : (size_t)e * kS13 + (size_t)tile * (kP1 * 32)) + g * 4;
          }
        }
        uint4 ba[KU][NT], bb[KU][NT];
        uint32_t sa[KU][NT], sb[KU][NT];
        const uint32_t* cw[NT];  // CS: the tiles' code blocks, raw flags of steps p0.., the pair's base
        uint32_t fl[NT], b4[NT];
        if constexpr (CS) {
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
            const ScaleCode& kc = sh ? (ti < 2 ? a.w.sh_c1 : a.w.sh_c3) : (ti < 2 ? a.w.c1 : a.w.c3);
            cw[i] = kc.code + ((sh ? 0 : (size_t)e * kT13) + tile) * kB13;
            b4[i] = kc.base4;
            fl[i] = code_flags_up(cw[i], p0);
          }
        }
        auto comp4 = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
          for (int x = 0; x < KU; ++x)
            if (p + x < p1) {
#pragma unroll
              for (int q = 0; q < GQ; ++q) {
                if (q >= ng) break;
                uint2 av[2], av2[2];
                uint32_t sfa[2];
                frag(av, av2, sfa, q, p + x, false);
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  const uint4 w = b[x][i];
                  uint32_t sc = s[x][i];
                  if constexpr (CS) sc = fl[i] >> (p + x - p0) & 1u ? sc : ((sc >> g) & 0x01010101u) + b4[i];
                  mma4h(c[q][i][0], av[0], av2[0], w.x, sfa[0], sc & 0xFFu);
                  mma4h(c[q][i][0], av[1], av2[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
                  mma4h(c[q][i][1], av[0], av2[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
                  mma4h(c[q][i][1], av[1], av2[1], w.w, sfa[1], sc >> 24);
                }
              }
            }
        };
        if constexpr (CS) {  // k_moe_up_r16's schedule: a step's word is its code word or, flagged, the raw one
          auto load4c = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p, const uint32_t (&f)[NT]) {
#pragma unroll
            for (int x = 0; x < KU; ++x)
              if (p + x < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) b[x][i] = ldg_stream128_pol(w4[i] + (p + x) * 512, wpol);
            if constexpr (Compact) {
#pragma unroll
              for (int x = 0; x < KU; ++x)
                if (p + x < p1)
#pragma unroll
                  for (int i = 0; i < NT; ++i) s[x][i] = ldg_stream32_pol(cw[i] + p + x, wpol);
#pragma unroll
              for (int i = 0; i < NT; ++i)
                if ((f[i] >> (p - p0)) & ((1u << KU) - 1u))
#pragma unroll
                  for (int x = 0; x < KU; ++x)
                    if (p + x < p1 && ((f[i] >> (p - p0)) & (1u << x)))
                      s[x][i] = ldg_stream32_pol(sr4[i] + (sh ? (size_t)(p + x) * 32 : (size_t)s[x][i]), wpol);
            } else {
#pragma unroll
              for (int x = 0; x < KU; ++x)
                if (p + x < p1)
#pragma unroll
                  for (int i = 0; i < NT; ++i)
                    s[x][i] = ldg_stream32_sel_pol(f[i] >> (p - p0), 1u << x, sr4[i] + (p + x) * 32, cw[i] + p + x, wpol);
            }
          };
          const uint32_t none[NT] = {};
          load4c(ba, sa, p0, none);
          if (p0 + KU < p1) load4c(bb, sb, p0 + KU, none);
#pragma unroll
          for (int i = 0; i < NT; ++i)
            if (fl[i] & ((1u << 2 * KU) - 1u))
#pragma unroll
              for (int x = 0; x < 2 * KU; ++x)
                if (p0 + x < p1 && (fl[i] >> x & 1u)) {
                  const uint32_t cur = x < KU ? sa[x][i] : sb[x - KU][i];
                  const uint32_t v = ldg_stream32_pol(sr4[i] + ((Compact && !sh) ? (size_t)cur : (size_t)(p0 + x) * 32), wpol);
                  if (x < KU) sa[x][i] = v;
                  else sb[x - KU][i] = v;
                }
          for (int p = p0; p < p1; p += 2 * KU) {
            comp4(ba, sa, p);
            if (p + KU >= p1) break;
            if (p + 2 * KU < p1) load4c(ba, sa, p + 2 * KU, fl);
            comp4(bb, sb, p + KU);
            if (p + 3 * KU < p1) load4c(bb, sb, p + 3 * KU, fl);
          }
        } else {
          auto load4 = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p) {
#pragma unroll
            for (int x = 0; x < KU; ++x)
              if (p + x < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  b[x][i] = ldg_stream128_pol(w4[i] + (p + x) * 512, wpol);
                  s[x][i] = ldg_stream32_pol(sr4[i] + (p + x) * 32, wpol);
                }
          };
          load4(ba, sa, p0);
          for (int p = p0; p < p1; p += 2 * KU) {
            if (p + KU < p1) load4(bb, sb, p + KU);
            comp4(ba, sa, p);
            if (p + KU >= p1) break;
            if (p + 2 * KU < p1) load4(ba, sa, p + 2 * KU);
            comp4(bb, sb, p + KU);
          }
        }
      }
      // each group through k_moe_up_r16's reduction and epilogue; rows 0..31 of the task are w1 (gate), 32..63 w3 (up)
#pragma unroll
      for (int q = 0; q < GQ; ++q) {
        if (q >= ng) break;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
            if (ra[q] >= 0) red[wi_k][g][rc] = c[q][i][h][0], red[wi_k][g][rc + 1] = c[q][i][h][1];
            if (rb[q] >= 0) red[wi_k][g + 8][rc] = c[q][i][h][2], red[wi_k][g + 8][rc + 1] = c[q][i][h][3];
          }
        __syncthreads();
        for (int m = warp; m < RB; m += WN * WK) {
          const int sl = s0 + RB * q + m;
          if (sl >= cnt) continue;
          const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
          float gs = 0.f, us = 0.f;
#pragma unroll
          for (int k = 0; k < WK; ++k) gs += red[k][m][c0], us += red[k][m][c1];
          float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
          up = fminf(fmaxf(up, -10.f), 10.f);
          gt = fminf(gt, 10.f);
          float h = gt / (1.0f + expf(-gt)) * up;
          int slot = kWPicks + sl;
          if (!sh) {
            slot = U.pk[o0 + sl];
            h = U.w[slot] * h;
          }
          h = __bfloat162float(__float2bfloat16_rn(h));
          const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
          a.hq[(size_t)slot * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
          if (lane == 0) a.hs[(size_t)slot * kJB + jb] = (uint8_t)e;
        }
        __syncthreads();
      }
    }
    if (a.up_done && threadIdx.x == 0) {
      gpu_signal_inc_ra_atom(a.up_done + (sh ? kRaSharedSlot : U.id[u]));
    }
    if constexpr (ShEarly) {
      if (!waited) {
        pdl_wait();
        build_union_w<DraftTop3, true>(U, a, M);
        pdl_launch_dependents();
        waited = true;
        ntask = kJB * (1 + U.n);
        if (a.ctr) {
          if (threadIdx.x == 0) s_next[0] = (int)gridDim.x + atomicAdd(a.ctr, 1);
          __syncthreads();
          task = s_next[0];
          __syncthreads();
        } else {
          task += (int)gridDim.x;
        }
        continue;
      }
    }
    task = a.ctr ? s_next[it & 1] : task + (int)gridDim.x;
  }
  if (a.ctr) {
    __syncthreads();
    if (threadIdx.x == 0) {
      if (gpu_atomic_add_acq_rel(a.ctr + 1, 1u) == (uint32_t)gridDim.x - 1u) {
        atomicExch(a.ctr, 0);
        atomicExch(a.ctr + 1, 0);
      }
    }
  }
}

// DSGB10_MOE_UP_2CTA: 2-CTA/SM (16 warps/SM, <=128 regs, STACK:0, ~25.5 KB x 2 = 51 KB SMEM <= 100 KB)
// moe_up_rg for M = 17..64 (GQ=2, NT=2, WN=2, WK=4, KU=1 ping-pong, Sh4 compile-time specialized).
// Adjacent-tile pointer folding + KU=1 + GQ=2 keeps regs <= 128 so resident_ctas() launches 96 CTAs (2/SM).
// Identical per-(row, expert) ascending p=p0..p1-1 MMA & SwiGLU order (0-ULP bit-exact).
// WAVE36A_MOE_UP2CTA_LPT: single 1-to-1 unique __noinline__ cold multi-row helper per
// k_moe_up_rg_2cta<CS, DraftTop3, Sh4, ShEarly, Compact> instantiation, taking 1 __shared__ pointer
// (&s_cold = 2 regs) -> single-caller ptxas register coloring -> ALL 15 variants REG<=128, STACK:0, LOCAL:0!
struct Up2CtaColdArgs {
  const uint8_t* xq;
  const uint8_t* xs;
  uint8_t* hq;
  uint8_t* hs;
  const uint8_t* w_base[2];
  const uint8_t* s_base[2];
  const uint32_t* cw0[2];
  uint32_t b4[2];
  const uint16_t* pk_off;
  const float* uw;
  float* red_base;
  int jb;
  int cnt;
  uint32_t flags;  // bit0: weight_ef, bit1: is_sh4, bit2: sh, bit3: is_fp8
};

template <bool CS, bool DraftTop3, bool Sh4, bool ShEarly, bool Compact>
__device__ __noinline__ void moe_up_rg_2cta_cold(const Up2CtaColdArgs* __restrict__ ca) {
  constexpr int NT = 2, WN = 2, WK = 4, RB = kMaxRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const bool odd = lane & 1;
  const uint32_t flags = ca->flags;
  const bool weight_ef = (flags & 1u) != 0;
  const bool sh = (flags & 4u) != 0;
  const bool is_sh4 = Sh4 ? ((flags & 2u) != 0) : false;
  const bool is_fp8 = (!Sh4) ? ((flags & 8u) != 0) : false;
  const int cnt = ca->cnt;

  if constexpr (!Sh4) {
    if (is_fp8) {
      const bool lo = t < 2;
      const uint8_t* w8_0 = ca->w_base[wi_n] + g * 64 + 16 * t;
      const uint8_t* sr8 = ca->s_base[wi_n];
#pragma unroll 1
      for (int s0 = 0; s0 < cnt; s0 += RB) {
        const bool lp = weight_ef && (s0 + RB >= cnt);
        const int sa = s0 + g, sb = sa + 8;
        const bool live = sa < cnt, live2 = sb < cnt, slive = odd ? live2 : live;
        float c[NT][2][4];
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
#pragma unroll 1
        for (int p = p0; p < p1; ++p) {
          const uint64_t wpol = w35_l2_pol(lp);
          const uint32_t sc = __ldg(reinterpret_cast<const uint16_t*>(sr8 + 2 * p));
          uint4 b[NT][2];
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const uint8_t* wp = w8_0 + (size_t)i * 16 * kDim + p * 512;
            b[i][0] = ldg_stream128_pol(wp, wpol);
            b[i][1] = ldg_stream128_pol(wp + 8 * kDim, wpol);
          }
          const int ko = 16 * (t & 1) + 8 * (t >> 1);
          const uint8_t* xq = ca->xq;
          const uint8_t* xs = ca->xs;
          const uint8_t* arow = xq + (size_t)(live ? sa : 0) * kDim + ko;
          const uint8_t* arow2 = xq + (size_t)(live2 ? sb : 0) * kDim + ko;
          const uint8_t* srowm = xs + (size_t)(odd ? (live2 ? sb : 0) : (live ? sa : 0)) * kKB1;
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            mma8h(c[i][0], av, av2, sfa, b[i][0], sc, lo);
            mma8h(c[i][1], av, av2, sfa, b[i][1], sc, lo);
          }
        }
        float* red_base = ca->red_base;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
            if (live) {
              red_base[(wi_k * RB + g) * 64 + rc] = c[i][h][0];
              red_base[(wi_k * RB + g) * 64 + rc + 1] = c[i][h][1];
            }
            if (live2) {
              red_base[(wi_k * RB + g + 8) * 64 + rc] = c[i][h][2];
              red_base[(wi_k * RB + g + 8) * 64 + rc + 1] = c[i][h][3];
            }
          }
        __syncthreads();
        const int jb = ca->jb;
        uint8_t* hq = ca->hq;
        uint8_t* hs = ca->hs;
        for (int m = warp; m < RB; m += WN * WK) {
          const int sl = s0 + m;
          if (sl >= cnt) continue;
          const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
          float gs = 0.f, us = 0.f;
#pragma unroll
          for (int k = 0; k < WK; ++k) gs += red_base[(k * RB + m) * 64 + c0], us += red_base[(k * RB + m) * 64 + c1];
          float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
          up = fminf(fmaxf(up, -10.f), 10.f);
          gt = fminf(gt, 10.f);
          float h = gt / (1.0f + expf(-gt)) * up;
          const int slot = kWPicks + sl;
          h = __bfloat162float(__float2bfloat16_rn(h));
          const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
          hq[(size_t)slot * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
          if (lane == 0) hs[(size_t)slot * kJB + jb] = (uint8_t)e;
        }
        __syncthreads();
      }
      return;
    }
  }

  const uint8_t* w4_0 = ca->w_base[wi_n] + lane * 16;
  const uint8_t* sr4_0 = ca->s_base[wi_n] + g * 4;
#pragma unroll 1
  for (int s0 = 0; s0 < cnt; s0 += RB) {
    const bool lp = weight_ef && (s0 + RB >= cnt);
    const int sa = s0 + g, sb = sa + 8;
    const uint16_t* pk_off = ca->pk_off;
    const int ra = sa < cnt ? (sh ? sa : (int)pk_off[sa] / kTopK) : -1;
    const int rb = sb < cnt ? (sh ? sb : (int)pk_off[sb] / kTopK) : -1;
    const bool live = ra >= 0, live2 = rb >= 0, slive = odd ? live2 : live;
    float c[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
    uint4 ba[NT], bb[NT];
    uint32_t sa_w[NT], sb_w[NT];
    if constexpr (CS) {
      const uint32_t* cw0 = ca->cw0[wi_n];
      const uint32_t b4 = ca->b4[wi_n];
      const uint32_t fl0 = code_flags_up(cw0, p0);
      const uint32_t fl1 = code_flags_up(cw0 + kB13, p0);
      auto load4c = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p, uint32_t f0, uint32_t f1) {
        const uint64_t wpol = w35_l2_pol(lp);
        b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
        b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
        if constexpr (Compact) {
          s[0] = ldg_stream32_pol(cw0 + p, wpol);
          s[1] = ldg_stream32_pol(cw0 + kB13 + p, wpol);
          if ((f0 >> (p - p0)) & 1u) s[0] = ldg_stream32_pol(sr4_0 + (is_sh4 ? (size_t)p * 32 : (size_t)s[0]), wpol);
          if ((f1 >> (p - p0)) & 1u) s[1] = ldg_stream32_pol(sr4_0 + (is_sh4 ? (size_t)(kP1 + p) * 32 : (size_t)s[1]), wpol);
        } else {
          s[0] = ((f0 >> (p - p0)) & 1u) ? ldg_stream32_pol(sr4_0 + p * 32, wpol) : ldg_stream32_pol(cw0 + p, wpol);
          s[1] = ((f1 >> (p - p0)) & 1u) ? ldg_stream32_pol(sr4_0 + (kP1 + p) * 32, wpol) : ldg_stream32_pol(cw0 + kB13 + p, wpol);
        }
      };
      auto comp4c = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
        const uint32_t sc0 = ((fl0 >> (p - p0)) & 1u) ? s[0] : ((s[0] >> g) & 0x01010101u) + b4;
        const uint32_t sc1 = ((fl1 >> (p - p0)) & 1u) ? s[1] : ((s[1] >> g) & 0x01010101u) + b4;
        const uint8_t* xq = ca->xq;
        const uint8_t* xs = ca->xs;
        const uint8_t* arow = xq + (size_t)(live ? ra : 0) * kDim + 8 * t;
        const uint8_t* arow2 = xq + (size_t)(live2 ? rb : 0) * kDim + 8 * t;
        const uint8_t* srowm = xs + (size_t)(odd ? (live2 ? rb : 0) : (live ? ra : 0)) * kKB1;
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma4h(c[0][0], av[0], av2[0], b[0].x, sfa[0], sc0 & 0xFFu);
        mma4h(c[0][0], av[1], av2[1], b[0].y, sfa[1], (sc0 >> 8) & 0xFFu);
        mma4h(c[0][1], av[0], av2[0], b[0].z, sfa[0], (sc0 >> 16) & 0xFFu);
        mma4h(c[0][1], av[1], av2[1], b[0].w, sfa[1], sc0 >> 24);
        mma4h(c[1][0], av[0], av2[0], b[1].x, sfa[0], sc1 & 0xFFu);
        mma4h(c[1][0], av[1], av2[1], b[1].y, sfa[1], (sc1 >> 8) & 0xFFu);
        mma4h(c[1][1], av[0], av2[0], b[1].z, sfa[0], (sc1 >> 16) & 0xFFu);
        mma4h(c[1][1], av[1], av2[1], b[1].w, sfa[1], sc1 >> 24);
      };
      load4c(ba, sa_w, p0, 0u, 0u);
      if (p0 + 1 < p1) load4c(bb, sb_w, p0 + 1, 0u, 0u);
      if ((fl0 | fl1) & 3u) {
        const uint64_t wpol = w35_l2_pol(lp);
        if (fl0 & 1u) sa_w[0] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sa_w[0] : (size_t)p0 * 32), wpol);
        if (fl1 & 1u) sa_w[1] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sa_w[1] : (size_t)(kP1 + p0) * 32), wpol);
        if (p0 + 1 < p1 && (fl0 & 2u)) sb_w[0] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sb_w[0] : (size_t)(p0 + 1) * 32), wpol);
        if (p0 + 1 < p1 && (fl1 & 2u)) sb_w[1] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sb_w[1] : (size_t)(kP1 + p0 + 1) * 32), wpol);
      }
#pragma unroll 1
      for (int p = p0; p < p1; p += 2) {
        comp4c(ba, sa_w, p);
        if (p + 1 >= p1) break;
        if (p + 2 < p1) load4c(ba, sa_w, p + 2, fl0, fl1);
        comp4c(bb, sb_w, p + 1);
        if (p + 3 < p1) load4c(bb, sb_w, p + 3, fl0, fl1);
      }
    } else {
      auto load4 = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p) {
        const uint64_t wpol = w35_l2_pol(lp);
        b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
        s[0] = ldg_stream32_pol(sr4_0 + p * 32, wpol);
        b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
        s[1] = ldg_stream32_pol(sr4_0 + (kP1 + p) * 32, wpol);
      };
      auto comp4 = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
        const uint8_t* xq = ca->xq;
        const uint8_t* xs = ca->xs;
        const uint8_t* arow = xq + (size_t)(live ? ra : 0) * kDim + 8 * t;
        const uint8_t* arow2 = xq + (size_t)(live2 ? rb : 0) * kDim + 8 * t;
        const uint8_t* srowm = xs + (size_t)(odd ? (live2 ? rb : 0) : (live ? ra : 0)) * kKB1;
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint4 w = b[i];
          const uint32_t sc = s[i];
          mma4h(c[i][0], av[0], av2[0], w.x, sfa[0], sc & 0xFFu);
          mma4h(c[i][0], av[1], av2[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
          mma4h(c[i][1], av[0], av2[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
          mma4h(c[i][1], av[1], av2[1], w.w, sfa[1], sc >> 24);
        }
      };
      load4(ba, sa_w, p0);
#pragma unroll 1
      for (int p = p0; p < p1; p += 2) {
        if (p + 1 < p1) load4(bb, sb_w, p + 1);
        comp4(ba, sa_w, p);
        if (p + 1 >= p1) break;
        if (p + 2 < p1) load4(ba, sa_w, p + 2);
        comp4(bb, sb_w, p + 1);
      }
    }
    float* red_base = ca->red_base;
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
        if (live) {
          red_base[(wi_k * RB + g) * 64 + rc] = c[i][h][0];
          red_base[(wi_k * RB + g) * 64 + rc + 1] = c[i][h][1];
        }
        if (live2) {
          red_base[(wi_k * RB + g + 8) * 64 + rc] = c[i][h][2];
          red_base[(wi_k * RB + g + 8) * 64 + rc + 1] = c[i][h][3];
        }
      }
    __syncthreads();
    const int jb = ca->jb;
    uint8_t* hq = ca->hq;
    uint8_t* hs = ca->hs;
    const float* uw = ca->uw;
    for (int m = warp; m < RB; m += WN * WK) {
      const int sl = s0 + m;
      if (sl >= cnt) continue;
      const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < WK; ++k) gs += red_base[(k * RB + m) * 64 + c0], us += red_base[(k * RB + m) * 64 + c1];
      float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
      up = fminf(fmaxf(up, -10.f), 10.f);
      gt = fminf(gt, 10.f);
      float h = gt / (1.0f + expf(-gt)) * up;
      int slot = kWPicks + sl;
      if (!sh) {
        slot = (int)pk_off[sl];
        h = uw[slot] * h;
      }
      h = __bfloat162float(__float2bfloat16_rn(h));
      const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
      hq[(size_t)slot * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
      if (lane == 0) hs[(size_t)slot * kJB + jb] = (uint8_t)e;
    }
    __syncthreads();
  }
}

template <bool CS, bool DraftTop3 = false, bool Sh4 = true, bool ShEarly = false, bool Compact = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_rg_2cta(Params a) {
  constexpr int NT = 2, WN = 2, WK = 4, RB = kMaxRows;
  static_assert(!CS || (kP1 % WK == 0 && kP1 / WK <= 32), "no scale-code build");
  __shared__ UnionW U;
  __shared__ float red[WK][RB][64];
  __shared__ int s_next[2];
  __shared__ Up2CtaColdArgs s_cold;
  const int M = a.M;

  if constexpr (ShEarly) {
    // Mega10C DSGB10_MOE_UP_R16_2CTA_SH + Wave 36A: Phase 1 executes router-independent shared-expert tasks
    // (0..kJB-1) BEFORE pdl_wait() (writing a.hq[kWPicks..]/a.hs[kWPicks..], zero reads of U).
    // Delegates to the 0-stack __noinline__ helper so k_moe_up_rg_2cta stays REG<=128, STACK:0, LOCAL:0!
#pragma unroll 1
    for (int jb = (int)blockIdx.x; jb < kJB; jb += (int)gridDim.x) {
      if (threadIdx.x == 0) {
        s_cold.xq = a.xq;
        s_cold.xs = a.xs;
        s_cold.hq = a.hq;
        s_cold.hs = a.hs;
        s_cold.red_base = &red[0][0][0];
        s_cold.jb = jb;
        s_cold.cnt = M;
        if constexpr (!Sh4) {
          s_cold.w_base[0] = a.w.sh_w1 + (size_t)(4 * jb) * 8 * kDim;
          s_cold.w_base[1] = a.w.sh_w3 + (size_t)(4 * jb) * 8 * kDim;
          s_cold.s_base[0] = a.w.sh_s1 + (size_t)jb * kKB1;
          s_cold.s_base[1] = a.w.sh_s3 + (size_t)jb * kKB1;
          s_cold.flags = 8u | 4u | (a.weight_ef ? 1u : 0u);
        } else {
          const size_t tile0 = (size_t)(2 * jb);
          s_cold.w_base[0] = a.w.sh_w1_4 + tile0 * (kP1 * 512);
          s_cold.w_base[1] = a.w.sh_w3_4 + tile0 * (kP1 * 512);
          s_cold.s_base[0] = a.w.sh_s1_4 + tile0 * (kP1 * 32);
          s_cold.s_base[1] = a.w.sh_s3_4 + tile0 * (kP1 * 32);
          if constexpr (CS) {
            s_cold.cw0[0] = a.w.sh_c1.code + tile0 * kB13;
            s_cold.cw0[1] = a.w.sh_c3.code + tile0 * kB13;
            s_cold.b4[0] = a.w.sh_c1.base4;
            s_cold.b4[1] = a.w.sh_c3.base4;
          }
          s_cold.pk_off = nullptr;
          s_cold.uw = nullptr;
          s_cold.flags = 4u | 2u | (a.weight_ef ? 1u : 0u);
        }
      }
      __syncthreads();
      moe_up_rg_2cta_cold<CS, DraftTop3, Sh4, ShEarly, Compact>(&s_cold);
      if (a.up_done && threadIdx.x == 0) gpu_signal_inc_ra_atom(a.up_done + kRaSharedSlot);
    }
  }

  pdl_wait();
  build_union_w<DraftTop3, true>(U, a, M);
  pdl_launch_dependents();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK;
  constexpr int kDP = kP1 / WK;
  const int p1 = p0 + kDP;
  const bool odd = lane & 1;
  int task = (int)blockIdx.x;
  if constexpr (ShEarly) {
    if ((int)blockIdx.x < kJB) {
      if (a.ctr) {
        if (threadIdx.x == 0) {
          const int cb = ((int)gridDim.x >= kJB) ? (int)gridDim.x : kJB;
          s_next[0] = cb + atomicAdd(a.ctr, 1);
        }
        __syncthreads();
        task = s_next[0];
        __syncthreads();
      } else {
        task = ((int)gridDim.x >= kJB) ? ((int)blockIdx.x + (int)gridDim.x) : (kJB + (int)blockIdx.x);
      }
    }
  }

#pragma unroll 1
  for (int it = 0; task < kJB * (1 + U.n); ++it) {
    if (a.ctr && threadIdx.x == 0) {
      const int cb = ShEarly ? (((int)gridDim.x >= kJB) ? (int)gridDim.x : kJB) : (int)gridDim.x;
      s_next[it & 1] = cb + atomicAdd(a.ctr, 1);
    }
    const bool sh = ShEarly ? false : (task < kJB);
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
    if ((a.fast_m8 & 1u) && cnt <= 8 && !(!Sh4 && !ShEarly && sh)) {
      const bool is_sh4 = (Sh4 && !ShEarly) ? sh : false;
      const size_t e = is_sh4 ? 0 : (size_t)U.id[u];
      const size_t tile0 = (size_t)(2 * jb);
      const uint8_t* w4_0 = (is_sh4 ? (wi_n == 0 ? a.w.sh_w1_4 : a.w.sh_w3_4)
                                    : ((wi_n == 0 ? a.w.w1 : a.w.w3) + e * kW13)) +
                            tile0 * (kP1 * 512) + lane * 16;
      const uint8_t* sr4_0 =
          (is_sh4 ? ((wi_n == 0 ? a.w.sh_s1_4 : a.w.sh_s3_4) + tile0 * (kP1 * 32))
                  : ((wi_n == 0 ? a.w.s1 : a.w.s3) + ((CS && Compact) ? 0 : (e * kS13 + tile0 * (kP1 * 32))))) +
          g * 4;
      const bool live = g < cnt;
      const int r0 = live ? (sh ? g : (int)U.pk[o0 + g] / kTopK) : 0;
      const uint8_t* arow = a.xq + (size_t)r0 * kDim + 8 * t;
      const uint8_t* srow = a.xs + (size_t)r0 * kKB1;
      float c[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
      uint4 ba[NT], bb[NT];
      uint32_t sa[NT], sb[NT];
      if constexpr (CS) {
        const ScaleCode& kc = is_sh4 ? (wi_n == 0 ? a.w.sh_c1 : a.w.sh_c3) : (wi_n == 0 ? a.w.c1 : a.w.c3);
        const uint32_t* cw0 = kc.code + ((is_sh4 ? 0 : e * kT13) + tile0) * kB13;
        const uint32_t b4 = kc.base4;
        const uint32_t fl0 = code_flags_up(cw0, p0);
        const uint32_t fl1 = code_flags_up(cw0 + kB13, p0);
        auto load4c = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p, uint32_t f0, uint32_t f1) {
          const uint64_t wpol = w35_l2_pol(a.weight_ef);
          b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
          b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
          if constexpr (Compact) {
            s[0] = ldg_stream32_pol(cw0 + p, wpol);
            s[1] = ldg_stream32_pol(cw0 + kB13 + p, wpol);
            if ((f0 >> (p - p0)) & 1u) s[0] = ldg_stream32_pol(sr4_0 + (is_sh4 ? (size_t)p * 32 : (size_t)s[0]), wpol);
            if ((f1 >> (p - p0)) & 1u) s[1] = ldg_stream32_pol(sr4_0 + (is_sh4 ? (size_t)(kP1 + p) * 32 : (size_t)s[1]), wpol);
          } else {
            s[0] = ((f0 >> (p - p0)) & 1u) ? ldg_stream32_pol(sr4_0 + p * 32, wpol) : ldg_stream32_pol(cw0 + p, wpol);
            s[1] = ((f1 >> (p - p0)) & 1u) ? ldg_stream32_pol(sr4_0 + (kP1 + p) * 32, wpol) : ldg_stream32_pol(cw0 + kB13 + p, wpol);
          }
        };
        auto comp4c = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
          const uint32_t sc0 = ((fl0 >> (p - p0)) & 1u) ? s[0] : ((s[0] >> g) & 0x01010101u) + b4;
          const uint32_t sc1 = ((fl1 >> (p - p0)) & 1u) ? s[1] : ((s[1] >> g) & 0x01010101u) + b4;
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live, odd);
          mma4(c[0][0], av[0], b[0].x, sfa[0], sc0 & 0xFFu);
          mma4(c[0][0], av[1], b[0].y, sfa[1], (sc0 >> 8) & 0xFFu);
          mma4(c[0][1], av[0], b[0].z, sfa[0], (sc0 >> 16) & 0xFFu);
          mma4(c[0][1], av[1], b[0].w, sfa[1], sc0 >> 24);
          mma4(c[1][0], av[0], b[1].x, sfa[0], sc1 & 0xFFu);
          mma4(c[1][0], av[1], b[1].y, sfa[1], (sc1 >> 8) & 0xFFu);
          mma4(c[1][1], av[0], b[1].z, sfa[0], (sc1 >> 16) & 0xFFu);
          mma4(c[1][1], av[1], b[1].w, sfa[1], sc1 >> 24);
        };
        load4c(ba, sa, p0, 0u, 0u);
        if (p0 + 1 < p1) load4c(bb, sb, p0 + 1, 0u, 0u);
        if ((fl0 | fl1) & 3u) {
          const uint64_t wpol = w35_l2_pol(a.weight_ef);
          if (fl0 & 1u) sa[0] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sa[0] : (size_t)p0 * 32), wpol);
          if (fl1 & 1u) sa[1] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sa[1] : (size_t)(kP1 + p0) * 32), wpol);
          if (p0 + 1 < p1 && (fl0 & 2u)) sb[0] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sb[0] : (size_t)(p0 + 1) * 32), wpol);
          if (p0 + 1 < p1 && (fl1 & 2u)) sb[1] = ldg_stream32_pol(sr4_0 + ((Compact && !is_sh4) ? (size_t)sb[1] : (size_t)(kP1 + p0 + 1) * 32), wpol);
        }
#pragma unroll 1
        for (int p = p0; p < p1; p += 2) {
          comp4c(ba, sa, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load4c(ba, sa, p + 2, fl0, fl1);
          comp4c(bb, sb, p + 1);
          if (p + 3 < p1) load4c(bb, sb, p + 3, fl0, fl1);
        }
      } else {
        auto load4 = [&](uint4 (&b)[NT], uint32_t (&s)[NT], int p) {
          const uint64_t wpol = w35_l2_pol(a.weight_ef);
          b[0] = ldg_stream128_pol(w4_0 + p * 512, wpol);
          s[0] = ldg_stream32_pol(sr4_0 + p * 32, wpol);
          b[1] = ldg_stream128_pol(w4_0 + (kP1 + p) * 512, wpol);
          s[1] = ldg_stream32_pol(sr4_0 + (kP1 + p) * 32, wpol);
        };
        auto comp4 = [&](const uint4 (&b)[NT], const uint32_t (&s)[NT], int p) {
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live, odd);
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const uint4 w = b[i];
            const uint32_t sc = s[i];
            mma4(c[i][0], av[0], w.x, sfa[0], sc & 0xFFu);
            mma4(c[i][0], av[1], w.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[i][1], av[0], w.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[i][1], av[1], w.w, sfa[1], sc >> 24);
          }
        };
        load4(ba, sa, p0);
#pragma unroll 1
        for (int p = p0; p < p1; p += 2) {
          if (p + 1 < p1) load4(bb, sb, p + 1);
          comp4(ba, sa, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load4(ba, sa, p + 2);
          comp4(bb, sb, p + 1);
        }
      }
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int rc = moe_red_col(g, 16 * (wi_n * NT + i) + 8 * h + 2 * t);
          if (live) red[wi_k][g][rc] = c[i][h][0], red[wi_k][g][rc + 1] = c[i][h][1];
        }
      __syncthreads();
      const int jb_e = task % kJB;
      const int u_e = sh ? 0 : task / kJB - 1;
      const int o0_e = sh ? 0 : U.off[u_e];
      const int cnt_e = sh ? a.M : U.off[u_e + 1] - o0_e;
      if (warp < cnt_e) {
        const int m = warp;
        const int c0 = moe_red_col(m, lane), c1 = moe_red_col(m, 32 + lane);
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) gs += red[k][m][c0], us += red[k][m][c1];
        float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
        up = fminf(fmaxf(up, -10.f), 10.f);
        gt = fminf(gt, 10.f);
        float h = gt / (1.0f + expf(-gt)) * up;
        int slot = kWPicks + m;
        if (!sh) {
          slot = U.pk[o0_e + m];
          h = U.w[slot] * h;
        }
        h = __bfloat162float(__float2bfloat16_rn(h));
        const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
        a.hq[(size_t)slot * kInter + 32 * jb_e + lane] = (uint8_t)quant_e4m3(h, e);
        if (lane == 0) a.hs[(size_t)slot * kJB + jb_e] = (uint8_t)e;
      }
      __syncthreads();
    } else {
      if (threadIdx.x == 0) {
        s_cold.xq = a.xq;
        s_cold.xs = a.xs;
        s_cold.hq = a.hq;
        s_cold.hs = a.hs;
        s_cold.red_base = &red[0][0][0];
        s_cold.jb = jb;
        s_cold.cnt = cnt;
        if (!Sh4 && !ShEarly && sh) {
          if constexpr (!Sh4 && !ShEarly) {
            s_cold.w_base[0] = a.w.sh_w1 + (size_t)(4 * jb) * 8 * kDim;
            s_cold.w_base[1] = a.w.sh_w3 + (size_t)(4 * jb) * 8 * kDim;
            s_cold.s_base[0] = a.w.sh_s1 + (size_t)jb * kKB1;
            s_cold.s_base[1] = a.w.sh_s3 + (size_t)jb * kKB1;
            s_cold.flags = 8u | 4u | (a.weight_ef ? 1u : 0u);
          }
        } else {
          const bool is_sh4 = (Sh4 && !ShEarly) ? sh : false;
          const size_t e = is_sh4 ? 0 : (size_t)U.id[u];
          const size_t tile0 = (size_t)(2 * jb);
          s_cold.w_base[0] = (is_sh4 ? a.w.sh_w1_4 : (a.w.w1 + e * kW13)) + tile0 * (kP1 * 512);
          s_cold.w_base[1] = (is_sh4 ? a.w.sh_w3_4 : (a.w.w3 + e * kW13)) + tile0 * (kP1 * 512);
          s_cold.s_base[0] = is_sh4 ? (a.w.sh_s1_4 + tile0 * (kP1 * 32))
                                    : (a.w.s1 + ((CS && Compact) ? 0 : (e * kS13 + tile0 * (kP1 * 32))));
          s_cold.s_base[1] = is_sh4 ? (a.w.sh_s3_4 + tile0 * (kP1 * 32))
                                    : (a.w.s3 + ((CS && Compact) ? 0 : (e * kS13 + tile0 * (kP1 * 32))));
          if constexpr (CS) {
            const ScaleCode& kc0 = is_sh4 ? a.w.sh_c1 : a.w.c1;
            const ScaleCode& kc1 = is_sh4 ? a.w.sh_c3 : a.w.c3;
            const size_t co = ((is_sh4 ? 0 : e * kT13) + tile0) * kB13;
            s_cold.cw0[0] = kc0.code + co;
            s_cold.cw0[1] = kc1.code + co;
            s_cold.b4[0] = kc0.base4;
            s_cold.b4[1] = kc1.base4;
          }
          s_cold.pk_off = U.pk + o0;
          s_cold.uw = U.w;
          s_cold.flags = (sh ? 4u : 0u) | (is_sh4 ? 2u : 0u) | (a.weight_ef ? 1u : 0u);
        }
      }
      __syncthreads();
      moe_up_rg_2cta_cold<CS, DraftTop3, Sh4, ShEarly, Compact>(&s_cold);
    }
    if (a.up_done && threadIdx.x == 0) {
      gpu_signal_inc_ra_atom(a.up_done + (sh ? kRaSharedSlot : U.id[task / kJB - 1]));
    }
    task = a.ctr ? s_next[it & 1] : task + (int)gridDim.x;
  }
  if (a.ctr) {
    __syncthreads();
    if (threadIdx.x == 0) {
      if (gpu_atomic_add_acq_rel(a.ctr + 1, 1u) == (uint32_t)gridDim.x - 1u) {
        atomicExch(a.ctr, 0);
        atomicExch(a.ctr + 1, 0);
      }
    }
  }
}  // end k_moe_up_rg_2cta

// moe_down: k_moe_down_r16<8, 4>'s units, rounds and fold; a unit's rows in groups of 16 slots on the weights in its
// warp's registers, its outputs (bf16) by row. CS: w2's scales from their 1-bit code, as k_moe_down_r16.
template <bool CS, bool DraftTop3 = false>
__global__ void __launch_bounds__(256, 1) k_moe_down_rg(Params a) {
  constexpr int W = 8, R = 4, RB = kMaxRows, kOut = (kWRows * 16 * R + 32 * W - 1) / (32 * W);  // outputs per thread
  __shared__ __nv_bfloat16 outs[2][W][kWRows][16];  // a round's outputs: [its units][row][the unit's tile's columns]
  __shared__ UnionW U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool odd = lane & 1, lo = t < 2;
  const int tile0 = blockIdx.x * R;
  build_union_w<DraftTop3>(U, a, M);  // the router finished before moe_up let this grid start
  const bool sh4 = a.w.sh_w2_4 != nullptr;
  const int nr = U.n * R, nunits = nr + (sh4 ? R : 2 * R), nround = (nunits + W - 1) / W;
  __shared__ uint32_t sfl[CS ? (kWPicks + 1) * R : 1];  // CS: routed + MXFP4 shared raw flags
  if constexpr (CS) {
    const int nfl = nr + (sh4 ? R : 0);
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr)
        sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
      else
        sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }

  auto loadw = [&](uint4 (&b)[kP2], int q) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
    }
  };
  auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
    loadw(b, q);
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const uint8_t* sr = a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = ldg_stream32(sr + p * 32);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = ldg_stream32(sr + p * 32);
    } else {
      const int tile = tile0 + (q - nr) / 2;
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };
  auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
    loadw(b, q);
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const bool cmp = a.w.c2.compact != 0;
      const uint8_t* raw_s = cmp ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32));
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[CS ? q : 0], lane, x, y, cmp);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32), sfl[CS ? q : 0], lane, x, y);
    } else {
      const int tile = tile0 + (q - nr) / 2;
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
    }
  };
  // unit q's outputs (bf16) into o [row][column of its tile]. routed(step): calls step(p, scale word) for its 9 steps
  // in order; shared(p): the FP8 shared expert's scale word of step p.
  auto comp = [&](const uint4 (&b)[kP2], int q, __nv_bfloat16 (&o)[kWRows][16], auto&& routed, auto&& shared) {
    const bool sh = q >= nr, sh_fp8 = sh && !sh4;
    const int u = sh ? 0 : q / R;
    const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
    const int col = sh_fp8 ? 8 * ((q - nr) & 1) + 2 * t : 2 * t;
#pragma unroll 1
    for (int s0 = 0; s0 < cnt; s0 += RB) {
      float c[2][4] = {};
      const int sa = s0 + g, sb = sa + 8;
      const bool live = sa < cnt, live2 = sb < cnt, slive = odd ? live2 : live;
      const int pa = live ? (sh ? kWPicks + sa : U.pk[o0 + sa]) : 0, pb = live2 ? (sh ? kWPicks + sb : U.pk[o0 + sb]) : 0;
      const int ko = sh_fp8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t;
      const uint8_t* arow = a.hq + (size_t)pa * kInter + ko;
      const uint8_t* arow2 = a.hq + (size_t)pb * kInter + ko;
      const uint8_t* srowm = a.hs + (size_t)(odd ? pb : pa) * kJB;
      if (!sh_fp8) {
        routed([&](int p, uint32_t sc) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], sc & 0xFFu);
          mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
          mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
          mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], sc >> 24);
        });
      } else {
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma8h(c[0], av, av2, sfa, b[p], shared(p), lo);
        }
      }
      const int ma = sh ? sa : pa / kTopK, mb = sh ? sb : pb / kTopK;  // the slots' rows
      if (live) {
        o[ma][col] = __float2bfloat16_rn(c[0][0]), o[ma][col + 1] = __float2bfloat16_rn(c[0][1]);
        if (!sh_fp8) o[ma][col + 8] = __float2bfloat16_rn(c[1][0]), o[ma][col + 9] = __float2bfloat16_rn(c[1][1]);
      }
      if (live2) {
        o[mb][col] = __float2bfloat16_rn(c[0][2]), o[mb][col + 1] = __float2bfloat16_rn(c[0][3]);
        if (!sh_fp8) o[mb][col + 8] = __float2bfloat16_rn(c[1][2]), o[mb][col + 9] = __float2bfloat16_rn(c[1][3]);
      }
    }
  };
  auto comp_raw = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q, __nv_bfloat16 (&o)[kWRows][16]) {
    comp(b, q, o,
         [&](auto&& step) {
#pragma unroll
           for (int p = 0; p < kP2; ++p) step(p, s[p]);
         },
         [&](int p) { return s[p]; });
  };
  auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q, __nv_bfloat16 (&o)[kWRows][16]) {
    comp(b, q, o,
         [&](auto&& step) {
           if (q < nr) {
             const bool cmp = a.w.c2.compact != 0;
             const uint8_t* raw_s = cmp ? a.w.s2 : (a.w.s2 + (size_t)U.id[q / R] * kS2 + (size_t)(tile0 + q % R) * (kP2 * 32));
             code_steps_down(sfl[CS ? q : 0], x, y, g, a.w.c2.base4, raw_s, step, cmp);
           } else
             code_steps_down(sfl[CS ? q : 0], x, y, g, a.w.sh_c2.base4,
                             a.w.sh_s2_4 + (size_t)(tile0 + (q - nr)) * (kP2 * 32), step);
         },
         [&](int p) { return __shfl_sync(~0u, x, p); });
  };
  // round k's units folded into this thread's sums: per output, its tile's routed units of the round in order (rows
  // that picked the expert), then the shared expert's unit if it is in the round (k_moe_down_r16's fold)
  float v[kOut];
#pragma unroll
  for (int j = 0; j < kOut; ++j) v[j] = 0.f;
  auto fold = [&](int k, const __nv_bfloat16 (&ob)[W][kWRows][16]) {
#pragma unroll
    for (int j = 0; j < kOut; ++j) {
      const int o = threadIdx.x + 32 * W * j;
      if (o >= M * 16 * R) break;
      const int m = o / (16 * R), col = o % (16 * R), tile = col / 16, c16 = col % 16;
      float x = v[j];
      for (int jj = tile; jj < W; jj += R) {
        const int q = k * W + jj;
        if (q >= nr) break;
        const int uu = q / R;
        if (m < 32 ? (U.rlo[uu] >> m & 1u) : (U.rhi[uu] >> (m - 32) & 1u)) x += __bfloat162float(ob[jj][m][c16]);
      }
      const int js = nr + (sh4 ? tile : 2 * tile + (c16 >> 3)) - k * W;
      if (js >= 0 && js < W) x += __bfloat162float(ob[js][m][c16]);
      v[j] = x;
    }
  };

  uint4 ba[kP2], bb[kP2];
  int q = warp;
  if constexpr (CS) {
    uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
    if (q < nunits) load_cs(ba, xa, ya, q);
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; k += 2, q += 2 * W) {
      if (q + W < nunits) load_cs(bb, xb, yb, q + W);
      if (q < nunits) comp_cs(ba, xa, ya, q, outs[0][warp]);
      __syncthreads();
      fold(k, outs[0]);
      if (k + 1 >= nround) break;
      if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
      if (q + W < nunits) comp_cs(bb, xb, yb, q + W, outs[1][warp]);
      __syncthreads();
      fold(k + 1, outs[1]);
    }
  } else {
    uint32_t sa[kP2], sb[kP2];
    if (q < nunits) load(ba, sa, q);
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; k += 2, q += 2 * W) {
      if (q + W < nunits) load(bb, sb, q + W);
      if (q < nunits) comp_raw(ba, sa, q, outs[0][warp]);
      __syncthreads();
      fold(k, outs[0]);
      if (k + 1 >= nround) break;
      if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
      if (q + W < nunits) comp_raw(bb, sb, q + W, outs[1][warp]);
      __syncthreads();  // also: every thread's fold of round k is done before round k + 2 rewrites outs[0]
      fold(k + 1, outs[1]);
    }
  }
#pragma unroll
  for (int j = 0; j < kOut; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= M * 16 * R) break;
    a.y[(size_t)(o / (16 * R)) * kDim + 16 * tile0 + o % (16 * R)] = v[j];
  }
}

// DSGB10_MOE_DOWN_2CTA: 2-CTA/SM (16 warps/SM, <=128 regs, STACK:0, ~31.1 KB x 2 = 62.2 KB SMEM <= 100 KB)
// moe_down_rg for M <= 64. Single-buffered outs[W][kWRows][16] (16 KB vs 32 KB) + 3-step rolling weight
// pipeline (bw[3] = 12 regs vs 72 regs) + Sh4 specialization. Exact ascending p=0..8 MMA and fold order (0-ULP).
template <bool CS, bool DraftTop3 = false, bool Sh4 = true, bool Compact = false>
__global__ void __launch_bounds__(256, 2) k_moe_down_rg_2cta(Params a) {
  constexpr int W = 8, R = 4, RB = kMaxRows, kOut = (kWRows * 16 * R + 32 * W - 1) / (32 * W);
  __shared__ __nv_bfloat16 outs[W][kWRows][16];
  __shared__ UnionW U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool odd = lane & 1;
  // WAVE34D_MOE_RG_STRIP_R64: support strip tile_off for R=33..64
  const int tile0 = a.tile_off + blockIdx.x * R;
  build_union_w<DraftTop3>(U, a, M);
  const int nr = U.n * R, nunits = nr + (Sh4 ? R : 2 * R), nround = (nunits + W - 1) / W;
  __shared__ uint32_t sfl[CS ? (kWPicks + 1) * R : 1];
  if constexpr (CS) {
    const int nfl = nr + (Sh4 ? R : 0);
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr)
        sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q >> 2] * kT2 + tile0 + (q & 3)) * kB2 + kP2);
      else if constexpr (Sh4)
        sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }
  float v[kOut];
#pragma unroll
  for (int j = 0; j < kOut; ++j) v[j] = 0.f;

  if (warp < nr && (lane & 7) == 0) {
    const uint8_t* wp = a.w.w2 + (size_t)U.id[warp >> 2] * kW2 +
                        (size_t)(tile0 + (warp & 3)) * (kP2 * 512) + lane * 16;
#pragma unroll
    for (int p = 0; p < 3; ++p) asm volatile("prefetch.global.L2 [%0];" ::"l"(wp + p * 512));
  }
  pdl_wait();
  pdl_launch_dependents();

#pragma unroll 1
  for (int k = 0; k < nround; ++k) {
    const int q = k * W + warp;
    if (q < nunits) {
      if (!Sh4 && q >= nr) {
        if constexpr (!Sh4) {
          const bool lo = t < 2;
          const int qq = q - nr, tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
          const int col = 8 * (qq & 1) + 2 * t;
          const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
          const uint8_t* sr = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
          const uint32_t xs = __ldg(reinterpret_cast<const uint16_t*>(sr) + min(lane, kP2 - 1));
#pragma unroll 1
          for (int s0 = 0; s0 < M; s0 += RB) {
            float c[4] = {};
            uint4 bw[3];
            bw[0] = ldg_stream128(w + 0 * 512);
            bw[1] = ldg_stream128(w + 1 * 512);
            bw[2] = ldg_stream128(w + 2 * 512);
            const int sa = s0 + g, sb = sa + 8;
            const bool live = sa < M, live2 = sb < M, slive = odd ? live2 : live;
            const int pa = live ? (kWPicks + sa) : 0, pb = live2 ? (kWPicks + sb) : 0;
            const int ko = 16 * (t & 1) + 8 * (t >> 1);
            const uint8_t* arow = a.hq + (size_t)pa * kInter + ko;
            const uint8_t* arow2 = a.hq + (size_t)pb * kInter + ko;
            const uint8_t* srowm = a.hs + (size_t)(odd ? pb : pa) * kJB;
#pragma unroll
            for (int p = 0; p < kP2; ++p) {
              const uint4 wv = bw[p % 3];
              uint2 av[2], av2[2];
              uint32_t sfa[2];
              act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
              mma8h(c, av, av2, sfa, wv, __shfl_sync(~0u, xs, p), lo);
              if (p + 3 < kP2) bw[p % 3] = ldg_stream128(w + (p + 3) * 512);
            }
            if (live) outs[warp][sa][col] = __float2bfloat16_rn(c[0]), outs[warp][sa][col + 1] = __float2bfloat16_rn(c[1]);
            if (live2) outs[warp][sb][col] = __float2bfloat16_rn(c[2]), outs[warp][sb][col + 1] = __float2bfloat16_rn(c[3]);
          }
        }
      } else {
        const bool sh = Sh4 ? (q >= nr) : false;
        const int u = sh ? 0 : (q >> 2);
        const int rem = sh ? (q - nr) : (q & 3);
        const int tile = tile0 + rem;
        const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
        const int col = 2 * t;
        const size_t e = sh ? 0 : (size_t)U.id[u];
        const uint8_t* w = (sh ? a.w.sh_w2_4 : (a.w.w2 + e * kW2)) + (size_t)tile * (kP2 * 512) + lane * 16;
        const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                                  : ((CS && Compact) ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32)));
        [[maybe_unused]] uint32_t xc = 0, yc = 0;
        if constexpr (CS) {
          if constexpr (Compact) {
            if (sh)
              code_load_down_t<false>(a.w.sh_c2.code + (size_t)tile * kB2, raw_s, sfl[q], lane, xc, yc);
            else
              code_load_down_t<true>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[q], lane, xc, yc);
          } else {
            const uint32_t* cblk = sh ? (a.w.sh_c2.code + (size_t)tile * kB2)
                                      : (a.w.c2.code + (e * kT2 + tile) * kB2);
            code_load_down_t<false>(cblk, raw_s, sfl[q], lane, xc, yc);
          }
        }
#pragma unroll 1
        for (int s0 = 0; s0 < cnt; s0 += RB) {
          float c[2][4] = {};
          uint4 bw[3];
          bw[0] = ldg_stream128(w + 0 * 512);
          bw[1] = ldg_stream128(w + 1 * 512);
          bw[2] = ldg_stream128(w + 2 * 512);
          [[maybe_unused]] uint32_t sw[CS ? 1 : 3];
          if constexpr (!CS) {
            const uint8_t* sr = raw_s + g * 4;
            sw[0] = ldg_stream32(sr + 0 * 32);
            sw[1] = ldg_stream32(sr + 1 * 32);
            sw[2] = ldg_stream32(sr + 2 * 32);
          }
          const int sa = s0 + g, sb = sa + 8;
          const bool live = sa < cnt, live2 = sb < cnt, slive = odd ? live2 : live;
          const int pa = live ? (sh ? kWPicks + sa : U.pk[o0 + sa]) : 0;
          const int pb = live2 ? (sh ? kWPicks + sb : U.pk[o0 + sb]) : 0;
          const uint8_t* arow = a.hq + (size_t)pa * kInter + 8 * t;
          const uint8_t* arow2 = a.hq + (size_t)pb * kInter + 8 * t;
          const uint8_t* srowm = a.hs + (size_t)(odd ? pb : pa) * kJB;
          if constexpr (CS) {
            const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
            auto mma_step = [&](int p, uint32_t sc) {
              const uint4 wv = bw[p % 3];
              uint2 av[2], av2[2];
              uint32_t sfa[2];
              act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
              mma4h(c[0], av[0], av2[0], wv.x, sfa[0], sc & 0xFFu);
              mma4h(c[0], av[1], av2[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
              mma4h(c[1], av[0], av2[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
              mma4h(c[1], av[1], av2[1], wv.w, sfa[1], sc >> 24);
              if (p + 3 < kP2) bw[p % 3] = ldg_stream128(w + (p + 3) * 512);
            };
            if constexpr (!Compact)
              code_steps_down_t<false>(sfl[q], xc, yc, g, base4, raw_s, mma_step);
            else if constexpr (!Sh4)
              code_steps_down_t<true>(sfl[q], xc, yc, g, base4, raw_s, mma_step);
            else
              code_steps_down(sfl[q], xc, yc, g, base4, raw_s, mma_step, !sh);
          } else {
            const uint8_t* sr = raw_s + g * 4;
#pragma unroll
            for (int p = 0; p < kP2; ++p) {
              const uint4 wv = bw[p % 3];
              const uint32_t sc = sw[p % 3];
              uint2 av[2], av2[2];
              uint32_t sfa[2];
              act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
              mma4h(c[0], av[0], av2[0], wv.x, sfa[0], sc & 0xFFu);
              mma4h(c[0], av[1], av2[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
              mma4h(c[1], av[0], av2[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
              mma4h(c[1], av[1], av2[1], wv.w, sfa[1], sc >> 24);
              if (p + 3 < kP2) {
                bw[p % 3] = ldg_stream128(w + (p + 3) * 512);
                sw[p % 3] = ldg_stream32(sr + (p + 3) * 32);
              }
            }
          }
          const int ma = sh ? sa : pa / kTopK, mb = sh ? sb : pb / kTopK;
          if (live) {
            outs[warp][ma][col] = __float2bfloat16_rn(c[0][0]);
            outs[warp][ma][col + 1] = __float2bfloat16_rn(c[0][1]);
            outs[warp][ma][col + 8] = __float2bfloat16_rn(c[1][0]);
            outs[warp][ma][col + 9] = __float2bfloat16_rn(c[1][1]);
          }
          if (live2) {
            outs[warp][mb][col] = __float2bfloat16_rn(c[0][2]);
            outs[warp][mb][col + 1] = __float2bfloat16_rn(c[0][3]);
            outs[warp][mb][col + 8] = __float2bfloat16_rn(c[1][2]);
            outs[warp][mb][col + 9] = __float2bfloat16_rn(c[1][3]);
          }
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kOut; ++j) {
      const int o = threadIdx.x + 32 * W * j;
      if (o >= M * 16 * R) break;
      const int m = o / (16 * R), col = o % (16 * R), tile = col / 16, c16 = col % 16;
      float x = v[j];
      for (int jj = tile; jj < W; jj += R) {
        const int qq = k * W + jj;
        if (qq >= nr) break;
        const int uu = qq >> 2;
        if (m < 32 ? (U.rlo[uu] >> m & 1u) : (U.rhi[uu] >> (m - 32) & 1u)) x += __bfloat162float(outs[jj][m][c16]);
      }
      const int js = nr + (Sh4 ? tile : 2 * tile + (c16 >> 3)) - k * W;
      if (js >= 0 && js < W) x += __bfloat162float(outs[js][m][c16]);
      v[j] = x;
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < kOut; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= M * 16 * R) break;
    a.y[(size_t)(o / (16 * R)) * kDim + 16 * tile0 + o % (16 * R)] = v[j];
  }
}  // end k_moe_down_rg_2cta

// v8 Reserve Bet: Compact single-fold Wide64 MoE down for M <= 32 (eliminates ~60-72 per-round CTA barriers
// and dense fold() passes per layer; disjoint per-(row, expert_ord) SMEM writes + 1 barrier + 1 ascending-ID fold).
constexpr int kWRows32 = 32, kWPicks32 = kWRows32 * kTopK;

struct UnionW32 {
  int n;
  int id[kWPicks32];
  int off[kWPicks32 + 1];
  uint16_t pk[kWPicks32];
  uint32_t rlo[kWPicks32];
  uint8_t ord[kWPicks32];  // for pick i = m*6+k: ascending expert-ID ordinal 0..K-1 within row m
  uint32_t mask[kMaskWords];
  int pre[kMaskWords];
};

template <bool DraftTop3 = false>
__device__ void build_union_w32(UnionW32& U, const Params& a, int M) {
  constexpr int K = DraftTop3 ? 3 : kTopK;
  const int tid = threadIdx.x, nt = blockDim.x, ne = M * kTopK;
  if (tid < kMaskWords) U.mask[tid] = 0;
  for (int i = tid; i < kWPicks32; i += nt) U.rlo[i] = 0, U.off[i + 1] = 0;
  if (tid == 0) U.off[0] = 0;
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    if constexpr (DraftTop3) if (i % kTopK >= 3) continue;
    const int id = __ldcg(a.idx + i);
    if (id < 0) continue;
    atomicOr(&U.mask[id >> 5], 1u << (id & 31));
  }
  if (tid < M) {
    int e[K];
#pragma unroll
    for (int j = 0; j < K; ++j) e[j] = __ldcg(a.idx + tid * kTopK + j);
#pragma unroll
    for (int j = 0; j < K; ++j) {
      int c = 0;
#pragma unroll
      for (int jj = 0; jj < K; ++jj)
        if (jj != j && (e[jj] < e[j] || (e[jj] == e[j] && jj < j))) ++c;
      U.ord[tid * kTopK + j] = (uint8_t)c;
    }
  }
  __syncthreads();
  if (tid < 32) {
    int c = tid < kMaskWords ? __popc(U.mask[tid]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < kMaskWords) U.pre[tid] = incl - c;
    if (tid == 31) U.n = incl;
  }
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    if constexpr (DraftTop3) if (i % kTopK >= 3) continue;
    const int id = __ldcg(a.idx + i);
    if (id < 0) continue;
    const int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = i / kTopK;
    U.id[r] = id;
    atomicAdd(&U.off[r + 1], 1);
    atomicOr(&U.rlo[r], 1u << m);
  }
  __syncthreads();
  if (tid == 0)
    for (int r = 0; r < U.n; ++r) U.off[r + 1] += U.off[r];
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    if constexpr (DraftTop3) if (i % kTopK >= 3) continue;
    const int id = __ldcg(a.idx + i);
    if (id < 0) continue;
    const int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = i / kTopK;
    const int below = __popc(U.rlo[r] & ((1u << m) - 1));
    U.pk[U.off[r] + below] = (uint16_t)i;
  }
  __syncthreads();
}

// Wave 19B (MiaAI e2cca501): runtime env-gated (default OFF: 0,0,0) SM-balanced T=7 grid=46 compact down geometry.
struct DownGeom {
  int wide = 0;
  int r16 = 0;
  int small = 0;
};

static const DownGeom& down_geom() {
  static const DownGeom g = [] {
    DownGeom r{};
    if (const char* v = getenv("DSGB10_DOWN_GEOM")) {
      sscanf(v, "%d,%d,%d", &r.wide, &r.r16, &r.small);
      if (r.wide || r.r16 || r.small)
        fprintf(stderr, "moe: DSGB10_DOWN_GEOM=%d,%d,%d (SM-balanced T=7 grid=46 compact down, 0-ULP)\n",
                r.wide, r.r16, r.small);
    }
    return r;
  }();
  return g;
}

template <bool CS, bool DraftTop3 = false, int W = 8, int R = 4, int MinBlocks = 1, bool Compact = false>
__global__ void __launch_bounds__(32 * W, MinBlocks) k_moe_down_rg_compact32(Params a) {
  constexpr int RB = kMaxRows, K = DraftTop3 ? 3 : kTopK;
  constexpr int kCols = 16 * R, kStride = kCols + 2;
  constexpr int kOut32 = (kWRows32 * kCols + 32 * W - 1) / (32 * W);
  constexpr bool kDynOuts = (R > 4);
  constexpr bool kOverlap = (kT2 % R) != 0;
  constexpr int kLastCta = (kT2 + R - 1) / R - 1;
  constexpr int kOverlapCols = kOverlap ? (kLastCta * R - (kT2 - R)) * 16 : 0;
  extern __shared__ __align__(16) __nv_bfloat16 outs_dyn[];
  __shared__ __align__(16) __nv_bfloat16 outs_stat[kDynOuts ? 1 : kWRows32 * (K + 1) * kStride];
  __nv_bfloat16* const outs = kDynOuts ? outs_dyn : outs_stat;
  auto out_at = [&](int m, int s, int col) -> __nv_bfloat16& { return outs[(m * (K + 1) + s) * kStride + col]; };
  __shared__ UnionW32 U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool odd = lane & 1, lo = t < 2;
  const int tile0 = kOverlap ? min(int(blockIdx.x) * R, kT2 - R) : (a.tile_off + int(blockIdx.x) * R);
  for (int i = threadIdx.x; i < (M * (K + 1) * kStride) / 2; i += 32 * W)
    reinterpret_cast<uint32_t*>(outs)[i] = 0u;
  build_union_w32<DraftTop3>(U, a, M);
  const bool sh4 = a.w.sh_w2_4 != nullptr;
  const int nr = U.n * R, nunits = nr + (sh4 ? R : 2 * R);
  const int nfl = nr + (sh4 ? R : 0);
  auto q_div = [](int qv) -> int {
    if constexpr (R == 4) return qv >> 2;
    else if constexpr (R == 2) return qv >> 1;
    else if constexpr (R == 1) return qv;
    else return qv / R;
  };
  auto q_mod = [](int qv) -> int {
    if constexpr (R == 4) return qv & 3;
    else if constexpr (R == 2) return qv & 1;
    else if constexpr (R == 1) return 0;
    else return qv % R;
  };
  __shared__ uint32_t sfl[CS ? (kWPicks32 + 1) * R : 1];
  if constexpr (CS) {
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr)
        sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q_div(q)] * kT2 + tile0 + q_mod(q)) * kB2 + kP2);
      else
        sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }

  auto loadw = [&](uint4 (&b)[kP2], int q) {
    if (q < nr) {
      const int u = q_div(q), tile = tile0 + q_mod(q);
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
    } else {
      const int qq = q - nr, tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
    }
  };
  auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
    loadw(b, q);
    if (q < nr) {
      const int u = q_div(q), tile = tile0 + q_mod(q);
      const uint8_t* sr = a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = ldg_stream32(sr + p * 32);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = ldg_stream32(sr + p * 32);
    } else {
      const int tile = tile0 + ((q - nr) >> 1);
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };
  auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
    loadw(b, q);
    if (q < nr) {
      const int u = q_div(q), tile = tile0 + q_mod(q);
      const size_t e = U.id[u];
      const uint8_t* raw_s = Compact ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32));
      code_load_down_t<Compact>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[CS ? q : 0], lane, x, y);
    } else if (sh4) {
      const int tile = tile0 + (q - nr);
      code_load_down_t<false>(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32), sfl[CS ? q : 0], lane, x, y);
    } else {
      const int tile = tile0 + ((q - nr) >> 1);
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile >> 1) * kKB2) + min(lane, kP2 - 1));
    }
  };
  auto comp = [&](const uint4 (&b)[kP2], int q, auto&& routed, auto&& shared) {
    const bool sh = q >= nr, sh_fp8 = sh && !sh4;
    const int u = sh ? 0 : q_div(q);
    const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
    const int col = sh_fp8 ? 16 * ((q - nr) >> 1) + 8 * ((q - nr) & 1) + 2 * t
                           : 16 * (sh ? (q - nr) : q_mod(q)) + 2 * t;
#pragma unroll 1
    for (int s0 = 0; s0 < cnt; s0 += RB) {
      float c[2][4] = {};
      const int sa = s0 + g, sb = sa + 8;
      const bool live = sa < cnt, live2 = sb < cnt, slive = odd ? live2 : live;
      const int pa = live ? (sh ? kWPicks + sa : U.pk[o0 + sa]) : 0;
      const int pb = live2 ? (sh ? kWPicks + sb : U.pk[o0 + sb]) : 0;
      const int ko = sh_fp8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t;
      const uint8_t* arow = a.hq + (size_t)pa * kInter + ko;
      const uint8_t* arow2 = a.hq + (size_t)pb * kInter + ko;
      const uint8_t* srowm = a.hs + (size_t)(odd ? pb : pa) * kJB;
      if (!sh_fp8) {
        routed([&](int p, uint32_t sc) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], sc & 0xFFu);
          mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
          mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
          mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], sc >> 24);
        });
      } else {
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma8h(c[0], av, av2, sfa, b[p], shared(p), lo);
        }
      }
      if (live) {
        const int ma = sh ? sa : pa / kTopK;
        const int oa = sh ? K : U.ord[pa];
        out_at(ma, oa, col) = __float2bfloat16_rn(c[0][0]);
        out_at(ma, oa, col + 1) = __float2bfloat16_rn(c[0][1]);
        if (!sh_fp8) {
          out_at(ma, oa, col + 8) = __float2bfloat16_rn(c[1][0]);
          out_at(ma, oa, col + 9) = __float2bfloat16_rn(c[1][1]);
        }
      }
      if (live2) {
        const int mb = sh ? sb : pb / kTopK;
        const int ob = sh ? K : U.ord[pb];
        out_at(mb, ob, col) = __float2bfloat16_rn(c[0][2]);
        out_at(mb, ob, col + 1) = __float2bfloat16_rn(c[0][3]);
        if (!sh_fp8) {
          out_at(mb, ob, col + 8) = __float2bfloat16_rn(c[1][2]);
          out_at(mb, ob, col + 9) = __float2bfloat16_rn(c[1][3]);
        }
      }
    }
  };
  auto comp_raw = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q) {
    comp(b, q,
         [&](auto&& step) {
#pragma unroll
           for (int p = 0; p < kP2; ++p) step(p, s[p]);
         },
         [&](int p) { return s[p]; });
  };
  auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q) {
    comp(b, q,
         [&](auto&& step) {
           if (q < nr) {
             const uint8_t* raw_s = Compact ? a.w.s2 : (a.w.s2 + (size_t)U.id[q_div(q)] * kS2 + (size_t)(tile0 + q_mod(q)) * (kP2 * 32));
             code_steps_down_t<Compact>(sfl[CS ? q : 0], x, y, g, a.w.c2.base4, raw_s, step);
           } else
             code_steps_down_t<false>(sfl[CS ? q : 0], x, y, g, a.w.sh_c2.base4,
                                      a.w.sh_s2_4 + (size_t)(tile0 + (q - nr)) * (kP2 * 32), step);
         },
         [&](int p) { return __shfl_sync(~0u, x, p); });
  };

  uint4 ba[kP2], bb[kP2];
  int q = warp;
  if constexpr (CS) {
    uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
    if (q < nunits) load_cs(ba, xa, ya, q);
    pdl_wait();
    pdl_launch_dependents();
    for (; q < nunits; q += 2 * W) {
      if (q + W < nunits) load_cs(bb, xb, yb, q + W);
      comp_cs(ba, xa, ya, q);
      if (q + W >= nunits) break;
      if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
      comp_cs(bb, xb, yb, q + W);
    }
  } else {
    uint32_t sa[kP2], sb[kP2];
    if (q < nunits) load(ba, sa, q);
    pdl_wait();
    pdl_launch_dependents();
    for (; q < nunits; q += 2 * W) {
      if (q + W < nunits) load(bb, sb, q + W);
      comp_raw(ba, sa, q);
      if (q + W >= nunits) break;
      if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
      comp_raw(bb, sb, q + W);
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int j = 0; j < kOut32; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= M * kCols) break;
    const int m = o / kCols, col = o % kCols;
    if constexpr (kOverlap) {
      if (int(blockIdx.x) == kLastCta && col < kOverlapCols) continue;
    }
    float x = 0.f;
#pragma unroll
    for (int s = 0; s <= K; ++s) x += __bfloat162float(out_at(m, s, col));
    a.y[(size_t)m * kDim + 16 * tile0 + col] = x;
  }
}

// Wave 35B: isolated __noinline__ cold multi-row (cnt > 8 or !FAST_M8) helper shared by
// k_moe_down_rg_compact32_2cta (R=4, R=2) and k_moe_down_rg_compact64_2cta (R=2) so all 2-CTA/SM
// kernels keep REG <= 128, STACK: 0!
template <bool CS, int K, int R, bool Sh4, bool Compact, bool Coherent = false>
__device__ __noinline__ void moe_down_rg_compact_multi_row(const uint8_t* __restrict__ hq,
                                                           const uint8_t* __restrict__ hs,
                                                           const uint8_t* __restrict__ w,
                                                           const uint8_t* __restrict__ raw_s,
                                                           uint32_t sfl_q, uint32_t xc, uint32_t yc,
                                                           uint32_t base4, const uint16_t* __restrict__ pk_off,
                                                           const uint8_t* __restrict__ ord, int cnt,
                                                           uint32_t flags, __nv_bfloat16* __restrict__ outs_base) {
  constexpr int RB = kMaxRows, kStride = 16 * R + 2;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const bool odd = lane & 1;
  const bool weight_ef = (flags & 1u) != 0;
  const bool sh = (flags & 2u) != 0;
  const int rem = (int)(flags >> 2);
  const int col = 16 * rem + 2 * t;
#pragma unroll 1
  for (int s0 = 0; s0 < cnt; s0 += RB) {
    const uint64_t wpol = w35_l2_pol(weight_ef && (s0 + RB >= cnt));
    float c[2][4] = {};
    uint4 bw[3];
    bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
    bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
    bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
    [[maybe_unused]] uint32_t sw[CS ? 1 : 3];
    if constexpr (!CS) {
      const uint8_t* sr = raw_s + g * 4;
      sw[0] = ldg_stream32_pol(sr + 0 * 32, wpol);
      sw[1] = ldg_stream32_pol(sr + 1 * 32, wpol);
      sw[2] = ldg_stream32_pol(sr + 2 * 32, wpol);
    }
    const int sa = s0 + g, sb = sa + 8;
    const bool live = sa < cnt, live2 = sb < cnt, slive = odd ? live2 : live;
    const int pa = live ? (sh ? kWPicks + sa : (int)pk_off[sa]) : 0;
    const int pb = live2 ? (sh ? kWPicks + sb : (int)pk_off[sb]) : 0;
    const uint8_t* arow = hq + (size_t)pa * kInter + 8 * t;
    const uint8_t* arow2 = hq + (size_t)pb * kInter + 8 * t;
    const uint8_t* srowm = hs + (size_t)(odd ? pb : pa) * kJB;
    if constexpr (CS) {
      auto mma_step = [&](int p, uint32_t sc) {
        const uint4 wv = bw[p % 3];
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        if constexpr (Coherent) act_frag2_cg(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        else act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma4h(c[0], av[0], av2[0], wv.x, sfa[0], sc & 0xFFu);
        mma4h(c[0], av[1], av2[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
        mma4h(c[1], av[0], av2[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
        mma4h(c[1], av[1], av2[1], wv.w, sfa[1], sc >> 24);
        if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
      };
      if constexpr (!Compact)
        code_steps_down_t<false>(sfl_q, xc, yc, g, base4, raw_s, mma_step);
      else if constexpr (!Sh4 && !Coherent)
        code_steps_down_t<true>(sfl_q, xc, yc, g, base4, raw_s, mma_step);
      else
        code_steps_down(sfl_q, xc, yc, g, base4, raw_s, mma_step, !sh);
    } else {
      const uint8_t* sr = raw_s + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        const uint4 wv = bw[p % 3];
        const uint32_t sc = sw[p % 3];
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        if constexpr (Coherent) act_frag2_cg(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        else act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma4h(c[0], av[0], av2[0], wv.x, sfa[0], sc & 0xFFu);
        mma4h(c[0], av[1], av2[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
        mma4h(c[1], av[0], av2[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
        mma4h(c[1], av[1], av2[1], wv.w, sfa[1], sc >> 24);
        if (p + 3 < kP2) {
          bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          sw[p % 3] = ldg_stream32_pol(sr + (p + 3) * 32, wpol);
        }
      }
    }
    if (live) {
      const int ma = sh ? sa : pa / kTopK;
      const int oa = sh ? K : (int)ord[pa];
      __nv_bfloat16* o = outs_base + (ma * (K + 1) + oa) * kStride + col;
      o[0] = __float2bfloat16_rn(c[0][0]);
      o[1] = __float2bfloat16_rn(c[0][1]);
      o[8] = __float2bfloat16_rn(c[1][0]);
      o[9] = __float2bfloat16_rn(c[1][1]);
    }
    if (live2) {
      const int mb = sh ? sb : pb / kTopK;
      const int ob = sh ? K : (int)ord[pb];
      __nv_bfloat16* o = outs_base + (mb * (K + 1) + ob) * kStride + col;
      o[0] = __float2bfloat16_rn(c[0][2]);
      o[1] = __float2bfloat16_rn(c[0][3]);
      o[8] = __float2bfloat16_rn(c[1][2]);
      o[9] = __float2bfloat16_rn(c[1][3]);
    }
  }
}

// DSGB10_MOE_DOWN_2CTA + Wave 35B DSGB10_MOE_DOWN_R2 + WEIGHT_EF + FAST_M8:
// R=4: ~36.7 KB SMEM (80 CTAs full, 48+32 strip).
// R=2: ~19.3 KB SMEM (160 CTAs full, 96 CTAs Strip 0 = 2.0 CTAs/SM, 64 CTAs Strip 1 = 0 idle SMs!).
template <bool CS, bool DraftTop3 = false, bool Sh4 = true, bool Compact = false, int R = 4>
__global__ void __launch_bounds__(256, 2) k_moe_down_rg_compact32_2cta(Params a) {
  static_assert(R == 2 || R == 4, "k_moe_down_rg_compact32_2cta expects R == 2 or R == 4");
  constexpr int W = 8, RB = kMaxRows, K = DraftTop3 ? 3 : kTopK;
  constexpr int kCols = 16 * R, kStride = kCols + 2;
  constexpr int kOut32 = (kWRows32 * kCols + 32 * W - 1) / (32 * W);
  __shared__ __align__(16) __nv_bfloat16 outs[kWRows32][K + 1][kStride];
  __shared__ UnionW32 U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool odd = lane & 1;
  const int tile0 = a.tile_off + blockIdx.x * R;
  auto q_div = [](int qv) -> int {
    if constexpr (R == 4) return qv >> 2;
    else return qv >> 1;
  };
  auto q_mod = [](int qv) -> int {
    if constexpr (R == 4) return qv & 3;
    else return qv & 1;
  };
  for (int i = threadIdx.x; i < (M * (K + 1) * kStride) / 2; i += 256)
    reinterpret_cast<uint32_t*>(outs)[i] = 0u;
  build_union_w32<DraftTop3>(U, a, M);
  const int nr = U.n * R, nunits = nr + (Sh4 ? R : 2 * R);
  const int nfl = nr + (Sh4 ? R : 0);
  __shared__ uint32_t sfl[CS ? (kWPicks32 + 1) * R : 1];
  if constexpr (CS) {
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr)
        sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q_div(q)] * kT2 + tile0 + q_mod(q)) * kB2 + kP2);
      else if constexpr (Sh4)
        sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }
  if (warp < nr && (lane & 7) == 0) {
    const uint8_t* wp = a.w.w2 + (size_t)U.id[q_div(warp)] * kW2 +
                        (size_t)(tile0 + q_mod(warp)) * (kP2 * 512) + lane * 16;
#pragma unroll
    for (int p = 0; p < 3; ++p) asm volatile("prefetch.global.L2 [%0];" ::"l"(wp + p * 512));
  }
  pdl_wait();
  pdl_launch_dependents();

#pragma unroll 1
  for (int q = warp; q < nunits; q += W) {
    if (!Sh4 && q >= nr) {
      if constexpr (!Sh4) {
        const bool lo = t < 2;
        const int qq = q - nr, tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
        const int col = 16 * (qq >> 1) + 8 * (qq & 1) + 2 * t;
        const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
        const uint8_t* sr = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
        const uint32_t xs = __ldg(reinterpret_cast<const uint16_t*>(sr) + min(lane, kP2 - 1));
#pragma unroll 1
        for (int s0 = 0; s0 < M; s0 += RB) {
          const uint64_t wpol = w35_l2_pol(a.weight_ef && (s0 + RB >= M));
          float c[4] = {};
          uint4 bw[3];
          bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
          bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
          bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
          const int sa = s0 + g, sb = sa + 8;
          const bool live = sa < M, live2 = sb < M, slive = odd ? live2 : live;
          const int pa = live ? (kWPicks + sa) : 0, pb = live2 ? (kWPicks + sb) : 0;
          const int ko = 16 * (t & 1) + 8 * (t >> 1);
          const uint8_t* arow = a.hq + (size_t)pa * kInter + ko;
          const uint8_t* arow2 = a.hq + (size_t)pb * kInter + ko;
          const uint8_t* srowm = a.hs + (size_t)(odd ? pb : pa) * kJB;
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = bw[p % 3];
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
            mma8h(c, av, av2, sfa, wv, __shfl_sync(~0u, xs, p), lo);
            if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          }
          if (live) {
            outs[sa][K][col] = __float2bfloat16_rn(c[0]);
            outs[sa][K][col + 1] = __float2bfloat16_rn(c[1]);
          }
          if (live2) {
            outs[sb][K][col] = __float2bfloat16_rn(c[2]);
            outs[sb][K][col + 1] = __float2bfloat16_rn(c[3]);
          }
        }
      }
    } else {
      const bool sh = Sh4 ? (q >= nr) : false;
      const int u = sh ? 0 : q_div(q);
      const int rem = sh ? (q - nr) : q_mod(q);
      const int tile = tile0 + rem;
      const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
      const int col = 16 * rem + 2 * t;
      const size_t e = sh ? 0 : (size_t)U.id[u];
      const uint8_t* w = (sh ? a.w.sh_w2_4 : (a.w.w2 + e * kW2)) + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                                : ((CS && Compact) ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32)));
      [[maybe_unused]] uint32_t xc = 0, yc = 0;
      if constexpr (CS) {
        const uint64_t spol = w35_l2_pol(a.weight_ef);
        if constexpr (Compact) {
          if (sh)
            code_load_down_pol<false>(a.w.sh_c2.code + (size_t)tile * kB2, raw_s, sfl[q], lane, xc, yc, spol);
          else
            code_load_down_pol<true>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[q], lane, xc, yc, spol);
        } else {
          const uint32_t* cblk = sh ? (a.w.sh_c2.code + (size_t)tile * kB2)
                                    : (a.w.c2.code + (e * kT2 + tile) * kB2);
          code_load_down_pol<false>(cblk, raw_s, sfl[q], lane, xc, yc, spol);
        }
      }
      if ((a.fast_m8 & 2u) && cnt <= 8) {
        const uint64_t wpol = w35_l2_pol(a.weight_ef);
        float c[2][4] = {};
        uint4 bw[3];
        bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
        bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
        bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
        [[maybe_unused]] uint32_t sw[CS ? 1 : 3];
        if constexpr (!CS) {
          const uint8_t* sr = raw_s + g * 4;
          sw[0] = ldg_stream32_pol(sr + 0 * 32, wpol);
          sw[1] = ldg_stream32_pol(sr + 1 * 32, wpol);
          sw[2] = ldg_stream32_pol(sr + 2 * 32, wpol);
        }
        const bool live = g < cnt;
        const int pa = live ? (sh ? kWPicks + g : (int)U.pk[o0 + g]) : 0;
        const uint8_t* arow = a.hq + (size_t)pa * kInter + 8 * t;
        const uint8_t* srow = a.hs + (size_t)pa * kJB;
        if constexpr (CS) {
          const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
          auto mma_step = [&](int p, uint32_t sc) {
            const uint4 wv = bw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag(av, sfa, arow, srow, p, live, odd);
            mma4(c[0], av[0], wv.x, sfa[0], sc & 0xFFu);
            mma4(c[0], av[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[1], av[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[1], av[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          };
          if constexpr (!Compact)
            code_steps_down_t<false>(sfl[q], xc, yc, g, base4, raw_s, mma_step);
          else if constexpr (!Sh4)
            code_steps_down_t<true>(sfl[q], xc, yc, g, base4, raw_s, mma_step);
          else
            code_steps_down(sfl[q], xc, yc, g, base4, raw_s, mma_step, !sh);
        } else {
          const uint8_t* sr = raw_s + g * 4;
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = bw[p % 3];
            const uint32_t sc = sw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag(av, sfa, arow, srow, p, live, odd);
            mma4(c[0], av[0], wv.x, sfa[0], sc & 0xFFu);
            mma4(c[0], av[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[1], av[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[1], av[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) {
              bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
              sw[p % 3] = ldg_stream32_pol(sr + (p + 3) * 32, wpol);
            }
          }
        }
        if (live) {
          const int ma = sh ? g : pa / kTopK;
          const int oa = sh ? K : U.ord[pa];
          outs[ma][oa][col] = __float2bfloat16_rn(c[0][0]);
          outs[ma][oa][col + 1] = __float2bfloat16_rn(c[0][1]);
          outs[ma][oa][col + 8] = __float2bfloat16_rn(c[1][0]);
          outs[ma][oa][col + 9] = __float2bfloat16_rn(c[1][1]);
        }
      } else {
        const uint32_t flags = ((uint32_t)rem << 2) | (sh ? 2u : 0u) | (a.weight_ef ? 1u : 0u);
        moe_down_rg_compact_multi_row<CS, K, R, Sh4, Compact>(
            a.hq, a.hs, w, raw_s, CS ? sfl[q] : 0u, xc, yc,
            CS ? (sh ? a.w.sh_c2.base4 : a.w.c2.base4) : 0u,
            U.pk + o0, U.ord, cnt, flags, &outs[0][0][0]);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kOut32; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= M * kCols) break;
    const int m = o / kCols, col = o % kCols;
    float x = 0.f;
#pragma unroll
    for (int s = 0; s <= K; ++s) x += __bfloat162float(outs[m][s][col]);
    a.y[(size_t)m * kDim + 16 * tile0 + col] = x;
  }
}  // end k_moe_down_rg_compact32_2cta

// WAVE36B_MOE_REDASYNC_R64: Isolated __noinline__ FP8 shared-expert helper for !Sh4 RedAsync Down kernels.
// Passes CTA-uniform args via 1 __shared__ pointer (2 ABI regs instead of 16) -> 100% STACK:0 on all !Sh4 variants!
struct ShFp8RaArgs {
  const uint8_t* hq;
  const uint8_t* hs;
  const uint8_t* sh_w2;
  const uint8_t* sh_s2;
  const uint32_t* up_done;
  __nv_bfloat16* outs_base;
  int M;
  int tile0;
  uint32_t flags;  // bit0: do_wait, bit1: weight_ef
};

template <int K, int R>
__device__ __noinline__ void moe_down_rg_sh_fp8_ra(const ShFp8RaArgs* __restrict__ sa_p) {
  constexpr int W = 8, RB = kMaxRows, kStride = 16 * R + 2;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const bool odd = lane & 1, lo = t < 2;
  const uint32_t flags = sa_p->flags;
  if (flags & 1u) {
    if (lane == 0) {
      while (gpu_load_acquire_ra(sa_p->up_done + kRaSharedSlot) < (uint32_t)kJB) __nanosleep(32);
    }
    __syncwarp();
  }
  const int M = sa_p->M, tile0 = sa_p->tile0;
  const bool weight_ef = (flags & 2u) != 0;
  const uint8_t* hq = sa_p->hq;
  const uint8_t* hs = sa_p->hs;
  const uint8_t* sh_w2 = sa_p->sh_w2;
  const uint8_t* sh_s2 = sa_p->sh_s2;
  __nv_bfloat16* outs_base = sa_p->outs_base;
#pragma unroll 1
  for (int qq = warp; qq < 2 * R; qq += W) {
    const int tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
    const int col = 16 * (qq >> 1) + 8 * (qq & 1) + 2 * t;
    const uint8_t* w = sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
    const uint8_t* sr = sh_s2 + (size_t)(tile >> 1) * kKB2;
    const uint32_t xs = __ldg(reinterpret_cast<const uint16_t*>(sr) + min(lane, kP2 - 1));
#pragma unroll 1
    for (int s0 = 0; s0 < M; s0 += RB) {
      const uint64_t wpol = w35_l2_pol(weight_ef && (s0 + RB >= M));
      float c[4] = {};
      uint4 bw[3];
      bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
      bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
      bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
      const int sa = s0 + g, sb = sa + 8;
      const bool live = sa < M, live2 = sb < M, slive = odd ? live2 : live;
      const int pa = live ? (kWPicks + sa) : 0, pb = live2 ? (kWPicks + sb) : 0;
      const int ko = 16 * (t & 1) + 8 * (t >> 1);
      const uint8_t* arow = hq + (size_t)pa * kInter + ko;
      const uint8_t* arow2 = hq + (size_t)pb * kInter + ko;
      const uint8_t* srowm = hs + (size_t)(odd ? pb : pa) * kJB;
#pragma unroll
      for (int p = 0; p < kP2; ++p) {
        const uint4 wv = bw[p % 3];
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2_cg(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
        mma8h(c, av, av2, sfa, wv, __shfl_sync(~0u, xs, p), lo);
        if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
      }
      if (live) {
        __nv_bfloat16* o = outs_base + (sa * (K + 1) + K) * kStride + col;
        o[0] = __float2bfloat16_rn(c[0]);
        o[1] = __float2bfloat16_rn(c[1]);
      }
      if (live2) {
        __nv_bfloat16* o = outs_base + (sb * (K + 1) + K) * kStride + col;
        o[0] = __float2bfloat16_rn(c[2]);
        o[1] = __float2bfloat16_rn(c[3]);
      }
    }
  }
}

// WAVE36B_MOE_REDASYNC_R64: Strip-Aware 2-CTA/SM RedAsync moe_down_rg for M <= 32 (R in {2, 4}).
// Uses single double-ended s_ord[] array (ready [0..s_nrdy-1] from front, pending [s_nrdy..nexp-1] from back)
// -> eliminates nested pass loop & s_pend array completely -> 100% REG<=128, STACK:0, LOCAL:0!
template <bool CS, bool DraftTop3 = false, bool Sh4 = true, bool Compact = false, int R = 4>
__global__ void __launch_bounds__(256, 2) k_moe_down_rg_compact32_ra_2cta(Params a) {
  static_assert(R == 2 || R == 4, "k_moe_down_rg_compact32_ra_2cta expects R == 2 or R == 4");
  constexpr int W = 8, K = DraftTop3 ? 3 : kTopK;
  constexpr int kCols = 16 * R, kStride = kCols + 2;
  constexpr int kOut32 = (kWRows32 * kCols + 32 * W - 1) / (32 * W);
  __shared__ __align__(16) __nv_bfloat16 outs[kWRows32][K + 1][kStride];
  __shared__ UnionW32 U;
  __shared__ uint32_t sfl[CS ? (kWPicks32 + 1) * R : 1];
  __shared__ uint8_t s_ord[kWPicks32 + 1];
  __shared__ int s_nrdy, s_npend, s_last_cta, s_blk, s_tile0;
  __shared__ ShFp8RaArgs s_sh;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  auto q_div = [](int qv) -> int {
    if constexpr (R == 4) return qv >> 2;
    else return qv >> 1;
  };
  auto q_mod = [](int qv) -> int {
    if constexpr (R == 4) return qv & 3;
    else return qv & 1;
  };
  build_union_w32<DraftTop3>(U, a, a.M);
  if (threadIdx.x == 0) s_blk = (int)blockIdx.x;
  __syncthreads();

#pragma unroll 1
  while (s_blk < a.ra_ntiles) {
    if (threadIdx.x == 0) s_tile0 = a.tile_off + s_blk * R;
    __syncthreads();
    const int tile0 = s_tile0;
    const int nr = U.n * R, nfl = nr + (Sh4 ? R : 0);
    const int nexp = Sh4 ? (U.n + 1) : U.n;
    for (int i = (int)threadIdx.x; i < (a.M * (K + 1) * kStride) / 2; i += 256)
      reinterpret_cast<uint32_t*>(outs)[i] = 0u;
    if constexpr (CS) {
#pragma unroll 1
      for (int q = warp + W * lane; q < nfl; q += 32 * W) {
        if (q < nr)
          sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q_div(q)] * kT2 + tile0 + q_mod(q)) * kB2 + kP2);
        else if constexpr (Sh4)
          sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
      }
    }
    if (s_blk == (int)blockIdx.x) {
      if (threadIdx.x == 0) { s_nrdy = 0; s_npend = 0; }
      __syncthreads();
      for (int i = (int)threadIdx.x; i < nexp; i += 256) {
        const int sig_e = (Sh4 && i == U.n) ? kRaSharedSlot : U.id[i];
        if (gpu_load_acquire_ra(a.up_done + sig_e) >= (uint32_t)kJB)
          s_ord[atomicAdd(&s_nrdy, 1)] = (uint8_t)i;
        else
          s_ord[nexp - 1 - atomicAdd(&s_npend, 1)] = (uint8_t)i;
      }
    } else if (threadIdx.x == 0) {
      s_nrdy = nexp;
    }
    __syncthreads();
#pragma unroll 1
    for (int q = warp; q < (Sh4 ? (U.n + 1) : U.n) * R; q += W) {
      const int g = lane >> 2, t = lane & 3;
      const bool odd = lane & 1;
      const int exp_i = (int)s_ord[q_div(q)];
      const int rem = q_mod(q);
      const bool sh = Sh4 ? (exp_i == U.n) : false;
      const int u = sh ? 0 : exp_i;
      const int tile = s_tile0 + rem;
      const size_t e = sh ? 0 : (size_t)U.id[u];
      const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                                : ((CS && Compact) ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32)));
      [[maybe_unused]] uint32_t xc = 0, yc = 0;
      const uint32_t sfl_q = CS ? sfl[sh ? (U.n * R + rem) : (u * R + rem)] : 0u;
      if constexpr (CS) {
        const uint64_t spol = w35_l2_pol(a.weight_ef);
        if constexpr (Compact) {
          if (sh)
            code_load_down_pol<false>(a.w.sh_c2.code + (size_t)tile * kB2, raw_s, sfl_q, lane, xc, yc, spol);
          else
            code_load_down_pol<true>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl_q, lane, xc, yc, spol);
        } else {
          const uint32_t* cblk = sh ? (a.w.sh_c2.code + (size_t)tile * kB2)
                                    : (a.w.c2.code + (e * kT2 + tile) * kB2);
          code_load_down_pol<false>(cblk, raw_s, sfl_q, lane, xc, yc, spol);
        }
      }
      const int o0 = sh ? 0 : U.off[u], cnt = sh ? a.M : U.off[u + 1] - o0;
      const uint8_t* w = (sh ? a.w.sh_w2_4 : (a.w.w2 + e * kW2)) + (size_t)tile * (kP2 * 512) + lane * 16;
      if ((a.fast_m8 & 2u) && cnt <= 8) {
        const bool live = g < cnt;
        const int pa = live ? (sh ? kWPicks + g : (int)U.pk[o0 + g]) : 0;
        const uint8_t* arow = a.hq + (size_t)pa * kInter + 8 * t;
        const uint8_t* srow = a.hs + (size_t)pa * kJB;
        const uint64_t wpol = w35_l2_pol(a.weight_ef);
        float c[2][4] = {};
        uint4 bw[3];
        bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
        bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
        bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
        [[maybe_unused]] uint32_t sw[CS ? 1 : 3];
        if constexpr (!CS) {
          const uint8_t* sr = raw_s + g * 4;
          sw[0] = ldg_stream32_pol(sr + 0 * 32, wpol);
          sw[1] = ldg_stream32_pol(sr + 1 * 32, wpol);
          sw[2] = ldg_stream32_pol(sr + 2 * 32, wpol);
        }
        if (q_div(q) >= s_nrdy) {
          if (lane == 0) {
            const int ei = (int)s_ord[q_div(q)];
            const int sig_e = (Sh4 && ei == U.n) ? kRaSharedSlot : U.id[ei];
            while (gpu_load_acquire_ra(a.up_done + sig_e) < (uint32_t)kJB) __nanosleep(32);
          }
          __syncwarp();
        }
        if constexpr (CS) {
          const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
          auto mma_step = [&](int p, uint32_t sc) {
            const uint4 wv = bw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag_cg(av, sfa, arow, srow, p, live, odd);
            mma4(c[0], av[0], wv.x, sfa[0], sc & 0xFFu);
            mma4(c[0], av[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[1], av[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[1], av[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          };
          if constexpr (!Compact)
            code_steps_down_t<false>(sfl_q, xc, yc, g, base4, raw_s, mma_step);
          else
            code_steps_down(sfl_q, xc, yc, g, base4, raw_s, mma_step, !sh);
        } else {
          const uint8_t* sr = raw_s + g * 4;
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = bw[p % 3];
            const uint32_t sc = sw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag_cg(av, sfa, arow, srow, p, live, odd);
            mma4(c[0], av[0], wv.x, sfa[0], sc & 0xFFu);
            mma4(c[0], av[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[1], av[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[1], av[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) {
              bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
              sw[p % 3] = ldg_stream32_pol(sr + (p + 3) * 32, wpol);
            }
          }
        }
        if (live) {
          const int col = 16 * q_mod(q) + 2 * t;
          const int pa_o = sh ? g : (int)U.pk[U.off[(int)s_ord[q_div(q)]] + g];
          const int ma = sh ? g : pa_o / kTopK;
          const int oa = sh ? K : U.ord[pa_o];
          outs[ma][oa][col] = __float2bfloat16_rn(c[0][0]);
          outs[ma][oa][col + 1] = __float2bfloat16_rn(c[0][1]);
          outs[ma][oa][col + 8] = __float2bfloat16_rn(c[1][0]);
          outs[ma][oa][col + 9] = __float2bfloat16_rn(c[1][1]);
        }
      } else {
        if (q_div(q) >= s_nrdy) {
          if (lane == 0) {
            const int ei = (int)s_ord[q_div(q)];
            const int sig_e = (Sh4 && ei == U.n) ? kRaSharedSlot : U.id[ei];
            while (gpu_load_acquire_ra(a.up_done + sig_e) < (uint32_t)kJB) __nanosleep(32);
          }
          __syncwarp();
        }
        const uint32_t flags = ((uint32_t)q_mod(q) << 2) | (sh ? 2u : 0u) | (a.weight_ef ? 1u : 0u);
        moe_down_rg_compact_multi_row<CS, K, R, Sh4, Compact, true>(
            a.hq, a.hs, w, raw_s, sfl_q, xc, yc,
            CS ? (sh ? a.w.sh_c2.base4 : a.w.c2.base4) : 0u,
            U.pk + o0, U.ord, cnt, flags, &outs[0][0][0]);
      }
    }
    if constexpr (!Sh4) {
      if (threadIdx.x == 0) {
        s_sh.hq = a.hq; s_sh.hs = a.hs; s_sh.sh_w2 = a.w.sh_w2; s_sh.sh_s2 = a.w.sh_s2;
        s_sh.up_done = a.up_done; s_sh.outs_base = &outs[0][0][0];
        s_sh.M = a.M; s_sh.tile0 = s_tile0;
        s_sh.flags = (s_blk == (int)blockIdx.x ? 1u : 0u) | (a.weight_ef ? 2u : 0u);
      }
      __syncthreads();
      moe_down_rg_sh_fp8_ra<K, R>(&s_sh);
    }
    __syncthreads();
    const int tile0_out = s_tile0;
#pragma unroll 1
    for (int j = 0; j < kOut32; ++j) {
      const int o = (int)threadIdx.x + 32 * W * j;
      if (o >= a.M * kCols) break;
      const int m = o / kCols, col = o % kCols;
      float x = 0.f;
#pragma unroll
      for (int s = 0; s <= K; ++s) x += __bfloat162float(outs[m][s][col]);
      a.y[(size_t)m * kDim + 16 * tile0_out + col] = x;
    }
    __syncthreads();
    if (threadIdx.x == 0) s_blk += (int)gridDim.x;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_last_cta = (gpu_atomic_add_acq_rel(a.ra_exit, 1u) == (uint32_t)gridDim.x - 1u) ? 1 : 0;
  }
  __syncthreads();
  if (s_last_cta) {
    for (int i = (int)threadIdx.x; i < U.n; i += 256) a.up_done[U.id[i]] = 0u;
    if (threadIdx.x == 0) a.up_done[kRaSharedSlot] = 0u;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicExch(a.ra_exit, 0);
  }
}  // end k_moe_down_rg_compact32_ra_2cta


// Wave 35B: compact single-fold union for M <= 64.
// rlo/rhi are only live during build_union_w64 (which ends in __syncthreads()); afterward sfl reuses that storage
// so total SMEM of k_moe_down_rg_compact64_2cta (R=2) is 37.0 KB (2 CTAs/SM = 74.0 KB <= 100 KB!).
template <bool CS>
struct UnionW64 {
  int n;
  int id[kWPicks];
  int off[kWPicks + 1];
  uint16_t pk[kWPicks];
  uint8_t ord[kWPicks];
  uint32_t mask[kMaskWords];
  int pre[kMaskWords];
  union {
    struct {
      uint32_t rlo[kWPicks];
      uint32_t rhi[kWPicks];
    } tmp;
    uint32_t sfl[CS ? (kWPicks + 1) * 2 : 1];
  } aux;
};

template <bool DraftTop3 = false, bool CS = true>
__device__ void build_union_w64(UnionW64<CS>& U, const Params& a, int M) {
  constexpr int K = DraftTop3 ? 3 : kTopK;
  const int tid = threadIdx.x, nt = blockDim.x, ne = M * kTopK;
  if (tid < kMaskWords) U.mask[tid] = 0;
  for (int i = tid; i < kWPicks; i += nt) U.aux.tmp.rlo[i] = 0, U.aux.tmp.rhi[i] = 0, U.off[i + 1] = 0;
  if (tid == 0) U.off[0] = 0;
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    if constexpr (DraftTop3) if (i % kTopK >= 3) continue;
    const int id = __ldcg(a.idx + i);
    if (id < 0) continue;
    atomicOr(&U.mask[id >> 5], 1u << (id & 31));
  }
  if (tid < M) {
    int e[K];
#pragma unroll
    for (int j = 0; j < K; ++j) e[j] = __ldcg(a.idx + tid * kTopK + j);
#pragma unroll
    for (int j = 0; j < K; ++j) {
      int c = 0;
#pragma unroll
      for (int jj = 0; jj < K; ++jj)
        if (jj != j && (e[jj] < e[j] || (e[jj] == e[j] && jj < j))) ++c;
      U.ord[tid * kTopK + j] = (uint8_t)c;
    }
  }
  __syncthreads();
  if (tid < 32) {
    int c = tid < kMaskWords ? __popc(U.mask[tid]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < kMaskWords) U.pre[tid] = incl - c;
    if (tid == 31) U.n = incl;
  }
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    if constexpr (DraftTop3) if (i % kTopK >= 3) continue;
    const int id = __ldcg(a.idx + i);
    if (id < 0) continue;
    const int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = i / kTopK;
    U.id[r] = id;
    atomicAdd(&U.off[r + 1], 1);
    if (m < 32) atomicOr(&U.aux.tmp.rlo[r], 1u << m);
    else atomicOr(&U.aux.tmp.rhi[r], 1u << (m - 32));
  }
  __syncthreads();
  if (tid == 0)
    for (int r = 0; r < U.n; ++r) U.off[r + 1] += U.off[r];
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    if constexpr (DraftTop3) if (i % kTopK >= 3) continue;
    const int id = __ldcg(a.idx + i);
    if (id < 0) continue;
    const int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = i / kTopK;
    const int below = m < 32 ? __popc(U.aux.tmp.rlo[r] & ((1u << m) - 1))
                             : __popc(U.aux.tmp.rlo[r]) + __popc(U.aux.tmp.rhi[r] & ((1u << (m - 32)) - 1));
    U.pk[U.off[r] + below] = (uint16_t)i;
  }
  __syncthreads();
}

// Wave 35B (DSGB10_MOE_DOWN_R2=1): 2-CTA/SM compact single-fold moe_down_rg for M = 33..64 (R=2, 32 cols/CTA,
// ~37.0 KB SMEM -> 2 CTAs/SM, 96 CTAs Strip 0 / 64 CTAs Strip 1 = 0 idle SMs, deletes ~160 __syncthreads()/layer!).
template <bool CS, bool DraftTop3 = false, bool Sh4 = true, bool Compact = false>
__global__ void __launch_bounds__(256, 2) k_moe_down_rg_compact64_2cta(Params a) {
  constexpr int W = 8, R = 2, RB = kMaxRows, K = DraftTop3 ? 3 : kTopK;
  constexpr int kCols = 16 * R, kStride = kCols + 2;
  constexpr int kOut64 = (kWRows * kCols + 32 * W - 1) / (32 * W);
  __shared__ __align__(16) __nv_bfloat16 outs[kWRows][K + 1][kStride];
  __shared__ UnionW64<CS> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool odd = lane & 1;
  const int tile0 = a.tile_off + blockIdx.x * R;
  for (int i = threadIdx.x; i < (M * (K + 1) * kStride) / 2; i += 256)
    reinterpret_cast<uint32_t*>(outs)[i] = 0u;
  build_union_w64<DraftTop3, CS>(U, a, M);
  const int nr = U.n * R, nunits = nr + (Sh4 ? R : 2 * R);
  const int nfl = nr + (Sh4 ? R : 0);
  if constexpr (CS) {
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr)
        U.aux.sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q >> 1] * kT2 + tile0 + (q & 1)) * kB2 + kP2);
      else if constexpr (Sh4)
        U.aux.sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }
  if (warp < nr && (lane & 7) == 0) {
    const uint8_t* wp = a.w.w2 + (size_t)U.id[warp >> 1] * kW2 +
                        (size_t)(tile0 + (warp & 1)) * (kP2 * 512) + lane * 16;
#pragma unroll
    for (int p = 0; p < 3; ++p) asm volatile("prefetch.global.L2 [%0];" ::"l"(wp + p * 512));
  }
  pdl_wait();
  pdl_launch_dependents();

#pragma unroll 1
  for (int q = warp; q < nunits; q += W) {
    if (!Sh4 && q >= nr) {
      if constexpr (!Sh4) {
        const bool lo = t < 2;
        const int qq = q - nr, tile = tile0 + (qq >> 1), nt = 2 * tile + (qq & 1);
        const int col = 16 * (qq >> 1) + 8 * (qq & 1) + 2 * t;
        const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
        const uint8_t* sr = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
        const uint32_t xs = __ldg(reinterpret_cast<const uint16_t*>(sr) + min(lane, kP2 - 1));
#pragma unroll 1
        for (int s0 = 0; s0 < M; s0 += RB) {
          const uint64_t wpol = w35_l2_pol(a.weight_ef && (s0 + RB >= M));
          float c[4] = {};
          uint4 bw[3];
          bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
          bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
          bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
          const int sa = s0 + g, sb = sa + 8;
          const bool live = sa < M, live2 = sb < M, slive = odd ? live2 : live;
          const int pa = live ? (kWPicks + sa) : 0, pb = live2 ? (kWPicks + sb) : 0;
          const int ko = 16 * (t & 1) + 8 * (t >> 1);
          const uint8_t* arow = a.hq + (size_t)pa * kInter + ko;
          const uint8_t* arow2 = a.hq + (size_t)pb * kInter + ko;
          const uint8_t* srowm = a.hs + (size_t)(odd ? pb : pa) * kJB;
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = bw[p % 3];
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
            mma8h(c, av, av2, sfa, wv, __shfl_sync(~0u, xs, p), lo);
            if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          }
          if (live) {
            outs[sa][K][col] = __float2bfloat16_rn(c[0]);
            outs[sa][K][col + 1] = __float2bfloat16_rn(c[1]);
          }
          if (live2) {
            outs[sb][K][col] = __float2bfloat16_rn(c[2]);
            outs[sb][K][col + 1] = __float2bfloat16_rn(c[3]);
          }
        }
      }
    } else {
      const bool sh = Sh4 ? (q >= nr) : false;
      const int u = sh ? 0 : (q >> 1);
      const int rem = sh ? (q - nr) : (q & 1);
      const int tile = tile0 + rem;
      const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
      const int col = 16 * rem + 2 * t;
      const size_t e = sh ? 0 : (size_t)U.id[u];
      const uint8_t* w = (sh ? a.w.sh_w2_4 : (a.w.w2 + e * kW2)) + (size_t)tile * (kP2 * 512) + lane * 16;
      const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                                : ((CS && Compact) ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32)));
      [[maybe_unused]] uint32_t xc = 0, yc = 0;
      const uint32_t sfl_q = CS ? U.aux.sfl[q] : 0u;
      if constexpr (CS) {
        const uint64_t spol = w35_l2_pol(a.weight_ef);
        if constexpr (Compact) {
          if (sh)
            code_load_down_pol<false>(a.w.sh_c2.code + (size_t)tile * kB2, raw_s, sfl_q, lane, xc, yc, spol);
          else
            code_load_down_pol<true>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl_q, lane, xc, yc, spol);
        } else {
          const uint32_t* cblk = sh ? (a.w.sh_c2.code + (size_t)tile * kB2)
                                    : (a.w.c2.code + (e * kT2 + tile) * kB2);
          code_load_down_pol<false>(cblk, raw_s, sfl_q, lane, xc, yc, spol);
        }
      }
      if ((a.fast_m8 & 2u) && cnt <= 8) {
        const uint64_t wpol = w35_l2_pol(a.weight_ef);
        float c[2][4] = {};
        uint4 bw[3];
        bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
        bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
        bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
        [[maybe_unused]] uint32_t sw[CS ? 1 : 3];
        if constexpr (!CS) {
          const uint8_t* sr = raw_s + g * 4;
          sw[0] = ldg_stream32_pol(sr + 0 * 32, wpol);
          sw[1] = ldg_stream32_pol(sr + 1 * 32, wpol);
          sw[2] = ldg_stream32_pol(sr + 2 * 32, wpol);
        }
        const bool live = g < cnt;
        const int pa = live ? (sh ? kWPicks + g : (int)U.pk[o0 + g]) : 0;
        const uint8_t* arow = a.hq + (size_t)pa * kInter + 8 * t;
        const uint8_t* srow = a.hs + (size_t)pa * kJB;
        if constexpr (CS) {
          const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
          auto mma_step = [&](int p, uint32_t sc) {
            const uint4 wv = bw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag(av, sfa, arow, srow, p, live, odd);
            mma4(c[0], av[0], wv.x, sfa[0], sc & 0xFFu);
            mma4(c[0], av[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[1], av[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[1], av[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          };
          if constexpr (!Compact)
            code_steps_down_t<false>(sfl_q, xc, yc, g, base4, raw_s, mma_step);
          else if constexpr (!Sh4)
            code_steps_down_t<true>(sfl_q, xc, yc, g, base4, raw_s, mma_step);
          else
            code_steps_down(sfl_q, xc, yc, g, base4, raw_s, mma_step, !sh);
        } else {
          const uint8_t* sr = raw_s + g * 4;
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = bw[p % 3];
            const uint32_t sc = sw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag(av, sfa, arow, srow, p, live, odd);
            mma4(c[0], av[0], wv.x, sfa[0], sc & 0xFFu);
            mma4(c[0], av[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[1], av[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[1], av[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) {
              bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
              sw[p % 3] = ldg_stream32_pol(sr + (p + 3) * 32, wpol);
            }
          }
        }
        if (live) {
          const int ma = sh ? g : pa / kTopK;
          const int oa = sh ? K : U.ord[pa];
          outs[ma][oa][col] = __float2bfloat16_rn(c[0][0]);
          outs[ma][oa][col + 1] = __float2bfloat16_rn(c[0][1]);
          outs[ma][oa][col + 8] = __float2bfloat16_rn(c[1][0]);
          outs[ma][oa][col + 9] = __float2bfloat16_rn(c[1][1]);
        }
      } else {
        const uint32_t flags = ((uint32_t)rem << 2) | (sh ? 2u : 0u) | (a.weight_ef ? 1u : 0u);
        moe_down_rg_compact_multi_row<CS, K, R, Sh4, Compact>(
            a.hq, a.hs, w, raw_s, sfl_q, xc, yc,
            CS ? (sh ? a.w.sh_c2.base4 : a.w.c2.base4) : 0u,
            U.pk + o0, U.ord, cnt, flags, &outs[0][0][0]);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kOut64; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= M * kCols) break;
    const int m = o / kCols, col = o % kCols;
    float x = 0.f;
#pragma unroll
    for (int s = 0; s <= K; ++s) x += __bfloat162float(outs[m][s][col]);
    a.y[(size_t)m * kDim + 16 * tile0 + col] = x;
  }
}  // end k_moe_down_rg_compact64_2cta

// WAVE36B_MOE_REDASYNC_R64: Strip-Aware 2-CTA/SM RedAsync moe_down_rg for M = 33..64 (R=2, 32 cols/CTA).
// Single double-ended uint16_t s_ord[kWPicks + 1] (770 B SMEM; total ~39.7 KB -> 2 CTAs/SM = 79.4 KB <= 100 KB!).
template <bool CS, bool DraftTop3 = false, bool Sh4 = true, bool Compact = false>
__global__ void __launch_bounds__(256, 2) k_moe_down_rg_compact64_ra_2cta(Params a) {
  constexpr int W = 8, R = 2, K = DraftTop3 ? 3 : kTopK;
  constexpr int kCols = 16 * R, kStride = kCols + 2;
  constexpr int kOut64 = (kWRows * kCols + 32 * W - 1) / (32 * W);
  __shared__ __align__(16) __nv_bfloat16 outs[kWRows][K + 1][kStride];
  __shared__ UnionW64<CS> U;
  __shared__ uint16_t s_ord[kWPicks + 1];
  __shared__ int s_nrdy, s_npend, s_last_cta, s_blk, s_tile0;
  __shared__ ShFp8RaArgs s_sh;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  build_union_w64<DraftTop3, CS>(U, a, a.M);
  if (threadIdx.x == 0) s_blk = (int)blockIdx.x;
  __syncthreads();

#pragma unroll 1
  while (s_blk < a.ra_ntiles) {
    if (threadIdx.x == 0) s_tile0 = a.tile_off + s_blk * R;
    __syncthreads();
    const int tile0 = s_tile0;
    const int nr = U.n * R, nfl = nr + (Sh4 ? R : 0);
    const int nexp = Sh4 ? (U.n + 1) : U.n;
    for (int i = (int)threadIdx.x; i < (a.M * (K + 1) * kStride) / 2; i += 256)
      reinterpret_cast<uint32_t*>(outs)[i] = 0u;
    if constexpr (CS) {
#pragma unroll 1
      for (int q = warp + W * lane; q < nfl; q += 32 * W) {
        if (q < nr)
          U.aux.sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q >> 1] * kT2 + tile0 + (q & 1)) * kB2 + kP2);
        else if constexpr (Sh4)
          U.aux.sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
      }
    }
    if (s_blk == (int)blockIdx.x) {
      if (threadIdx.x == 0) { s_nrdy = 0; s_npend = 0; }
      __syncthreads();
      for (int i = (int)threadIdx.x; i < nexp; i += 256) {
        const int sig_e = (Sh4 && i == U.n) ? kRaSharedSlot : U.id[i];
        if (gpu_load_acquire_ra(a.up_done + sig_e) >= (uint32_t)kJB)
          s_ord[atomicAdd(&s_nrdy, 1)] = (uint16_t)i;
        else
          s_ord[nexp - 1 - atomicAdd(&s_npend, 1)] = (uint16_t)i;
      }
    } else if (threadIdx.x == 0) {
      s_nrdy = nexp;
    }
    __syncthreads();
#pragma unroll 1
    for (int q = warp; q < (Sh4 ? (U.n + 1) : U.n) * R; q += W) {
      const int g = lane >> 2, t = lane & 3;
      const bool odd = lane & 1;
      const int exp_i = (int)s_ord[q >> 1];
      const int rem = q & 1;
      const bool sh = Sh4 ? (exp_i == U.n) : false;
      const int u = sh ? 0 : exp_i;
      const int tile = s_tile0 + rem;
      const size_t e = sh ? 0 : (size_t)U.id[u];
      const uint8_t* raw_s = sh ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                                : ((CS && Compact) ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32)));
      [[maybe_unused]] uint32_t xc = 0, yc = 0;
      const uint32_t sfl_q = CS ? U.aux.sfl[sh ? (U.n * R + rem) : (u * R + rem)] : 0u;
      if constexpr (CS) {
        const uint64_t spol = w35_l2_pol(a.weight_ef);
        if constexpr (Compact) {
          if (sh)
            code_load_down_pol<false>(a.w.sh_c2.code + (size_t)tile * kB2, raw_s, sfl_q, lane, xc, yc, spol);
          else
            code_load_down_pol<true>(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl_q, lane, xc, yc, spol);
        } else {
          const uint32_t* cblk = sh ? (a.w.sh_c2.code + (size_t)tile * kB2)
                                    : (a.w.c2.code + (e * kT2 + tile) * kB2);
          code_load_down_pol<false>(cblk, raw_s, sfl_q, lane, xc, yc, spol);
        }
      }
      const int o0 = sh ? 0 : U.off[u], cnt = sh ? a.M : U.off[u + 1] - o0;
      const uint8_t* w = (sh ? a.w.sh_w2_4 : (a.w.w2 + e * kW2)) + (size_t)tile * (kP2 * 512) + lane * 16;
      if ((a.fast_m8 & 2u) && cnt <= 8) {
        const bool live = g < cnt;
        const int pa = live ? (sh ? kWPicks + g : (int)U.pk[o0 + g]) : 0;
        const uint8_t* arow = a.hq + (size_t)pa * kInter + 8 * t;
        const uint8_t* srow = a.hs + (size_t)pa * kJB;
        const uint64_t wpol = w35_l2_pol(a.weight_ef);
        float c[2][4] = {};
        uint4 bw[3];
        bw[0] = ldg_stream128_pol(w + 0 * 512, wpol);
        bw[1] = ldg_stream128_pol(w + 1 * 512, wpol);
        bw[2] = ldg_stream128_pol(w + 2 * 512, wpol);
        [[maybe_unused]] uint32_t sw[CS ? 1 : 3];
        if constexpr (!CS) {
          const uint8_t* sr = raw_s + g * 4;
          sw[0] = ldg_stream32_pol(sr + 0 * 32, wpol);
          sw[1] = ldg_stream32_pol(sr + 1 * 32, wpol);
          sw[2] = ldg_stream32_pol(sr + 2 * 32, wpol);
        }
        if ((q >> 1) >= s_nrdy) {
          if (lane == 0) {
            const int ei = (int)s_ord[q >> 1];
            const int sig_e = (Sh4 && ei == U.n) ? kRaSharedSlot : U.id[ei];
            while (gpu_load_acquire_ra(a.up_done + sig_e) < (uint32_t)kJB) __nanosleep(32);
          }
          __syncwarp();
        }
        if constexpr (CS) {
          const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
          auto mma_step = [&](int p, uint32_t sc) {
            const uint4 wv = bw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag_cg(av, sfa, arow, srow, p, live, odd);
            mma4(c[0], av[0], wv.x, sfa[0], sc & 0xFFu);
            mma4(c[0], av[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[1], av[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[1], av[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
          };
          if constexpr (!Compact)
            code_steps_down_t<false>(sfl_q, xc, yc, g, base4, raw_s, mma_step);
          else
            code_steps_down(sfl_q, xc, yc, g, base4, raw_s, mma_step, !sh);
        } else {
          const uint8_t* sr = raw_s + g * 4;
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = bw[p % 3];
            const uint32_t sc = sw[p % 3];
            uint2 av[2];
            uint32_t sfa[2];
            act_frag_cg(av, sfa, arow, srow, p, live, odd);
            mma4(c[0], av[0], wv.x, sfa[0], sc & 0xFFu);
            mma4(c[0], av[1], wv.y, sfa[1], (sc >> 8) & 0xFFu);
            mma4(c[1], av[0], wv.z, sfa[0], (sc >> 16) & 0xFFu);
            mma4(c[1], av[1], wv.w, sfa[1], sc >> 24);
            if (p + 3 < kP2) {
              bw[p % 3] = ldg_stream128_pol(w + (p + 3) * 512, wpol);
              sw[p % 3] = ldg_stream32_pol(sr + (p + 3) * 32, wpol);
            }
          }
        }
        if (live) {
          const int col = 16 * (q & 1) + 2 * t;
          const int pa_o = sh ? g : (int)U.pk[U.off[(int)s_ord[q >> 1]] + g];
          const int ma = sh ? g : pa_o / kTopK;
          const int oa = sh ? K : U.ord[pa_o];
          outs[ma][oa][col] = __float2bfloat16_rn(c[0][0]);
          outs[ma][oa][col + 1] = __float2bfloat16_rn(c[0][1]);
          outs[ma][oa][col + 8] = __float2bfloat16_rn(c[1][0]);
          outs[ma][oa][col + 9] = __float2bfloat16_rn(c[1][1]);
        }
      } else {
        if ((q >> 1) >= s_nrdy) {
          if (lane == 0) {
            const int ei = (int)s_ord[q >> 1];
            const int sig_e = (Sh4 && ei == U.n) ? kRaSharedSlot : U.id[ei];
            while (gpu_load_acquire_ra(a.up_done + sig_e) < (uint32_t)kJB) __nanosleep(32);
          }
          __syncwarp();
        }
        const uint32_t flags = ((uint32_t)(q & 1) << 2) | (sh ? 2u : 0u) | (a.weight_ef ? 1u : 0u);
        moe_down_rg_compact_multi_row<CS, K, R, Sh4, Compact, true>(
            a.hq, a.hs, w, raw_s, sfl_q, xc, yc,
            CS ? (sh ? a.w.sh_c2.base4 : a.w.c2.base4) : 0u,
            U.pk + o0, U.ord, cnt, flags, &outs[0][0][0]);
      }
    }
    if constexpr (!Sh4) {
      if (threadIdx.x == 0) {
        s_sh.hq = a.hq; s_sh.hs = a.hs; s_sh.sh_w2 = a.w.sh_w2; s_sh.sh_s2 = a.w.sh_s2;
        s_sh.up_done = a.up_done; s_sh.outs_base = &outs[0][0][0];
        s_sh.M = a.M; s_sh.tile0 = s_tile0;
        s_sh.flags = (s_blk == (int)blockIdx.x ? 1u : 0u) | (a.weight_ef ? 2u : 0u);
      }
      __syncthreads();
      moe_down_rg_sh_fp8_ra<K, R>(&s_sh);
    }
    __syncthreads();
    const int tile0_out = s_tile0;
#pragma unroll 1
    for (int j = 0; j < kOut64; ++j) {
      const int o = (int)threadIdx.x + 32 * W * j;
      if (o >= a.M * kCols) break;
      const int m = o / kCols, col = o % kCols;
      float x = 0.f;
#pragma unroll
      for (int s = 0; s <= K; ++s) x += __bfloat162float(outs[m][s][col]);
      a.y[(size_t)m * kDim + 16 * tile0_out + col] = x;
    }
    __syncthreads();
    if (threadIdx.x == 0) s_blk += (int)gridDim.x;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_last_cta = (gpu_atomic_add_acq_rel(a.ra_exit, 1u) == (uint32_t)gridDim.x - 1u) ? 1 : 0;
  }
  __syncthreads();
  if (s_last_cta) {
    for (int i = (int)threadIdx.x; i < U.n; i += 256) a.up_done[U.id[i]] = 0u;
    if (threadIdx.x == 0) a.up_done[kRaSharedSlot] = 0u;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicExch(a.ra_exit, 0);
  }
}  // end k_moe_down_rg_compact64_ra_2cta



// natural [N][K/2] packed e2m1 + [N][K/32] scales -> [N/16][K/64][32 lanes][16 B] + [N/16][K/64][8][4 B]
__global__ void k_tile_fp4(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, uint8_t* __restrict__ wt,
                           uint8_t* __restrict__ st, int N, int K) {
  const int KB = K / 32, P = K / 64;
  const size_t n = (size_t)N / 16 * P * 32;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const int lane = i % 32, g = lane / 4, t = lane % 4;
    const size_t p = i / 32 % P, n16 = i / 32 / P;
    uint32_t v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const size_t row = n16 * 16 + g + 8 * (j >> 1), blk = 2 * p + (j & 1);
      v[j] = *reinterpret_cast<const uint32_t*>(w + row * (K / 2) + blk * 16 + 4 * t);
    }
    reinterpret_cast<uint4*>(wt)[i] = make_uint4(v[0], v[1], v[2], v[3]);
    if (t == 0) {
      uint32_t sv = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const size_t row = n16 * 16 + g + 8 * (j >> 1), blk = 2 * p + (j & 1);
        sv |= (uint32_t)s[row * KB + blk] << (8 * j);
      }
      reinterpret_cast<uint32_t*>(st)[(n16 * P + p) * 8 + g] = sv;
    }
  }
}

// scale_code: the values' histogram (n % 4 == 0)
__global__ void k_scale_hist(const uint8_t* __restrict__ s, size_t n, unsigned long long* __restrict__ hist) {
  __shared__ unsigned int h[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) h[i] = 0;
  __syncthreads();
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 4; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(s)[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) atomicAdd(&h[v >> 8 * j & 0xFFu], 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += blockDim.x)
    if (h[i]) atomicAdd(&hist[i], (unsigned long long)h[i]);
}

// scale_code: thread = (tile, flag word f): the code words of steps 32f .. 32f + 31 of an L3 tile [P][8 g][4 j]
// and their flags; code zeroed before. coded: the groups in {base, base + 1}.
__global__ void k_scale_code(const uint8_t* __restrict__ s, size_t tiles, int P, uint32_t base, uint32_t* __restrict__ code,
                             unsigned long long* __restrict__ coded) {
  const int FW = (P + 31) / 32;
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  unsigned n = 0;
  if (i < tiles * FW) {
    const size_t t = i / FW;
    const int f = (int)(i % FW);
    uint32_t* blk = code + t * code_block_words(P);
    uint32_t fl = 0;
    for (int p = 32 * f; p < P && p < 32 * f + 32; ++p) {
      const uint4* gp = reinterpret_cast<const uint4*>(s + (t * P + p) * 32);
      const uint4 x = gp[0], y = gp[1];
      const uint32_t wv[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
      uint32_t cw = 0;
      bool in = true;
#pragma unroll
      for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t v = wv[g] >> 8 * j & 0xFFu;
          in = in && (v == base || v == base + 1);
          cw |= (v - base & 1u) << (8 * j + g);
        }
      if (in) blk[p] = cw, ++n;
      else fl |= 1u << (p - 32 * f);
    }
    blk[P + f] = fl;
  }
  n += __shfl_xor_sync(0xffffffffu, n, 16);
  n += __shfl_xor_sync(0xffffffffu, n, 8);
  n += __shfl_xor_sync(0xffffffffu, n, 4);
  n += __shfl_xor_sync(0xffffffffu, n, 2);
  n += __shfl_xor_sync(0xffffffffu, n, 1);
  if ((threadIdx.x & 31) == 0 && n) atomicAdd(coded, (unsigned long long)n);
}

// Wave 2D (DSGB10_MOE_COMPACT_EXC=1): pack ONLY flagged exception 32-byte L3 groups contiguously per
// (tile, flag word) into exc and store each group's 32-bit byte offset directly in its unused blk[p] word.
__global__ void k_scale_pack_exc(const uint8_t* __restrict__ s, size_t tiles, int P, uint32_t* __restrict__ code,
                                 uint8_t* __restrict__ exc, unsigned int* __restrict__ ctr) {
  const int FW = (P + 31) / 32;
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= tiles * (size_t)FW) return;
  const size_t t = i / FW;
  const int f = (int)(i % FW);
  uint32_t* blk = code + t * code_block_words(P);
  uint32_t fl = blk[P + f];
  if (!fl) return;
  const unsigned int cnt = (unsigned int)__popc(fl);
  unsigned int idx = atomicAdd(ctr, cnt);
  while (fl) {
    const int bit = __ffs(fl) - 1;
    fl &= fl - 1u;
    const int p = 32 * f + bit;
    const uint32_t byte_off = idx * 32u;
    blk[p] = byte_off;
    const uint4* src = reinterpret_cast<const uint4*>(s + (t * (size_t)P + (size_t)p) * 32);
    uint4* dst = reinterpret_cast<uint4*>(exc + (size_t)byte_off);
    dst[0] = src[0];
    dst[1] = src[1];
    ++idx;
  }
}

// Wave 2D: 100%-coverage GPU 0-ULP verifier checking every single 32-bit word of s against (code, base4, exc).
__global__ void k_scale_verify_compact(const uint8_t* __restrict__ s, size_t tiles, int P, uint32_t base4,
                                       const uint32_t* __restrict__ code, const uint8_t* __restrict__ exc,
                                       unsigned long long* __restrict__ bad) {
  const size_t total = tiles * (size_t)P;
  const size_t gid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (gid >= total) return;
  const size_t t = gid / (size_t)P;
  const int p = (int)(gid % (size_t)P);
  const uint32_t* blk = code + t * code_block_words(P);
  const uint32_t fl = blk[P + (p >> 5)];
  const uint32_t cw = blk[p];
  const bool is_exc = ((fl >> (p & 31)) & 1u) != 0u;
  const uint32_t* ref = reinterpret_cast<const uint32_t*>(s + gid * 32);
  unsigned err = 0;
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    const uint32_t got = is_exc ? *reinterpret_cast<const uint32_t*>(exc + (size_t)cw + (size_t)g * 4)
                                : (((cw >> g) & 0x01010101u) + base4);
    if (got != ref[g]) ++err;
  }
  if (err) atomicAdd(bad, (unsigned long long)err);
}

template <class F>
int resident_ctas(F kernel, int threads, size_t smem) {
  int n = 0, sms = 0, dev = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, threads, smem));
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  return n * sms;
}


// Single-buffered 1-wave 2-CTA/SM moe_down_rg for M <= M_CAP (32 or 48):
// Uses single uint4 b[kP2] (36 regs vs 72) and single outs[W][M_CAP][16] (8-12 KB vs 32 KB)
// so all 80 CTAs fit in ONE wave across 48 SMs (80 <= 96) with low/zero stack spills.
template <bool CS, int M_CAP, bool DraftTop3 = false>
__global__ void __launch_bounds__(256, 2) k_moe_down_rg_1w(Params a) {
  constexpr int W = 8, R = 4, RB = kMaxRows, kOut = (M_CAP * 16 * R + 32 * W - 1) / (32 * W);
  __shared__ __nv_bfloat16 outs[W][M_CAP][16];
  __shared__ UnionW U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool odd = lane & 1, lo = t < 2;
  const int tile0 = blockIdx.x * R;
  build_union_w<DraftTop3>(U, a, M);
  const bool sh4 = a.w.sh_w2_4 != nullptr;
  const int nr = U.n * R, nunits = nr + (sh4 ? R : 2 * R), nround = (nunits + W - 1) / W;
  __shared__ uint32_t sfl[CS ? (kWPicks + 1) * R : 1];
  if constexpr (CS) {
    const int nfl = nr + (sh4 ? R : 0);
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr)
        sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
      else
        sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }
  float v[kOut];
#pragma unroll
  for (int j = 0; j < kOut; ++j) v[j] = 0.f;

  pdl_wait();
  pdl_launch_dependents();
  for (int k = 0; k < nround; ++k) {
    const int q = k * W + warp;
    if (q < nunits) {
      uint4 b[kP2];
      uint32_t s[kP2];
      uint32_t xc = 0, yc = 0;
      if (q < nr) {
        const int u = q / R, tile = tile0 + q % R;
        const size_t e = U.id[u];
        const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
        if constexpr (CS) {
          const bool cmp = a.w.c2.compact != 0;
          const uint8_t* raw_s = cmp ? a.w.s2 : (a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32));
          code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, raw_s, sfl[q], lane, xc, yc, cmp);
        } else {
          const uint8_t* sr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
          for (int p = 0; p < kP2; ++p) s[p] = ldg_stream32(sr + p * 32);
        }
      } else if (sh4) {
        const int tile = tile0 + (q - nr);
        const uint8_t* w = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
        if constexpr (CS) {
          code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32), sfl[q], lane, xc, yc);
        } else {
          const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
          for (int p = 0; p < kP2; ++p) s[p] = ldg_stream32(sr + p * 32);
        }
      } else {
        const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
        const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
        for (int p = 0; p < kP2; ++p) b[p] = ldg_stream128(w + p * 512);
        if constexpr (CS) {
          xc = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
        } else {
          const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
          for (int p = 0; p < kP2; ++p) s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
        }
      }
      const bool sh = q >= nr, sh_fp8 = sh && !sh4;
      const int u = sh ? 0 : q / R;
      const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
      const int col = sh_fp8 ? 8 * ((q - nr) & 1) + 2 * t : 2 * t;
#pragma unroll 1
      for (int s0 = 0; s0 < cnt; s0 += RB) {
        float c[2][4] = {};
        const int sa = s0 + g, sb = sa + 8;
        const bool live = sa < cnt, live2 = sb < cnt, slive = odd ? live2 : live;
        const int pa = live ? (sh ? kWPicks + sa : U.pk[o0 + sa]) : 0, pb = live2 ? (sh ? kWPicks + sb : U.pk[o0 + sb]) : 0;
        const int ko = sh_fp8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t;
        const uint8_t* arow = a.hq + (size_t)pa * kInter + ko;
        const uint8_t* arow2 = a.hq + (size_t)pb * kInter + ko;
        const uint8_t* srowm = a.hs + (size_t)(odd ? pb : pa) * kJB;
        if (!sh_fp8) {
          auto step_fn = [&](int p, uint32_t sc) {
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
            mma4h(c[0], av[0], av2[0], b[p].x, sfa[0], sc & 0xFFu);
            mma4h(c[0], av[1], av2[1], b[p].y, sfa[1], (sc >> 8) & 0xFFu);
            mma4h(c[1], av[0], av2[0], b[p].z, sfa[0], (sc >> 16) & 0xFFu);
            mma4h(c[1], av[1], av2[1], b[p].w, sfa[1], sc >> 24);
          };
          if constexpr (CS) {
            if (q < nr) {
              const bool cmp = a.w.c2.compact != 0;
              const uint8_t* raw_s = cmp ? a.w.s2 : (a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)(tile0 + q % R) * (kP2 * 32));
              code_steps_down(sfl[q], xc, yc, g, a.w.c2.base4, raw_s, step_fn, cmp);
            } else
              code_steps_down(sfl[q], xc, yc, g, a.w.sh_c2.base4,
                              a.w.sh_s2_4 + (size_t)(tile0 + (q - nr)) * (kP2 * 32), step_fn);
          } else {
#pragma unroll
            for (int p = 0; p < kP2; ++p) step_fn(p, s[p]);
          }
        } else {
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
            mma8h(c[0], av, av2, sfa, b[p], CS ? __shfl_sync(~0u, xc, p) : s[p], lo);
          }
        }
        const int ma = sh ? sa : pa / kTopK, mb = sh ? sb : pb / kTopK;
        if (live) {
          outs[warp][ma][col] = __float2bfloat16_rn(c[0][0]);
          outs[warp][ma][col + 1] = __float2bfloat16_rn(c[0][1]);
          if (!sh_fp8) {
            outs[warp][ma][col + 8] = __float2bfloat16_rn(c[1][0]);
            outs[warp][ma][col + 9] = __float2bfloat16_rn(c[1][1]);
          }
        }
        if (live2) {
          outs[warp][mb][col] = __float2bfloat16_rn(c[0][2]);
          outs[warp][mb][col + 1] = __float2bfloat16_rn(c[0][3]);
          if (!sh_fp8) {
            outs[warp][mb][col + 8] = __float2bfloat16_rn(c[1][2]);
            outs[warp][mb][col + 9] = __float2bfloat16_rn(c[1][3]);
          }
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kOut; ++j) {
      const int o = threadIdx.x + 32 * W * j;
      if (o >= M * 16 * R) break;
      const int m = o / (16 * R), col = o % (16 * R), tile = col / 16, c16 = col % 16;
      float x = v[j];
      for (int jj = tile; jj < W; jj += R) {
        const int qq = k * W + jj;
        if (qq >= nr) break;
        const int uu = qq / R;
        if (m < 32 ? (U.rlo[uu] >> m & 1u) : (U.rhi[uu] >> (m - 32) & 1u)) x += __bfloat162float(outs[jj][m][c16]);
      }
      const int js = nr + (sh4 ? tile : 2 * tile + (c16 >> 3)) - k * W;
      if (js >= 0 && js < W) x += __bfloat162float(outs[js][m][c16]);
      v[j] = x;
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < kOut; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= M * 16 * R) break;
    a.y[(size_t)(o / (16 * R)) * kDim + 16 * tile0 + o % (16 * R)] = v[j];
  }
}

// Wave 21B runtime opt-in flags (all default 0 -> 100% identical to exp-rd-mega19 when unset)
inline bool pdl_post_k() {
  static const bool v = [] {
    const char* e = getenv("DSGB10_PDL_POST_K");
    const bool on = e && atoi(e) != 0;
    if (on)
      fprintf(stderr, "moe: DSGB10_PDL_POST_K=1 (defer pdl_launch_dependents() past K-loop in k_moe_up*/k_moe_down*, 0-ULP)\n");
    return on;
  }();
  return v;
}

inline bool lpt_up_enabled() {
  static const bool v = [] {
    const char* e = getenv("DSGB10_LPT_UP");
    const bool on = e && atoi(e) != 0;
    if (on)
      fprintf(stderr, "moe: DSGB10_LPT_UP=1 (LPT descending-cnt expert ordering + dyn-steal in build_union/build_union_w/k_moe_up_rg*, 0-ULP)\n");
    return on;
  }();
  return v;
}

inline int moe_fused_lpt_mode() {
  static const int v = [] {
    const char* e = getenv("DSGB10_MOE_FUSED_LPT");
    const int raw = e ? atoi(e) : 0;
    const int mode = (raw >= 2) ? 2 : (raw > 0 ? 1 : 0);
    if (mode == 1)
      fprintf(stderr, "moe: DSGB10_MOE_FUSED_LPT=1 (persistent 96-CTA fused Up->Down k_moe_fused_lpt_r8 for R=2..8, 0-ULP)\n");
    else if (mode == 2)
      fprintf(stderr, "moe: DSGB10_MOE_FUSED_LPT=2 (persistent 96-CTA fused Up->Down for R=2..8 and R=9..16, 0-ULP)\n");
    return mode;
  }();
  return v;
}

inline bool moe_up_sh_early() {
  static const bool v = [] {
    const char* e = getenv("DSGB10_MOE_UP_SH_EARLY");
    const bool on = !e || atoi(e) != 0;
    if (on)
      fprintf(stderr, "moe: DSGB10_MOE_UP_SH_EARLY=1 (early PDL on k_moe_route_r8 + hoisted 18 shared-expert tasks in k_moe_up, 0-ULP)\n");
    return on;
  }();
  return v;
}

template <bool ShEarly, bool PostK>
void launch_up_r16_2cta_impl(const Params& p, const MoeCfg& cfg, bool cs, bool cmp_up, bool use_p, cudaStream_t st) {
  const bool sh4 = p.w.sh_w1_4 != nullptr;
  static const int res2[12] = {
      resident_ctas(k_moe_up_r16_2cta<false, 0, false, ShEarly, false, PostK>, 256, 0),
      resident_ctas(k_moe_up_r16_2cta<false, 0, true, ShEarly, false, PostK>, 256, 0),
      resident_ctas(k_moe_up_r16_2cta<true, 0, false, ShEarly, false, PostK>, 256, 0),
      resident_ctas(k_moe_up_r16_2cta<true, 0, true, ShEarly, false, PostK>, 256, 0),
      resident_ctas(k_moe_up_r16_2cta<false, 1, false, ShEarly, false, PostK>, 256, 0),
      resident_ctas(k_moe_up_r16_2cta<false, 1, true, ShEarly, false, PostK>, 256, 0),
      resident_ctas(k_moe_up_r16_2cta<true, 1, false, ShEarly, false, PostK>, 256, 0),
      resident_ctas(k_moe_up_r16_2cta<true, 1, true, ShEarly, false, PostK>, 256, 0),
      resident_ctas(k_moe_up_r16_2cta<true, 0, false, ShEarly, true, PostK>, 256, 0),
      resident_ctas(k_moe_up_r16_2cta<true, 0, true, ShEarly, true, PostK>, 256, 0),
      resident_ctas(k_moe_up_r16_2cta<true, 1, false, ShEarly, true, PostK>, 256, 0),
      resident_ctas(k_moe_up_r16_2cta<true, 1, true, ShEarly, true, PostK>, 256, 0),
  };
  const int idx = cmp_up ? (8 + (int)sh4 + 2 * (int)use_p) : ((int)sh4 + 2 * (int)cs + 4 * (int)use_p);
  const int max_tasks = kJB * (1 + kTopK * p.M);
  int grid = cfg.up_grid > 0 ? cfg.up_grid : res2[idx];
  grid = grid < max_tasks ? grid : max_tasks;
  switch (idx) {
    case 0: launch_pdl(k_moe_up_r16_2cta<false, 0, false, ShEarly, false, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
    case 1: launch_pdl(k_moe_up_r16_2cta<false, 0, true, ShEarly, false, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
    case 2: launch_pdl(k_moe_up_r16_2cta<true, 0, false, ShEarly, false, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
    case 3: launch_pdl(k_moe_up_r16_2cta<true, 0, true, ShEarly, false, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
    case 4: launch_pdl(k_moe_up_r16_2cta<false, 1, false, ShEarly, false, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
    case 5: launch_pdl(k_moe_up_r16_2cta<false, 1, true, ShEarly, false, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
    case 6: launch_pdl(k_moe_up_r16_2cta<true, 1, false, ShEarly, false, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
    case 7: launch_pdl(k_moe_up_r16_2cta<true, 1, true, ShEarly, false, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
    case 8: launch_pdl(k_moe_up_r16_2cta<true, 0, false, ShEarly, true, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
    case 9: launch_pdl(k_moe_up_r16_2cta<true, 0, true, ShEarly, true, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
    case 10: launch_pdl(k_moe_up_r16_2cta<true, 1, false, ShEarly, true, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
    default: launch_pdl(k_moe_up_r16_2cta<true, 1, true, ShEarly, true, PostK>, dim3(grid), dim3(256), 0, st, cfg.pdl, p); break;
  }
}

template <int NT, int WK, int KU, bool CC, bool Sh4, bool PostK>
void launch_up_r8_sh_early_impl(const Params& p, const MoeCfg& cfg, bool cs, bool cmp_up, bool up_pred, cudaStream_t st) {
  constexpr int threads = 32 * (4 / NT) * WK;
  constexpr auto k_se = k_moe_up<NT, WK, KU, CC, false, false, true, 0, true, Sh4, false, PostK>;
  constexpr auto k_cs_se = k_moe_up<NT, WK, KU, CC, true, false, true, 0, true, Sh4, false, PostK>;
  constexpr auto k_cs_se_cmp = k_moe_up<NT, WK, KU, CC, true, false, true, 0, true, Sh4, true, PostK>;
  constexpr auto k_se_p = k_moe_up<NT, WK, KU, CC, false, false, true, 1, true, Sh4, false, PostK>;
  constexpr auto k_cs_se_p = k_moe_up<NT, WK, KU, CC, true, false, true, 1, true, Sh4, false, PostK>;
  constexpr auto k_cs_se_p_cmp = k_moe_up<NT, WK, KU, CC, true, false, true, 1, true, Sh4, true, PostK>;
  static const int rse[6] = {resident_ctas(k_se, threads, 0), resident_ctas(k_cs_se, threads, 0),
                             resident_ctas(k_cs_se_cmp, threads, 0), resident_ctas(k_se_p, threads, 0),
                             resident_ctas(k_cs_se_p, threads, 0), resident_ctas(k_cs_se_p_cmp, threads, 0)};
  const int csm = !cs ? 0 : (cmp_up ? 2 : 1);
  const int max_tasks = kJB * (1 + kTopK * p.M);
  int grid = cfg.up_grid > 0 ? cfg.up_grid : rse[csm + 3 * (int)up_pred];
  grid = grid < max_tasks ? grid : max_tasks;
  auto fn = up_pred ? (cs ? (cmp_up ? k_cs_se_p_cmp : k_cs_se_p) : k_se_p)
                    : (cs ? (cmp_up ? k_cs_se_cmp : k_cs_se) : k_se);
  launch_pdl(fn, dim3(grid), dim3(threads), 0, st, cfg.pdl, p);
}

template <int NT, int WK, int KU, bool CC, bool Sh4, bool PostK>
void launch_up_r8_nooea_impl(const Params& p, const MoeCfg& cfg, bool cs, bool cmp_up, bool up_pred, cudaStream_t st) {
  constexpr int threads = 32 * (4 / NT) * WK;
  constexpr auto k_no = k_moe_up<NT, WK, KU, CC, false, true, false, 0, false, Sh4, false, PostK>;
  constexpr auto k_cs_no = k_moe_up<NT, WK, KU, CC, true, true, false, 0, false, Sh4, false, PostK>;
  constexpr auto k_cs_no_cmp = k_moe_up<NT, WK, KU, CC, true, true, false, 0, false, Sh4, true, PostK>;
  constexpr auto k_no_p = k_moe_up<NT, WK, KU, CC, false, true, false, 1, false, Sh4, false, PostK>;
  constexpr auto k_cs_no_p = k_moe_up<NT, WK, KU, CC, true, true, false, 1, false, Sh4, false, PostK>;
  constexpr auto k_cs_no_p_cmp = k_moe_up<NT, WK, KU, CC, true, true, false, 1, false, Sh4, true, PostK>;
  static const int rno[6] = {resident_ctas(k_no, threads, 0), resident_ctas(k_cs_no, threads, 0),
                             resident_ctas(k_cs_no_cmp, threads, 0), resident_ctas(k_no_p, threads, 0),
                             resident_ctas(k_cs_no_p, threads, 0), resident_ctas(k_cs_no_p_cmp, threads, 0)};
  const int csm = !cs ? 0 : (cmp_up ? 2 : 1);
  const int max_tasks = kJB * (1 + kTopK * p.M);
  int grid = cfg.up_grid > 0 ? cfg.up_grid : rno[csm + 3 * (int)up_pred];
  grid = grid < max_tasks ? grid : max_tasks;
  auto fn = up_pred ? (cs ? (cmp_up ? k_cs_no_p_cmp : k_cs_no_p) : k_no_p)
                    : (cs ? (cmp_up ? k_cs_no_cmp : k_cs_no) : k_no);
  launch_pdl(fn, dim3(grid), dim3(threads), 0, st, cfg.pdl, p);
}

template <int NT, int WK, int KU, bool CC, bool Sh4, bool PostK>
void launch_up_r8_std_impl(const Params& p, const MoeCfg& cfg, bool cs, bool cmp_up, bool nr, bool up_pred, cudaStream_t st) {
  constexpr int threads = 32 * (4 / NT) * WK;
  constexpr auto k_fr = k_moe_up<NT, WK, KU, CC, false, true, true, 0, false, Sh4, false, PostK>;
  constexpr auto k_cs_fr = k_moe_up<NT, WK, KU, CC, true, true, true, 0, false, Sh4, false, PostK>;
  constexpr auto k_cs_fr_cmp = k_moe_up<NT, WK, KU, CC, true, true, true, 0, false, Sh4, true, PostK>;
  constexpr auto k_nr = k_moe_up<NT, WK, KU, CC, false, false, true, 0, false, Sh4, false, PostK>;
  constexpr auto k_cs_nr = k_moe_up<NT, WK, KU, CC, true, false, true, 0, false, Sh4, false, PostK>;
  constexpr auto k_cs_nr_cmp = k_moe_up<NT, WK, KU, CC, true, false, true, 0, false, Sh4, true, PostK>;
  constexpr auto k_nr_p = k_moe_up<NT, WK, KU, CC, false, false, true, 1, false, Sh4, false, PostK>;
  constexpr auto k_cs_nr_p = k_moe_up<NT, WK, KU, CC, true, false, true, 1, false, Sh4, false, PostK>;
  constexpr auto k_cs_nr_p_cmp = k_moe_up<NT, WK, KU, CC, true, false, true, 1, false, Sh4, true, PostK>;
  static const int res[9] = {resident_ctas(k_fr, threads, 0), resident_ctas(k_cs_fr, threads, 0),
                             resident_ctas(k_cs_fr_cmp, threads, 0), resident_ctas(k_nr, threads, 0),
                             resident_ctas(k_cs_nr, threads, 0), resident_ctas(k_cs_nr_cmp, threads, 0),
                             resident_ctas(k_nr_p, threads, 0), resident_ctas(k_cs_nr_p, threads, 0),
                             resident_ctas(k_cs_nr_p_cmp, threads, 0)};
  const int csm = !cs ? 0 : (cmp_up ? 2 : 1);
  const int max_tasks = kJB * (1 + kTopK * p.M);
  const bool use_p = nr && up_pred;
  int grid = cfg.up_grid > 0 ? cfg.up_grid : res[csm + (use_p ? 6 : 3 * (int)nr)];
  grid = grid < max_tasks ? grid : max_tasks;
  auto fn = use_p ? (cs ? (cmp_up ? k_cs_nr_p_cmp : k_cs_nr_p) : k_nr_p)
                  : (nr ? (cs ? (cmp_up ? k_cs_nr_cmp : k_cs_nr) : k_nr)
                        : (cs ? (cmp_up ? k_cs_fr_cmp : k_cs_fr) : k_fr));
  launch_pdl(fn, dim3(grid), dim3(threads), 0, st, cfg.pdl, p);
}

inline int moe_up_r16_2cta_sh() {
  static const int v = [] {
    const char* e = getenv("DSGB10_MOE_UP_R16_2CTA_SH");
    const int raw = e ? atoi(e) : 0;
    const int mode = (raw >= 2) ? 2 : (raw != 0 ? 1 : 0);
    if (mode == 1)
      fprintf(stderr,
              "moe: DSGB10_MOE_UP_R16_2CTA_SH=1 (2-CTA/SM ShEarly=true in k_moe_up_r16_2cta & k_moe_up_rg_2cta, REG<=128 STACK:0, 0-ULP)\n");
    else if (mode == 2)
      fprintf(stderr,
              "moe: DSGB10_MOE_UP_R16_2CTA_SH=2 (2-CTA/SM ShEarly=true in k_moe_up_r16_2cta & k_moe_up_rg_2cta for all M<=%d incl. C8/DSpark R=40, REG<=128 STACK:0, 0-ULP)\n",
              kWRows);
    return mode;
  }();
  return v;
}

template <int NT, int WK, int KU, bool CC = false, int RB = kLowRows>
void launch_up(const Params& p, const MoeCfg& cfg, cudaStream_t st) {
  constexpr int threads = 32 * (4 / NT) * WK;
  // the builds that read the scale code (when the weights carry it): the engine's, variant 0 up to 8 rows
  // and 4 above (up16)
  constexpr bool kCs = !CC && (RB == kLowRows ? NT == 1 && WK == 4 && KU == 4 : NT == 2 && WK == 4 && KU == 2);
  constexpr auto kernel_fr = [] {
    if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC, false, true>;
    else return k_moe_up_r16<NT, WK, KU, false, true>;
  }();
  constexpr auto kernel_cs_fr = [] {
    if constexpr (!kCs) return kernel_fr;
    else if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC, true, true>;
    else return k_moe_up_r16<NT, WK, KU, true, true>;
  }();
  constexpr auto kernel_nr = [] {
    if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC, false, false>;
    else return k_moe_up_r16<NT, WK, KU, false, false>;
  }();
  constexpr auto kernel_cs_nr = [] {
    if constexpr (!kCs) return kernel_nr;
    else if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC, true, false>;
    else return k_moe_up_r16<NT, WK, KU, true, false>;
  }();
  const bool cs = kCs && p.w.c1.code && p.w.c3.code;
  if (!cs && (p.w.c1.compact || p.w.c3.compact))
    die("moe: non-CS up kernel variant requires raw scales (unset DSGB10_MOE_COMPACT_EXC)");
  if (p.w.c1.compact != p.w.c3.compact)
    die("moe: mismatched c1.compact (%u) vs c3.compact (%u)", p.w.c1.compact, p.w.c3.compact);
  const bool cmp_up = cs && p.w.c1.compact;
  const bool nr = p.logits == nullptr;
  static const bool up_pred = !getenv("DSGB10_MOE_UP_PRED") || atoi(getenv("DSGB10_MOE_UP_PRED")) != 0;
  if constexpr (RB != kLowRows && NT == 2 && WK == 4 && !CC) {
    if (moe_up_r16_2cta_sh() && nr && p.sh_early) {
      const bool use_p = kCs && up_pred;
      if (pdl_post_k()) launch_up_r16_2cta_impl<true, true>(p, cfg, cs, cmp_up, use_p, st);
      else launch_up_r16_2cta_impl<true, false>(p, cfg, cs, cmp_up, use_p, st);
      return;
    }
    static const bool up_2cta = !getenv("DSGB10_MOE_UP_2CTA") || atoi(getenv("DSGB10_MOE_UP_2CTA")) != 0;
    if ((up_2cta || moe_up_r16_2cta_sh() >= 2) && nr) {
      const bool use_p = kCs && up_pred;
      if (pdl_post_k()) launch_up_r16_2cta_impl<false, true>(p, cfg, cs, cmp_up, use_p, st);
      else launch_up_r16_2cta_impl<false, false>(p, cfg, cs, cmp_up, use_p, st);
      return;
    }
  }
  if constexpr (RB != kLowRows && kCs) {
    if (nr && p.sh_early) {
      const int csm = !cs ? 0 : (cmp_up ? 2 : 1);
      const int max_tasks = kJB * (1 + kTopK * p.M);
      if (pdl_post_k()) {
        constexpr auto k_se_pk = k_moe_up_r16<NT, WK, KU, false, false, 0, true, false, true>;
        constexpr auto k_cs_se_pk = k_moe_up_r16<NT, WK, KU, true, false, 0, true, false, true>;
        constexpr auto k_cs_se_cmp_pk = k_moe_up_r16<NT, WK, KU, true, false, 0, true, true, true>;
        constexpr auto k_se_p_pk = k_moe_up_r16<NT, WK, KU, false, false, 1, true, false, true>;
        constexpr auto k_cs_se_p_pk = k_moe_up_r16<NT, WK, KU, true, false, 1, true, false, true>;
        constexpr auto k_cs_se_p_cmp_pk = k_moe_up_r16<NT, WK, KU, true, false, 1, true, true, true>;
        static const int rse_pk[6] = {resident_ctas(k_se_pk, threads, 0), resident_ctas(k_cs_se_pk, threads, 0),
                                      resident_ctas(k_cs_se_cmp_pk, threads, 0), resident_ctas(k_se_p_pk, threads, 0),
                                      resident_ctas(k_cs_se_p_pk, threads, 0), resident_ctas(k_cs_se_p_cmp_pk, threads, 0)};
        int grid = cfg.up_grid > 0 ? cfg.up_grid : rse_pk[csm + 3 * (int)up_pred];
        grid = grid < max_tasks ? grid : max_tasks;
        auto fn = up_pred ? (cs ? (cmp_up ? k_cs_se_p_cmp_pk : k_cs_se_p_pk) : k_se_p_pk)
                          : (cs ? (cmp_up ? k_cs_se_cmp_pk : k_cs_se_pk) : k_se_pk);
        launch_pdl(fn, dim3(grid), dim3(threads), 0, st, cfg.pdl, p);
        return;
      }
      constexpr auto k_se = k_moe_up_r16<NT, WK, KU, false, false, 0, true, false>;
      constexpr auto k_cs_se = k_moe_up_r16<NT, WK, KU, true, false, 0, true, false>;
      constexpr auto k_cs_se_cmp = k_moe_up_r16<NT, WK, KU, true, false, 0, true, true>;
      constexpr auto k_se_p = k_moe_up_r16<NT, WK, KU, false, false, 1, true, false>;
      constexpr auto k_cs_se_p = k_moe_up_r16<NT, WK, KU, true, false, 1, true, false>;
      constexpr auto k_cs_se_p_cmp = k_moe_up_r16<NT, WK, KU, true, false, 1, true, true>;
      static const int rse[6] = {resident_ctas(k_se, threads, 0), resident_ctas(k_cs_se, threads, 0),
                                 resident_ctas(k_cs_se_cmp, threads, 0), resident_ctas(k_se_p, threads, 0),
                                 resident_ctas(k_cs_se_p, threads, 0), resident_ctas(k_cs_se_p_cmp, threads, 0)};
      int grid = cfg.up_grid > 0 ? cfg.up_grid : rse[csm + 3 * (int)up_pred];
      grid = grid < max_tasks ? grid : max_tasks;
      auto fn = up_pred ? (cs ? (cmp_up ? k_cs_se_p_cmp : k_cs_se_p) : k_se_p)
                        : (cs ? (cmp_up ? k_cs_se_cmp : k_cs_se) : k_se);
      launch_pdl(fn, dim3(grid), dim3(threads), 0, st, cfg.pdl, p);
      return;
    }
  }
  if constexpr (RB == kLowRows && kCs) {
    static const bool up_r8_sh4 = [] {
      const char* e = getenv("DSGB10_MOE_UP_R8_SH4");
      const bool v = e && atoi(e) != 0;
      if (v) fprintf(stderr, "moe: DSGB10_MOE_UP_R8_SH4=1 (Sh4=true zero-spill k_moe_up for R=1..8, REG<=128 STACK:0, 0-ULP)\n");
      return v;
    }();
    const bool use_sh4 = up_r8_sh4 && (p.w.sh_w1_4 != nullptr);
    if (nr && p.sh_early) {
      const bool pk = pdl_post_k();
      if (use_sh4) {
        if (pk) launch_up_r8_sh_early_impl<NT, WK, KU, CC, true, true>(p, cfg, cs, cmp_up, up_pred, st);
        else launch_up_r8_sh_early_impl<NT, WK, KU, CC, true, false>(p, cfg, cs, cmp_up, up_pred, st);
      } else {
        if (pk) launch_up_r8_sh_early_impl<NT, WK, KU, CC, false, true>(p, cfg, cs, cmp_up, up_pred, st);
        else launch_up_r8_sh_early_impl<NT, WK, KU, CC, false, false>(p, cfg, cs, cmp_up, up_pred, st);
      }
      return;
    }
    if (!nr && (p.oea_k0 == 0 || p.M < p.oea_min)) {
      const bool pk = pdl_post_k();
      if (use_sh4) {
        if (pk) launch_up_r8_nooea_impl<NT, WK, KU, CC, true, true>(p, cfg, cs, cmp_up, up_pred, st);
        else launch_up_r8_nooea_impl<NT, WK, KU, CC, true, false>(p, cfg, cs, cmp_up, up_pred, st);
      } else {
        if (pk) launch_up_r8_nooea_impl<NT, WK, KU, CC, false, true>(p, cfg, cs, cmp_up, up_pred, st);
        else launch_up_r8_nooea_impl<NT, WK, KU, CC, false, false>(p, cfg, cs, cmp_up, up_pred, st);
      }
      return;
    }
    if (use_sh4 || pdl_post_k()) {
      const bool pk = pdl_post_k();
      if (use_sh4) {
        if (pk) launch_up_r8_std_impl<NT, WK, KU, CC, true, true>(p, cfg, cs, cmp_up, nr, up_pred, st);
        else launch_up_r8_std_impl<NT, WK, KU, CC, true, false>(p, cfg, cs, cmp_up, nr, up_pred, st);
      } else {
        launch_up_r8_std_impl<NT, WK, KU, CC, false, true>(p, cfg, cs, cmp_up, nr, up_pred, st);
      }
      return;
    }
  }
  constexpr auto kernel_cs_fr_cmp = [] {
    if constexpr (!kCs) return kernel_fr;
    else if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC, true, true, true, 0, false, false, true>;
    else return k_moe_up_r16<NT, WK, KU, true, true, 0, false, true>;
  }();
  constexpr auto kernel_cs_nr_cmp = [] {
    if constexpr (!kCs) return kernel_nr;
    else if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC, true, false, true, 0, false, false, true>;
    else return k_moe_up_r16<NT, WK, KU, true, false, 0, false, true>;
  }();
  constexpr auto kernel_nr_p = [] {
    if constexpr (!kCs) return kernel_nr;
    else if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC, false, false, true, 1>;
    else return k_moe_up_r16<NT, WK, KU, false, false, 1>;
  }();
  constexpr auto kernel_cs_nr_p = [] {
    if constexpr (!kCs) return kernel_cs_nr;
    else if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC, true, false, true, 1>;
    else return k_moe_up_r16<NT, WK, KU, true, false, 1>;
  }();
  constexpr auto kernel_cs_nr_p_cmp = [] {
    if constexpr (!kCs) return kernel_cs_nr;
    else if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC, true, false, true, 1, false, false, true>;
    else return k_moe_up_r16<NT, WK, KU, true, false, 1, false, true>;
  }();
  static const int res[9] = {resident_ctas(kernel_fr, threads, 0), resident_ctas(kernel_cs_fr, threads, 0),
                             resident_ctas(kernel_cs_fr_cmp, threads, 0), resident_ctas(kernel_nr, threads, 0),
                             resident_ctas(kernel_cs_nr, threads, 0), resident_ctas(kernel_cs_nr_cmp, threads, 0),
                             resident_ctas(kernel_nr_p, threads, 0), resident_ctas(kernel_cs_nr_p, threads, 0),
                             resident_ctas(kernel_cs_nr_p_cmp, threads, 0)};
  const int max_tasks = kJB * (1 + kTopK * p.M);
  const bool use_p = nr && kCs && up_pred;
  const int csm = !cs ? 0 : (cmp_up ? 2 : 1);
  int grid = cfg.up_grid > 0 ? cfg.up_grid : res[csm + (use_p ? 6 : 3 * (int)nr)];
  grid = grid < max_tasks ? grid : max_tasks;
  auto fn = use_p ? (cs ? (cmp_up ? kernel_cs_nr_p_cmp : kernel_cs_nr_p) : kernel_nr_p)
                  : (nr ? (cs ? (cmp_up ? kernel_cs_nr_cmp : kernel_cs_nr) : kernel_nr)
                        : (cs ? (cmp_up ? kernel_cs_fr_cmp : kernel_cs_fr) : kernel_fr));
  launch_pdl(fn, dim3(grid), dim3(threads), 0, st, cfg.pdl, p);
}

int moe_sm_count() {
  static const int n = [] {
    int d = 0, c = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, d));
    return c;
  }();
  return n;
}

template <int W, int R, int RB = kLowRows>
void launch_down(const Params& p, const MoeCfg& cfg, cudaStream_t st) {
  const bool nr = p.logits == nullptr;
  if constexpr (RB == kLowRows) {
    constexpr bool kCs = (W == 4 && R == 1) || (W == 16 && R == 4);
    constexpr auto k_fr = k_moe_down<W, R, false, true>;
    constexpr auto k_nr = k_moe_down<W, R, false, false>;
    constexpr auto k_cs_fr = [] { if constexpr (kCs) return k_moe_down<W, R, true, true>; else return k_fr; }();
    constexpr auto k_cs_nr = [] { if constexpr (kCs) return k_moe_down<W, R, true, false>; else return k_nr; }();
    const size_t smem = (size_t)(kTopK * p.M + 1) * p.M * 16 * R * sizeof(__nv_bfloat16);
    static bool attr = false;
    if (!attr) {
      const int most = (kLowRows * kTopK + 1) * kLowRows * 16 * R * sizeof(__nv_bfloat16);
      CUDA_CHECK(cudaFuncSetAttribute(k_fr, cudaFuncAttributeMaxDynamicSharedMemorySize, most));
      CUDA_CHECK(cudaFuncSetAttribute(k_nr, cudaFuncAttributeMaxDynamicSharedMemorySize, most));
      CUDA_CHECK(cudaFuncSetAttribute(k_cs_fr, cudaFuncAttributeMaxDynamicSharedMemorySize, most));
      CUDA_CHECK(cudaFuncSetAttribute(k_cs_nr, cudaFuncAttributeMaxDynamicSharedMemorySize, most));
      attr = true;
    }
    const bool cs = kCs && p.w.c2.code;
    if (!cs && p.w.c2.compact)
      die("moe: non-CS down kernel variant requires raw scales (unset DSGB10_MOE_COMPACT_EXC)");
    if (nr && cfg.compact) {
      if constexpr (W == 16 && R == 4) {
        if (down_geom().small == 1) {
          constexpr int kGrid = (kT2 + 7 - 1) / 7;
          constexpr auto kc_cs_g = k_moe_down_compact<16, 7, true, 6, true, 1, false>;
          constexpr auto kc_cs_g_cmp = k_moe_down_compact<16, 7, true, 6, true, 1, true>;
          constexpr auto kc_nc_g = k_moe_down_compact<16, 7, false, 6, true, 1, false>;
          launch_pdl(cs ? (p.w.c2.compact ? kc_cs_g_cmp : kc_cs_g) : kc_nc_g, dim3(kGrid), dim3(512), 0, st, cfg.pdl, p);
          return;
        }
        static const bool down_r8_2cta = [] {
          const char* e = getenv("DSGB10_MOE_DOWN_R8_2CTA");
          const bool v = e && atoi(e) != 0;
          if (v)
            fprintf(stderr,
                    "moe: DSGB10_MOE_DOWN_R8_2CTA=1 (W=8 R=2 256t 2-CTA/SM 96-CTA persistent Sh4 k_moe_down_compact_2cta for R=1..8, 0-ULP)\n");
          return v;
        }();
        if (down_r8_2cta) {
          const bool sh4 = p.w.sh_w2_4 != nullptr;
          const bool cmp = p.w.c2.compact != 0;
          const int ctas = std::min(kDim / 16 / 2, 2 * moe_sm_count());
          const bool pk = pdl_post_k();
          auto fn = pk
                        ? (sh4 ? (cs ? (cmp ? k_moe_down_compact_2cta<8, 2, true, 6, true, true, true, true>
                                            : k_moe_down_compact_2cta<8, 2, true, 6, true, true, false, true>)
                                     : k_moe_down_compact_2cta<8, 2, false, 6, true, true, false, true>)
                               : (cs ? (cmp ? k_moe_down_compact_2cta<8, 2, true, 6, true, false, true, true>
                                            : k_moe_down_compact_2cta<8, 2, true, 6, true, false, false, true>)
                                     : k_moe_down_compact_2cta<8, 2, false, 6, true, false, false, true>))
                        : (sh4 ? (cs ? (cmp ? k_moe_down_compact_2cta<8, 2, true, 6, true, true, true, false>
                                            : k_moe_down_compact_2cta<8, 2, true, 6, true, true, false, false>)
                                     : k_moe_down_compact_2cta<8, 2, false, 6, true, true, false, false>)
                               : (cs ? (cmp ? k_moe_down_compact_2cta<8, 2, true, 6, true, false, true, false>
                                            : k_moe_down_compact_2cta<8, 2, true, 6, true, false, false, false>)
                                     : k_moe_down_compact_2cta<8, 2, false, 6, true, false, false, false>));
          launch_pdl(fn, dim3(ctas), dim3(256), 0, st, cfg.pdl, p);
          return;
        }
        static const bool wave48_moedn = getenv("DSGB10_WAVE48_MOEDN") && atoi(getenv("DSGB10_WAVE48_MOEDN")) != 0;
        if (wave48_moedn) {
          const int ctas = std::min(kDim / 16 / R, moe_sm_count());
          launch_pdl(cs ? k_moe_down_compact_p<W, R, true, 6, true> : k_moe_down_compact_p<W, R, false, 6, true>,
                     dim3(ctas), dim3(32 * W), 0, st, cfg.pdl, p);
          return;
        }
        static const bool down_1wave = [] {
          const char* e = getenv("DSGB10_MOE_DOWN_1WAVE");
          const bool v = !e || atoi(e) != 0;
          if (v) fprintf(stderr, "moe: DSGB10_MOE_DOWN_1WAVE=1 (W=8 256t 2-CTA/SM 80-CTA 1-wave k_moe_down_compact for R=2..8, 0-ULP)\n");
          return v;
        }();
        if (down_1wave) {
          if (pdl_post_k()) {
            constexpr auto kc_cs_1w_pk = k_moe_down_compact<8, 4, true, 6, true, 2, false, true>;
            constexpr auto kc_cs_1w_cmp_pk = k_moe_down_compact<8, 4, true, 6, true, 2, true, true>;
            constexpr auto kc_nc_1w_pk = k_moe_down_compact<8, 4, false, 6, true, 2, false, true>;
            launch_pdl(cs ? (p.w.c2.compact ? kc_cs_1w_cmp_pk : kc_cs_1w_pk) : kc_nc_1w_pk, dim3(kDim / 16 / 4), dim3(256), 0, st, cfg.pdl, p);
            return;
          }
          constexpr auto kc_cs_1w = k_moe_down_compact<8, 4, true, 6, true, 2, false>;
          constexpr auto kc_cs_1w_cmp = k_moe_down_compact<8, 4, true, 6, true, 2, true>;
          constexpr auto kc_nc_1w = k_moe_down_compact<8, 4, false, 6, true, 2, false>;
          launch_pdl(cs ? (p.w.c2.compact ? kc_cs_1w_cmp : kc_cs_1w) : kc_nc_1w, dim3(kDim / 16 / 4), dim3(256), 0, st, cfg.pdl, p);
          return;
        }
      }
      constexpr auto kc_cs = [] { if constexpr (kCs) return k_moe_down_compact<W, R, true, 6, true, 1, false>; else return k_moe_down_compact<W, R, false, 6, true, 1, false>; }();
      constexpr auto kc_cs_cmp = [] { if constexpr (kCs) return k_moe_down_compact<W, R, true, 6, true, 1, true>; else return k_moe_down_compact<W, R, false, 6, true, 1, false>; }();
      launch_pdl(cs ? (p.w.c2.compact ? kc_cs_cmp : kc_cs) : k_moe_down_compact<W, R, false, 6, true, 1, false>, dim3(kDim / 16 / R), dim3(32 * W), 0, st, cfg.pdl, p);
      return;
    }
    if (nr && cfg.compact3 && !cs) {
      if constexpr (W == 16 && R == 4) {
        static const bool down_r8_2cta_c3 = getenv("DSGB10_MOE_DOWN_R8_2CTA") && atoi(getenv("DSGB10_MOE_DOWN_R8_2CTA")) != 0;
        if (down_r8_2cta_c3) {
          const bool sh4 = p.w.sh_w2_4 != nullptr;
          const int ctas = std::min(kDim / 16 / 2, 2 * moe_sm_count());
          launch_pdl(sh4 ? k_moe_down_compact_2cta<8, 2, false, 3, false, true>
                         : k_moe_down_compact_2cta<8, 2, false, 3, false, false>,
                     dim3(ctas), dim3(256), 0, st, cfg.pdl, p);
          return;
        }
        static const bool down_1wave_c3 = !getenv("DSGB10_MOE_DOWN_1WAVE") || atoi(getenv("DSGB10_MOE_DOWN_1WAVE")) != 0;
        if (down_1wave_c3) {
          launch_pdl(k_moe_down_compact<8, 4, false, 3, false, 2>, dim3(kDim / 16 / 4), dim3(256), 0, st, cfg.pdl, p);
          return;
        }
      }
      launch_pdl(k_moe_down_compact<W, R, false, 3, false>, dim3(kDim / 16 / R), dim3(32 * W), 0, st, cfg.pdl, p);
      return;
    }
    auto fn = nr ? (cs ? k_cs_nr : k_nr) : (cs ? k_cs_fr : k_fr);
    launch_pdl(fn, dim3(kDim / 16 / R), dim3(32 * W), smem, st, cfg.pdl, p);
  } else {
    constexpr bool kCs = W == 8 && R == 4;
    constexpr auto k_fr = k_moe_down_r16<W, R, false, true>;
    constexpr auto k_nr = k_moe_down_r16<W, R, false, false>;
    constexpr auto k_cs_fr = [] { if constexpr (kCs) return k_moe_down_r16<W, R, true, true>; else return k_fr; }();
    constexpr auto k_cs_nr = [] { if constexpr (kCs) return k_moe_down_r16<W, R, true, false>; else return k_nr; }();
    const bool cs = kCs && p.w.c2.code;
    if (!cs && p.w.c2.compact)
      die("moe: non-CS down16 kernel variant requires raw scales (unset DSGB10_MOE_COMPACT_EXC)");
    if (nr && cfg.compact) {
      const bool strip = (cfg.col0 != 0 || cfg.cols != kDim);
      if constexpr (W == 8 && R == 4) {
        static const bool wave48_moedn = getenv("DSGB10_WAVE48_MOEDN") && atoi(getenv("DSGB10_WAVE48_MOEDN")) != 0;
        if (wave48_moedn && !strip) {
          const int ctas = std::min(kDim / 16 / R, moe_sm_count());
          launch_pdl(cs ? k_moe_down_r16_compact_p<W, R, true, 6, true> : k_moe_down_r16_compact_p<W, R, false, 6, true>,
                     dim3(ctas), dim3(32 * W), 0, st, cfg.pdl, p);
          return;
        }
      }
      constexpr int kCtaCols = 16 * R;
      if (strip && (cfg.col0 < 0 || cfg.cols < kCtaCols || cfg.col0 % kCtaCols || cfg.cols % kCtaCols || cfg.col0 + cfg.cols > kDim))
        die("launch_down(r16_compact strip): col0=%d cols=%d cta=%d", cfg.col0, cfg.cols, kCtaCols);
      Params pd = p;
      pd.tile_off = strip ? (cfg.col0 / 16) : 0;
      const int nblocks = strip ? (cfg.cols / kCtaCols) : (kDim / kCtaCols);
      const bool use_pdl = cfg.pdl && (!strip || cfg.col0 == 0);
      if constexpr (W == 8 && R == 4) {
        if (!strip && down_geom().r16 == 1) {
          constexpr int kGrid = (kT2 + 7 - 1) / 7;
          constexpr auto kc_cs_g = k_moe_down_r16_compact<8, 7, true, 6, true, 1, false>;
          constexpr auto kc_cs_g_cmp = k_moe_down_r16_compact<8, 7, true, 6, true, 1, true>;
          constexpr auto kc_nc_g = k_moe_down_r16_compact<8, 7, false, 6, true, 1, false>;
          launch_pdl(cs ? (p.w.c2.compact ? kc_cs_g_cmp : kc_cs_g) : kc_nc_g, dim3(kGrid), dim3(256), 0, st, use_pdl, pd);
          return;
        }
      }
      if constexpr (W <= 8) {
        static const bool down_2cta = !getenv("DSGB10_MOE_DOWN_2CTA") || atoi(getenv("DSGB10_MOE_DOWN_2CTA")) != 0;
        if (down_2cta) {
          const bool sh4 = p.w.sh_w2_4 != nullptr;
          const bool cmp = p.w.c2.compact != 0;
          if constexpr (W == 8 && R == 4) {
            if (w35_down_r2()) {
              constexpr int kCtaCols2 = 32;
              if (strip && (cfg.col0 < 0 || cfg.cols < kCtaCols2 || (cfg.col0 & 31) || (cfg.cols & 31) || cfg.col0 + cfg.cols > kDim))
                die("launch_down(r16_compact R=2 strip): col0=%d cols=%d", cfg.col0, cfg.cols);
              const int nblocks2 = strip ? (cfg.cols / kCtaCols2) : (kDim / kCtaCols2);
              if (pdl_post_k()) {
                constexpr auto kc2_cs_sh4_pk = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<8, 2, true, 6, true, true, false, true>; else return k_moe_down_r16_compact_2cta<8, 2, false, 6, true, true, false, true>; }();
                constexpr auto kc2_cs_sh4_cmp_pk = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<8, 2, true, 6, true, true, true, true>; else return k_moe_down_r16_compact_2cta<8, 2, false, 6, true, true, false, true>; }();
                constexpr auto kc2_cs_fp8_pk = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<8, 2, true, 6, true, false, false, true>; else return k_moe_down_r16_compact_2cta<8, 2, false, 6, true, false, false, true>; }();
                constexpr auto kc2_cs_fp8_cmp_pk = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<8, 2, true, 6, true, false, true, true>; else return k_moe_down_r16_compact_2cta<8, 2, false, 6, true, false, false, true>; }();
                auto fn2 = sh4 ? (cs ? (cmp ? kc2_cs_sh4_cmp_pk : kc2_cs_sh4_pk) : k_moe_down_r16_compact_2cta<8, 2, false, 6, true, true, false, true>)
                               : (cs ? (cmp ? kc2_cs_fp8_cmp_pk : kc2_cs_fp8_pk) : k_moe_down_r16_compact_2cta<8, 2, false, 6, true, false, false, true>);
                launch_pdl(fn2, dim3(nblocks2), dim3(256), 0, st, use_pdl, pd);
                return;
              }
              constexpr auto kc2_cs_sh4 = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<8, 2, true, 6, true, true, false>; else return k_moe_down_r16_compact_2cta<8, 2, false, 6, true, true, false>; }();
              constexpr auto kc2_cs_sh4_cmp = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<8, 2, true, 6, true, true, true>; else return k_moe_down_r16_compact_2cta<8, 2, false, 6, true, true, false>; }();
              constexpr auto kc2_cs_fp8 = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<8, 2, true, 6, true, false, false>; else return k_moe_down_r16_compact_2cta<8, 2, false, 6, true, false, false>; }();
              constexpr auto kc2_cs_fp8_cmp = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<8, 2, true, 6, true, false, true>; else return k_moe_down_r16_compact_2cta<8, 2, false, 6, true, false, false>; }();
              auto fn2 = sh4 ? (cs ? (cmp ? kc2_cs_sh4_cmp : kc2_cs_sh4) : k_moe_down_r16_compact_2cta<8, 2, false, 6, true, true, false>)
                             : (cs ? (cmp ? kc2_cs_fp8_cmp : kc2_cs_fp8) : k_moe_down_r16_compact_2cta<8, 2, false, 6, true, false, false>);
              launch_pdl(fn2, dim3(nblocks2), dim3(256), 0, st, use_pdl, pd);
              return;
            }
          }
          if (pdl_post_k()) {
            constexpr auto kc_cs_sh4_pk = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<W, R, true, 6, true, true, false, true>; else return k_moe_down_r16_compact_2cta<W, R, false, 6, true, true, false, true>; }();
            constexpr auto kc_cs_sh4_cmp_pk = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<W, R, true, 6, true, true, true, true>; else return k_moe_down_r16_compact_2cta<W, R, false, 6, true, true, false, true>; }();
            constexpr auto kc_cs_fp8_pk = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<W, R, true, 6, true, false, false, true>; else return k_moe_down_r16_compact_2cta<W, R, false, 6, true, false, false, true>; }();
            constexpr auto kc_cs_fp8_cmp_pk = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<W, R, true, 6, true, false, true, true>; else return k_moe_down_r16_compact_2cta<W, R, false, 6, true, false, false, true>; }();
            auto fn = sh4 ? (cs ? (cmp ? kc_cs_sh4_cmp_pk : kc_cs_sh4_pk) : k_moe_down_r16_compact_2cta<W, R, false, 6, true, true, false, true>)
                          : (cs ? (cmp ? kc_cs_fp8_cmp_pk : kc_cs_fp8_pk) : k_moe_down_r16_compact_2cta<W, R, false, 6, true, false, false, true>);
            launch_pdl(fn, dim3(nblocks), dim3(32 * W), 0, st, use_pdl, pd);
            return;
          }
          constexpr auto kc_cs_sh4 = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<W, R, true, 6, true, true, false>; else return k_moe_down_r16_compact_2cta<W, R, false, 6, true, true, false>; }();
          constexpr auto kc_cs_sh4_cmp = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<W, R, true, 6, true, true, true>; else return k_moe_down_r16_compact_2cta<W, R, false, 6, true, true, false>; }();
          constexpr auto kc_cs_fp8 = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<W, R, true, 6, true, false, false>; else return k_moe_down_r16_compact_2cta<W, R, false, 6, true, false, false>; }();
          constexpr auto kc_cs_fp8_cmp = [] { if constexpr (kCs) return k_moe_down_r16_compact_2cta<W, R, true, 6, true, false, true>; else return k_moe_down_r16_compact_2cta<W, R, false, 6, true, false, false>; }();
          auto fn = sh4 ? (cs ? (cmp ? kc_cs_sh4_cmp : kc_cs_sh4) : k_moe_down_r16_compact_2cta<W, R, false, 6, true, true, false>)
                        : (cs ? (cmp ? kc_cs_fp8_cmp : kc_cs_fp8) : k_moe_down_r16_compact_2cta<W, R, false, 6, true, false, false>);
          launch_pdl(fn, dim3(nblocks), dim3(32 * W), 0, st, use_pdl, pd);
          return;
        }
      }
      constexpr auto kc_cs = [] { if constexpr (kCs) return k_moe_down_r16_compact<W, R, true, 6, true, 1, false>; else return k_moe_down_r16_compact<W, R, false, 6, true, 1, false>; }();
      constexpr auto kc_cs_cmp = [] { if constexpr (kCs) return k_moe_down_r16_compact<W, R, true, 6, true, 1, true>; else return k_moe_down_r16_compact<W, R, false, 6, true, 1, false>; }();
      launch_pdl(cs ? (p.w.c2.compact ? kc_cs_cmp : kc_cs) : k_moe_down_r16_compact<W, R, false, 6, true, 1, false>, dim3(nblocks), dim3(32 * W), 0, st, use_pdl, pd);
      return;
    }
    if (nr && cfg.compact3 && !cs) {
      if constexpr (W <= 8) {
        static const bool down_2cta = !getenv("DSGB10_MOE_DOWN_2CTA") || atoi(getenv("DSGB10_MOE_DOWN_2CTA")) != 0;
        if (down_2cta) {
          const bool sh4 = p.w.sh_w2_4 != nullptr;
          launch_pdl(sh4 ? k_moe_down_r16_compact_2cta<W, R, false, 3, false, true>
                         : k_moe_down_r16_compact_2cta<W, R, false, 3, false, false>,
                     dim3(kDim / 16 / R), dim3(32 * W), 0, st, cfg.pdl, p);
          return;
        }
      }
      launch_pdl(k_moe_down_r16_compact<W, R, false, 3, false>, dim3(kDim / 16 / R), dim3(32 * W), 0, st, cfg.pdl, p);
      return;
    }
    auto fn = nr ? (cs ? k_cs_nr : k_nr) : (cs ? k_cs_fr : k_fr);
    launch_pdl(fn, dim3(kDim / 16 / R), dim3(32 * W), 0, st, cfg.pdl, p);
  }
}

}  // namespace

void tile_fp4(const uint8_t* w, const uint8_t* s, uint8_t* wt, uint8_t* st_, int N, int K, cudaStream_t st) {
  if (N % 16 || K % 64) die("tile_fp4: N=%d K=%d", N, K);
  k_tile_fp4<<<1024, 256, 0, st>>>(w, s, wt, st_, N, K);
  CUDA_CHECK(cudaGetLastError());
}

size_t scale_code_words(int E, int N, int KB) { return (size_t)E * (N / 16) * code_block_words(KB / 2); }

double scale_code(const uint8_t* s, int E, int N, int KB, uint32_t* code, int* base, cudaStream_t st) {
  if (E < 1 || N % 16 || KB % 2) die("scale_code: E=%d N=%d KB=%d", E, N, KB);
  const size_t n = (size_t)E * N * KB, tiles = (size_t)E * (N / 16);
  const int P = KB / 2;
  unsigned long long* d;  // [256] the histogram, [256] the groups coded
  CUDA_CHECK(cudaMalloc(&d, 257 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemsetAsync(d, 0, 257 * sizeof(unsigned long long), st));
  k_scale_hist<<<256, 256, 0, st>>>(s, n, d);
  CUDA_CHECK(cudaGetLastError());
  unsigned long long h[257];
  CUDA_CHECK(cudaMemcpyAsync(h, d, 256 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  int b0 = 0;
  for (int v = 1; v < 256; ++v)
    if (h[v] > h[b0]) b0 = v;
  const int b = b0 > 0 && h[b0 - 1] > (b0 < 255 ? h[b0 + 1] : 0ull) ? b0 - 1 : b0;  // {b, b + 1}: wfix's pair
  CUDA_CHECK(cudaMemsetAsync(code, 0, scale_code_words(E, N, KB) * 4, st));
  const size_t threads = tiles * ((P + 31) / 32);
  k_scale_code<<<(unsigned)((threads + 255) / 256), 256, 0, st>>>(s, tiles, P, (uint32_t)b, code, d + 256);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(h + 256, d + 256, sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(d));
  *base = b;
  return (double)h[256] / (double)(tiles * P);
}

double scale_code_compact(const uint8_t* s, int E, int N, int KB, uint32_t* code, int* base, uint8_t** exc_out,
                          size_t* exc_bytes, cudaStream_t st) {
  if (E < 1 || N % 16 || KB % 2 || !exc_out || !exc_bytes)
    die("scale_code_compact: E=%d N=%d KB=%d", E, N, KB);
  const size_t n = (size_t)E * N * KB, tiles = (size_t)E * (N / 16);
  const int P = KB / 2;
  unsigned long long* d;  // [0..255] hist, [256] coded, [257] verify_bad
  unsigned int* d_ctr;
  CUDA_CHECK(cudaMalloc(&d, 258 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&d_ctr, sizeof(unsigned int)));
  CUDA_CHECK(cudaMemsetAsync(d, 0, 258 * sizeof(unsigned long long), st));
  CUDA_CHECK(cudaMemsetAsync(d_ctr, 0, sizeof(unsigned int), st));
  k_scale_hist<<<256, 256, 0, st>>>(s, n, d);
  CUDA_CHECK(cudaGetLastError());
  unsigned long long h[258];
  CUDA_CHECK(cudaMemcpyAsync(h, d, 256 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  int b0 = 0;
  for (int v = 1; v < 256; ++v)
    if (h[v] > h[b0]) b0 = v;
  const int b = b0 > 0 && h[b0 - 1] > (b0 < 255 ? h[b0 + 1] : 0ull) ? b0 - 1 : b0;
  CUDA_CHECK(cudaMemsetAsync(code, 0, scale_code_words(E, N, KB) * 4, st));
  const size_t threads = tiles * (size_t)((P + 31) / 32);
  k_scale_code<<<(unsigned)((threads + 255) / 256), 256, 0, st>>>(s, tiles, P, (uint32_t)b, code, d + 256);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(h + 256, d + 256, sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  const size_t total_groups = tiles * (size_t)P;
  if (h[256] > total_groups) die("scale_code_compact: coded %llu > total %zu", h[256], total_groups);
  const size_t n_exc = total_groups - (size_t)h[256];
  if (n_exc > (size_t)0x07FFFFFFu) die("scale_code_compact: exc count overflow %zu", n_exc);
  const size_t bytes = (n_exc > 0 ? n_exc : 1) * 32;
  uint8_t* exc = nullptr;
  CUDA_CHECK(cudaMalloc(&exc, bytes));
  if (n_exc == 0) {
    CUDA_CHECK(cudaMemsetAsync(exc, 0, bytes, st));
  } else {
    k_scale_pack_exc<<<(unsigned)((threads + 255) / 256), 256, 0, st>>>(s, tiles, P, code, exc, d_ctr);
    CUDA_CHECK(cudaGetLastError());
    unsigned int packed = 0;
    CUDA_CHECK(cudaMemcpyAsync(&packed, d_ctr, sizeof(unsigned int), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    if ((size_t)packed != n_exc) die("scale_code_compact: packed %u != n_exc %zu", packed, n_exc);
  }
  const uint32_t base4 = (uint32_t)b * 0x01010101u;
  k_scale_verify_compact<<<(unsigned)((total_groups + 255) / 256), 256, 0, st>>>(s, tiles, P, base4, code, exc,
                                                                                 d + 257);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(h + 257, d + 257, sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(d_ctr));
  CUDA_CHECK(cudaFree(d));
  if (h[257] != 0) {
    cudaFree(exc);
    die("scale_code_compact: 0-ULP verify failed with %llu word mismatches (E=%d N=%d KB=%d)", h[257], E, N, KB);
  }
  *base = b;
  *exc_out = exc;
  *exc_bytes = bytes;
  return (double)h[256] / (double)total_groups;
}

inline int moe_redasync_mode() {
  static const int v = [] {
    const char* e = getenv("DSGB10_MOE_REDASYNC");
    const int m = e ? atoi(e) : 0;
    if (m > 0)
      fprintf(stderr, "moe: DSGB10_MOE_REDASYNC=%d (0-ULP per-expert up_done RedAsync MoE R=9..16: mode1=1cta-up, mode2=2cta-up co-resident)\n", m);
    return m;
  }();
  return v;
}

inline int moe_redasync_upgrid() {
  static const int v = [] {
    const char* e = getenv("DSGB10_MOE_REDASYNC_UPGRID");
    return (e && atoi(e) > 0) ? atoi(e) : 0;
  }();
  return v;
}

size_t moe_workspace_bytes() {
  return kCtrOff + ((moe_fused_lpt_mode() > 0 || moe_redasync_mode() > 0) ? (size_t)kFusedSyncInts : 2u) * sizeof(int);
}

namespace {

// Wave 21B (DSGB10_MOE_FUSED_LPT=1/2): launch single persistent 96-CTA fused Up->Down kernel when eligible.
bool can_launch_fused_lpt(const Params& p, const MoeCfg& cfg) {
  const int mode = moe_fused_lpt_mode();
  if (mode <= 0) return false;
  if (p.M < 2 || p.M > kMaxRows) return false;
  if (p.M > kLowRows && mode < 2) return false;
  if (cfg.col0 != 0 || cfg.cols != kDim || cfg.compact3) return false;
  if (p.M <= kLowRows ? (cfg.up != 0) : (cfg.up16 != 4)) return false;
  if (!p.w.c1.code || !p.w.c3.code || !p.w.c2.code) return false;
  if (p.w.c1.compact != p.w.c3.compact || p.w.c1.compact != p.w.c2.compact) return false;
  const bool sh4 = p.w.sh_w1_4 != nullptr;
  if (sh4 && (!p.w.sh_w3_4 || !p.w.sh_w2_4 || !p.w.sh_c1.code || !p.w.sh_c3.code || !p.w.sh_c2.code)) return false;
  if (!sh4 && (p.w.sh_w2_4 != nullptr)) return false;
  return true;
}

bool try_launch_fused_lpt(const Params& p, const MoeCfg& cfg, cudaStream_t st) {
  if (!can_launch_fused_lpt(p, cfg)) return false;
  const bool sh4 = p.w.sh_w1_4 != nullptr;
  const bool cmp = p.w.c1.compact != 0;
  Params pd = p;
  pd.ctr = reinterpret_cast<int*>(pd.hq + kCtrOff);
  pd.post_k = pdl_post_k();
  const int idx = (int)sh4 + 2 * (int)cmp;
  if (pd.M <= kLowRows) {
    static const int res8[4] = {
        resident_ctas(k_moe_fused_lpt_r8<false, false>, 256, 0),
        resident_ctas(k_moe_fused_lpt_r8<true, false>, 256, 0),
        resident_ctas(k_moe_fused_lpt_r8<false, true>, 256, 0),
        resident_ctas(k_moe_fused_lpt_r8<true, true>, 256, 0),
    };
    const int grid = std::min(res8[idx], 2 * moe_sm_count());
    if (grid <= 0) die("moe: k_moe_fused_lpt_r8 grid=%d", grid);
    switch (idx) {
      case 0: launch_pdl(k_moe_fused_lpt_r8<false, false>, dim3(grid), dim3(256), 0, st, cfg.pdl, pd); break;
      case 1: launch_pdl(k_moe_fused_lpt_r8<true, false>, dim3(grid), dim3(256), 0, st, cfg.pdl, pd); break;
      case 2: launch_pdl(k_moe_fused_lpt_r8<false, true>, dim3(grid), dim3(256), 0, st, cfg.pdl, pd); break;
      default: launch_pdl(k_moe_fused_lpt_r8<true, true>, dim3(grid), dim3(256), 0, st, cfg.pdl, pd); break;
    }
  } else {
    static const int res16[4] = {
        resident_ctas(k_moe_fused_lpt_r16<false, false>, 256, 0),
        resident_ctas(k_moe_fused_lpt_r16<true, false>, 256, 0),
        resident_ctas(k_moe_fused_lpt_r16<false, true>, 256, 0),
        resident_ctas(k_moe_fused_lpt_r16<true, true>, 256, 0),
    };
    const int grid = std::min(res16[idx], 2 * moe_sm_count());
    if (grid <= 0) die("moe: k_moe_fused_lpt_r16 grid=%d", grid);
    switch (idx) {
      case 0: launch_pdl(k_moe_fused_lpt_r16<false, false>, dim3(grid), dim3(256), 0, st, cfg.pdl, pd); break;
      case 1: launch_pdl(k_moe_fused_lpt_r16<true, false>, dim3(grid), dim3(256), 0, st, cfg.pdl, pd); break;
      case 2: launch_pdl(k_moe_fused_lpt_r16<false, true>, dim3(grid), dim3(256), 0, st, cfg.pdl, pd); break;
      default: launch_pdl(k_moe_fused_lpt_r16<true, true>, dim3(grid), dim3(256), 0, st, cfg.pdl, pd); break;
    }
  }
  return true;
}

// 9..16 rows: MoeCfg::up16/down16 pick from these (tensor cores; the builds that keep to their registers)
void run_moe16(const Params& p, MoeCfg cfg, cudaStream_t st) {
  if (cfg.phases & 1) switch (cfg.up16) {
    case 0: launch_up<1, 4, 2, false, kMaxRows>(p, cfg, st); break;
    case 1: launch_up<2, 4, 4, false, kMaxRows>(p, cfg, st); break;
    case 2: launch_up<4, 8, 2, false, kMaxRows>(p, cfg, st); break;
    case 3: launch_up<2, 8, 1, false, kMaxRows>(p, cfg, st); break;
    case 4: launch_up<2, 4, 2, false, kMaxRows>(p, cfg, st); break;
    default: die("moe: up16 variant %d", cfg.up16);
  }
  if (cfg.phases & 2) switch (cfg.down16) {
    case 0: launch_down<16, 2, kMaxRows>(p, cfg, st); break;
    case 1: launch_down<8, 2, kMaxRows>(p, cfg, st); break;
    case 2: launch_down<8, 4, kMaxRows>(p, cfg, st); break;
    case 3: launch_down<8, 1, kMaxRows>(p, cfg, st); break;
    case 4: launch_down<4, 1, kMaxRows>(p, cfg, st); break;
    default: die("moe: down16 variant %d", cfg.down16);
  }
}

void run_moe(const Params& p, MoeCfg cfg, cudaStream_t st) {
  if (p.M > kLowRows) return run_moe16(p, cfg, st);
  if (cfg.phases & 1) switch (cfg.up) {
    case 0: launch_up<1, 4, 4>(p, cfg, st); break;
    case 1: launch_up<2, 4, 4>(p, cfg, st); break;
    case 2: launch_up<1, 8, 4>(p, cfg, st); break;
    case 3: launch_up<2, 8, 2>(p, cfg, st); break;
    case 4: launch_up<4, 8, 2>(p, cfg, st); break;
    case 5: launch_up<1, 4, 8>(p, cfg, st); break;
    case 6: launch_up<1, 4, 2, true>(p, cfg, st); break;  // CUDA cores
    case 7: launch_up<2, 8, 1, true>(p, cfg, st); break;
    case 8: launch_up<4, 8, 1, true>(p, cfg, st); break;
    case 9: launch_up<1, 8, 2, true>(p, cfg, st); break;
    default: die("moe: up variant %d", cfg.up);
  }
  if (cfg.phases & 2) switch (cfg.down) {
    case 0: launch_down<8, 1>(p, cfg, st); break;
    case 1: launch_down<8, 2>(p, cfg, st); break;
    case 2: launch_down<4, 1>(p, cfg, st); break;
    case 3: launch_down<16, 2>(p, cfg, st); break;
    case 4: launch_down<16, 4>(p, cfg, st); break;
    default: die("moe: down variant %d", cfg.down);
  }
}

}  // namespace

void moe(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, const MoeWeights& w, void* ws,
         float* y, MoeCfg cfg, cudaStream_t st) {
  if (M < 1 || M > kMaxRows) die("moe: M=%d", M);
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, idx, wts, M, w, hq, hq + moe_hs_offset(M), y};
  p.weight_ef = w35_weight_ef();
  p.fast_m8 = (uint8_t)w35_fast_m8();
  p.ctr = cfg.dyn ? reinterpret_cast<int*>(hq + kCtrOff) : nullptr;
  if ((cfg.phases & 1) && cfg.compact3) {
    static const bool dspark_sh_early = [] {
      const char* e = getenv("DSGB10_MOE_UP_DSPARK_SH_EARLY");
      const bool v = !e || atoi(e) != 0;
      if (v) fprintf(stderr, "moe: DSGB10_MOE_UP_DSPARK_SH_EARLY=1 (hoisted 18 shared-expert tasks in DSpark dsk::moe behind router3_kernel, 0-ULP)\n");
      return v;
    }();
    p.sh_early = dspark_sh_early;
  }
  p.lpt_up = lpt_up_enabled() && cfg.compact && !cfg.compact3 && M >= 2;
  if (cfg.phases == 3 && cfg.compact && !cfg.compact3 && try_launch_fused_lpt(p, cfg, st)) return;
  run_moe(p, cfg, st);
}

size_t moe_rows_workspace_bytes() { return (size_t)(kWPicks + kWRows) * (kInter + kJB); }

namespace {
inline bool moe_up_rg_sh_early() {
  static const bool v = [] {
    const char* e = getenv("DSGB10_MOE_UP_RG_SH_EARLY");
    const bool on = !e || atoi(e) != 0;
    if (on) fprintf(stderr, "moe: DSGB10_MOE_UP_RG_SH_EARLY=1 (early PDL on router + hoisted 18 shared-expert tasks in k_moe_up_rg, 0-ULP)\n");
    return on;
  }();
  return v;
}

template <bool DraftTop3>
void moe_rows_impl(const Params& p, int M, int gq, bool csu, bool csd, cudaStream_t st, int phases, int col0, int cols, int up_grid_cap = 0) {
  const bool cmp_up = csu && p.w.c1.compact;
  const bool cmp_dn = csd && p.w.c2.compact;
  if constexpr (DraftTop3) {
    if (cmp_up || cmp_dn) die("moe_rows(DraftTop3): compact exc scales unsupported for draft top-3");
  }
  if (phases & 1) {
    static const bool up_2cta = !getenv("DSGB10_MOE_UP_2CTA") || atoi(getenv("DSGB10_MOE_UP_2CTA")) != 0;
    const int max_tasks = kJB * (1 + (DraftTop3 ? 3 : kTopK) * M);
    const bool sh4 = p.w.sh_w1_4 != nullptr;
    const int sh2cta = moe_up_r16_2cta_sh();
    const int sh2cta_maxm = (sh2cta >= 2) ? kWRows : 32;
    if (sh2cta && sh4 && moe_up_rg_sh_early() && (up_2cta || M <= sh2cta_maxm)) {
      if constexpr (!DraftTop3) {
        if (cmp_up) {
          static const int r_cmp = resident_ctas(k_moe_up_rg_2cta<true, false, true, true, true>, 256, 0);
          int grid = std::min(r_cmp, max_tasks);
          if (up_grid_cap > 0 && grid > up_grid_cap) grid = up_grid_cap;
          launch_pdl(k_moe_up_rg_2cta<true, false, true, true, true>, dim3(grid), dim3(256), 0, st, true, p);
          goto phase1_done;
        }
      }
      static const int res2_sh[2] = {resident_ctas(k_moe_up_rg_2cta<false, DraftTop3, true, true, false>, 256, 0),
                                     resident_ctas(k_moe_up_rg_2cta<true, DraftTop3, true, true, false>, 256, 0)};
      int grid = std::min(res2_sh[(int)csu], max_tasks);
      if (up_grid_cap > 0 && grid > up_grid_cap) grid = up_grid_cap;
      if (csu) launch_pdl(k_moe_up_rg_2cta<true, DraftTop3, true, true, false>, dim3(grid), dim3(256), 0, st, true, p);
      else launch_pdl(k_moe_up_rg_2cta<false, DraftTop3, true, true, false>, dim3(grid), dim3(256), 0, st, true, p);
    } else if (up_2cta || (sh2cta >= 2 && M <= kWRows)) {
      if constexpr (!DraftTop3) {
        if (cmp_up) {
          static const int r_cmp[2] = {resident_ctas(k_moe_up_rg_2cta<true, false, false, false, true>, 256, 0),
                                       resident_ctas(k_moe_up_rg_2cta<true, false, true, false, true>, 256, 0)};
          int grid = std::min(r_cmp[(int)sh4], max_tasks);
          if (up_grid_cap > 0 && grid > up_grid_cap) grid = up_grid_cap;
          if (sh4) launch_pdl(k_moe_up_rg_2cta<true, false, true, false, true>, dim3(grid), dim3(256), 0, st, true, p);
          else launch_pdl(k_moe_up_rg_2cta<true, false, false, false, true>, dim3(grid), dim3(256), 0, st, true, p);
          goto phase1_done;
        }
      }
      static const int res2[4] = {resident_ctas(k_moe_up_rg_2cta<false, DraftTop3, false, false, false>, 256, 0),
                                  resident_ctas(k_moe_up_rg_2cta<false, DraftTop3, true, false, false>, 256, 0),
                                  resident_ctas(k_moe_up_rg_2cta<true, DraftTop3, false, false, false>, 256, 0),
                                  resident_ctas(k_moe_up_rg_2cta<true, DraftTop3, true, false, false>, 256, 0)};
      const int idx = (int)sh4 + 2 * (int)csu;
      int grid = std::min(res2[idx], max_tasks);
      if (up_grid_cap > 0 && grid > up_grid_cap) grid = up_grid_cap;
      switch (idx) {
        case 0: launch_pdl(k_moe_up_rg_2cta<false, DraftTop3, false, false, false>, dim3(grid), dim3(256), 0, st, true, p); break;
        case 1: launch_pdl(k_moe_up_rg_2cta<false, DraftTop3, true, false, false>, dim3(grid), dim3(256), 0, st, true, p); break;
        case 2: launch_pdl(k_moe_up_rg_2cta<true, DraftTop3, false, false, false>, dim3(grid), dim3(256), 0, st, true, p); break;
        default: launch_pdl(k_moe_up_rg_2cta<true, DraftTop3, true, false, false>, dim3(grid), dim3(256), 0, st, true, p); break;
      }
    } else if (moe_up_rg_sh_early()) {
      if constexpr (!DraftTop3) {
        if (cmp_up) {
          static const int r_cmp[2] = {resident_ctas(k_moe_up_rg<2, true, false, true, true>, 256, 0),
                                       resident_ctas(k_moe_up_rg<4, true, false, true, true>, 256, 0)};
          const int grid = std::min(r_cmp[gq == 4], max_tasks);
          if (gq == 4) launch_pdl(k_moe_up_rg<4, true, false, true, true>, dim3(grid), dim3(256), 0, st, true, p);
          else launch_pdl(k_moe_up_rg<2, true, false, true, true>, dim3(grid), dim3(256), 0, st, true, p);
          goto phase1_done;
        }
      }
      static const int res_se[4] = {resident_ctas(k_moe_up_rg<2, false, DraftTop3, true, false>, 256, 0),
                                    resident_ctas(k_moe_up_rg<4, false, DraftTop3, true, false>, 256, 0),
                                    resident_ctas(k_moe_up_rg<2, true, DraftTop3, true, false>, 256, 0),
                                    resident_ctas(k_moe_up_rg<4, true, DraftTop3, true, false>, 256, 0)};
      const int grid = std::min(res_se[(gq == 4) + 2 * csu], max_tasks);
      switch ((gq == 4) + 2 * csu) {
        case 0: launch_pdl(k_moe_up_rg<2, false, DraftTop3, true, false>, dim3(grid), dim3(256), 0, st, true, p); break;
        case 1: launch_pdl(k_moe_up_rg<4, false, DraftTop3, true, false>, dim3(grid), dim3(256), 0, st, true, p); break;
        case 2: launch_pdl(k_moe_up_rg<2, true, DraftTop3, true, false>, dim3(grid), dim3(256), 0, st, true, p); break;
        default: launch_pdl(k_moe_up_rg<4, true, DraftTop3, true, false>, dim3(grid), dim3(256), 0, st, true, p); break;
      }
    } else {
      if constexpr (!DraftTop3) {
        if (cmp_up) {
          static const int r_cmp[2] = {resident_ctas(k_moe_up_rg<2, true, false, false, true>, 256, 0),
                                       resident_ctas(k_moe_up_rg<4, true, false, false, true>, 256, 0)};
          const int grid = std::min(r_cmp[gq == 4], max_tasks);
          if (gq == 4) launch_pdl(k_moe_up_rg<4, true, false, false, true>, dim3(grid), dim3(256), 0, st, true, p);
          else launch_pdl(k_moe_up_rg<2, true, false, false, true>, dim3(grid), dim3(256), 0, st, true, p);
          goto phase1_done;
        }
      }
      static const int res[4] = {resident_ctas(k_moe_up_rg<2, false, DraftTop3, false, false>, 256, 0),
                                 resident_ctas(k_moe_up_rg<4, false, DraftTop3, false, false>, 256, 0),
                                 resident_ctas(k_moe_up_rg<2, true, DraftTop3, false, false>, 256, 0),
                                 resident_ctas(k_moe_up_rg<4, true, DraftTop3, false, false>, 256, 0)};
      const int grid = std::min(res[(gq == 4) + 2 * csu], max_tasks);
      switch ((gq == 4) + 2 * csu) {
        case 0: launch_pdl(k_moe_up_rg<2, false, DraftTop3, false, false>, dim3(grid), dim3(256), 0, st, true, p); break;
        case 1: launch_pdl(k_moe_up_rg<4, false, DraftTop3, false, false>, dim3(grid), dim3(256), 0, st, true, p); break;
        case 2: launch_pdl(k_moe_up_rg<2, true, DraftTop3, false, false>, dim3(grid), dim3(256), 0, st, true, p); break;
        default: launch_pdl(k_moe_up_rg<4, true, DraftTop3, false, false>, dim3(grid), dim3(256), 0, st, true, p); break;
      }
    }
  }
phase1_done:
  if (!(phases & 2)) return;
  const bool strip = (col0 != 0 || cols != kDim);
  static const bool down_rg32 = !getenv("DSGB10_DOWN_RG32") || atoi(getenv("DSGB10_DOWN_RG32")) != 0;
  static const bool down_2cta = !getenv("DSGB10_MOE_DOWN_2CTA") || atoi(getenv("DSGB10_MOE_DOWN_2CTA")) != 0;
  const bool sh4 = p.w.sh_w2_4 != nullptr;
  const bool down_r2 = w35_down_r2();
  // W41_MOE_COMPACT64_MINM: default 33 (M<=32 uses compact32_2cta); set 17 to test compact64_2cta on M=17..32
  static const int c64_minm = [] {
    const char* e = getenv("DSGB10_MOE_DOWN_COMPACT64_MINM");
    int v = e ? atoi(e) : (kWRows32 + 1);
    if (v <= kWRows32) fprintf(stderr, "moe: DSGB10_MOE_DOWN_COMPACT64_MINM=%d (compact64_2cta from M>=%d, 0-ULP)\n", v, v);
    return v;
  }();
  if (down_rg32 && M <= kWRows32 && M < c64_minm) {
    const bool use_r2 = down_2cta && down_r2;
    const int cta_cols = use_r2 ? 32 : 64;
    if (strip && (col0 < 0 || cols < cta_cols || (col0 % cta_cols) || (cols % cta_cols) || col0 + cols > kDim))
      die("moe_rows(strip): col0=%d cols=%d cta_cols=%d", col0, cols, cta_cols);
    Params pd = p;
    pd.tile_off = strip ? (col0 / 16) : 0;
    const int nblocks = strip ? (cols / cta_cols) : (kDim / cta_cols);
    static const bool w42_s1_pdl = std::getenv("DSGB10_W42_DOWN_STRIP1_PDL") && std::atoi(std::getenv("DSGB10_W42_DOWN_STRIP1_PDL")) != 0;
    const bool use_pdl = w42_s1_pdl || !strip || col0 == 0;
    if constexpr (!DraftTop3) {
      if (!strip && down_geom().wide == 1) {
        constexpr int kGrid = (kT2 + 7 - 1) / 7;
        constexpr size_t kSmem = (size_t)kWRows32 * (kTopK + 1) * (16 * 7 + 2) * sizeof(__nv_bfloat16);
        static bool attr_set[16] = {};
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        if (dev >= 0 && dev < 16 && !attr_set[dev]) {
          CUDA_CHECK(cudaFuncSetAttribute(k_moe_down_rg_compact32<false, false, 8, 7, 1, false>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem));
          CUDA_CHECK(cudaFuncSetAttribute(k_moe_down_rg_compact32<true, false, 8, 7, 1, false>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem));
          CUDA_CHECK(cudaFuncSetAttribute(k_moe_down_rg_compact32<true, false, 8, 7, 1, true>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem));
          attr_set[dev] = true;
        }
        auto fn = csd ? (cmp_dn ? k_moe_down_rg_compact32<true, false, 8, 7, 1, true>
                                : k_moe_down_rg_compact32<true, false, 8, 7, 1, false>)
                      : k_moe_down_rg_compact32<false, false, 8, 7, 1, false>;
        launch_pdl(fn, dim3(kGrid), dim3(256), kSmem, st, true, p);
        return;
      }
    }
    if (down_2cta) {
      if (use_r2) {
        if constexpr (!DraftTop3) {
          if (cmp_dn) {
            auto fn = sh4 ? k_moe_down_rg_compact32_2cta<true, false, true, true, 2>
                          : k_moe_down_rg_compact32_2cta<true, false, false, true, 2>;
            launch_pdl(fn, dim3(nblocks), dim3(256), 0, st, use_pdl, pd);
            return;
          }
        }
        auto fn = sh4 ? (csd ? k_moe_down_rg_compact32_2cta<true, DraftTop3, true, false, 2>
                             : k_moe_down_rg_compact32_2cta<false, DraftTop3, true, false, 2>)
                      : (csd ? k_moe_down_rg_compact32_2cta<true, DraftTop3, false, false, 2>
                             : k_moe_down_rg_compact32_2cta<false, DraftTop3, false, false, 2>);
        launch_pdl(fn, dim3(nblocks), dim3(256), 0, st, use_pdl, pd);
        return;
      }
      if constexpr (!DraftTop3) {
        if (cmp_dn) {
          auto fn = sh4 ? k_moe_down_rg_compact32_2cta<true, false, true, true, 4>
                        : k_moe_down_rg_compact32_2cta<true, false, false, true, 4>;
          launch_pdl(fn, dim3(nblocks), dim3(256), 0, st, use_pdl, pd);
          return;
        }
      }
      auto fn = sh4 ? (csd ? k_moe_down_rg_compact32_2cta<true, DraftTop3, true, false, 4>
                           : k_moe_down_rg_compact32_2cta<false, DraftTop3, true, false, 4>)
                    : (csd ? k_moe_down_rg_compact32_2cta<true, DraftTop3, false, false, 4>
                           : k_moe_down_rg_compact32_2cta<false, DraftTop3, false, false, 4>);
      launch_pdl(fn, dim3(nblocks), dim3(256), 0, st, use_pdl, pd);
    } else {
      if constexpr (!DraftTop3) {
        if (cmp_dn) {
          launch_pdl(k_moe_down_rg_compact32<true, false, 8, 4, 1, true>, dim3(nblocks), dim3(256), 0, st, use_pdl, pd);
          return;
        }
      }
      if (csd) launch_pdl(k_moe_down_rg_compact32<true, DraftTop3, 8, 4, 1, false>, dim3(nblocks), dim3(256), 0, st, use_pdl, pd);
      else launch_pdl(k_moe_down_rg_compact32<false, DraftTop3, 8, 4, 1, false>, dim3(nblocks), dim3(256), 0, st, use_pdl, pd);
    }
    return;
  }
  if (down_rg32 && down_2cta && down_r2 && M <= kWRows) {
    if (strip && (col0 < 0 || cols < 32 || (col0 & 31) || (cols & 31) || col0 + cols > kDim))
      die("moe_rows(strip compact64): col0=%d cols=%d", col0, cols);
    Params pd = p;
    pd.tile_off = strip ? (col0 / 16) : 0;
    const int nblocks = strip ? (cols / 32) : (kDim / 32);
    static const bool w42_s1_pdl = std::getenv("DSGB10_W42_DOWN_STRIP1_PDL") && std::atoi(std::getenv("DSGB10_W42_DOWN_STRIP1_PDL")) != 0;
    const bool use_pdl = w42_s1_pdl || !strip || col0 == 0;
    if constexpr (!DraftTop3) {
      if (cmp_dn) {
        auto fn = sh4 ? k_moe_down_rg_compact64_2cta<true, false, true, true>
                      : k_moe_down_rg_compact64_2cta<true, false, false, true>;
        launch_pdl(fn, dim3(nblocks), dim3(256), 0, st, use_pdl, pd);
        return;
      }
    }
    auto fn = sh4 ? (csd ? k_moe_down_rg_compact64_2cta<true, DraftTop3, true, false>
                         : k_moe_down_rg_compact64_2cta<false, DraftTop3, true, false>)
                  : (csd ? k_moe_down_rg_compact64_2cta<true, DraftTop3, false, false>
                         : k_moe_down_rg_compact64_2cta<false, DraftTop3, false, false>);
    launch_pdl(fn, dim3(nblocks), dim3(256), 0, st, use_pdl, pd);
    return;
  }
  static const bool use_1w = !getenv("DSGB10_MOE_RG_1W") || atoi(getenv("DSGB10_MOE_RG_1W")) != 0;
  if (strip && (!down_2cta || M > kWRows || col0 < 0 || cols < 64 || (col0 & 63) || (cols & 63) || col0 + cols > kDim))
    die("moe_rows(strip): unsupported M=%d col0=%d cols=%d down_2cta=%d", M, col0, cols, (int)down_2cta);
  if (!strip && use_1w && M <= 32) {
    if (csd) launch_pdl(k_moe_down_rg_1w<true, 32, DraftTop3>, dim3(kDim / 16 / 4), dim3(256), 0, st, true, p);
    else launch_pdl(k_moe_down_rg_1w<false, 32, DraftTop3>, dim3(kDim / 16 / 4), dim3(256), 0, st, true, p);
  } else if (!strip && use_1w && M <= 48) {
    if (csd) launch_pdl(k_moe_down_rg_1w<true, 48, DraftTop3>, dim3(kDim / 16 / 4), dim3(256), 0, st, true, p);
    else launch_pdl(k_moe_down_rg_1w<false, 48, DraftTop3>, dim3(kDim / 16 / 4), dim3(256), 0, st, true, p);
  } else if (down_2cta) {
    Params pd = p;
    pd.tile_off = strip ? (col0 / 16) : 0;
    const int nblocks = strip ? (cols / 64) : (kDim / 16 / 4);
    static const bool w42_s1_pdl = std::getenv("DSGB10_W42_DOWN_STRIP1_PDL") && std::atoi(std::getenv("DSGB10_W42_DOWN_STRIP1_PDL")) != 0;
    const bool use_pdl = w42_s1_pdl || !strip || col0 == 0;
    if constexpr (!DraftTop3) {
      if (cmp_dn) {
        auto fn = sh4 ? k_moe_down_rg_2cta<true, false, true, true>
                      : k_moe_down_rg_2cta<true, false, false, true>;
        launch_pdl(fn, dim3(nblocks), dim3(256), 0, st, use_pdl, pd);
        return;
      }
    }
    auto fn = sh4 ? (csd ? k_moe_down_rg_2cta<true, DraftTop3, true, false>
                         : k_moe_down_rg_2cta<false, DraftTop3, true, false>)
                  : (csd ? k_moe_down_rg_2cta<true, DraftTop3, false, false>
                         : k_moe_down_rg_2cta<false, DraftTop3, false, false>);
    launch_pdl(fn, dim3(nblocks), dim3(256), 0, st, use_pdl, pd);
  } else {
    if (csd) launch_pdl(k_moe_down_rg<true, DraftTop3>, dim3(kDim / 16 / 4), dim3(256), 0, st, true, p);
    else launch_pdl(k_moe_down_rg<false, DraftTop3>, dim3(kDim / 16 / 4), dim3(256), 0, st, true, p);
  }
}
}  // namespace

void moe_rows(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, const MoeWeights& w, void* ws,
              float* y, cudaStream_t st, int gq, bool top3, int phases, int col0, int cols) {
  if (M < 1 || M > kWRows) die("moe_rows: M=%d", M);
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, idx, wts, M, w, hq, hq + (size_t)(kWPicks + kWRows) * kInter, y};
  p.weight_ef = w35_weight_ef();
  p.fast_m8 = (uint8_t)w35_fast_m8();
  p.lpt_up = lpt_up_enabled() && (M >= 2);
  p.tetris_up = dsk::w38::moe_tetris_enabled() && (M >= 2);  // W38_3_MOE_ROWS_DISPATCH
  if ((p.lpt_up || p.tetris_up) && (phases & 1)) p.ctr = moe_rows_dyn_ctr();
  const bool raw = gq & 16;
  gq &= 15;
  if (gq != 2 && gq != 4) gq = M <= 2 * kMaxRows ? 2 : 4;
  if (raw && (w.c1.compact || w.c3.compact || w.c2.compact))
    die("moe_rows: raw scales (gq&16) unavailable with DSGB10_MOE_COMPACT_EXC=1");
  const bool csu = !raw && w.c1.code && w.c3.code, csd = !raw && w.c2.code;
  if ((!csu && (w.c1.compact || w.c3.compact)) || (!csd && w.c2.compact))
    die("moe_rows: compact exc scales require scale codes");
  if (w.c1.compact != w.c3.compact)
    die("moe_rows: mismatched c1.compact (%u) vs c3.compact (%u)", w.c1.compact, w.c3.compact);
  if (top3) moe_rows_impl<true>(p, M, gq, csu, csd, st, phases, col0, cols);
  else moe_rows_impl<false>(p, M, gq, csu, csd, st, phases, col0, cols);
}

bool g_fq_exact_moe = false;
bool g_think_exact_moe = false;

void moe_routed(const uint8_t* xq, const uint8_t* xs, int M, const float* logits, const float* bias, int E,
                float route_scale, const MoeWeights& w, void* ws, float* y, MoeCfg cfg, cudaStream_t st, int* idx_out,
                float* wts_out, const int* oea_sess, const int* oea_rows, int oea_row0, const int32_t* dsml_tokens,
                const int32_t* dsml_pos_in, const int32_t* dsml_slot_in, const int32_t* dsml_sess_in,
                const int32_t* dsml_state, int dsml_max_units) {
  if (M < 1 || M > kMaxRows || E < kTopK || E > 32 * kMaskWords) die("moe_routed: M=%d E=%d", M, E);
  if (!idx_out != !wts_out) die("moe_routed: idx_out and wts_out go together");
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, nullptr, nullptr, M, w, hq, hq + moe_hs_offset(M), y,
           logits, bias, E, route_scale, idx_out, wts_out};
  p.weight_ef = w35_weight_ef();
  p.fast_m8 = (uint8_t)w35_fast_m8();
  p.ctr = cfg.dyn ? reinterpret_cast<int*>(hq + kCtrOff) : nullptr;
  // night T3: DSGB10_OEA=K0,KP,MINROWS (e.g. 4,12,9) turns batch-aware re-routing on (lossy; off by default)
  static const int* oea = [] {
    static int v[3] = {0, 0, 1 << 30};
    if (const char* e = getenv("DSGB10_OEA")) {
      int k0 = 0, kp = 0, mr = 0;
      if (sscanf(e, "%d,%d,%d", &k0, &kp, &mr) == 3 && k0 >= 1 && k0 < kTopK && kp >= kTopK && kp <= 24 && mr >= 2) {
        v[0] = k0, v[1] = kp, v[2] = mr;
        fprintf(stderr, "moe: DSGB10_OEA re-routing on: keep top %d, prefer the batch's core among top %d, from %d rows\n", k0, kp, mr);
      } else {
        die("DSGB10_OEA=%s: K0,KP,MINROWS with 1 <= K0 < 6, 6 <= KP <= 16, MINROWS >= 2", e);
      }
    }
    return v;
  }();
  p.oea_k0 = oea[0], p.oea_kp = oea[1], p.oea_min = oea[2];
  p.oea_sess = oea_sess, p.oea_rows = oea_rows, p.oea_row0 = oea_row0;
  struct PruneCfg {
    float tau;
    int mink;
    float sing_tau;
    int sing_mink;
    int sing_row0;
  };
  static const PruneCfg prune = [] {
    PruneCfg r{0.f, kTopK, 0.f, kTopK, 0};
    if (const char* e = getenv("DSGB10_MOE_PRUNE")) {
      const int n = sscanf(e, "%f,%d,%f,%d,%d", &r.tau, &r.mink, &r.sing_tau, &r.sing_mink, &r.sing_row0);
      if (n >= 2 && r.tau >= 0.f && r.tau <= 1.f && r.mink >= 1 && r.mink <= kTopK) {
        if (r.sing_mink < 1) r.sing_mink = 1;
        if (r.sing_mink > kTopK) r.sing_mink = kTopK;
        fprintf(stderr, "moe: DSGB10_MOE_PRUNE on: tau=%.3f mink=%d sing_tau=%.3f sing_mink=%d sing_row0=%d\n",
                r.tau, r.mink, r.sing_tau, r.sing_mink, r.sing_row0);
      } else {
        die("DSGB10_MOE_PRUNE=%s: expected TAU,MINK[,SING_TAU,SING_MINK[,SING_ROW0]]", e);
      }
    }
    return r;
  }();
  static const bool dsml_exact = [] {
    const char* e = getenv("DSGB10_DSML_EXACT");
    return !e || atoi(e) != 0;
  }();
  static const bool think_exact = [] {
    const char* e = getenv("DSGB10_THINK_EXACT");
    int v = e ? atoi(e) : 1;
    return (v & 2) != 0;
  }();
  p.prune_tau = prune.tau, p.prune_mink = prune.mink;
  p.sing_tau = prune.sing_tau, p.sing_mink = prune.sing_mink, p.sing_row0 = prune.sing_row0;
  static const float fq_alpha = getenv("DSGB10_FQ_RENORM") ? (float)atof(getenv("DSGB10_FQ_RENORM")) : 1.f;
  static const int fq_k0r = getenv("DSGB10_FQ_ROW0_K0") ? std::min(std::max(atoi(getenv("DSGB10_FQ_ROW0_K0")), 0), kTopK - 1) : 0;
  static const bool fq_sr0 = getenv("DSGB10_FQ_SESS_ROW0") && atoi(getenv("DSGB10_FQ_SESS_ROW0"));
  static const int fq_k0t = getenv("DSGB10_FQ_THINK_K0") ? std::min(std::max(atoi(getenv("DSGB10_FQ_THINK_K0")), 0), kTopK - 1) : 0;
  p.fq_alpha = fq_alpha, p.fq_row0_k0 = fq_k0r, p.fq_sess_row0 = fq_sr0, p.fq_think_k0 = fq_k0t;
  static const std::pair<int, float> fq_adapt = [] {
    int k = 0;
    float t = 2.f;
    if (const char* e = getenv("DSGB10_FQ_OEA_ADAPT")) sscanf(e, "%d,%f", &k, &t);
    if (k > 0) fprintf(stderr, "moe: DSGB10_FQ_OEA_ADAPT: ranks up to %d join the core at %g of the top weight\n", k, t);
    return std::make_pair(k < 0 ? 0 : k > kTopK ? kTopK : k, t);
  }();
  p.fq_adapt_k = fq_adapt.first, p.fq_adapt_th = fq_adapt.second;
  if (g_fq_exact_moe) {  // fq: a layer routed exactly (DSGB10_FQ_EXACT_LAYERS, model.cu)
    p.oea_k0 = 0, p.oea_min = 1 << 30;
    p.prune_tau = 0.f, p.prune_mink = kTopK, p.sing_tau = 0.f, p.sing_mink = kTopK;
  }
  if ((dsml_exact || think_exact) && dsml_tokens && dsml_state) {
    p.dsml_tokens = dsml_tokens;
    p.dsml_pos_in = dsml_pos_in;
    p.dsml_slot_in = dsml_slot_in;
    p.dsml_sess_in = dsml_sess_in;
    p.dsml_state = dsml_state;
    p.dsml_max_units = dsml_max_units;
    p.dsml_guard = dsml_exact;
    p.think_guard = think_exact;
    static const int dmk = [] {
      const char* e = getenv("DSGB10_DSML_PRUNE_MINK");
      int v = e ? atoi(e) : kTopK;
      return v < 1 ? 1 : v > kTopK ? kTopK : v;
    }();
    static const int tmk = [] {
      const char* e = getenv("DSGB10_THINK_MINK");
      int v = e ? atoi(e) : 3;
      return v < 1 ? 1 : v > kTopK ? kTopK : v;
    }();
    p.dsml_mink = dmk;
    p.think_mink = g_think_exact_moe ? kTopK : tmk;
    static const bool think_r0_ex = [] {
      const bool v = getenv("DSGB10_THINK_ROW0_EXACT") && atoi(getenv("DSGB10_THINK_ROW0_EXACT")) != 0;
      if (v) fprintf(stderr, "moe: DSGB10_THINK_ROW0_EXACT=1 (every session row0 stays 6/6 exact inside <think>)\n");
      return v;
    }();
    static const float think_stau = [] {
      const char* e = getenv("DSGB10_THINK_SING_TAU");
      const float v = (e && *e) ? (float)atof(e) : -1.f;
      if (v >= 0.f) fprintf(stderr, "moe: DSGB10_THINK_SING_TAU=%.3f (<think>-only singleton prune tau)\n", v);
      return v;
    }();
    static const float think_ren = [] {
      const char* e = getenv("DSGB10_THINK_RENORM");
      const float v = (e && *e) ? (float)atof(e) : -1.f;
      if (v >= 0.f) fprintf(stderr, "moe: DSGB10_THINK_RENORM=%.3f (<think>-only renorm alpha)\n", v);
      return v;
    }();
    p.think_row0_exact = think_r0_ex;
    p.think_sing_tau = think_stau;
    p.think_alpha = think_ren;
  }
  static const bool use_compact = !getenv("DSGB10_MOE_COMPACT") || atoi(getenv("DSGB10_MOE_COMPACT")) != 0;
  static const bool route_r16 = !getenv("DSGB10_MOE_ROUTE_R16") || atoi(getenv("DSGB10_MOE_ROUTE_R16")) != 0;
  static const int split_route = [] {
    const char* e = getenv("DSGB10_MOE_SPLIT_ROUTE");
    const int v = e ? atoi(e) : 0;
    if (v > 0)
      fprintf(stderr, "moe: DSGB10_MOE_SPLIT_ROUTE=%d (1-CTA k_moe_route_r8 + FusedRouter=false STACK=0 k_moe_up for R=2..8)\n", v);
    return v;
  }();
  static const bool up_r16_sh_early = [] {
    const char* e = getenv("DSGB10_MOE_UP_R16_SH_EARLY");
    const bool v = !e || atoi(e) != 0;
    if (v) fprintf(stderr, "moe: DSGB10_MOE_UP_R16_SH_EARLY=1 (early PDL on k_moe_route_r16 + hoisted 18 shared-expert tasks in k_moe_up_r16, 0-ULP)\n");
    return v;
  }();
  const bool lpt_on = lpt_up_enabled() && M >= 2;
  if (use_compact && route_r16 && M > kLowRows && M <= kMaxRows && idx_out && wts_out && cfg.phases == 1) {
    if (up_r16_sh_early) launch_pdl(k_moe_route_r16<true>, dim3(1), dim3(512), 0, st, cfg.pdl, p);
    else launch_pdl(k_moe_route_r16<false>, dim3(1), dim3(512), 0, st, cfg.pdl, p);
    Params pd = p;
    pd.logits = nullptr; pd.idx = idx_out; pd.wts = wts_out;
    pd.sh_early = up_r16_sh_early;
    pd.lpt_up = lpt_on;
    MoeCfg c_up = cfg; c_up.phases = 1;
    run_moe(pd, c_up, st);
    return;
  }
  if (use_compact && M <= kMaxRows && idx_out && wts_out && cfg.phases == 3) {
    if (route_r16 && M > kLowRows) {
      const int ra_mode = moe_redasync_mode();
      if (ra_mode > 0 && cfg.col0 == 0 && cfg.cols == kDim && !cfg.compact3 && cfg.down == 4 && cfg.up16 == 4 &&
          p.w.sh_w1_4 && p.w.sh_w2_4 && p.w.c1.code && p.w.c2.code && p.w.sh_c2.code) {
        Params pr = p;
        pr.ctr = reinterpret_cast<int*>(pr.hq + kCtrOff);
        if (up_r16_sh_early) launch_pdl(k_moe_route_r16<true, true>, dim3(1), dim3(512), 0, st, cfg.pdl, pr);
        else launch_pdl(k_moe_route_r16<false, true>, dim3(1), dim3(512), 0, st, cfg.pdl, pr);
        Params pd = pr;
        pd.logits = nullptr; pd.idx = idx_out; pd.wts = wts_out;
        pd.sh_early = up_r16_sh_early;
        pd.lpt_up = lpt_on;
        const bool cmp_up = p.w.c1.compact != 0;
        const bool cmp_dn = p.w.c2.compact != 0;
        const int max_tasks = kJB * (1 + kTopK * pd.M);
        const int req_g = moe_redasync_upgrid();
        if (ra_mode == 2) {
          auto launch_u2 = [&](auto fn) {
            const int max_r = resident_ctas(fn, 256, 0);
            int g = req_g > 0 ? req_g : 48;
            if (g > max_r) g = max_r;
            if (g > max_tasks) g = max_tasks;
            launch_pdl(fn, dim3(g), dim3(256), 0, st, cfg.pdl, pd);
          };
          if (up_r16_sh_early) {
            if (cmp_up) launch_u2(k_moe_up_r16_2cta<true, 1, true, true, true, true, true>);
            else launch_u2(k_moe_up_r16_2cta<true, 1, true, true, false, true, true>);
          } else {
            if (cmp_up) launch_u2(k_moe_up_r16_2cta<true, 1, true, false, true, true, true>);
            else launch_u2(k_moe_up_r16_2cta<true, 1, true, false, false, true, true>);
          }
        } else {
          auto launch_u1 = [&](auto fn) {
            const int max_r = resident_ctas(fn, 256, 0);
            int g = req_g > 0 ? req_g : max_r;
            if (g > max_r) g = max_r;
            if (g > max_tasks) g = max_tasks;
            launch_pdl(fn, dim3(g), dim3(256), 0, st, cfg.pdl, pd);
          };
          if (up_r16_sh_early) {
            if (cmp_up) launch_u1(k_moe_up_r16<2, 4, 2, true, false, 1, true, true, true, true>);
            else launch_u1(k_moe_up_r16<2, 4, 2, true, false, 1, true, false, true, true>);
          } else {
            if (cmp_up) launch_u1(k_moe_up_r16<2, 4, 2, true, false, 1, false, true, true, true>);
            else launch_u1(k_moe_up_r16<2, 4, 2, true, false, 1, false, false, true, true>);
          }
        }
        pd.tile_off = 0;
        if (pdl_post_k()) {
          if (cmp_dn) launch_pdl(k_moe_down_r16_redasync_2cta<true, true>, dim3(kDim / 64), dim3(256), 0, st, true, pd);
          else launch_pdl(k_moe_down_r16_redasync_2cta<false, true>, dim3(kDim / 64), dim3(256), 0, st, true, pd);
        } else {
          if (cmp_dn) launch_pdl(k_moe_down_r16_redasync_2cta<true, false>, dim3(kDim / 64), dim3(256), 0, st, true, pd);
          else launch_pdl(k_moe_down_r16_redasync_2cta<false, false>, dim3(kDim / 64), dim3(256), 0, st, true, pd);
        }
        return;
      }
      if (up_r16_sh_early) launch_pdl(k_moe_route_r16<true>, dim3(1), dim3(512), 0, st, cfg.pdl, p);
      else launch_pdl(k_moe_route_r16<false>, dim3(1), dim3(512), 0, st, cfg.pdl, p);
      Params pd = p;
      pd.logits = nullptr; pd.idx = idx_out; pd.wts = wts_out;
      pd.sh_early = up_r16_sh_early;
      pd.lpt_up = lpt_on;
      if (try_launch_fused_lpt(pd, cfg, st)) return;
      MoeCfg c_up = cfg; c_up.phases = 1;
      run_moe(pd, c_up, st);
      pd.sh_early = false;
      MoeCfg c_dn = cfg; c_dn.phases = 2; c_dn.compact = true;
      run_moe(pd, c_dn, st);
      return;
    }
    const bool try_fused_r8 = (M >= 2 && M <= kLowRows && can_launch_fused_lpt(p, cfg));
    if ((split_route > 0 || try_fused_r8) && M >= 2 && M <= kLowRows) {
      const bool up_sh_early = moe_up_sh_early();
      const bool need_oea = (p.oea_k0 > 0 && p.M >= p.oea_min);
      if (up_sh_early) {
        if (need_oea) launch_pdl(k_moe_route_r8<true, true>, dim3(1), dim3(256), 0, st, cfg.pdl, p);
        else launch_pdl(k_moe_route_r8<false, true>, dim3(1), dim3(256), 0, st, cfg.pdl, p);
      } else {
        if (need_oea) launch_pdl(k_moe_route_r8<true, false>, dim3(1), dim3(256), 0, st, cfg.pdl, p);
        else launch_pdl(k_moe_route_r8<false, false>, dim3(1), dim3(256), 0, st, cfg.pdl, p);
      }
      Params pd = p;
      pd.logits = nullptr; pd.idx = idx_out; pd.wts = wts_out;
      pd.sh_early = up_sh_early;
      pd.lpt_up = lpt_on;
      if (try_fused_r8 && try_launch_fused_lpt(pd, cfg, st)) return;
      MoeCfg c_up = cfg; c_up.phases = 1;
      run_moe(pd, c_up, st);
      pd.sh_early = false;
      MoeCfg c_dn = cfg; c_dn.phases = 2; c_dn.compact = true;
      run_moe(pd, c_dn, st);
      return;
    }
    Params p_up = p;
    p_up.lpt_up = lpt_on;
    MoeCfg c_up = cfg; c_up.phases = 1;
    run_moe(p_up, c_up, st);
    Params pd = p;
    pd.logits = nullptr; pd.idx = idx_out; pd.wts = wts_out;
    pd.lpt_up = lpt_on;
    MoeCfg c_dn = cfg; c_dn.phases = 2; c_dn.compact = true;
    run_moe(pd, c_dn, st);
    return;
  }
  run_moe(p, cfg, st);
}

// WAVE35B_MOE_C8_FASTM8: public flag accessors (declared in kernels/dsk_w35.h)
void w35_set_flags(int down_r2, int weight_ef, int fast_m8) {
  g_w35_flags.inited = true;
  g_w35_flags.down_r2 = (down_r2 != 0);
  g_w35_flags.weight_ef = (weight_ef != 0);
  g_w35_flags.fast_m8 = fast_m8 & 3;
}
void w35_reset_flags_from_env() {
  g_w35_flags.inited = false;
  w35_ensure_init_impl();
}
bool w35_down_r2() {
  w35_ensure_init_impl();
  return g_w35_flags.down_r2;
}
bool w35_weight_ef() {
  w35_ensure_init_impl();
  return g_w35_flags.weight_ef;
}
int w35_fast_m8() {
  w35_ensure_init_impl();
  return g_w35_flags.fast_m8;
}


// =============================================================================================
// WAVE36B_MOE_REDASYNC_R64: Strip-Aware RedAsync Up->Down Overlap Public API (dsk_w36b_ra.h)
// =============================================================================================
void w36b_set_redasync_strip(int mode, int up_grid) {
  w36b_ensure_flags();
  g_w36b_ra_flags.strip_on = (mode != 0);
  if (up_grid >= 0) g_w36b_ra_flags.up_grid = up_grid;
}

void w36b_reset_redasync_strip_from_env() {
  g_w36b_ra_flags.inited = false;
  w36b_ensure_flags();
}

bool w36b_redasync_strip() {
  w36b_ensure_flags();
  return g_w36b_ra_flags.strip_on;
}

int w36b_redasync_upgrid() {
  w36b_ensure_flags();
  return g_w36b_ra_flags.up_grid;
}

bool moe_rows_redasync_eligible(int M, const MoeWeights& w, int gq) {
  if (M < 1 || M > kWRows) return false;
  const bool raw = (gq & 16) != 0;
  if (raw && (w.c1.compact || w.c3.compact || w.c2.compact)) return false;
  if (w.c1.compact != w.c3.compact) return false;
  static const bool down_2cta = !getenv("DSGB10_MOE_DOWN_2CTA") || atoi(getenv("DSGB10_MOE_DOWN_2CTA")) != 0;
  static const bool down_rg32 = !getenv("DSGB10_DOWN_RG32") || atoi(getenv("DSGB10_DOWN_RG32")) != 0;
  return down_2cta && down_rg32;
}

bool moe_routed_redasync_eligible(int M, const MoeWeights& w, const MoeCfg& cfg) {
  if (M <= kLowRows || M > kMaxRows) return false;
  if (cfg.up16 != 4 || cfg.down16 != 2 || cfg.compact3) return false;
  if (w.c1.compact != w.c3.compact) return false;
  static const bool down_2cta = !getenv("DSGB10_MOE_DOWN_2CTA") || atoi(getenv("DSGB10_MOE_DOWN_2CTA")) != 0;
  return down_2cta;
}

namespace {

template <bool DraftTop3>
void launch_down_rg_ra_strip(const Params& p, int M, bool csd, cudaStream_t st_dn, int col0, int cols) {
  const bool sh4 = p.w.sh_w2_4 != nullptr;
  const bool cmp_dn = csd && p.w.c2.compact;
  const bool down_r2 = w35_down_r2();
  const int r_val = (M <= kWRows32 && !down_r2) ? 4 : 2;
  const int cta_cols = 16 * r_val;
  if (col0 < 0 || cols < cta_cols || (col0 % cta_cols) || (cols % cta_cols) || col0 + cols > kDim)
    die("moe_rows_strip_redasync: col0=%d cols=%d cta_cols=%d", col0, cols, cta_cols);
  const int n_tiles = cols / cta_cols;
  Params pd = p;
  pd.tile_off = col0 / 16;
  pd.up_done = w36b_ra_done_ptr();
  pd.ra_exit = w36b_ra_exit_ptr();
  pd.ra_ntiles = n_tiles;
  auto launch_ra = [&](auto fn) {
    const int res_dn = resident_ctas(fn, 256, 0);
    const int max_dn = std::max(1, res_dn / 2);
    const int grid = std::min(n_tiles, max_dn);
    launch_pdl(fn, dim3(grid), dim3(256), 0, st_dn, false, pd);
  };
  if (M <= kWRows32) {
    if (r_val == 2) {
      if constexpr (!DraftTop3) {
        if (cmp_dn) {
          if (sh4) launch_ra(k_moe_down_rg_compact32_ra_2cta<true, false, true, true, 2>);
          else launch_ra(k_moe_down_rg_compact32_ra_2cta<true, false, false, true, 2>);
          return;
        }
      }
      if (sh4) {
        if (csd) launch_ra(k_moe_down_rg_compact32_ra_2cta<true, DraftTop3, true, false, 2>);
        else launch_ra(k_moe_down_rg_compact32_ra_2cta<false, DraftTop3, true, false, 2>);
      } else {
        if (csd) launch_ra(k_moe_down_rg_compact32_ra_2cta<true, DraftTop3, false, false, 2>);
        else launch_ra(k_moe_down_rg_compact32_ra_2cta<false, DraftTop3, false, false, 2>);
      }
    } else {
      if constexpr (!DraftTop3) {
        if (cmp_dn) {
          if (sh4) launch_ra(k_moe_down_rg_compact32_ra_2cta<true, false, true, true, 4>);
          else launch_ra(k_moe_down_rg_compact32_ra_2cta<true, false, false, true, 4>);
          return;
        }
      }
      if (sh4) {
        if (csd) launch_ra(k_moe_down_rg_compact32_ra_2cta<true, DraftTop3, true, false, 4>);
        else launch_ra(k_moe_down_rg_compact32_ra_2cta<false, DraftTop3, true, false, 4>);
      } else {
        if (csd) launch_ra(k_moe_down_rg_compact32_ra_2cta<true, DraftTop3, false, false, 4>);
        else launch_ra(k_moe_down_rg_compact32_ra_2cta<false, DraftTop3, false, false, 4>);
      }
    }
    return;
  }
  if constexpr (!DraftTop3) {
    if (cmp_dn) {
      if (sh4) launch_ra(k_moe_down_rg_compact64_ra_2cta<true, false, true, true>);
      else launch_ra(k_moe_down_rg_compact64_ra_2cta<true, false, false, true>);
      return;
    }
  }
  if (sh4) {
    if (csd) launch_ra(k_moe_down_rg_compact64_ra_2cta<true, DraftTop3, true, false>);
    else launch_ra(k_moe_down_rg_compact64_ra_2cta<false, DraftTop3, true, false>);
  } else {
    if (csd) launch_ra(k_moe_down_rg_compact64_ra_2cta<true, DraftTop3, false, false>);
    else launch_ra(k_moe_down_rg_compact64_ra_2cta<false, DraftTop3, false, false>);
  }
}

void launch_down_r16_ra_strip(const Params& p, cudaStream_t st_dn, int col0, int cols) {
  const bool cs = p.w.c2.code != nullptr;
  if (!cs && p.w.c2.compact) die("moe_routed_strip_redasync: compact exc requires scale codes");
  const bool sh4 = p.w.sh_w2_4 != nullptr;
  const bool cmp_dn = cs && (p.w.c2.compact != 0);
  const bool down_r2 = w35_down_r2();
  const int r_val = down_r2 ? 2 : 4;
  const int cta_cols = 16 * r_val;
  if (col0 < 0 || cols < cta_cols || (col0 % cta_cols) || (cols % cta_cols) || col0 + cols > kDim)
    die("launch_down_r16_ra_strip: col0=%d cols=%d cta_cols=%d", col0, cols, cta_cols);
  const int n_tiles = cols / cta_cols;
  Params pd = p;
  pd.ctr = nullptr;
  pd.tile_off = col0 / 16;
  pd.up_done = w36b_ra_done_ptr();
  pd.ra_exit = w36b_ra_exit_ptr();
  pd.ra_ntiles = n_tiles;
  auto launch_ra = [&](auto fn) {
    const int res_dn = resident_ctas(fn, 256, 0);
    const int max_dn = std::max(1, res_dn / 2);
    const int grid = std::min(n_tiles, max_dn);
    launch_pdl(fn, dim3(grid), dim3(256), 0, st_dn, false, pd);
  };
  if (r_val == 2) {
    if (cmp_dn) {
      if (sh4) launch_ra(k_moe_down_r16_strip_ra_2cta<2, true, true, true>);
      else launch_ra(k_moe_down_r16_strip_ra_2cta<2, true, false, true>);
    } else if (sh4) {
      if (cs) launch_ra(k_moe_down_r16_strip_ra_2cta<2, true, true, false>);
      else launch_ra(k_moe_down_r16_strip_ra_2cta<2, false, true, false>);
    } else {
      if (cs) launch_ra(k_moe_down_r16_strip_ra_2cta<2, true, false, false>);
      else launch_ra(k_moe_down_r16_strip_ra_2cta<2, false, false, false>);
    }
  } else {
    if (cmp_dn) {
      if (sh4) launch_ra(k_moe_down_r16_strip_ra_2cta<4, true, true, true>);
      else launch_ra(k_moe_down_r16_strip_ra_2cta<4, true, false, true>);
    } else if (sh4) {
      if (cs) launch_ra(k_moe_down_r16_strip_ra_2cta<4, true, true, false>);
      else launch_ra(k_moe_down_r16_strip_ra_2cta<4, false, true, false>);
    } else {
      if (cs) launch_ra(k_moe_down_r16_strip_ra_2cta<4, true, false, false>);
      else launch_ra(k_moe_down_r16_strip_ra_2cta<4, false, false, false>);
    }
  }
}

}  // namespace

void moe_rows_strip_redasync(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts,
                             const MoeWeights& w, void* ws, float* y, cudaStream_t st_up, cudaStream_t st_dn,
                             int gq, bool top3, int col0, int cols) {
  if (M < 1 || M > kWRows) die("moe_rows_strip_redasync: M=%d", M);
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, idx, wts, M, w, hq, hq + (size_t)(kWPicks + kWRows) * kInter, y};
  p.weight_ef = w35_weight_ef();
  p.fast_m8 = (uint8_t)w35_fast_m8();
  p.lpt_up = lpt_up_enabled() && (M >= 2);
  const bool raw = (gq & 16) != 0;
  gq &= 15;
  if (gq != 2 && gq != 4) gq = M <= 2 * kMaxRows ? 2 : 4;
  if (raw && (w.c1.compact || w.c3.compact || w.c2.compact))
    die("moe_rows_strip_redasync: raw scales unavailable with compact exc");
  const bool csu = !raw && w.c1.code && w.c3.code, csd = !raw && w.c2.code;
  if ((!csu && (w.c1.compact || w.c3.compact)) || (!csd && w.c2.compact))
    die("moe_rows_strip_redasync: compact exc requires scale codes");
  if (w.c1.compact != w.c3.compact)
    die("moe_rows_strip_redasync: mismatched c1.compact (%u) vs c3.compact (%u)", w.c1.compact, w.c3.compact);
  Params p_up = p;
  if (p_up.lpt_up) p_up.ctr = moe_rows_dyn_ctr();
  p_up.up_done = w36b_ra_done_ptr();
  const int req_ug = w36b_redasync_upgrid();
  const int up_grid = req_ug > 0 ? req_ug : moe_sm_count();
  if (top3) {
    moe_rows_impl<true>(p_up, M, gq, csu, csd, st_up, 1, 0, kDim, up_grid);
    launch_down_rg_ra_strip<true>(p, M, csd, st_dn, col0, cols);
  } else {
    moe_rows_impl<false>(p_up, M, gq, csu, csd, st_up, 1, 0, kDim, up_grid);
    launch_down_rg_ra_strip<false>(p, M, csd, st_dn, col0, cols);
  }
}

void moe_strip_redasync(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts,
                        const MoeWeights& w, void* ws, float* y, MoeCfg cfg,
                        cudaStream_t st_up, cudaStream_t st_dn, int col0, int cols) {
  if (M <= kLowRows || M > kMaxRows) die("moe_strip_redasync: M=%d (expected 9..16)", M);
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, idx, wts, M, w, hq, hq + moe_hs_offset(M), y};
  p.weight_ef = w35_weight_ef();
  p.fast_m8 = (uint8_t)w35_fast_m8();
  p.lpt_up = lpt_up_enabled() && cfg.compact && !cfg.compact3 && M >= 2;
  Params p_up = p;
  p_up.ctr = cfg.dyn ? reinterpret_cast<int*>(hq + kCtrOff) : nullptr;
  p_up.up_done = w36b_ra_done_ptr();
  MoeCfg c_up = cfg;
  c_up.phases = 1;
  const int req_ug = w36b_redasync_upgrid();
  c_up.up_grid = req_ug > 0 ? req_ug : moe_sm_count();
  run_moe(p_up, c_up, st_up);
  launch_down_r16_ra_strip(p, st_dn, col0, cols);
}

void moe_routed_strip_redasync(const uint8_t* xq, const uint8_t* xs, int M, const float* logits, const float* bias,
                               int E, float route_scale, const MoeWeights& w, void* ws, float* y, MoeCfg cfg,
                               cudaStream_t st_up, cudaStream_t st_dn, cudaEvent_t ev_route,
                               int col0, int cols,
                               int* idx_out, float* wts_out,
                               const int* oea_sess, const int* oea_rows, int oea_row0,
                               const int32_t* dsml_tokens, const int32_t* dsml_pos_in,
                               const int32_t* dsml_slot_in, const int32_t* dsml_sess_in,
                               const int32_t* dsml_state, int dsml_max_units) {
  if (M <= kLowRows || M > kMaxRows || E < kTopK || E > 32 * kMaskWords)
    die("moe_routed_strip_redasync: M=%d E=%d", M, E);
  if (!idx_out || !wts_out) die("moe_routed_strip_redasync: requires idx_out and wts_out");
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, nullptr, nullptr, M, w, hq, hq + moe_hs_offset(M), y,
           logits, bias, E, route_scale, idx_out, wts_out};
  p.weight_ef = w35_weight_ef();
  p.fast_m8 = (uint8_t)w35_fast_m8();
  p.ctr = cfg.dyn ? reinterpret_cast<int*>(hq + kCtrOff) : nullptr;
  static const int* oea = [] {
    static int v[3] = {0, 0, 1 << 30};
    if (const char* e = getenv("DSGB10_OEA")) {
      int k0 = 0, kp = 0, mr = 0;
      if (sscanf(e, "%d,%d,%d", &k0, &kp, &mr) == 3 && k0 >= 1 && k0 < kTopK && kp >= kTopK && kp <= 24 && mr >= 2)
        v[0] = k0, v[1] = kp, v[2] = mr;
    }
    return v;
  }();
  p.oea_k0 = oea[0], p.oea_kp = oea[1], p.oea_min = oea[2];
  p.oea_sess = oea_sess, p.oea_rows = oea_rows, p.oea_row0 = oea_row0;
  struct PruneCfg { float tau; int mink; float sing_tau; int sing_mink; int sing_row0; };
  static const PruneCfg prune = [] {
    PruneCfg r{0.f, kTopK, 0.f, kTopK, 0};
    if (const char* e = getenv("DSGB10_MOE_PRUNE")) {
      const int n = sscanf(e, "%f,%d,%f,%d,%d", &r.tau, &r.mink, &r.sing_tau, &r.sing_mink, &r.sing_row0);
      if (n >= 2 && r.tau >= 0.f && r.tau <= 1.f && r.mink >= 1 && r.mink <= kTopK) {
        if (r.sing_mink < 1) r.sing_mink = 1;
        if (r.sing_mink > kTopK) r.sing_mink = kTopK;
      }
    }
    return r;
  }();
  static const bool dsml_exact = !getenv("DSGB10_DSML_EXACT") || atoi(getenv("DSGB10_DSML_EXACT")) != 0;
  static const bool think_exact = ((getenv("DSGB10_THINK_EXACT") ? atoi(getenv("DSGB10_THINK_EXACT")) : 1) & 2) != 0;
  p.prune_tau = prune.tau, p.prune_mink = prune.mink;
  p.sing_tau = prune.sing_tau, p.sing_mink = prune.sing_mink, p.sing_row0 = prune.sing_row0;
  static const float fq_alpha = getenv("DSGB10_FQ_RENORM") ? (float)atof(getenv("DSGB10_FQ_RENORM")) : 1.f;
  static const int fq_k0r = getenv("DSGB10_FQ_ROW0_K0") ? std::min(std::max(atoi(getenv("DSGB10_FQ_ROW0_K0")), 0), kTopK - 1) : 0;
  static const bool fq_sr0 = getenv("DSGB10_FQ_SESS_ROW0") && atoi(getenv("DSGB10_FQ_SESS_ROW0"));
  static const int fq_k0t = getenv("DSGB10_FQ_THINK_K0") ? std::min(std::max(atoi(getenv("DSGB10_FQ_THINK_K0")), 0), kTopK - 1) : 0;
  p.fq_alpha = fq_alpha, p.fq_row0_k0 = fq_k0r, p.fq_sess_row0 = fq_sr0, p.fq_think_k0 = fq_k0t;
  static const std::pair<int, float> fq_adapt = [] {
    int k = 0; float t = 2.f;
    if (const char* e = getenv("DSGB10_FQ_OEA_ADAPT")) sscanf(e, "%d,%f", &k, &t);
    return std::make_pair(k < 0 ? 0 : k > kTopK ? kTopK : k, t);
  }();
  p.fq_adapt_k = fq_adapt.first, p.fq_adapt_th = fq_adapt.second;
  if (g_fq_exact_moe) {
    p.oea_k0 = 0, p.oea_min = 1 << 30;
    p.prune_tau = 0.f, p.prune_mink = kTopK, p.sing_tau = 0.f, p.sing_mink = kTopK;
  }
  if ((dsml_exact || think_exact) && dsml_tokens && dsml_state) {
    p.dsml_tokens = dsml_tokens; p.dsml_pos_in = dsml_pos_in; p.dsml_slot_in = dsml_slot_in;
    p.dsml_sess_in = dsml_sess_in; p.dsml_state = dsml_state; p.dsml_max_units = dsml_max_units;
    p.dsml_guard = dsml_exact; p.think_guard = think_exact;
    static const int dmk = [] {
      const char* e = getenv("DSGB10_DSML_PRUNE_MINK");
      int v = e ? atoi(e) : kTopK;
      return v < 1 ? 1 : v > kTopK ? kTopK : v;
    }();
    static const int tmk = [] {
      const char* e = getenv("DSGB10_THINK_MINK");
      int v = e ? atoi(e) : 3;
      return v < 1 ? 1 : v > kTopK ? kTopK : v;
    }();
    p.dsml_mink = dmk;
    p.think_mink = g_think_exact_moe ? kTopK : tmk;
    static const bool think_r0_ex = getenv("DSGB10_THINK_ROW0_EXACT") && atoi(getenv("DSGB10_THINK_ROW0_EXACT")) != 0;
    static const float think_stau = (getenv("DSGB10_THINK_SING_TAU") && *getenv("DSGB10_THINK_SING_TAU")) ? (float)atof(getenv("DSGB10_THINK_SING_TAU")) : -1.f;
    static const float think_ren = (getenv("DSGB10_THINK_RENORM") && *getenv("DSGB10_THINK_RENORM")) ? (float)atof(getenv("DSGB10_THINK_RENORM")) : -1.f;
    p.think_row0_exact = think_r0_ex; p.think_sing_tau = think_stau; p.think_alpha = think_ren;
  }
  static const bool up_r16_sh_early = !getenv("DSGB10_MOE_UP_R16_SH_EARLY") || atoi(getenv("DSGB10_MOE_UP_R16_SH_EARLY")) != 0;
  // Route on st_up, record ev_route so st_dn sees idx_out/wts_out, then launch Up (st_up) || Down Strip-0 (st_dn).
  launch_pdl(k_moe_route_r16<false>, dim3(1), dim3(512), 0, st_up, cfg.pdl, p);
  CUDA_CHECK(cudaEventRecord(ev_route, st_up));
  CUDA_CHECK(cudaStreamWaitEvent(st_dn, ev_route, 0));
  const bool lpt_on = lpt_up_enabled() && M >= 2;
  Params pd = p;
  pd.logits = nullptr; pd.idx = idx_out; pd.wts = wts_out;
  pd.sh_early = up_r16_sh_early;
  pd.lpt_up = lpt_on;
  pd.up_done = w36b_ra_done_ptr();
  MoeCfg c_up = cfg;
  c_up.phases = 1;
  const int req_ug = w36b_redasync_upgrid();
  c_up.up_grid = req_ug > 0 ? req_ug : moe_sm_count();
  run_moe(pd, c_up, st_up);
  launch_down_r16_ra_strip(pd, st_dn, col0, cols);
}

}  // namespace dsk
