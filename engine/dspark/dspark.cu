// DSpark draft module: kernels and host side (dspark.h, README.md).
#include <cstdio>
#include <cstdlib>
#include "dspark/dspark.h"

#include <string>
#include <type_traits>

#include "attn/attn_common.cuh"
#include "attn/launch.h"
#include "common/check.h"
#include "dspark/w38_5_c1_drafter.hpp"
#include "weights/loader.h"

namespace dspark {
namespace {

using attn::bf2f;
using attn::f2bf;
using attn::launch;
using attn::pdl_trigger;
using attn::pdl_wait;

constexpr float kEps = 1e-20f;       // rms_norm_eps
constexpr float kRouteScale = 1.5f;  // route_scale
constexpr int kHcChunks = 40;        // hc_chunks(0, 20480): each rank's 10, gathered in rank order
constexpr int kChunkBytes = 10 * kDraft * 25 * 4;
constexpr int kSplits = 3;           // sparse_attn CTAs per row: the window's 3 blocks of 64 keys
constexpr int kMarkovCtas = kVocabRank / 64;  // 505 CTAs x 8 warps x 8 rows
constexpr int kStreamBytes = kDraft * kHc * kDim * 2;
constexpr int kTopKPad = dsk::kTopK;  // dsk::moe's picks per row

// blk7: the block rows of draft() (g_nd1) and of the batch passes (g_ndb) in device memory, set once by the
// first Draft (nd_init) and read by the kernels below
__device__ int g_nd1 = kDraftModel, g_ndb = kDraftModel, g_k7_protect = 0;
__global__ void nd_set_kernel(int a, int b, int k7p = 0) { g_nd1 = a, g_ndb = b, g_k7_protect = k7p; }
__global__ void nd_get_kernel(int* o) { o[0] = g_nd1, o[1] = g_ndb; }
__global__ void nd_set1_kernel(int a) { g_nd1 = a; }  // DSGB10_DRAFT_DYN: first in each body of the step's draft switch
__global__ void nd_setb_kernel(int b) { g_ndb = b; }  // Wave 12 DSGB10_DRAFT_WIDE_ND: per-S batch draft rows
int nd_env(const char* name, int lo = kDraftModel) {
  const char* e = getenv(name);
  if (!e || !*e) return kDraftModel;
  const int v = atoi(e);
  if (v < lo || v > kDraft) die("%s=%s: %d..%d", name, e, lo, kDraft);
  return v;
}

__nv_bfloat16* bf(uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); }
const __nv_bfloat16* bf(const uint16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); }

__device__ __forceinline__ bool better(float v, int id, float bv, int bid) { return v > bv || (v == bv && id < bid); }

// couple: the sampler's noise (model/sample.cu: mix64, unit and the two constants must stay the same there and here)
__device__ __forceinline__ uint64_t nz_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
__device__ __forceinline__ float nz_gumbel(uint64_t seed, int pos, int id) {
  const uint64_t base = nz_mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
  const uint64_t h = nz_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull);
  const float v = fminf(((float)(h >> 32) + 0.5f) * (1.0f / 4294967296.0f), 0.99999994f);
  return -logf(-log1pf(-v));
}
// R2-11 (DSGB10_MAXIMAL_VERIFY): mirrors model::ops::kSampMaximal with zero dspark.h ABI changes.
inline constexpr int32_t kNoiseMaximal = 1 << 28;
inline bool maximal_verify_enabled() {
  static const bool on = [] {
    const char* e = getenv("DSGB10_MAXIMAL_VERIFY");
    return e && atoi(e) > 0;
  }();
  return on;
}
inline float draft_qtrunc_delta() {
  static const float v = [] {
    const char* e = getenv("DSGB10_DRAFT_QTRUNC");
    const float d = (e && *e) ? (float)atof(e) : 0.f;
    return (d > 0.f) ? d : 0.f;
  }();
  return v;
}
struct DraftMaximalExport {
  const float* solo_dl_f32 = nullptr;
  uint16_t* batch_dl_bf16 = nullptr;  // upper 57 MB half of b.bdl (0 extra VRAM)
  uint8_t* q_valid = nullptr;         // device [kMaxEnts]: valid drafted depths per entry
  float inv_td[kDraft] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
  float* solo_qm = nullptr;           // C1-WaveA DSGB10_DRAFT_QTRUNC: device [kDraft] global M_q of solo b.dl
} g_max_exp;

// ---- kernels ------------------------------------------------------------------------------------------------

// Wave 3A + 36B-5 + W38-5 (DSGB10_TREE_VERIFY=1 / DSGB10_TREE_GREEDY=1 / DSGB10_YTREE=1):
// exact Plackett-Luce / greedy top-3 + multi-token Y-Tree Branch-1 (L_fork = 1..3) Markov export.
inline bool ytree_env_dspark() {
  return w38_5::YTreeConfig::get().enabled;
}
inline bool tree_verify_env_dspark() {
  static const bool v = (getenv("DSGB10_TREE_VERIFY") && atoi(getenv("DSGB10_TREE_VERIFY")) > 0) ||
                        w38_5::YTreeConfig::get().enabled;
  return v;
}
inline bool tree_greedy_env_dspark() {
  static const bool v = (getenv("DSGB10_TREE_GREEDY") && atoi(getenv("DSGB10_TREE_GREEDY")) > 0) ||
                        w38_5::YTreeConfig::get().enabled;
  return v;
}
using TreeDraftInfo = w38_5::YTreeDraftInfoPod;
// Wave 36B-5 (DSGB10_ENGRAM_DRAFT_PF=1): shared POD layout with model/spec.cu for GPU->CPU draft prefetch mailbox.
struct alignas(64) DraftPfSlotDspark {
  uint32_t root_seq;
  uint32_t pad0;
  int32_t is_batch;
  int32_t nsess;
  uint32_t draft_seq[kWideEnts][kDraft];
  int32_t drafts[kWideEnts][kDraft];
  int32_t sess_on[kWideEnts];
  int32_t sess_unit[kWideEnts];
  int32_t pos0[kWideEnts];
  int32_t count[kWideEnts];
  int32_t bonus[kWideEnts];
  int32_t emitted[kWideEnts][3];
};
static_assert(offsetof(DraftPfSlotDspark, draft_seq) == 16, "DraftPfSlotDspark draft_seq offset");
static_assert(offsetof(DraftPfSlotDspark, drafts) == 16 + kWideEnts * kDraft * 4, "DraftPfSlotDspark drafts offset");
struct DraftPfExport {
  DraftPfSlotDspark* mb = nullptr;
  const uint32_t* active_seq = nullptr;
} g_pf_exp;
__device__ __forceinline__ void pf_st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
template <bool IsCand2>
__global__ void __launch_bounds__(32)
pf_pub_draft_solo_kernel(DraftPfSlotDspark* mb_ring, const uint32_t* active_seq, int j, const void* gcand_v) {
  if (threadIdx.x != 0 || !mb_ring || !active_seq) return;
  const uint32_t seq = *active_seq;
  if (seq == 0u) return;
  DraftPfSlotDspark& mb = mb_ring[(seq - 1u) & 3u];
  if (mb.is_batch != 0) return;
  const int32_t tok = IsCand2 ? reinterpret_cast<const Cand2*>(gcand_v)[j].id1
                              : reinterpret_cast<const Cand*>(gcand_v)[j].id;
  mb.drafts[0][j] = tok;
  __threadfence_system();
  pf_st_release_sys_u32(&mb.draft_seq[0][j], seq);
}
template <bool IsCand2>
__global__ void __launch_bounds__(128)
pf_pub_draft_batch_kernel(DraftPfSlotDspark* mb_ring, const uint32_t* active_seq, int j, int n, const int* ent,
                          const void* bgcand_v) {
  if (!mb_ring || !active_seq) return;
  const uint32_t seq = *active_seq;
  if (seq == 0u) return;
  DraftPfSlotDspark& mb = mb_ring[(seq - 1u) & 3u];
  if (mb.is_batch == 0) return;
  const int q = threadIdx.x;
  int en = -1;
  if (q < n) {
    en = ent[q];
    if (en >= 0 && en < kWideEnts) {
      const int idx = j * kCandStride + q;
      const int32_t tok = IsCand2 ? reinterpret_cast<const Cand2*>(bgcand_v)[idx].id1
                                  : reinterpret_cast<const Cand*>(bgcand_v)[idx].id;
      mb.drafts[en][j] = tok;
    } else {
      en = -1;
    }
  }
  __syncthreads();
  __threadfence_system();
  if (en >= 0) pf_st_release_sys_u32(&mb.draft_seq[en][j], seq);
}
struct alignas(16) TreeTop3Part {
  float mq, zq;
  int32_t active, pad_;
  float sc[3];
  int32_t id[3];
  float raw[3];
  float pad2_;
};
static_assert(sizeof(TreeTop3Part) == 64, "TreeTop3Part 16B aligned");
struct alignas(16) TreeB1Part {
  float gv;
  int32_t gi;
  float raw;
  float m1;
  float m2;
  int32_t m1_id;
  int32_t active;
  float pad_;
};
static_assert(sizeof(TreeB1Part) == 32, "TreeB1Part 16B aligned");
struct DraftTreeExport {
  float* dl_tree = nullptr;          // [1 or 2][kVocabRank] FP32: Branch-1 cont_1 (+ cont_2 when Y-Tree)
  TreeDraftInfo* info = nullptr;     // device [1]
  TreeTop3Part* t3_send = nullptr;   // device [1 or kYTreeMaxDepths]
  TreeTop3Part* t3_recv = nullptr;   // device [kRanks * (1 or kYTreeMaxDepths)]
  TreeB1Part* b1_cta = nullptr;      // device [kMarkovCtas]
  TreeB1Part* b1_send = nullptr;     // device [1]
  TreeB1Part* b1_recv = nullptr;     // device [kRanks]
  unsigned* b1_ctr = nullptr;        // device [1]
} g_tree_exp;

// ---- W38-5: Continuous SAM/TAGE Soft-Prior GPU State & Kernels (DSGB10_SAM_SOFT_PRIOR=1) -----------
struct SamSoftPriorState {
  w38_5::DeviceSamSoftPriorTable* ring_h = nullptr;  // pinned [kSoftPriorRingSlots]
  w38_5::DeviceSamSoftPriorTable* tbl_d = nullptr;   // device [1]
  int32_t* live_ctx_d = nullptr;                     // device [kSoftPriorCtxLen]
  int32_t* live_len_d = nullptr;                     // device [1]
  int32_t* draft_ctx_d = nullptr;                    // device [kSoftPriorCtxLen]
  int32_t* draft_len_d = nullptr;                    // device [1]
  w38_5::SamSoftPriorSave* save_d = nullptr;         // device [kDraft]
  w38_5::DeviceSamSoftPriorTable pending_h{};        // host staging before commit_slot
  bool pending_valid = false;
  int vbase = 0;
} g_w38_5_sp;

__global__ void __launch_bounds__(128)
w38_5_sam_bind_kernel(const w38_5::DeviceSamSoftPriorTable* ring_h, const uint32_t* step_ptr,
                      const int32_t* spec_ptr, int32_t k_spec_given, const int32_t* count_ptr,
                      const int32_t* fb, w38_5::DeviceSamSoftPriorTable* tbl_d,
                      int32_t* live_ctx, int32_t* live_len) {
  const uint32_t step = *step_ptr;
  const w38_5::DeviceSamSoftPriorTable* src = ring_h + (step % w38_5::kSoftPriorRingSlots);
  constexpr int n4 = sizeof(w38_5::DeviceSamSoftPriorTable) / 16;
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  uint4* d4 = reinterpret_cast<uint4*>(tbl_d);
  for (int i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    if (tbl_d->step_tag != step) {
      tbl_d->active = 0u;
    }
    int32_t len = *live_len;
    if (*spec_ptr == k_spec_given || len < 0 || len > w38_5::kSoftPriorCtxLen) {
      len = tbl_d->init_ctx_len;
      if (len < 0) len = 0;
      if (len > w38_5::kSoftPriorCtxLen) len = w38_5::kSoftPriorCtxLen;
      for (int i = 0; i < w38_5::kSoftPriorCtxLen; ++i) live_ctx[i] = (i < len) ? tbl_d->init_ctx[i] : -1;
    }
    const int cnt = min(max(*count_ptr, 0), 8);
    for (int k = 0; k < cnt; ++k) {
      w38_5::soft_prior_push_ctx_tok(live_ctx, len, fb[k]);
    }
    *live_len = len;
  }
}

template <bool IsCand2>
__global__ void __launch_bounds__(32)
w38_5_sam_apply_kernel(const w38_5::DeviceSamSoftPriorTable* tbl_d, const int32_t* live_ctx,
                       const int32_t* live_len, int32_t* draft_ctx, int32_t* draft_len,
                       int j, const void* prev_gcand, float* logits,
                       w38_5::SamSoftPriorSave* save_d, int vbase) {
  if (threadIdx.x != 0) return;
  if (save_d) save_d[j].idx = -1, save_d[j].orig_val = 0.f;
  if (!tbl_d || !tbl_d->active) return;
  int32_t len = 0;
  if (j == 0) {
    len = *live_len;
    if (len < 0) len = 0;
    if (len > w38_5::kSoftPriorCtxLen) len = w38_5::kSoftPriorCtxLen;
    for (int i = 0; i < w38_5::kSoftPriorCtxLen; ++i) draft_ctx[i] = (i < len) ? live_ctx[i] : -1;
  } else {
    len = *draft_len;
    if (prev_gcand) {
      const int32_t pt = IsCand2 ? static_cast<const Cand2*>(prev_gcand)[j - 1].id1
                                 : static_cast<const Cand*>(prev_gcand)[j - 1].id;
      w38_5::soft_prior_push_ctx_tok(draft_ctx, len, pt);
    }
  }
  *draft_len = len;
  int32_t tok = -1;
  float delta = 0.f;
  if (!w38_5::lookup_sam_soft_prior(*tbl_d, draft_ctx, len, j, tok, delta)) return;
  if (tok < vbase || tok >= vbase + kVocabRank) return;
  const int idx = tok - vbase;
  float* ptr = logits + (size_t)j * kVocabRank + idx;
  const float cur = *ptr;
  if (isfinite(cur)) {
    if (save_d) save_d[j].idx = idx, save_d[j].orig_val = cur;
    *ptr = cur + delta;
  }
}

__global__ void __launch_bounds__(32)
w38_5_sam_restore_kernel(int nd, float* logits, w38_5::SamSoftPriorSave* save_d) {
  const int j = threadIdx.x;
  if (j < nd && save_d) {
    const int idx = save_d[j].idx;
    if (idx >= 0 && idx < kVocabRank) {
      logits[(size_t)j * kVocabRank + idx] = save_d[j].orig_val;
      save_d[j].idx = -1;
    }
  }
}

// ---- W38-5: HFD-1214 L2-Resident Fast-Weights State & Kernels (DSGB10_HFD_FASTWEIGHTS=1) -----------
struct HfdRuntimeState {
  uint16_t* F_d = nullptr;          // device [kVocabRank][kHfdRank] BF16 (2.07 MB)
  uint16_t* b_d = nullptr;          // device [kVocabRank] BF16 (64 KiB)
  float* logits_hfd = nullptr;      // device [kDraft][kVocabRank] FP32 (884 KiB, keeps b.logits pristine)
  float* key_d = nullptr;           // device [kHfdRank] FP32
  int32_t* in_think_d = nullptr;    // device [1] (1 iff dsml_state says inside <think>)
  uint16_t* prime_b_h = nullptr;    // pinned host [kVocabRank] BF16
  int32_t* prime_cnt_h = nullptr;   // host [kVocabRank] scratch
  const uint16_t* membed = nullptr; // DSpark markov_embed [kVocab][kMarkov]
  int vbase = 0;
  int rank = 0;
  bool prime_pending = false;
} g_w38_5_hfd;

__device__ __forceinline__ float w38_5_hfd_key_lane(const uint16_t* membed, int32_t tok, int lane) {
  float acc = 0.f;
  if (membed && tok >= 0 && tok < kVocab) {
    const uint16_t* row = membed + (size_t)tok * kMarkov;
    for (int d = lane; d < kMarkov; d += w38_5::kHfdRank) {
      const float x = w38_5::bf16_bits_to_f32_safe(__ldg(row + d));
      acc = fmaf(x, w38_5::det_rademacher_sign(w38_5::kHfdKeySaltMk, (uint32_t)d), acc);
    }
  }
  // Exact 32-point Walsh-Hadamard butterfly + L2 normalize
#pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    const float partner = __shfl_xor_sync(0xffffffffu, acc, step);
    acc = (lane & step) ? (partner - acc) : (acc + partner);
  }
  acc = isfinite(acc) ? acc : 0.f;
  float sq = acc * acc;
#pragma unroll
  for (int step = 1; step < 32; step <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, step);
  return (isfinite(sq) && sq > 1e-12f) ? (acc * __fdiv_rn(1.f, sqrtf(sq))) : 0.f;
}

// Sparse online Passive-Aggressive update on verified rows (<= 16 rows touched, < 3 us, 0 B RoCE!)
__global__ void __launch_bounds__(32)
w38_5_hfd_pa_update_kernel(const int32_t* spec_ptr, int32_t k_spec_verify, const int32_t* rows_ptr,
                           const int32_t* in_toks, const int32_t* pos0_ptr, const int32_t* slot0_ptr,
                           const int32_t* count_ptr, const int32_t* fb,
                           const int32_t* tree_active, const int32_t* tree_tau, const int32_t* tree_path,
                           const int32_t* dsml_state, int32_t max_units,
                           const uint16_t* membed, uint16_t* F_d, uint16_t* b_d, int32_t* in_think_d,
                           int vbase, w38_5::HfdConfig cfg) {
  const int lane = threadIdx.x;
  // Track <think> guard from dsml_state
  if (lane == 0 && in_think_d) {
    int th = 0;
    if (dsml_state && slot0_ptr && pos0_ptr && count_ptr) {
      const int u = min(max(*slot0_ptr, 0), max_units - 1);
      const int p_next = *pos0_ptr + *count_ptr;
      if (dsml_state[2 * max_units + u] == p_next) th = 1;
    }
    *in_think_d = th;
  }
  if (!cfg.enabled || !membed || !F_d || !b_d) return;
  if (*spec_ptr != k_spec_verify) return;
  const int R = min(max(*rows_ptr, 1), 8);
  const int cnt = min(max(*count_ptr, 1), 8);
  const bool use_tree = (tree_active && *tree_active != 0 && tree_tau && tree_path);
  const int n_emitted = use_tree ? min(*tree_tau + 1, 8) : cnt;

  auto apply_row_pa = [&](int32_t tok, float sign, float k_lane) {
    if (tok < vbase || tok >= vbase + kVocabRank) return;
    const int v = tok - vbase;
    uint16_t* Frow = F_d + (size_t)v * w38_5::kHfdRank;
    const float f_cur = w38_5::bf16_bits_to_f32_safe(Frow[lane]);
    const float f_nxt = w38_5::clamp_f32(fmaf(f_cur, cfg.decay_f, sign * cfg.pa_eta_f * k_lane),
                                         -cfg.clamp_f, cfg.clamp_f);
    Frow[lane] = w38_5::f32_to_bf16_bits_finite(f_nxt);
    if (lane == 0) {
      const float b_cur = w38_5::bf16_bits_to_f32_safe(b_d[v]);
      const float b_nxt = w38_5::clamp_f32(fmaf(b_cur, cfg.decay_b, sign * cfg.pa_eta_b),
                                           -cfg.clamp_b, cfg.clamp_b);
      b_d[v] = w38_5::f32_to_bf16_bits_finite(b_nxt);
    }
  };

  for (int k = 0; k < n_emitted; ++k) {
    const int src_row = use_tree ? tree_path[k] : k;
    const int32_t prev_tok = (src_row >= 0 && src_row < R) ? in_toks[src_row] : -1;
    const int32_t y_true = fb[k];
    const float k_lane = w38_5_hfd_key_lane(membed, prev_tok, lane);
    apply_row_pa(y_true, +1.0f, k_lane);
    if (!use_tree && k + 1 < R) {
      const int32_t d_prop = in_toks[k + 1];
      if (d_prop != y_true) apply_row_pa(d_prop, -1.0f, k_lane);
    }
  }
}

template <bool IsCand2>
__global__ void __launch_bounds__(32)
w38_5_hfd_key_kernel(int j, const int* ids, const void* prev_gcand, const int* forced,
                     const uint16_t* membed, float* key_d) {
  const int lane = threadIdx.x;
  const int32_t tok = forced ? forced[j]
                             : (j == 0 ? ids[0]
                                       : (IsCand2 ? static_cast<const Cand2*>(prev_gcand)[j - 1].id1
                                                  : static_cast<const Cand*>(prev_gcand)[j - 1].id));
  key_d[lane] = w38_5_hfd_key_lane(membed, tok, lane);
}

// Coalesced L2-resident HFD recall: 256 threads/CTA across kVocabRank rows (~12 us on GB10)
__global__ void __launch_bounds__(256)
w38_5_hfd_recall_kernel(int j, const float* base_logits, float* dst_logits,
                        const uint16_t* F_d, const uint16_t* b_d, const float* key_d,
                        const int32_t* in_think_d, bool think_guard, float max_delta) {
  __shared__ float sk[w38_5::kHfdRank];
  if (threadIdx.x < w38_5::kHfdRank) sk[threadIdx.x] = key_d[threadIdx.x];
  __syncthreads();
  const bool bypass = (think_guard && in_think_d && *in_think_d != 0);
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= kVocabRank) return;
  const size_t off = (size_t)j * kVocabRank + v;
  const float base = base_logits[off];
  if (bypass || !isfinite(base)) {
    dst_logits[off] = base;
    return;
  }
  float acc = w38_5::bf16_bits_to_f32_safe(b_d[v]);
  const uint4* F4 = reinterpret_cast<const uint4*>(F_d + (size_t)v * w38_5::kHfdRank);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const uint4 u = __ldg(F4 + g);
    const int r0 = g * 8;
    acc = fmaf(w38_5::bf16_bits_to_f32_safe((uint16_t)(u.x & 0xFFFFu)), sk[r0 + 0], acc);
    acc = fmaf(w38_5::bf16_bits_to_f32_safe((uint16_t)(u.x >> 16)),      sk[r0 + 1], acc);
    acc = fmaf(w38_5::bf16_bits_to_f32_safe((uint16_t)(u.y & 0xFFFFu)), sk[r0 + 2], acc);
    acc = fmaf(w38_5::bf16_bits_to_f32_safe((uint16_t)(u.y >> 16)),      sk[r0 + 3], acc);
    acc = fmaf(w38_5::bf16_bits_to_f32_safe((uint16_t)(u.z & 0xFFFFu)), sk[r0 + 4], acc);
    acc = fmaf(w38_5::bf16_bits_to_f32_safe((uint16_t)(u.z >> 16)),      sk[r0 + 5], acc);
    acc = fmaf(w38_5::bf16_bits_to_f32_safe((uint16_t)(u.w & 0xFFFFu)), sk[r0 + 6], acc);
    acc = fmaf(w38_5::bf16_bits_to_f32_safe((uint16_t)(u.w >> 16)),      sk[r0 + 7], acc);
  }
  const float cap = fminf(max_delta, w38_5::kHfdHardCap);
  dst_logits[off] = base + w38_5::clamp_f32(acc, -cap, cap);
}

// torch's bf16 mean over the 4 copies: an fp32 sum in copy order, times 1/4, rounded. Block (c, r): 256 columns.
__global__ void __launch_bounds__(256) main_hidden_kernel(const uint16_t* x, int slot, uint16_t* mh) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, k = blockIdx.x * 256 + threadIdx.x;
  const uint16_t* p = x + (size_t)r * kHc * kDim + k;
  const float s = __fadd_rn(__fadd_rn(__fadd_rn(bf2f(p[0]), bf2f(p[kDim])), bf2f(p[2 * kDim])), bf2f(p[3 * kDim]));
  mh[(size_t)r * kMainK + slot * kDim + k] = f2bf(__fmul_rn(s, 0.25f));
}

// accept, kernel 1: act_quant of main_hidden's rows [0, count) for main_proj (later rows: zeros), and the anchor
// start = pos0 + count - 1. Block (c, r): 256 columns of row r; a warp is one scale block of 32.
// row0 (device, may be null): the rows start at main_hidden's row *row0 (a batch step's entry; docs/batching.md B3).
__global__ void __launch_bounds__(256) accept_prep_kernel(const uint16_t* mh, const int* count, const int* pos0,
                                                          const int* row0, uint8_t* hq, uint8_t* hs, int* start) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  const int n = *count, off = row0 ? *row0 : 0;
  if (r == 0 && c == 0) *start = *pos0 + n - 1;
  const float v = r < n ? bf2f(mh[(size_t)(r + off) * kMainK + c]) : 0.f;
  const float sc = attn::fp8_block_scale(attn::warp_max(fabsf(v)));
  hq[(size_t)r * kMainK + c] = attn::fp8_code(v, sc);
  if ((threadIdx.x & 31) == 0) hs[(size_t)r * (kMainK / 32) + c / 32] = attn::f_to_ue8m0(sc);
}

// Wave 28E (DSGB10_DRAFT_ASYNC_MH): pre-quantize [0, rows) of main_hidden on aux stream (0-ULP with accept_prep_kernel)
__global__ void __launch_bounds__(256) accept_prep_async_kernel(const uint16_t* mh, int rows,
                                                                uint8_t* hq, uint8_t* hs, uint16_t* mp_r) {
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  if (r < rows) {
    const float v = bf2f(mh[(size_t)r * kMainK + c]);
    const float sc = attn::fp8_block_scale(attn::warp_max(fabsf(v)));
    hq[(size_t)r * kMainK + c] = attn::fp8_code(v, sc);
    if ((threadIdx.x & 31) == 0) hs[(size_t)r * (kMainK / 32) + c / 32] = attn::f_to_ue8m0(sc);
  } else if (c < (kDim / kRanks)) {
    mp_r[(size_t)r * (kDim / kRanks) + c] = 0;
  }
}
__global__ void __launch_bounds__(32) accept_start_kernel(const int* count, const int* pos0, int* start) {
  if (threadIdx.x == 0) *start = *pos0 + *count - 1;
}

// draft, kernel 1: the block's input stream (row 0 the token at start + 1, rows 1-4 the noise token; each embedded
// and copied 4 times), the rows' positions start + 1 .. start + 5 and window bounds, the identity pre-mix, ids[0].
// Block j: row j.
__global__ void __launch_bounds__(kDim / 8) draft_prep_kernel(const int* token, const int* start,
                                                              const uint16_t* embed, uint16_t* x, int* pos, int* lo,
                                                              int* hi, float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, t = threadIdx.x;
  const int id = j == 0 ? *token : kNoiseToken;
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)j * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[j * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p = *start;
    pos[j] = p + 1 + j;
    lo[j] = max(0, p - (attn::kWindow - 1));
    hi[j] = p + ((g_k7_protect && j < kDraftModel) ? min(g_nd1, kDraftModel) : g_nd1);
    if (j == 0) ids[0] = id;
  }
}

// draft_batch, kernel 1 (B3 phase 2a): draft_prep_kernel over a pass's rows. Block (j, q) is row kDraft q + j,
// entry ent[q]'s: its token (j = 0, tok[ent * tok_stride]) or the noise token, embedded and copied 4 times; its
// positions and window bounds from its own anchor start[ent]; the identity pre-mix; ids[8 ent] its token.
__global__ void __launch_bounds__(kDim / 8) draft_prep_batch_kernel(const int* ent, const int* tok, int tok_stride,
                                                                    const int* start, const uint16_t* embed,
                                                                    uint16_t* x, int* pos, int* lo, int* hi,
                                                                    float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, q = blockIdx.y, r = q * g_ndb + j, t = threadIdx.x;
  const int e = ent[q];
  const int id = j == 0 ? tok[e * tok_stride] : kNoiseToken;
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[r * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p = start[e];
    pos[r] = p + 1 + j;
    lo[r] = max(0, p - (attn::kWindow - 1));
    hi[r] = p + ((g_k7_protect && j < kDraftModel) ? min(g_ndb, kDraftModel) : g_ndb);
    if (j == 0) ids[8 * e] = id;
  }
}

// The DSpark router (model.py Gate with 128 experts, top-3): scores sqrt(softplus(l)), top-3 of scores + bias in
// descending order (ties: the lower id), weights = score / (sum + 1e-20) * 1.5 with torch's order for a sum of
// three, (p0 + p2) + p1. dsk::moe takes 6 picks per row: picks 4-6 repeat 1-3 with the same weights (moe() builds
// each row's set of experts, so a repeat changes nothing). A warp per row. BATCH (draft_batch): a block per
// entry, block q's warps rows kDraft q .., the same arithmetic per row.
template <bool BATCH, int Stride = kTopKPad>
__global__ void __launch_bounds__(32 * kDraft) router3_kernel(const float* logits, const float* bias, int* idx,
                                                              float* wts, bool zdup) {
  const int r = (BATCH ? blockIdx.x * g_ndb : 0) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  float b[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) b[j] = bias[lane + 32 * j];
  pdl_wait();
  // Mega6C DSGB10_MOE_UP_DSPARK_SH_EARLY / DSGB10_MOE_UP_RG_SH_EARLY: gate GEMV (+ earlier mix/bmix writing
  // xq/xs) has 100% completed once pdl_wait() returns; trigger downstream moe_up immediately so 18 SMs run the
  // router-independent shared expert while router3_kernel computes top-3 routing.
  pdl_trigger();
  float sc[4], key[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float l = logits[r * kExperts + lane + 32 * j];
    sc[j] = sqrtf(l > 20.f ? l : log1pf(expf(l)));
    key[j] = sc[j] + b[j];
  }
  float picked[kTopK];
  int ids[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (key[j] > bv) bv = key[j], bj = j;
    int be = bv == -INFINITY ? 1 << 30 : lane + 32 * bj;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (better(ov, oe, bv, be)) bv = ov, be = oe;
    }
    ids[k] = be;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j == be) s = sc[j], key[j] = -INFINITY;
    picked[k] = __shfl_sync(0xffffffffu, s, be & 31);
  }
  const float sum = __fadd_rn(__fadd_rn(__fadd_rn(picked[0], picked[2]), picked[1]), 1e-20f);
  if (lane < Stride) {
    const int k = lane % kTopK;
    idx[r * Stride + lane] = ids[k];
    // zdup (the wide pass's moe_prefill counts every pick): the repeats weigh 0, adding +0 to each row's sum
    wts[r * Stride + lane] = zdup && lane >= kTopK ? 0.f : __fmul_rn(__fdiv_rn(picked[k], sum), kRouteScale);
  }
}

// Step j of the Markov chain on this rank's vocab slice: the Markov embedding e of the step's token (ids[0] for
// j = 0, else the gathered argmax of step j - 1; forced[j] when given), bias = head slice . e (fp32), dl[j] =
// logits[j] + bias, and dl[j]'s argmax (ties: the lowest id). A warp per L2 row group of 8 rows: lane l holds 8
// values of row l/4 per 512-byte chunk; the last CTA to finish reduces the CTAs' candidates into cand[j].
// F8: the Markov head as markov_fp8() lays it out (mhead e4m3, mscale its 32x32 blocks' ue8m0), the same values
// per lane: each decoded to fp32 times its block's scale (exact) and multiplied in the same order, so the bias
// is sim_fp8_l2's bit for bit.
// BATCH (draft_batch): grid (CTAs, entries); entry q = blockIdx.y works on its own row kDraft q + j of logits, dl
// and emb, its ids (ids + 8 ent[q]), column q of the pass's candidates [j][4] (gcand, cand), its own CTA
// candidates and counter: the chain of each entry as alone, in the same order. Without BATCH every offset is
// zero and the kernel is the one-session one.
template <bool F8, bool BATCH>
__global__ void __launch_bounds__(256) markov_kernel(int j, const int* ids, const Cand* gcand, const int* forced,
                                                     const uint16_t* membed, const uint8_t* mhead,
                                                     const uint8_t* mscale, const float* logits, float* dl,
                                                     float* bias_out, uint16_t* emb, Cand* cta, Cand* cand,
                                                     unsigned* counter, int vbase, const int* ent,
                                                     const NoiseSamp* nz, const int* start, CoupleTd ctd,
                                                     uint16_t* q_bf16 = nullptr, uint8_t* q_valid = nullptr) {
  __shared__ float e[kMarkov];
  __shared__ Cand red[8];
  __shared__ bool last;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  const int q = BATCH ? blockIdx.y : 0, jr = BATCH ? q * g_ndb + j : j, cs = BATCH ? kCandStride : 1;
  const int en = BATCH ? ent[q] : 0;  // couple: the entry (its sampling, its anchor)
  if constexpr (BATCH) {
    ids += 8 * ent[q];
    cta += q * kMarkovCtas;
    counter += q;
  }
  uint4 w[F8 ? 4 : 8];
  uint2 ws = make_uint2(0, 0);
  if constexpr (F8) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
    ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc)
      w[kc] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 4096 + kc * 512 + lane * 16));
  }
  pdl_wait();
  const int tok = forced ? forced[j] : j == 0 ? ids[0] : gcand[(j - 1) * cs + q].id;
  if (threadIdx.x < kMarkov / 2) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
    e[2 * threadIdx.x] = bf2f(v & 0xFFFF);
    e[2 * threadIdx.x + 1] = bf2f(v >> 16);
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + jr * kMarkov)[threadIdx.x] = v;
  }
  __syncthreads();
  float acc = 0.f;
  const int e0 = (lane & 3) * 8;
  if constexpr (F8) {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
      const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), e[kc * 32 + e0 + i], acc);
    }
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const uint32_t u[4] = {w[kc].x, w[kc].y, w[kc].z, w[kc].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc = fmaf(bf2f(u[i] & 0xFFFF), e[kc * 32 + e0 + 2 * i], acc);
        acc = fmaf(bf2f(u[i] >> 16), e[kc * 32 + e0 + 2 * i + 1], acc);
      }
    }
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  const int row = g * 8 + (lane >> 2);
  float v = __fadd_rn(logits[(size_t)jr * kVocabRank + row], acc);
  if ((lane & 3) == 0) {
    dl[(size_t)jr * kVocabRank + row] = v;
    if (bias_out) bias_out[(size_t)jr * kVocabRank + row] = acc;
  }
  int id = vbase + row;
  if (j == 0 && blockIdx.x == 0 && threadIdx.x == 0 && q_valid)
    q_valid[en] = (uint8_t)(BATCH ? g_ndb : g_nd1);
  if (nz) {  // couple: a sampled entry on the Gumbel path picks by its own noise (the lanes that reach the reduction)
    const NoiseSamp sp = nz[en];
    if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && (lane & 3) == 0) {
      float v_q = v;
      if constexpr (BATCH) {
        if (q_bf16 && (sp.top_k & kNoiseMaximal)) {
          const uint16_t vb = f2bf(v_q);
          q_bf16[(size_t)(en * kDraft + j) * kVocabRank + row] = vb;
          v_q = bf2f(vb);  // 0-ULP exact match between q_draft and q_verify
        }
      }
      v = v_q * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[en] + 1 + j, id);
    }
  }
#pragma unroll
  for (int o = 16; o >= 4; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, id, o);
    if (better(ov, oid, v, id)) v = ov, id = oid;
  }
  if (lane == 0) red[warp] = {v, id};
  __syncthreads();
  if (threadIdx.x == 0) {
    Cand b = red[0];
    for (int i = 1; i < 8; ++i)
      if (better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
    cta[blockIdx.x] = b;
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  Cand b{-INFINITY, 1 << 30};
  for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
    const float cv = __ldcg(&cta[i].v);
    const int ci = __ldcg(&cta[i].id);
    if (better(cv, ci, b.v, b.id)) b = {cv, ci};
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
    if (better(ov, oid, b.v, b.id)) b = {ov, oid};
  }
  if (lane == 0) red[warp] = b;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 8; ++i)
      if (better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
    cand[j * cs + q] = b;
    *counter = 0;
  }
}

// C1-WaveA DSGB10_DRAFT_QTRUNC: L2-resident 1-CTA float4 scan over solo b.dl[j] (129 KB) using the EXACT global
// max M_q = gcand[j].v across all 4 TP ranks. Stores solo_qm[j] = M_q so sample.cu applies the EXACT SAME cutoff
// M_q - qtrunc (TVD = 0.00000). Greedy & seeded requests on the same captured CUDA graph remain 0-ULP identical.
__global__ void __launch_bounds__(1024)
markov_qtrunc_sample_kernel(int j, const float* dl, const Cand* gcand, Cand* cand, float* solo_qm, int vbase,
                            const NoiseSamp* nz, const int* start, CoupleTd ctd, float qtrunc) {
  __shared__ Cand red[32];
  pdl_trigger();
  pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const Cand clean = gcand[j];
  const float Mq = clean.v;
  if (tid == 0 && solo_qm) solo_qm[j] = Mq;
  if (!nz) {
    if (tid == 0) cand[j] = clean;
    return;
  }
  const NoiseSamp sp = nz[0];
  const bool use_gumbel = (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel));
  if (!use_gumbel) {
    if (tid == 0) cand[j] = clean;
    return;
  }
  const bool is_maximal = (sp.top_k & kNoiseMaximal) != 0;
  const float cutoff = (is_maximal && qtrunc > 0.f) ? (Mq - qtrunc) : -INFINITY;
  const float scale = ctd.inv[j] / sp.temperature;
  const int pos = start[0] + 1 + j;
  const float4* row4 = reinterpret_cast<const float4*>(dl + (size_t)j * kVocabRank);
  constexpr int kVec4 = kVocabRank / 4;
  static_assert(kVocabRank % 4 == 0, "kVocabRank float4");
  float bv = -INFINITY;
  int bi = 1 << 30;
  for (int i = tid; i < kVec4; i += 1024) {
    const float4 v4 = row4[i];
    const int id0 = vbase + 4 * i;
    auto step = [&](float vq, int id) {
      if (vq >= cutoff && vq > -INFINITY) {
        const float sc = vq * scale + nz_gumbel(sp.seed, pos, id);
        if (better(sc, id, bv, bi)) bv = sc, bi = id;
      }
    };
    step(v4.x, id0);
    step(v4.y, id0 + 1);
    step(v4.z, id0 + 2);
    step(v4.w, id0 + 3);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oid = __shfl_xor_sync(0xffffffffu, bi, o);
    if (better(ov, oid, bv, bi)) bv = ov, bi = oid;
  }
  if (lane == 0) red[warp] = {bv, bi};
  __syncthreads();
  if (warp == 0) {
    Cand b = red[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
      const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
      if (better(ov, oid, b.v, b.id)) b = {ov, oid};
    }
    if (lane == 0) cand[j] = b;
  }
}

// Wave 3A: exact L2-hot scan of solo b.dl[0] for global (Mq, Zq) and top-3 Plackett-Luce Gumbel-Max winners.
__global__ void __launch_bounds__(1024)
tree_top3_scan_kernel(const float* dl0, int vbase, const NoiseSamp* nz, const int* start, CoupleTd ctd,
                      TreeTop3Part* out, int tree_greedy = 0) {
  __shared__ float sm[32];
  __shared__ float sz[32];
  __shared__ float ssc[32][3];
  __shared__ int32_t sid[32][3];
  __shared__ float sraw[32][3];
  pdl_trigger();
  pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const NoiseSamp sp = nz ? nz[0] : NoiseSamp{};
  const bool mv_ok = nz && sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && (sp.top_k & kNoiseMaximal);
  const bool greedy_ok = (tree_greedy != 0) && (!nz || !(sp.temperature > 0.f));
  const bool ok = mv_ok || greedy_ok;
  if (!ok) {
    if (tid == 0) {
      TreeTop3Part p{};
      p.mq = -INFINITY;
      p.zq = 0.f;
      p.active = 0;
      for (int k = 0; k < 3; ++k) p.sc[k] = -INFINITY, p.id[k] = 1 << 30, p.raw[k] = -INFINITY;
      *out = p;
    }
    return;
  }
  const float scale = greedy_ok ? 1.f : (ctd.inv[0] / sp.temperature);
  const int pos = start[0] + 1;
  const float4* row4 = reinterpret_cast<const float4*>(dl0);
  constexpr int kVec4 = kVocabRank / 4;
  float lm = -INFINITY;
  for (int i = tid; i < kVec4; i += 1024) {
    const float4 v4 = row4[i];
    lm = fmaxf(lm, fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
  if (lane == 0) sm[warp] = lm;
  __syncthreads();
  if (warp == 0) {
    float v = sm[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) sm[0] = v;
  }
  __syncthreads();
  const float mq = sm[0];

  float lz = 0.f;
  float tsc[3] = {-INFINITY, -INFINITY, -INFINITY};
  int32_t tid3[3] = {1 << 30, 1 << 30, 1 << 30};
  float traw[3] = {-INFINITY, -INFINITY, -INFINITY};
  auto ins3 = [&](float sc, int32_t id, float raw) {
    if (better(sc, id, tsc[0], tid3[0])) {
      tsc[2] = tsc[1], tid3[2] = tid3[1], traw[2] = traw[1];
      tsc[1] = tsc[0], tid3[1] = tid3[0], traw[1] = traw[0];
      tsc[0] = sc, tid3[0] = id, traw[0] = raw;
    } else if (better(sc, id, tsc[1], tid3[1])) {
      tsc[2] = tsc[1], tid3[2] = tid3[1], traw[2] = traw[1];
      tsc[1] = sc, tid3[1] = id, traw[1] = raw;
    } else if (better(sc, id, tsc[2], tid3[2])) {
      tsc[2] = sc, tid3[2] = id, traw[2] = raw;
    }
  };
  for (int i = tid; i < kVec4; i += 1024) {
    const float4 v4 = row4[i];
    const float e[4] = {v4.x, v4.y, v4.z, v4.w};
    const int id0 = vbase + 4 * i;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (e[c] > -INFINITY) {
        lz += expf((e[c] - mq) * scale);
        const int id = id0 + c;
        const float sc = greedy_ok ? e[c] : (e[c] * scale + nz_gumbel(sp.seed, pos, id));
        ins3(sc, id, e[c]);
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) lz += __shfl_xor_sync(0xffffffffu, lz, o);
  // Warp reduce top-3 (RACELOCK: snapshot all 3 peer entries before mutating local arrays)
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float osc[3], oraw[3];
    int32_t oid[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      osc[k]  = __shfl_xor_sync(0xffffffffu, tsc[k], o);
      oid[k]  = __shfl_xor_sync(0xffffffffu, tid3[k], o);
      oraw[k] = __shfl_xor_sync(0xffffffffu, traw[k], o);
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      if (oid[k] != tid3[0] && oid[k] != tid3[1] && oid[k] != tid3[2]) ins3(osc[k], oid[k], oraw[k]);
    }
  }
  if (lane == 0) {
    sz[warp] = lz;
    for (int k = 0; k < 3; ++k) ssc[warp][k] = tsc[k], sid[warp][k] = tid3[k], sraw[warp][k] = traw[k];
  }
  __syncthreads();
  if (tid == 0) {
    float ztot = 0.f;
    for (int w = 0; w < 32; ++w) ztot += sz[w];
    float bsc[3] = {-INFINITY, -INFINITY, -INFINITY};
    int32_t bid[3] = {1 << 30, 1 << 30, 1 << 30};
    float braw[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (int w = 0; w < 32; ++w) {
      for (int k = 0; k < 3; ++k) {
        const float sc = ssc[w][k];
        const int32_t id = sid[w][k];
        const float raw = sraw[w][k];
        if (id >= (1 << 30) || id == bid[0] || id == bid[1] || id == bid[2]) continue;
        if (better(sc, id, bsc[0], bid[0])) {
          bsc[2] = bsc[1], bid[2] = bid[1], braw[2] = braw[1];
          bsc[1] = bsc[0], bid[1] = bid[0], braw[1] = braw[0];
          bsc[0] = sc, bid[0] = id, braw[0] = raw;
        } else if (better(sc, id, bsc[1], bid[1])) {
          bsc[2] = bsc[1], bid[2] = bid[1], braw[2] = braw[1];
          bsc[1] = sc, bid[1] = id, braw[1] = raw;
        } else if (better(sc, id, bsc[2], bid[2])) {
          bsc[2] = sc, bid[2] = id, braw[2] = raw;
        }
      }
    }
    TreeTop3Part p{};
    p.mq = mq;
    p.zq = ztot;
    p.active = greedy_ok ? 2 : 1;
    for (int k = 0; k < 3; ++k) p.sc[k] = bsc[k], p.id[k] = bid[k], p.raw[k] = braw[k];
    *out = p;
  }
}

__global__ void __launch_bounds__(32)
tree_top3_merge_kernel(const TreeTop3Part* recv, const NoiseSamp* nz, CoupleTd ctd, TreeDraftInfo* info) {
  if (threadIdx.x != 0) return;
  info->fork_d = 0;
  info->b1_tok2 = 0;
  info->b1_q_est2 = 0.f;
  if (!recv[0].active || (recv[0].active == 1 && !nz)) {
    info->active = 0;
    info->b1_tok = 0;
    info->b1_q_est = 0.f;
    for (int k = 0; k < 3; ++k) info->c[k] = 0, info->q0[k] = 0.f;
    return;
  }
  const bool is_greedy = (recv[0].active == 2);
  const float scale = is_greedy ? 1.f : (ctd.inv[0] / nz[0].temperature);
  float Mq = -INFINITY;
  for (int r = 0; r < kRanks; ++r) Mq = fmaxf(Mq, recv[r].mq);
  float Zq = 0.f;
  for (int r = 0; r < kRanks; ++r)
    if (recv[r].zq > 0.f) Zq += recv[r].zq * expf((recv[r].mq - Mq) * scale);
  const float logZq = Mq * scale + logf(fmaxf(Zq, 1e-38f));
  float bsc[3] = {-INFINITY, -INFINITY, -INFINITY};
  int32_t bid[3] = {1 << 30, 1 << 30, 1 << 30};
  float braw[3] = {-INFINITY, -INFINITY, -INFINITY};
  for (int r = 0; r < kRanks; ++r) {
    for (int k = 0; k < 3; ++k) {
      const float sc = recv[r].sc[k];
      const int32_t id = recv[r].id[k];
      const float raw = recv[r].raw[k];
      if (id >= (1 << 30) || id == bid[0] || id == bid[1] || id == bid[2]) continue;
      if (better(sc, id, bsc[0], bid[0])) {
        bsc[2] = bsc[1], bid[2] = bid[1], braw[2] = braw[1];
        bsc[1] = bsc[0], bid[1] = bid[0], braw[1] = braw[0];
        bsc[0] = sc, bid[0] = id, braw[0] = raw;
      } else if (better(sc, id, bsc[1], bid[1])) {
        bsc[2] = bsc[1], bid[2] = bid[1], braw[2] = braw[1];
        bsc[1] = sc, bid[1] = id, braw[1] = raw;
      } else if (better(sc, id, bsc[2], bid[2])) {
        bsc[2] = sc, bid[2] = id, braw[2] = raw;
      }
    }
  }
  info->active = (bid[0] < (1 << 30) && bid[1] < (1 << 30) && bid[0] != bid[1]) ? (is_greedy ? 2 : 1) : 0;
  info->b1_tok = 0;
  info->b1_q_est = 0.f;
  for (int k = 0; k < 3; ++k) {
    info->c[k] = (bid[k] < (1 << 30)) ? bid[k] : 0;
    info->q0[k] = (bid[k] < (1 << 30) && braw[k] > -INFINITY) ? expf(braw[k] * scale - logZq) : 0.f;
  }
}

// W38-5 (DSGB10_YTREE=1): Parallel multi-depth top-3 scan across b.dl[0 .. nd_scan - 1] (1 CTA/depth).
__global__ void __launch_bounds__(1024)
ytree_depth_top3_scan_kernel(const float* dl_all, int nd_scan, int vbase, const NoiseSamp* nz, const int* start,
                             CoupleTd ctd, TreeTop3Part* out_arr, int allow_greedy) {
  __shared__ float sm[32];
  __shared__ float sz[32];
  __shared__ float ssc[32][3];
  __shared__ int32_t sid[32][3];
  __shared__ float sraw[32][3];
  const int d = blockIdx.x;
  if (d >= nd_scan) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const NoiseSamp sp = nz ? nz[0] : NoiseSamp{};
  const bool mv_ok = (nz != nullptr && sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseMaximal) != 0);
  const bool greedy_ok = (allow_greedy != 0 && !(sp.temperature > 0.f));
  // T>0 Maximal Verify only forks at depth 0; greedy scans all depths 0..nd_scan-1.
  const bool active_d = greedy_ok || (mv_ok && d == 0);
  if (!active_d) {
    if (tid == 0) {
      TreeTop3Part p{};
      p.mq = -INFINITY;
      p.zq = 0.f;
      p.active = 0;
      for (int k = 0; k < 3; ++k) p.sc[k] = -INFINITY, p.id[k] = 1 << 30, p.raw[k] = -INFINITY;
      out_arr[d] = p;
    }
    return;
  }
  const float scale = greedy_ok ? 1.f : (ctd.inv[d] / sp.temperature);
  const int pos = start[0] + 1 + d;
  const float4* row4 = reinterpret_cast<const float4*>(dl_all + (size_t)d * kVocabRank);
  constexpr int kVec4 = kVocabRank / 4;
  float lm = -INFINITY;
  for (int i = tid; i < kVec4; i += 1024) {
    const float4 v4 = row4[i];
    lm = fmaxf(lm, fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
  if (lane == 0) sm[warp] = lm;
  __syncthreads();
  if (warp == 0) {
    float v = sm[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) sm[0] = v;
  }
  __syncthreads();
  const float mq = sm[0];

  float lz = 0.f;
  float tsc[3] = {-INFINITY, -INFINITY, -INFINITY};
  int32_t tid3[3] = {1 << 30, 1 << 30, 1 << 30};
  float traw[3] = {-INFINITY, -INFINITY, -INFINITY};
  auto ins3 = [&](float sc, int32_t id, float raw) {
    if (better(sc, id, tsc[0], tid3[0])) {
      tsc[2] = tsc[1], tid3[2] = tid3[1], traw[2] = traw[1];
      tsc[1] = tsc[0], tid3[1] = tid3[0], traw[1] = traw[0];
      tsc[0] = sc, tid3[0] = id, traw[0] = raw;
    } else if (better(sc, id, tsc[1], tid3[1])) {
      tsc[2] = tsc[1], tid3[2] = tid3[1], traw[2] = traw[1];
      tsc[1] = sc, tid3[1] = id, traw[1] = raw;
    } else if (better(sc, id, tsc[2], tid3[2])) {
      tsc[2] = sc, tid3[2] = id, traw[2] = raw;
    }
  };
  for (int i = tid; i < kVec4; i += 1024) {
    const float4 v4 = row4[i];
    const float e[4] = {v4.x, v4.y, v4.z, v4.w};
    const int id0 = vbase + 4 * i;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (e[c] > -INFINITY) {
        lz += expf((e[c] - mq) * scale);
        const int id = id0 + c;
        const float sc = greedy_ok ? e[c] : (e[c] * scale + nz_gumbel(sp.seed, pos, id));
        ins3(sc, id, e[c]);
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) lz += __shfl_xor_sync(0xffffffffu, lz, o);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const float osc = __shfl_xor_sync(0xffffffffu, tsc[k], o);
      const int32_t oid = __shfl_xor_sync(0xffffffffu, tid3[k], o);
      const float oraw = __shfl_xor_sync(0xffffffffu, traw[k], o);
      if (oid != tid3[0] && oid != tid3[1] && oid != tid3[2]) ins3(osc, oid, oraw);
    }
  }
  if (lane == 0) {
    sz[warp] = lz;
    for (int k = 0; k < 3; ++k) ssc[warp][k] = tsc[k], sid[warp][k] = tid3[k], sraw[warp][k] = traw[k];
  }
  __syncthreads();
  if (tid == 0) {
    float ztot = 0.f;
    for (int w = 0; w < 32; ++w) ztot += sz[w];
    float bsc[3] = {-INFINITY, -INFINITY, -INFINITY};
    int32_t bid[3] = {1 << 30, 1 << 30, 1 << 30};
    float braw[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (int w = 0; w < 32; ++w) {
      for (int k = 0; k < 3; ++k) {
        const float sc = ssc[w][k];
        const int32_t id = sid[w][k];
        const float raw = sraw[w][k];
        if (id >= (1 << 30) || id == bid[0] || id == bid[1] || id == bid[2]) continue;
        if (better(sc, id, bsc[0], bid[0])) {
          bsc[2] = bsc[1], bid[2] = bid[1], braw[2] = braw[1];
          bsc[1] = bsc[0], bid[1] = bid[0], braw[1] = braw[0];
          bsc[0] = sc, bid[0] = id, braw[0] = raw;
        } else if (better(sc, id, bsc[1], bid[1])) {
          bsc[2] = bsc[1], bid[2] = bid[1], braw[2] = braw[1];
          bsc[1] = sc, bid[1] = id, braw[1] = raw;
        } else if (better(sc, id, bsc[2], bid[2])) {
          bsc[2] = sc, bid[2] = id, braw[2] = raw;
        }
      }
    }
    TreeTop3Part p{};
    p.mq = mq;
    p.zq = ztot;
    p.active = greedy_ok ? 2 : 1;
    for (int k = 0; k < 3; ++k) p.sc[k] = bsc[k], p.id[k] = bid[k], p.raw[k] = braw[k];
    out_arr[d] = p;
  }
}

// W38-5 (DSGB10_YTREE=1): Select optimal Y-Tree fork depth maximizing reach(d) * P_alt(d).
__global__ void __launch_bounds__(32)
ytree_select_fork_kernel(const TreeTop3Part* recv, int nd_scan, const float* surv,
                         const NoiseSamp* nz, CoupleTd ctd, float min_ev, TreeDraftInfo* info) {
  if (threadIdx.x != 0) return;
  info->active = 0;
  info->fork_d = 0;
  info->b1_tok = 0;
  info->b1_q_est = 0.f;
  info->b1_tok2 = 0;
  info->b1_q_est2 = 0.f;
  for (int k = 0; k < 3; ++k) info->c[k] = 0, info->q0[k] = 0.f;

  const int act0 = recv[0].active;
  if (!act0 || (act0 == 1 && !nz)) return;
  const bool is_greedy = (act0 == 2);
  const int d_lim = is_greedy ? nd_scan : 1;

  int best_d = -1;
  float best_ev = -1.f;
  int32_t best_c[3] = {0, 0, 0};
  float best_q[3] = {0.f, 0.f, 0.f};

  for (int d = 0; d < d_lim; ++d) {
    if (!recv[d].active) continue;
    const float scale = is_greedy ? 1.f : (ctd.inv[d] / nz[0].temperature);
    float Mq = -INFINITY;
    for (int r = 0; r < kRanks; ++r) Mq = fmaxf(Mq, recv[r * nd_scan + d].mq);
    float Zq = 0.f;
    for (int r = 0; r < kRanks; ++r) {
      const TreeTop3Part& p = recv[r * nd_scan + d];
      if (p.zq > 0.f) Zq += p.zq * expf((p.mq - Mq) * scale);
    }
    const float logZq = Mq * scale + logf(fmaxf(Zq, 1e-38f));
    float bsc[3] = {-INFINITY, -INFINITY, -INFINITY};
    int32_t bid[3] = {1 << 30, 1 << 30, 1 << 30};
    float braw[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (int r = 0; r < kRanks; ++r) {
      const TreeTop3Part& p = recv[r * nd_scan + d];
      for (int k = 0; k < 3; ++k) {
        const float sc = p.sc[k];
        const int32_t id = p.id[k];
        const float raw = p.raw[k];
        if (id >= (1 << 30) || id == bid[0] || id == bid[1] || id == bid[2]) continue;
        if (better(sc, id, bsc[0], bid[0])) {
          bsc[2] = bsc[1], bid[2] = bid[1], braw[2] = braw[1];
          bsc[1] = bsc[0], bid[1] = bid[0], braw[1] = braw[0];
          bsc[0] = sc, bid[0] = id, braw[0] = raw;
        } else if (better(sc, id, bsc[1], bid[1])) {
          bsc[2] = bsc[1], bid[2] = bid[1], braw[2] = braw[1];
          bsc[1] = sc, bid[1] = id, braw[1] = raw;
        } else if (better(sc, id, bsc[2], bid[2])) {
          bsc[2] = sc, bid[2] = id, braw[2] = raw;
        }
      }
    }
    if (bid[0] >= (1 << 30) || bid[1] >= (1 << 30) || bid[0] == bid[1]) continue;
    float qd[3] = {0.f, 0.f, 0.f};
    for (int k = 0; k < 3; ++k)
      qd[k] = (bid[k] < (1 << 30) && braw[k] > -INFINITY) ? expf(braw[k] * scale - logZq) : 0.f;

    float ev = qd[1];
    if (is_greedy && surv) {
      const float reach_d = (d == 0) ? 1.f : fminf(1.f, fmaxf(0.f, surv[d - 1]));
      const float s_d = (d == 0) ? fminf(1.f, fmaxf(0.f, surv[0]))
                                 : fminf(1.f, fmaxf(0.f, surv[d] / fmaxf(1e-4f, reach_d)));
      ev = reach_d * w38_5::ytree_calibrated_p1(s_d, qd[0], qd[1]);
      if (d > 0 && ev < min_ev) continue;
    }
    if (best_d < 0 || ev > best_ev) {
      best_d = d;
      best_ev = ev;
      for (int k = 0; k < 3; ++k) best_c[k] = (bid[k] < (1 << 30)) ? bid[k] : 0, best_q[k] = qd[k];
    }
  }
  if (best_d >= 0) {
    info->active = is_greedy ? 2 : 1;
    info->fork_d = best_d;
    for (int k = 0; k < 3; ++k) info->c[k] = best_c[k], info->q0[k] = best_q[k];
  }
}

// Wave 3A + W38-5: extra Markov pass at depth fork_d + 1 + ContStep conditioned on
// Branch-1 token (c[1] for ContStep=0, b1_tok for ContStep=1), reading clean b.logits!
template <bool F8, int ContStep = 0>
__global__ void __launch_bounds__(256)
markov_tree_b1_kernel(const TreeDraftInfo* info, const uint16_t* membed, const uint8_t* mhead, const uint8_t* mscale,
                      const float* logits_all, int nd, float* dl_tree_dst, TreeB1Part* cta, TreeB1Part* out, unsigned* counter,
                      int vbase, const NoiseSamp* nz, const int* start, CoupleTd ctd) {
  __shared__ float e[kMarkov];
  __shared__ TreeB1Part red[8];
  __shared__ bool last;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[F8 ? 4 : 8];
  uint2 ws = make_uint2(0, 0);
  if constexpr (F8) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
    ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc)
      w[kc] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 4096 + kc * 512 + lane * 16));
  }
  pdl_wait();
  const int target_d = (info ? info->fork_d : 0) + 1 + ContStep;
  const bool cont_ok = (ContStep == 0) || (info && info->b1_q_est > 0.f && info->b1_tok >= 0 && info->b1_tok < kVocab);
  if (!info || !info->active || !cont_ok || target_d >= nd || (info->active == 1 && !nz)) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      TreeB1Part z{};
      z.gv = -INFINITY, z.gi = 1 << 30, z.raw = -INFINITY, z.m1 = -INFINITY, z.m2 = -INFINITY, z.m1_id = 1 << 30, z.active = 0;
      *out = z;
    }
    return;
  }
  const int tok = (ContStep == 0) ? info->c[1] : info->b1_tok;
  if (threadIdx.x < kMarkov / 2) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
    e[2 * threadIdx.x] = bf2f(v & 0xFFFF);
    e[2 * threadIdx.x + 1] = bf2f(v >> 16);
  }
  __syncthreads();
  float acc = 0.f;
  const int e0 = (lane & 3) * 8;
  if constexpr (F8) {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
      const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), e[kc * 32 + e0 + i], acc);
    }
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const uint32_t u[4] = {w[kc].x, w[kc].y, w[kc].z, w[kc].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc = fmaf(bf2f(u[i] & 0xFFFF), e[kc * 32 + e0 + 2 * i], acc);
        acc = fmaf(bf2f(u[i] >> 16), e[kc * 32 + e0 + 2 * i + 1], acc);
      }
    }
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  const int row = g * 8 + (lane >> 2);
  const float raw_v = __fadd_rn(logits_all[(size_t)target_d * kVocabRank + row], acc);
  const int id = vbase + row;
  if ((lane & 3) == 0) dl_tree_dst[row] = raw_v;
  const bool is_greedy = (info->active == 2);
  const NoiseSamp sp = (!is_greedy && nz) ? nz[0] : NoiseSamp{};
  const float scale = is_greedy ? 1.f : (ctd.inv[target_d] / sp.temperature);
  float gv = -INFINITY;
  int gi = 1 << 30;
  float graw = -INFINITY;
  float m1 = -INFINITY, m2 = -INFINITY;
  int m1_id = 1 << 30;
  if ((lane & 3) == 0) {
    const uint64_t ysalt = (ContStep == 0) ? 0x7F4A7C159E3779B9ull : 0x517CC1B727220A95ull;
    gv = is_greedy ? raw_v : (raw_v * scale + nz_gumbel(sp.seed ^ ysalt, start[0] + 1 + target_d, id));
    gi = id;
    graw = raw_v;
    m1 = raw_v;
    m1_id = id;
  }
#pragma unroll
  for (int o = 16; o >= 4; o >>= 1) {
    const float ogv = __shfl_xor_sync(0xffffffffu, gv, o);
    const int ogi = __shfl_xor_sync(0xffffffffu, gi, o);
    const float ograw = __shfl_xor_sync(0xffffffffu, graw, o);
    if (better(ogv, ogi, gv, gi)) gv = ogv, gi = ogi, graw = ograw;
    const float om1 = __shfl_xor_sync(0xffffffffu, m1, o);
    const float om2 = __shfl_xor_sync(0xffffffffu, m2, o);
    const int om1i = __shfl_xor_sync(0xffffffffu, m1_id, o);
    if (om1i != m1_id) {
      if (om1 > m1) { m2 = fmaxf(m1, om2); m1 = om1; m1_id = om1i; }
      else { m2 = fmaxf(m2, om1); }
    } else {
      m2 = fmaxf(m2, om2);
    }
  }
  if (lane == 0) red[warp] = TreeB1Part{gv, gi, graw, m1, m2, m1_id, 1, 0.f};
  __syncthreads();
  auto merge_b1 = [](TreeB1Part& dst, const TreeB1Part& src) {
    if (better(src.gv, src.gi, dst.gv, dst.gi)) dst.gv = src.gv, dst.gi = src.gi, dst.raw = src.raw;
    if (src.m1_id != dst.m1_id) {
      if (src.m1 > dst.m1) { dst.m2 = fmaxf(dst.m1, src.m2); dst.m1 = src.m1; dst.m1_id = src.m1_id; }
      else { dst.m2 = fmaxf(dst.m2, src.m1); }
    } else {
      dst.m2 = fmaxf(dst.m2, src.m2);
    }
  };
  if (threadIdx.x == 0) {
    TreeB1Part b = red[0];
    for (int i = 1; i < 8; ++i) merge_b1(b, red[i]);
    cta[blockIdx.x] = b;
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  TreeB1Part b{-INFINITY, 1 << 30, -INFINITY, -INFINITY, -INFINITY, 1 << 30, 1, 0.f};
  for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
    TreeB1Part c;
    c.gv = __ldcg(&cta[i].gv);
    c.gi = __ldcg(&cta[i].gi);
    c.raw = __ldcg(&cta[i].raw);
    c.m1 = __ldcg(&cta[i].m1);
    c.m2 = __ldcg(&cta[i].m2);
    c.m1_id = __ldcg(&cta[i].m1_id);
    c.active = 1;
    merge_b1(b, c);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    TreeB1Part c;
    c.gv = __shfl_xor_sync(0xffffffffu, b.gv, o);
    c.gi = __shfl_xor_sync(0xffffffffu, b.gi, o);
    c.raw = __shfl_xor_sync(0xffffffffu, b.raw, o);
    c.m1 = __shfl_xor_sync(0xffffffffu, b.m1, o);
    c.m2 = __shfl_xor_sync(0xffffffffu, b.m2, o);
    c.m1_id = __shfl_xor_sync(0xffffffffu, b.m1_id, o);
    c.active = 1;
    merge_b1(b, c);
  }
  if (lane == 0) red[warp] = b;
  __syncthreads();
  if (threadIdx.x == 0) {
    TreeB1Part res = red[0];
    for (int i = 1; i < 8; ++i) merge_b1(res, red[i]);
    *out = res;
    *counter = 0;
  }
}

template <int ContStep = 0>
__global__ void __launch_bounds__(32)
tree_b1_merge_kernel(const TreeB1Part* recv, const NoiseSamp* nz, CoupleTd ctd, TreeDraftInfo* info) {
  if (threadIdx.x != 0) return;
  if (!info || !info->active || !recv[0].active || (info->active == 1 && !nz)) {
    if (info) {
      if constexpr (ContStep == 0) info->b1_tok = 0, info->b1_q_est = 0.f;
      else info->b1_tok2 = 0, info->b1_q_est2 = 0.f;
    }
    return;
  }
  TreeB1Part b = recv[0];
  for (int r = 1; r < kRanks; ++r) {
    const TreeB1Part& c = recv[r];
    if (better(c.gv, c.gi, b.gv, b.gi)) b.gv = c.gv, b.gi = c.gi, b.raw = c.raw;
    if (c.m1_id != b.m1_id) {
      if (c.m1 > b.m1) { b.m2 = fmaxf(b.m1, c.m2); b.m1 = c.m1; b.m1_id = c.m1_id; }
      else { b.m2 = fmaxf(b.m2, c.m1); }
    } else {
      b.m2 = fmaxf(b.m2, c.m2);
    }
  }
  const int target_d = info->fork_d + 1 + ContStep;
  const bool is_greedy = (info->active == 2);
  const float scale = is_greedy ? 1.f : (ctd.inv[target_d] / nz[0].temperature);
  const int32_t tok_out = (b.gi < (1 << 30)) ? b.gi : 0;
  float q_est = 0.f;
  if (b.gi < (1 << 30) && b.raw > -INFINITY && b.m1 > -INFINITY) {
    if (b.gi == b.m1_id) {
      const float gap = (b.m2 > -INFINITY) ? (b.m1 - b.m2) * scale : 6.f;
      q_est = 1.f / (1.f + expf(-fminf(fmaxf(gap, -6.f), 6.f)));
    } else {
      const float delta = (b.raw - b.m1) * scale;
      q_est = expf(fmaxf(delta, -10.f)) / (1.f + expf(fmaxf(delta, -10.f)));
    }
  }
  if constexpr (ContStep == 0) info->b1_tok = tok_out, info->b1_q_est = q_est;
  else info->b1_tok2 = tok_out, info->b1_q_est2 = q_est;
}

// Wide single-read FP8 Markov kernel: 505 CTAs read mhead/mscale ONCE per chunk of <= kMarkovChunk entries
// (41.5 KB static smem <= 48 KB; 1 launch for n<=72, 2 L2-hit passes for 73..96), skipping dead dl write.
constexpr int kMarkovChunk = 64;
__global__ void __launch_bounds__(256) markov_wide_kernel(int j, int q0, int m, const int* ids, const Cand* gcand,
                                                          const uint16_t* membed, const uint8_t* mhead,
                                                          const uint8_t* mscale, const float* logits,
                                                          uint16_t* emb, Cand* cta, Cand* cand,
                                                          unsigned* counter, int vbase, const int* ent,
                                                          const NoiseSamp* nz, const int* start, CoupleTd ctd,
                                                          uint16_t* q_bf16 = nullptr, uint8_t* q_valid = nullptr) {
  __shared__ __align__(16) uint16_t s_emb[kMarkovChunk][kMarkov];
  __shared__ Cand s_red[kMarkovChunk][8];
  __shared__ bool last;
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  pdl_wait();
  const int total_u32 = m * (kMarkov / 2);
  for (int idx = tid; idx < total_u32; idx += 256) {
    const int lq = idx / (kMarkov / 2);
    const int q = q0 + lq;
    const int k2 = idx % (kMarkov / 2);
    const int en = ent[q];
    const int tok = j == 0 ? ids[8 * en] : gcand[(j - 1) * kCandStride + q].id;
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[k2];
    reinterpret_cast<uint32_t*>(s_emb[lq])[k2] = v;
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + (size_t)(q * g_ndb + j) * kMarkov)[k2] = v;
  }
  __syncthreads();
  const int e0 = (lane & 3) * 8;
  const int row = g * 8 + (lane >> 2);
  const int id_base = vbase + row;
  float scs[8];
#pragma unroll
  for (int kc = 0; kc < 8; ++kc)
    scs[kc] = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
  for (int lq = 0; lq < m; ++lq) {
    const int q = q0 + lq;
    const int jr = q * g_ndb + j;
    const uint16_t* eq = s_emb[lq];
    float acc = 0.f;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const float sc = scs[kc];
      const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
      const uint4 ev = *reinterpret_cast<const uint4*>(eq + kc * 32 + e0);
      const uint32_t ew[4] = {ev.x, ev.y, ev.z, ev.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float eb = bf2f((uint16_t)((ew[i >> 1] >> (16 * (i & 1))) & 0xffffu));
        acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), eb, acc);
      }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    float v = __fadd_rn(logits[(size_t)jr * kVocabRank + row], acc);
    int id = id_base;
    if (j == 0 && blockIdx.x == 0 && tid == 0 && q_valid) q_valid[ent[q]] = (uint8_t)g_ndb;
    if (nz) {
      const int en = ent[q];
      const NoiseSamp sp = nz[en];
      if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && (lane & 3) == 0) {
        float v_q = v;
        if (q_bf16 && (sp.top_k & kNoiseMaximal)) {
          const uint16_t vb = f2bf(v_q);
          q_bf16[(size_t)(en * kDraft + j) * kVocabRank + row] = vb;
          v_q = bf2f(vb);
        }
        v = v_q * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[en] + 1 + j, id);
      }
    }
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oid = __shfl_xor_sync(0xffffffffu, id, o);
      if (better(ov, oid, v, id)) v = ov, id = oid;
    }
    if (lane == 0) s_red[lq][warp] = {v, id};
  }
  __syncthreads();
  if (tid < m) {
    Cand b = s_red[tid][0];
#pragma unroll
    for (int i = 1; i < 8; ++i)
      if (better(s_red[tid][i].v, s_red[tid][i].id, b.v, b.id)) b = s_red[tid][i];
    cta[(q0 + tid) * kMarkovCtas + blockIdx.x] = b;
  }
  __syncthreads();
  __threadfence();
  if (tid == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int lq = warp; lq < m; lq += 8) {
    const int q = q0 + lq;
    Cand b{-INFINITY, 1 << 30};
    const Cand* cq = cta + q * kMarkovCtas;
    for (int i = lane; i < (int)gridDim.x; i += 32) {
      const float cv = __ldcg(&cq[i].v);
      const int ci = __ldcg(&cq[i].id);
      if (better(cv, ci, b.v, b.id)) b = {cv, ci};
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
      const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
      if (better(ov, oid, b.v, b.id)) b = {ov, oid};
    }
    if (lane == 0) cand[j * kCandStride + q] = b;
  }
  __syncthreads();
  if (tid == 0) *counter = 0;
}

// E05: Fused single-read FP8 Wide Markov + clean (m1, m2, sumexp) confidence statistics kernel.
// Reads mhead/mscale ONCE per chunk of <= kMarkovCfChunk entries (~21 KB static SMEM), computes
// bit-identical (Gumbel-coupled when nz!=nullptr) Cand argmax AND exact clean (m1, m2, sumexp)
// for cf_mlp_batch_kernel with ZERO b.bdl traffic and ZERO cf_scan_batch_kernel launches.
struct CfStat {
  float m1, m2, se, pad;
};
__device__ __forceinline__ CfStat merge_cfstat(CfStat a, CfStat b) {
  const float nm = fmaxf(a.m1, b.m1);
  const float sa = (a.m1 > -INFINITY) ? (a.se * expf(a.m1 - nm)) : 0.f;
  const float sb = (b.m1 > -INFINITY) ? (b.se * expf(b.m1 - nm)) : 0.f;
  float m1, m2;
  if (a.m1 >= b.m1) {
    m1 = a.m1;
    m2 = fmaxf(a.m2, b.m1);
  } else {
    m1 = b.m1;
    m2 = fmaxf(b.m2, a.m1);
  }
  return CfStat{m1, m2, sa + sb, 0.f};
}
__device__ __forceinline__ CfStat shfl_xor_cfstat(CfStat a, int o) {
  return CfStat{__shfl_xor_sync(0xffffffffu, a.m1, o), __shfl_xor_sync(0xffffffffu, a.m2, o),
                __shfl_xor_sync(0xffffffffu, a.se, o), 0.f};
}

// Wave 28B: Fused single-read FP8 Solo Markov + clean (m1, m2, sumexp) confidence stats for j < kCfD.
// Preserves FP32 dl[] writes for MV2 and exact Gumbel-coupled Cand argmax; skips CfStat work for dead depths j >= kCfD.
template <bool DO_CF>
__global__ void __launch_bounds__(256) markov_solo_cf_kernel(int j, const int* ids, const Cand* gcand,
                                                             const int* forced, const uint16_t* membed,
                                                             const uint8_t* mhead, const uint8_t* mscale,
                                                             const float* logits, float* dl, uint16_t* emb,
                                                             Cand* cta, CfStat* cta_cf, Cand* cand, float* cf_rec,
                                                             unsigned* counter, int vbase, const NoiseSamp* nz,
                                                             const int* start, CoupleTd ctd, uint8_t* q_valid) {
  __shared__ float e[kMarkov];
  __shared__ Cand red[8];
  __shared__ CfStat cf_red[8];
  __shared__ bool last;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  pdl_wait();
  const int tok = forced ? forced[j] : j == 0 ? ids[0] : gcand[j - 1].id;
  if (threadIdx.x < kMarkov / 2) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
    e[2 * threadIdx.x] = bf2f(v & 0xFFFF);
    e[2 * threadIdx.x + 1] = bf2f(v >> 16);
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + j * kMarkov)[threadIdx.x] = v;
  }
  __syncthreads();
  float acc = 0.f;
  const int e0 = (lane & 3) * 8;
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
    const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), e[kc * 32 + e0 + i], acc);
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  const int row = g * 8 + (lane >> 2);
  const float v_raw = __fadd_rn(logits[(size_t)j * kVocabRank + row], acc);
  const bool owner = (lane & 3) == 0;
  if (owner) dl[(size_t)j * kVocabRank + row] = v_raw;
  int id = vbase + row;
  if (j == 0 && blockIdx.x == 0 && threadIdx.x == 0 && q_valid) q_valid[0] = (uint8_t)g_nd1;
  float v = v_raw;
  if (nz) {
    const NoiseSamp sp = nz[0];
    if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && owner)
      v = v_raw * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[0] + 1 + j, id);
  }
#pragma unroll
  for (int o = 16; o >= 4; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, id, o);
    if (better(ov, oid, v, id)) v = ov, id = oid;
  }
  if (lane == 0) red[warp] = {v, id};
  if constexpr (DO_CF) {
    float wm1 = owner ? v_raw : -INFINITY;
    float wm2 = -INFINITY;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      const float om1 = __shfl_xor_sync(0xffffffffu, wm1, o);
      const float om2 = __shfl_xor_sync(0xffffffffu, wm2, o);
      if (om1 > wm1) {
        wm2 = fmaxf(wm1, om2);
        wm1 = om1;
      } else {
        wm2 = fmaxf(wm2, om1);
      }
    }
    const float wmax = __shfl_sync(0xffffffffu, wm1, 0);
    float wse = (owner && wmax > -INFINITY) ? expf(v_raw - wmax) : 0.f;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) wse += __shfl_xor_sync(0xffffffffu, wse, o);
    if (lane == 0) cf_red[warp] = CfStat{wm1, wm2, wse, 0.f};
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    Cand b = red[0];
    for (int i = 1; i < 8; ++i)
      if (better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
    cta[blockIdx.x] = b;
    if constexpr (DO_CF) {
      CfStat cb = cf_red[0];
      for (int i = 1; i < 8; ++i) cb = merge_cfstat(cb, cf_red[i]);
      cta_cf[blockIdx.x] = cb;
    }
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  Cand b{-INFINITY, 1 << 30};
  CfStat cb{-INFINITY, -INFINITY, 0.f, 0.f};
  for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
    const float cv = __ldcg(&cta[i].v);
    const int ci = __ldcg(&cta[i].id);
    if (better(cv, ci, b.v, b.id)) b = {cv, ci};
    if constexpr (DO_CF) {
      const uint4 cw = __ldcg(reinterpret_cast<const uint4*>(&cta_cf[i]));
      cb = merge_cfstat(cb, CfStat{__uint_as_float(cw.x), __uint_as_float(cw.y), __uint_as_float(cw.z), 0.f});
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
    if (better(ov, oid, b.v, b.id)) b = {ov, oid};
    if constexpr (DO_CF) cb = merge_cfstat(cb, shfl_xor_cfstat(cb, o));
  }
  if (lane == 0) {
    red[warp] = b;
    if constexpr (DO_CF) cf_red[warp] = cb;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 8; ++i)
      if (better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
    cand[j] = b;
    if constexpr (DO_CF) {
      CfStat fc = cf_red[0];
      for (int i = 1; i < 8; ++i) fc = merge_cfstat(fc, cf_red[i]);
      cf_rec[j * 4 + 0] = fc.m1;
      cf_rec[j * 4 + 1] = fc.m2;
      cf_rec[j * 4 + 2] = fc.se;
      cf_rec[j * 4 + 3] = 0.f;
    }
    *counter = 0;
  }
}

constexpr int kMarkovCfChunk = 32;
__global__ void __launch_bounds__(256) markov_wide_cf_kernel(int j, int q0, int m, const int* ids, const Cand* gcand,
                                                             const uint16_t* membed, const uint8_t* mhead,
                                                             const uint8_t* mscale, const float* logits,
                                                             uint16_t* emb, Cand* cta, CfStat* cta_cf, Cand* cand,
                                                             float* cf_rec, unsigned* counter, int vbase,
                                                             const int* ent, const NoiseSamp* nz, const int* start,
                                                             CoupleTd ctd, uint16_t* q_bf16 = nullptr,
                                                             uint8_t* q_valid = nullptr) {
  __shared__ __align__(16) uint16_t s_emb[kMarkovCfChunk][kMarkov];
  __shared__ Cand s_red[kMarkovCfChunk][8];
  __shared__ CfStat s_cf[kMarkovCfChunk][8];
  __shared__ bool last;
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  pdl_wait();
  const int total_u32 = m * (kMarkov / 2);
  for (int idx = tid; idx < total_u32; idx += 256) {
    const int lq = idx / (kMarkov / 2);
    const int q = q0 + lq;
    const int k2 = idx % (kMarkov / 2);
    const int en = ent[q];
    const int tok = j == 0 ? ids[8 * en] : gcand[(j - 1) * kCandStride + q].id;
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[k2];
    reinterpret_cast<uint32_t*>(s_emb[lq])[k2] = v;
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + (size_t)(q * g_ndb + j) * kMarkov)[k2] = v;
  }
  __syncthreads();
  const int e0 = (lane & 3) * 8;
  const int row = g * 8 + (lane >> 2);
  const int id_base = vbase + row;
  const bool owner = (lane & 3) == 0;
  float scs[8];
#pragma unroll
  for (int kc = 0; kc < 8; ++kc)
    scs[kc] = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
  for (int lq = 0; lq < m; ++lq) {
    const int q = q0 + lq;
    const int jr = q * g_ndb + j;
    const uint16_t* eq = s_emb[lq];
    float acc = 0.f;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const float sc = scs[kc];
      const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
      const uint4 ev = *reinterpret_cast<const uint4*>(eq + kc * 32 + e0);
      const uint32_t ew[4] = {ev.x, ev.y, ev.z, ev.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float eb = bf2f((uint16_t)((ew[i >> 1] >> (16 * (i & 1))) & 0xffffu));
        acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), eb, acc);
      }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    const float v_clean = __fadd_rn(logits[(size_t)jr * kVocabRank + row], acc);
    // Track 1: clean (m1, m2, sumexp) across the 8 owner lanes of this warp (0..28 stride 4).
    float cm1 = owner ? v_clean : -INFINITY;
    float cm2 = -INFINITY;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      const float om1 = __shfl_xor_sync(0xffffffffu, cm1, o);
      const float om2 = __shfl_xor_sync(0xffffffffu, cm2, o);
      if (om1 > cm1) { cm2 = fmaxf(cm1, om2); cm1 = om1; }
      else cm2 = fmaxf(cm2, om1);
    }
    const float wmax = __shfl_sync(0xffffffffu, cm1, 0);
    float cse = (owner && wmax > -INFINITY) ? expf(v_clean - wmax) : 0.f;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) cse += __shfl_xor_sync(0xffffffffu, cse, o);
    // Track 2: exact draft token selection (noisy when Gumbel-coupled; BF16-exact q store for Maximal Verify).
    float v = v_clean;
    int id = id_base;
    if (j == 0 && blockIdx.x == 0 && tid == 0 && q_valid) q_valid[ent[q]] = (uint8_t)g_ndb;
    if (nz) {
      const int en = ent[q];
      const NoiseSamp sp = nz[en];
      if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && owner) {
        float v_q = v;
        if (q_bf16 && (sp.top_k & kNoiseMaximal)) {
          const uint16_t vb = f2bf(v_q);
          q_bf16[(size_t)(en * kDraft + j) * kVocabRank + row] = vb;
          v_q = bf2f(vb);
        }
        v = v_q * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[en] + 1 + j, id);
      }
    }
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oid = __shfl_xor_sync(0xffffffffu, id, o);
      if (better(ov, oid, v, id)) v = ov, id = oid;
    }
    if (lane == 0) {
      s_red[lq][warp] = {v, id};
      s_cf[lq][warp] = {cm1, cm2, cse, 0.f};
    }
  }
  __syncthreads();
  if (tid < m) {
    Cand b = s_red[tid][0];
    CfStat cf = s_cf[tid][0];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
      if (better(s_red[tid][i].v, s_red[tid][i].id, b.v, b.id)) b = s_red[tid][i];
      cf = merge_cfstat(cf, s_cf[tid][i]);
    }
    const int idx_cta = (q0 + tid) * kMarkovCtas + blockIdx.x;
    cta[idx_cta] = b;
    cta_cf[idx_cta] = cf;
  }
  __syncthreads();
  __threadfence();
  if (tid == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int lq = warp; lq < m; lq += 8) {
    const int q = q0 + lq;
    Cand b{-INFINITY, 1 << 30};
    CfStat cf{-INFINITY, -INFINITY, 0.f, 0.f};
    const Cand* cq = cta + q * kMarkovCtas;
    const CfStat* fq = cta_cf + q * kMarkovCtas;
    for (int i = lane; i < (int)gridDim.x; i += 32) {
      const float cv = __ldcg(&cq[i].v);
      const int ci = __ldcg(&cq[i].id);
      if (better(cv, ci, b.v, b.id)) b = {cv, ci};
      const uint4 fw = __ldcg(reinterpret_cast<const uint4*>(&fq[i]));
      cf = merge_cfstat(cf, CfStat{__uint_as_float(fw.x), __uint_as_float(fw.y), __uint_as_float(fw.z), 0.f});
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
      const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
      if (better(ov, oid, b.v, b.id)) b = {ov, oid};
      cf = merge_cfstat(cf, shfl_xor_cfstat(cf, o));
    }
    if (lane == 0) {
      cand[j * kCandStride + q] = b;
      const int jr = q * g_ndb + j;
      cf_rec[4 * jr] = cf.m1;
      cf_rec[4 * jr + 1] = cf.m2;
      cf_rec[4 * jr + 2] = cf.se;
      cf_rec[4 * jr + 3] = 0.f;
    }
  }
  __syncthreads();
  if (tid == 0) *counter = 0;
}

// DSGB10_MARKOV_WIDE_4CTA=1|3: low-register / high-occupancy sibling of markov_wide_cf_kernel.
// Decodes sc on-the-fly from ws (drops float scs[8] = -8 live regs), stores compact 12B CfStat3
// in SMEM (10,753 B static / 11,777 B total for kChunk=16 -> fits 4 CTAs/SM even in 48 KiB SMEM
// carveout), and targets 4 CTAs/SM (<16, 4>) or 3 CTAs/SM (<32, 3>). 0-ULP bit-identical.
struct CfStat3 {
  float m1, m2, se;
};
constexpr int kMarkovCfChunkFast = 16;
// DSGB10_MARKOV_CF_CHUNK64=1: 64-entry chunk instantiation <64, 2> for p.n > 32 (single 49.6 MB mhead read at C64).
// Static SMEM: s_emb[64][256]*2 (32,768 B) + s_red[64][8]*8 (4,096 B) + s_cf[64][8]*12 (6,144 B) + last (1 B)
//   = 43,009 B (42.0 KiB <= 48 KiB static limit; +1 KiB driver = 44,033 B -> 2 CTAs/SM = 88,066 B <= 99 KiB on GB10).
// 0-ULP bit-identical to markov_wide_cf_kernel; kMinBlocks=2 allows <= 128 regs/thread (~80 actual -> 0 spills).
constexpr int kMarkovCfChunk64 = 64;
template <int kChunk, int kMinBlocks>
__global__ void __launch_bounds__(256, kMinBlocks)
    markov_wide_cf_kernel_fast(int j, int q0, int m, const int* ids, const Cand* gcand, const uint16_t* membed,
                               const uint8_t* mhead, const uint8_t* mscale, const float* logits, uint16_t* emb,
                               Cand* cta, CfStat* cta_cf, Cand* cand, float* cf_rec, unsigned* counter, int vbase,
                               const int* ent, const NoiseSamp* nz, const int* start, CoupleTd ctd,
                               uint16_t* q_bf16 = nullptr, uint8_t* q_valid = nullptr) {
  __shared__ __align__(16) uint16_t s_emb[kChunk][kMarkov];
  __shared__ Cand s_red[kChunk][8];
  __shared__ CfStat3 s_cf[kChunk][8];
  __shared__ bool last;
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  pdl_wait();
  const int total_u32 = m * (kMarkov / 2);
  for (int idx = tid; idx < total_u32; idx += 256) {
    const int lq = idx / (kMarkov / 2);
    const int q = q0 + lq;
    const int k2 = idx % (kMarkov / 2);
    const int en = ent[q];
    const int tok = j == 0 ? ids[8 * en] : gcand[(j - 1) * kCandStride + q].id;
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[k2];
    reinterpret_cast<uint32_t*>(s_emb[lq])[k2] = v;
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + (size_t)(q * g_ndb + j) * kMarkov)[k2] = v;
  }
  __syncthreads();
  const int e0 = (lane & 3) * 8;
  const int row = g * 8 + (lane >> 2);
  const int id_base = vbase + row;
  const bool owner = (lane & 3) == 0;
  for (int lq = 0; lq < m; ++lq) {
    const int q = q0 + lq;
    const int jr = q * g_ndb + j;
    const uint16_t* eq = s_emb[lq];
    float acc = 0.f;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
      const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
      const uint4 ev = *reinterpret_cast<const uint4*>(eq + kc * 32 + e0);
      const uint32_t ew[4] = {ev.x, ev.y, ev.z, ev.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float eb = bf2f((uint16_t)((ew[i >> 1] >> (16 * (i & 1))) & 0xffffu));
        acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), eb, acc);
      }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    const float v_clean = __fadd_rn(logits[(size_t)jr * kVocabRank + row], acc);
    // Track 1: clean (m1, m2, sumexp) across the 8 owner lanes of this warp (0..28 stride 4).
    float cm1 = owner ? v_clean : -INFINITY;
    float cm2 = -INFINITY;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      const float om1 = __shfl_xor_sync(0xffffffffu, cm1, o);
      const float om2 = __shfl_xor_sync(0xffffffffu, cm2, o);
      if (om1 > cm1) { cm2 = fmaxf(cm1, om2); cm1 = om1; }
      else cm2 = fmaxf(cm2, om1);
    }
    const float wmax = __shfl_sync(0xffffffffu, cm1, 0);
    float cse = (owner && wmax > -INFINITY) ? expf(v_clean - wmax) : 0.f;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) cse += __shfl_xor_sync(0xffffffffu, cse, o);
    // Track 2: exact draft token selection (noisy when Gumbel-coupled; BF16-exact q store for Maximal Verify).
    float v = v_clean;
    int id = id_base;
    if (j == 0 && blockIdx.x == 0 && tid == 0 && q_valid) q_valid[ent[q]] = (uint8_t)g_ndb;
    if (nz) {
      const int en = ent[q];
      const NoiseSamp sp = nz[en];
      if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && owner) {
        float v_q = v;
        if (q_bf16 && (sp.top_k & kNoiseMaximal)) {
          const uint16_t vb = f2bf(v_q);
          q_bf16[(size_t)(en * kDraft + j) * kVocabRank + row] = vb;
          v_q = bf2f(vb);
        }
        v = v_q * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[en] + 1 + j, id);
      }
    }
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oid = __shfl_xor_sync(0xffffffffu, id, o);
      if (better(ov, oid, v, id)) v = ov, id = oid;
    }
    if (lane == 0) {
      s_red[lq][warp] = {v, id};
      s_cf[lq][warp] = {cm1, cm2, cse};
    }
  }
  __syncthreads();
  if (tid < m) {
    Cand b = s_red[tid][0];
    CfStat cf{s_cf[tid][0].m1, s_cf[tid][0].m2, s_cf[tid][0].se, 0.f};
#pragma unroll
    for (int i = 1; i < 8; ++i) {
      if (better(s_red[tid][i].v, s_red[tid][i].id, b.v, b.id)) b = s_red[tid][i];
      cf = merge_cfstat(cf, CfStat{s_cf[tid][i].m1, s_cf[tid][i].m2, s_cf[tid][i].se, 0.f});
    }
    const int idx_cta = (q0 + tid) * kMarkovCtas + blockIdx.x;
    cta[idx_cta] = b;
    cta_cf[idx_cta] = cf;
  }
  __syncthreads();
  __threadfence();
  if (tid == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int lq = warp; lq < m; lq += 8) {
    const int q = q0 + lq;
    Cand b{-INFINITY, 1 << 30};
    CfStat cf{-INFINITY, -INFINITY, 0.f, 0.f};
    const Cand* cq = cta + q * kMarkovCtas;
    const CfStat* fq = cta_cf + q * kMarkovCtas;
    for (int i = lane; i < (int)gridDim.x; i += 32) {
      const float cv = __ldcg(&cq[i].v);
      const int ci = __ldcg(&cq[i].id);
      if (better(cv, ci, b.v, b.id)) b = {cv, ci};
      const uint4 fw = __ldcg(reinterpret_cast<const uint4*>(&fq[i]));
      cf = merge_cfstat(cf, CfStat{__uint_as_float(fw.x), __uint_as_float(fw.y), __uint_as_float(fw.z), 0.f});
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
      const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
      if (better(ov, oid, b.v, b.id)) b = {ov, oid};
      cf = merge_cfstat(cf, shfl_xor_cfstat(cf, o));
    }
    if (lane == 0) {
      cand[j * kCandStride + q] = b;
      const int jr = q * g_ndb + j;
      cf_rec[4 * jr] = cf.m1;
      cf_rec[4 * jr + 1] = cf.m2;
      cf_rec[4 * jr + 2] = cf.se;
      cf_rec[4 * jr + 3] = 0.f;
    }
  }
  __syncthreads();
  if (tid == 0) *counter = 0;
}
// end markov_wide_cf_kernel_fast


__device__ __forceinline__ Cand2 add_cand2(Cand2 b, float v, int id) {
  if (better(v, id, b.v1, b.id1)) {
    b.v2 = b.v1; b.id2 = b.id1;
    b.v1 = v; b.id1 = id;
  } else if (id != b.id1 && better(v, id, b.v2, b.id2)) {
    b.v2 = v; b.id2 = id;
  }
  return b;
}
__device__ __forceinline__ Cand2 merge_cand2(Cand2 a, Cand2 b) {
  a = add_cand2(a, b.v1, b.id1);
  if (b.id2 < (1 << 30)) a = add_cand2(a, b.v2, b.id2);
  return a;
}
__device__ __forceinline__ Cand2 shfl_cand2(Cand2 a, int o) {
  Cand2 b;
  b.v1 = __shfl_xor_sync(0xffffffffu, a.v1, o);
  b.v2 = __shfl_xor_sync(0xffffffffu, a.v2, o);
  b.id1 = __shfl_xor_sync(0xffffffffu, a.id1, o);
  b.id2 = __shfl_xor_sync(0xffffffffu, a.id2, o);
  return b;
}
__device__ __forceinline__ int pick_top8(const Cand2* raw4, const Cand2& gc, const NoiseSamp* nz, int en, int pos,
                                         Top2Cfg cfg) {
  if (!cfg.on || !nz || gc.id2 >= kVocab || gc.id2 < 0) return gc.id1;
  const NoiseSamp sp = nz[en];
  if (!(sp.temperature > 0.f) || sp.top_k <= 0 || !(sp.top_k & kNoiseGumbel)) return gc.id1;
  const float d2 = gc.v1 - gc.v2;
  const bool p10 = sp.top_p >= 1.f;
  const float dmax = p10 ? cfg.dmax_p10 : cfg.dmax_p95;
  if (!(d2 < dmax)) return gc.id1;
  const float a = p10 ? cfg.a_p10 : cfg.a_p95;
  const float b = p10 ? cfg.b_p10 : cfg.b_p95;
  const float invT = 1.f / sp.temperature;
  const float g0 = nz_gumbel(sp.seed, pos, gc.id1);
  int best_id = gc.id1;
  float best_margin = b * invT;
  if (!raw4) {
    const float g2 = nz_gumbel(sp.seed, pos, gc.id2);
    return (g2 - g0) > (a * d2 + b) * invT ? gc.id2 : gc.id1;
  }
#pragma unroll
  for (int k = 0; k < kRanks; ++k) {
    const Cand2 r = raw4[k];
    const float vs[2] = {r.v1, r.v2};
    const int ids[2] = {r.id1, r.id2};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int cid = ids[i];
      if (cid == gc.id1 || cid < 0 || cid >= kVocab) continue;
      const float dc = gc.v1 - vs[i];
      if (!(dc < dmax)) continue;
      const float gc_n = nz_gumbel(sp.seed, pos, cid);
      const float m = (gc_n - g0) - a * dc * invT;
      if (m > best_margin) { best_margin = m; best_id = cid; }
    }
  }
  return best_id;
}


__device__ __forceinline__ uint32_t pack_pkt_ids(int lid1, int lid2) {
  const uint32_t v1 = (lid1 >= 0 && lid1 < kVocabRank) ? ((1u << 30) | (uint32_t)lid1) : 0u;
  const uint32_t v2 = (lid2 >= 0 && lid2 < kVocabRank) ? ((1u << 31) | ((uint32_t)lid2 << 15)) : 0u;
  return v1 | v2;
}
__device__ __forceinline__ int pkt_id1(uint32_t pk) { return (pk & (1u << 30)) ? (int)(pk & 0x7FFFu) : (1 << 30); }
__device__ __forceinline__ int pkt_id2(uint32_t pk) { return (pk & (1u << 31)) ? (int)((pk >> 15) & 0x7FFFu) : (1 << 30); }

__device__ __forceinline__ MarkovPkt merge_pkt(MarkovPkt a, MarkovPkt b) {
  const float nm = fmaxf(a.v1, b.v1);
  const float sa = (a.v1 > -INFINITY) ? (a.sumexp * expf(a.v1 - nm)) : 0.f;
  const float sb = (b.v1 > -INFINITY) ? (b.sumexp * expf(b.v1 - nm)) : 0.f;
  const float se = sa + sb;
  int ai1 = pkt_id1(a.packed), ai2 = pkt_id2(a.packed);
  int bi1 = pkt_id1(b.packed), bi2 = pkt_id2(b.packed);
  float av1 = a.v1, av2 = a.v2, bv1 = b.v1, bv2 = b.v2;
  if (better(bv1, bi1, av1, ai1)) {
    float tv1 = av1, tv2 = av2; int ti1 = ai1, ti2 = ai2;
    av1 = bv1, av2 = bv2, ai1 = bi1, ai2 = bi2;
    bv1 = tv1, bv2 = tv2, bi1 = ti1, bi2 = ti2;
  }
  if (bi1 != ai1 && better(bv1, bi1, av2, ai2)) av2 = bv1, ai2 = bi1;
  if (bi2 != ai1 && better(bv2, bi2, av2, ai2)) av2 = bv2, ai2 = bi2;
  return MarkovPkt{av1, av2, se, pack_pkt_ids(ai1, ai2)};
}
__device__ __forceinline__ MarkovPkt shfl_xor_pkt(MarkovPkt a, int o) {
  MarkovPkt b;
  b.v1 = __shfl_xor_sync(0xffffffffu, a.v1, o);
  b.v2 = __shfl_xor_sync(0xffffffffu, a.v2, o);
  b.sumexp = __shfl_xor_sync(0xffffffffu, a.sumexp, o);
  b.packed = __shfl_xor_sync(0xffffffffu, a.packed, o);
  return b;
}

__global__ void __launch_bounds__(256) markov_pkt_kernel(int j, const int* ids, const Cand2* gcand, const int* forced,
                                                         const uint16_t* membed, const uint8_t* mhead,
                                                         const uint8_t* mscale, const float* logits, uint16_t* emb,
                                                         MarkovPkt* cta, MarkovPkt* pkt_out, unsigned* counter,
                                                         const int* start, const NoiseSamp* t2_nz, Top2Cfg t2) {
  __shared__ float e[kMarkov];
  __shared__ MarkovPkt red[8];
  __shared__ bool last;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  pdl_wait();
  const int tok = forced ? forced[j]
                         : j == 0 ? ids[0]
                                  : pick_top8(nullptr, gcand[j - 1], t2_nz, 0, start ? start[0] + j : 0, t2);
  if (threadIdx.x < kMarkov / 2) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
    e[2 * threadIdx.x] = bf2f(v & 0xFFFF);
    e[2 * threadIdx.x + 1] = bf2f(v >> 16);
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + j * kMarkov)[threadIdx.x] = v;
  }
  __syncthreads();
  float acc = 0.f;
  const int e0 = (lane & 3) * 8;
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
    const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), e[kc * 32 + e0 + i], acc);
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  const int row = g * 8 + (lane >> 2);
  const float v = __fadd_rn(logits[(size_t)j * kVocabRank + row], acc);
  const bool owner = (lane & 3) == 0;
  Cand2 cur = owner ? Cand2{v, -INFINITY, row, 1 << 30} : Cand2{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
#pragma unroll
  for (int o = 16; o >= 4; o >>= 1) cur = merge_cand2(cur, shfl_cand2(cur, o));
  const float wmax = __shfl_sync(0xffffffffu, cur.v1, 0);
  float se = (owner && wmax > -INFINITY) ? expf(v - wmax) : 0.f;
#pragma unroll
  for (int o = 16; o >= 4; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
  if (lane == 0) red[warp] = MarkovPkt{cur.v1, cur.v2, se, pack_pkt_ids(cur.id1, cur.id2)};
  __syncthreads();
  if (threadIdx.x == 0) {
    MarkovPkt b = red[0];
    for (int i = 1; i < 8; ++i) b = merge_pkt(b, red[i]);
    cta[blockIdx.x] = b;
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  MarkovPkt b{-INFINITY, -INFINITY, 0.f, 0u};
  for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
    const uint4 cw = __ldcg(reinterpret_cast<const uint4*>(&cta[i]));
    b = merge_pkt(b, MarkovPkt{__uint_as_float(cw.x), __uint_as_float(cw.y), __uint_as_float(cw.z), cw.w});
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) b = merge_pkt(b, shfl_xor_pkt(b, o));
  if (lane == 0) red[warp] = b;
  __syncthreads();
  if (threadIdx.x == 0) {
    b = red[0];
    for (int i = 1; i < 8; ++i) b = merge_pkt(b, red[i]);
    pkt_out[j] = b;
    *counter = 0;
  }
}

template <bool F8, bool BATCH>
__global__ void __launch_bounds__(256) markov_top2_kernel(int j, const int* ids, const Cand2* gcand, const Cand2* graw4,
                                                          const int* forced, const uint16_t* membed,
                                                          const uint8_t* mhead, const uint8_t* mscale,
                                                          const float* logits, float* dl, float* bias_out,
                                                          uint16_t* emb, Cand2* cta, Cand2* cand, unsigned* counter,
                                                          int vbase, const int* ent, const NoiseSamp* top2_nz,
                                                          const int* start, Top2Cfg top2_cfg) {
  __shared__ float e[kMarkov];
  __shared__ Cand2 red[8];
  __shared__ bool last;
  pdl_trigger();
  const int q = BATCH ? blockIdx.y : 0, en = BATCH ? ent[q] : 0;
  const int cs = BATCH ? kCandStride : 1;
  const int jr = BATCH ? q * g_ndb + j : j;
  if constexpr (BATCH) {
    ids += 8 * en;
    cta += q * kMarkovCtas;
    counter += q;
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = blockIdx.x * 8 + warp;
  uint4 w[F8 ? 4 : 8];
  uint2 ws{};
  if constexpr (F8) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
    ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc)
      w[kc] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 4096 + kc * 512 + lane * 16));
  }
  pdl_wait();
  const int tok = forced ? forced[j]
                         : j == 0 ? ids[0]
                                  : pick_top8(graw4 ? graw4 + ((j - 1) * cs + q) * kRanks : nullptr,
                                              gcand[(j - 1) * cs + q], top2_nz, en, start[en] + j, top2_cfg);
  if (threadIdx.x < kMarkov / 2) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
    e[2 * threadIdx.x] = bf2f(v & 0xFFFF);
    e[2 * threadIdx.x + 1] = bf2f(v >> 16);
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + jr * kMarkov)[threadIdx.x] = v;
  }
  __syncthreads();
  float acc = 0.f;
  const int e0 = (lane & 3) * 8;
  if constexpr (F8) {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
      const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), e[kc * 32 + e0 + i], acc);
    }
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const uint32_t u[4] = {w[kc].x, w[kc].y, w[kc].z, w[kc].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc = fmaf(bf2f(u[i] & 0xFFFF), e[kc * 32 + e0 + 2 * i], acc);
        acc = fmaf(bf2f(u[i] >> 16), e[kc * 32 + e0 + 2 * i + 1], acc);
      }
    }
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  const int row = g * 8 + (lane >> 2);
  const float v = __fadd_rn(logits[(size_t)jr * kVocabRank + row], acc);
  if ((lane & 3) == 0) {
    dl[(size_t)jr * kVocabRank + row] = v;
    if (bias_out) bias_out[(size_t)jr * kVocabRank + row] = acc;
  }
  Cand2 c2{(lane & 3) == 0 ? v : -INFINITY, -INFINITY, (lane & 3) == 0 ? (vbase + row) : (1 << 30), 1 << 30};
#pragma unroll
  for (int o = 16; o >= 4; o >>= 1) c2 = merge_cand2(c2, shfl_cand2(c2, o));
  if (lane == 0) red[warp] = c2;
  __syncthreads();
  if (threadIdx.x == 0) {
    Cand2 b = red[0];
    for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
    cta[blockIdx.x] = b;
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  Cand2 b{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
  for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
    const uint4 u = *reinterpret_cast<const uint4*>(&cta[i]);
    Cand2 ci{__uint_as_float(u.x), __uint_as_float(u.y), (int)u.z, (int)u.w};
    b = merge_cand2(b, ci);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) b = merge_cand2(b, shfl_cand2(b, o));
  if (lane == 0) red[warp] = b;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 8; ++i) b = merge_cand2(b, red[i]);
    cand[j * cs + q] = b;
    *counter = 0;
  }
}

__global__ void __launch_bounds__(256) markov_wide_top2_kernel(int j, int q0, int m, const int* ids, const Cand2* gcand,
                                                               const Cand2* graw4, const uint16_t* membed,
                                                               const uint8_t* mhead, const uint8_t* mscale,
                                                               const float* logits, uint16_t* emb, Cand2* cta,
                                                               Cand2* cand, unsigned* counter, int vbase,
                                                               const int* ent, const NoiseSamp* top2_nz,
                                                               const int* start, Top2Cfg top2_cfg) {
  __shared__ __align__(16) uint16_t s_emb[kMarkovChunk][kMarkov];
  __shared__ Cand2 s_red[kMarkovChunk][8];
  __shared__ bool last;
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = blockIdx.x * 8 + warp;
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = __ldg(reinterpret_cast<const uint4*>(mhead + (size_t)g * 2048 + p * 512 + lane * 16));
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  pdl_wait();
  const int total_u32 = m * (kMarkov / 2);
  for (int idx = tid; idx < total_u32; idx += 256) {
    const int lq = idx / (kMarkov / 2);
    const int q = q0 + lq;
    const int k2 = idx % (kMarkov / 2);
    const int en = ent[q];
    const int tok = j == 0 ? ids[8 * en]
                           : pick_top8(graw4 ? graw4 + ((j - 1) * kCandStride + q) * kRanks : nullptr,
                                       gcand[(j - 1) * kCandStride + q], top2_nz, en, start[en] + j, top2_cfg);
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[k2];
    reinterpret_cast<uint32_t*>(s_emb[lq])[k2] = v;
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + (size_t)(q * g_ndb + j) * kMarkov)[k2] = v;
  }
  __syncthreads();
  const int e0 = (lane & 3) * 8;
  const int row = g * 8 + (lane >> 2);
  const int id_base = vbase + row;
  float scs[8];
#pragma unroll
  for (int kc = 0; kc < 8; ++kc)
    scs[kc] = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
  for (int lq = 0; lq < m; ++lq) {
    const int q = q0 + lq;
    const int jr = q * g_ndb + j;
    const uint16_t* eq = s_emb[lq];
    float acc = 0.f;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const float sc = scs[kc];
      const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
      const uint4 ev = *reinterpret_cast<const uint4*>(eq + kc * 32 + e0);
      const uint32_t ew[4] = {ev.x, ev.y, ev.z, ev.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float eb = bf2f((uint16_t)((ew[i >> 1] >> (16 * (i & 1))) & 0xffffu));
        acc = fmaf(__fmul_rn(attn::e4m3_to_f((uint8_t)(u[i / 4] >> (8 * (i % 4)))), sc), eb, acc);
      }
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    const float v = __fadd_rn(logits[(size_t)jr * kVocabRank + row], acc);
    Cand2 c2{(lane & 3) == 0 ? v : -INFINITY, -INFINITY, (lane & 3) == 0 ? id_base : (1 << 30), 1 << 30};
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) c2 = merge_cand2(c2, shfl_cand2(c2, o));
    if (lane == 0) s_red[lq][warp] = c2;
  }
  __syncthreads();
  if (tid < m) {
    Cand2 b = s_red[tid][0];
#pragma unroll
    for (int i = 1; i < 8; ++i) b = merge_cand2(b, s_red[tid][i]);
    cta[(q0 + tid) * kMarkovCtas + blockIdx.x] = b;
  }
  __syncthreads();
  __threadfence();
  if (tid == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int lq = warp; lq < m; lq += 8) {
    const int q = q0 + lq;
    Cand2 b{-INFINITY, -INFINITY, 1 << 30, 1 << 30};
    const Cand2* cq = cta + q * kMarkovCtas;
    for (int i = lane; i < (int)gridDim.x; i += 32) {
      const uint4 u = *reinterpret_cast<const uint4*>(&cq[i]);
      Cand2 ci{__uint_as_float(u.x), __uint_as_float(u.y), (int)u.z, (int)u.w};
      b = merge_cand2(b, ci);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) b = merge_cand2(b, shfl_cand2(b, o));
    if (lane == 0) cand[j * kCandStride + q] = b;
  }
  __syncthreads();
  if (tid == 0) *counter = 0;
}

template <bool BATCH>
__global__ void __launch_bounds__(32 * kDraft) conf_top2_kernel(const uint16_t* hx, const uint16_t* emb,
                                                                const uint16_t* w, const Cand2* gcand,
                                                                const Cand2* graw4, int* ids, float* conf,
                                                                const int* ent, const NoiseSamp* top2_nz,
                                                                const int* start, Top2Cfg top2_cfg) {
  __shared__ float c[kDraft];
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int q = BATCH ? blockIdx.x : 0, cs = BATCH ? kCandStride : 1;
  const int nd = BATCH ? g_ndb : g_nd1;
  const int jr = BATCH ? q * nd + j : j;
  int en = 0;
  if constexpr (BATCH) {
    en = ent[q];
    ids += 8 * en;
    conf += 16 * en;
  }
  float acc = 0.f;
  auto dot8 = [&](const uint16_t* a, const uint16_t* b) {
    const uint4 x = *reinterpret_cast<const uint4*>(a), y = *reinterpret_cast<const uint4*>(b);
    const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = fmaf(bf2f(xs[i] & 0xFFFF), bf2f(ys[i] & 0xFFFF), acc);
      acc = fmaf(bf2f(xs[i] >> 16), bf2f(ys[i] >> 16), acc);
    }
  };
  for (int k = lane * 8; k < kDim; k += 256) dot8(hx + (size_t)jr * kDim + k, w + k);
  dot8(emb + jr * kMarkov + lane * 8, w + kDim + lane * 8);
  acc = attn::warp_sum(acc);
  if (lane == 0) {
    c[j] = acc;
    conf[j] = acc;
    ids[1 + j] = pick_top8(graw4 ? graw4 + (j * cs + q) * kRanks : nullptr,
                           gcand[j * cs + q], top2_nz, en, start[en] + 1 + j, top2_cfg);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float p = 1.f;
    for (int i = 0; i < nd; ++i) {
      p *= 1.f / (1.f + expf(-c[i]));
      conf[8 + i] = p;
    }
    for (int i = nd; i < kDraft; ++i) conf[8 + i] = 0.f;
  }
}

// The confidence head: conf[j] = [x_j, e_j] . w in fp32 (x_j the head's input before its norm, e_j the Markov
// embedding of ids[j]); survival[j] = prod_{k <= j} sigmoid(conf[k]) at conf + 8; ids[1..5] = the drafts. A warp
// per row. BATCH (draft_batch): a block per entry, block q over rows kDraft q .. of hx and emb, column q of the
// candidates [j][4], into entry ent[q]'s ids (ids + 8 ent[q]) and conf (conf + 16 ent[q]).
template <bool BATCH>
__global__ void __launch_bounds__(32 * kDraft) conf_kernel(const uint16_t* hx, const uint16_t* emb,
                                                           const uint16_t* w, const Cand* gcand, int* ids,
                                                           float* conf, const int* ent, const NoiseSamp* nz, float ca,
                                                           float cb) {
  __shared__ float c[kDraft];
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int q = BATCH ? blockIdx.x : 0, jr = BATCH ? q * g_ndb + j : j, cs = BATCH ? kCandStride : 1;
  const int nd = BATCH ? g_ndb : g_nd1;
  const int en = BATCH ? ent[q] : 0;
  if constexpr (BATCH) {
    const int e = ent[q];
    ids += 8 * e;
    conf += 16 * e;
  }
  float acc = 0.f;
  auto dot8 = [&](const uint16_t* a, const uint16_t* b) {
    const uint4 x = *reinterpret_cast<const uint4*>(a), y = *reinterpret_cast<const uint4*>(b);
    const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = fmaf(bf2f(xs[i] & 0xFFFF), bf2f(ys[i] & 0xFFFF), acc);
      acc = fmaf(bf2f(xs[i] >> 16), bf2f(ys[i] >> 16), acc);
    }
  };
  for (int k = lane * 8; k < kDim; k += 256) dot8(hx + (size_t)jr * kDim + k, w + k);
  dot8(emb + jr * kMarkov + lane * 8, w + kDim + lane * 8);
  acc = attn::warp_sum(acc);
  if (lane == 0) {
    c[j] = acc;
    conf[j] = acc;
    ids[1 + j] = gcand[j * cs + q].id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float p = 1.f;
    // couple (DSGB10_GCOUPLE_CFB): a coupled entry's survival from A c + B (conf[] keeps the head's logit)
    bool cpl = false;
    if (nz) {
      const NoiseSamp sp = nz[en];
      cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
    }
    for (int i = 0; i < nd; ++i) {
      p *= 1.f / (1.f + expf(-(cpl ? __fmaf_rn(ca, c[i], cb) : c[i])));
      conf[8 + i] = p;
    }
    for (int i = nd; i < kDraft; ++i) conf[8 + i] = 0.f;
  }
}

// ---- EXPERIMENT, bench only: the probe (Draft::probe; docs/engine.md, "Draft trees") ------------------------

// a rank's record per depth, in words: its top kProbeK (value, id), its max and sum of exp(v - max), path[j]'s
// logit and whether the rank's slice holds path[j]
constexpr int kProbeRec = 2 * kProbeK + 4;
constexpr int kProbeBytes = kDraft * kProbeRec * 4;

__device__ __forceinline__ void warp_best(float& v, int& id) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, id, o);
    if (better(ov, oid, v, id)) v = ov, id = oid;
  }
}
// the block's best (value, id) by better(), in every thread; sv, si: 32 entries of shared memory
__device__ void block_best(float& v, int& id, float* sv, int* si) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  warp_best(v, id);
  __syncthreads();
  if (lane == 0) sv[warp] = v, si[warp] = id;
  __syncthreads();
  v = lane < nw ? sv[lane] : -INFINITY;
  id = lane < nw ? si[lane] : (1 << 30);
  warp_best(v, id);
}
// the block's sum, in every thread
__device__ float block_sum(float v, float* sv) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  v = attn::warp_sum(v);
  __syncthreads();
  if (lane == 0) sv[warp] = v;
  __syncthreads();
  return attn::warp_sum(lane < nw ? sv[lane] : 0.f);
}

// The Markov chain's tokens along the path: the anchor's token, then path[0 .. 3] (a missing one: any id; the
// depths after it have no path token).
__global__ void probe_prep_kernel(const int* ids, const int* path, int* forced) {
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x;
  if (j < kDraft) forced[j] = j == 0 ? ids[0] : max(path[j - 1], 0);
}

// This rank's record of depth j = blockIdx.x from its biased logits dl[j]: the top kProbeK in kProbeK passes,
// each taking the best below the one before (better() is a strict order).
__global__ void __launch_bounds__(1024) probe_topk_kernel(const float* dl, const int* path, int vbase, float* rec) {
  __shared__ float sv[32];
  __shared__ int si[32];
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x;
  const float* x = dl + (size_t)j * kVocabRank;
  float* out = rec + j * kProbeRec;
  float m = -INFINITY;
  int unused = 0;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) m = fmaxf(m, x[i]);
  block_best(m, unused, sv, si);
  float s = 0.f;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) s += expf(x[i] - m);
  s = block_sum(s, sv);
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < kProbeK; ++k) {
    float bv = -INFINITY;
    int bi = (1 << 30);
    for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) {
      const float v = x[i];
      const int id = vbase + i;
      if (better(pv, pi, v, id) && better(v, id, bv, bi)) bv = v, bi = id;
    }
    block_best(bv, bi, sv, si);
    if (threadIdx.x == 0) out[2 * k] = bv, out[2 * k + 1] = __int_as_float(bi);
    pv = bv, pi = bi;
  }
  if (threadIdx.x == 0) {
    const int t = path[j];
    const bool mine = t >= vbase && t < vbase + kVocabRank;
    out[2 * kProbeK] = m;
    out[2 * kProbeK + 1] = s;
    out[2 * kProbeK + 2] = mine ? x[t - vbase] : -INFINITY;
    out[2 * kProbeK + 3] = __int_as_float(mine ? 1 : 0);
  }
}

// Every rank's records (gathered in rank order) -> ProbeOut, a thread per depth: the top kProbeK of the ranks'
// candidates, the log-sum-exp over the ranks in rank order, path[j]'s probability and rank.
__global__ void probe_merge_kernel(const float* grec, const int* path, const float* conf, ProbeOut* out) {
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x;
  if (j >= g_nd1) return;
  auto rec = [&](int r) { return grec + (r * kDraft + j) * kProbeRec; };
  float m = -INFINITY;
  for (int r = 0; r < kRanks; ++r) m = fmaxf(m, rec(r)[2 * kProbeK]);
  float s = 0.f;
  for (int r = 0; r < kRanks; ++r) s += rec(r)[2 * kProbeK + 1] * expf(rec(r)[2 * kProbeK] - m);
  const float lse = m + logf(s);
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < kProbeK; ++k) {
    float bv = -INFINITY;
    int bi = (1 << 30);
    for (int r = 0; r < kRanks; ++r)
      for (int c = 0; c < kProbeK; ++c) {
        const float v = rec(r)[2 * c];
        const int id = __float_as_int(rec(r)[2 * c + 1]);
        if (better(pv, pi, v, id) && better(v, id, bv, bi)) bv = v, bi = id;
      }
    out->id[j][k] = bi, out->p[j][k] = expf(bv - lse);
    pv = bv, pi = bi;
  }
  const int t = path[j];
  int rank = -1;
  float pp = 0.f;
  if (t >= 0) {
    rank = kProbeK;
    for (int k = kProbeK - 1; k >= 0; --k)
      if (out->id[j][k] == t) rank = k;
    for (int r = 0; r < kRanks; ++r)
      if (__float_as_int(rec(r)[2 * kProbeK + 3])) pp = expf(rec(r)[2 * kProbeK + 2] - lse);
  }
  out->rank[j] = rank, out->p_path[j] = pp, out->conf[j] = conf[j], out->lse[j] = lse;
}

// ---- stack4: the confidence MLP (Draft::enable_cf) -----------------------------------------------------------
// This rank's record of depth j = blockIdx.x from its biased logits dl[j]: the max, the second (the best below it in
// better()'s order), and the sum of exp(v - max) in the block's fixed order.
__global__ void __launch_bounds__(1024) cf_scan_kernel(const float* dl, int vbase, float* rec) {
  __shared__ float sv[32];
  __shared__ int si[32];
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x;
  const float* x = dl + (size_t)j * kVocabRank;
  float m = -INFINITY;
  int mi = 1 << 30;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) {
    const float v = x[i];
    if (better(v, vbase + i, m, mi)) m = v, mi = vbase + i;
  }
  block_best(m, mi, sv, si);
  float s = 0.f;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) s += expf(x[i] - m);
  s = block_sum(s, sv);
  float m2 = -INFINITY;
  int m2i = 1 << 30;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) {
    const float v = x[i];
    if (vbase + i != mi && better(v, vbase + i, m2, m2i)) m2 = v, m2i = vbase + i;
  }
  block_best(m2, m2i, sv, si);
  if (threadIdx.x == 0) rec[4 * j] = m, rec[4 * j + 1] = m2, rec[4 * j + 2] = s, rec[4 * j + 3] = 0.f;
}
// Every rank's records (gathered in rank order) and the shipped confidence logits -> the MLP's logits in conf[0..4] and
// their survival in conf[8..12]. One thread, a fixed order of fp32 operations: the same bits on every rank.
__global__ void cf_mlp_kernel(const float* grec, const float* w, float* conf, int dbg, float* rawout, float tail_a,
                              float tail_b, const NoiseSamp* nz, float ca, float cb) {
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x) return;
  // couple (DSGB10_GCOUPLE_CF): a coupled session's gate logits are A lg + B (the MLP was fitted on argmax drafts)
  bool cpl = false;
  if (nz) {
    const NoiseSamp sp = nz[0];
    cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
  }
  const int nd = g_nd1;  // blk7: the gathered records are [rank][nd]; the MLP covers the first kCfD depths
  float x[kCfIn], raw[kCfIn], c[kDraft];
  for (int j = kCfD; j < nd; ++j) c[j] = conf[j];
  for (int j = 0; j < kCfD; ++j) {
    auto rec = [&](int r) { return grec + (r * nd + j) * 4; };
    float M = -INFINITY;
    for (int r = 0; r < kRanks; ++r) M = fmaxf(M, rec(r)[0]);
    float S2 = -INFINITY, s = 0.f;
    bool skipped = false;
    for (int r = 0; r < kRanks; ++r) {
      const float a = rec(r)[0];
      if (a == M && !skipped) skipped = true;
      else S2 = fmaxf(S2, a);
      S2 = fmaxf(S2, rec(r)[1]);
      s = __fmaf_rn(rec(r)[2], expf(a - M), s);
    }
    c[j] = conf[j];
    raw[j] = c[j], raw[kCfD + j] = M - S2, raw[2 * kCfD + j] = -logf(s);
  }
  for (int i = 0; i < kCfIn; ++i) rawout[i] = raw[i];
  const float *mu = w, *sd = mu + kCfIn, *w1 = sd + kCfIn, *b1 = w1 + kCfHid * kCfIn, *w2 = b1 + kCfHid,
              *b2 = w2 + kCfD * kCfHid, *a = b2 + kCfD;
  for (int i = 0; i < kCfIn; ++i) x[i] = __fdiv_rn(__fsub_rn(raw[i], mu[i]), sd[i]);
  float out[kCfD];
  for (int j = 0; j < kCfD; ++j) out[j] = b2[j];
  for (int k = 0; k < kCfHid; ++k) {
    float h = b1[k];
    for (int i = 0; i < kCfIn; ++i) h = __fmaf_rn(w1[k * kCfIn + i], x[i], h);
    h = fmaxf(h, 0.f);
    for (int j = 0; j < kCfD; ++j) out[j] = __fmaf_rn(w2[j * kCfHid + k], h, out[j]);
  }
  float p = 1.f;
  for (int j = 0; j < kCfD; ++j) {
    float lg = __fmaf_rn(a[j], c[j], out[j]);
    if (cpl) lg = __fmaf_rn(ca, lg, cb);
    p *= 1.f / (1.f + expf(-lg));
    if (dbg == 0) conf[j] = lg, conf[8 + j] = p;
    else conf[8 + j] = raw[dbg * kCfD + j];
  }
  // blk7: the drafts past the MLP's depths: the shipped confidence logit, scaled (DSGB10_CF_TAIL=A,B: A c + B)
  for (int j = kCfD; j < nd; ++j) {
    float lg = __fmaf_rn(tail_a, c[j], tail_b);
    if (cpl) lg = __fmaf_rn(ca, lg, cb);
    p *= 1.f / (1.f + expf(-lg));
    if (dbg == 0) conf[j] = lg, conf[8 + j] = p;
    else conf[8 + j] = 0.f;
  }
  for (int j = nd; j < kDraft; ++j) conf[8 + j] = 0.f;
}

// DSGB10_CFMLP_WARP=1: 0-stack, 32-lane warp-parallel confidence MLP (C1 solo).
// Moves raw[15]/x[15]/c[7]/h[64]/out[5]/lg[7]/sig[7] into 480 B __shared__ (STACK: 88 -> 0) and
// parallelizes hidden units across all 32 lanes and outputs across 5 lanes in exact left-to-right
// k=0..kCfHid-1 __fmaf_rn order -> 0-ULP bit-identical to cf_mlp_kernel on every rank.
__global__ void __launch_bounds__(32) cf_mlp_warp_kernel(const float* grec, const float* w, float* conf, int dbg,
                                                         float* rawout, float tail_a, float tail_b,
                                                         const NoiseSamp* nz, float ca, float cb) {
  __shared__ float s_raw[kCfIn];
  __shared__ float s_x[kCfIn];
  __shared__ float s_c[kDraft];
  __shared__ float s_h[kCfHid];
  __shared__ float s_out[kCfD];
  __shared__ float s_lg[kDraft];
  __shared__ float s_sig[kDraft];
  pdl_trigger();
  pdl_wait();
  const int lane = threadIdx.x;
  bool cpl = false;
  if (nz) {
    const NoiseSamp sp = nz[0];
    cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
  }
  const int nd = g_nd1;
  if (lane >= kCfD && lane < nd) s_c[lane] = conf[lane];
  if (lane < kCfD) {
    auto rec = [&](int r) { return grec + (r * nd + lane) * 4; };
    float M = -INFINITY;
    for (int r = 0; r < kRanks; ++r) M = fmaxf(M, rec(r)[0]);
    float S2 = -INFINITY, s = 0.f;
    bool skipped = false;
    for (int r = 0; r < kRanks; ++r) {
      const float rv = rec(r)[0];
      if (rv == M && !skipped) skipped = true;
      else S2 = fmaxf(S2, rv);
      S2 = fmaxf(S2, rec(r)[1]);
      s = __fmaf_rn(rec(r)[2], expf(rv - M), s);
    }
    const float cj = conf[lane];
    s_c[lane] = cj;
    s_raw[lane] = cj;
    s_raw[kCfD + lane] = M - S2;
    s_raw[2 * kCfD + lane] = -logf(s);
  }
  __syncwarp();
  const float *mu = w, *sd = mu + kCfIn, *w1 = sd + kCfIn, *b1 = w1 + kCfHid * kCfIn, *w2 = b1 + kCfHid,
              *b2 = w2 + kCfD * kCfHid, *a = b2 + kCfD;
  if (lane < kCfIn) {
    const float rv = s_raw[lane];
    rawout[lane] = rv;
    s_x[lane] = __fdiv_rn(__fsub_rn(rv, mu[lane]), sd[lane]);
  }
  __syncwarp();
  for (int k = lane; k < kCfHid; k += 32) {
    float h = b1[k];
    const float* wk = w1 + k * kCfIn;
#pragma unroll
    for (int i = 0; i < kCfIn; ++i) h = __fmaf_rn(wk[i], s_x[i], h);
    s_h[k] = fmaxf(h, 0.f);
  }
  __syncwarp();
  if (lane < kCfD) {
    float out = b2[lane];
    const float* w2j = w2 + lane * kCfHid;
#pragma unroll 8
    for (int k = 0; k < kCfHid; ++k) out = __fmaf_rn(w2j[k], s_h[k], out);
    s_out[lane] = out;
  }
  __syncwarp();
  if (lane < nd) {
    float lg = lane < kCfD ? __fmaf_rn(a[lane], s_c[lane], s_out[lane]) : __fmaf_rn(tail_a, s_c[lane], tail_b);
    if (cpl) lg = __fmaf_rn(ca, lg, cb);
    s_lg[lane] = lg;
    s_sig[lane] = 1.f / (1.f + expf(-lg));
  }
  __syncwarp();
  if (lane == 0) {
    float p = 1.f;
    for (int j = 0; j < kCfD; ++j) {
      p *= s_sig[j];
      if (dbg == 0) conf[j] = s_lg[j], conf[8 + j] = p;
      else conf[8 + j] = s_raw[dbg * kCfD + j];
    }
    for (int j = kCfD; j < nd; ++j) {
      p *= s_sig[j];
      if (dbg == 0) conf[j] = s_lg[j], conf[8 + j] = p;
      else conf[8 + j] = 0.f;
    }
    for (int j = nd; j < kDraft; ++j) conf[8 + j] = 0.f;
  }
}


__global__ void __launch_bounds__(1024) cf_scan_batch_kernel(const float* dl, int vbase, float* rec) {
  __shared__ float sm1[32], sm2[32], ss[32];
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, q = blockIdx.y, nd = g_ndb;
  const int jr = q * nd + j;
  const float* x = dl + (size_t)jr * kVocabRank;
  float m1 = -INFINITY, m2 = -INFINITY;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) {
    const float v = x[i];
    if (v > m1) { m2 = m1; m1 = v; }
    else if (v > m2) m2 = v;
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float o1 = __shfl_xor_sync(0xffffffffu, m1, o);
    const float o2 = __shfl_xor_sync(0xffffffffu, m2, o);
    if (o1 > m1) { m2 = fmaxf(m1, o2); m1 = o1; }
    else m2 = fmaxf(m2, o1);
  }
  if (lane == 0) sm1[warp] = m1, sm2[warp] = m2;
  __syncthreads();
  if (warp == 0) {
    m1 = sm1[lane], m2 = sm2[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float o1 = __shfl_xor_sync(0xffffffffu, m1, o);
      const float o2 = __shfl_xor_sync(0xffffffffu, m2, o);
      if (o1 > m1) { m2 = fmaxf(m1, o2); m1 = o1; }
      else m2 = fmaxf(m2, o1);
    }
    if (lane == 0) sm1[0] = m1, sm2[0] = m2;
  }
  __syncthreads();
  const float M = sm1[0];
  float s = 0.f;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) s += expf(x[i] - M);
  s = attn::warp_sum(s);
  if (lane == 0) ss[warp] = s;
  __syncthreads();
  if (warp == 0) {
    s = attn::warp_sum(ss[lane]);
    if (lane == 0) rec[4 * jr] = M, rec[4 * jr + 1] = sm2[0], rec[4 * jr + 2] = s, rec[4 * jr + 3] = 0.f;
  }
}

__global__ void cf_mlp_batch_kernel(const float* grec, int n_ents, const float* w, float* bconf, const int* ent,
                                    float tail_a, float tail_b, const NoiseSamp* nz, float ca, float cb) {
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x) return;
  const int q = blockIdx.x, e = ent[q], nd = g_ndb;
  float* conf = bconf + 16 * e;
  bool cpl = false;
  if (nz) {
    const NoiseSamp sp = nz[e];
    cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
  }
  const int nd_mlp = nd < kCfD ? nd : kCfD;
  const float *mu = w, *sd = mu + kCfIn, *w1 = sd + kCfIn, *b1 = w1 + kCfHid * kCfIn, *w2 = b1 + kCfHid,
              *b2 = w2 + kCfD * kCfHid, *a = b2 + kCfD;
  float x[kCfIn], raw[kCfIn], c[kDraft];
  for (int i = 0; i < kCfIn; ++i) raw[i] = mu[i];
  for (int j = 0; j < kDraft; ++j) c[j] = j < nd ? conf[j] : 0.f;
  for (int j = 0; j < nd_mlp; ++j) {
    auto rec = [&](int r) { return grec + ((r * n_ents + q) * nd + j) * 4; };
    float M = -INFINITY;
    for (int r = 0; r < kRanks; ++r) M = fmaxf(M, rec(r)[0]);
    float S2 = -INFINITY, s = 0.f;
    bool skipped = false;
    for (int r = 0; r < kRanks; ++r) {
      const float rv = rec(r)[0];
      if (rv == M && !skipped) skipped = true;
      else S2 = fmaxf(S2, rv);
      S2 = fmaxf(S2, rec(r)[1]);
      s = __fmaf_rn(rec(r)[2], expf(rv - M), s);
    }
    raw[j] = c[j], raw[kCfD + j] = M - S2, raw[2 * kCfD + j] = -logf(s);
  }
  for (int i = 0; i < kCfIn; ++i) x[i] = __fdiv_rn(__fsub_rn(raw[i], mu[i]), sd[i]);
  float out[kCfD];
  for (int j = 0; j < kCfD; ++j) out[j] = b2[j];
  for (int k = 0; k < kCfHid; ++k) {
    float h = b1[k];
    for (int i = 0; i < kCfIn; ++i) h = __fmaf_rn(w1[k * kCfIn + i], x[i], h);
    h = fmaxf(h, 0.f);
    for (int j = 0; j < kCfD; ++j) out[j] = __fmaf_rn(w2[j * kCfHid + k], h, out[j]);
  }
  float p = 1.f;
  for (int j = 0; j < nd_mlp; ++j) {
    float lg = __fmaf_rn(a[j], c[j], out[j]);
    if (cpl) lg = __fmaf_rn(ca, lg, cb);
    p *= 1.f / (1.f + expf(-lg));
    conf[j] = lg;
    conf[8 + j] = p;
  }
  for (int j = nd_mlp; j < nd; ++j) {
    float lg = __fmaf_rn(tail_a, c[j], tail_b);
    if (cpl) lg = __fmaf_rn(ca, lg, cb);
    p *= 1.f / (1.f + expf(-lg));
    conf[j] = lg;
    conf[8 + j] = p;
  }
  for (int j = nd; j < kDraft; ++j) conf[8 + j] = 0.f;
}

// DSGB10_CFMLP_WARP=1: 0-stack, 32-lane warp-parallel batch confidence MLP (C4/C8+).
// 0-ULP bit-identical to cf_mlp_batch_kernel (exact left-to-right k=0..kCfHid-1 __fmaf_rn order).
__global__ void __launch_bounds__(32) cf_mlp_batch_warp_kernel(const float* grec, int n_ents, const float* w,
                                                               float* bconf, const int* ent, float tail_a,
                                                               float tail_b, const NoiseSamp* nz, float ca,
                                                               float cb) {
  __shared__ float s_raw[kCfIn];
  __shared__ float s_x[kCfIn];
  __shared__ float s_c[kDraft];
  __shared__ float s_h[kCfHid];
  __shared__ float s_out[kCfD];
  __shared__ float s_lg[kDraft];
  __shared__ float s_sig[kDraft];
  pdl_trigger();
  pdl_wait();
  const int lane = threadIdx.x;
  const int q = blockIdx.x, e = ent[q], nd = g_ndb;
  float* conf = bconf + 16 * e;
  bool cpl = false;
  if (nz) {
    const NoiseSamp sp = nz[e];
    cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
  }
  const int nd_mlp = nd < kCfD ? nd : kCfD;
  const float *mu = w, *sd = mu + kCfIn, *w1 = sd + kCfIn, *b1 = w1 + kCfHid * kCfIn, *w2 = b1 + kCfHid,
              *b2 = w2 + kCfD * kCfHid, *a = b2 + kCfD;
  if (lane < kCfIn) s_raw[lane] = mu[lane];
  if (lane < kDraft) s_c[lane] = lane < nd ? conf[lane] : 0.f;
  __syncwarp();
  if (lane < nd_mlp) {
    auto rec = [&](int r) { return grec + ((r * n_ents + q) * nd + lane) * 4; };
    float M = -INFINITY;
    for (int r = 0; r < kRanks; ++r) M = fmaxf(M, rec(r)[0]);
    float S2 = -INFINITY, s = 0.f;
    bool skipped = false;
    for (int r = 0; r < kRanks; ++r) {
      const float rv = rec(r)[0];
      if (rv == M && !skipped) skipped = true;
      else S2 = fmaxf(S2, rv);
      S2 = fmaxf(S2, rec(r)[1]);
      s = __fmaf_rn(rec(r)[2], expf(rv - M), s);
    }
    s_raw[lane] = s_c[lane];
    s_raw[kCfD + lane] = M - S2;
    s_raw[2 * kCfD + lane] = -logf(s);
  }
  __syncwarp();
  if (lane < kCfIn) s_x[lane] = __fdiv_rn(__fsub_rn(s_raw[lane], mu[lane]), sd[lane]);
  __syncwarp();
  for (int k = lane; k < kCfHid; k += 32) {
    float h = b1[k];
    const float* wk = w1 + k * kCfIn;
#pragma unroll
    for (int i = 0; i < kCfIn; ++i) h = __fmaf_rn(wk[i], s_x[i], h);
    s_h[k] = fmaxf(h, 0.f);
  }
  __syncwarp();
  if (lane < kCfD) {
    float out = b2[lane];
    const float* w2j = w2 + lane * kCfHid;
#pragma unroll 8
    for (int k = 0; k < kCfHid; ++k) out = __fmaf_rn(w2j[k], s_h[k], out);
    s_out[lane] = out;
  }
  __syncwarp();
  if (lane < nd) {
    float lg = lane < nd_mlp ? __fmaf_rn(a[lane], s_c[lane], s_out[lane]) : __fmaf_rn(tail_a, s_c[lane], tail_b);
    if (cpl) lg = __fmaf_rn(ca, lg, cb);
    s_lg[lane] = lg;
    s_sig[lane] = 1.f / (1.f + expf(-lg));
  }
  __syncwarp();
  if (lane == 0) {
    float p = 1.f;
    for (int j = 0; j < nd; ++j) {
      p *= s_sig[j];
      conf[j] = s_lg[j];
      conf[8 + j] = p;
    }
    for (int j = nd; j < kDraft; ++j) conf[8 + j] = 0.f;
  }
}

// ---- STAND-IN collectives -----------------------------------------------------------------------------------

struct GatherArgs {
  GatherSeg s[kMaxGatherSegs];
  int n;
};
// all-gather: this rank's rows into every rank's slot (4-byte words)
__global__ void standin_gather_kernel(GatherArgs a) {
  pdl_trigger();
  pdl_wait();
  for (int i = 0; i < a.n; ++i) {
    const GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4), per_row = words * kRanks;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < g.rows * per_row; t += gridDim.x * blockDim.x) {
      const int r = t / per_row, q = t % per_row / words, k = t % words;
      reinterpret_cast<uint32_t*>(static_cast<char*>(g.dst) + r * g.dst_ld + q * g.width)[k] =
          reinterpret_cast<const uint32_t*>(static_cast<const char*>(g.src) + r * g.src_ld)[k];
    }
  }
}
// all-reduce: this rank's partial as the sum
__global__ void standin_reduce_kernel(const void* src, bool f32, uint16_t* dst, int n) {
  pdl_trigger();
  pdl_wait();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    dst[i] = f32 ? f2bf(static_cast<const float*>(src)[i]) : static_cast<const uint16_t*>(src)[i];
}
// argmax: this rank's candidate as the winner
__global__ void standin_argmax_kernel(const Cand* src, Cand* dst) {
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x == 0) *dst = *src;
}

class StandinComm final : public Comm {
 public:
  void all_gather(const GatherSeg* segs, int n, cudaStream_t s) override {
    if (n < 1 || n > kMaxGatherSegs) die("standin all_gather: %d segments", n);
    GatherArgs a{};
    for (int i = 0; i < n; ++i) {
      a.s[i] = segs[i];
      if (segs[i].width % 4) die("standin all_gather: width %zu", segs[i].width);
    }
    a.n = n;
    launch(standin_gather_kernel, dim3(8), dim3(256), 0, s, true, a);
  }
  void all_reduce(const void* src, bool f32, uint16_t* dst, size_t n, cudaStream_t s) override {
    launch(standin_reduce_kernel, dim3(20), dim3(256), 0, s, true, src, f32, dst, (int)n);
  }
  void argmax(const Cand* src, Cand* dst, cudaStream_t s) override {
    launch(standin_argmax_kernel, dim3(1), dim3(32), 0, s, true, src, dst);
  }
  void argmax2_rows(const Cand2* src, Cand2* dst, int rows, cudaStream_t s, Cand2* raw4) override {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, (size_t)rows * sizeof(Cand2), cudaMemcpyDeviceToDevice, s));
    if (raw4) CUDA_CHECK(cudaMemsetAsync(raw4, 0, (size_t)rows * kRanks * sizeof(Cand2), s));
  }
};

// ---- weights --------------------------------------------------------------------------------------------------

struct Finder {
  std::initializer_list<const dsw::WeightFile*> files;
  const void* get(const std::string& name, uint64_t bytes) const {
    for (const dsw::WeightFile* f : files) {
      const dsw::DeviceTensor* t = f->find(name);
      if (!t || !t->data) continue;
      if (t->bytes != bytes) die("dspark: %s has %llu bytes, expected %llu", name.c_str(), (unsigned long long)t->bytes,
                                 (unsigned long long)bytes);
      return t->data;
    }
    die("dspark: no loaded tensor %s", name.c_str());
  }
  const uint8_t* u8(const std::string& n, uint64_t b) const { return static_cast<const uint8_t*>(get(n, b)); }
  const uint16_t* u16(const std::string& n, uint64_t elems) const {
    return static_cast<const uint16_t*>(get(n, elems * 2));
  }
  const float* f32(const std::string& n, uint64_t elems) const { return static_cast<const float*>(get(n, elems * 4)); }
};

}  // namespace

Weights weights_from(std::initializer_list<const dsw::WeightFile*> files) {
  const Finder f{files};
  Weights w{};
  for (int i = 0; i < kBlocks; ++i) {
    const std::string p = "mtp." + std::to_string(i) + ".";
    const std::string a = p + "attn.", e = p + "ffn.experts.", sh = p + "ffn.shared_experts.";
    BlockW& b = w.b[i];
    b.wq_a = f.u8(a + "wq_a.weight", 320ull * kDim), b.wq_a_s = f.u8(a + "wq_a.scale", 10 * 160);
    b.wkv = f.u8(a + "wkv.weight", 128ull * kDim), b.wkv_s = f.u8(a + "wkv.scale", 4 * 160);
    b.wq_b = f.u8(a + "wq_b.weight", 8192ull * kQLora), b.wq_b_s = f.u8(a + "wq_b.scale", 256 * 40);
    b.wo_a = f.u8(a + "wo_a.weight", 2048ull * 4096), b.wo_a_s = f.u8(a + "wo_a.scale", 64 * 128);
    b.wo_b = f.u8(a + "wo_b.weight", 5120ull * 2048), b.wo_b_s = f.u8(a + "wo_b.scale", 160 * 64);
    b.q_norm = f.u16(a + "q_norm.weight", kQLora), b.kv_norm = f.u16(a + "kv_norm.weight", 512);
    b.attn_norm = f.u16(p + "attn_norm.weight", kDim), b.ffn_norm = f.u16(p + "ffn_norm.weight", kDim);
    b.sink = f.f32(a + "attn_sink", 16);
    b.attn_fn = f.f32(p + "hc_attn_fn", 24 * kDim), b.attn_base = f.f32(p + "hc_attn_base", 24);
    b.attn_scale = f.f32(p + "hc_attn_scale", 3);
    b.ffn_fn = f.f32(p + "hc_ffn_fn", 24 * kDim), b.ffn_base = f.f32(p + "hc_ffn_base", 24);
    b.ffn_scale = f.f32(p + "hc_ffn_scale", 3);
    b.gate = f.u8(p + "ffn.gate.weight", 32ull * kDim * 2), b.gate_bias = f.f32(p + "ffn.gate.bias", kExperts);
    const uint64_t up = 128ull * 576 * 2560, up_s = 128ull * 576 * 160, dn = 128ull * 5120 * 288,
                   dn_s = 128ull * 5120 * 18;
    b.moe = {f.u8(e + "w1.weight", up),           f.u8(e + "w1.scale", up_s),         f.u8(e + "w3.weight", up),
             f.u8(e + "w3.scale", up_s),          f.u8(e + "w2.weight", dn),          f.u8(e + "w2.scale", dn_s),
             f.u8(sh + "w1.weight", 576ull * kDim), f.u8(sh + "w1.scale", 18 * 160), f.u8(sh + "w3.weight", 576ull * kDim),
             f.u8(sh + "w3.scale", 18 * 160),     f.u8(sh + "w2.weight", 576ull * kDim), f.u8(sh + "w2.scale", 160 * 18)};
  }
  w.main_proj = f.u8("mtp.0.main_proj.weight", 1280ull * kMainK);
  w.main_proj_s = f.u8("mtp.0.main_proj.scale", 40 * 480);
  w.main_norm = f.u16("mtp.0.main_norm.weight", kDim);
  w.norm = f.u16("mtp.2.norm.weight", kDim);
  w.embed = f.u16("embed.weight", (uint64_t)kVocab * kDim);
  w.head = f.u8("head.weight", (uint64_t)kVocabRank * kDim * 2);
  w.markov_embed = f.u16("mtp.2.markov_head.embed.weight", (uint64_t)kVocab * kMarkov);
  w.markov_head = f.u8("mtp.2.markov_head.head.weight", (uint64_t)kVocabRank * kMarkov * 2);
  w.conf = f.u16("mtp.2.confidence_head.proj.weight", kDim + kMarkov);
  return w;
}

int draft_rows() {
  static const int v = nd_env("DSGB10_DRAFT_MAX");
  return v;
}
int draft_rows_batch() {
  static const int v = nd_env("DSGB10_DRAFT_MAXB", 1);
  return v;
}

void main_hidden(const uint16_t* x, int rows, int slot, uint16_t* mh, bool pdl, cudaStream_t s) {
  if (rows < 1 || rows > kMaxHidden || slot < 0 || slot > 2) die("dspark::main_hidden: rows %d slot %d", rows, slot);
  launch(main_hidden_kernel, dim3(kDim / 256, rows), dim3(256), 0, s, pdl, x, slot, mh);
}

namespace {
// head_fp8: a warp per 32x32 block, lane = column; bf16 L2 tiles [N/8][2K/64][8][64 B] in, e4m3 L1 tiles
// [N/8][K/64][8][64 B] and ue8m0 [N/32][K/32] out
__global__ void __launch_bounds__(256) head_fp8_kernel(const uint8_t* head, uint8_t* q, uint8_t* s) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(head + off));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    q[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64] = attn::fp8_code(v[i], sc);
  }
  if (lane == 0) s[blk] = attn::f_to_ue8m0(sc);
}
}  // namespace

void head_fp8(const uint8_t* head, uint8_t* q, uint8_t* s, cudaStream_t st) {
  launch(head_fp8_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head, q, s);
}

namespace {
// head_fp8_kernel's walk (a warp per 32x32 block, lane = column) over the head and its finished FP8 copy
__global__ void __launch_bounds__(256) head_fp8_bound_kernel(const uint8_t* head, const uint8_t* q, const uint8_t* s,
                                                             double* acc) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  const float sc = attn::ue8m0_to_f(s[blk]);
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    const float v = bf2f(*reinterpret_cast<const uint16_t*>(head + off));
    const float w8 = __fmul_rn(attn::e4m3_to_f(q[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64]), sc);
    const float d = __fsub_rn(v, w8);
    const float d2 = attn::warp_sum(__fmul_rn(d, d)), v2 = attn::warp_sum(__fmul_rn(v, v)), q2 = attn::warp_sum(__fmul_rn(w8, w8));
    if (lane == 0) {
      atomicAdd(acc + 3 * (size_t)n, (double)d2);
      atomicAdd(acc + 3 * (size_t)n + 1, (double)v2);
      atomicAdd(acc + 3 * (size_t)n + 2, (double)q2);
    }
  }
}
}  // namespace

void head_fp8_bound(const uint8_t* head, const uint8_t* q, const uint8_t* s, double* acc, cudaStream_t st) {
  launch(head_fp8_bound_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head, q, s, acc);
}

namespace {
__global__ void __launch_bounds__(256) head_fp4_bound_kernel(const uint8_t* head, const uint8_t* q4, const uint8_t* s4,
                                                             double* acc) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane, kk = k % 128;
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    const float v = bf2f(*reinterpret_cast<const uint16_t*>(head + off));
    const size_t tile = (size_t)(n / 8) * (K / 128) + k / 128;
    const uint8_t byte = q4[tile * 512 + (n % 8) * 64 + (kk % 64) / 16 * 16 + kk / 64 * 8 + (kk % 16) / 2];
    const uint32_t code = (lane & 1) ? (byte >> 4) : (byte & 0xFu);
    const float sc = attn::ue8m0_to_f(s4[tile * 32 + (n % 8) * 4 + kk / 32]);
    const float w4 = __fmul_rn(attn::e2m1_to_f(code), sc);
    const float d = __fsub_rn(v, w4);
    const float d2 = attn::warp_sum(__fmul_rn(d, d)), v2 = attn::warp_sum(__fmul_rn(v, v)), q2 = attn::warp_sum(__fmul_rn(w4, w4));
    if (lane == 0) {
      atomicAdd(acc + 3 * (size_t)n, (double)d2);
      atomicAdd(acc + 3 * (size_t)n + 1, (double)v2);
      atomicAdd(acc + 3 * (size_t)n + 2, (double)q2);
    }
  }
}
}  // namespace

void head_fp4_bound(const uint8_t* head, const uint8_t* q4, const uint8_t* s4, double* acc, cudaStream_t st) {
  launch(head_fp4_bound_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head, q4, s4, acc);
}

namespace {
// head_fp4: a warp per 32x32 block of the FP8 copy, lane = column, row i's 32 values one group (sim_fp4's
// walk): each value's simulated r (e2m1 under the group's g, halved into e4m3 under the block's scale doubled,
// read back), then the least power-of-two scale from g up (at most 8g) under which every r of the group is an
// e2m1 value; the codes and scales in dsk::gemv_fp4w_f32's layouts. cnt[0]: groups without one; cnt[1]: groups
// whose scale moved up from g; cnt[2]: groups whose scale is above 2 (gemv_fp4w_f32 takes ue8m0 bytes up to 128).
__global__ void __launch_bounds__(256) head_fp4_kernel(const uint8_t* q8, const uint8_t* s8, uint8_t* q4, uint8_t* s4,
                                                       unsigned* cnt) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane, kk = k % 128;
  const int e8 = s8[blk];
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const float v = attn::e4m3_to_f(q8[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64]);
    const float g = attn::fp4_e8m0_scale(attn::warp_max(fabsf(v)));
    const float q = __fmul_rn(attn::e2m1_to_f(attn::fp4_code(v, g)), g);
    const float r = __fmul_rn(attn::e4m3_to_f(attn::f_to_e4m3(__fmul_rn(q, 0.5f))), 2.0f);
    float gs = g;
    uint32_t c = attn::fp4_code(r, gs);
    int up = 0;
    while (!__all_sync(0xffffffffu, __fmul_rn(attn::e2m1_to_f(c), gs) == r) && up < 3)
      gs = __fmul_rn(gs, 2.0f), c = attn::fp4_code(r, gs), ++up;
    const bool ok = __all_sync(0xffffffffu, __fmul_rn(attn::e2m1_to_f(c), gs) == r);
    const bool zero = __all_sync(0xffffffffu, r == 0.0f);  // any scale holds them: the block's own
    const int e4 = zero ? e8 : e8 + (int)(__float_as_uint(gs) >> 23) - 127;
    const uint32_t c1 = __shfl_down_sync(0xffffffffu, c, 1);
    const size_t tile = (size_t)(n / 8) * (K / 128) + k / 128;
    if (!(lane & 1)) q4[tile * 512 + (n % 8) * 64 + (kk % 64) / 16 * 16 + kk / 64 * 8 + (kk % 16) / 2] = (uint8_t)(c | c1 << 4);
    if (lane == 0) {
      s4[tile * 32 + (n % 8) * 4 + kk / 32] = (uint8_t)e4;
      if (!(ok || zero)) atomicAdd(cnt, 1u);
      else if (e4 < 0 || e4 > 128) atomicAdd(cnt + 2, 1u);
      if (up && !zero) atomicAdd(cnt + 1, 1u);
    }
  }
}

// markov_fp8: a warp per 32x32 block, lane = column, sim_fp8_l2's values, into markov_kernel<true>'s order
__global__ void __launch_bounds__(256) markov_fp8_kernel(const uint8_t* mh, uint8_t* q, uint8_t* s) {
  constexpr int N = kVocabRank, K = kMarkov;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, kc = blk % (K / 32), k = kc * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(mh + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 +
                                                   (k % 32) * 2));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    q[(size_t)(n / 8) * 2048 + (kc / 2) * 512 + ((n % 8) * 4 + lane / 8) * 16 + (kc % 2) * 8 + lane % 8] =
        attn::fp8_code(v[i], sc);
  }
  if (lane == 0) s[blk] = attn::f_to_ue8m0(sc);
}
}  // namespace

long head_fp4(const uint8_t* head8, const uint8_t* head8_s, uint8_t* q, uint8_t* s, cudaStream_t st) {
  unsigned* cnt;
  CUDA_CHECK(cudaMalloc(&cnt, 12));
  CUDA_CHECK(cudaMemsetAsync(cnt, 0, 12, st));
  launch(head_fp4_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head8, head8_s, q, s, cnt);
  unsigned h[3];
  CUDA_CHECK(cudaMemcpyAsync(h, cnt, 12, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(cnt));
  if (h[0] || h[2])
    die("dspark::head_fp4: %u groups without an MXFP4 scale for their simulated values, %u under a scale above 2",
        h[0], h[2]);
  return h[1];
}

void markov_fp8(const uint8_t* markov_head, uint8_t* q, uint8_t* s, cudaStream_t st) {
  launch(markov_fp8_kernel, dim3(kVocabRank / 32 * (kMarkov / 32) / 8), dim3(256), 0, st, false, markov_head, q, s);
}

// ---- EXPERIMENT, measurement only: the draft pass study's rounded weights ---------------------------------------

namespace {
// a warp per 32x32 block, lane = column; row i's 32 values are one group
__global__ void __launch_bounds__(256) sim_fp4_kernel(uint8_t* w, uint8_t* s, int N, int K, bool l1) {
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
#pragma unroll 4
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = l1 ? ((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64 : (size_t)n * K + k;
    const float v = attn::e4m3_to_f(w[off]);  // in units of the block's scale
    const float g = attn::fp4_e8m0_scale(attn::warp_max(fabsf(v)));
    const float q = __fmul_rn(attn::e2m1_to_f(attn::fp4_code(v, g)), g);
    w[off] = attn::f_to_e4m3(__fmul_rn(q, 0.5f));
  }
  if (lane == 0) s[blk] = (uint8_t)(s[blk] + 1);
}

__global__ void __launch_bounds__(256) sim_fp8_l2_kernel(uint8_t* w, int N, int K) {
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(w + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 +
                                                   (k % 32) * 2));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const float r = __fmul_rn(attn::e4m3_to_f(attn::fp8_code(v[i], sc)), sc);  // exact in bf16
    *reinterpret_cast<uint16_t*>(w + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2) =
        attn::f2bf(r);
  }
}
}  // namespace

void sim_fp4(uint8_t* w, uint8_t* s, int N, int K, bool l1, cudaStream_t st) {
  if (N % 32 || K % (l1 ? 64 : 32)) die("dspark::sim_fp4: %d x %d", N, K);
  launch(sim_fp4_kernel, dim3((N / 32 * (K / 32) + 7) / 8), dim3(256), 0, st, false, w, s, N, K, l1);
}

void sim_fp8_l2(uint8_t* w, int N, int K, cudaStream_t st) {
  if (N % 32 || K % 32) die("dspark::sim_fp8_l2: %d x %d", N, K);
  launch(sim_fp8_l2_kernel, dim3((N / 32 * (K / 32) + 7) / 8), dim3(256), 0, st, false, w, N, K);
}

Comm* standin_comm() {
  static StandinComm c;
  return &c;
}

// ---- Draft -----------------------------------------------------------------------------------------------------

struct Draft::Buf {
  void* arena = nullptr;
  // accept
  uint8_t *hq, *hs;
  int* start;
  uint16_t *mp_r, *mp, *main_x, *mkv_r, *mkv;
  attn::Window ring[kBlocks];
  // draft
  int *pos, *lo, *hi;
  uint16_t *xa, *xb;
  float *chunks_r, *chunks, *pre, *post, *comb;
  uint16_t *y, *qa_r, *kvp_r, *qakv_r, *qa, *kvp, *qb, *o, *part, *sub, *hx, *hxn, *emb;
  uint8_t *xq, *xs, *qq, *qs, *oq, *os;
  float *so, *sml, *lg_r, *lg, *wts, *ymoe, *logits, *dl;
  int* idx;
  void* moe_ws;
  Cand *cta, *cand, *gcand;
  Cand2 *cta2, *cand2, *gcand2, *graw4;
  MarkovPkt *pkt_cta, *pkt_out;
  unsigned* counter;
  int* ids;
  float* conf;
  // EXPERIMENT: the probe's, in their own arena (enable_probe)
  void* probe_arena = nullptr;
  int *pr_forced, *pr_ids;
  float *pr_dl, *pr_conf, *pr_rec, *pr_grec;
  uint16_t* pr_emb;
  Cand* pr_cand;
  ProbeOut* pr_out;
  // B3 phase 2a: a batch pass's buffers (enable_batch), draft()'s at kBatchRows rows, in their own arena; per
  // entry its anchor and results (bstart, bids [8], bconf [16]); the Markov chain's candidates [kDraft][4]
  void* batch_arena = nullptr;
  int *bstart, *bids;
  float* bconf;
  int *bpos, *blo, *bhi;
  uint16_t *bxa, *bxb;
  float *bchunks_r, *bchunks, *bpre, *bpost, *bcomb;
  uint16_t *by, *bqa_r, *bkvp_r, *bqa, *bkvp, *bqb, *bo, *bpart, *bsub, *bhx, *bhxn, *bemb;
  uint8_t *bxq, *bxs, *bqq, *bqs, *boq, *bos;
  float *bso, *bsml, *blg_r, *blg, *bwts, *bymoe, *blogits, *bdl, *bcf_rec, *bcf_grec;
  int* bidx;
  void* bmoe_ws;
  void* bpws;  // wide64: moe_prefill's workspace (the wide pass)
  dsk::CapScratch* bcap;
  Cand *bcta, *bcand, *bgcand;
  Cand2 *bcta2, *bcand2, *bgcand2, *bgraw4;
  unsigned* bcounter;
};

namespace {
struct DraftW6 { const uint8_t *wqa = nullptr, *sqa = nullptr, *wkv = nullptr, *skv = nullptr, *wqb = nullptr, *sqb = nullptr, *woa = nullptr, *soa = nullptr, *wob = nullptr, *sob = nullptr; };
DraftW6 g_dw6[kBlocks];
bool g_dw6_on = false;
}  // namespace

Draft::Draft(const Weights& w, int rank, Comm* comm, const float2* table, int slots)
    : w_(w), rank_(rank), comm_(comm), table_(table), slots_(slots), b_(new Buf) {
  if (rank < 0 || rank >= kRanks || !comm || !table || slots < 1) die("dspark::Draft: rank %d, %d slots", rank, slots);
  Buf& b = *b_;
  // one arena, carved in two passes: sizes, then pointers
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  constexpr size_t R = kDraft, A = kMaxAcc;
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.hq, A * kMainK), take(b.hs, A * kMainK / 32), take(b.start, 4);
    take(b.mp_r, A * 1280 * 2), take(b.mp, A * kDim * 2), take(b.main_x, A * kDim * 2);
    take(b.mkv_r, kBlocks * A * 128 * 2), take(b.mkv, kBlocks * A * 512 * 2);
    for (attn::Window& r : b.ring) take(r.kv, slots_ * attn::kRing * 512), take(r.sc, slots_ * attn::kRing * 16);
    take(b.pos, R * 4), take(b.lo, R * 4), take(b.hi, R * 4);
    take(b.xa, kStreamBytes), take(b.xb, kStreamBytes);
    take(b.chunks_r, kChunkBytes), take(b.chunks, kChunkBytes * kRanks);
    take(b.pre, R * 4 * 4), take(b.post, R * 4 * 4), take(b.comb, R * 16 * 4);
    take(b.y, R * kDim * 2), take(b.xq, R * kDim), take(b.xs, R * kDim / 32);
    take(b.qa_r, R * 320 * 2), take(b.kvp_r, R * 128 * 2), take(b.qakv_r, R * 448 * 2), take(b.qa, R * kQLora * 2), take(b.kvp, R * 512 * 2);
    take(b.qq, R * kQLora), take(b.qs, R * kQLora / 32), take(b.qb, R * 8192 * 2);
    take(b.so, R * kSplits * 16 * 512 * 4), take(b.sml, R * kSplits * 16 * 2 * 4), take(b.o, R * 8192 * 2);
    take(b.oq, R * 2048), take(b.os, R * 2048 / 32), take(b.part, R * kDim * 2), take(b.sub, R * kDim * 2);
    take(b.lg_r, R * 32 * 4), take(b.lg, R * kExperts * 4), take(b.idx, R * kTopKPad * 4), take(b.wts, R * kTopKPad * 4);
    take(b.ymoe, R * kDim * 4), take(b.moe_ws, dsk::moe_workspace_bytes());
    take(b.hx, R * kDim * 2), take(b.hxn, R * kDim * 2), take(b.logits, R * kVocabRank * 4), take(b.dl, R * kVocabRank * 4);
    take(b.emb, R * kMarkov * 2), take(b.cta, kMarkovCtas * sizeof(Cand)), take(b.cand, 8 * sizeof(Cand));
    take(b.gcand, 8 * sizeof(Cand)), take(b.cta2, kMarkovCtas * sizeof(Cand2)), take(b.cand2, 8 * sizeof(Cand2));
    take(b.gcand2, 8 * sizeof(Cand2)), take(b.graw4, 8 * kRanks * sizeof(Cand2));
    take(b.pkt_cta, kMarkovCtas * sizeof(MarkovPkt)), take(b.pkt_out, 8 * sizeof(MarkovPkt));
    take(b.counter, 4), take(b.ids, 8 * 4), take(b.conf, 16 * 4);
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.arena, off));
      CUDA_CHECK(cudaMemset(b.arena, 0, off));
      base = static_cast<char*>(b.arena);
    }
  }
  ids_ = b.ids;
  conf_ = b.conf;
  g_max_exp.solo_dl_f32 = b.dl;
  if (maximal_verify_enabled() && !g_max_exp.q_valid) {
    CUDA_CHECK(cudaMalloc(&g_max_exp.q_valid, (size_t)kMaxEnts));
    CUDA_CHECK(cudaMemset(g_max_exp.q_valid, 0, (size_t)kMaxEnts));
  }
  if (maximal_verify_enabled() && !g_max_exp.solo_qm) {
    CUDA_CHECK(cudaMalloc(&g_max_exp.solo_qm, (size_t)kDraft * sizeof(float)));
    CUDA_CHECK(cudaMemset(g_max_exp.solo_qm, 0, (size_t)kDraft * sizeof(float)));
  }
  if (tree_verify_env_dspark() && (maximal_verify_enabled() || tree_greedy_env_dspark()) && !g_tree_exp.dl_tree) {
    const int n_dl = ytree_env_dspark() ? 2 : 1;
    const int n_t3 = ytree_env_dspark() ? w38_5::kYTreeMaxDepths : 1;
    CUDA_CHECK(cudaMalloc(&g_tree_exp.dl_tree, (size_t)n_dl * kVocabRank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_tree_exp.info, sizeof(TreeDraftInfo)));
    CUDA_CHECK(cudaMalloc(&g_tree_exp.t3_send, (size_t)n_t3 * sizeof(TreeTop3Part)));
    CUDA_CHECK(cudaMalloc(&g_tree_exp.t3_recv, (size_t)kRanks * n_t3 * sizeof(TreeTop3Part)));
    CUDA_CHECK(cudaMalloc(&g_tree_exp.b1_cta, (size_t)kMarkovCtas * sizeof(TreeB1Part)));
    CUDA_CHECK(cudaMalloc(&g_tree_exp.b1_send, sizeof(TreeB1Part)));
    CUDA_CHECK(cudaMalloc(&g_tree_exp.b1_recv, (size_t)kRanks * sizeof(TreeB1Part)));
    CUDA_CHECK(cudaMalloc(&g_tree_exp.b1_ctr, sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(g_tree_exp.info, 0, sizeof(TreeDraftInfo)));
    CUDA_CHECK(cudaMemset(g_tree_exp.b1_ctr, 0, sizeof(unsigned)));
    if (rank == 0)
      std::fprintf(stderr,
                   "dspark: DSGB10_TREE_VERIFY=1 (exact Plackett-Luce top-3%s%s + Branch-1 Markov, %.2f MB VRAM)\n",
                   tree_greedy_env_dspark() ? " + DSGB10_TREE_GREEDY=1 T=0" : "",
                   ytree_env_dspark() ? " + DSGB10_YTREE=1 L_fork=1..3" : "",
                   0.25 * n_dl);
  }
  if (w38_5::SamSoftPriorConfig::get().enabled && !g_w38_5_sp.ring_h) {
    CUDA_CHECK(cudaHostAlloc(&g_w38_5_sp.ring_h, (size_t)w38_5::kSoftPriorRingSlots * sizeof(w38_5::DeviceSamSoftPriorTable),
                             cudaHostAllocMapped));
    std::memset(g_w38_5_sp.ring_h, 0, (size_t)w38_5::kSoftPriorRingSlots * sizeof(w38_5::DeviceSamSoftPriorTable));
    CUDA_CHECK(cudaMalloc(&g_w38_5_sp.tbl_d, sizeof(w38_5::DeviceSamSoftPriorTable)));
    CUDA_CHECK(cudaMalloc(&g_w38_5_sp.live_ctx_d, (size_t)w38_5::kSoftPriorCtxLen * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&g_w38_5_sp.live_len_d, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&g_w38_5_sp.draft_ctx_d, (size_t)w38_5::kSoftPriorCtxLen * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&g_w38_5_sp.draft_len_d, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&g_w38_5_sp.save_d, (size_t)kDraft * sizeof(w38_5::SamSoftPriorSave)));
    CUDA_CHECK(cudaMemset(g_w38_5_sp.tbl_d, 0, sizeof(w38_5::DeviceSamSoftPriorTable)));
    CUDA_CHECK(cudaMemset(g_w38_5_sp.live_len_d, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(g_w38_5_sp.draft_len_d, 0, sizeof(int32_t)));
    g_w38_5_sp.vbase = kVocabRank * rank;
    if (rank == 0) {
      const auto& sc = w38_5::SamSoftPriorConfig::get();
      std::fprintf(stderr,
                   "dspark: DSGB10_SAM_SOFT_PRIOR=1 active (w=%.2f, max=%.2f, min_len=%d, scan=%d, 0-TVD lossless)\n",
                   sc.w_sam, sc.delta_max, sc.min_match_len, sc.max_scan);
    }
  }
  if (w38_5::HfdConfig::get().enabled && !g_w38_5_hfd.F_d) {
    CUDA_CHECK(cudaMalloc(&g_w38_5_hfd.F_d, (size_t)kVocabRank * w38_5::kHfdRank * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&g_w38_5_hfd.b_d, (size_t)kVocabRank * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&g_w38_5_hfd.logits_hfd, (size_t)kDraft * kVocabRank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_w38_5_hfd.key_d, (size_t)w38_5::kHfdRank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_w38_5_hfd.in_think_d, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(g_w38_5_hfd.F_d, 0, (size_t)kVocabRank * w38_5::kHfdRank * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemset(g_w38_5_hfd.b_d, 0, (size_t)kVocabRank * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemset(g_w38_5_hfd.in_think_d, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaHostAlloc(&g_w38_5_hfd.prime_b_h, (size_t)kVocabRank * sizeof(uint16_t), cudaHostAllocDefault));
    g_w38_5_hfd.prime_cnt_h = new int32_t[kVocabRank]();
    g_w38_5_hfd.membed = w_.markov_embed;
    g_w38_5_hfd.vbase = kVocabRank * rank;
    g_w38_5_hfd.rank = rank;
    if (rank == 0) {
      const auto& hc = w38_5::HfdConfig::get();
      std::fprintf(stderr,
                   "dspark: DSGB10_HFD_FASTWEIGHTS=1 active (R=%d, think_guard=%d, prime=%.2f, pa=%.2f/%.2f, max_d=%.2f, 2.13 MB L2-res, 0-TVD)\n",
                   w38_5::kHfdRank, (int)hc.think_guard, hc.prime_scale, hc.pa_eta_b, hc.pa_eta_f, hc.max_delta);
    }
  }
  if (const char* e = getenv("DSGB10_DRAFT_FP4"); e && atoi(e) > 0) {
    const int dfp4 = atoi(e);
    solo_fp8_dense_ = (dfp4 & 32) != 0;
    auto mk4 = [&](const uint8_t* W8, const uint8_t* S8, int N, int K, const uint8_t*& W4, const uint8_t*& S4) {
      uint8_t *w4 = nullptr, *s4 = nullptr;
      CUDA_CHECK(cudaMalloc(&w4, (size_t)N * K / 2));
      CUDA_CHECK(cudaMalloc(&s4, (size_t)N * K / 32));
      dsk::quant_fp8_to_mxf4_l3(W8, S8, w4, s4, N, K, nullptr);
      W4 = w4;
      S4 = s4;
    };
    if (dfp4 & 16) mk4(w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, w_.main_proj_4, w_.main_proj_4s);
    if ((dfp4 & 64) && w_.head8) mk4(w_.head8, w_.head8_s, kVocabRank, kDim, w_.head4_l3, w_.head4_l3s);
    for (int i = 0; i < kBlocks; ++i) {
      BlockW& bw = w_.b[i];
      if (dfp4 & 1) {
        mk4(bw.moe.sh_w1, bw.moe.sh_s1, 576, kDim, bw.moe.sh_w1_4, bw.moe.sh_s1_4);
        mk4(bw.moe.sh_w3, bw.moe.sh_s3, 576, kDim, bw.moe.sh_w3_4, bw.moe.sh_s3_4);
        mk4(bw.moe.sh_w2, bw.moe.sh_s2, kDim, 576, bw.moe.sh_w2_4, bw.moe.sh_s2_4);
      }
      if (dfp4 & 2) mk4(bw.wo_b, bw.wo_b_s, kDim, 2048, bw.wo_b_4, bw.wo_b_4s);
      if (dfp4 & 4) mk4(bw.wo_a, bw.wo_a_s, 2048, 4096, bw.wo_a_4, bw.wo_a_4s);
      if (dfp4 & 8) mk4(bw.wq_b, bw.wq_b_s, 8192, kQLora, bw.wq_b_4, bw.wq_b_4s);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    if (rank_ == 0) std::printf("dspark: rank 0: DSGB10_DRAFT_FP4=%d (100%% output-lossless)\n", dfp4);
  }
  {
    const char* ew6 = getenv("DSGB10_DRAFT_W6");
    if ((!ew6 || atoi(ew6) != 0) && solo_fp8_dense_) {
      auto mk6 = [&](const uint8_t* W8, const uint8_t* S8, int N, int K, const uint8_t*& W6, const uint8_t*& S6) {
        uint8_t *w6 = nullptr, *s6 = nullptr;
        CUDA_CHECK(cudaMalloc(&w6, (size_t)(N / 8) * (K / 64) * 384));
        CUDA_CHECK(cudaMalloc(&s6, (size_t)N * (K / 32)));
        dsk::quant_fp8_to_mxf6(W8, S8, w6, s6, N, K, nullptr);
        W6 = w6; S6 = s6;
      };
      for (int i = 0; i < kBlocks; ++i) {
        const BlockW& bw = w_.b[i];
        uint8_t *wqakv = nullptr, *sqakv = nullptr;
        const size_t wqa_bytes = (size_t)(320 / 8) * (kDim / 64) * 384;
        const size_t sqa_bytes = (size_t)320 * (kDim / 32);
        CUDA_CHECK(cudaMalloc(&wqakv, (size_t)(448 / 8) * (kDim / 64) * 384));
        CUDA_CHECK(cudaMalloc(&sqakv, (size_t)448 * (kDim / 32)));
        dsk::quant_fp8_to_mxf6(bw.wq_a, bw.wq_a_s, wqakv, sqakv, 320, kDim, nullptr);
        dsk::quant_fp8_to_mxf6(bw.wkv, bw.wkv_s, wqakv + wqa_bytes, sqakv + sqa_bytes, 128, kDim, nullptr);
        g_dw6[i].wqa = wqakv; g_dw6[i].sqa = sqakv;
        g_dw6[i].wkv = wqakv + wqa_bytes; g_dw6[i].skv = sqakv + sqa_bytes;
        mk6(bw.wq_b, bw.wq_b_s, 8192, kQLora, g_dw6[i].wqb, g_dw6[i].sqb);
        mk6(bw.wo_a, bw.wo_a_s, 2048, 4096, g_dw6[i].woa, g_dw6[i].soa);
        mk6(bw.wo_b, bw.wo_b_s, kDim, 2048, g_dw6[i].wob, g_dw6[i].sob);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      g_dw6_on = true;
      if (rank_ == 0)
        std::fprintf(stderr, "dspark: rank 0: DSGB10_DRAFT_W6=1 (MXFP6 E2M3 solo dense wqa/wkv/wqb/woa/wob)\n");
    }
  }
  {  // blk7: the block rows into device memory, read back (every rank the same environment)
    int* o;
    int got[2] = {-1, -1};
    CUDA_CHECK(cudaMalloc(&o, 8));
    const int k7p = (getenv("DSGB10_K7_PROTECT") && atoi(getenv("DSGB10_K7_PROTECT")) != 0) ? 1 : 0;
    if (k7p && rank == 0) std::fprintf(stderr, "dspark: rank 0: DSGB10_K7_PROTECT=1 (rows 0..4 attend <= p+5 during K=7 blocks)\n");
    nd_set_kernel<<<1, 1>>>(draft_rows(), draft_rows_batch(), k7p);
    nd_get_kernel<<<1, 1>>>(o);
    CUDA_CHECK(cudaMemcpy(got, o, 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(o));
    if (got[0] != draft_rows() || got[1] != draft_rows_batch()) die("dspark::Draft: block rows %d %d on the device", got[0], got[1]);
    if (rank == 0)
      std::fprintf(stderr, "dspark: block rows %d (one session, DSGB10_DRAFT_MAX), %d (batch passes, DSGB10_DRAFT_MAXB; %d entries a narrow pass)\n",
                   got[0], got[1], batch_ents());
  }
  if (const char* v = getenv("DSPARK_VROWS")) {  // EXPERIMENT, bench only
    vrows_ = atoi(v);
    if (vrows_ < 64 || vrows_ > kVocabRank || vrows_ % 64) die("DSPARK_VROWS=%s", v);
  }
}

void get_maximal_export(const float** solo_dl_f32, const uint16_t** batch_dl_bf16,
                        uint8_t** q_valid, float inv_td[kDraft]) {
  if (solo_dl_f32) *solo_dl_f32 = g_max_exp.solo_dl_f32;
  if (batch_dl_bf16) *batch_dl_bf16 = g_max_exp.batch_dl_bf16;
  if (q_valid) *q_valid = g_max_exp.q_valid;
  if (inv_td) for (int j = 0; j < kDraft; ++j) inv_td[j] = g_max_exp.inv_td[j];
}

void get_tree_export(const float** dl_tree_f32, const void** tree_info) {
  if (dl_tree_f32) *dl_tree_f32 = g_tree_exp.dl_tree;
  if (tree_info) *tree_info = g_tree_exp.info;
}

void set_pf_mailbox(void* mb_dev, const uint32_t* active_seq_dev) {
  g_pf_exp.mb = static_cast<DraftPfSlotDspark*>(mb_dev);
  g_pf_exp.active_seq = active_seq_dev;
}

// ---- W38-5 Exported Hooks (called by model/spec.cu and server/cmd.cpp / server/serve.cpp) ----------
bool w38_5_sam_enabled() { return w38_5::SamSoftPriorConfig::get().enabled; }
bool w38_5_hfd_enabled() { return w38_5::HfdConfig::get().enabled; }
bool w38_5_ytree_enabled() { return w38_5::YTreeConfig::get().enabled; }

void w38_5_sam_prepare_host(const int32_t* prompt, size_t prompt_len,
                            const int32_t* gen, size_t gen_len,
                            int32_t tage_tok0, int32_t tage_len0, float tage_conf0) {
  const auto& cfg = w38_5::SamSoftPriorConfig::get();
  if (!cfg.enabled || !g_w38_5_sp.ring_h) return;
  w38_5::build_sam_soft_prior_table(g_w38_5_sp.pending_h, prompt, prompt_len, gen, gen_len, cfg,
                                    tage_tok0, tage_len0, tage_conf0);
  g_w38_5_sp.pending_valid = true;
}

void w38_5_sam_commit_slot(uint64_t step_id) {
  if (!w38_5::SamSoftPriorConfig::get().enabled || !g_w38_5_sp.ring_h) return;
  auto& slot = g_w38_5_sp.ring_h[step_id % w38_5::kSoftPriorRingSlots];
  if (g_w38_5_sp.pending_valid) {
    slot = g_w38_5_sp.pending_h;
    slot.step_tag = static_cast<uint32_t>(step_id);
    g_w38_5_sp.pending_valid = false;
  } else {
    slot.step_tag = static_cast<uint32_t>(step_id);
    slot.active = 0u;
  }
}

void w38_5_sam_bind_step(const uint32_t* step_ptr, const int32_t* spec_ptr, int32_t k_spec_given,
                         const int32_t* count_ptr, const int32_t* fb, cudaStream_t s) {
  if (!w38_5::SamSoftPriorConfig::get().enabled || !g_w38_5_sp.ring_h || !g_w38_5_sp.tbl_d) return;
  w38_5_sam_bind_kernel<<<1, 128, 0, s>>>(g_w38_5_sp.ring_h, step_ptr, spec_ptr, k_spec_given,
                                          count_ptr, fb, g_w38_5_sp.tbl_d,
                                          g_w38_5_sp.live_ctx_d, g_w38_5_sp.live_len_d);
  CUDA_CHECK(cudaGetLastError());
}

void w38_5_hfd_host_prime(const int32_t* prompt, size_t n) {
  const auto& cfg = w38_5::HfdConfig::get();
  if (!cfg.enabled || !g_w38_5_hfd.prime_b_h || !g_w38_5_hfd.prime_cnt_h) return;
  w38_5::hfd_compute_swr_prime_host(prompt, n, g_w38_5_hfd.vbase, kVocabRank, cfg,
                                    g_w38_5_hfd.prime_b_h, g_w38_5_hfd.prime_cnt_h);
  g_w38_5_hfd.prime_pending = true;
}

void w38_5_hfd_apply_prime(cudaStream_t s) {
  if (!w38_5::HfdConfig::get().enabled || !g_w38_5_hfd.F_d || !g_w38_5_hfd.prime_pending) return;
  g_w38_5_hfd.prime_pending = false;
  CUDA_CHECK(cudaMemsetAsync(g_w38_5_hfd.F_d, 0, (size_t)kVocabRank * w38_5::kHfdRank * sizeof(uint16_t), s));
  CUDA_CHECK(cudaMemcpyAsync(g_w38_5_hfd.b_d, g_w38_5_hfd.prime_b_h, (size_t)kVocabRank * sizeof(uint16_t),
                             cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemsetAsync(g_w38_5_hfd.in_think_d, 0, sizeof(int32_t), s));
}

void w38_5_hfd_step_update(const int32_t* spec_ptr, int32_t k_spec_verify, const int32_t* rows_ptr,
                           const int32_t* in_toks, const int32_t* pos0_ptr, const int32_t* slot0_ptr,
                           const int32_t* count_ptr, const int32_t* fb,
                           const int32_t* tree_active, const int32_t* tree_tau, const int32_t* tree_path,
                           const int32_t* dsml_state, int32_t max_units, cudaStream_t s) {
  const auto& cfg = w38_5::HfdConfig::get();
  if (!cfg.enabled || !g_w38_5_hfd.F_d || !g_w38_5_hfd.b_d) return;
  w38_5_hfd_pa_update_kernel<<<1, 32, 0, s>>>(spec_ptr, k_spec_verify, rows_ptr, in_toks, pos0_ptr, slot0_ptr,
                                              count_ptr, fb, tree_active, tree_tau, tree_path,
                                              dsml_state, max_units, g_w38_5_hfd.membed,
                                              g_w38_5_hfd.F_d, g_w38_5_hfd.b_d, g_w38_5_hfd.in_think_d,
                                              g_w38_5_hfd.vbase, cfg);
  CUDA_CHECK(cudaGetLastError());
}

const float* get_maximal_solo_qm() { return g_max_exp.solo_qm; }

Draft::~Draft() {
  if (g_max_exp.solo_dl_f32 == b_->dl) {
    cudaFree(g_max_exp.q_valid);
    cudaFree(g_max_exp.solo_qm);
    g_max_exp = DraftMaximalExport{};
    cudaFree(g_tree_exp.dl_tree);
    cudaFree(g_tree_exp.info);
    cudaFree(g_tree_exp.t3_send);
    cudaFree(g_tree_exp.t3_recv);
    cudaFree(g_tree_exp.b1_cta);
    cudaFree(g_tree_exp.b1_send);
    cudaFree(g_tree_exp.b1_recv);
    cudaFree(g_tree_exp.b1_ctr);
    g_tree_exp = DraftTreeExport{};
    if (g_w38_5_sp.ring_h) cudaFreeHost(g_w38_5_sp.ring_h);
    cudaFree(g_w38_5_sp.tbl_d);
    cudaFree(g_w38_5_sp.live_ctx_d);
    cudaFree(g_w38_5_sp.live_len_d);
    cudaFree(g_w38_5_sp.draft_ctx_d);
    cudaFree(g_w38_5_sp.draft_len_d);
    cudaFree(g_w38_5_sp.save_d);
    g_w38_5_sp = SamSoftPriorState{};
    cudaFree(g_w38_5_hfd.F_d);
    cudaFree(g_w38_5_hfd.b_d);
    cudaFree(g_w38_5_hfd.logits_hfd);
    cudaFree(g_w38_5_hfd.key_d);
    cudaFree(g_w38_5_hfd.in_think_d);
    if (g_w38_5_hfd.prime_b_h) cudaFreeHost(g_w38_5_hfd.prime_b_h);
    delete[] g_w38_5_hfd.prime_cnt_h;
    g_w38_5_hfd = HfdRuntimeState{};
  }
  cudaFree(b_->arena);
  cudaFree(b_->probe_arena);
  cudaFree(b_->batch_arena);
  delete b_;
}

const float* Draft::logits() const { return b_->dl; }
attn::Window Draft::window(int b) const { return win(b, nullptr); }

void Draft::use_slot(int s) {
  if (s < 0 || s >= slots_) die("dspark::Draft: slot %d of %d", s, slots_);
  cur_ = s;
}

attn::Window Draft::win(int b, const int* slot) const {
  constexpr size_t kv = attn::kRing * 512, sc = attn::kRing * 16;
  attn::Window w = b_->ring[b];  // slot 0's
  if (slot && slots_ > 1) {
    w.slot = slot, w.kv_stride = kv, w.sc_stride = sc;
  } else {
    w.kv += cur_ * kv, w.sc += cur_ * sc;
  }
  return w;
}

namespace {
// tests: a Taps pointer gets a copy out, an Inject pointer is copied in (null: nothing, so no graph node)
void tap(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  if (dst) CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s));
}
void copy_in(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  if (src) CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s));
}
void tap_mix(float* dst, const float* pre, const float* post, const float* comb, cudaStream_t s) {
  if (!dst) return;
  CUDA_CHECK(cudaMemcpy2DAsync(dst, 24 * 4, pre, 16, 16, kDraft, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaMemcpy2DAsync(dst + 4, 24 * 4, post, 16, 16, kDraft, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaMemcpy2DAsync(dst + 8, 24 * 4, comb, 64, 64, kDraft, cudaMemcpyDeviceToDevice, s));
}
}  // namespace

void Draft::accept_async_proj(const uint16_t* mh, int rows, cudaStream_t s) {
  Buf& b = *b_;
  const int m = std::max(1, std::min(rows, kMaxAcc));
  accept_prep_async_kernel<<<dim3(kMainK / 256, kMaxAcc), 256, 0, s>>>(mh, m, b.hq, b.hs, b.mp_r);
  CUDA_CHECK(cudaGetLastError());
  if (w_.main_proj_4)
    dsk::gemv_mxf4(b.hq, b.hs, m, w_.main_proj_4, w_.main_proj_4s, kDim / kRanks, kMainK, bf(b.mp_r),
                   dsk::GemvCfg{1, 1, 8}, s);
  else {
    dsk::GemvCfg c8{1, 1, 16}; c8.tiled = true;
    dsk::gemv_fp8(b.hq, b.hs, m, w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, bf(b.mp_r), c8, s);
  }
}

void Draft::accept(const uint16_t* mh, const int* count, const int* pos0, cudaStream_t s, const int* slot,
                   const int* row0, int* start_out, bool proj_ready) {
  Buf& b = *b_;
  dsk::GemvCfg c8{1, 1, 16}, c8k{1, 1, 8};
  c8.tiled = c8k.tiled = true;
  tap(taps.main_hidden, mh, (size_t)kMaxAcc * kMainK * 2, s);
  if (proj_ready && !row0) {
    accept_start_kernel<<<1, 32, 0, s>>>(count, pos0, start_out ? start_out : b.start);
    CUDA_CHECK(cudaGetLastError());
  } else {
    launch(accept_prep_kernel, dim3(kMainK / 256, kMaxAcc), dim3(256), 0, s, true, mh, count, pos0, row0, b.hq, b.hs,
           start_out ? start_out : b.start);
    if (w_.main_proj_4)
      dsk::gemv_mxf4(b.hq, b.hs, kMaxAcc, w_.main_proj_4, w_.main_proj_4s, kDim / kRanks, kMainK, bf(b.mp_r),
                     dsk::GemvCfg{1, 1, 8}, s);
    else
      dsk::gemv_fp8(b.hq, b.hs, kMaxAcc, w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, bf(b.mp_r), c8, s);
  }
  const GatherSeg g{b.mp_r, 1280 * 2, b.mp, kDim * 2, 1280 * 2, kMaxAcc};
  comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of main_proj's outputs
  dsk::Fp8Seg seg[kBlocks];
  GatherSeg gk[kBlocks];
  attn::KvSets sets;
  sets.n = kBlocks;
  for (int i = 0; i < kBlocks; ++i) {
    uint16_t *part = b.mkv_r + (size_t)i * kMaxAcc * 128, *full = b.mkv + (size_t)i * kMaxAcc * 512;
    seg[i] = {w_.b[i].wkv, w_.b[i].wkv_s, bf(part), 128};
    gk[i] = {part, 128 * 2, full, 512 * 2, 128 * 2, kMaxAcc};
    sets.s[i] = {full, w_.b[i].kv_norm, win(i, slot)};
  }
  dsk::gemv_fp8_norm(bf(b.mp), bf(w_.main_norm), kEps, kMaxAcc, seg, kBlocks, kDim, c8k, s, bf(b.main_x));
  tap(taps.main_x, b.main_x, (size_t)kMaxAcc * kDim * 2, s);
  comm_->all_gather(gk, kBlocks, s);  // COLLECTIVE: all-gather of the 3 blocks' wkv(main_x)
  attn::kv_write_sets(sets, kMaxAcc, count, pos0, table_, true, s);
}

// Wave 7A-4: wide batched accept for all rows of a wide batch verify step or batch_prefill step.
// Reads main_proj and wkv[0..2] ONCE per chunk of <= 256 rows (2 all_gathers vs 2*S), reusing batch_arena scratch.
void Draft::accept_wide_async_proj(const uint16_t* mh, int rows, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.batch_arena || rows < 1 || rows > 256) return;
  constexpr int kChunk = 256;
  uint8_t* hq = reinterpret_cast<uint8_t*>(b.bxa);
  uint8_t* hs = hq + (size_t)kChunk * kMainK;
  uint16_t* mp_r = b.bxb;
  if (rows <= dsk::kMaxRows) {
    dsk::act_quant(bf(mh), rows, kMainK, hq, hs, s);
    if (w_.main_proj_4) {
      dsk::gemv_mxf4(hq, hs, rows, w_.main_proj_4, w_.main_proj_4s, kDim / kRanks, kMainK, bf(mp_r), dsk::GemvCfg{1, 1, 8}, s);
    } else {
      dsk::GemvCfg cmp{1, 1, 8}; cmp.tiled = true;
      dsk::gemv_fp8(hq, hs, rows, w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, bf(mp_r), cmp, s);
    }
  } else if (w_.main_proj_4) {
    dsk::quant_mxf4_perm_p(bf(mh), rows, kMainK, hq, hs, s);
    dsk::gemm_mxf4_k64_p(hq, hs, rows, w_.main_proj_4, w_.main_proj_4s, kDim / kRanks, kMainK, bf(mp_r), s);
  } else {
    dsk::act_quant(bf(mh), rows, kMainK, hq, hs, s);
    const dsk::Fp8Seg mseg{w_.main_proj, w_.main_proj_s, bf(mp_r), kDim / kRanks};
    dsk::gemm_fp8_p(hq, hs, rows, &mseg, 1, kMainK, s);
  }
}

void Draft::accept_wide(const uint16_t* mh, int rows, const int* pos, const int* slot, cudaStream_t s, bool proj_ready) {
  Buf& b = *b_;
  if (!b.batch_arena) die("dspark::Draft: accept_wide() before enable_batch()");
  if (rows < 1 || rows > kMaxHidden) die("dspark::Draft: accept_wide(%d)", rows);
  static const bool accept_chunk512 =
      getenv("DSGB10_DSPARK_ACCEPT_CHUNK512") && atoi(getenv("DSGB10_DSPARK_ACCEPT_CHUNK512")) != 0;
  int kChunk = 256;  // 256 * 1280 * 2 = 655,360 B <= RingComm::kBlock (1 MiB)
  if (accept_chunk512 && rows > 256) {
    // Exact buffer bounds from enable_batch() (b.bxa, b.bxb) and RingComm::kBlock (1 MiB in model/spec.cu):
    //   - RingComm::kBlock = 1,048,576 B -> main_proj gather 2,560 B/row -> max 408 rows (mult of 8, 1,044,480 B)
    //   - b.bxb = max(R_alloc * 40,960, 8,232,960) -> 32,160 B/row (e.g. slots_=36 -> 320 rows, slots_>=46 -> 408 rows)
    const size_t E = std::min<size_t>(kWideEnts, std::max(1, slots_));
    const size_t R_alloc = std::max<size_t>(16, (size_t)kDraft * E);
    constexpr size_t kAccBxa = (size_t)256 * kMainK + (size_t)256 * (kMainK / 32);
    constexpr size_t kAccBxb = (size_t)256 * (kDim / kRanks + 2 * kDim) * 2 + (size_t)256 * kDim +
                               (((size_t)256 * (kDim / 32) + 255) / 256 * 256) +
                               (size_t)kBlocks * 256 * (128 + 512) * 2;
    const size_t bxa_bytes = std::max(R_alloc * kHc * kDim * 2, kAccBxa);
    const size_t bxb_bytes = std::max(R_alloc * kHc * kDim * 2, kAccBxb);
    constexpr size_t kRingCommBlock = 1048576;
    constexpr int kMaxCommChunk = (int)((kRingCommBlock / ((size_t)(kDim / kRanks) * 2)) & ~(size_t)7);  // 408
    int best = 256;
    for (int c = 264; c <= std::min(512, kMaxCommChunk); c += 8) {
      const size_t need_a = (size_t)c * kMainK + (size_t)c * (kMainK / 32);
      const size_t need_b = (size_t)c * (kDim / kRanks + 2 * kDim) * 2 + (size_t)c * kDim +
                            (((size_t)c * (kDim / 32) + 255) / 256 * 256) +
                            (size_t)kBlocks * (size_t)c * (128 + 512) * 2;
      if (need_a <= bxa_bytes && need_b <= bxb_bytes) best = c;
      else break;
    }
    kChunk = best;
    static bool logged = false;
    if (!logged && rank_ == 0) {
      logged = true;
      std::fprintf(stderr,
                   "dspark: rank 0: DSGB10_DSPARK_ACCEPT_CHUNK512=1 -> safe kChunk=%d "
                   "(slots=%d bxb=%zu B comm_cap=%d rows; rows<=256 stays 256)\n",
                   kChunk, slots_, bxb_bytes, kMaxCommChunk);
    }
  }
  // Scratch carved out of b.bxa and b.bxb which are free before draft_batch_wide runs:
  uint8_t* hq = reinterpret_cast<uint8_t*>(b.bxa);
  uint8_t* hs = hq + (size_t)kChunk * kMainK;
  uint16_t* mp_r = b.bxb;
  uint16_t* mp = mp_r + (size_t)kChunk * (kDim / kRanks);
  uint16_t* mx = mp + (size_t)kChunk * kDim;
  uint8_t* xq = reinterpret_cast<uint8_t*>(mx + (size_t)kChunk * kDim);
  uint8_t* xs = xq + (size_t)kChunk * kDim;
  uint16_t* mkv_r = reinterpret_cast<uint16_t*>(xs + ((size_t)kChunk * (kDim / 32) + 255) / 256 * 256);
  uint16_t* mkv = mkv_r + (size_t)kBlocks * kChunk * 128;
  for (int r0 = 0; r0 < rows; r0 += kChunk) {
    const int m = std::min(kChunk, rows - r0);
    const uint16_t* mhp = mh + (size_t)r0 * kMainK;
    if (proj_ready && r0 == 0 && rows <= 256) {
      // Wave 28E: mp_r already computed on aux stream smh during Layer 39
    } else if (m <= dsk::kMaxRows) {
      dsk::act_quant(bf(mhp), m, kMainK, hq, hs, s);
      if (w_.main_proj_4) {
        dsk::gemv_mxf4(hq, hs, m, w_.main_proj_4, w_.main_proj_4s, kDim / kRanks, kMainK, bf(mp_r), dsk::GemvCfg{1, 1, 8}, s);
      } else {
        dsk::GemvCfg cmp{1, 1, 8}; cmp.tiled = true;
        dsk::gemv_fp8(hq, hs, m, w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, bf(mp_r), cmp, s);
      }
    } else if (w_.main_proj_4) {
      dsk::quant_mxf4_perm_p(bf(mhp), m, kMainK, hq, hs, s);
      dsk::gemm_mxf4_k64_p(hq, hs, m, w_.main_proj_4, w_.main_proj_4s, kDim / kRanks, kMainK, bf(mp_r), s);
    } else {
      dsk::act_quant(bf(mhp), m, kMainK, hq, hs, s);
      const dsk::Fp8Seg mseg{w_.main_proj, w_.main_proj_s, bf(mp_r), kDim / kRanks};
      dsk::gemm_fp8_p(hq, hs, m, &mseg, 1, kMainK, s);
    }
    const GatherSeg g{mp_r, (kDim / kRanks) * 2, mp, kDim * 2, (kDim / kRanks) * 2, m};
    comm_->all_gather(&g, 1, s);
    dsk::rmsnorm(bf(mp), bf(w_.main_norm), m, kDim, kEps, bf(mx), xq, xs, s);
    dsk::Fp8Seg seg[kBlocks];
    GatherSeg gk[kBlocks];
    attn::KvSets sets;
    sets.n = kBlocks;
    for (int i = 0; i < kBlocks; ++i) {
      uint16_t* part = mkv_r + (size_t)i * m * 128;
      uint16_t* full = mkv + (size_t)i * m * 512;
      seg[i] = {w_.b[i].wkv, w_.b[i].wkv_s, bf(part), 128};
      gk[i] = {part, 128 * 2, full, 512 * 2, 128 * 2, m};
      sets.s[i] = {full, w_.b[i].kv_norm, win(i, slot + r0)};
    }
    if (m <= dsk::kMaxRows) {
      dsk::GemvCfg ckv{1, 1, 8}; ckv.tiled = true;
      dsk::gemv_fp8_multi(xq, xs, m, seg, kBlocks, kDim, ckv, s);
    } else {
      dsk::gemm_fp8_p(xq, xs, m, seg, kBlocks, kDim, s);
    }
    comm_->all_gather(gk, kBlocks, s);
    attn::kv_write_sets_n(sets, m, pos + r0, table_, true, s);
  }
}

// mHC before a sublayer: this rank's projection chunks, gathered (or, with the whole projection, all 40 here),
// then the mixes, the pre-mix with the previous sublayer's pre (pre_in = pre: read, then overwritten with this
// sublayer's), the norm and act_quant -> y, xq, xs
void Draft::mix(const uint16_t* x, const float* fn, const float* fn_all, const float* scale, const float* base,
                const uint16_t* norm, cudaStream_t s) {
  Buf& b = *b_;
  const int nd = nd_cur_ ? nd_cur_ : draft_rows();
  const size_t chunk_bytes = (size_t)10 * nd * 25 * 4;  // this rank's 10 chunks of the rows
  if (fn_all) {
    attn::hc_project(x, nd, fn_all, 0, kHc * kDim, b.chunks, true, s, 0);
  } else {
    attn::hc_project(x, nd, fn, kDim * rank_, kDim * (rank_ + 1), b.chunks_r, true, s, kDim);
    const GatherSeg g{b.chunks_r, chunk_bytes, b.chunks, chunk_bytes, chunk_bytes, 1};
    comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the hc projection chunks (40 in rank order)
  }
  attn::hc_mix(x, b.chunks, kHcChunks, nd, scale, base, norm, b.pre, b.post, b.comb, b.y, b.xq, b.xs, true, s,
               b.pre);
}

void Draft::draft(const int* token, cudaStream_t s, const int* slot, int rows) {
  Buf& b = *b_;
  if (rows && (rows < kDraftModel || rows > draft_rows())) die("dspark::Draft: draft() of %d rows", rows);
  const int nd = rows ? rows : draft_rows();
  nd_cur_ = nd;
  if (rows) nd_set1_kernel<<<1, 1, 0, s>>>(nd);  // this body's rows, before its kernels read them
  const size_t stream_bytes = (size_t)nd * kHc * kDim * 2;
  // wq_b and wo_b with two MMA tiles per warp: half the CTAs, each row's sums as with one (~10 us less per block)
  dsk::GemvCfg c8k{1, 1, 8}, cqb{2, 1, 8}, cob{2, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8}, ch{2, 1, 16}, ch8{2, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  dsk::MoeCfg mc{};
  mc.down = 4;
  static const bool use_c3 = !getenv("DSGB10_MOE_COMPACT3") || atoi(getenv("DSGB10_MOE_COMPACT3")) != 0;
  mc.compact3 = use_c3;
  const size_t rows_bytes = (size_t)nd * kDim * 2;
  // the pass's prefetch sites (Comm::prefetch; nothing unless DSGB10_L2PF names "d:" budgets)
  static const bool d01_w6_pf = !getenv("DSGB10_D01_W6_PF") || atoi(getenv("DSGB10_D01_W6_PF")) != 0;
  auto pf_attn = [&](int site, int bi, const BlockW& w) {  // a block's attention weights, in the order it reads them
    if (d01_w6_pf && g_dw6_on && nd <= dsk::kLowRows) {
      const DraftW6& w6 = g_dw6[bi];
      const void* const p[4] = {w6.wqa, w6.wkv, w6.wqb, w6.woa};
      const size_t n[4] = {(size_t)320 * kDim * 3 / 4, (size_t)128 * kDim * 3 / 4,
                           (size_t)8192 * kQLora * 3 / 4, (size_t)2048 * 4096 * 3 / 4};
      comm_->prefetch(site, p, n, 4, s);
      return;
    }
    const bool pf4 = !solo_fp8_dense_;
    const void* const p[4] = {w.wq_a, w.wkv, (pf4 && w.wq_b_4) ? w.wq_b_4 : w.wq_b, (pf4 && w.wo_a_4) ? w.wo_a_4 : w.wo_a};
    const size_t n[4] = {(size_t)320 * kDim, (size_t)128 * kDim,
                         (pf4 && w.wq_b_4) ? (size_t)8192 * kQLora / 2 : (size_t)8192 * kQLora,
                         (pf4 && w.wo_a_4) ? (size_t)2048 * 4096 / 2 : (size_t)2048 * 4096};
    comm_->prefetch(site, p, n, 4, s);
  };
  pf_attn(0, 0, w_.b[0]);
  launch(draft_prep_kernel, dim3(nd), dim3(kDim / 8), 0, s, true, token, (const int*)b.start, w_.embed, b.xa,
         b.pos, b.lo, b.hi, b.pre, ids_);
  for (int i = 0; i < kBlocks; ++i) {
    const BlockW& w = w_.b[i];
    // ---- attention sublayer: SWA over the window's last 128 main positions and the block itself
    copy_in(b.xa, inject.stream[i], stream_bytes, s);
    copy_in(b.pre, inject.pre[i], nd * 16, s);
    mix(b.xa, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
    tap_mix(taps.mix[i][0], b.pre, b.post, b.comb, s);
    tap(taps.attn_in[i], b.y, rows_bytes, s);
    static const bool fuse_w6_qakv =
        getenv("DSGB10_DSPARK_W6_FUSE_QAKV") && atoi(getenv("DSGB10_DSPARK_W6_FUSE_QAKV")) != 0;
    const bool use_w6_qakv = fuse_w6_qakv && g_dw6_on && nd <= dsk::kLowRows;
    if (use_w6_qakv) {
      static bool logged_w6_qakv = false;
      if (!logged_w6_qakv && rank_ == 0) {
        std::fprintf(stderr, "dspark: rank 0: DSGB10_DSPARK_W6_FUSE_QAKV=1 (fused MXFP6 wqa+wkv 448-row single GEMV, 0-ULP)\n");
        logged_w6_qakv = true;
      }
      dsk::gemv_mxf6(b.xq, b.xs, nd, g_dw6[i].wqa, g_dw6[i].sqa, 448, kDim, bf(b.qakv_r), dsk::GemvCfg{1, 1, 8}, s);
    } else if (g_dw6_on && nd <= dsk::kLowRows) {
      dsk::gemv_mxf6(b.xq, b.xs, nd, g_dw6[i].wqa, g_dw6[i].sqa, 320, kDim, bf(b.qa_r), dsk::GemvCfg{1, 1, 8}, s);
      dsk::gemv_mxf6(b.xq, b.xs, nd, g_dw6[i].wkv, g_dw6[i].skv, 128, kDim, bf(b.kvp_r), dsk::GemvCfg{1, 1, 8}, s);
    } else {
      const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.qa_r), 320}, {w.wkv, w.wkv_s, bf(b.kvp_r), 128}};
      dsk::gemv_fp8_multi(b.xq, b.xs, nd, seg, 2, kDim, c8k, s);
    }
    const GatherSeg g[2] = {
        {use_w6_qakv ? b.qakv_r : b.qa_r, (size_t)(use_w6_qakv ? 448 : 320) * 2, b.qa, kQLora * 2, 320 * 2, nd},
        {use_w6_qakv ? (b.qakv_r + 320) : b.kvp_r, (size_t)(use_w6_qakv ? 448 : 128) * 2, b.kvp, 512 * 2, 128 * 2, nd}};
    comm_->all_gather(g, 2, s);  // COLLECTIVE: all-gather of wq_a's and wkv's outputs
    tap(taps.qa[i], b.qa, (size_t)nd * kQLora * 2, s);
    attn::DecodePrep a;
    a.pos = b.pos, a.table = table_, a.qa = b.qa, a.q_norm = w.q_norm, a.qq = b.qq, a.qs = b.qs;
    a.kv_pre = b.kvp, a.kv_norm = w.kv_norm, a.win = win(i, slot);
    attn::decode_prep(a, nd, true, s);
    const bool use4 = !solo_fp8_dense_;
    const bool use6 = g_dw6_on && nd <= dsk::kLowRows;
    if (use6)
      dsk::gemv_mxf6(b.qq, b.qs, nd, g_dw6[i].wqb, g_dw6[i].sqb, 8192, kQLora, bf(b.qb), dsk::GemvCfg{2, 1, 5}, s);
    else if (use4 && w.wq_b_4)
      dsk::gemv_mxf4(b.qq, b.qs, nd, w.wq_b_4, w.wq_b_4s, 8192, kQLora, bf(b.qb), dsk::GemvCfg{1, 1, 8}, s);
    else
      dsk::gemv_fp8(b.qq, b.qs, nd, w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.qb), cqb, s);
    tap(taps.q_pre[i], b.qb, (size_t)nd * 8192 * 2, s);
    const bool fuse_o8 = (use6 || (use4 && w.wo_a_4)) && !taps.attn_o[i];
    uint8_t* o8q = reinterpret_cast<uint8_t*>(b.o);
    uint8_t* o8s = o8q + (size_t)nd * 8192;
    attn::sparse_attn(b.qb, b.pos, {b.lo, b.hi}, nd, table_, win(i, slot), attn::Compressed{}, nullptr, 0, w.sink,
                      fuse_o8 ? nullptr : b.o, kSplits, {b.so, b.sml, kSplits}, s, true,
                      fuse_o8 ? o8q : nullptr, fuse_o8 ? o8s : nullptr);
    tap(taps.attn_o[i], b.o, (size_t)nd * 8192 * 2, s);
    if (use6) {
      if (!fuse_o8) dsk::act_quant(bf(b.o), nd, 8192, o8q, o8s, s);
      dsk::gemv_mxf6_woa(o8q, o8s, nd, g_dw6[i].woa, g_dw6[i].soa, 2048, 4096, 1024, b.oq, b.os, dsk::GemvCfg{2, 2, 8}, s);
    } else if (use4 && w.wo_a_4) {
      if (!fuse_o8) dsk::act_quant(bf(b.o), nd, 8192, o8q, o8s, s);
      dsk::gemv_mxf4_woa(o8q, o8s, nd, w.wo_a_4, w.wo_a_4s, 2048, 4096, 1024, b.oq, b.os, dsk::GemvCfg{1, 2, 8}, s);
    } else {
      dsk::gemv_woa(bf(b.o), nd, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s, b.oq, b.os);
    }
    if (use6)
      dsk::gemv_mxf6(b.oq, b.os, nd, g_dw6[i].wob, g_dw6[i].sob, kDim, 2048, bf(b.part), dsk::GemvCfg{2, 1, 8}, s);
    else if (use4 && w.wo_b_4)
      dsk::gemv_mxf4(b.oq, b.os, nd, w.wo_b_4, w.wo_b_4s, kDim, 2048, bf(b.part), dsk::GemvCfg{1, 1, 8}, s);
    else
      dsk::gemv_fp8(b.oq, b.os, nd, w.wo_b, w.wo_b_s, kDim, 2048, bf(b.part), cob, s);
    {  // draft-pass prefetch site 1: the router rows and the shared expert, under the all-reduce and the FFN's mHC front
      const bool sh4 = w.moe.sh_w1_4 != nullptr;
      const void* const p[4] = {w.gate_all, sh4 ? w.moe.sh_w1_4 : w.moe.sh_w1, sh4 ? w.moe.sh_w3_4 : w.moe.sh_w3,
                                sh4 ? w.moe.sh_w2_4 : w.moe.sh_w2};
      const size_t shn = sh4 ? (size_t)576 * kDim / 2 : (size_t)576 * kDim;
      const size_t n[4] = {w.gate_all ? (size_t)kExperts * kDim * 2 : 0, shn, shn, shn};
      comm_->prefetch(1, p, n, 4, s);
    }
    if (!comm_->all_reduce_hc(b.part, false, nd, b.xa, b.post, b.comb, b.xb, taps.attn_out[i] ? b.sub : nullptr, s)) {
      comm_->all_reduce(b.part, false, b.sub, (size_t)nd * kDim, s);
      attn::hc_post(b.sub, b.xa, b.post, b.comb, nd, b.xb, s, true);
    }
    tap(taps.attn_out[i], b.sub, rows_bytes, s);
    tap(taps.mid[i], b.xb, stream_bytes, s);
    // ---- FFN sublayer: 128 experts, top-3, and the shared expert
    copy_in(b.xb, inject.mid[i], stream_bytes, s);
    copy_in(b.pre, inject.attn_pre[i], nd * 16, s);
    mix(b.xb, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
    tap_mix(taps.mix[i][1], b.pre, b.post, b.comb, s);
    tap(taps.ffn_in[i], b.y, rows_bytes, s);
    if (w.gate_all) {
      dsk::gemv_bf16(bf(b.y), nd, w.gate_all, kExperts, kDim, b.lg, nullptr, cg, false, s);
    } else {
      dsk::gemv_bf16(bf(b.y), nd, w.gate, 32, kDim, b.lg_r, nullptr, cg, false, s);
      const GatherSeg gl{b.lg_r, 32 * 4, b.lg, kExperts * 4, 32 * 4, nd};
      comm_->all_gather(&gl, 1, s);  // COLLECTIVE: all-gather of the router logits
    }
    launch(router3_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const float*)b.lg, w.gate_bias, b.idx,
           b.wts, false);
    tap(taps.route_idx[i], b.idx, nd * kTopKPad * 4, s);
    tap(taps.route_w[i], b.wts, nd * kTopKPad * 4, s);
    dsk::moe(b.xq, b.xs, nd, b.idx, b.wts, w.moe, b.moe_ws, b.ymoe, mc, s);
    if (i + 1 < kBlocks) {  // draft-pass prefetch site 2: the next block's attention weights, under the all-reduce and its mHC front
      pf_attn(2, i + 1, w_.b[i + 1]);
    } else {  // draft-pass prefetch site 3: the head the pass reads (the same choice as below)
      const void* const p[1] = {w_.head4 ? w_.head4 : w_.head8 ? w_.head8 : w_.head_coded ? w_.head_coded : w_.head};
      const size_t n[1] = {w_.head4 ? (size_t)vrows_ * kDim / 2 : w_.head8 ? (size_t)vrows_ * kDim : (size_t)8 << 20};
      comm_->prefetch(3, p, n, 1, s);
    }
    if (!comm_->all_reduce_hc(b.ymoe, true, nd, b.xb, b.post, b.comb, b.xa, taps.ffn_out[i] ? b.sub : nullptr, s)) {
      comm_->all_reduce(b.ymoe, true, b.sub, (size_t)nd * kDim, s);
      attn::hc_post(b.sub, b.xb, b.post, b.comb, nd, b.xa, s, true);
    }
    tap(taps.ffn_out[i], b.sub, rows_bytes, s);
    tap(taps.out[i], b.xa, stream_bytes, s);
  }
  // ---- head: hc_pre with the last pre-mix, norm, the vocab slice; the Markov chain; the confidence head
  copy_in(b.xa, inject.head_stream, stream_bytes, s);
  copy_in(b.pre, inject.head_pre, nd * 16, s);
  attn::hc_pre(b.xa, b.pre, nd, w_.norm, b.hxn, b.hx, s, true);
  tap(taps.head_x, b.hx, rows_bytes, s);
  tap(taps.head_xn, b.hxn, rows_bytes, s);
  if (w_.head4)  // ch8's wk: the FP8 kernel's sums, on the MXFP4 values
    dsk::gemv_fp4w_f32(bf(b.hxn), nd, w_.head4, w_.head4_s, vrows_, kDim, b.logits, ch8, s);
  else if (w_.head8)
    dsk::gemv_fp8w_f32(bf(b.hxn), nd, w_.head8, w_.head8_s, vrows_, kDim, b.logits, ch8, s);
  else if (w_.head_coded)
    dsk::gemv_bf16x(bf(b.hxn), nd, w_.head_coded, kVocabRank, kDim, b.logits, nullptr, ch, s);
  else
    dsk::gemv_bf16(bf(b.hxn), nd, w_.head, kVocabRank, kDim, b.logits, nullptr, ch, false, s);
  tap(taps.logits, b.logits, (size_t)nd * kVocabRank * 4, s);
  static const bool markov_pkt_on = !getenv("DSGB10_MARKOV_PKT") || atoi(getenv("DSGB10_MARKOV_PKT")) != 0;
  static const bool markov_pkt1_on =
      getenv("DSGB10_DSPARK_MARKOV_PKT1") && atoi(getenv("DSGB10_DSPARK_MARKOV_PKT1")) != 0;
  const bool need_dl0_tree = tree_verify_env_dspark() && tree_greedy_env_dspark() && g_tree_exp.dl_tree != nullptr;
  const bool use_top2 = top2_cfg_.on && !cpl_;
  const bool use_pkt1 = markov_pkt1_on && !use_top2 && !cpl_ && !maximal_verify_enabled() && !need_dl0_tree;
  const bool use_pkt = markov_pkt_on && (use_top2 || use_pkt1) && !need_dl0_tree && comm_->has_markov_pkt() &&
                       w_.markov8 && cf_w_ && !taps.bias && !taps.logits && vrows_ == kVocabRank;
  if (use_pkt && use_pkt1 && rank_ == 0) {
    static bool logged_pkt1 = false;
    if (!logged_pkt1) {
      std::fprintf(stderr, "dspark: rank 0: DSGB10_DSPARK_MARKOV_PKT1=1 (top-1 markov_pkt + markov_reduce_rows on C1, skips cf_scan + all_gather)\n");
      logged_pkt1 = true;
    }
  }
  const bool w38_5_hfd_on =
      w38_5::HfdConfig::get().enabled && g_w38_5_hfd.F_d && g_w38_5_hfd.logits_hfd && vrows_ == kVocabRank && !inject.ids;
  const bool w38_5_sam_on =
      w38_5::SamSoftPriorConfig::get().enabled && g_w38_5_sp.tbl_d && vrows_ == kVocabRank && !inject.ids;
  float* markov_logits = w38_5_hfd_on ? g_w38_5_hfd.logits_hfd : b.logits;
  auto w38_5_pre_depth = [&](int j, bool is_cand2, const void* prev_gcand) {
    if (w38_5_hfd_on) {
      const auto& hc = w38_5::HfdConfig::get();
      if (is_cand2)
        w38_5_hfd_key_kernel<true><<<1, 32, 0, s>>>(j, (const int*)ids_, prev_gcand, inject.ids, w_.markov_embed,
                                                    g_w38_5_hfd.key_d);
      else
        w38_5_hfd_key_kernel<false><<<1, 32, 0, s>>>(j, (const int*)ids_, prev_gcand, inject.ids, w_.markov_embed,
                                                     g_w38_5_hfd.key_d);
      w38_5_hfd_recall_kernel<<<(kVocabRank + 255) / 256, 256, 0, s>>>(
          j, (const float*)b.logits, g_w38_5_hfd.logits_hfd, g_w38_5_hfd.F_d, g_w38_5_hfd.b_d,
          g_w38_5_hfd.key_d, g_w38_5_hfd.in_think_d, hc.think_guard, hc.max_delta);
    }
    if (w38_5_sam_on) {
      w38_5::SamSoftPriorSave* save_ptr = w38_5_hfd_on ? nullptr : g_w38_5_sp.save_d;
      if (is_cand2)
        w38_5_sam_apply_kernel<true><<<1, 32, 0, s>>>(g_w38_5_sp.tbl_d, g_w38_5_sp.live_ctx_d, g_w38_5_sp.live_len_d,
                                                      g_w38_5_sp.draft_ctx_d, g_w38_5_sp.draft_len_d, j, prev_gcand,
                                                      markov_logits, save_ptr, kVocabRank * rank_);
      else
        w38_5_sam_apply_kernel<false><<<1, 32, 0, s>>>(g_w38_5_sp.tbl_d, g_w38_5_sp.live_ctx_d, g_w38_5_sp.live_len_d,
                                                       g_w38_5_sp.draft_ctx_d, g_w38_5_sp.draft_len_d, j, prev_gcand,
                                                       markov_logits, save_ptr, kVocabRank * rank_);
    }
  };
  if (use_pkt) {
    for (int j = 0; j < nd; ++j) {
      w38_5_pre_depth(j, true, (const void*)b.gcand2);
      launch(markov_pkt_kernel, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)ids_, (const Cand2*)b.gcand2,
             inject.ids, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)markov_logits, b.emb, b.pkt_cta,
             b.pkt_out, b.counter, (const int*)b.start, top2_samp_, top2_cfg_);
      comm_->markov_reduce_rows(b.pkt_out + j, b.gcand2 + j, cf_grec_, nd, j, 1, s);
      if (g_pf_exp.mb && g_pf_exp.active_seq)
        pf_pub_draft_solo_kernel<true><<<1, 32, 0, s>>>(g_pf_exp.mb, g_pf_exp.active_seq, j, (const void*)b.gcand2);
    }
    tap(taps.markov_embed, b.emb, nd * kMarkov * 2, s);
    launch(conf_top2_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.emb,
           w_.conf, (const Cand2*)b.gcand2, (const Cand2*)nullptr, ids_, conf_, (const int*)nullptr, top2_samp_,
           (const int*)b.start, top2_cfg_);
  } else if (use_top2) {
    for (int j = 0; j < nd; ++j) {
      w38_5_pre_depth(j, true, (const void*)b.gcand2);
      launch(w_.markov8 ? markov_top2_kernel<true, false> : markov_top2_kernel<false, false>, dim3(vrows_ / 64),
             dim3(256), 0, s, true, j, (const int*)ids_, (const Cand2*)b.gcand2, (const Cand2*)b.graw4, inject.ids,
             w_.markov_embed, w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)markov_logits, b.dl,
             taps.bias, b.emb, b.cta2, b.cand2, b.counter, kVocabRank * rank_, (const int*)nullptr, top2_samp_,
             (const int*)b.start, top2_cfg_);
      comm_->argmax2_rows(b.cand2 + j, b.gcand2 + j, 1, s, b.graw4 + j * kRanks);
      if (g_pf_exp.mb && g_pf_exp.active_seq)
        pf_pub_draft_solo_kernel<true><<<1, 32, 0, s>>>(g_pf_exp.mb, g_pf_exp.active_seq, j, (const void*)b.gcand2);
    }
    tap(taps.markov_embed, b.emb, nd * kMarkov * 2, s);
    launch(conf_top2_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.emb,
           w_.conf, (const Cand2*)b.gcand2, (const Cand2*)b.graw4, ids_, conf_, (const int*)nullptr, top2_samp_,
           (const int*)b.start, top2_cfg_);
  } else {
    const float qtrunc = draft_qtrunc_delta();
    const bool use_qtrunc =
        (qtrunc > 0.f && maximal_verify_enabled() && g_max_exp.solo_qm && vrows_ == kVocabRank && !inject.ids);
    if (use_qtrunc) {
      static bool logged = false;
      if (!logged && rank_ == 0) {
        std::fprintf(stderr, "dspark: DSGB10_DRAFT_QTRUNC=%.3f (exact global M_q tail truncation on solo MV=2, TVD=0.00000)\n",
                     qtrunc);
        logged = true;
      }
    }
    static const int final_cf_mode = [] {
      const char* e = getenv("DSGB10_MARKOV_FINAL_CF");
      return (e && *e) ? atoi(e) : 0;
    }();
    const bool solo_final_cf = ((final_cf_mode & 2) != 0) && w_.markov8 && cf_w_ && comm_->has_argmax_cf() &&
                               !use_qtrunc && !taps.bias && !taps.logits && vrows_ == kVocabRank;
    if (solo_final_cf && rank_ == 0) {
      static bool logged_sfc = false;
      if (!logged_sfc) {
        std::fprintf(stderr, "dspark: rank 0: DSGB10_MARKOV_FINAL_CF solo ON (fused markov_solo_cf + final-depth argmax_rows_cf, skips cf_scan + all_gather + dead depths >= %d)\n", kCfD);
        logged_sfc = true;
      }
    }
    if (solo_final_cf) {
      CfStat* cta_cf = reinterpret_cast<CfStat*>(b.pkt_cta);
      for (int j = 0; j < nd; ++j) {
        w38_5_pre_depth(j, false, (const void*)b.gcand);
        if (j < kCfD) {
          launch(markov_solo_cf_kernel<true>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)ids_,
                 (const Cand*)b.gcand, inject.ids, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)markov_logits,
                 b.dl, b.emb, b.cta, cta_cf, b.cand, cf_rec_, b.counter, kVocabRank * rank_, cpl_,
                 (const int*)b.start, cpl_td_, g_max_exp.q_valid);
        } else {
          launch(markov_solo_cf_kernel<false>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, (const int*)ids_,
                 (const Cand*)b.gcand, inject.ids, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)markov_logits,
                 b.dl, b.emb, b.cta, cta_cf, b.cand, cf_rec_, b.counter, kVocabRank * rank_, cpl_,
                 (const int*)b.start, cpl_td_, g_max_exp.q_valid);
        }
        if (j == nd - 1)
          comm_->argmax_rows_cf(b.cand + j, b.gcand + j, 2, cf_rec_, cf_grec_, (size_t)nd * 16, s);
        else
          comm_->argmax(b.cand + j, b.gcand + j, s);
        if (g_pf_exp.mb && g_pf_exp.active_seq)
          pf_pub_draft_solo_kernel<false><<<1, 32, 0, s>>>(g_pf_exp.mb, g_pf_exp.active_seq, j, (const void*)b.gcand);
      }
    } else {
      for (int j = 0; j < nd; ++j) {
        w38_5_pre_depth(j, false, (const void*)b.gcand);
        launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(vrows_ / 64), dim3(256), 0, s,
               true, j, (const int*)ids_, (const Cand*)b.gcand, inject.ids, w_.markov_embed,
               w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)markov_logits, b.dl, taps.bias, b.emb,
               b.cta, b.cand, b.counter, kVocabRank * rank_, (const int*)nullptr,
               use_qtrunc ? (const NoiseSamp*)nullptr : cpl_, (const int*)b.start, cpl_td_,
               (uint16_t*)nullptr, g_max_exp.q_valid);
        comm_->argmax(b.cand + j, b.gcand + j, s);
        if (use_qtrunc) {
          launch(markov_qtrunc_sample_kernel, dim3(1), dim3(1024), 0, s, true, j, (const float*)b.dl,
                 (const Cand*)b.gcand, b.cand, g_max_exp.solo_qm, kVocabRank * rank_, cpl_, (const int*)b.start,
                 cpl_td_, qtrunc);
          comm_->argmax(b.cand + j, b.gcand + j, s);
        }
        if (g_pf_exp.mb && g_pf_exp.active_seq)
          pf_pub_draft_solo_kernel<false><<<1, 32, 0, s>>>(g_pf_exp.mb, g_pf_exp.active_seq, j, (const void*)b.gcand);
      }
    }
    tap(taps.markov_embed, b.emb, nd * kMarkov * 2, s);
    launch(conf_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.emb,
           w_.conf, (const Cand*)b.gcand, ids_, conf_, (const int*)nullptr, cpl_cfb_on_ ? cpl_ : nullptr, cpl_cfb_[0],
           cpl_cfb_[1]);
  }
  if (w38_5_sam_on && !w38_5_hfd_on) {
    // Restore single modified scalar per depth so b.logits remains pristine for Y-Tree Branch-1!
    w38_5_sam_restore_kernel<<<1, 32, 0, s>>>(nd, b.logits, g_w38_5_sp.save_d);
  }
  if (cf_w_) {  // stack4: the confidence MLP over the chain's scalars
    static const int final_cf_mode_chk = [] {
      const char* e = getenv("DSGB10_MARKOV_FINAL_CF");
      return (e && *e) ? atoi(e) : 0;
    }();
    const bool solo_final_cf_done = !use_pkt && !use_top2 && ((final_cf_mode_chk & 2) != 0) && w_.markov8 &&
                                    comm_->has_argmax_cf() &&
                                    !(draft_qtrunc_delta() > 0.f && maximal_verify_enabled() && g_max_exp.solo_qm && vrows_ == kVocabRank && !inject.ids) &&
                                    !taps.bias && !taps.logits && vrows_ == kVocabRank;
    if (!use_pkt && !solo_final_cf_done) {
      launch(cf_scan_kernel, dim3(nd), dim3(1024), 0, s, true, (const float*)b.dl, kVocabRank * rank_, cf_rec_);
      const GatherSeg g{cf_rec_, (size_t)nd * 16, cf_grec_, (size_t)nd * 16, (size_t)nd * 16, 1};
      comm_->all_gather(&g, 1, s);
    }
    static const bool cfmlp_warp = getenv("DSGB10_CFMLP_WARP") && atoi(getenv("DSGB10_CFMLP_WARP")) != 0;
    launch(cfmlp_warp ? cf_mlp_warp_kernel : cf_mlp_kernel, dim3(1), dim3(32), 0, s, true, (const float*)cf_grec_,
           (const float*)cf_w_, conf_, cf_dbg_, cf_raw_, cf_tail_[0], cf_tail_[1], cpl_cf_on_ ? cpl_ : nullptr,
           cpl_cf_[0], cpl_cf_[1]);
  }
  const bool tree_greedy = tree_greedy_env_dspark();
  const bool ytree_on = ytree_env_dspark();
  if (tree_verify_env_dspark() && g_tree_exp.dl_tree && (cpl_ || tree_greedy) && vrows_ == kVocabRank && !inject.ids &&
      nd >= 2) {
    if (ytree_on) {
      const auto& ycfg = w38_5::YTreeConfig::get();
      const int nd_scan = std::max(1, std::min({nd - 1, ycfg.max_depth + 1, w38_5::kYTreeMaxDepths}));
      launch(ytree_depth_top3_scan_kernel, dim3(nd_scan), dim3(1024), 0, s, true, (const float*)b.dl, nd_scan,
             kVocabRank * rank_, cpl_, (const int*)b.start, cpl_td_, g_tree_exp.t3_send, tree_greedy ? 1 : 0);
      const size_t t3_bytes = (size_t)nd_scan * sizeof(TreeTop3Part);
      const GatherSeg g3{g_tree_exp.t3_send, t3_bytes, g_tree_exp.t3_recv, t3_bytes * kRanks, t3_bytes, 1};
      comm_->all_gather(&g3, 1, s);
      launch(ytree_select_fork_kernel, dim3(1), dim3(32), 0, s, true, (const TreeTop3Part*)g_tree_exp.t3_recv, nd_scan,
             (const float*)(conf_ + 8), cpl_, cpl_td_, ycfg.min_ev, g_tree_exp.info);
    } else {
      launch(tree_top3_scan_kernel, dim3(1), dim3(1024), 0, s, true, (const float*)b.dl, kVocabRank * rank_, cpl_,
             (const int*)b.start, cpl_td_, g_tree_exp.t3_send, tree_greedy ? 1 : 0);
      const GatherSeg g3{g_tree_exp.t3_send, sizeof(TreeTop3Part), g_tree_exp.t3_recv, sizeof(TreeTop3Part) * kRanks,
                         sizeof(TreeTop3Part), 1};
      comm_->all_gather(&g3, 1, s);
      launch(tree_top3_merge_kernel, dim3(1), dim3(32), 0, s, true, (const TreeTop3Part*)g_tree_exp.t3_recv, cpl_,
             cpl_td_, g_tree_exp.info);
    }
    static const bool tree_b1_leaf = getenv("DSGB10_TREE_B1_LEAF") && atoi(getenv("DSGB10_TREE_B1_LEAF")) != 0;
    const int max_fork_len = ytree_on ? w38_5::YTreeConfig::get().max_fork_len : 2;
    if (!tree_b1_leaf && max_fork_len >= 2) {
      launch(w_.markov8 ? markov_tree_b1_kernel<true, 0> : markov_tree_b1_kernel<false, 0>, dim3(vrows_ / 64), dim3(256), 0, s,
             true, (const TreeDraftInfo*)g_tree_exp.info, w_.markov_embed,
             w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, nd,
             g_tree_exp.dl_tree, g_tree_exp.b1_cta, g_tree_exp.b1_send, g_tree_exp.b1_ctr, kVocabRank * rank_, cpl_,
             (const int*)b.start, cpl_td_);
      const GatherSeg gb1{g_tree_exp.b1_send, sizeof(TreeB1Part), g_tree_exp.b1_recv, sizeof(TreeB1Part) * kRanks,
                          sizeof(TreeB1Part), 1};
      comm_->all_gather(&gb1, 1, s);
      launch(tree_b1_merge_kernel<0>, dim3(1), dim3(32), 0, s, true, (const TreeB1Part*)g_tree_exp.b1_recv, cpl_, cpl_td_,
             g_tree_exp.info);
      if (ytree_on && max_fork_len >= 3 && nd >= 3) {
        launch(w_.markov8 ? markov_tree_b1_kernel<true, 1> : markov_tree_b1_kernel<false, 1>, dim3(vrows_ / 64), dim3(256), 0, s,
               true, (const TreeDraftInfo*)g_tree_exp.info, w_.markov_embed,
               w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, nd,
               g_tree_exp.dl_tree + kVocabRank, g_tree_exp.b1_cta, g_tree_exp.b1_send, g_tree_exp.b1_ctr,
               kVocabRank * rank_, cpl_, (const int*)b.start, cpl_td_);
        comm_->all_gather(&gb1, 1, s);
        launch(tree_b1_merge_kernel<1>, dim3(1), dim3(32), 0, s, true, (const TreeB1Part*)g_tree_exp.b1_recv, cpl_, cpl_td_,
               g_tree_exp.info);
      }
    }
  }
  comm_->prefetch_join(s);
}

void Draft::set_couple(const NoiseSamp* samp, const float* td) {
  if (!samp) die("dspark::Draft: set_couple without the sessions' sampling");
  for (int j = 0; j < kDraft; ++j) {
    if (!(td[j] > 0.f)) die("dspark::Draft: set_couple: Td[%d] = %g", j, td[j]);
    cpl_td_.inv[j] = 1.f / td[j];
    g_max_exp.inv_td[j] = cpl_td_.inv[j];
  }
  cpl_ = samp;
  auto ab = [](const char* name, float* v) {
    const char* e = getenv(name);
    if (!e || !*e) return false;
    if (std::sscanf(e, "%f,%f", &v[0], &v[1]) != 2) die("%s=%s: A,B", name, e);
    return !(v[0] == 1.f && v[1] == 0.f);
  };
  cpl_cf_on_ = ab("DSGB10_GCOUPLE_CF", cpl_cf_);
  cpl_cfb_on_ = ab("DSGB10_GCOUPLE_CFB", cpl_cfb_);
  if (rank_ == 0 && (cpl_cf_on_ || cpl_cfb_on_))
    std::fprintf(stderr, "dspark: coupled drafts' gate logit A lg + B: one-session MLP %g, %g (DSGB10_GCOUPLE_CF); shipped head %g, %g (DSGB10_GCOUPLE_CFB)\n",
                 cpl_cf_[0], cpl_cf_[1], cpl_cfb_[0], cpl_cfb_[1]);
}

void Draft::enable_cf(const float* w, int dbg) {
  if (cf_w_) return;
  CUDA_CHECK(cudaMalloc(&cf_w_, kCfWords * 4));
  CUDA_CHECK(cudaMemcpy(cf_w_, w, kCfWords * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&cf_rec_, kDraft * 16));
  CUDA_CHECK(cudaMalloc(&cf_grec_, kRanks * kDraft * 16));
  CUDA_CHECK(cudaMemset(cf_rec_, 0, kDraft * 16));
  CUDA_CHECK(cudaMemset(cf_grec_, 0, kRanks * kDraft * 16));
  CUDA_CHECK(cudaMalloc(&cf_raw_, 16 * 4));
  CUDA_CHECK(cudaMemset(cf_raw_, 0, 16 * 4));
  cf_dbg_ = dbg;
  if (const char* e = getenv("DSGB10_CF_TAIL"))
    if (std::sscanf(e, "%f,%f", &cf_tail_[0], &cf_tail_[1]) != 2) die("DSGB10_CF_TAIL=%s: A,B", e);
}

// ---- B3 phase 2a: one pass over several entries (docs/batching.md) ------------------------------------------------
// draft() over a pass's rows, side by side, in the batch buffers: the same launches with rows = kDraft n and the
// kernels' row dimension (an activation row per MMA lane group; hc_mix, decode_prep and the attention a CTA per
// row; the MoE's union of the rows' experts with each row's own sum), so each row's arithmetic is draft()'s for it
// alone (dspark.h). No taps or injects here (the tests take draft()).

void Draft::enable_batch() {
  Buf& b = *b_;
  if (b.batch_arena) return;
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  // RAM reclaim P2: size batch_arena by actual slots_ (E = min(kWideEnts, slots_), R = max(16, kDraft * E))
  // instead of hardcoded 126 * 7 = 882 rows. Keep C = kDraft * kCandStride (compile-time kernel stride) and
  // enforce accept_wide() kChunk=256 scratch floors on b.bxa (3.87 MiB) and b.bxb (7.85 MiB).
  const size_t E = std::min<size_t>(kWideEnts, std::max(1, slots_));
  const size_t R = std::max<size_t>(16, (size_t)kDraft * E);
  const size_t R_sp = std::min<size_t>(R, 48);  // dsp_sp == 1 for all R >= 48 (never touches bso/bsml)
  constexpr size_t C = kDraft * kCandStride;
  constexpr size_t kAccBxa = (size_t)256 * kMainK + (size_t)256 * (kMainK / 32);
  constexpr size_t kAccBxb = (size_t)256 * (kDim / kRanks + 2 * kDim) * 2 + (size_t)256 * kDim +
                             (((size_t)256 * (kDim / 32) + 255) / 256 * 256) +
                             (size_t)kBlocks * 256 * (128 + 512) * 2;
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.bstart, kMaxEnts * 4), take(b.bids, kMaxEnts * 8 * 4), take(b.bconf, kMaxEnts * 16 * 4);
    take(b.bpos, R * 4), take(b.blo, R * 4), take(b.bhi, R * 4);
    take(b.bxa, std::max(R * kHc * kDim * 2, kAccBxa)), take(b.bxb, std::max(R * kHc * kDim * 2, kAccBxb));
    take(b.bchunks_r, 10 * R * 25 * 4), take(b.bchunks, kHcChunks * R * 25 * 4);
    take(b.bpre, R * 4 * 4), take(b.bpost, R * 4 * 4), take(b.bcomb, R * 16 * 4);
    take(b.by, R * kDim * 2), take(b.bxq, R * kDim), take(b.bxs, R * kDim / 32);
    take(b.bqa_r, R * 320 * 2), take(b.bkvp_r, R * 128 * 2), take(b.bqa, R * kQLora * 2), take(b.bkvp, R * 512 * 2);
    take(b.bqq, R * kQLora), take(b.bqs, R * kQLora / 32), take(b.bqb, R * 8192 * 2);
    take(b.bso, R_sp * kSplits * 16 * 512 * 4), take(b.bsml, R_sp * kSplits * 16 * 2 * 4), take(b.bo, R * 8192 * 2);
    take(b.boq, R * 2048), take(b.bos, R * 2048 / 32), take(b.bpart, R * kDim * 2), take(b.bsub, R * kDim * 2);
    take(b.blg_r, R * 32 * 4), take(b.blg, R * kExperts * 4), take(b.bidx, R * kTopKPad * 4), take(b.bwts, R * kTopKPad * 4);
    take(b.bymoe, R * kDim * 4), take(b.bmoe_ws, dsk::moe_workspace_bytes());
    take(b.bhx, R * kDim * 2), take(b.bhxn, R * kDim * 2), take(b.blogits, R * kVocabRank * 4), take(b.bdl, R * kVocabRank * 4);
    take(b.bcf_rec, R * 16), take(b.bcf_grec, kRanks * R * 16);
    take(b.bemb, R * kMarkov * 2), take(b.bcta, E * kMarkovCtas * sizeof(Cand)), take(b.bcand, C * sizeof(Cand));
    take(b.bgcand, C * sizeof(Cand)), take(b.bcta2, E * kMarkovCtas * sizeof(Cand2)), take(b.bcand2, C * sizeof(Cand2));
    take(b.bgcand2, C * sizeof(Cand2)), take(b.bgraw4, C * kRanks * sizeof(Cand2)), take(b.bcounter, E * 4);
    take(b.bpws, std::max(dsk::moe_prefill_workspace_bytes((int)R, kExperts), dsk::moe_rows_workspace_bytes()));
    take(b.bcap, sizeof(dsk::CapScratch));
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.batch_arena, off));
      CUDA_CHECK(cudaMemset(b.batch_arena, 0, off));
      base = static_cast<char*>(b.batch_arena);
    }
  }
  // R2-11: upper half of b.bdl stores BF16 draft logits [E*kDraft][kVocabRank] (en < sp.bents <= slots_)
  // with zero extra VRAM and zero overlap with cta_cf (<= 8 KB*E) or narrow FP32 b.bdl (guarded by R/(2*kDraft)).
  g_max_exp.batch_dl_bf16 = reinterpret_cast<uint16_t*>(b.bdl) + (size_t)R * kVocabRank;
}

int* Draft::batch_start() const {
  if (!b_->batch_arena) die("dspark::Draft: batch_start() before enable_batch()");
  return b_->bstart;
}
const int* Draft::batch_ids(int k) const {
  if (!b_->batch_arena || k < 0 || k >= kMaxEnts) die("dspark::Draft: batch_ids(%d)", k);
  return b_->bids + 8 * k;
}
const float* Draft::batch_confidence(int k) const {
  if (!b_->batch_arena || k < 0 || k >= kMaxEnts) die("dspark::Draft: batch_confidence(%d)", k);
  return b_->bconf + 16 * k;
}

void Draft::bmix(const uint16_t* x, int rows, const float* fn, const float* fn_all, const float* scale,
                 const float* base, const uint16_t* norm, cudaStream_t s) {
  Buf& b = *b_;
  if (fn_all) {
    attn::hc_project(x, rows, fn_all, 0, kHc * kDim, b.bchunks, true, s, 0);
  } else {
    attn::hc_project(x, rows, fn, kDim * rank_, kDim * (rank_ + 1), b.bchunks_r, true, s, kDim);
    const size_t bytes = (size_t)10 * rows * 25 * 4;  // this rank's 10 chunks of the rows
    const GatherSeg g{b.bchunks_r, bytes, b.bchunks, bytes, bytes, 1};
    comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the hc projection chunks (40 in rank order)
  }
  attn::hc_mix(x, b.bchunks, kHcChunks, rows, scale, base, norm, b.bpre, b.bpost, b.bcomb, b.by, b.bxq, b.bxs, true,
               s, b.bpre);
}

void Draft::draft_batch(const BatchPass& p, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.batch_arena) die("dspark::Draft: draft_batch() before enable_batch()");
  const int max_ents = std::min<int>(kWideEnts, std::max(1, slots_));
  if (p.n < 1 || p.n > max_ents || !p.ent || !p.tok || p.tok_stride < 1 || !p.slot)
    die("dspark::Draft: draft_batch of %d entries (1..%d, with tokens and a slot table)", p.n, max_ents);
  const int ndb = (p.nd > 0 && p.nd <= kDraft) ? p.nd : draft_rows_batch();
  if (p.n > batch_ents() || ndb * p.n > 16) return draft_batch_wide(p, s);
  if (p.nd > 0) nd_setb_kernel<<<1, 1, 0, s>>>(ndb);
  const int R = ndb * p.n;
  // draft()'s configs: the same k order, split-K slices and folds per output
  dsk::GemvCfg c8k{1, 1, 8}, cqb{2, 1, 8}, cob{2, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  dsk::MoeCfg mc{};
  mc.down = 4;
  static const bool use_c3 = !getenv("DSGB10_MOE_COMPACT3") || atoi(getenv("DSGB10_MOE_COMPACT3")) != 0;
  mc.compact3 = use_c3;
  launch(draft_prep_batch_kernel, dim3(ndb, p.n), dim3(kDim / 8), 0, s, true, p.ent, p.tok, p.tok_stride,
         (const int*)b.bstart, w_.embed, b.bxa, b.bpos, b.blo, b.bhi, b.bpre, b.bids);
  for (int i = 0; i < kBlocks; ++i) {
    const BlockW& w = w_.b[i];
    // ---- attention sublayer: each row's SWA over its own window's last 128 main positions and its block
    bmix(b.bxa, R, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
    const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r), 320}, {w.wkv, w.wkv_s, bf(b.bkvp_r), 128}};
    dsk::gemv_fp8_multi(b.bxq, b.bxs, R, seg, 2, kDim, c8k, s);
    const GatherSeg g[2] = {{b.bqa_r, 320 * 2, b.bqa, kQLora * 2, 320 * 2, R},
                            {b.bkvp_r, 128 * 2, b.bkvp, 512 * 2, 128 * 2, R}};
    comm_->all_gather(g, 2, s);  // COLLECTIVE: all-gather of wq_a's and wkv's outputs
    attn::DecodePrep a;
    a.pos = b.bpos, a.table = table_, a.qa = b.bqa, a.q_norm = w.q_norm, a.qq = b.bqq, a.qs = b.bqs;
    a.kv_pre = b.bkvp, a.kv_norm = w.kv_norm, a.win = win(i, p.slot);
    attn::decode_prep(a, R, true, s);
    static const bool w6_batch_env = getenv("DSGB10_DRAFT_W6_BATCH") && atoi(getenv("DSGB10_DRAFT_W6_BATCH")) != 0;
    const bool use6b = w6_batch_env && g_dw6_on && R <= dsk::kMaxRows;
    if (use6b)
      dsk::gemv_mxf6(b.bqq, b.bqs, R, g_dw6[i].wqb, g_dw6[i].sqb, 8192, kQLora, bf(b.bqb), dsk::GemvCfg{2, 1, 5}, s);
    else if (w.wq_b_4)
      dsk::gemv_mxf4(b.bqq, b.bqs, R, w.wq_b_4, w.wq_b_4s, 8192, kQLora, bf(b.bqb), dsk::GemvCfg{1, 1, 8}, s);
    else
      dsk::gemv_fp8(b.bqq, b.bqs, R, w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.bqb), cqb, s);
    const int dsp_sp = R >= 48 ? 1 : std::max(1, std::min(kSplits, (96 + R - 1) / R));
    if (use6b || w.wo_a_4) {
      uint8_t* o8q = reinterpret_cast<uint8_t*>(b.bo);
      uint8_t* o8s = o8q + (size_t)R * 8192;
      attn::sparse_attn(b.bqb, b.bpos, {b.blo, b.bhi}, R, table_, win(i, p.slot), attn::Compressed{}, nullptr, 0, w.sink,
                        nullptr, dsp_sp, {b.bso, b.bsml, kSplits}, s, true, o8q, o8s);
      if (use6b)
        dsk::gemv_mxf6_woa(o8q, o8s, R, g_dw6[i].woa, g_dw6[i].soa, 2048, 4096, 1024, b.boq, b.bos, dsk::GemvCfg{2, 2, 8}, s);
      else
        dsk::gemv_mxf4_woa(o8q, o8s, R, w.wo_a_4, w.wo_a_4s, 2048, 4096, 1024, b.boq, b.bos, dsk::GemvCfg{1, 2, 8}, s);
    } else {
      attn::sparse_attn(b.bqb, b.bpos, {b.blo, b.bhi}, R, table_, win(i, p.slot), attn::Compressed{}, nullptr, 0, w.sink,
                        b.bo, dsp_sp, {b.bso, b.bsml, kSplits}, s, true);
      dsk::gemv_woa(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s, b.boq, b.bos);
    }
    if (use6b)
      dsk::gemv_mxf6(b.boq, b.bos, R, g_dw6[i].wob, g_dw6[i].sob, kDim, 2048, bf(b.bpart), dsk::GemvCfg{2, 1, 8}, s);
    else if (w.wo_b_4)
      dsk::gemv_mxf4(b.boq, b.bos, R, w.wo_b_4, w.wo_b_4s, kDim, 2048, bf(b.bpart), dsk::GemvCfg{1, 1, 8}, s);
    else
      dsk::gemv_fp8(b.boq, b.bos, R, w.wo_b, w.wo_b_s, kDim, 2048, bf(b.bpart), cob, s);
    if (!comm_->all_reduce_hc(b.bpart, false, R, b.bxa, b.bpost, b.bcomb, b.bxb, nullptr, s)) {
      comm_->all_reduce(b.bpart, false, b.bsub, (size_t)R * kDim, s);
      attn::hc_post(b.bsub, b.bxa, b.bpost, b.bcomb, R, b.bxb, s, true);
    }
    // ---- FFN sublayer: 128 experts, top-3 per row, and the shared expert
    bmix(b.bxb, R, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
    if (w.gate_all) {
      dsk::gemv_bf16(bf(b.by), R, w.gate_all, kExperts, kDim, b.blg, nullptr, cg, false, s);
    } else {
      dsk::gemv_bf16(bf(b.by), R, w.gate, 32, kDim, b.blg_r, nullptr, cg, false, s);
      const GatherSeg gl{b.blg_r, 32 * 4, b.blg, kExperts * 4, 32 * 4, R};
      comm_->all_gather(&gl, 1, s);  // COLLECTIVE: all-gather of the router logits
    }
    launch(router3_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const float*)b.blg, w.gate_bias, b.bidx,
           b.bwts, false);
    dsk::moe(b.bxq, b.bxs, R, b.bidx, b.bwts, w.moe, b.bmoe_ws, b.bymoe, mc, s);
    if (!comm_->all_reduce_hc(b.bymoe, true, R, b.bxb, b.bpost, b.bcomb, b.bxa, nullptr, s)) {
      comm_->all_reduce(b.bymoe, true, b.bsub, (size_t)R * kDim, s);
      attn::hc_post(b.bsub, b.bxb, b.bpost, b.bcomb, R, b.bxa, s, true);
    }
  }
  draft_batch_head(p, R, ndb, s);
}

// The head of a pass (either kind): hc_pre with the last pre-mix, norm, the vocab slice; each entry's Markov chain;
// the confidence head.
void Draft::draft_batch_head(const BatchPass& p, int R, int ndb, cudaStream_t s) {
  Buf& b = *b_;
  const int brows = batch_rows();
  dsk::GemvCfg ch{2, 1, 16}, ch8{2, 1, 8};
  attn::hc_pre(b.bxa, b.bpre, R, w_.norm, b.bhxn, b.bhx, s, true);
  // Wave 10A: use 88 MB MXFP4 w_.head4 via gemv_fp4w_f32 for R<=16 (c=1..3, single-call +17% at c=2) or
  // gemm_fp4w_f32_p whenever w_.head8 is absent; above R=16, use the 3-stage cp.async gemm_fp8w_f32_p on w_.head8
  // (already resident for DSGB10_CERT=1; beats scalar widen+MMA at R>16 on GB10).
  static const int head4_maxr = getenv("DSGB10_DRAFT_HEAD4_BATCH") ? atoi(getenv("DSGB10_DRAFT_HEAD4_BATCH")) : 16;
  if (w_.head4 && (R <= dsk::kMaxRows) && (R <= head4_maxr || !w_.head8)) {
    dsk::gemv_fp4w_f32(bf(b.bhxn), R, w_.head4, w_.head4_s, vrows_, kDim, b.blogits, ch8, s);
  } else if (w_.head4 && vrows_ == kVocabRank && (R <= head4_maxr || !w_.head8)) {
    dsk::gemm_fp4w_f32_p(bf(b.bhxn), R, w_.head4, w_.head4_s, kVocabRank, kDim, b.blogits, s);
  } else if (w_.head4 && (p.n == 1 || !w_.head8)) {
    for (int q = 0; q < p.n; ++q)
      dsk::gemv_fp4w_f32(bf(b.bhxn) + (size_t)q * ndb * kDim, ndb, w_.head4, w_.head4_s, vrows_, kDim,
                         b.blogits + (size_t)q * ndb * kVocabRank, ch8, s);
  } else if (w_.head4_l3 && R > head4_maxr && vrows_ == kVocabRank) {
    // Wave 11C: 488-TFLOPS MXFP4 x MXFP4 drafter batch head (82.7 MB vs 165.4 MB FP8, 100% output-lossless)
    uint8_t* hq4 = reinterpret_cast<uint8_t*>(b.bqb);  // free here: [kWideRows][8192] bf16 >= R * 2720 B
    uint8_t* hs4 = hq4 + (((size_t)R * (kDim / 2) + 255) & ~(size_t)255);
    dsk::quant_mxf4_perm_p(bf(b.bhxn), R, kDim, hq4, hs4, s);
    dsk::gemm_mxf4_k64_f32_p(hq4, hs4, R, w_.head4_l3, w_.head4_l3s, kVocabRank, kDim, b.blogits, s);
  } else if (w_.head8 && R > brows && vrows_ == kVocabRank) {
    // wide64: the FP8 head as one GEMM over every entry's rows (the head read once, not once per 3 entries)
    dsk::gemm_fp8w_f32_p(bf(b.bhxn), R, w_.head8, w_.head8_s, kVocabRank, kDim, b.blogits, s);
  } else {
    for (int r0 = 0; r0 < R; r0 += brows) {  // calls of at most 3 entries (the GEMVs' 16 rows)
      const int m = std::min(brows, R - r0);
      const __nv_bfloat16* hx = bf(b.bhxn) + (size_t)r0 * kDim;
      float* lo = b.blogits + (size_t)r0 * kVocabRank;
      if (w_.head8) dsk::gemv_fp8w_f32(hx, m, w_.head8, w_.head8_s, vrows_, kDim, lo, ch8, s);
      else if (w_.head_coded) dsk::gemv_bf16x(hx, m, w_.head_coded, kVocabRank, kDim, lo, nullptr, ch, s);
      else dsk::gemv_bf16(hx, m, w_.head, kVocabRank, kDim, lo, nullptr, ch, false, s);
    }
  }
  const bool use_top2 = top2_cfg_.on && !cpl_;
  if (use_top2) {
    for (int j = 0; j < ndb; ++j) {
      if (w_.markov8 && p.n >= 4 && p.n <= kWideEnts) {
        for (int q0 = 0; q0 < p.n; q0 += kMarkovChunk) {
          const int m = std::min(kMarkovChunk, p.n - q0);
          launch(markov_wide_top2_kernel, dim3(vrows_ / 64), dim3(256), 0, s, true, j, q0, m, (const int*)b.bids,
                 (const Cand2*)b.bgcand2, (const Cand2*)b.bgraw4, w_.markov_embed, w_.markov8, w_.markov8_s,
                 (const float*)b.blogits, b.bemb, b.bcta2, b.bcand2, b.bcounter, kVocabRank * rank_, p.ent,
                 top2_samp_, (const int*)b.bstart, top2_cfg_);
        }
      } else {
        launch(w_.markov8 ? markov_top2_kernel<true, true> : markov_top2_kernel<false, true>, dim3(vrows_ / 64, p.n),
               dim3(256), 0, s, true, j, (const int*)b.bids, (const Cand2*)b.bgcand2, (const Cand2*)b.bgraw4,
               (const int*)nullptr, w_.markov_embed, w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s,
               (const float*)b.blogits, b.bdl, (float*)nullptr, b.bemb, b.bcta2, b.bcand2, b.bcounter,
               kVocabRank * rank_, p.ent, top2_samp_, (const int*)b.bstart, top2_cfg_);
      }
      comm_->argmax2_rows(b.bcand2 + j * kCandStride, b.bgcand2 + j * kCandStride, p.n, s,
                          b.bgraw4 + j * kCandStride * kRanks);
      if (g_pf_exp.mb && g_pf_exp.active_seq)
        pf_pub_draft_batch_kernel<true><<<1, 128, 0, s>>>(g_pf_exp.mb, g_pf_exp.active_seq, j, p.n, p.ent,
                                                          (const void*)b.bgcand2);
    }
    launch(conf_top2_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const uint16_t*)b.bhx,
           (const uint16_t*)b.bemb, w_.conf, (const Cand2*)b.bgcand2, (const Cand2*)b.bgraw4, b.bids, b.bconf,
           p.ent, top2_samp_, (const int*)b.bstart, top2_cfg_);
  } else {
    static const bool cf_batch = !getenv("DSGB10_CF_BATCH") || atoi(getenv("DSGB10_CF_BATCH")) != 0;
    static const bool cf_batch_wide = getenv("DSGB10_CF_BATCH_WIDE") && atoi(getenv("DSGB10_CF_BATCH_WIDE")) != 0;
    static const int cf_wide_max = [&] {
      const char* e = getenv("DSGB10_CF_BATCH_WIDE_MAX");
      int v = (e && *e) ? atoi(e) : 0;
      if (v < 0) v = 0;
      if (v > 0 && rank_ == 0)
        std::fprintf(stderr, "dspark: rank 0: DSGB10_CF_BATCH_WIDE_MAX=%d (CF_BATCH_WIDE gated to p.n<=%d)\n", v, v);
      return v;
    }();
    const bool want_cfb_wide =
        cf_batch_wide && cf_w_ && w_.markov8 && p.n >= 1 && p.n <= kWideEnts && (cf_wide_max <= 0 || p.n <= cf_wide_max);
    const bool want_cfb = !want_cfb_wide && cf_batch && cf_w_ && p.n == 4;
    static const int batch_final_cf_mode = [] {
      const char* e = getenv("DSGB10_MARKOV_FINAL_CF");
      return (e && *e) ? atoi(e) : 0;
    }();
    const bool batch_final_cf = ((batch_final_cf_mode & 1) != 0) && want_cfb_wide && comm_->has_argmax_cf();
    if (batch_final_cf && rank_ == 0) {
      static bool logged_bfc = false;
      if (!logged_bfc) {
        std::fprintf(stderr, "dspark: rank 0: DSGB10_MARKOV_FINAL_CF batch ON (piggybacks b.bcf_rec onto final-depth argmax_rows_cf, skips separate all_gather)\n");
        logged_bfc = true;
      }
    }
    const int ncand = (p.n + 1) & ~1;
    for (int j = 0; j < ndb; ++j) {
      uint16_t* q_bf16 = maximal_verify_enabled() ? g_max_exp.batch_dl_bf16 : nullptr;
      uint8_t* q_val = maximal_verify_enabled() ? g_max_exp.q_valid : nullptr;
      if (want_cfb_wide) {
        // Reuse b.bdl (114 MB, unused by markov_wide_cf_kernel) for cta_cf (<= 1.02 MB): 0 extra VRAM.
        CfStat* cta_cf = reinterpret_cast<CfStat*>(b.bdl);
        static const int mw_4cta = getenv("DSGB10_MARKOV_WIDE_4CTA") ? atoi(getenv("DSGB10_MARKOV_WIDE_4CTA")) : 0;
        static const bool mw_chunk64 = [&] {
          const bool v = getenv("DSGB10_MARKOV_CF_CHUNK64") && atoi(getenv("DSGB10_MARKOV_CF_CHUNK64")) != 0;
          if (v && rank_ == 0)
            std::fprintf(stderr,
                         "dspark: rank 0: DSGB10_MARKOV_CF_CHUNK64=1 (markov_wide_cf_kernel_fast<64,2> for p.n>32; "
                         "43,009 B static SMEM -> 2 CTAs/SM, single 49.6 MB mhead read at C64)\n");
          return v;
        }();
        if (mw_chunk64 && p.n > kMarkovCfChunk) {
          for (int q0 = 0; q0 < p.n; q0 += kMarkovCfChunk64) {
            const int m = std::min(kMarkovCfChunk64, p.n - q0);
            launch(markov_wide_cf_kernel_fast<kMarkovCfChunk64, 2>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, q0, m,
                   (const int*)b.bids, (const Cand*)b.bgcand, w_.markov_embed, w_.markov8, w_.markov8_s,
                   (const float*)b.blogits, b.bemb, b.bcta, cta_cf, b.bcand, b.bcf_rec, b.bcounter,
                   kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart, cpl_td_, q_bf16, q_val);
          }
        } else if (mw_4cta == 3) {
          for (int q0 = 0; q0 < p.n; q0 += kMarkovCfChunk) {
            const int m = std::min(kMarkovCfChunk, p.n - q0);
            launch(markov_wide_cf_kernel_fast<kMarkovCfChunk, 3>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, q0, m,
                   (const int*)b.bids, (const Cand*)b.bgcand, w_.markov_embed, w_.markov8, w_.markov8_s,
                   (const float*)b.blogits, b.bemb, b.bcta, cta_cf, b.bcand, b.bcf_rec, b.bcounter,
                   kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart, cpl_td_, q_bf16, q_val);
          }
        } else if (mw_4cta != 0) {
          for (int q0 = 0; q0 < p.n; q0 += kMarkovCfChunkFast) {
            const int m = std::min(kMarkovCfChunkFast, p.n - q0);
            launch(markov_wide_cf_kernel_fast<kMarkovCfChunkFast, 4>, dim3(vrows_ / 64), dim3(256), 0, s, true, j, q0,
                   m, (const int*)b.bids, (const Cand*)b.bgcand, w_.markov_embed, w_.markov8, w_.markov8_s,
                   (const float*)b.blogits, b.bemb, b.bcta, cta_cf, b.bcand, b.bcf_rec, b.bcounter,
                   kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart, cpl_td_, q_bf16, q_val);
          }
        } else {
          for (int q0 = 0; q0 < p.n; q0 += kMarkovCfChunk) {
            const int m = std::min(kMarkovCfChunk, p.n - q0);
            launch(markov_wide_cf_kernel, dim3(vrows_ / 64), dim3(256), 0, s, true, j, q0, m, (const int*)b.bids,
                   (const Cand*)b.bgcand, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits,
                   b.bemb, b.bcta, cta_cf, b.bcand, b.bcf_rec, b.bcounter, kVocabRank * rank_, p.ent, cpl_,
                   (const int*)b.bstart, cpl_td_, q_bf16, q_val);
          }
        }
      } else if (w_.markov8 && !want_cfb && p.n >= 4 && p.n <= kWideEnts) {
        for (int q0 = 0; q0 < p.n; q0 += kMarkovChunk) {
          const int m = std::min(kMarkovChunk, p.n - q0);
          launch(markov_wide_kernel, dim3(vrows_ / 64), dim3(256), 0, s, true, j, q0, m, (const int*)b.bids,
                 (const Cand*)b.bgcand, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits,
                 b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart, cpl_td_,
                 q_bf16, q_val);
        }
      } else {
        // Safety: narrow FP32 b.bdl writes (p.n*ndb*4B) stay below b.bdl midpoint (R*2B) when p.n <= R/(2*kDraft).
        const size_t max_ents_cap = std::min<size_t>(kWideEnts, std::max(1, slots_));
        const size_t max_rows_cap = std::max<size_t>(16, (size_t)kDraft * max_ents_cap);
        const int max_narrow_n = (int)(max_rows_cap / (2 * kDraft));
        uint16_t* narrow_q = (p.n <= max_narrow_n) ? q_bf16 : nullptr;
        launch(w_.markov8 ? markov_kernel<true, true> : markov_kernel<false, true>, dim3(vrows_ / 64, p.n), dim3(256), 0,
               s, true, j, (const int*)b.bids, (const Cand*)b.bgcand, (const int*)nullptr, w_.markov_embed,
               w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.blogits, b.bdl, (float*)nullptr,
               b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart, cpl_td_,
               narrow_q, narrow_q ? q_val : nullptr);
      }
      if (batch_final_cf && j == ndb - 1)
        comm_->argmax_rows_cf(b.bcand + j * kCandStride, b.bgcand + j * kCandStride, ncand,
                              b.bcf_rec, b.bcf_grec, (size_t)p.n * ndb * 16, s);
      else
        comm_->argmax_rows(b.bcand + j * kCandStride, b.bgcand + j * kCandStride, ncand, s);
      if (g_pf_exp.mb && g_pf_exp.active_seq)
        pf_pub_draft_batch_kernel<false><<<1, 128, 0, s>>>(g_pf_exp.mb, g_pf_exp.active_seq, j, p.n, p.ent,
                                                           (const void*)b.bgcand);
    }
    launch(conf_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const uint16_t*)b.bhx, (const uint16_t*)b.bemb,
           w_.conf, (const Cand*)b.bgcand, b.bids, b.bconf, p.ent, cpl_cfb_on_ ? cpl_ : nullptr, cpl_cfb_[0], cpl_cfb_[1]);
    if (want_cfb_wide || want_cfb) {
      if (!batch_final_cf) {
        if (want_cfb)
          launch(cf_scan_batch_kernel, dim3(ndb, p.n), dim3(1024), 0, s, true, (const float*)b.bdl, kVocabRank * rank_, b.bcf_rec);
        const size_t bytes = (size_t)p.n * ndb * 16;
        const GatherSeg g{b.bcf_rec, bytes, b.bcf_grec, bytes, bytes, 1};
        comm_->all_gather(&g, 1, s);
      }
      static const bool cfmlp_warp = getenv("DSGB10_CFMLP_WARP") && atoi(getenv("DSGB10_CFMLP_WARP")) != 0;
      launch(cfmlp_warp ? cf_mlp_batch_warp_kernel : cf_mlp_batch_kernel, dim3(p.n), dim3(32), 0, s, true,
             (const float*)b.bcf_grec, p.n, (const float*)cf_w_, b.bconf, p.ent, cf_tail_[0], cf_tail_[1],
             cpl_cf_on_ ? cpl_ : nullptr, cpl_cf_[0], cpl_cf_[1]);
    }
  }
}

// wide64, the one-pass drafter: every entry's rows in one pass (up to kWideEnts entries, kWideRows rows), the dense
// projections as prefill GEMMs and the MoE as moe_prefill, so each weight is read once for all the entries instead of
// once per 3. decode_prep runs in calls of 3 entries (its 16 rows); everything else takes the pass's rows at once.
// Each row is still its own (no cross-row sums), within ~1 ulp of the 15-row pass: the drafts may differ, the
// tokens of a spec decode cannot (the target verifies every one).
void Draft::draft_batch_wide(const BatchPass& p, cudaStream_t s) {
  Buf& b = *b_;
  const int ndb = (p.nd > 0 && p.nd <= kDraft) ? p.nd : draft_rows_batch();
  const int brows = batch_rows();
  if (p.nd > 0) nd_setb_kernel<<<1, 1, 0, s>>>(ndb);
  const int R = ndb * p.n;
  dsk::GemvCfg c8k{1, 1, 8}, cqb{2, 1, 8}, cob{2, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  static const bool gemm = !getenv("DSGB10_DRAFT1_GEMM") || atoi(getenv("DSGB10_DRAFT1_GEMM")) != 0;
  static const int rg = getenv("DSGB10_DRAFT1_RG") ? atoi(getenv("DSGB10_DRAFT1_RG")) : 2;
  const bool use_rg = rg >= 1 && R <= 64;
  const bool use_rg_proj = rg >= 2 && R <= 64;
  launch(draft_prep_batch_kernel, dim3(ndb, p.n), dim3(kDim / 8), 0, s, true, p.ent, p.tok, p.tok_stride,
         (const int*)b.bstart, w_.embed, b.bxa, b.bpos, b.blo, b.bhi, b.bpre, b.bids);
  for (int i = 0; i < kBlocks; ++i) {
    const BlockW& w = w_.b[i];
    bmix(b.bxa, R, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
    if (use_rg) {
      const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r), 320}, {w.wkv, w.wkv_s, bf(b.bkvp_r), 128}};
      dsk::gemv_fp8_rows(b.bxq, b.bxs, R, seg, 2, kDim, c8k, s);
    } else if (gemm) {
      const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r), 320}, {w.wkv, w.wkv_s, bf(b.bkvp_r), 128}};
      dsk::gemm_fp8_p(b.bxq, b.bxs, R, seg, 2, kDim, s);
    } else {
      for (int r0 = 0; r0 < R; r0 += brows) {
        const int m = std::min(brows, R - r0);
        const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r) + (size_t)r0 * 320, 320},
                                    {w.wkv, w.wkv_s, bf(b.bkvp_r) + (size_t)r0 * 128, 128}};
        dsk::gemv_fp8_multi(b.bxq + (size_t)r0 * kDim, b.bxs + (size_t)r0 * (kDim / 32), m, seg, 2, kDim, c8k, s);
      }
    }
    const GatherSeg g[2] = {{b.bqa_r, 320 * 2, b.bqa, kQLora * 2, 320 * 2, R},
                            {b.bkvp_r, 128 * 2, b.bkvp, 512 * 2, 128 * 2, R}};
    comm_->all_gather(g, 2, s);
    static const bool skip_dead_qnorm = [&] {
      const bool v = getenv("DSGB10_DSPARK_SKIP_DEAD_QNORM") && atoi(getenv("DSGB10_DSPARK_SKIP_DEAD_QNORM")) != 0;
      if (v && rank_ == 0)
        std::fprintf(stderr,
                     "dspark: rank 0: DSGB10_DSPARK_SKIP_DEAD_QNORM=1 (kv_write_sets_n only when "
                     "!use_rg_proj && gemm && wq_b_4; skips dead FP8 q_norm overwritten by rmsnorm_1280_mxf4)\n");
      return v;
    }();
    if (skip_dead_qnorm && !use_rg_proj && gemm && w.wq_b_4) {
      attn::KvSets sets;
      sets.n = 1;
      sets.s[0] = {b.bkvp, w.kv_norm, win(i, p.slot)};
      attn::kv_write_sets_n(sets, R, b.bpos, table_, true, s);
    } else {
      static const bool dspark_prep1 =
          getenv("DSGB10_DSPARK_PREP1") && atoi(getenv("DSGB10_DSPARK_PREP1")) != 0;
      const int prep_chunk = dspark_prep1 ? 64 : brows;
      for (int r0 = 0; r0 < R; r0 += prep_chunk) {
        const int m = std::min(prep_chunk, R - r0);
        attn::DecodePrep a;
        a.pos = b.bpos + r0, a.table = table_, a.qa = b.bqa + (size_t)r0 * kQLora, a.q_norm = w.q_norm;
        a.qq = b.bqq + (size_t)r0 * kQLora, a.qs = b.bqs + (size_t)r0 * (kQLora / 32);
        a.kv_pre = b.bkvp + (size_t)r0 * 512, a.kv_norm = w.kv_norm, a.win = win(i, p.slot + r0);
        attn::decode_prep(a, m, true, s);
      }
    }
    if (use_rg_proj) {
      if (w.wq_b_4) {
        dsk::gemv_mxf4_rows(b.bqq, b.bqs, R, w.wq_b_4, w.wq_b_4s, 8192, kQLora, bf(b.bqb), dsk::GemvCfg{1, 2, 5}, s);
      } else {
        const dsk::Fp8Seg qb{w.wq_b, w.wq_b_s, bf(b.bqb), 8192};
        dsk::gemv_fp8_rows(b.bqq, b.bqs, R, &qb, 1, kQLora, cqb, s);
      }
    } else if (gemm) {
      if (w.wq_b_4) {
        dsk::rmsnorm_1280_mxf4(bf(b.bqa), bf(w.q_norm), R, kEps, b.bqq, b.bqs, nullptr, nullptr, s);
        dsk::gemm_mxf4_k64_p(b.bqq, b.bqs, R, w.wq_b_4, w.wq_b_4s, 8192, kQLora, bf(b.bqb), s);
      } else {
        const dsk::Fp8Seg qb{w.wq_b, w.wq_b_s, bf(b.bqb), 8192};
        dsk::gemm_fp8_p(b.bqq, b.bqs, R, &qb, 1, kQLora, s);
      }
    } else {
      for (int r0 = 0; r0 < R; r0 += brows)
        dsk::gemv_fp8(b.bqq + (size_t)r0 * kQLora, b.bqs + (size_t)r0 * (kQLora / 32), std::min(brows, R - r0),
                      w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.bqb) + (size_t)r0 * 8192, cqb, s);
    }
    const int dsp_sp = R >= 48 ? 1 : std::max(1, std::min(kSplits, (96 + R - 1) / R));
    if (use_rg_proj && w.wo_a_4 && w.wo_b_4) {
      uint8_t* o8q = reinterpret_cast<uint8_t*>(b.bo);
      uint8_t* o8s = o8q + (size_t)R * 8192;
      attn::sparse_attn(b.bqb, b.bpos, {b.blo, b.bhi}, R, table_, win(i, p.slot), attn::Compressed{}, nullptr, 0, w.sink,
                        nullptr, dsp_sp, {b.bso, b.bsml, kSplits}, s, true, o8q, o8s);
      dsk::gemv_mxf4_woa_rows(o8q, o8s, R, w.wo_a_4, w.wo_a_4s, 2048, 4096, 1024, b.boq, b.bos, dsk::GemvCfg{1, 2, 8}, s);
      dsk::gemv_mxf4_rows(b.boq, b.bos, R, w.wo_b_4, w.wo_b_4s, kDim, 2048, bf(b.bpart), dsk::GemvCfg{1, 1, 8}, s);
    } else {
      attn::sparse_attn(b.bqb, b.bpos, {b.blo, b.bhi}, R, table_, win(i, p.slot), attn::Compressed{}, nullptr, 0, w.sink,
                        b.bo, dsp_sp, {b.bso, b.bsml, kSplits}, s, true);
      if (use_rg_proj) {
        dsk::gemv_woa_rows(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, s, b.boq, b.bos);
        const dsk::Fp8Seg ob{w.wo_b, w.wo_b_s, bf(b.bpart), kDim};
        dsk::gemv_fp8_rows(b.boq, b.bos, R, &ob, 1, 2048, cob, s);
      } else if (gemm) {
        if (w.wo_a_4 && w.wo_b_4) {
          uint8_t* o4q = reinterpret_cast<uint8_t*>(b.bqb);
          uint8_t* o4s = o4q + (((size_t)R * 4096 + 255) & ~(size_t)255);
          dsk::quant_mxf4_perm_p(bf(b.bo), R, 8192, o4q, o4s, s);
          dsk::gemm_mxf4_woa_p(o4q, o4s, R, w.wo_a_4, w.wo_a_4s, 2048, 4096, 1024, b.boq, b.bos, s);
          dsk::gemm_mxf4_k64_p(b.boq, b.bos, R, w.wo_b_4, w.wo_b_4s, kDim, 2048, bf(b.bpart), s);
        } else {
          dsk::gemm_woa_p(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, b.boq, b.bos, s);
          const dsk::Fp8Seg ob{w.wo_b, w.wo_b_s, bf(b.bpart), kDim};
          dsk::gemm_fp8_p(b.boq, b.bos, R, &ob, 1, 2048, s);
        }
      } else {
        for (int r0 = 0; r0 < R; r0 += brows) {
          const int m = std::min(brows, R - r0);
          dsk::gemv_woa(bf(b.bo) + (size_t)r0 * 8192, m, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s,
                        b.boq + (size_t)r0 * 2048, b.bos + (size_t)r0 * (2048 / 32));
          dsk::gemv_fp8(b.boq + (size_t)r0 * 2048, b.bos + (size_t)r0 * (2048 / 32), m, w.wo_b, w.wo_b_s, kDim, 2048,
                        bf(b.bpart) + (size_t)r0 * kDim, cob, s);
        }
      }
    }
    if (!comm_->all_reduce_hc(b.bpart, false, R, b.bxa, b.bpost, b.bcomb, b.bxb, nullptr, s)) {
      comm_->all_reduce(b.bpart, false, b.bsub, (size_t)R * kDim, s);
      attn::hc_post(b.bsub, b.bxa, b.bpost, b.bcomb, R, b.bxb, s, true);
    }
    bmix(b.bxb, R, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
    if (!w.gate_all) die("dspark::Draft: the wide pass needs the whole router (gate_all)");
    static const bool draft_top3 = !getenv("DSGB10_DRAFT_TOP3") || atoi(getenv("DSGB10_DRAFT_TOP3")) != 0;
    static const int draft_oea_cap = getenv("DSGB10_DRAFT_OEA_CAP") ? atoi(getenv("DSGB10_DRAFT_OEA_CAP")) : 0;
    static const bool draft_oea_hard = getenv("DSGB10_DRAFT_OEA_HARD") && atoi(getenv("DSGB10_DRAFT_OEA_HARD")) == 1;
    const bool top3 = R >= 32 && draft_top3;
    const int cap = R >= 32 ? draft_oea_cap : 0;
    if (cap && (cap < kTopK || cap > kExperts)) die("DSGB10_DRAFT_OEA_CAP must be 0 or 3..128");
    const bool hard = cap && p.n > 1 && draft_oea_hard;
    if (use_rg) {
      dsk::gemv_bf16_rows(bf(b.by), R, w.gate_all, kExperts, kDim, b.blg, cg, s);
      if (cap) {
        dsk::CapOptions opt{b.bcap, true};
        opt.picks = kTopK;
        opt.stride = kTopKPad;
        dsk::router_topk_oea_cap(b.blg, w.gate_bias, R, kExperts, b.bidx, b.bwts, kRouteScale,
                                 cap, hard ? kTopK : 1, 16, !hard, s, nullptr, nullptr, opt);
      } else {
        launch(router3_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const float*)b.blg, w.gate_bias, b.bidx,
               b.bwts, false);
      }
      dsk::moe_rows(b.bxq, b.bxs, R, b.bidx, b.bwts, w.moe, b.bpws, b.bymoe, s, 0, true);
    } else {
      if (gemm) {
        dsk::gemm_bf16_p(bf(b.by), R, w.gate_all, kExperts, kDim, b.blg, s);
      } else {
        for (int r0 = 0; r0 < R; r0 += brows)
          dsk::gemv_bf16(bf(b.by) + (size_t)r0 * kDim, std::min(brows, R - r0), w.gate_all, kExperts, kDim,
                         b.blg + (size_t)r0 * kExperts, nullptr, cg, false, s);
      }
      static const int wide_moe_bm_cfg = [] {
        const char* e = std::getenv("DSGB10_WIDE_MOE_BM");
        if (!e || !*e) return 64;
        if (std::strcmp(e, "auto") == 0) return -1;
        int v = std::atoi(e);
        return (v == 16 || v == 32 || v == -1) ? v : 64;
      }();
      dsk::MoePCfg dsh;
      dsh.tile_rows = wide_moe_bm_cfg < 0 ? (R <= 192 ? 16 : R <= 320 ? 32 : 64) : wide_moe_bm_cfg;
      dsh.picks = top3 ? kTopK : kTopKPad;
      // Soft mode only counts top-1 votes. If more than U distinct winners vote, the hot set
      // is a subset of those winners. Retaining them all then needs up to R.
      if (cap) dsh.active_cap = hard ? cap : std::min(kExperts, std::max(R, cap));
      if (cap) {
        dsk::CapOptions opt{b.bcap, true};
        opt.picks = kTopK;
        opt.stride = dsh.picks;
        dsk::router_topk_oea_cap(b.blg, w.gate_bias, R, kExperts, b.bidx, b.bwts, kRouteScale,
                                 cap, hard ? kTopK : 1, 16, !hard, s, nullptr, nullptr, opt);
      } else {
        launch(top3 ? router3_kernel<true, 3> : router3_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true,
               (const float*)b.blg, w.gate_bias, b.bidx, b.bwts, true);
      }
      if (w.moe.sh_w1_4 && w.moe.sh_w3_4 && w.moe.sh_w2_4) {
        uint8_t* s4q = reinterpret_cast<uint8_t*>(b.bqb);
        uint8_t* s4s = s4q + (((size_t)R * (kDim / 2) + 255) & ~(size_t)255);
        dsk::quant_mxf4_perm_p(bf(b.by), R, kDim, s4q, s4s, s);
        dsh.sh_xq4 = s4q;
        dsh.sh_xs4 = s4s;
      }
      dsk::moe_prefill(b.bxq, b.bxs, R, b.bidx, b.bwts, kExperts, w.moe, b.bpws, b.bymoe, s, dsh);
    }
    if (!comm_->all_reduce_hc(b.bymoe, true, R, b.bxb, b.bpost, b.bcomb, b.bxa, nullptr, s)) {
      comm_->all_reduce(b.bymoe, true, b.bsub, (size_t)R * kDim, s);
      attn::hc_post(b.bsub, b.bxb, b.bpost, b.bcomb, R, b.bxa, s, true);
    }
  }
  draft_batch_head(p, R, ndb, s);
}

// ---- EXPERIMENT, bench only: the probe --------------------------------------------------------------------------

void Draft::enable_probe() {
  Buf& b = *b_;
  if (b.probe_arena) return;
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.pr_forced, 8 * 4), take(b.pr_ids, 8 * 4), take(b.pr_dl, (size_t)kDraft * kVocabRank * 4);
    take(b.pr_conf, 16 * 4), take(b.pr_rec, kProbeBytes), take(b.pr_grec, kRanks * kProbeBytes);
    take(b.pr_emb, kDraft * kMarkov * 2), take(b.pr_cand, 8 * sizeof(Cand)), take(b.pr_out, sizeof(ProbeOut));
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.probe_arena, off));
      CUDA_CHECK(cudaMemset(b.probe_arena, 0, off));
      base = static_cast<char*>(b.probe_arena);
    }
  }
}

const ProbeOut* Draft::probe_out() const { return b_->pr_out; }

// The Markov chain along the path into the probe's own buffers (the CTA candidates and the counter are
// draft()'s scratch, free again once its chain is done), then each rank's record, gathered, merged.
void Draft::probe(const int* path, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.probe_arena) die("dspark::Draft: probe() before enable_probe()");
  const int vbase = kVocabRank * rank_;
  launch(probe_prep_kernel, dim3(1), dim3(32), 0, s, true, (const int*)ids_, path, b.pr_forced);
  const int nd = draft_rows();
  for (int j = 0; j < nd; ++j)
    launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(kMarkovCtas), dim3(256), 0, s,
           true, j, (const int*)ids_, (const Cand*)b.gcand, (const int*)b.pr_forced, w_.markov_embed,
           w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, b.pr_dl, nullptr,
           b.pr_emb, b.cta, b.pr_cand, b.counter, vbase, (const int*)nullptr, (const NoiseSamp*)nullptr,
           (const int*)nullptr, CoupleTd{}, (uint16_t*)nullptr, (uint8_t*)nullptr);
  launch(probe_topk_kernel, dim3(nd), dim3(1024), 0, s, true, (const float*)b.pr_dl, path, vbase, b.pr_rec);
  launch(conf_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.pr_emb,
         w_.conf, (const Cand*)b.pr_cand, b.pr_ids, b.pr_conf, (const int*)nullptr, (const NoiseSamp*)nullptr, 1.f, 0.f);
  const GatherSeg g{b.pr_rec, kProbeBytes, b.pr_grec, kProbeBytes, kProbeBytes, 1};
  comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the ranks' probe records
  launch(probe_merge_kernel, dim3(1), dim3(32), 0, s, true, (const float*)b.pr_grec, path, (const float*)b.pr_conf,
         b.pr_out);
}

}  // namespace dspark
