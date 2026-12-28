// The step's sampling fused with its collective (ops.h sample). One block per row: the producer half
// reduces this rank's 32320 logits of the row to a RowCand, the consumer half picks the token from the
// four RowCands in rank order, so every rank picks the same one.
#include <climits>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#include "attn/attn.h"
#include "attn/launch.h"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "kernels/dsk.h"
#include "model/ops.h"
#include "model/spec_batch.h"

namespace model::ops {
namespace {

constexpr int kThreads = 1024;
constexpr int kVec = kVocabPart / 4;  // float4 per row
static_assert(kVocabPart % 4 == 0, "vocab part");

struct RowCand {   // one rank's view of one row
  float m;         // max logit
  int32_t mi;      // its lowest id
  float z;         // sum of exp((l - m) / T') over the rank's logits (T' = T, or 1 when greedy)
  float gv;        // Gumbel winner: l / T + g
  int32_t gi;
  float gl;        // its logit
  float t;         // every logit left out of the candidates is <= t (-inf: none)
  int32_t n;       // candidates
  float v[kCand];  // their logits, descending (ties: ascending id)
  int32_t id[kCand];
  float dl;        // c1fast / R2-11: the logit of row b + 1's draft when this rank holds its id (-inf: not here)
  float qm;        // R2-11: rank's max draft logit (-inf when unused)
  float qz;        // R2-11: rank's sum of exp((lq - qm) * invTq)
  float qdl;       // R2-11: draft logit of row b + 1's draft when this rank holds its id (-inf: not here)
};
static_assert(sizeof(RowCand) % 16 == 0, "RowCand");
constexpr int kHdr = 16;  // rank 0's control word, padded
static_assert(kHdr == 16 && kHdr % 16 == 0, "kHdr");
// a rank's contribution: the control word and one RowCand per row of the sampler bucket
template <int RB>
constexpr uint32_t kBytes = kHdr + RB * sizeof(RowCand);
constexpr int kChunks = sizeof(RowCand) / 16;
struct RowCandCompact {  // DSGB10_SAMPLE_COMPACT: 48-byte wire format when !any_trunc && !any_logprobs
  float m;               // max logit
  int32_t mi;            // its lowest id
  float z;               // sum of exp((l - m) / T')
  float gv;              // Gumbel winner: l / T + g
  int32_t gi;            // its id
  float gl;              // its logit
  float dl;              // draft logit of row b + 1
  float qm;              // draft max logit
  float qz;              // draft sum of exp
  float qdl;             // draft logit of row b + 1 under q
  uint32_t pad0;         // 16-byte alignment padding
  uint32_t pad1;
};
static_assert(sizeof(RowCandCompact) == 48 && sizeof(RowCandCompact) % 16 == 0, "RowCandCompact");
static_assert(offsetof(RowCandCompact, m) == 0 && offsetof(RowCandCompact, mi) == 4 &&
                  offsetof(RowCandCompact, z) == 8 && offsetof(RowCandCompact, gv) == 12 &&
                  offsetof(RowCandCompact, gi) == 16 && offsetof(RowCandCompact, gl) == 20 &&
                  offsetof(RowCandCompact, dl) == 24 && offsetof(RowCandCompact, qm) == 28 &&
                  offsetof(RowCandCompact, qz) == 32 && offsetof(RowCandCompact, qdl) == 36,
              "RowCandCompact layout");

__device__ __forceinline__ void wait_prev() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

using model::ops::mix64;
using model::ops::gumbel_noise;
__device__ __forceinline__ float unit(uint64_t h) { return model::ops::unit_f32(h); }

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// Block reductions (fixed order, the result in every thread).
__device__ void block_argmax(float& v, int& i, float* sv, int* si) {
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) v = ov, i = oi;
  }
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v, si[w] = i;
  __syncthreads();
  v = sv[0], i = si[0];
  for (int k = 1; k < nw; ++k)
    if (better(sv[k], si[k], v, i)) v = sv[k], i = si[k];
  __syncthreads();
}
__device__ float block_sum(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s += sv[k];
  __syncthreads();
  return s;
}
__device__ float block_max(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s = fmaxf(s, sv[k]);
  __syncthreads();
  return s;
}

// Candidate bins: a logit l falls in bin floor((m - l) * 4) when that is below 256 (within 64 of the max).
__device__ __forceinline__ int bin_of(float m, float l) {
  const float d = (m - l) * 4.f;
  return d < 256.f ? (int)d : 256;
}

// RB rows (the step's at most RB): the instance of kLowRows is the kernel of before B4, launch and bytes alike,
// the one of kDecodeRows serves steps of 9..16 rows; both a block per row (G = RB). wide64: kMaxRows rows in G = 16
// blocks (a kernel that waits must have every block resident), block g taking rows g, g + 16, .. in turn, each row
// by the same arithmetic.
template <int RB>
constexpr int sample_grid() { return RB <= 16 ? RB : (RB % 32 == 0 ? 32 : 16); }
constexpr int kRepRing = 2048;
__device__ int32_t g_rep_tok[kMaxUnits][kRepRing];
__device__ int32_t g_rep_pos[kMaxUnits][kRepRing];
__device__ int32_t g_rep_start[kMaxUnits];
__device__ int32_t g_rep_end[kMaxUnits];
__device__ uint8_t g_rep_init[kMaxUnits];
// fq (DSGB10_FQ_RELAX_RUN): per row of the step, whether it relax-accepted its draft, and the token it had before
__device__ int32_t g_rx_flag[kMaxRows];
__device__ int32_t g_rx_tok[kMaxRows];
__device__ float g_rx_lp[kMaxRows];
__device__ float g_rx_val[kMaxRows];


// ---- R2-11: Exact Maximal Coupling (mode=1) + Backward Joint Block Verification (mode=2, arXiv:2403.10444) ----
struct ResCand {
  float z_res;   // rank's sum of (g_scale * p(v) - q(v))_+
  float gv;      // rank's max of log(w_v) + G_v (-INFINITY if no positive residual on this rank)
  int32_t gi;    // global token id of winner (INT_MAX if none)
  float gl;      // target logit of gi (for exact SampleRow::logprob & value)
};
static_assert(sizeof(ResCand) == 16, "ResCand");

__device__ float g_mv_p[kMaxRows];          // exact target p(d_{b+1}) under post-top_k/top_p target
__device__ float g_mv_q[kMaxRows];          // exact draft q(d_{b+1}) under full-vocab proposal
__device__ float g_mv_dl[kMaxRows];         // exact target logit of d_{b+1} (for SampleRow::logprob & value)
__device__ float g_mv_logZp[kMaxRows];      // target logZ (renormalized over kept set when trunc)
__device__ float g_mv_logZq[kMaxRows];      // draft logZ
__device__ float g_mv_logZfull[kMaxRows];   // pre-truncation target logZ (for SampleRow::logprob)
__device__ int32_t g_mv_keep[kMaxRows];     // >0 when trunc: number of kept tokens in g_mv_ui/g_mv_uv
__device__ int32_t g_mv_ui[kMaxRows][kRanks * kCand];
__device__ float g_mv_uv[kMaxRows][kRanks * kCand];
__device__ float g_mv_zres[kMaxRows];       // global Z_res = sum_{r=0..3} z_res_r (rank order)
__device__ int32_t g_mv_res_tok[kMaxRows];  // global TP4 Gumbel-Max residual sample
__device__ float g_mv_res_gl[kMaxRows];     // target logit of g_mv_res_tok

constexpr int kVec8 = kVocabPart / 8;  // uint4 (8x bf16) per row
static_assert(kVocabPart % 8 == 0, "vocab part 8");
static_assert(kDrafts == 7, "mv_inv_td matches kDrafts");

// R3-MV2-FAST: constant-index switch keeps MaximalDraftCtx in c[0] (eliminates 56 B prologue stack spill).
__device__ __forceinline__ float mv_inv_td(const MaximalDraftCtx& mctx, int depth) {
  switch (depth) {
    case 0: return mctx.inv_td[0];
    case 1: return mctx.inv_td[1];
    case 2: return mctx.inv_td[2];
    case 3: return mctx.inv_td[3];
    case 4: return mctx.inv_td[4];
    case 5: return mctx.inv_td[5];
    case 6: return mctx.inv_td[6];
    default: return 1.f;
  }
}

__device__ __forceinline__ float2 mv_u32_to_f2(uint32_t w) {
  return make_float2(__bfloat162float(__ushort_as_bfloat16((uint16_t)(w & 0xffffu))),
                     __bfloat162float(__ushort_as_bfloat16((uint16_t)(w >> 16))));
}

__device__ __forceinline__ float mv_read_q(const MaximalDraftCtx& mctx, bool is_batch, int en, int depth, int idx) {
  if (!is_batch) return mctx.solo_dl_f32[(size_t)depth * kVocabPart + idx];
  return __bfloat162float(__ushort_as_bfloat16(mctx.batch_dl_bf16[(size_t)(en * kDrafts + depth) * kVocabPart + idx]));
}

__device__ __forceinline__ bool mv_sess_active(const StepIn& in, int en, const MaximalDraftCtx& mctx, int max_mode) {
  if (max_mode <= 0 || in.spec != kSpecVerify || !mctx.q_valid) return false;
  if (!in.sbatch && in.rows < 2) return false;
  const StepSamp& sp = in.samp[en];
  if (!(sp.temperature > 0.f) || sp.top_k <= 0 || (sp.top_k & kSampMaximal) == 0) return false;
  if (in.sbatch ? !mctx.batch_dl_bf16 : !mctx.solo_dl_f32) return false;
  return mctx.q_valid[en] > 0;
}

__device__ __forceinline__ float mv_uniform(uint64_t seed, int pos) {
  // Independent PRNG domain from draft nz_gumbel and residual Gumbel noise.
  return unit(mix64((seed ^ 0xA24BAED4963EE407ull) + (uint64_t)(uint32_t)pos * 0x9FB21C651E98DF25ull));
}

__device__ __forceinline__ float mv_uniform_attempt(uint64_t seed, uint32_t attempt, int anchor_pos, int depth,
                                                    uint32_t role) {
  // DSGB10_MV2_ATTEMPT_KEY: independent PRNG domain keyed on (seed, attempt_counter, anchor_pos, depth, role).
  // Eliminates cross-step U reuse when MV=2 rejects at tau < gamma and revisits pos[r0 + i] on the next step.
  uint64_t k = mix64(seed ^ 0xA24BAED4963EE407ull);
  k = mix64(k ^ ((uint64_t)attempt * 0x9E3779B97F4A7C15ull));
  k ^= (uint64_t)(uint32_t)anchor_pos * 0x9FB21C651E98DF25ull;
  k ^= (uint64_t)(((uint32_t)depth << 4) | (role & 0xFu)) * 0xD1B54A32D192ED03ull;
  return unit(mix64(k));
}

__device__ __forceinline__ float mv_draw_u(bool attempt_key, uint64_t seed, uint32_t attempt, int anchor_pos, int depth,
                                           uint32_t role, int legacy_pos) {
  return attempt_key ? mv_uniform_attempt(seed, attempt, anchor_pos, depth, role) : mv_uniform(seed, legacy_pos);
}

// Wave 3A + W38-5: Tree-aware q reader (q_slot 0..6 -> solo_dl_f32[q_slot], 7..8 -> dl_tree[0..1]).
__device__ __forceinline__ float mv_read_q_tree(const MaximalDraftCtx& mctx, const float* dl_tree, int q_slot, int idx) {
  if (q_slot >= 7 && dl_tree) return dl_tree[(size_t)(q_slot - 7) * kVocabPart + idx];
  return mctx.solo_dl_f32[(size_t)q_slot * kVocabPart + idx];
}

// W41_INCLUDE_EXACT_TRUNC
#include "model/w41_exact_trunc.cuh"

struct alignas(16) TreeP2APkt {
  ResCand root_res;    // 16 B: rank's z_res^(0) & fallback Gumbel winner of p^(1)
  ResCand b1_cont;     // 16 B: rank's Branch-1 depth-1 continuation residual (if k1 >= 2)
  float lp1, lq1;      // 8 B: target & draft logits of c_1 (-INF if not owned by this rank)
  float lp2, lq2;      // 8 B: target & draft logits of c_2 (-INF if not owned by this rank)
  ResCand b1_cont2;    // 16 B: rank's Branch-1 depth-2 continuation residual (if k1 >= 3) -> 64 B total
};
static_assert(sizeof(TreeP2APkt) == 64, "TreeP2APkt");

// Wave 3A: Exact lossless (KL = 0.00000 nats) solo 2-3 branch Plackett-Luce residual tree verifier +
// MV=2 Backward Joint Block Verification along the winning branch.
// Launched ONLY for RB == kLowRows (8 blocks, PER == 1) when DSGB10_TREE_VERIFY=1.
__global__ void __launch_bounds__(kThreads)
k_sample_tree_phase2(comm::DevChannel ch, const float* logits, int vocab0, const StepIn* in, SampleOut* outs,
                     int32_t* fb, uint32_t* counter, SpecState* ss, MaximalDraftCtx mctx, int max_mode, int norep,
                     int32_t* dsml_state, bool mv2_sc, bool mv2_attempt_key, attn::TreeDevMeta* tree,
                     const float* dl_tree) {
  wait_prev();
  if (!tree || !tree->active || in->sbatch != 0 || in->spec != kSpecVerify || mctx.q_valid == nullptr ||
      !mv_sess_active(*in, 0, mctx, max_mode)) {
    pdl_launch_dependents();
    return;
  }
  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ float s_gl;
  __shared__ __align__(16) ResCand res_all[kRanks];
  __shared__ __align__(16) TreeP2APkt p2a_all[kRanks];

  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int R = in->rows;
  const StepSamp sp = in->samp[0];
  const float invT = 1.f / sp.temperature;
  const uint32_t attempt = in->step;
  const int anchor_pos = in->pos[0];
  const int n_br = tree->n_branches;
  const int k0 = tree->k0, k1 = tree->k1;
  const int r_b1 = tree->br_row[1], r_b2 = tree->br_row[2];
  const int c0 = tree->br_tok[0], c1 = tree->br_tok[1], c2 = tree->br_tok[2];

  // Step 1 (deterministic on ALL 4 ranks, ALL 8 blocks): test Branch 0 at depth 0!
  const float p0_c0 = g_mv_p[0], q0_c0 = g_mv_q[0];
  const float alpha0 = q0_c0 > 0.f ? fminf(1.f, p0_c0 / q0_c0) : 0.f;
  const float u0 = mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, 0, 10u, anchor_pos);
  const bool acc0 = (u0 <= alpha0);

  // Branch 0 continuation state (valid if acc0)
  int gamma0 = max(0, k0 - 1);
  bool full_cont0 = true;
  if (acc0 && gamma0 >= 1) {
    float g_cur = 1.f;
    for (int i = 1; i <= gamma0; ++i) {
      const float pi = g_mv_p[i], qi = g_mv_q[i];
      g_cur = qi > 0.f ? fminf(1.f, g_cur * (pi / qi)) : 0.f;
    }
    const float u_full = mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, gamma0, 14u, anchor_pos + gamma0);
    full_cont0 = (u_full <= g_cur);
  }

  // Helper: scan row `row_b` with exact residual weight callback -> ResCand
  auto scan_residual_row = [&](int row_b, int q_slot, int depth_td, float g_scale, uint64_t rbase, int mode,
                               float inv_z0, float inv_rem1, float inv_z1, float inv_rem2) -> ResCand {
    float z_res = 0.f, gv = -INFINITY, gl = 0.f;
    int gi = INT_MAX;
    const float invTq = mv_inv_td(mctx, depth_td) * invT;
    const float logZp = g_mv_logZp[row_b];
    const float logZq = g_mv_logZq[row_b];
    const int keep = g_mv_keep[row_b];
    auto step_v = [&](float lp_v, float lq_v, int idx) {
      if (lp_v > -INFINITY) {
        const int id = vocab0 + idx;
        const float pv = expf(lp_v * invT - logZp);
        const float qv0 = (lq_v > -INFINITY) ? expf(lq_v * invTq - logZq) : 0.f;
        float w = 0.f;
        if (mode == 0) {
          // Standard MV=2 / p^(1) residual: (g_scale * pv - qv0)_+
          w = fmaf(g_scale, pv, -qv0);
        } else if (mode == 1) {
          // p^(2) residual: (p^(1)(v) - q^(1)(v))_+ where q^(1)(c0)=0, else qv0 * inv_rem1
          const float p1v = fmaxf(0.f, pv - qv0) * inv_z0;
          const float q1v = (id == c0) ? 0.f : (qv0 * inv_rem1);
          w = p1v - q1v;
        } else {
          // p^(3) residual: (p^(2)(v) - q^(2)(v))_+ where q^(2)(c0)=q^(2)(c1)=0, else qv0 * inv_rem2
          const float p1v = fmaxf(0.f, pv - qv0) * inv_z0;
          const float q1v = (id == c0) ? 0.f : (qv0 * inv_rem1);
          const float p2v = fmaxf(0.f, p1v - q1v) * inv_z1;
          const float q2v = (id == c0 || id == c1) ? 0.f : (qv0 * inv_rem2);
          w = p2v - q2v;
        }
        if (w > 0.f) {
          z_res += w;
          const float sc = logf(w) + gumbel_noise(mix64(rbase + (uint64_t)id * 0xD1B54A32D192ED03ull));
          if (better(sc, id, gv, gi)) gv = sc, gi = id, gl = lp_v;
        }
      }
    };
    if (keep > 0) {
      for (int i = t; i < keep; i += kThreads) {
        const int id = g_mv_ui[row_b][i];
        if (id >= vocab0 && id < vocab0 + kVocabPart) {
          step_v(g_mv_uv[row_b][i], mv_read_q_tree(mctx, dl_tree, q_slot, id - vocab0), id - vocab0);
        }
      }
    } else if (keep < 0) {
      // W41_TREE_PHASE2_KEEP_NEG: exact threshold support for |S| > 256 or tie-split
      const uint32_t tau_ord = g_mv_tau_ord[row_b];
      const int32_t id_cut = g_mv_id_cut[row_b];
      const float* lp_row = logits + (size_t)row_b * kVocabPart;
      for (int idx = t; idx < kVocabPart; idx += kThreads) {
        const float lp_v = lp_row[idx];
        const int id = vocab0 + idx;
        if (w41_in_support(lp_v, id, tau_ord, id_cut)) {
          step_v(lp_v, mv_read_q_tree(mctx, dl_tree, q_slot, idx), idx);
        }
      }
    } else {
      const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)row_b * kVocabPart);
      const float* qptr = (q_slot >= 7 && dl_tree) ? (dl_tree + (size_t)(q_slot - 7) * kVocabPart)
                                                   : (mctx.solo_dl_f32 + (size_t)q_slot * kVocabPart);
      const float4* q4 = reinterpret_cast<const float4*>(qptr);
      for (int i = t; i < kVec; i += kThreads) {
        const float4 lv = l4[i];
        const float4 qv4 = q4[i];
        const int idx0 = 4 * i;
        step_v(lv.x, qv4.x, idx0);
        step_v(lv.y, qv4.y, idx0 + 1);
        step_v(lv.z, qv4.z, idx0 + 2);
        step_v(lv.w, qv4.w, idx0 + 3);
      }
    }
    z_res = block_sum(z_res, sv);
    const int my = gi;
    const float myl = gl;
    block_argmax(gv, gi, sv, si);
    if (my == gi) s_gl = myl;
    __syncthreads();
    gl = (gi < INT_MAX) ? s_gl : 0.f;
    return ResCand{z_res, gv, gi, gl};
  };

  auto mk_res_base = [&](uint32_t tag) -> uint64_t {
    return mix64(sp.seed ^ 0x517CC1B727220A95ull ^ ((uint64_t)attempt * 0xBF58476D1CE4E5B9ull)) ^
           ((uint64_t)(uint32_t)anchor_pos * 0x9E3779B97F4A7C15ull) ^
           ((uint64_t)tag * 0x94D049BB133111EBull);
  };

  // Global verification outcome shared across blocks via device globals / finalized by last CTA
  int win_branch = -1;
  int win_tau = 0;
  int res_tok_final = INT_MAX;
  float res_gl_final = 0.f;
  int res_row_final = 0;
  float lp_win_c = -INFINITY;

  if (acc0) {
    win_branch = 0;
    if (full_cont0) {
      // ZERO Phase-2 collectives! All Branch-0 tokens 0..k0 accepted; bonus is Phase-1 leaf sample at row k0.
      win_tau = k0;
    } else {
      // Exact MV=2 Backward Joint Block Verification along Branch 0 continuations rows 1..k0-1
      const uint64_t s = comm::next_seq(ch);
      uint8_t* sb = comm::send_buf(ch, s);
      ResCand rc{0.f, -INFINITY, INT_MAX, 0.f};
      if (b >= 1 && b <= gamma0) {
        float g_cur = 1.f, g_at = 1.f;
        int i_star = 0;
        for (int i = 1; i <= gamma0; ++i) {
          const float pi = g_mv_p[i], qi = g_mv_q[i];
          g_cur = qi > 0.f ? fminf(1.f, g_cur * (pi / qi)) : 0.f;
          if (i == b - 1) g_at = g_cur;
          if (i < gamma0 && g_cur >= 1.f) i_star = i;
        }
        // RACELOCK: always scan residual row so top_p<1.0 zr==0 edge case never reads skipped INT_MAX
        (void)i_star;
        rc = scan_residual_row(b, b, b, g_at, mk_res_base((uint32_t)(100 + b)), 0, 0.f, 0.f, 0.f, 0.f);
      }
      if (t == 0) reinterpret_cast<ResCand*>(sb)[b] = rc;
      comm::post_grid(ch, s, (uint32_t)(kLowRows * sizeof(ResCand)));
      comm::wait_all(ch, s);
      if (t < kRanks) {
        const uint4 v = comm::ld_cv16(comm::src(ch, s, t) + (size_t)b * sizeof(ResCand));
        *reinterpret_cast<uint4*>(&res_all[t]) = v;
      }
      comm::finish_grid(ch, s);
      __syncthreads();
      if (t == 0) {
        float ztot = 0.f, bg = -INFINITY, bgl = 0.f;
        int bi = INT_MAX;
        for (int r = 0; r < kRanks; ++r) {
          ztot += res_all[r].z_res;
          if (better(res_all[r].gv, res_all[r].gi, bg, bi)) bg = res_all[r].gv, bi = res_all[r].gi, bgl = res_all[r].gl;
        }
        g_mv_zres[b] = ztot;
        g_mv_res_tok[b] = bi;
        g_mv_res_gl[b] = bgl;
      }
      __threadfence_system();
    }
  } else {
    // PATH 2: Branch 0 REJECTED c_0! Run Phase-2a collective (root p^(1) Z_0 + c_1/c_2 logits + optional Branch-1 cont residual).
    const uint64_t s2a = comm::next_seq(ch);
    uint64_t last_s = s2a;
    uint8_t* sb2a = comm::send_buf(ch, s2a);
    ResCand root_rc{0.f, -INFINITY, INT_MAX, 0.f};
    ResCand b1_rc{0.f, -INFINITY, INT_MAX, 0.f};
    if (b == 0) {
      root_rc = scan_residual_row(0, 0, 0, 1.f, mk_res_base(1u), 0, 0.f, 0.f, 0.f, 0.f);
      if (t == 0) {
        TreeP2APkt* pkt = reinterpret_cast<TreeP2APkt*>(sb2a);
        pkt->root_res = root_rc;
        pkt->lp1 = (c1 >= vocab0 && c1 < vocab0 + kVocabPart) ? logits[c1 - vocab0] : -INFINITY;
        pkt->lq1 = (c1 >= vocab0 && c1 < vocab0 + kVocabPart) ? mctx.solo_dl_f32[c1 - vocab0] : -INFINITY;
        pkt->lp2 = (n_br >= 3 && c2 >= vocab0 && c2 < vocab0 + kVocabPart) ? logits[c2 - vocab0] : -INFINITY;
        pkt->lq2 = (n_br >= 3 && c2 >= vocab0 && c2 < vocab0 + kVocabPart) ? mctx.solo_dl_f32[c2 - vocab0] : -INFINITY;
        if (k1 < 3) pkt->b1_cont2 = ResCand{0.f, -INFINITY, INT_MAX, 0.f};
      }
    } else if (k1 >= 2 && b == r_b1) {
      b1_rc = scan_residual_row(r_b1, 7, 1, 1.f, mk_res_base(2u), 0, 0.f, 0.f, 0.f, 0.f);
      if (t == 0) reinterpret_cast<TreeP2APkt*>(sb2a)->b1_cont = b1_rc;
    } else if (k1 >= 3 && b == r_b1 + 1) {
      ResCand b1_rc2 = scan_residual_row(r_b1 + 1, 8, 2, 1.f, mk_res_base(5u), 0, 0.f, 0.f, 0.f, 0.f);
      if (t == 0) reinterpret_cast<TreeP2APkt*>(sb2a)->b1_cont2 = b1_rc2;
    } else if (b == 1 && k1 < 2 && t == 0) {
      reinterpret_cast<TreeP2APkt*>(sb2a)->b1_cont = b1_rc;
    }
    comm::post_grid(ch, s2a, (uint32_t)sizeof(TreeP2APkt));
    comm::wait_all(ch, s2a);
    if (t < kRanks) {
      const uint8_t* src = comm::src(ch, s2a, t);
      uint4* dst4 = reinterpret_cast<uint4*>(&p2a_all[t]);
      dst4[0] = comm::ld_cv16(src + 0);
      dst4[1] = comm::ld_cv16(src + 16);
      dst4[2] = comm::ld_cv16(src + 32);
      dst4[3] = comm::ld_cv16(src + 48);
    }
    __syncthreads();

    // Reduce Phase-2a identically across all 8 blocks & all 4 ranks
    float z0 = 0.f, bg0 = -INFINITY, bgl0 = 0.f;
    int bi0 = INT_MAX;
    float bg_b1 = -INFINITY, bgl_b1 = 0.f;
    int bi_b1 = INT_MAX;
    float bg_b1_2 = -INFINITY, bgl_b1_2 = 0.f;
    int bi_b1_2 = INT_MAX;
    float lp1 = -INFINITY, lq1 = -INFINITY, lp2 = -INFINITY, lq2 = -INFINITY;
    for (int r = 0; r < kRanks; ++r) {
      z0 += p2a_all[r].root_res.z_res;
      if (better(p2a_all[r].root_res.gv, p2a_all[r].root_res.gi, bg0, bi0))
        bg0 = p2a_all[r].root_res.gv, bi0 = p2a_all[r].root_res.gi, bgl0 = p2a_all[r].root_res.gl;
      if (better(p2a_all[r].b1_cont.gv, p2a_all[r].b1_cont.gi, bg_b1, bi_b1))
        bg_b1 = p2a_all[r].b1_cont.gv, bi_b1 = p2a_all[r].b1_cont.gi, bgl_b1 = p2a_all[r].b1_cont.gl;
      if (better(p2a_all[r].b1_cont2.gv, p2a_all[r].b1_cont2.gi, bg_b1_2, bi_b1_2))
        bg_b1_2 = p2a_all[r].b1_cont2.gv, bi_b1_2 = p2a_all[r].b1_cont2.gi, bgl_b1_2 = p2a_all[r].b1_cont2.gl;
      lp1 = fmaxf(lp1, p2a_all[r].lp1), lq1 = fmaxf(lq1, p2a_all[r].lq1);
      lp2 = fmaxf(lp2, p2a_all[r].lp2), lq2 = fmaxf(lq2, p2a_all[r].lq2);
    }
    const float invTq0 = mv_inv_td(mctx, 0) * invT;
    const float logZp0 = g_mv_logZp[0], logZq0 = g_mv_logZq[0];
    const int keep0 = g_mv_keep[0];
    auto eval_p0 = [&](int tok_id, float lp_v) -> float {
      if (keep0 > 0) {
        for (int i = 0; i < keep0; ++i)
          if (g_mv_ui[0][i] == tok_id) return expf(g_mv_uv[0][i] * invT - logZp0);
        return 0.f;
      }
      if (keep0 < 0) {
        // W41_TREE_PHASE2_EVAL_P0
        if (!w41_in_support(lp_v, tok_id, g_mv_tau_ord[0], g_mv_id_cut[0])) return 0.f;
      }
      return lp_v > -INFINITY ? expf(lp_v * invT - logZp0) : 0.f;
    };
    const float p_c1 = eval_p0(c1, lp1);
    const float q0_c1 = lq1 > -INFINITY ? expf(lq1 * invTq0 - logZq0) : 0.f;
    const float inv_z0 = (z0 > 1e-30f) ? (1.f / z0) : 0.f;
    const float p1_c1 = fmaxf(0.f, p_c1 - q0_c1) * inv_z0;
    const float rem_q1 = fmaxf(0.f, 1.f - q0_c0);
    const float inv_rem1 = (rem_q1 > 1e-12f) ? (1.f / rem_q1) : 0.f;
    const float q1_c1 = q0_c1 * inv_rem1;
    const float alpha1 = (q1_c1 > 0.f) ? fminf(1.f, p1_c1 / q1_c1) : 0.f;
    const float u1 = mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, 1, 11u, anchor_pos);
    const bool acc1 = (u1 <= alpha1);

    if (acc1) {
      // Branch 1 ACCEPTED c_1! Zero additional collectives needed!
      win_branch = 1;
      lp_win_c = lp1;
      if (k1 >= 2) {
        const float pc = g_mv_p[r_b1], qc = g_mv_q[r_b1];
        const float ac = qc > 0.f ? fminf(1.f, pc / qc) : 0.f;
        const float uc = mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, 1, 15u, anchor_pos + 1);
        if (uc <= ac) {
          if (k1 >= 3) {
            const float pc2 = g_mv_p[r_b1 + 1], qc2 = g_mv_q[r_b1 + 1];
            const float ac2 = qc2 > 0.f ? fminf(1.f, pc2 / qc2) : 0.f;
            const float uc2 = mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, 2, 16u, anchor_pos + 2);
            if (uc2 <= ac2) {
              win_tau = 3;
            } else {
              win_tau = 2;
              res_tok_final = bi_b1_2;
              res_gl_final = bgl_b1_2;
              res_row_final = r_b1 + 1;
            }
          } else {
            win_tau = 2;
          }
        } else {
          win_tau = 1;
          res_tok_final = bi_b1;
          res_gl_final = bgl_b1;
          res_row_final = r_b1;
        }
      } else {
        win_tau = 1;
      }
    } else {
      // Branch 1 ALSO REJECTED c_1! Run Phase-2b collective on row 0 (L2-hot, 16B) for p^(2) = norm((p^(1) - q^(1))_+).
      const uint64_t s2b = s2a + 1;
      last_s = s2b;
      uint8_t* sb2b = comm::send_buf(ch, s2b);
      ResCand rc2{0.f, -INFINITY, INT_MAX, 0.f};
      if (b == 0) {
        rc2 = scan_residual_row(0, 0, 0, 1.f, mk_res_base(3u), 1, inv_z0, inv_rem1, 0.f, 0.f);
        if (t == 0) *reinterpret_cast<ResCand*>(sb2b) = rc2;
      }
      comm::post_grid(ch, s2b, (uint32_t)sizeof(ResCand));
      comm::wait_all(ch, s2b);
      if (t < kRanks) {
        const uint4 v = comm::ld_cv16(comm::src(ch, s2b, t));
        *reinterpret_cast<uint4*>(&res_all[t]) = v;
      }
      __syncthreads();

      float z1 = 0.f, bg2 = -INFINITY, bgl2 = 0.f;
      int bi2 = INT_MAX;
      for (int r = 0; r < kRanks; ++r) {
        z1 += res_all[r].z_res;
        if (better(res_all[r].gv, res_all[r].gi, bg2, bi2)) bg2 = res_all[r].gv, bi2 = res_all[r].gi, bgl2 = res_all[r].gl;
      }
      if (n_br < 3) {
        win_branch = -1;
        win_tau = 0;
        res_tok_final = (z1 > 1e-30f && bi2 < INT_MAX) ? bi2 : bi0;
        res_gl_final = (z1 > 1e-30f && bi2 < INT_MAX) ? bgl2 : bgl0;
        res_row_final = 0;
      } else {
        // B == 3: test Branch 2 token c_2 against p^(2) / q^(2)!
        const float p_c2 = eval_p0(c2, lp2);
        const float q0_c2 = lq2 > -INFINITY ? expf(lq2 * invTq0 - logZq0) : 0.f;
        const float p1_c2 = fmaxf(0.f, p_c2 - q0_c2) * inv_z0;
        const float q1_c2 = q0_c2 * inv_rem1;
        const float inv_z1 = (z1 > 1e-30f) ? (1.f / z1) : 0.f;
        const float p2_c2 = fmaxf(0.f, p1_c2 - q1_c2) * inv_z1;
        const float rem_q2 = fmaxf(0.f, 1.f - q0_c0 - q0_c1);
        const float inv_rem2 = (rem_q2 > 1e-12f) ? (1.f / rem_q2) : 0.f;
        const float q2_c2 = q0_c2 * inv_rem2;
        const float alpha2 = (q2_c2 > 0.f) ? fminf(1.f, p2_c2 / q2_c2) : 0.f;
        const float u2 = mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, 2, 12u, anchor_pos);
        const bool acc2 = (u2 <= alpha2);
        if (acc2) {
          win_branch = 2;
          win_tau = 1;
          lp_win_c = lp2;
        } else {
          // All 3 branches rejected: Phase-2c L2-hot scan on row 0 (16B) for exact sample from p^(3)!
          const uint64_t s2c = s2a + 2;
          last_s = s2c;
          uint8_t* sb2c = comm::send_buf(ch, s2c);
          ResCand rc3{0.f, -INFINITY, INT_MAX, 0.f};
          if (b == 0) {
            rc3 = scan_residual_row(0, 0, 0, 1.f, mk_res_base(4u), 2, inv_z0, inv_rem1, inv_z1, inv_rem2);
            if (t == 0) *reinterpret_cast<ResCand*>(sb2c) = rc3;
          }
          comm::post_grid(ch, s2c, (uint32_t)sizeof(ResCand));
          comm::wait_all(ch, s2c);
          if (t < kRanks) {
            const uint4 v = comm::ld_cv16(comm::src(ch, s2c, t));
            *reinterpret_cast<uint4*>(&res_all[t]) = v;
          }
          __syncthreads();
          float z2 = 0.f, bg3 = -INFINITY, bgl3 = 0.f;
          int bi3 = INT_MAX;
          for (int r = 0; r < kRanks; ++r) {
            z2 += res_all[r].z_res;
            if (better(res_all[r].gv, res_all[r].gi, bg3, bi3))
              bg3 = res_all[r].gv, bi3 = res_all[r].gi, bgl3 = res_all[r].gl;
          }
          win_branch = -1;
          win_tau = 0;
          res_tok_final = (z2 > 1e-30f && bi3 < INT_MAX) ? bi3 : ((z1 > 1e-30f && bi2 < INT_MAX) ? bi2 : bi0);
          res_gl_final = (z2 > 1e-30f && bi3 < INT_MAX) ? bgl3 : ((z1 > 1e-30f && bi2 < INT_MAX) ? bgl2 : bgl0);
          res_row_final = 0;
        }
      }
    }
    comm::finish_grid(ch, last_s);
  }

  __syncthreads();
  if (t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
    *counter = 0;
    __threadfence_system();
    SampleOut& o = outs[in->step % kOutSlots];
    const int n_top = min(max(sp.n_top, 0), kTopLogprobs);
    int path[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if (win_branch == 0) {
      if (!full_cont0 && gamma0 >= 1) {
        // Exact backward MV=2 stopping over Branch 0 continuations i = 1..gamma0 (rows 1..k0-1)
        float* g = sv;
        g[0] = 1.f;
        for (int i = 1; i <= gamma0; ++i) {
          const float pi = g_mv_p[i], qi = g_mv_q[i];
          g[i] = qi > 0.f ? fminf(1.f, g[i - 1] * (pi / qi)) : 0.f;
        }
        int tau_c = 0;
        for (int i = gamma0 - 1; i >= 1; --i) {
          const float zr = g_mv_zres[1 + i];
          float beta = 0.f;
          if (g[i] >= 1.f) beta = zr > 0.f ? 1.f : 0.f;
          else {
            const float denom = (1.f - g[i]) + zr;
            beta = denom > 0.f ? (zr / denom) : 0.f;
          }
          if (mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, i, 13u, anchor_pos + 1 + i) <= beta) {
            tau_c = i;
            break;
          }
        }
        win_tau = 1 + tau_c;
        res_tok_final = g_mv_res_tok[win_tau];
        res_gl_final = g_mv_res_gl[win_tau];
        res_row_final = win_tau;
      }
      for (int k = 0; k <= win_tau; ++k) path[k] = k;
      // Write accepted drafts 0..win_tau-1
      for (int k = 0; k < win_tau; ++k) {
        const int tok = in->tokens[k + 1];
        const float dl_k = g_mv_dl[k];
        const float lp = dl_k > -INFINITY ? (dl_k * invT - g_mv_logZfull[k]) : -INFINITY;
        const uint32_t fl0 = *reinterpret_cast<const volatile uint32_t*>(&o.row[k].flags);
        fb[k] = tok;
        o.row[k] = SampleRow{tok, lp, dl_k, fl0};
      }
      if (!full_cont0 && res_tok_final < INT_MAX) {
        const float rlp = res_gl_final * invT - g_mv_logZfull[win_tau];
        const uint32_t fl0 = *reinterpret_cast<const volatile uint32_t*>(&o.row[win_tau].flags);
        fb[win_tau] = res_tok_final;
        o.row[win_tau] = SampleRow{res_tok_final, rlp, res_gl_final, fl0};
      }
      // If full_cont0: o.row[k0] and fb[k0] ALREADY hold leaf row k0's Phase-1 bonus sample!
    } else if (win_branch == 1) {
      path[0] = 0;
      path[1] = r_b1;
      if (win_tau >= 2) path[2] = r_b1 + 1;
      if (win_tau >= 3) path[3] = r_b1 + 2;
      // Depth 0 emitted token = c_1
      {
        const float lp = lp_win_c > -INFINITY ? (lp_win_c * invT - g_mv_logZfull[0]) : -INFINITY;
        const uint32_t fl0 = *reinterpret_cast<const volatile uint32_t*>(&o.row[0].flags);
        fb[0] = c1;
        o.row[0] = SampleRow{c1, lp, lp_win_c, fl0};
      }
      if (win_tau == 3) {
        // Depth 1 accepted d_{1,1}, Depth 2 accepted d_{1,2}, Depth 3 bonus from leaf row r_b1 + 2
        const int d11 = in->tokens[r_b1 + 1];
        const float dl1 = g_mv_dl[r_b1];
        const float lp1_d = dl1 > -INFINITY ? (dl1 * invT - g_mv_logZfull[r_b1]) : -INFINITY;
        const uint32_t fl1 = *reinterpret_cast<const volatile uint32_t*>(&o.row[r_b1].flags);
        fb[1] = d11;
        o.row[1] = SampleRow{d11, lp1_d, dl1, fl1};
        const int d12 = in->tokens[r_b1 + 2];
        const float dl2 = g_mv_dl[r_b1 + 1];
        const float lp2_d = dl2 > -INFINITY ? (dl2 * invT - g_mv_logZfull[r_b1 + 1]) : -INFINITY;
        const uint32_t fl2 = *reinterpret_cast<const volatile uint32_t*>(&o.row[r_b1 + 1].flags);
        fb[2] = d12;
        o.row[2] = SampleRow{d12, lp2_d, dl2, fl2};
        const SampleRow bonus_sr = o.row[r_b1 + 2];
        fb[3] = fb[r_b1 + 2];
        o.row[3] = bonus_sr;
      } else if (win_tau == 2) {
        // Depth 1 accepted d_{1,1}; Depth 2 either residual (k1>=3 rejected d_{1,2}) or leaf bonus (k1==2)
        const int d11 = in->tokens[r_b1 + 1];
        const float dl1 = g_mv_dl[r_b1];
        const float lp1_d = dl1 > -INFINITY ? (dl1 * invT - g_mv_logZfull[r_b1]) : -INFINITY;
        const uint32_t fl1 = *reinterpret_cast<const volatile uint32_t*>(&o.row[r_b1].flags);
        fb[1] = d11;
        o.row[1] = SampleRow{d11, lp1_d, dl1, fl1};
        if (k1 >= 3 && res_tok_final < INT_MAX) {
          const float rlp2 = res_gl_final * invT - g_mv_logZfull[r_b1 + 1];
          const uint32_t fl2 = *reinterpret_cast<const volatile uint32_t*>(&o.row[r_b1 + 1].flags);
          fb[2] = res_tok_final;
          o.row[2] = SampleRow{res_tok_final, rlp2, res_gl_final, fl2};
        } else {
          const SampleRow bonus_sr = o.row[r_b1 + 1];
          fb[2] = fb[r_b1 + 1];
          o.row[2] = bonus_sr;
        }
      } else if (k1 >= 2 && res_tok_final < INT_MAX) {
        // Depth 1 rejected d_{1,1}: emit exact residual sample from row r_b1
        const float rlp = res_gl_final * invT - g_mv_logZfull[r_b1];
        const uint32_t fl1 = *reinterpret_cast<const volatile uint32_t*>(&o.row[r_b1].flags);
        fb[1] = res_tok_final;
        o.row[1] = SampleRow{res_tok_final, rlp, res_gl_final, fl1};
      } else {
        // k1 == 1: Depth 1 bonus from leaf row r_b1
        const SampleRow bonus_sr = o.row[r_b1];
        fb[1] = fb[r_b1];
        o.row[1] = bonus_sr;
      }
    } else if (win_branch == 2) {
      path[0] = 0;
      path[1] = r_b2;
      const float lp = lp_win_c > -INFINITY ? (lp_win_c * invT - g_mv_logZfull[0]) : -INFINITY;
      const uint32_t fl0 = *reinterpret_cast<const volatile uint32_t*>(&o.row[0].flags);
      fb[0] = c2;
      o.row[0] = SampleRow{c2, lp, lp_win_c, fl0};
      const SampleRow bonus_sr = o.row[r_b2];
      fb[1] = fb[r_b2];
      o.row[1] = bonus_sr;
    } else {
      // All branches rejected (win_tau == 0): emit exact residual sample from p^(B)
      path[0] = 0;
      win_tau = 0;
      if (res_tok_final < INT_MAX) {
        const float rlp = res_gl_final * invT - g_mv_logZfull[0];
        const uint32_t fl0 = *reinterpret_cast<const volatile uint32_t*>(&o.row[0].flags);
        fb[0] = res_tok_final;
        o.row[0] = SampleRow{res_tok_final, rlp, res_gl_final, fl0};
      }
    }

    // Compact top_id / top_lp along winning path (path[k] >= k always -> safe ascending copy!)
    if (n_top > 0) {
      for (int k = 1; k <= win_tau; ++k) {
        const int sr = path[k];
        if (sr != k) {
          for (int j = 0; j < n_top; ++j) {
            o.top_id[k][j] = o.top_id[sr][j];
            o.top_lp[k][j] = o.top_lp[sr][j];
          }
        }
      }
    }

    tree->win_branch = win_branch;
    tree->win_tau = win_tau;
    for (int k = 0; k <= win_tau; ++k) tree->win_path[k] = path[k];

    const int bonus_tok = fb[win_tau];
    ss[0].count = win_tau + 1;
    ss[0].pos0 = in->pos[0];
    ss[0].bonus = in->force >= 0 ? in->force : bonus_tok;
    o.rows = win_tau + 1;

    // Keep NOREP ring & DSML/think guards in exact sync along winning path
    const bool rep_keep = (norep >> 30) & 1;
    const int norep_win = norep & ((1 << 30) - 1);
    const int u = min(max(in->slot[0], 0), kMaxUnits - 1);
    const int p0 = in->pos[0];
    if (norep_win > 0) {
      const bool kept = rep_keep && g_rep_init[u] && p0 <= g_rep_end[u] && p0 >= g_rep_start[u] &&
                        g_rep_pos[u][p0 & (kRepRing - 1)] == p0 && g_rep_tok[u][p0 & (kRepRing - 1)] == in->tokens[0];
      if (!kept && (!g_rep_init[u] || p0 != g_rep_end[u] || g_rep_tok[u][p0 & (kRepRing - 1)] != in->tokens[0])) {
        g_rep_start[u] = p0;
        g_rep_tok[u][p0 & (kRepRing - 1)] = in->tokens[0];
        g_rep_pos[u][p0 & (kRepRing - 1)] = p0;
        g_rep_init[u] = 1;
      }
      for (int i = 0; i <= win_tau; ++i) {
        const int pj = p0 + 1 + i;
        g_rep_tok[u][pj & (kRepRing - 1)] = fb[i];
        g_rep_pos[u][pj & (kRepRing - 1)] = pj;
      }
      g_rep_end[u] = p0 + win_tau + 1;
    }
    if (dsml_state) {
      const bool was = (dsml_state[u] >= 0 && dsml_state[u] == p0 && dsml_state[kMaxUnits + u] == in->tokens[0]);
      bool saw_dsml = false, saw_eos = false;
      for (int i = 0; i <= win_tau; ++i) {
        const int tin = in->tokens[path[i]];
        if (tin == 128825 || fb[i] == 128825) saw_dsml = true;
        if (fb[i] == 1) saw_eos = true;
      }
      if ((was || saw_dsml) && !saw_eos) {
        dsml_state[u] = p0 + win_tau + 1;
        dsml_state[kMaxUnits + u] = fb[win_tau];
      } else if (was || saw_eos) {
        dsml_state[u] = -1;
      }
      bool th = (dsml_state[2 * kMaxUnits + u] >= 0 && dsml_state[2 * kMaxUnits + u] == p0 &&
                 dsml_state[3 * kMaxUnits + u] == in->tokens[0]);
      for (int i = 0; i <= win_tau; ++i) {
        const int tin = in->tokens[path[i]], tout = fb[i];
        if (tin == 128821) th = true;
        else if (tin == 128822 || tin == 1) th = false;
        if (tout == 128821) th = true;
        else if (tout == 128822 || tout == 1) th = false;
      }
      if (th) {
        dsml_state[2 * kMaxUnits + u] = p0 + win_tau + 1;
        dsml_state[3 * kMaxUnits + u] = fb[win_tau];
      } else {
        dsml_state[2 * kMaxUnits + u] = -1;
      }
    }
    mctx.q_valid[0] = 0;
    __threadfence();
    pdl_launch_dependents();  // RACELOCK: release dependents only after last-CTA writes & counter=0
  }
}

template <int RB, bool Fast = true>
__global__ void __launch_bounds__(kThreads)
k_sample_maximal_phase2(comm::DevChannel ch, const float* logits, int vocab0, const StepIn* in, SampleOut* outs,
                        int32_t* fb, uint32_t* counter, SpecState* ss, MaximalDraftCtx mctx, int max_mode,
                        int norep, int32_t* dsml_state, bool mv2_sc = true, float qtrunc = 0.f,
                        bool mv2_attempt_key = true, bool sample_compact = true,
                        const attn::TreeDevMeta* tree = nullptr) {
  constexpr int G = sample_grid<RB>(), PER = RB / G;
  if constexpr (!Fast) wait_prev();
  const int R = in->rows;
  const bool is_batch = in->sbatch != 0;
  // Fast exit when no session in this step uses Maximal Verify (or when solo tree verifier handles this step).
  bool any_max = false;
  if (max_mode > 0 && in->spec == kSpecVerify && mctx.q_valid != nullptr) {
    if (!is_batch) {
      any_max = !(tree && tree->active) && mv_sess_active(*in, 0, mctx, max_mode);
    } else {
      const int ns = min(max(in->nsess, 1), kMaxSess);
      for (int k = 0; k < ns; ++k) {
        if (in->sess_on[k] && mv_sess_active(*in, k, mctx, max_mode)) {
          any_max = true;
          break;
        }
      }
    }
  }
  if constexpr (Fast) wait_prev();
  if (!any_max) {
    if constexpr (Fast) pdl_launch_dependents();
    return;
  }

  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ float s_gl;
  __shared__ int s_need_res;
  __shared__ __align__(16) ResCand res_all[PER][kRanks];

  const int t = threadIdx.x;
  // C1-WaveA DSGB10_MV2_SC: after wait_prev(), g_mv_p/g_mv_q are 100% bit-identical across all 4 TP ranks
  // (computed from rank-ordered RowCands all_[0..3] in k_sample), and mv_draw_u(mv2_attempt_key, sp.seed, in->step, ...)
  // is deterministic. When every active maximal session accepts all drafted tokens (tau == gamma), all 4 ranks
  // deterministically agree to skip comm::next_seq(ch) + the zero-payload Phase-2 RoCE collective (TVD = 0).
  bool any_need_res = true;
  if (mv2_sc) {
    if (t == 0) {
      bool need = false;
      auto sess_needs_res = [&](int en, int r0, int nk) -> bool {
        const int gamma = min(nk - 1, min((int)kDrafts, (int)mctx.q_valid[en]));
        if (gamma < 1) return false;
        const StepSamp sp = in->samp[en];
        const uint32_t attempt = in->step;
        const int anchor_pos = in->pos[r0];
        if (max_mode == 1) {
          for (int i = 0; i < gamma; ++i) {
            const float pi = g_mv_p[r0 + i];
            const float qi = g_mv_q[r0 + i];
            const float ratio = qi > 0.f ? fminf(1.f, pi / qi) : 0.f;
            if (!(mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, i, 1u, in->pos[r0 + i]) <= ratio))
              return true;
          }
          return false;
        } else {
          float g_cur = 1.f;
          for (int i = 1; i <= gamma; ++i) {
            const float pi = g_mv_p[r0 + i - 1];
            const float qi = g_mv_q[r0 + i - 1];
            g_cur = qi > 0.f ? fminf(1.f, g_cur * (pi / qi)) : 0.f;
          }
          return !(mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, gamma, 2u, in->pos[r0 + gamma]) <= g_cur);
        }
      };
      if (!is_batch) {
        if (mv_sess_active(*in, 0, mctx, max_mode)) need = sess_needs_res(0, 0, R);
      } else {
        int r0 = 0;
        while (r0 < R) {
          const int en = min(max(in->sess[r0], 0), kMaxSess - 1);
          int nk = 1;
          while (r0 + nk < R && in->sess[r0 + nk] == in->sess[r0]) ++nk;
          if (mv_sess_active(*in, en, mctx, max_mode) && sess_needs_res(en, r0, nk)) {
            need = true;
            break;
          }
          r0 += nk;
        }
      }
      s_need_res = need ? 1 : 0;
    }
    __syncthreads();
    any_need_res = (s_need_res != 0);
  }

  if (any_need_res) {
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);

  for (int j = 0; j < PER; ++j) {
    const int b = blockIdx.x + j * G;
    ResCand* mine = reinterpret_cast<ResCand*>(sb) + b;
    float z_res = 0.f, gv = -INFINITY, gl = 0.f;
    int gi = INT_MAX;

    if (b < R) {
      const int en = is_batch ? min(max(in->sess[b], 0), kMaxSess - 1) : 0;
      if (mv_sess_active(*in, en, mctx, max_mode)) {
        int r0 = 0, nk = R;
        if (is_batch) {
          r0 = b;
          while (r0 > 0 && in->sess[r0 - 1] == en) --r0;
          int r1 = b + 1;
          while (r1 < R && in->sess[r1] == en) ++r1;
          nk = r1 - r0;
        }
        const int depth = b - r0;
        const int gamma = min(nk - 1, min((int)kDrafts, (int)mctx.q_valid[en]));
        if (gamma >= 1 && depth < gamma) {
          const StepSamp sp = in->samp[en];
          const float invT = 1.f / sp.temperature;
          const float invTq = mv_inv_td(mctx, depth) * invT;
          bool need_scan = false;
          float g_scale = 1.f;

          const uint32_t attempt = in->step;
          const int anchor_pos = in->pos[r0];
          if (max_mode == 1) {
            // Token-level Maximal Coupling: only the SINGLE first-rejected row needs residual scan!
            int j_rej = gamma;
            for (int i = 0; i < gamma; ++i) {
              const float pi = g_mv_p[r0 + i];
              const float qi = g_mv_q[r0 + i];
              const float ratio = qi > 0.f ? fminf(1.f, pi / qi) : 0.f;
              if (mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, i, 1u, in->pos[r0 + i]) > ratio) {
                j_rej = i;
                break;
              }
            }
            need_scan = (depth == j_rej);
            g_scale = 1.f;
          } else {
            // Backward Joint Block Verification (arXiv:2403.10444), zero-stack scalar recurrence:
            // Computes exact g[depth] and g[gamma] without a local array (0 B stack spill, 0-ULP identical).
            float g_cur = 1.f;
            float g_at_depth = 1.f;
            int i_star = 0;
            for (int i = 1; i <= gamma; ++i) {
              const float pi = g_mv_p[r0 + i - 1];
              const float qi = g_mv_q[r0 + i - 1];
              g_cur = qi > 0.f ? fminf(1.f, g_cur * (pi / qi)) : 0.f;
              if (i == depth) g_at_depth = g_cur;
              if (i < gamma && g_cur >= 1.f) i_star = i;
            }
            const float u_full = mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, gamma, 2u, in->pos[r0 + gamma]);
            if (u_full > g_cur && depth >= i_star) {
              need_scan = true;
              g_scale = g_at_depth;
            }
          }

          if (need_scan) {
            const float logZp = g_mv_logZp[b];
            const float logZq = g_mv_logZq[b];
            const int keep = g_mv_keep[b];
            const float qcut =
                (!is_batch && qtrunc > 0.f && mctx.solo_qm) ? (mctx.solo_qm[depth] - qtrunc) : -INFINITY;
            const uint64_t res_base =
                mv2_attempt_key
                    ? (mix64(sp.seed ^ 0x517CC1B727220A95ull ^ ((uint64_t)attempt * 0xBF58476D1CE4E5B9ull)) ^
                       ((uint64_t)(uint32_t)anchor_pos * 0x9E3779B97F4A7C15ull) ^
                       ((uint64_t)(uint32_t)depth * 0x94D049BB133111EBull))
                    : (mix64(sp.seed ^ 0x517CC1B727220A95ull) ^
                       ((uint64_t)(uint32_t)in->pos[b] * 0x9E3779B97F4A7C15ull));
            auto step_res = [&](float lp_v, float lq_v, int idx) {
              if (lp_v > -INFINITY) {
                const float pv = expf(lp_v * invT - logZp);
                const float qv = (lq_v >= qcut && lq_v > -INFINITY) ? expf(lq_v * invTq - logZq) : 0.f;
                const float w = fmaf(g_scale, pv, -qv);
                if (w > 0.f) {
                  z_res += w;
                  const int id = vocab0 + idx;
                  const float sc = logf(w) + gumbel_noise(mix64(res_base + (uint64_t)id * 0xD1B54A32D192ED03ull));
                  if (better(sc, id, gv, gi)) gv = sc, gi = id, gl = lp_v;
                }
              }
            };
            if (keep > 0) {
              // Truncated top-k/top-p target: residual support is strictly a subset of ui[0..keep-1] (<= 256 tokens)!
              for (int i = t; i < keep; i += kThreads) {
                const int id = g_mv_ui[b][i];
                if (id >= vocab0 && id < vocab0 + kVocabPart) {
                  const float lp_v = g_mv_uv[b][i];
                  const float lq_v = mv_read_q(mctx, is_batch, en, depth, id - vocab0);
                  step_res(lp_v, lq_v, id - vocab0);
                }
              }
            } else if (keep < 0) {
              // W41_MV_PHASE2_KEEP_NEG: exact threshold support for |S| > 256 or tie-split
              const uint32_t tau_ord = g_mv_tau_ord[b];
              const int32_t id_cut = g_mv_id_cut[b];
              const float* lp_row = logits + (size_t)b * kVocabPart;
              for (int idx = t; idx < kVocabPart; idx += kThreads) {
                const float lp_v = lp_row[idx];
                const int id = vocab0 + idx;
                if (w41_in_support(lp_v, id, tau_ord, id_cut)) {
                  const float lq_v = mv_read_q(mctx, is_batch, en, depth, idx);
                  step_res(lp_v, lq_v, idx);
                }
              }
            } else if constexpr (Fast) {
              // R3-MV2-FAST: 128-bit vectorized loads for BOTH target logits and draft q logits (float4 / uint4).
              const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocabPart);
              if (!is_batch) {
                const float4* q4 = reinterpret_cast<const float4*>(mctx.solo_dl_f32 + (size_t)depth * kVocabPart);
                for (int i = t; i < kVec; i += kThreads) {
                  const float4 lv = l4[i];
                  const float4 qv4 = q4[i];
                  const int idx0 = 4 * i;
                  step_res(lv.x, qv4.x, idx0);
                  step_res(lv.y, qv4.y, idx0 + 1);
                  step_res(lv.z, qv4.z, idx0 + 2);
                  step_res(lv.w, qv4.w, idx0 + 3);
                }
              } else {
                const uint4* q8 = reinterpret_cast<const uint4*>(
                    mctx.batch_dl_bf16 + (size_t)(en * kDrafts + depth) * kVocabPart);
                for (int i = t; i < kVec8; i += kThreads) {
                  const float4 lv0 = l4[2 * i];
                  const float4 lv1 = l4[2 * i + 1];
                  const uint4 qb = q8[i];
                  const float2 q0 = mv_u32_to_f2(qb.x);
                  const float2 q1 = mv_u32_to_f2(qb.y);
                  const float2 q2 = mv_u32_to_f2(qb.z);
                  const float2 q3 = mv_u32_to_f2(qb.w);
                  const int idx0 = 8 * i;
                  step_res(lv0.x, q0.x, idx0);
                  step_res(lv0.y, q0.y, idx0 + 1);
                  step_res(lv0.z, q1.x, idx0 + 2);
                  step_res(lv0.w, q1.y, idx0 + 3);
                  step_res(lv1.x, q2.x, idx0 + 4);
                  step_res(lv1.y, q2.y, idx0 + 5);
                  step_res(lv1.z, q3.x, idx0 + 6);
                  step_res(lv1.w, q3.y, idx0 + 7);
                }
              }
            } else {
              // Legacy scalar draft q path (DSGB10_MV2_FAST=0).
              const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocabPart);
              for (int i = t; i < kVec; i += kThreads) {
                const float4 q4 = l4[i];
                const int idx0 = 4 * i;
                step_res(q4.x, mv_read_q(mctx, is_batch, en, depth, idx0), idx0);
                step_res(q4.y, mv_read_q(mctx, is_batch, en, depth, idx0 + 1), idx0 + 1);
                step_res(q4.z, mv_read_q(mctx, is_batch, en, depth, idx0 + 2), idx0 + 2);
                step_res(q4.w, mv_read_q(mctx, is_batch, en, depth, idx0 + 3), idx0 + 3);
              }
            }
            z_res = block_sum(z_res, sv);
            const int my = gi;
            const float myl = gl;
            block_argmax(gv, gi, sv, si);
            if (my == gi) s_gl = myl;
            __syncthreads();
            gl = (gi < INT_MAX) ? s_gl : 0.f;
          }
        }
      }
    }
    if (t == 0 && (!sample_compact || b < R)) *mine = ResCand{z_res, gv, gi, gl};
    if (PER > 1) __syncthreads();
  }

  const int actual_R_p2 = min(max(R, 1), RB);
  comm::post_grid(ch, s, (uint32_t)((sample_compact ? actual_R_p2 : RB) * sizeof(ResCand)));
  comm::wait_all(ch, s);
  for (int j = 0; j < PER; ++j) {
    const int b = blockIdx.x + j * G;
    if (b < R && t < kRanks) {
      const uint4 v = comm::ld_cv16(comm::src(ch, s, t) + (size_t)b * sizeof(ResCand));
      *reinterpret_cast<uint4*>(&res_all[j][t]) = v;
    }
  }
  comm::finish_grid(ch, s);

  for (int j = 0; j < PER; ++j) {
    const int b = blockIdx.x + j * G;
    if (b < R && t == 0) {
      float ztot = 0.f, bg = -INFINITY, bgl = 0.f;
      int bi = INT_MAX;
      for (int r = 0; r < kRanks; ++r) {
        ztot += res_all[j][r].z_res;
        if (better(res_all[j][r].gv, res_all[j][r].gi, bg, bi))
          bg = res_all[j][r].gv, bi = res_all[j][r].gi, bgl = res_all[j][r].gl;
      }
      g_mv_zres[b] = ztot;
      g_mv_res_tok[b] = bi;
      g_mv_res_gl[b] = bgl;
    }
  }

  __threadfence_system();
  __syncthreads();
  }  // end if (any_need_res)
  // RACELOCK: defer pdl_launch_dependents() until after last-CTA finalizer & counter=0
  if (t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
    *counter = 0;
    __threadfence_system();
    SampleOut& o = outs[in->step % kOutSlots];
    const bool rep_keep = (norep >> 30) & 1;
    const int norep_win = norep & ((1 << 30) - 1);

    auto finalize_session = [&](int en, int r0, int nk) {
      const StepSamp sp = in->samp[en];
      const float invT = 1.f / sp.temperature;
      const int gamma = min(nk - 1, min((int)kDrafts, (int)mctx.q_valid[en]));
      const uint32_t attempt = in->step;
      const int anchor_pos = in->pos[r0];
      int tau = 0;
      if (gamma >= 1) {
        if (max_mode == 1) {
          tau = gamma;
          for (int i = 0; i < gamma; ++i) {
            const float pi = g_mv_p[r0 + i];
            const float qi = g_mv_q[r0 + i];
            const float ratio = qi > 0.f ? fminf(1.f, pi / qi) : 0.f;
            if (mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, i, 1u, in->pos[r0 + i]) > ratio) {
              tau = i;
              break;
            }
          }
        } else {
          // Exact Sun et al. (arXiv:2403.10444) Backward Joint Block Verification
          // Reuse dead SMEM sv[0..kDrafts] (t == 0 only, after final __syncthreads()) -> 0 B local stack!
          float* g = sv;
          g[0] = 1.f;
          for (int i = 1; i <= gamma; ++i) {
            const float pi = g_mv_p[r0 + i - 1];
            const float qi = g_mv_q[r0 + i - 1];
            g[i] = qi > 0.f ? fminf(1.f, g[i - 1] * (pi / qi)) : 0.f;
          }
          if (mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, gamma, 2u, in->pos[r0 + gamma]) <= g[gamma]) {
            tau = gamma;
          } else {
            tau = 0;
            for (int i = gamma - 1; i >= 1; --i) {
              const float zr = g_mv_zres[r0 + i];
              float beta = 0.f;
              if (g[i] >= 1.f) {
                beta = zr > 0.f ? 1.f : 0.f;
              } else {
                const float denom = (1.f - g[i]) + zr;
                beta = denom > 0.f ? (zr / denom) : 0.f;
              }
              if (mv_draw_u(mv2_attempt_key, sp.seed, attempt, anchor_pos, i, 3u, in->pos[r0 + i]) <= beta) {
                tau = i;
                break;
              }
            }
          }
        }
      }
      // Write accepted drafts 0..tau-1 and residual token at tau (when tau < gamma; tau == gamma keeps Phase-1 bonus).
      for (int i = 0; i < tau; ++i) {
        const int tok = in->tokens[r0 + i + 1];
        const float dl_i = g_mv_dl[r0 + i];
        const float lp = dl_i > -INFINITY ? (dl_i * invT - g_mv_logZfull[r0 + i]) : -INFINITY;
        const uint32_t fl0 = *reinterpret_cast<const volatile uint32_t*>(&o.row[r0 + i].flags);
        fb[r0 + i] = tok;
        o.row[r0 + i] = SampleRow{tok, lp, dl_i, fl0};
      }
      if (tau < gamma) {
        const int rtok = g_mv_res_tok[r0 + tau];
        if (rtok < INT_MAX) {
          const float rgl = g_mv_res_gl[r0 + tau];
          const float rlp = rgl * invT - g_mv_logZfull[r0 + tau];
          const uint32_t fl0 = *reinterpret_cast<const volatile uint32_t*>(&o.row[r0 + tau].flags);
          fb[r0 + tau] = rtok;
          o.row[r0 + tau] = SampleRow{rtok, rlp, rgl, fl0};
        }
      }
      const int bonus_tok = fb[r0 + tau];
      ss[en].count = tau + 1;
      ss[en].pos0 = in->pos[r0];
      ss[en].bonus = in->force >= 0 ? in->force : bonus_tok;
      if (is_batch) {
        o.sess_rows[en] = tau + 1;
      } else {
        o.rows = tau + 1;
      }
      // Keep NOREP ring & DSML/think guards in exact sync for this session.
      const int u = min(max(is_batch ? in->sess_slot[en] : in->slot[0], 0), kMaxUnits - 1);
      const int p0 = in->pos[r0];
      if (norep_win > 0) {
        const bool kept = rep_keep && g_rep_init[u] && p0 <= g_rep_end[u] && p0 >= g_rep_start[u] &&
                          g_rep_pos[u][p0 & (kRepRing - 1)] == p0 && g_rep_tok[u][p0 & (kRepRing - 1)] == in->tokens[r0];
        if (!kept && (!g_rep_init[u] || p0 != g_rep_end[u] || g_rep_tok[u][p0 & (kRepRing - 1)] != in->tokens[r0])) {
          g_rep_start[u] = p0;
          g_rep_tok[u][p0 & (kRepRing - 1)] = in->tokens[r0];
          g_rep_pos[u][p0 & (kRepRing - 1)] = p0;
          g_rep_init[u] = 1;
        }
        for (int i = 0; i <= tau; ++i) {
          const int pj = p0 + 1 + i;
          g_rep_tok[u][pj & (kRepRing - 1)] = fb[r0 + i];
          g_rep_pos[u][pj & (kRepRing - 1)] = pj;
        }
        g_rep_end[u] = p0 + tau + 1;
      }
      if (dsml_state) {
        const bool was = (dsml_state[u] >= 0 && dsml_state[u] == p0 && dsml_state[kMaxUnits + u] == in->tokens[r0]);
        bool saw_dsml = false, saw_eos = false;
        for (int i = 0; i <= tau; ++i) {
          if (in->tokens[r0 + i] == 128825 || fb[r0 + i] == 128825) saw_dsml = true;
          if (fb[r0 + i] == 1) saw_eos = true;
        }
        if ((was || saw_dsml) && !saw_eos) {
          dsml_state[u] = p0 + tau + 1;
          dsml_state[kMaxUnits + u] = fb[r0 + tau];
        } else if (was || saw_eos) {
          dsml_state[u] = -1;
        }
        bool th = (dsml_state[2 * kMaxUnits + u] >= 0 && dsml_state[2 * kMaxUnits + u] == p0 &&
                   dsml_state[3 * kMaxUnits + u] == in->tokens[r0]);
        for (int i = 0; i <= tau; ++i) {
          const int tin = in->tokens[r0 + i], tout = fb[r0 + i];
          if (tin == 128821) th = true;
          else if (tin == 128822 || tin == 1) th = false;
          if (tout == 128821) th = true;
          else if (tout == 128822 || tout == 1) th = false;
        }
        if (th) {
          dsml_state[2 * kMaxUnits + u] = p0 + tau + 1;
          dsml_state[3 * kMaxUnits + u] = fb[r0 + tau];
        } else {
          dsml_state[2 * kMaxUnits + u] = -1;
        }
      }
      // Invalidate q_valid for this session after consuming its drafts (dspark refreshes it on the next draft pass).
      mctx.q_valid[en] = 0;
    };

    if (!is_batch) {
      if (mv_sess_active(*in, 0, mctx, max_mode)) finalize_session(0, 0, R);
    } else {
      int r0 = 0;
      while (r0 < R) {
        const int en = min(max(in->sess[r0], 0), kMaxSess - 1);
        int nk = 1;
        while (r0 + nk < R && in->sess[r0 + nk] == in->sess[r0]) ++nk;
        if (mv_sess_active(*in, en, mctx, max_mode)) finalize_session(en, r0, nk);
        r0 += nk;
      }
    }
    if constexpr (Fast) {
      __threadfence();
      pdl_launch_dependents();  // RACELOCK: race-free dependent release
    }
  }
}

template <int RB>
__global__ void __launch_bounds__(kThreads) k_sample(comm::DevChannel ch, const float* logits, int vocab0,
                                                     const StepIn* in, const uint64_t* ctl, SampleOut* outs,
                                                     int32_t* fb, uint32_t* counter, SpecState* ss, float relax,
                                                     float lpmin, float relax_maxt, float relax_tgap, int norep,
                                                     float relax_b, float lpmin_b, int32_t* dsml_state,
                                                     bool dsml_guard, bool think_guard, float think_gap,
                                                     float think_lpmin, float relax_delta, int relax_run,
                                                     MaximalDraftCtx mctx, int max_mode, bool mv2_fast = true,
                                                     float qtrunc = 0.f, bool sample_compact = true,
                                                     const void* head_parts = nullptr, int head_part_ctas = 0,
                                                     attn::TreeDevMeta* tree = nullptr,
                                                     const float* dl_tree = nullptr,
                                                     bool exact_trunc = true) {  // W41_KSAMPLE_PARAM
  // fq: relax_run = k | g << 8. k (DSGB10_FQ_RELAX_RUN): a relax-accepted draft stands only when at least k drafts after
  // it are accepted in the same step, else the step ends at its row with the row's own token. g (DSGB10_FQ_RELAX_COPY):
  // no relaxed accept whose draft and the g - 1 drafts after it already occur in the NOREP history.
  const int rx_k = relax_run & 0xff, rx_g = (relax_run >> 8) & 0xff;
  // fq (DSGB10_FQ_RELAX_LOOSE_N=N): one-session rows within N tokens of their NOREP history's start (the answer's start
  // with DSGB10_FQ_REP_KEEP=1) relax without the gap cap (DSGB10_RELAX), only the probability floor (DSGB10_RELAX_P)
  const int rx_loose = (relax_run >> 16) & 0x7fff;
  // fq (DSGB10_FQ_REP_KEEP=1, bit 30 of norep): a step behind the NOREP history's end (its run restarted, the queued
  // step discarded) keeps the history before it instead of starting it again from its own position
  const bool rep_keep = (norep >> 30) & 1;
  norep &= (1 << 30) - 1;
  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ int hist[257];
  __shared__ int s_n, s_b;
  __shared__ float s_gl;
  __shared__ float cv[kCand];
  __shared__ int ci[kCand];
  constexpr int G = sample_grid<RB>(), PER = RB / G;
  // R2-07 (0-ULP): reuse dead all/uv/ui SMEM (>=4288 B) for thread-0 SpecVerdict[kMaxSess] (2520 B)
  // after the final __syncthreads(), eliminating k_sample's 2544 B/thread local stack frame (+0 B SMEM).
  __shared__ __align__(16) union {
    struct {
      RowCand all[PER][kRanks];
      float uv[kRanks * kCand];
      int ui[kRanks * kCand];
    } s;
    SpecVerdict verdict[kMaxSess];
  } sm;
  RowCand (&all)[PER][kRanks] = sm.s.all;
  float (&uv)[kRanks * kCand] = sm.s.uv;
  int (&ui)[kRanks * kCand] = sm.s.ui;
  __shared__ uint64_t s_ctl, s_ctl_hi;
  __shared__ int s_any_cand;

  wait_prev();
  const int t = threadIdx.x;
  const int R = in->rows;
  const int actual_R = min(max(R, 1), RB);
  if (t == 0) s_any_cand = 0;
  __syncthreads();
  if (sample_compact) {
    bool local_cand = false;
    for (int r = t; r < R; r += kThreads) {
      const StepSamp& sp_r = in->samp[min(max(in->sess[r], 0), kMaxSess - 1)];
      const bool gr = !(sp_r.temperature > 0.f);
      const int tkr = sp_r.top_k > 0 ? (sp_r.top_k & (kSampMaximal - 1)) : 0;
      if ((!gr && (tkr > 0 || sp_r.top_p < 1.f)) || sp_r.n_top > 0) {
        local_cand = true;
        break;
      }
    }
    if (__any_sync(0xffffffffu, local_cand) && (t & 31) == 0) atomicOr(&s_any_cand, 1);
  }
  __syncthreads();
  const bool use_compact = sample_compact && (s_any_cand == 0);
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  if (blockIdx.x == 0 && t == 0) {
    const uint64_t c0 = ch.rank == 0 ? *reinterpret_cast<const volatile uint64_t*>(ctl) : 0ull;
    const uint64_t c1 = ch.rank == 0 ? *reinterpret_cast<const volatile uint64_t*>(ctl + 1) : 0ull;
    *reinterpret_cast<uint4*>(sb) = make_uint4((uint32_t)c0, (uint32_t)(c0 >> 32), (uint32_t)c1, (uint32_t)(c1 >> 32));
  }
#define ROW_PARAMS                                                                                          \
  const StepSamp sp = in->samp[min(max(b < R ? in->sess[b] : 0, 0), kMaxSess - 1)]; /* row b's session's */ \
  const float T = sp.temperature;                                                                           \
  const bool greedy = !(T > 0.f);                                                                           \
  const float invT = greedy ? 1.f : 1.f / T;                                                                \
  const int top_k = sp.top_k > 0 ? (sp.top_k & (kSampMaximal - 1)) : 0; /* flag bits are not top-k */        \
  const bool gum = !greedy && sp.top_k > 0 && (sp.top_k & kSampGumbel) != 0;                                \
  const bool force_exact = sp.top_k > 0 && (sp.top_k & kSampExact) != 0;                                    \
  const bool is_maximal = !greedy && sp.top_k > 0 && (sp.top_k & kSampMaximal) != 0;                        \
  const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);                                              \
  const int n_top = min(max(sp.n_top, 0), kTopLogprobs);                                                    \
  const bool cand = trunc || n_top > 0;                                                                     \
  const int pos = in->pos[b];                                                                               \
  (void)n_top, (void)cand, (void)pos, (void)trunc, (void)gum, (void)top_k, (void)force_exact;
  for (int j = 0; j < PER; ++j) {
  const int b = blockIdx.x + j * G;
  ROW_PARAMS
  RowCand* mine = reinterpret_cast<RowCand*>(sb + kHdr) + b;
  if (b < R) {
    const bool is_batch_p1 = in->sbatch != 0;
    const bool tree_p1 = (!is_batch_p1 && tree && tree->active && b < 8);
    const int en_p1 = is_batch_p1 ? min(max(in->sess[b], 0), kMaxSess - 1) : 0;
    const int next_row_p1 = tree_p1 ? tree->child[b] : (b + 1 < R && (!is_batch_p1 || in->sess[b + 1] == in->sess[b]) ? (b + 1) : -1);
    const bool has_next_p1 = (next_row_p1 >= 0);
    int depth_p1 = b;
    int qslot_p1 = b;
    if (tree_p1) {
      qslot_p1 = tree->q_slot[b];
      depth_p1 = (qslot_p1 >= 7) ? (qslot_p1 - 6) : qslot_p1;
    } else if (is_batch_p1) {
      int r0_p1 = b;
      while (r0_p1 > 0 && in->sess[r0_p1 - 1] == en_p1) --r0_p1;
      depth_p1 = b - r0_p1;
      qslot_p1 = depth_p1;
    }
    const bool max_row_p1 = is_maximal && ss && has_next_p1 && depth_p1 >= 0 && depth_p1 < kDrafts &&
                            mv_sess_active(*in, en_p1, mctx, max_mode) && depth_p1 < (int)mctx.q_valid[en_p1];
    // R3-MV2-FAST: skip 64,640 wasted Gumbel logf() + block_argmax on maximal draft rows (depth < gamma);
    // bonus row (depth == gamma) and all non-maximal / seeded / greedy rows run unchanged (0-ULP identical).
    const bool do_gumbel = !greedy && !(mv2_fast && max_row_p1);

    const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocabPart);
    float m = -INFINITY;
    int mi = INT_MAX;
    float z = 0.f, gv = -INFINITY, gl = 0.f;
    int gi = INT_MAX;
    if (head_parts && head_part_ctas > 0 && !cand) {
      // DSGB10_HEAD_FUSED_RED: reduce 505 or 2020 L2-resident 32B HeadCtaParts (<= 2 items/thread, 0 DRAM logit reads!)
      const dsk::HeadCtaPart* hp = reinterpret_cast<const dsk::HeadCtaPart*>(head_parts) + (size_t)b * head_part_ctas;
      float p_m0 = -INFINITY, p_z0 = 0.f, p_m1 = -INFINITY, p_z1 = 0.f;
      int n_loc = 0;
      for (int c = t; c < head_part_ctas; c += kThreads) {
        const uint4* p4 = reinterpret_cast<const uint4*>(hp + c);
        const uint4 u0 = p4[0];
        const uint4 u1 = p4[1];
        const float cm = __uint_as_float(u0.x);
        const int cmi = (int32_t)u0.y;
        const float cz = __uint_as_float(u0.z);
        const float cgv = __uint_as_float(u0.w);
        const int cgi = (int32_t)u1.x;
        const float cgl = __uint_as_float(u1.y);
        if (cm > -INFINITY && better(cm, cmi, m, mi)) m = cm, mi = cmi;
        if (do_gumbel && cgi < INT_MAX && better(cgv, cgi, gv, gi)) gv = cgv, gi = cgi, gl = cgl;
        if (n_loc == 0) p_m0 = cm, p_z0 = cz;
        else if (n_loc == 1) p_m1 = cm, p_z1 = cz;
        ++n_loc;
      }
      block_argmax(m, mi, sv, si);
      if (n_loc >= 1 && p_z0 > 0.f) z += p_z0 * expf((p_m0 - m) * invT);
      if (n_loc >= 2 && p_z1 > 0.f) z += p_z1 * expf((p_m1 - m) * invT);
      if (head_part_ctas > 2 * kThreads) {
        for (int c = t + 2 * kThreads; c < head_part_ctas; c += kThreads) {
          const float cm = hp[c].m;
          const float cz = hp[c].z;
          if (cz > 0.f) z += cz * expf((cm - m) * invT);
        }
      }
      z = block_sum(z, sv);
      if (do_gumbel) {
        const int my = gi;
        const float myl = gl;
        block_argmax(gv, gi, sv, si);
        if (my == gi) s_gl = myl;
      }
    } else {
      // the max and its lowest id; ids ascend within a thread (vector i covers ids 4i .. 4i + 3)
      for (int i = t; i < kVec; i += kThreads) {
        const float4 q = l4[i];
        const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int c = 0; c < 4; ++c)
          if (e[c] > m) m = e[c], mi = vocab0 + 4 * i + c;
      }
      block_argmax(m, mi, sv, si);
      // partition sum, and the Gumbel-max winner (noise hashed from the seed, position and id)
      const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
      for (int i = t; i < kVec; i += kThreads) {
        const float4 q = l4[i];
        const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (e[c] > -INFINITY) z += expf((e[c] - m) * invT);
          if (do_gumbel) {
            const int id = vocab0 + 4 * i + c;
            const float g = e[c] > -INFINITY
                                ? (e[c] * invT + gumbel_noise(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull)))
                                : -INFINITY;
            if (g > gv) gv = g, gi = id, gl = e[c];
          }
        }
      }
      z = block_sum(z, sv);
      if (do_gumbel) {
        const int my = gi;
        const float myl = gl;
        block_argmax(gv, gi, sv, si);
        if (my == gi) s_gl = myl;
      }
    }
    // candidates: the logits of the best bins that together hold at most kCand
    float tcut = -INFINITY;
    int nc = 0;
    if (cand) {
      for (int k = t; k < 257; k += kThreads) hist[k] = 0;
      if (t == 0) s_n = 0;
      __syncthreads();
      for (int i0 = 0; i0 < kVec; i0 += kThreads) {  // whole warps in step (__match_any_sync)
        const int i = i0 + t;
        const float4 q = i < kVec ? l4[i] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int k = bin_of(m, e[c]);
          // warp-aggregated: one atomic per distinct bin of the warp
          const unsigned peers = __match_any_sync(0xffffffffu, k);
          if (k < 256 && (t & 31) == __ffs(peers) - 1) atomicAdd(&hist[k], __popc(peers));
        }
      }
      __syncthreads();
      if (t == 0) {
        int cum = 0, last = -1;
        for (int k = 0; k < 256 && cum + hist[k] <= kCand; ++k) cum += hist[k], last = k;
        s_b = last;
      }
      __syncthreads();
      const int last = s_b;
      float ex = -INFINITY;
      for (int i = t; i < kVec; i += kThreads) {
        const float4 q = l4[i];
        const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (bin_of(m, e[c]) <= last) {
            const int k = atomicAdd(&s_n, 1);
            cv[k] = e[c];
            ci[k] = vocab0 + 4 * i + c;
          } else {
            ex = fmaxf(ex, e[c]);
          }
        }
      }
      tcut = block_max(ex, sv);  // its barriers also publish cv, ci, s_n
      nc = s_n;
      if (t < nc) {  // sort by counting: rank = the candidates that come before
        const float v = cv[t];
        const int id = ci[t];
        int rk = 0;
        for (int k = 0; k < nc; ++k) rk += better(cv[k], ci[k], v, id);
        mine->v[rk] = v;
        mine->id[rk] = id;
      }
    }
    float qm = -INFINITY, qz = 0.f, qdl = -INFINITY;
    if (max_row_p1) {
      const float invTq = mv_inv_td(mctx, depth_p1) * invT;
      const float qcut =
          (!is_batch_p1 && qtrunc > 0.f && mctx.solo_qm) ? (mctx.solo_qm[depth_p1] - qtrunc) : -INFINITY;
      if (mv2_fast) {
        if (!is_batch_p1) {
          const float* qsrc = (qslot_p1 >= 7 && dl_tree) ? (dl_tree + (size_t)(qslot_p1 - 7) * kVocabPart)
                                                         : (mctx.solo_dl_f32 + (size_t)qslot_p1 * kVocabPart);
          const float4* q4p = reinterpret_cast<const float4*>(qsrc);
          for (int i = t; i < kVec; i += kThreads) {
            const float4 v = q4p[i];
            if (v.x >= qcut) qm = fmaxf(qm, v.x);
            if (v.y >= qcut) qm = fmaxf(qm, v.y);
            if (v.z >= qcut) qm = fmaxf(qm, v.z);
            if (v.w >= qcut) qm = fmaxf(qm, v.w);
          }
          qm = block_max(qm, sv);
          if (qm > -INFINITY) {
            for (int i = t; i < kVec; i += kThreads) {
              const float4 v = q4p[i];
              if (v.x >= qcut && v.x > -INFINITY) qz += expf((v.x - qm) * invTq);
              if (v.y >= qcut && v.y > -INFINITY) qz += expf((v.y - qm) * invTq);
              if (v.z >= qcut && v.z > -INFINITY) qz += expf((v.z - qm) * invTq);
              if (v.w >= qcut && v.w > -INFINITY) qz += expf((v.w - qm) * invTq);
            }
          }
        } else {
          const uint4* q8p = reinterpret_cast<const uint4*>(
              mctx.batch_dl_bf16 + (size_t)(en_p1 * kDrafts + depth_p1) * kVocabPart);
          for (int i = t; i < kVec8; i += kThreads) {
            const uint4 u = q8p[i];
            const float2 f0 = mv_u32_to_f2(u.x);
            const float2 f1 = mv_u32_to_f2(u.y);
            const float2 f2 = mv_u32_to_f2(u.z);
            const float2 f3 = mv_u32_to_f2(u.w);
            qm = fmaxf(qm, fmaxf(fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
                                 fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y))));
          }
          qm = block_max(qm, sv);
          for (int i = t; i < kVec8; i += kThreads) {
            const uint4 u = q8p[i];
            const float2 f0 = mv_u32_to_f2(u.x);
            const float2 f1 = mv_u32_to_f2(u.y);
            const float2 f2 = mv_u32_to_f2(u.z);
            const float2 f3 = mv_u32_to_f2(u.w);
            if (f0.x > -INFINITY) qz += expf((f0.x - qm) * invTq);
            if (f0.y > -INFINITY) qz += expf((f0.y - qm) * invTq);
            if (f1.x > -INFINITY) qz += expf((f1.x - qm) * invTq);
            if (f1.y > -INFINITY) qz += expf((f1.y - qm) * invTq);
            if (f2.x > -INFINITY) qz += expf((f2.x - qm) * invTq);
            if (f2.y > -INFINITY) qz += expf((f2.y - qm) * invTq);
            if (f3.x > -INFINITY) qz += expf((f3.x - qm) * invTq);
            if (f3.y > -INFINITY) qz += expf((f3.y - qm) * invTq);
          }
        }
      } else {
        for (int idx = t; idx < kVocabPart; idx += kThreads) {
          const float lq = (!is_batch_p1 && qslot_p1 >= 7 && dl_tree)
                               ? dl_tree[(size_t)(qslot_p1 - 7) * kVocabPart + idx]
                               : mv_read_q(mctx, is_batch_p1, en_p1, qslot_p1, idx);
          if (lq >= qcut) qm = fmaxf(qm, lq);
        }
        qm = block_max(qm, sv);
        if (qm > -INFINITY) {
          for (int idx = t; idx < kVocabPart; idx += kThreads) {
            const float lq = (!is_batch_p1 && qslot_p1 >= 7 && dl_tree)
                                 ? dl_tree[(size_t)(qslot_p1 - 7) * kVocabPart + idx]
                                 : mv_read_q(mctx, is_batch_p1, en_p1, qslot_p1, idx);
            if (lq >= qcut && lq > -INFINITY) qz += expf((lq - qm) * invTq);
          }
        }
      }
      qz = block_sum(qz, sv);
      if (t == 0) {
        const int d = in->tokens[next_row_p1];
        if (d >= vocab0 && d < vocab0 + kVocabPart) {
          const float vq = (!is_batch_p1 && qslot_p1 >= 7 && dl_tree)
                               ? dl_tree[(size_t)(qslot_p1 - 7) * kVocabPart + (d - vocab0)]
                               : mv_read_q(mctx, is_batch_p1, en_p1, qslot_p1, d - vocab0);
          if (vq >= qcut) qdl = vq;
        }
      }
    }
    __syncthreads();
    if (t == 0) {
      float dl = -INFINITY;
      const bool is_batch = is_batch_p1;
      const float eff_relax = is_batch ? relax_b : relax;
      const bool relax_row = !force_exact && !max_row_p1 && eff_relax > 0.f && (greedy || (relax_maxt > 0.f && T <= relax_maxt));
      const bool has_next_draft = has_next_p1;
      if ((relax_row || max_row_p1) && ss && in->spec == kSpecVerify && has_next_draft) {
        const int d = in->tokens[next_row_p1];
        if (d >= vocab0 && d < vocab0 + kVocabPart) dl = logits[(size_t)b * kVocabPart + (d - vocab0)];
      }
      if (use_compact) {
        const float gl_out = do_gumbel ? s_gl : 0.f;
        uint4* c4 = reinterpret_cast<uint4*>(sb + kHdr + (size_t)b * sizeof(RowCandCompact));
        c4[0] = make_uint4(__float_as_uint(m), (uint32_t)mi, __float_as_uint(z), __float_as_uint(gv));
        c4[1] = make_uint4((uint32_t)gi, __float_as_uint(gl_out), __float_as_uint(dl), __float_as_uint(qm));
        c4[2] = make_uint4(__float_as_uint(qz), __float_as_uint(qdl), 0u, 0u);
      } else {
        mine->dl = dl;
        mine->qm = qm, mine->qz = qz, mine->qdl = qdl;
        mine->m = m, mine->mi = mi, mine->z = z;
        mine->gv = gv, mine->gi = gi, mine->gl = do_gumbel ? s_gl : 0.f;
        mine->t = tcut, mine->n = nc;
      }
    }
  } else if (t == 0 && !use_compact) {
    mine->m = -INFINITY, mine->mi = INT_MAX, mine->z = 0.f;
    mine->gv = -INFINITY, mine->gi = INT_MAX, mine->gl = 0.f;
    mine->t = -INFINITY, mine->n = 0;
    mine->dl = -INFINITY;
    mine->qm = -INFINITY, mine->qz = 0.f, mine->qdl = -INFINITY;
  }
  if (PER > 1) __syncthreads();  // wide64: the block's shared memory serves the next row
  }
  const uint32_t post_bytes =
      use_compact ? (uint32_t)(kHdr + (size_t)actual_R * sizeof(RowCandCompact)) : kBytes<RB>;
  comm::post_grid(ch, s, post_bytes);
  comm::wait_all(ch, s);
  if (use_compact) {
    for (int j = 0; j < PER; ++j) {
      const int b = blockIdx.x + j * G;
      if (b < R && t < kRanks) {
        const uint8_t* p = comm::src(ch, s, t) + kHdr + (size_t)b * sizeof(RowCandCompact);
        const uint4 v0 = comm::ld_cv16(p);
        const uint4 v1 = comm::ld_cv16(p + 16);
        const uint4 v2 = comm::ld_cv16(p + 32);
        all[j][t].m = __uint_as_float(v0.x);
        all[j][t].mi = (int32_t)v0.y;
        all[j][t].z = __uint_as_float(v0.z);
        all[j][t].gv = __uint_as_float(v0.w);
        all[j][t].gi = (int32_t)v1.x;
        all[j][t].gl = __uint_as_float(v1.y);
        all[j][t].dl = __uint_as_float(v1.z);
        all[j][t].qm = __uint_as_float(v1.w);
        all[j][t].qz = __uint_as_float(v2.x);
        all[j][t].qdl = __uint_as_float(v2.y);
        all[j][t].t = -INFINITY;
        all[j][t].n = 0;
      }
    }
  } else {
    for (int j = 0; j < PER; ++j) {
      const int b = blockIdx.x + j * G;
      if (b < R)
        for (int k = t; k < kRanks * kChunks; k += kThreads) {
          const int r = k / kChunks, c = k % kChunks;
          reinterpret_cast<uint4*>(&all[j][r])[c] =
              comm::ld_cv16(comm::src(ch, s, r) + kHdr + (size_t)b * sizeof(RowCand) + 16 * c);
        }
    }
  }
  if (t == 0) {
    const uint4 hv = comm::ld_cv16(comm::src(ch, s, 0));
    s_ctl = (uint64_t)hv.x | ((uint64_t)hv.y << 32);
    s_ctl_hi = (uint64_t)hv.z | ((uint64_t)hv.w << 32);
  }
  comm::finish_grid(ch, s);  // starts with a barrier: the copies above are done

  SampleOut& o = outs[in->step % kOutSlots];
  for (int j = 0; j < PER; ++j) {
  const int b = blockIdx.x + j * G;
  ROW_PARAMS
  const RowCand* all_ = all[j];
  if (b < R) {
    // the union of the candidates, sorted (thread k: candidate k)
    int nu = 0;
    float tx = -INFINITY;
    if (cand) {
      int off[kRanks + 1];
      off[0] = 0;
      for (int r = 0; r < kRanks; ++r) off[r + 1] = off[r] + all_[r].n, tx = fmaxf(tx, all_[r].t);
      nu = off[kRanks];
      if (t < nu) {
        int r = 0;
        while (t >= off[r + 1]) ++r;
        const float v = all_[r].v[t - off[r]];
        const int id = all_[r].id[t - off[r]];
        int rk = 0;
        for (int q = 0; q < kRanks; ++q)
          for (int j = 0; j < all_[q].n; ++j) rk += better(all_[q].v[j], all_[q].id[j], v, id);
        uv[rk] = v;
        ui[rk] = id;
      }
      __syncthreads();
    }
    if (t == 0) {
      float M = -INFINITY;
      int Mi = INT_MAX;
      for (int r = 0; r < kRanks; ++r)
        if (better(all_[r].m, all_[r].mi, M, Mi)) M = all_[r].m, Mi = all_[r].mi;
      float Z = 0.f;
      for (int r = 0; r < kRanks; ++r)
        if (all_[r].z > 0.f) Z += all_[r].z * expf((all_[r].m - M) * invT);
      const float logZ = M * invT + logf(Z);
      int tok = Mi;
      float val = M, lp = M * invT - logZ;
      uint32_t fl = 0;
      // W41_KSAMPLE_CERTIFY: prove global top-k/top-p completeness; trigger exact distributed fallback on overflow.
      bool need_exact_trunc = false;
      if (!greedy && (!trunc || nu == 0)) {  // Gumbel-max over the whole vocabulary
        float g = -INFINITY, gl = 0.f;
        int gi = INT_MAX;
        for (int r = 0; r < kRanks; ++r)
          if (better(all_[r].gv, all_[r].gi, g, gi)) g = all_[r].gv, gi = all_[r].gi, gl = all_[r].gl;
        if (gi < INT_MAX) tok = gi, val = g, lp = gl * invT - logZ;
        if (trunc) {
          fl |= kSampApprox;
          if (exact_trunc) need_exact_trunc = true;
        }
      } else if (trunc) {  // temperature -> top-k -> top-p over the union, one uniform from (seed, position)
        int exact = 0;
        while (exact < nu && uv[exact] > tx) ++exact;
        const bool all_in = (tx == -INFINITY);
        int K = nu;
        if (top_k > 0 && top_k < K) K = top_k;
        float lz = logZ;
        if (top_k > 0) {  // renormalised over the top k
          float zz = 0.f;
          for (int i = 0; i < K; ++i) zz += expf((uv[i] - uv[0]) * invT);
          lz = uv[0] * invT + logf(zz);
        }
        int keep = K;
        float cum = 0.f;
        bool reached = false;
        for (int i = 0; i < K; ++i) {
          cum += expf(uv[i] * invT - lz);
          if (cum >= sp.top_p) {
            keep = i + 1;
            reached = true;
            break;
          }
        }
        bool cert_ok = false;
        if (top_k > 0) {
          const int K_tgt = min(top_k, kVocab);
          cert_ok = (exact >= K_tgt) || (all_in && nu >= K_tgt);
        } else {
          cert_ok = reached && (keep <= exact || all_in);
        }
        if (!cert_ok) {
          fl |= kSampApprox;
          if (exact_trunc) need_exact_trunc = true;
        }
        int pick = keep - 1;
        if (gum) {
          // couple: the Gumbel-max winner among the kept tokens uv[0 .. keep): token i wins with probability
          // exp(uv[i] / T) / sum over the kept, which is what the walk below draws. The noise is the untruncated
          // sampler's g(seed, position, id), so a draft row and the row that verifies it see the same noise.
          const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
          float bg = -INFINITY;
          int bid = INT_MAX;
          for (int i = 0; i < keep; ++i) {
            const float g = uv[i] * invT + gumbel_noise(mix64(base + (uint64_t)ui[i] * 0xD1B54A32D192ED03ull));
            if (better(g, ui[i], bg, bid)) bg = g, bid = ui[i], pick = i;
          }
        } else {
          float tot = 0.f;
          for (int i = 0; i < keep; ++i) tot += expf(uv[i] * invT - lz);
          const float target = unit(mix64(mix64(sp.seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos)) * tot;
          float acc = 0.f;
          for (int i = 0; i < keep; ++i) {
            acc += expf(uv[i] * invT - lz);
            if (acc > target) {
              pick = i;
              break;
            }
          }
        }
        tok = ui[pick], val = uv[pick], lp = uv[pick] * invT - logZ;
      }
      const bool is_batch = in->sbatch != 0;
      const bool tree_c = (!is_batch && tree && tree->active && b < 8);
      const int next_row_c = tree_c ? tree->child[b] : (b + 1 < R && (!is_batch || in->sess[b + 1] == in->sess[b]) ? (b + 1) : -1);
      const bool has_next_draft = (next_row_c >= 0);
      const int en_c = is_batch ? min(max(in->sess[b], 0), kMaxSess - 1) : 0;
      int depth_c = b;
      if (tree_c) {
        const int qs = tree->q_slot[b];
        depth_c = (qs >= 7) ? (qs - 6) : qs;
      } else if (is_batch) {
        int r0_c = b;
        while (r0_c > 0 && in->sess[r0_c - 1] == en_c) --r0_c;
        depth_c = b - r0_c;
      }
      const bool max_row_c = is_maximal && ss && has_next_draft && depth_c >= 0 && depth_c < kDrafts &&
                             mv_sess_active(*in, en_c, mctx, max_mode) && depth_c < (int)mctx.q_valid[en_c];
      if (max_row_c) {
        const float invTq = mv_inv_td(mctx, depth_c) * invT;
        float Mq = -INFINITY, Qdl = -INFINITY;
        for (int r = 0; r < kRanks; ++r) Mq = fmaxf(Mq, all_[r].qm), Qdl = fmaxf(Qdl, all_[r].qdl);
        float Zq = 0.f;
        for (int r = 0; r < kRanks; ++r)
          if (all_[r].qz > 0.f) Zq += all_[r].qz * expf((all_[r].qm - Mq) * invTq);
        const float logZq = Mq * invTq + logf(Zq);
        const float q_prob = Qdl > -INFINITY ? expf(Qdl * invTq - logZq) : 0.f;
        float p_prob = 0.f;
        float dl_val = -INFINITY;
        for (int r = 0; r < kRanks; ++r) dl_val = fmaxf(dl_val, all_[r].dl);
        float logZp_eff = logZ;
        int mv_keep = 0;
        const int d = in->tokens[next_row_c];
        if (!trunc || nu == 0) {
          p_prob = dl_val > -INFINITY ? expf(dl_val * invT - logZ) : 0.f;
        } else {
          // Exact post-top_k / post-top_p renormalized target distribution over ui[0..keep-1].
          int K = nu;
          if (top_k > 0 && top_k < K) K = top_k;
          float lz = logZ;
          if (top_k > 0) {
            float zz = 0.f;
            for (int i = 0; i < K; ++i) zz += expf((uv[i] - uv[0]) * invT);
            lz = uv[0] * invT + logf(zz);
          }
          int keep = K;
          float cum = 0.f;
          for (int i = 0; i < K; ++i) {
            cum += expf(uv[i] * invT - lz);
            if (cum >= sp.top_p) { keep = i + 1; break; }
          }
          float tot_k = 0.f;
          for (int i = 0; i < keep; ++i) tot_k += expf((uv[i] - uv[0]) * invT);
          logZp_eff = uv[0] * invT + logf(tot_k);
          mv_keep = keep;
          for (int i = 0; i < keep; ++i) {
            g_mv_ui[b][i] = ui[i];
            g_mv_uv[b][i] = uv[i];
            if (ui[i] == d) p_prob = expf(uv[i] * invT - logZp_eff);
          }
        }
        g_mv_p[b] = p_prob;
        g_mv_q[b] = q_prob;
        g_mv_dl[b] = dl_val;
        g_mv_logZp[b] = logZp_eff;
        g_mv_logZq[b] = logZq;
        g_mv_logZfull[b] = logZ;
        g_mv_keep[b] = mv_keep;
      }
      // W41_KSAMPLE_HANDOFF: unconditionally write g_trunc_need[b] (CUDA Graph replay safe)
      g_trunc_need[b] = need_exact_trunc ? 1 : 0;
      if (need_exact_trunc) {
        g_trunc_M[b] = M;
        g_trunc_logZ[b] = logZ;
        g_trunc_max_row[b] = max_row_c ? 1 : 0;
        g_trunc_d[b] = has_next_draft ? in->tokens[next_row_c] : -1;
        g_trunc_dl[b] = max_row_c ? g_mv_dl[b] : -INFINITY;
      }
      const int tok0 = tok;  // fq: the row's own token, for DSGB10_FQ_RELAX_RUN
      const float val0 = val, lp0 = lp;
      bool rx = false;
      // c1fast + Wave 7A-2 (DSGB10_RELAX / DSGB10_RELAX_BATCH, lossy): row b + 1's draft becomes row b's
      // token when within the relax floor and passing the per-slot NOREP trigram + bigram-32 guard
      const float eff_relax = is_batch ? relax_b : relax;
      const float eff_lpmin = is_batch ? lpmin_b : lpmin;
      const bool relax_row = !need_exact_trunc && !force_exact && !max_row_c && !tree_c && eff_relax > 0.f && (greedy || (relax_maxt > 0.f && T <= relax_maxt));
      if (relax_row && has_next_draft && (!greedy || tok == Mi)) {
        float D = -INFINITY;
        for (int r = 0; r < kRanks; ++r) D = fmaxf(D, all_[r].dl);
        const bool pass_floor = (greedy || !(relax_tgap > 0.f)) ? (D * invT - logZ >= eff_lpmin) : (M - D <= relax_tgap);
        // fq (DSGB10_FQ_RELAX_DELTA=d): and the draft's probability at most d below the top token's (TensorRT-LLM's
        // relaxed acceptance): strict where the model is sure, loose where it is not
        const bool pass_delta = !(relax_delta > 0.f) || (expf(M * invT - logZ) - expf(D * invT - logZ) <= relax_delta);
        float gap_cap = eff_relax;
        if (rx_loose > 0 && !is_batch) {
          const int u = min(max(in->slot[b], 0), kMaxUnits - 1);
          if (g_rep_init[u] && in->pos[b] - g_rep_start[u] < rx_loose) gap_cap = INFINITY;
        }
        if (D > -INFINITY && M - D <= gap_cap && pass_floor && pass_delta) {
          const int d = in->tokens[b + 1];
          // Never relax-accept or override control/special tokens (BOS/EOS, <think>, </think>, ｜DSML｜, etc.),
          // and never relax once a session enters a DSML tool-call block (128825 = ｜DSML｜).
          const bool special_tok = (d <= 1 || d >= 128799 || tok <= 1 || tok >= 128799);
          bool in_dsml = false;
          bool in_think = false;
          if (!special_tok && d != tok && dsml_state && (dsml_guard || think_guard)) {
            const int my_sess = in->sess[b];
            int r0 = is_batch ? b : 0;
            if (is_batch) {
              while (r0 > 0 && in->sess[r0 - 1] == my_sess) --r0;
            }
            const int u0 = min(max(in->slot[r0], 0), kMaxUnits - 1);
            if (dsml_guard) {
              const int dp = dsml_state[u0];
              if (dp >= 0 && dp == in->pos[r0] && dsml_state[kMaxUnits + u0] == in->tokens[r0]) {
                in_dsml = true;
              } else {
                for (int j = r0; j <= b; ++j) {
                  if (in->tokens[j] == 128825) { in_dsml = true; break; }
                }
              }
            }
            if (!in_dsml && think_guard) {
              const int tp = dsml_state[2 * kMaxUnits + u0];
              bool th = (tp >= 0 && tp == in->pos[r0] && dsml_state[3 * kMaxUnits + u0] == in->tokens[r0]);
              for (int j = r0; j <= b; ++j) {
                const int tj = in->tokens[j];
                if (tj == 128821) th = true;
                else if (tj == 128822 || tj == 1) th = false;
              }
              in_think = th;
            }
          }
          const bool think_ok = !in_think || (think_gap > 0.f && (M - D <= think_gap) && (D * invT - logZ >= think_lpmin));
          if (d != tok && !special_tok && !in_dsml && think_ok) {
            bool rep = false;
            if (norep > 0) {
              const int u = min(max(in->slot[b], 0), kMaxUnits - 1);
              const int my_sess = in->sess[b];
              const int prev = in->tokens[b];
              const int p_cur = in->pos[b];
              int r0 = 0;
              if (is_batch) {
                r0 = b;
                while (r0 > 0 && in->sess[r0 - 1] == my_sess) --r0;
              }
              const int p_sess0 = in->pos[r0];
              const int rep_end = g_rep_init[u] ? g_rep_end[u] : -1;
              const int rep_start = g_rep_start[u];
              const bool hist_ok = rep_keep ? (rep_end >= 0 && p_sess0 <= rep_end && p_sess0 >= rep_start &&
                                               g_rep_pos[u][p_sess0 & (kRepRing - 1)] == p_sess0 &&
                                               g_rep_tok[u][p_sess0 & (kRepRing - 1)] == in->tokens[r0])
                                            : (p_sess0 == rep_end && g_rep_tok[u][p_sess0 & (kRepRing - 1)] == in->tokens[r0]);
              const int hist_end = rep_keep ? min(rep_end, p_sess0) : rep_end;  // fq: not the discarded tail
              int prev2 = -1;
              if (b > r0) {
                prev2 = in->tokens[b - 1];
              } else if (hist_ok && p_cur - 1 >= rep_start) {
                const int i1 = (p_cur - 1) & (kRepRing - 1);
                if (g_rep_pos[u][i1] == p_cur - 1) prev2 = g_rep_tok[u][i1];
              }
              if (d == prev && prev == prev2) rep = true;
              if (!rep && hist_ok) {
                const int win = min(norep, kRepRing - 2);
                const int lo = max(rep_start + 2, p_cur - win);
                const int lo_bi = max(rep_start + 1, p_cur - 32);
                for (int p = lo; p <= hist_end; ++p) {
                  const int i0 = p & (kRepRing - 1);
                  if (g_rep_pos[u][i0] == p && g_rep_tok[u][i0] == d) {
                    const int i1 = (p - 1) & (kRepRing - 1);
                    if (g_rep_pos[u][i1] == p - 1 && g_rep_tok[u][i1] == prev) {
                      if (p >= lo_bi) { rep = true; break; }
                      const int i2 = (p - 2) & (kRepRing - 1);
                      if (prev2 >= 0 && g_rep_pos[u][i2] == p - 2 && g_rep_tok[u][i2] == prev2) { rep = true; break; }
                    }
                  }
                }
              }
              if (!rep) {
                for (int j = r0; j < b; ++j) {
                  if (in->tokens[j] == prev && in->tokens[j + 1] == d) { rep = true; break; }
                }
              }
              // fq (DSGB10_FQ_RELAX_COPY=g): the draft and the g - 1 drafts after it, as the history already has them
              const int nfol = min(rx_g, R - 1 - b);  // tokens[b + 1 .. b + nfol]
              if (!rep && rx_g > 1 && hist_ok && nfol >= 3) {
                const int win = min(norep, kRepRing - 2);
                const int lo = max(rep_start, p_cur - win);
                for (int p = lo; p + nfol - 1 <= hist_end && !rep; ++p) {
                  int q = 0;
                  for (; q < nfol; ++q) {
                    const int i0 = (p + q) & (kRepRing - 1);
                    if (g_rep_pos[u][i0] != p + q || g_rep_tok[u][i0] != in->tokens[b + 1 + q]) break;
                  }
                  if (q == nfol) rep = true;
                }
              }
            }
            if (!rep) tok = d, val = D, lp = D * invT - logZ, rx = true;
          }
        }
      }
      o.row[b] = SampleRow{tok, lp, val, fl};
      fb[b] = tok;
      if (rx_k > 0) g_rx_flag[b] = rx, g_rx_tok[b] = tok0, g_rx_lp[b] = lp0, g_rx_val[b] = val0;
      for (int i = 0; i < n_top; ++i) {
        o.top_id[b][i] = i < nu ? ui[i] : -1;
        o.top_lp[b][i] = i < nu ? uv[i] * invT - logZ : -INFINITY;
      }
    }
  }
  if (PER > 1) __syncthreads();
  }
#undef ROW_PARAMS
  // the last block to finish publishes the step
  __threadfence_system();
  __syncthreads();
  // RACELOCK: never fire pdl_launch_dependents() before atomicAdd(counter) & *counter=0
  if (t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
    *counter = 0;
    __threadfence_system();
    o.ctl = s_ctl;
    o.ctl_hi = s_ctl_hi;
    int nt = 0;  // the most of any session's
    for (int i = 0; i < min(in->nsess, kMaxSess); ++i) nt = max(nt, min(max(in->samp[i].n_top, 0), kTopLogprobs));
    o.n_top = nt;
    // W41_KSAMPLE_DEFER: all 4 ranks agree deterministically on g_trunc_need[0..R-1]
    bool any_trunc_ov = false;
    if (exact_trunc) {
      for (int i = 0; i < R; ++i) {
        if (g_trunc_need[i]) { any_trunc_ov = true; break; }
      }
    }
    g_trunc_any = any_trunc_ov ? 1 : 0;
    if (any_trunc_ov) {
      __threadfence();
      if (mv2_fast) pdl_launch_dependents();
      return;
    }
    const int spec = ss ? in->spec : kSpecOff;
    if (spec == kSpecOff) {
      if (dsml_state) {
        const volatile int32_t* vfb0 = fb;
        for (int r = 0; r < R; ++r) {
          const int u = min(max(in->slot[r], 0), kMaxUnits - 1);
          const int p0 = in->pos[r];
          const int t_out = vfb0[r];
          const bool was = (dsml_state[u] >= 0 && dsml_state[u] == p0 && dsml_state[kMaxUnits + u] == in->tokens[r]);
          const bool saw = (in->tokens[r] == 128825 || t_out == 128825);
          if ((was || saw) && t_out != 1) {
            dsml_state[u] = p0 + 1;
            dsml_state[kMaxUnits + u] = t_out;
          } else if (was || t_out == 1) {
            dsml_state[u] = -1;
          }
          bool th = (dsml_state[2 * kMaxUnits + u] >= 0 && dsml_state[2 * kMaxUnits + u] == p0 &&
                     dsml_state[3 * kMaxUnits + u] == in->tokens[r]);
          if (in->tokens[r] == 128821) th = true;
          else if (in->tokens[r] == 128822 || in->tokens[r] == 1) th = false;
          if (t_out == 128821) th = true;
          else if (t_out == 128822 || t_out == 1) th = false;
          if (th) {
            dsml_state[2 * kMaxUnits + u] = p0 + 1;
            dsml_state[3 * kMaxUnits + u] = t_out;
          } else {
            dsml_state[2 * kMaxUnits + u] = -1;
          }
        }
      }
      o.rows = R;
      o.pos0 = in->pos[0];  // WAVE37_0_SAMPLE_POS0_SYNC: never leave stale pos0 in SampleOut ring
      __threadfence_system();
      st_release_sys_u32(&o.seq, in->step + 1);
      if (mv2_fast) pdl_launch_dependents();
      return;
    }
    const volatile int32_t* vfb = fb;
    if (in->sbatch) {
      // A batch spec step (docs/batching.md, B3): the verdict per entry over its own rows, each by exactly the
      // one-session rule below (spec_batch.h; no row reads another entry's). Entry k's rows are consecutive,
      // sess[r] = k; the step is published after the entries' draft passes (spec.cu, k_spec_publish_batch).
      SpecVerdict* const v = sm.verdict;
      spec_batch_verdicts(*in, vfb, spec == kSpecVerify, v);
      for (int k = 0; k < kMaxSess; ++k) {
        o.sess_row0[k] = v[k].row0, o.sess_step_rows[k] = v[k].step_rows, o.sess_rows[k] = v[k].rows;
        o.sess_pos0[k] = v[k].pos0;
        o.next_srows[k] = 0, o.next_spos0[k] = 0;
        if (!v[k].step_rows) continue;
        ss[k].count = v[k].rows;
        ss[k].pos0 = v[k].pos0;
        ss[k].bonus = in->force >= 0 ? in->force : v[k].bonus;
        if (mv_sess_active(*in, k, mctx, max_mode)) continue;  // Phase 2 finalizes verdict, norep & dsml_state
        if (norep > 0) {
          const int u = min(max(in->sess_slot[k], 0), kMaxUnits - 1);
          const int p0 = v[k].pos0;
          const int r0 = v[k].row0;
          const int nk = v[k].rows - 1;
          const bool kept = rep_keep && g_rep_init[u] && p0 <= g_rep_end[u] && p0 >= g_rep_start[u] &&
                            g_rep_pos[u][p0 & (kRepRing - 1)] == p0 && g_rep_tok[u][p0 & (kRepRing - 1)] == in->tokens[r0];
          if (!kept && (!g_rep_init[u] || p0 != g_rep_end[u] || g_rep_tok[u][p0 & (kRepRing - 1)] != in->tokens[r0])) {
            g_rep_start[u] = p0;
            g_rep_tok[u][p0 & (kRepRing - 1)] = in->tokens[r0];
            g_rep_pos[u][p0 & (kRepRing - 1)] = p0;
            g_rep_init[u] = 1;
          }
          for (int j = 0; j <= nk; ++j) {
            const int pj = p0 + 1 + j;
            g_rep_tok[u][pj & (kRepRing - 1)] = vfb[r0 + j];
            g_rep_pos[u][pj & (kRepRing - 1)] = pj;
          }
          g_rep_end[u] = p0 + nk + 1;
        }
        if (dsml_state) {
          const int u = min(max(in->sess_slot[k], 0), kMaxUnits - 1);
          const int p0 = v[k].pos0;
          const int r0 = v[k].row0;
          const int nk = v[k].rows - 1;
          const bool was = (dsml_state[u] >= 0 && dsml_state[u] == p0 && dsml_state[kMaxUnits + u] == in->tokens[r0]);
          bool saw_dsml = false, saw_eos = false;
          for (int j = 0; j <= nk; ++j) {
            if (in->tokens[r0 + j] == 128825 || vfb[r0 + j] == 128825) saw_dsml = true;
            if (vfb[r0 + j] == 1) saw_eos = true;
          }
          if ((was || saw_dsml) && !saw_eos) {
            dsml_state[u] = p0 + nk + 1;
            dsml_state[kMaxUnits + u] = vfb[r0 + nk];
          } else if (was || saw_eos) {
            dsml_state[u] = -1;
          }
          bool th = (dsml_state[2 * kMaxUnits + u] >= 0 && dsml_state[2 * kMaxUnits + u] == p0 &&
                     dsml_state[3 * kMaxUnits + u] == in->tokens[r0]);
          for (int j = 0; j <= nk; ++j) {
            const int tin = in->tokens[r0 + j], tout = vfb[r0 + j];
            if (tin == 128821) th = true;
            else if (tin == 128822 || tin == 1) th = false;
            if (tout == 128821) th = true;
            else if (tout == 128822 || tout == 1) th = false;
          }
          if (th) {
            dsml_state[2 * kMaxUnits + u] = p0 + nk + 1;
            dsml_state[3 * kMaxUnits + u] = vfb[r0 + nk];
          } else {
            dsml_state[2 * kMaxUnits + u] = -1;
          }
        }
      }
      o.rows = R;
      o.pos0 = in->pos[0];
      o.step_rows = R;
      __threadfence();
      if (mv2_fast) pdl_launch_dependents();
      return;
    }
    // A spec step's final rows: a verify step's up to the first draft that is not the sample of the row
    // before it (row[] then holds exactly the tokens it emits), and the token after them. Published
    // after the draft pass (spec.cu).
    int n = R - 1;
    int path[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const bool greedy_tree =
        (spec == kSpecVerify && tree != nullptr && tree->active != 0 && !(in->samp[0].temperature > 0.f));
    if (greedy_tree) {
      // Wave 36B-5 + W38-5 (DSGB10_TREE_GREEDY=1 / DSGB10_YTREE=1): 100% 0-ULP exact greedy Y-Tree verification.
      // Supports arbitrary fork depth fork_d = tree->parent[r1] in [0..k0-1] and L_fork = k1 in [1..3].
      const int k0 = tree->k0, k1 = tree->k1, n_br = tree->n_branches;
      const int r1 = tree->br_row[1], r2 = tree->br_row[2];
      int win_branch = -1, win_tau = 0;
      for (int k = 0; k < 8; ++k) path[k] = 0;
      int a = 0;
      while (a < k0 && a + 1 < R && vfb[a] == in->tokens[a + 1]) {
        ++a;
        path[a] = a;
      }
      if (a > 0) win_branch = 0, win_tau = a;
      const int fork_d = (n_br >= 2 && r1 >= 1 && r1 < R) ? tree->parent[r1] : -1;
      if (fork_d >= 0 && a == fork_d && vfb[a] == tree->br_tok[1]) {
        win_branch = 1;
        win_tau = fork_d + 1;
        path[win_tau] = r1;
        for (int fj = 1; fj < k1 && r1 + fj < R; ++fj) {
          if (vfb[r1 + fj - 1] != in->tokens[r1 + fj]) break;
          ++win_tau;
          path[win_tau] = r1 + fj;
        }
      } else if (n_br >= 3 && r2 >= 1 && r2 < R && a == tree->parent[r2] && vfb[a] == tree->br_tok[2]) {
        win_branch = 2;
        win_tau = a + 1;
        path[win_tau] = r2;
      }
      const int n_top_g = min(max(in->samp[0].n_top, 0), kTopLogprobs);
      for (int k = 1; k <= win_tau; ++k) {
        const int sr = path[k];
        if (sr != k) {
          fb[k] = vfb[sr];
          o.row[k] = o.row[sr];
          for (int i = 0; i < n_top_g; ++i) {
            o.top_id[k][i] = o.top_id[sr][i];
            o.top_lp[k][i] = o.top_lp[sr][i];
          }
        }
      }
      tree->win_branch = win_branch;
      tree->win_tau = win_tau;
      for (int k = 0; k < 8; ++k) tree->win_path[k] = path[k];
      n = win_tau;
    } else if (spec == kSpecVerify) {
      n = 0;
      while (n < R - 1 && vfb[n] == in->tokens[n + 1]) ++n;
      if (rx_k > 0) {  // fq (DSGB10_FQ_RELAX_RUN): relaxed rows with fewer than rx_k accepted drafts after them end the step
        const volatile int32_t* vflag = g_rx_flag;
        for (int r = n - 1; r >= 0; --r) {
          if (!vflag[r]) continue;
          if (n - 1 - r >= rx_k) break;  // the rows before it have more after them
          const volatile int32_t* vtok = g_rx_tok;
          const volatile float* vlp = g_rx_lp;
          const volatile float* vval = g_rx_val;
          const int t0 = vtok[r];
          fb[r] = t0;
          const uint32_t fl0 = *reinterpret_cast<const volatile uint32_t*>(&o.row[r].flags);
          o.row[r] = SampleRow{t0, vlp[r], vval[r], fl0};
          n = r;
        }
      }
    }
    const bool defer_solo_mv = mv_sess_active(*in, 0, mctx, max_mode);
    if (!defer_solo_mv && norep > 0) {
      const int u = min(max(in->slot[0], 0), kMaxUnits - 1);
      const int p0 = in->pos[0];
      const bool kept = rep_keep && g_rep_init[u] && p0 <= g_rep_end[u] && p0 >= g_rep_start[u] &&
                        g_rep_pos[u][p0 & (kRepRing - 1)] == p0 && g_rep_tok[u][p0 & (kRepRing - 1)] == in->tokens[0];
      if (!kept && (!g_rep_init[u] || p0 != g_rep_end[u] || g_rep_tok[u][p0 & (kRepRing - 1)] != in->tokens[0])) {
        g_rep_start[u] = p0;
        g_rep_tok[u][p0 & (kRepRing - 1)] = in->tokens[0];
        g_rep_pos[u][p0 & (kRepRing - 1)] = p0;
        g_rep_init[u] = 1;
      }
      for (int j = 0; j <= n; ++j) {
        const int pj = p0 + 1 + j;
        g_rep_tok[u][pj & (kRepRing - 1)] = vfb[j];
        g_rep_pos[u][pj & (kRepRing - 1)] = pj;
      }
      g_rep_end[u] = p0 + n + 1;
    }
    if (!defer_solo_mv && dsml_state) {
      const int u = min(max(in->slot[0], 0), kMaxUnits - 1);
      const int p0 = in->pos[0];
      const bool was = (dsml_state[u] >= 0 && dsml_state[u] == p0 && dsml_state[kMaxUnits + u] == in->tokens[0]);
      bool saw_dsml = false, saw_eos = false;
      for (int j = 0; j <= n; ++j) {
        const int tin = greedy_tree ? in->tokens[path[j]] : in->tokens[j];
        if (tin == 128825 || vfb[j] == 128825) saw_dsml = true;
        if (vfb[j] == 1) saw_eos = true;
      }
      if ((was || saw_dsml) && !saw_eos) {
        dsml_state[u] = p0 + n + 1;
        dsml_state[kMaxUnits + u] = vfb[n];
      } else if (was || saw_eos) {
        dsml_state[u] = -1;
      }
      bool th = (dsml_state[2 * kMaxUnits + u] >= 0 && dsml_state[2 * kMaxUnits + u] == p0 &&
                 dsml_state[3 * kMaxUnits + u] == in->tokens[0]);
      for (int j = 0; j <= n; ++j) {
        const int tin = greedy_tree ? in->tokens[path[j]] : in->tokens[j], tout = vfb[j];
        if (tin == 128821) th = true;
        else if (tin == 128822 || tin == 1) th = false;
        if (tout == 128821) th = true;
        else if (tout == 128822 || tout == 1) th = false;
      }
      if (th) {
        dsml_state[2 * kMaxUnits + u] = p0 + n + 1;
        dsml_state[3 * kMaxUnits + u] = vfb[n];
      } else {
        dsml_state[2 * kMaxUnits + u] = -1;
      }
    }
    o.pos0 = in->pos[0];
    o.step_rows = R;
    ss->pos0 = in->pos[0];
    if (!defer_solo_mv) {
      o.rows = n + 1;
      ss->count = n + 1;
      ss->bonus = in->force >= 0 ? in->force : vfb[n];
    }
    __threadfence();
    if (mv2_fast) pdl_launch_dependents();  // RACELOCK: release dependents after last-CTA writes
  }
}

}  // namespace

__global__ void k_stamp_nohead(const StepIn* in, SampleOut* outs) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  SampleOut& o = outs[in->step % kOutSlots];
  o.rows = in->rows;
  o.pos0 = in->pos[0];
  o.ctl = 0;
  o.ctl_hi = 0;
  o.n_top = 0;
  __threadfence_system();
  st_release_sys_u32(&o.seq, in->step + 1);
}

HeadPrepCtx g_head_prep_ctx{};
int g_head_part_ctas = 0;

bool tree_verify_enabled() {
  static const bool v = [] {
    const char* e = getenv("DSGB10_TREE_VERIFY");
    const char* y = getenv("DSGB10_YTREE");
    return (e && atoi(e) > 0) || (y && atoi(y) > 0);
  }();
  return v;
}

TreeRuntime& tree_rt() {
  static TreeRuntime rt{};
  return rt;
}

bool head_fused_red_enabled() {
  static const bool v = [] {
    const char* e = getenv("DSGB10_HEAD_FUSED_RED");
    const bool on = e && atoi(e) != 0;
    if (on)
      fprintf(stderr, "sample: DSGB10_HEAD_FUSED_RED=1 (in-register 32B HeadCtaPart LM-head reduction, 0 extra VRAM, 0-ULP)\n");
    return on;
  }();
  return v;
}

__global__ void __launch_bounds__(128)
k_prep_head_row_info(const StepIn* in, MaximalDraftCtx mctx, int max_mode, bool has_ss, bool mv2_fast, int vocab0,
                     int R_cap, dsk::HeadRowInfo* out, const attn::TreeDevMeta* tree = nullptr) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < R_cap) {
    const int R = in->rows;
    if (b >= R) {
      out[b] = dsk::HeadRowInfo{0ull, 1.f, -1, 0u, 0u, 0u, 0u};
    } else {
      const bool is_batch = in->sbatch != 0;
      const bool tree_on = (!is_batch && tree && tree->active && b < 8);
      const int sess_b = min(max(in->sess[b], 0), kMaxSess - 1);
      const StepSamp sp = in->samp[sess_b];
      const int en = is_batch ? sess_b : 0;
      const float T = sp.temperature;
      const bool greedy = !(T > 0.f);
      const float invT = greedy ? 1.f : 1.f / T;
      const int top_k = sp.top_k > 0 ? (sp.top_k & (kSampMaximal - 1)) : 0;
      const bool is_maximal = !greedy && sp.top_k > 0 && (sp.top_k & kSampMaximal) != 0;
      const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);
      const int n_top = min(max(sp.n_top, 0), kTopLogprobs);
      const bool cand = trunc || n_top > 0;
      const int next_r = tree_on ? tree->child[b] : ((b + 1 < R && (!is_batch || in->sess[b + 1] == in->sess[b])) ? (b + 1) : -1);
      const bool has_next = (next_r >= 0);
      int depth = b;
      if (tree_on) {
        const int qs = tree->q_slot[b];
        depth = (qs >= 7) ? (qs - 6) : qs;
      } else if (is_batch) {
        int r0 = b;
        while (r0 > 0 && in->sess[r0 - 1] == en) --r0;
        depth = b - r0;
      }
      const bool max_row = is_maximal && has_ss && has_next && depth >= 0 && depth < kDrafts &&
                           mv_sess_active(*in, en, mctx, max_mode) && depth < (int)mctx.q_valid[en];
      const bool do_gumbel = !greedy && !(mv2_fast && max_row);
      const bool write_full_logits = cand || max_row || (tree_on && !greedy && b == 0);
      int draft_col = -1;
      if (has_ss && in->spec == kSpecVerify && has_next) {
        const int d = in->tokens[next_r];
        if (d >= vocab0 && d < vocab0 + kVocabPart) draft_col = d - vocab0;
      }
      const uint64_t gbase =
          do_gumbel ? (mix64(sp.seed) ^ ((uint64_t)(uint32_t)in->pos[b] * 0x9E3779B97F4A7C15ull)) : 0ull;
      uint32_t fl = dsk::kHeadRowActive;
      if (do_gumbel) fl |= dsk::kHeadRowGumbel;
      if (write_full_logits) fl |= dsk::kHeadRowWriteLogits;
      out[b] = dsk::HeadRowInfo{gbase, invT, draft_col, fl, 0u, 0u, 0u};
    }
  }
  pdl_launch_dependents();
}

void prep_head_row_info(const StepIn* in, const MaximalDraftCtx* mctx_in, int max_mode, bool has_ss, int vocab0,
                        int R_cap, void* info_out, cudaStream_t s) {
  static const bool mv2_fast = [] {
    const char* e = getenv("DSGB10_MV2_FAST");
    return !e || atoi(e) != 0;
  }();
  const MaximalDraftCtx mctx = mctx_in ? *mctx_in : MaximalDraftCtx{};
  const int eff_mode = (has_ss && mctx.q_valid) ? max_mode : 0;
  const int grid = (R_cap + 127) / 128;
  const attn::TreeDevMeta* tcur =
      (tree_verify_enabled() && has_ss && tree_rt().cap_active && R_cap <= kLowRows)
          ? static_cast<const attn::TreeDevMeta*>(tree_rt().cur)
          : nullptr;
  attn::launch(k_prep_head_row_info, dim3(grid), dim3(128), 0, s, true, in, mctx, eff_mode, has_ss, mv2_fast, vocab0,
               R_cap, reinterpret_cast<dsk::HeadRowInfo*>(info_out), tcur);
}

void stamp_nohead(const StepIn* in, SampleOut* outs, cudaStream_t s) {
  k_stamp_nohead<<<1, 1, 0, s>>>(in, outs);
  CUDA_CHECK(cudaGetLastError());
}

void sample(const comm::DevChannel& ch, const float* logits, int vocab0, const StepIn* in, const uint64_t* ctl,
            SampleOut* outs, int32_t* fb, uint32_t* counter, cudaStream_t s, SpecState* ss, int max_rows,
            int32_t* dsml_state, const MaximalDraftCtx* mctx_in) {
  sample_fused(ch, logits, vocab0, in, ctl, outs, fb, counter, s, ss, max_rows, dsml_state, mctx_in, nullptr, 0);
}

void sample_fused(const comm::DevChannel& ch, const float* logits, int vocab0, const StepIn* in, const uint64_t* ctl,
                  SampleOut* outs, int32_t* fb, uint32_t* counter, cudaStream_t s, SpecState* ss, int max_rows,
                  int32_t* dsml_state, const MaximalDraftCtx* mctx_in, const void* head_parts, int head_part_ctas) {
  static const bool dsml_exact = [] {
    const char* e = getenv("DSGB10_DSML_EXACT");
    return !e || atoi(e) != 0;
  }();
  static const int think_exact_mask = [] {
    const char* e = getenv("DSGB10_THINK_EXACT");
    int v = e ? atoi(e) : 1;
    if (v) fprintf(stderr, "sample: DSGB10_THINK_EXACT=%d (exact/tight sampling inside <think>...</think>)\n", v);
    return v;
  }();
  static const float think_lpmin = [] {
    const char* e = getenv("DSGB10_THINK_RELAX_P");
    return (e && atof(e) > 0.) ? (float)log(atof(e)) : 1.f;
  }();
  static const float think_gap = [] {
    const char* e = getenv("DSGB10_THINK_RELAX_GAP");
    if (e && atof(e) > 0.) return (float)atof(e);
    return think_lpmin <= 0.f ? 0.5f : 0.f;
  }();
  const bool think_guard = (think_exact_mask & 1) != 0;
  int32_t* dstate = (dsml_exact || think_exact_mask != 0) ? dsml_state : nullptr;
  // c1fast: DSGB10_RELAX=G (logit gap) and/or DSGB10_RELAX_P=P (the draft's probability floor); either on turns the
  // relaxed accept on, both must hold when both are set
  static const float lpmin = [] {
    const char* e = getenv("DSGB10_RELAX_P");
    return e && atof(e) > 0. ? (float)log(atof(e)) : -INFINITY;
  }();
  static const float relax_maxt = [] {
    const char* e = getenv("DSGB10_RELAX_MAXT");
    return e && atof(e) > 0. ? (float)atof(e) : 0.f;
  }();
  static const float relax_tgap = [] {
    const char* e = getenv("DSGB10_RELAX_TGAP");
    return e && atof(e) > 0. ? (float)atof(e) : 0.f;
  }();
  static const int norep = [] {
    const char* e = getenv("DSGB10_RELAX_NOREP");
    const int v = e && atoi(e) > 0 ? (atoi(e) < (1 << 30) ? atoi(e) : (1 << 30) - 1) : 0;
    const char* k = getenv("DSGB10_FQ_REP_KEEP");  // fq: bit 30, k_sample's rep_keep
    return v > 0 && k && atoi(k) ? v | (1 << 30) : v;
  }();
  static const float relax = [] {
    const char* e = getenv("DSGB10_RELAX");
    float v = e ? (float)atof(e) : 0.f;
    if (!(v > 0.f) && lpmin > -INFINITY) v = INFINITY;
    if (v > 0.f) fprintf(stderr, "sample: DSGB10_RELAX=%g DSGB10_RELAX_P lp>=%g maxT=%g tgap=%g norep=%d: one-session drafts accepted near the max (lossy)\n", v, lpmin, relax_maxt, relax_tgap, norep & ((1 << 30) - 1));
    return v;
  }();
  static const float lpmin_b = [] {
    const char* e = getenv("DSGB10_RELAX_BATCH_P");
    return e && atof(e) > 0. ? (float)log(atof(e)) : lpmin;
  }();
  static const float relax_delta = getenv("DSGB10_FQ_RELAX_DELTA") ? (float)atof(getenv("DSGB10_FQ_RELAX_DELTA")) : 0.f;
  static const int relax_run = [] {
    const char* ek = getenv("DSGB10_FQ_RELAX_RUN");
    const char* eg = getenv("DSGB10_FQ_RELAX_COPY");
    auto clip = [](const char* e) { const int v = e ? atoi(e) : 0; return v < 0 ? 0 : v > 255 ? 255 : v; };
    const int k = clip(ek), g = clip(eg);
    const char* el = getenv("DSGB10_FQ_RELAX_LOOSE_N");
    const int l = el ? (atoi(el) < 0 ? 0 : atoi(el) > 32767 ? 32767 : atoi(el)) : 0;
    if (k || g || l) fprintf(stderr, "sample: DSGB10_FQ_RELAX_RUN=%d DSGB10_FQ_RELAX_COPY=%d DSGB10_FQ_RELAX_LOOSE_N=%d\n", k, g, l);
    return k | g << 8 | l << 16;
  }();
  static const float relax_b = [] {
    const char* e = getenv("DSGB10_RELAX_BATCH");
    if (!e || atoi(e) <= 0) return 0.f;
    const char* eg = getenv("DSGB10_RELAX_BATCH_GAP");
    float v = (eg && atof(eg) > 0.) ? (float)atof(eg) : relax;
    if (!(v > 0.f) && lpmin_b > -INFINITY) v = INFINITY;
    if (v > 0.f) fprintf(stderr, "sample: DSGB10_RELAX_BATCH=1 gap=%g lp>=%g maxT=%g tgap=%g norep=%d: batch drafts accepted near the max (lossy, per-slot norep)\n", v, lpmin_b, relax_maxt, relax_tgap, norep & ((1 << 30) - 1));
    return v;
  }();
  static const bool mv2_fast = [] {
    const char* e = getenv("DSGB10_MV2_FAST");
    const bool v = !e || atoi(e) != 0;
    if (e) fprintf(stderr, "sample: DSGB10_MV2_FAST=%d (zero-stack phase2 + matched carveout + PDL + vec q)\n", v ? 1 : 0);
    return v;
  }();
  static const bool mv2_sc = [] {
    const char* e = getenv("DSGB10_MV2_SC");
    const bool v = !e || atoi(e) != 0;
    if (v) fprintf(stderr, "sample: DSGB10_MV2_SC=1 (skip Phase-2 RoCE collective when all drafted tokens accepted, TVD=0.00000)\n");
    return v;
  }();
  static const float draft_qtrunc = [] {
    const char* e = getenv("DSGB10_DRAFT_QTRUNC");
    const float d = (e && *e) ? (float)atof(e) : 0.f;
    if (d > 0.f) fprintf(stderr, "sample: DSGB10_DRAFT_QTRUNC=%.3f (exact global M_q tail truncation on solo MV=2, TVD=0.00000)\n", d);
    return (d > 0.f) ? d : 0.f;
  }();
  static const bool sample_bucket = [] {
    const char* e = getenv("DSGB10_SAMPLE_BUCKET");
    return !e || atoi(e) != 0;
  }();
  static const bool sample_compact = [] {
    const char* e = getenv("DSGB10_SAMPLE_COMPACT");
    const bool v = !e || atoi(e) != 0;
    if (e) fprintf(stderr, "sample: DSGB10_SAMPLE_COMPACT=%d (48 B RowCandCompact + kHdr(16) + actual_R*48 wire when !trunc && !n_top)\n", v ? 1 : 0);
    return v;
  }();
  static const bool mv2_attempt_key = [] {
    const char* e = getenv("DSGB10_MV2_ATTEMPT_KEY");
    const bool v = !e || atoi(e) != 0;
    if (e) fprintf(stderr, "sample: DSGB10_MV2_ATTEMPT_KEY=%d (monotonic per-step attempt key in unseeded MV RNG)\n", v ? 1 : 0);
    return v;
  }();
  if (mv2_fast) {
    // R3-MV2-FAST: match SMEM/L1 carveout between k_sample<RB> and k_sample_maximal_phase2<RB, true>
    // so SM121a does NOT drain/reconfigure L1/SMEM across the two consecutive kernels (64 KB on kMaxRows).
    static bool carve_set = false;
    if (!carve_set) {
      auto set_carve = [&]<int RB>() {
        constexpr int carve = RB > 256 ? 65 : 32;
        CUDA_CHECK(cudaFuncSetAttribute(k_sample<RB>, cudaFuncAttributePreferredSharedMemoryCarveout, carve));
        CUDA_CHECK(cudaFuncSetAttribute(k_sample_maximal_phase2<RB, true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, carve));
      };
      set_carve.operator()<kLowRows>();
      set_carve.operator()<kDecodeRows>();
      set_carve.operator()<32>();
      set_carve.operator()<64>();
      set_carve.operator()<96>();
      set_carve.operator()<128>();
      set_carve.operator()<256>();
      set_carve.operator()<kMaxRows>();
      carve_set = true;
    }
  }
  const int max_mode = (ss && mctx_in && mctx_in->q_valid) ? maximal_verify_mode() : 0;
  const MaximalDraftCtx mctx = mctx_in ? *mctx_in : MaximalDraftCtx{};
  attn::TreeDevMeta* tcur =
      (tree_verify_enabled() && ss && max_rows <= kLowRows) ? static_cast<attn::TreeDevMeta*>(tree_rt().cur) : nullptr;
  const float* dl_tree = tcur ? tree_rt().dl_tree : nullptr;
  static const bool exact_trunc_on = [] {
    const char* e = getenv("DSGB10_EXACT_TRUNC");
    const bool v = !e || atoi(e) != 0;
    fprintf(stderr, "sample: DSGB10_EXACT_TRUNC=%d (Wave 41 100%% exact complete top-k/top-p + MV2 fallback, 0-ULP fast path)\n", v ? 1 : 0);
    return v;
  }();
  auto run = [&]<int RB>() {
    if (kBytes<RB> > ch.cap) die("sample: %u bytes exceed the channel's %u", kBytes<RB>, ch.cap);
    attn::launch(k_sample<RB>, dim3(sample_grid<RB>()), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl, outs, fb,
                 counter, ss, relax, lpmin, relax_maxt, relax_tgap, norep, relax_b, lpmin_b, dstate, dsml_exact,
                 think_guard, think_gap, think_lpmin, relax_delta, relax_run, mctx, max_mode, mv2_fast, draft_qtrunc,
                 sample_compact, head_parts, head_part_ctas, (RB == kLowRows) ? tcur : nullptr,
                 (RB == kLowRows) ? dl_tree : nullptr, exact_trunc_on);
    if (exact_trunc_on) {
      // W41_LAUNCH_EXACT_TRUNC: 1-CTA fast-skip (~1 us when g_trunc_any==0), full-vocab exact radix fallback when overflow
      attn::launch(k_sample_exact_trunc, dim3(1), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, outs, fb, ss,
                   norep, dstate, mctx, max_mode, mv2_fast);
    }
    if (max_mode > 0) {
      if (mv2_fast)
        attn::launch(k_sample_maximal_phase2<RB, true>, dim3(sample_grid<RB>()), dim3(kThreads), 0, s, true, ch, logits,
                     vocab0, in, outs, fb, counter, ss, mctx, max_mode, norep, dstate, mv2_sc, draft_qtrunc,
                     mv2_attempt_key, sample_compact, (RB == kLowRows) ? tcur : nullptr);
      else
        attn::launch(k_sample_maximal_phase2<RB, false>, dim3(sample_grid<RB>()), dim3(kThreads), 0, s, true, ch, logits,
                     vocab0, in, outs, fb, counter, ss, mctx, max_mode, norep, dstate, mv2_sc, draft_qtrunc,
                     mv2_attempt_key, sample_compact, (RB == kLowRows) ? tcur : nullptr);
      if constexpr (RB == kLowRows) {
        if (tcur) {
          attn::launch(k_sample_tree_phase2, dim3(kLowRows), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, outs,
                       fb, counter, ss, mctx, max_mode, norep, dstate, mv2_sc, mv2_attempt_key, tcur, dl_tree);
        }
      }
    }
  };
  if (max_rows < 1 || max_rows > kMaxRows) die("sample: max_rows %d", max_rows);
  if (max_rows <= kLowRows) run.operator()<kLowRows>();
  else if (max_rows <= kDecodeRows) run.operator()<kDecodeRows>();
  else if (!sample_bucket) run.operator()<kMaxRows>();
  else if (max_rows <= 32) run.operator()<32>();
  else if (max_rows <= 64) run.operator()<64>();
  else if (max_rows <= 96) run.operator()<96>();
  else if (max_rows <= 128) run.operator()<128>();
  else if (max_rows <= 256) run.operator()<256>();
  else run.operator()<kMaxRows>();
}


// WAVE35_PROMPT_LOGPROBS_SAMPLE: Exact FP64-reduced teacher-forced prompt logprobs over B <= 256 rows.
// Fixed dim3(32), dim3(1024) cooperative grid (100% resident on 48 SMs, zero deadlock risk).
namespace {
struct alignas(16) PromptLpPart {
  double m;        // per-rank max logit (FP64, -INFINITY if padding)
  double z;        // per-rank sum of exp((double)l - m) (FP64)
  float tl;        // target logit if vocab0 <= tgt < vocab0 + kVocabPart, else 0.f
  uint32_t has_t;  // 1 if this rank owns tgt, else 0
  uint64_t pad;    // pad to 32 bytes (2 x uint4)
};
static_assert(sizeof(PromptLpPart) == 32 && sizeof(PromptLpPart) % 16 == 0, "PromptLpPart");
static_assert(offsetof(PromptLpPart, m) == 0 && offsetof(PromptLpPart, z) == 8 &&
                  offsetof(PromptLpPart, tl) == 16 && offsetof(PromptLpPart, has_t) == 20,
              "PromptLpPart layout");

__global__ void __launch_bounds__(kThreads, 1)
k_prompt_logprobs(comm::DevChannel ch, const float* __restrict__ logits, int vocab0, int B,
                  const int32_t* __restrict__ target_ids, const int32_t* __restrict__ out_idx,
                  float* __restrict__ out_chunk) {
  __shared__ double s_d[32];
  const int t = threadIdx.x;
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);

  for (int b = blockIdx.x; b < B; b += 32) {
    const int32_t tgt = target_ids[b];
    const int32_t idx = out_idx[b];
    if (tgt < 0 || idx < 0) {
      if (t == 0) {
        uint4* dst = reinterpret_cast<uint4*>(sb + (size_t)b * sizeof(PromptLpPart));
        const uint64_t mb = (uint64_t)__double_as_longlong(-INFINITY);
        dst[0] = make_uint4((uint32_t)mb, (uint32_t)(mb >> 32), 0u, 0u);
        dst[1] = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
      continue;
    }

    const float4* row4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocabPart);
    double lm = -INFINITY;
    for (int i = t; i < kVec; i += kThreads) {
      const float4 v = row4[i];
      lm = fmax(lm, (double)v.x);
      lm = fmax(lm, (double)v.y);
      lm = fmax(lm, (double)v.z);
      lm = fmax(lm, (double)v.w);
    }
    for (int o = 16; o; o >>= 1) lm = fmax(lm, __shfl_xor_sync(0xffffffffu, lm, o));
    if ((t & 31) == 0) s_d[t >> 5] = lm;
    __syncthreads();
    if (t < 32) {
      double v = s_d[t];
      for (int o = 16; o; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffffu, v, o));
      if (t == 0) s_d[0] = v;
    }
    __syncthreads();
    const double m = s_d[0];

    double lz = 0.0;
    if (isfinite(m)) {
      for (int i = t; i < kVec; i += kThreads) {
        const float4 v = row4[i];
        lz += exp((double)v.x - m);
        lz += exp((double)v.y - m);
        lz += exp((double)v.z - m);
        lz += exp((double)v.w - m);
      }
    }
    for (int o = 16; o; o >>= 1) lz += __shfl_xor_sync(0xffffffffu, lz, o);
    if ((t & 31) == 0) s_d[t >> 5] = lz;
    __syncthreads();

    if (t == 0) {
      double z = 0.0;
      for (int w = 0; w < 32; ++w) z += s_d[w];
      float tl = 0.f;
      uint32_t has_t = 0u;
      if (tgt >= vocab0 && tgt < vocab0 + kVocabPart) {
        tl = logits[(size_t)b * kVocabPart + (tgt - vocab0)];
        has_t = 1u;
      }
      uint4* dst = reinterpret_cast<uint4*>(sb + (size_t)b * sizeof(PromptLpPart));
      const uint64_t mb = (uint64_t)__double_as_longlong(m);
      const uint64_t zb = (uint64_t)__double_as_longlong(z);
      dst[0] = make_uint4((uint32_t)mb, (uint32_t)(mb >> 32), (uint32_t)zb, (uint32_t)(zb >> 32));
      dst[1] = make_uint4(__float_as_uint(tl), has_t, 0u, 0u);
    }
    __syncthreads();
  }

  const uint32_t post_bytes = (uint32_t)((size_t)B * sizeof(PromptLpPart));
  comm::post_grid(ch, s, post_bytes);
  comm::wait_all(ch, s);

  if (out_chunk) {
    for (int b = blockIdx.x; b < B; b += 32) {
      if (t == 0) {
        const int32_t tgt = target_ids[b];
        const int32_t idx = out_idx[b];
        if (tgt >= 0 && idx >= 0) {
          double mr[kRanks], zr[kRanks];
          double M = -INFINITY;
          double tl = 0.0;
          bool found = false;
          for (int r = 0; r < kRanks; ++r) {
            const uint8_t* p = comm::src(ch, s, r) + (size_t)b * sizeof(PromptLpPart);
            const uint4 v0 = comm::ld_cv16(p);
            const uint4 v1 = comm::ld_cv16(p + 16);
            mr[r] = __longlong_as_double((long long)(((uint64_t)v0.y << 32) | (uint64_t)v0.x));
            zr[r] = __longlong_as_double((long long)(((uint64_t)v0.w << 32) | (uint64_t)v0.z));
            M = fmax(M, mr[r]);
            if (v1.y != 0u) {
              tl = (double)__uint_as_float(v1.x);
              found = true;
            }
          }
          double Z = 0.0;
          for (int r = 0; r < kRanks; ++r) {
            if (isfinite(mr[r]) && zr[r] > 0.0) Z += zr[r] * exp(mr[r] - M);
          }
          // (tl - M) - log(Z) avoids cancellation and guarantees <= 0.0f without positive drift.
          out_chunk[idx] = (found && isfinite(M) && Z > 0.0) ? (float)((tl - M) - log(Z)) : -INFINITY;
        }
      }
    }
  }
  comm::finish_grid(ch, s);
}
}  // namespace

void prompt_logprobs(const comm::DevChannel& ch, const float* logits, int vocab0, int B,
                     const int32_t* target_ids, const int32_t* out_idx, float* out_chunk, cudaStream_t s) {
  if (B < 1) return;
  const size_t bytes = (size_t)B * sizeof(PromptLpPart);
  if (bytes > ch.cap) die("prompt_logprobs: %zu bytes exceed channel cap %u", bytes, ch.cap);
  attn::launch(k_prompt_logprobs, dim3(32), dim3(kThreads), 0, s, false, ch, logits, vocab0, B,
               target_ids, out_idx, out_chunk);
}

}  // namespace model::ops
