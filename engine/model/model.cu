// The TP=4 forward (model.h). Layer structure follows ref/inference/model.py (Block.forward with the
// single-pass mHC, Attention, Indexer, Compressor, MoE, Engram, ParallelHead); docs/engine.md has the
// per-step sequence and where each collective sits.
#include "model/model.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sched.h>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "attn/launch.h"
#include "kernels/dsk_w34d.h"
#include "kernels/lmhead_g16.cuh"
#include "kernels/dsk_w35.h"  // WAVE35B_MODEL_DOWN_R2
#include "kernels/dsk_w36b_ra.h"  // WAVE36B_MODEL_REDASYNC_R64
#include "model/impl.h"
#include "model/prefill.h"
#include "model/spec.h"
#include "model/state.h"
#include "model/spec_batch.h"
#define W38_C32_INCLUDE_MODEL_HEAD
#include "kernels/w38_c32_kernels.cuh"  // W38_3_MODEL_INCLUDE

// Wave 19A: ABI-preserving forward declarations (zero header/layout changes).
namespace attn {
void gemv_bf16_elide(const uint16_t* x, int rows, int K, const uint16_t* W0, const uint16_t* W1, int N0, int N,
                     float* y0, float* y1, bool round_bf16, cudaStream_t s, const uint8_t* skip);
void index_dense_elide(const uint16_t* iq_pre, const float* wproj, const int* pos, const float2* table, int rows,
                       int ratio, IndexKeys ik, int max_scan, uint16_t* keys, int keys_stride, uint16_t* bkeys,
                       int bkeys_stride, IndexSel top, IndexSel pool, uint32_t* scratch, bool pdl, cudaStream_t s,
                       int cand, int elide_flags);
void index_dense_blocks_elide(const uint16_t* iq_pre, const float* wproj, const int* pos, const float2* table, int rows,
                              int ratio, IndexKeys ik, const int* blocks, int nblocks, uint16_t* keys, int keys_stride,
                              IndexSel top, uint32_t* scratch, bool pdl, cudaStream_t s, int cand, int elide_flags);
void sparse_attn_elide(const uint16_t* q_pre, const int* pos, WinBounds wb, int rows, const float2* table, Window win,
                       Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out, int splits,
                       AttnScratch scratch, cudaStream_t s, bool pdl, uint8_t* out_q, uint8_t* out_s, int ratio,
                       int elide_flags);
}  // namespace attn
namespace dsk {
void gemv_fp8_r16_mt2(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* seg, int nseg, int K, GemvCfg cfg,
                      cudaStream_t st, const uint8_t* skip_seg1 = nullptr);
void gemv_fp8_multi_elide(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* seg, int nseg, int K, GemvCfg cfg,
                          cudaStream_t st, const uint8_t* skip_seg1);
void gemv_fp8_rows_elide(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* seg, int nseg, int K, GemvCfg cfg,
                         cudaStream_t st, const uint8_t* skip_seg1);
void gemv_fp8_norm_elide(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const Fp8Seg* seg,
                         int nseg, int K, GemvCfg cfg, cudaStream_t st, __nv_bfloat16* y_out, uint8_t* q_out,
                         uint8_t* qs_out, const uint8_t* skip_seg1);
void l2pf_window_elide(const L2pfTarget (&t)[kL2pfTargets], int layer, int window, int R,
                       const unsigned long long* arrived, const unsigned long long* finished, L2pfState* state,
                       cudaStream_t s, const uint8_t* skip_ix);
}  // namespace dsk

namespace model {

// Wave 19A: per-Impl 2-byte device skip_ix_d[2] side-table (zero Model::Impl ABI/layout change).
namespace {
std::mutex g_skip_ix_mu;
std::vector<std::pair<const Model::Impl*, uint8_t*>> g_skip_ix_tab;
int parse_strict_int_env_19a(const char* name, int def_val) {
  const char* e = getenv(name);
  if (!e || !*e) return def_val;
  char* end = nullptr;
  errno = 0;
  const long v = strtol(e, &end, 10);
  if (errno != 0 || end == e || *end != '\0' || v < INT_MIN || v > INT_MAX)
    die("%s=%s: expected base-10 integer", name, e);
  return (int)v;
}
}  // namespace

uint8_t* skip_ix_dev(const Model::Impl* self) {
  std::lock_guard<std::mutex> lk(g_skip_ix_mu);
  for (const auto& kv : g_skip_ix_tab)
    if (kv.first == self) return kv.second;
  return nullptr;
}
static const uint8_t* skip_ix_ptr_for(const Model::Impl* self, int ratio) {
  uint8_t* p = skip_ix_dev(self);
  return p ? p + (ratio > 1 ? 1 : 0) : nullptr;
}
static void skip_ix_register(const Model::Impl* self, uint8_t* p) {
  std::lock_guard<std::mutex> lk(g_skip_ix_mu);
  g_skip_ix_tab.push_back({self, p});
}
static void skip_ix_unregister(const Model::Impl* self) {
  uint8_t* p = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_skip_ix_mu);
    for (size_t i = 0; i < g_skip_ix_tab.size(); ++i) {
      if (g_skip_ix_tab[i].first == self) {
        p = g_skip_ix_tab[i].second;
        g_skip_ix_tab[i] = g_skip_ix_tab.back();
        g_skip_ix_tab.pop_back();
        break;
      }
    }
  }
  if (p) cudaFree(p);
}

// Wave 19A (MiaAI 7117e9af + e6f8d010, default 0 = OFF): short-context & reindex decode attention elision.
int attn_elide() {
  static const int m = [] {
    const int v = parse_strict_int_env_19a("DSGB10_ATTN_ELIDE", 0);
    if ((v & ~127) != 0 || (((v & (8 | 16)) != 0) && (v & 4) == 0) ||
        (((v & 32) != 0) && (v & 2) == 0) || (((v & 64) != 0) && (v & 32) == 0))
      die("DSGB10_ATTN_ELIDE=%d: invalid mask (allowed 0..127; 8/16 require 4; 32 requires 2; 64 requires 32)", v);
    if (v != 0) fprintf(stderr, "attn: DSGB10_ATTN_ELIDE=%d\n", v);
    return v;
  }();
  return m;
}

using namespace detail;

namespace {

// Bench only (Model::set_route_shift): row blockIdx.x's router logits [kExperts] rotated by
// shift * (row / group).
// DIAGNOSTICS (DSGB10_ROUTE_DUMP=FILE, rank 0): layer L's routed experts of every row into a ring by step,
// with the step's rows, slots and positions; the host appends each finished step to FILE (wait()).
__global__ void k_route_copy(const int* ridx, const ops::StepIn* in, int L, RouteRec* ring) {
  RouteRec& rr = ring[in->step % kRouteRing];
  const int R = in->rows < kMaxRows ? in->rows : kMaxRows;
  for (int i = threadIdx.x; i < R * kTopK; i += blockDim.x) rr.e[L][i / kTopK][i % kTopK] = (int16_t)ridx[i];
  if (L == 0) {
    for (int i = threadIdx.x; i < kMaxRows; i += blockDim.x)
      rr.slot[i] = in->slot[i], rr.pos[i] = in->pos[i];
    if (threadIdx.x == 0) rr.R = R, rr.step = in->step;
  }
}

// DSGB10_GATE_SEP=1: a kernel that does nothing, launched without PDL between the router gate's GEMV and
// the MoE (model.cu ffn). At 2-4 rows the gate's 48 CTAs and moe_up's grid otherwise share the SMs while the gate
// streams its rows; with the gate ended first a tool step is 0.28 / 0.62 / 0.78 ms shorter at 2 / 3 / 4 rows.
// fq: guard_seed's write of one unit's guard state (model.h)
__global__ void k_guard_seed(int32_t* st, int u, int pos0, int32_t tok0, int32_t g) {
  if (threadIdx.x != 0) return;
  st[u] = (g & 1) ? pos0 : -1;
  st[kMaxUnits + u] = tok0;
  st[2 * kMaxUnits + u] = (g & 2) ? pos0 : -1;
  st[3 * kMaxUnits + u] = tok0;
  st[4 * kMaxUnits + u] = (g & 4) ? 1 : 0;
}

__global__ void k_gate_sep(const float* gl, int* sink) {
  if (sink && gl[blockIdx.x * kExperts + threadIdx.x] > 3.0e38f) *sink = 1;
}

__global__ void route_rotate(float* gl, int shift, int group) {
  __shared__ float s[kExperts];
  float* g = gl + (size_t)blockIdx.x * kExperts;
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) s[i] = g[i];
  __syncthreads();
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) g[(i + shift * (blockIdx.x / group)) % kExperts] = s[i];
}

}  // namespace
// copy drafts (docs/copy.md): DSGB10_EXACT_SOLO=mask (bit i: the wide bucket ops::wide_bucket_rows(i)): the batch step graph
// gets a second body for each of those buckets, captured with DSGB10_NORM_EXACT / DSGB10_WIDE_EXACT in force
// (g_xbody), and a step takes it when all its rows are ONE entry's and it is wide (17+ rows): a copy step of a request
// that decodes alone (without copy drafts one entry never has more than kSessTok rows). Every other step (1..16
// rows, or two or more entries) runs the bodies and kernels of before, bit for bit; DSGB10_NORM_EXACT and
// DSGB10_WIDE_EXACT then act in the solo bodies only. 0 / unset: no extra body, the two variables act as before.
namespace detail {
bool g_xbody = false;
bool g_ctail = false;
int g_xrows = 0;  // current forward_rows R (build-time branch selection)
int exact_solo() {
  static const int v = [] {
    const char* e = getenv("DSGB10_EXACT_SOLO");
    const int m = e && *e ? atoi(e) & ((1 << ops::kNumWideBuckets) - 1) : 0;
    return m;
  }();
  return v;
}
}  // namespace detail
int gsample_mode() {
  static const int v = [] {
    const char* e = getenv("DSGB10_GSAMPLE");
    const int m = e && *e ? atoi(e) : 0;
    if (m < 0 || m > 2) die("DSGB10_GSAMPLE=%s: 0, 1 or 2", e);
    if (m) std::fprintf(stderr, "sample: DSGB10_GSAMPLE=%d: %s on the Gumbel path (top-p / top-k rows: Gumbel-max among the kept tokens)\n", m,
                        m == 1 ? "sampled requests without a client seed" : "every sampled request");
    return m;
  }();
  return v;
}
namespace ops {
int maximal_verify_mode() {
  static const int v = [] {
    const char* e = getenv("DSGB10_MAXIMAL_VERIFY");
    const int m = e && *e ? atoi(e) : 0;
    if (m < 0 || m > 2) die("DSGB10_MAXIMAL_VERIFY=%s: 0, 1 or 2", e);
    if (m)
      std::fprintf(stderr,
                   "sample: DSGB10_MAXIMAL_VERIFY=%d: unseeded T>0 using %s (100%% lossless TVD=0.0; seeded/greedy unchanged)\n",
                   m, m == 1 ? "Token-Level Maximal Coupling" : "Maximal Coupling + Backward Joint Block Verification (arXiv:2403.10444)");
    return m;
  }();
  return v;
}
}  // namespace ops
namespace {
ops::StepSamp samp_of(const Sampling& s) { return ops::StepSamp{s.seed, s.temperature, s.top_p, s.top_k, s.n_top}; }

// night (technique 5): at 9..16 rows the normed GEMVs' prologue (every CTA normalising all rows) made wq_b,
// wq_a+wkv and the gate run at 50-150 GB/s; one rmsnorm launch, then the plain r16 GEMVs, gives the same bits
// (test_kernels rows16 checks fused == unfused). DSGB10_FUSED16=1 restores the fused prologues.
// DSGB10_WIDE_SH=1: the wide step's shared expert (moe_prefill phase 2: its w1 + w3 SwiGLU GEMM and its
// w2 GEMM, 8.9 MB a layer) on the side stream sb from ffn_norm on, beside the gate GEMM (3 CTAs), router_topk (1 CTA) and
// the bucketing, which today run one after another with the shared expert (9 CTAs) between the router and the routed
// experts: ~225 us a layer before the routed experts start, with most SMs idle. It needs only the normed, quantised
// input, not the routes. The same kernels on the same inputs, so every output has the same bits.
bool wide_sh() {
  static const bool u = getenv("DSGB10_WIDE_SH") && atoi(getenv("DSGB10_WIDE_SH"));
  return u;
}

// DSGB10_WIDE_AR=1: a wide step's all-reduces move 1.31 MB (FFN, fp32) and 0.66 MB (attention, bf16) a
// rank; k_allreduce_hc_wide has every rank receive the other three's partials whole (3x the payload through its one
// 200G port: 250 and 150 us a call, 14 % of a 64-row step). comm::allreduce_bulk_* reduces each quarter on one rank and
// all-gathers the sums (1.5x the payload), then the separate kernels finish: the same sums in the same order and the
// same hc_post / hc_pre arithmetic (ops.h: allreduce_hc is bit-identical to this chain).
bool wide_ar() {
  static const bool u = getenv("DSGB10_WIDE_AR") && atoi(getenv("DSGB10_WIDE_AR"));
  return u;
}

// DSGB10_WIDE_AR=2: as 1, and the FFN's bulk all-reduce rounds each reduced quarter to bf16 on the rank
// that sums it, before the all-gather (comm::allreduce_bulk_f32_bf16): the all-gather carries half the bytes and the
// separate f32_to_bf16 kernel goes. The fp32 sums and the one rounding (__float2bfloat16_rn) are the same.
bool wide_ar2() {
  static const bool u = getenv("DSGB10_WIDE_AR") && atoi(getenv("DSGB10_WIDE_AR")) >= 2;
  return u;
}

// DSGB10_AR_BULK=F[,A] (needs DSGB10_WIDE_AR): rows from which the FFN (F) and the attention (A)
// all-reduce run as the bulk chain; unset: kDecodeRows + 1 for both (wide steps only, as before).
int ar_bulk_min(int attn) {
  static int m[3] = {0, kDecodeRows + 1, kDecodeRows + 1};
  if (!m[0]) {
    if (const char* e = getenv("DSGB10_AR_BULK")) {
      sscanf(e, "%d,%d", &m[1], &m[2]);
      for (int i = 1; i < 3; ++i) m[i] = m[i] < 2 ? 2 : m[i];
      fprintf(stderr, "wide_ar: bulk all-reduce chain from %d rows (FFN), %d rows (attention)\n", m[1], m[2]);
    }
    m[0] = 1;
  }
  return m[1 + attn];
}
// exact: DSGB10_WIDE_EXACT=bits runs parts of a wide step's body (17..64 rows) through the decode kernels in groups of
// kDecodeRows rows, each row computing what it computes in a 16-row step (the weights are read once per group):
// 1 wq_a + wkv and wq_b, 2 wo_a + wo_b, 4 the router gate, 8 the MoE, 16 the Engram's GEMV. 0 (default): the wide body.
// exact wide steps (docs/copy.md): bit 64 runs the families selected by bits 1..16 through the row-group kernels instead
// (dsk::gemv_fp8_rows, gemv_woa_rows, gemv_bf16_rows, moe_rows): the same bits, the weights read once for all the rows.
// 95 = the whole exact wide body, fast. DSGB10_WIDE_EXACT_GQ (0, 2, 4): moe_rows' groups a pass.
// copy drafts: with DSGB10_EXACT_SOLO (exact_solo(), below) only inside the solo bodies (g_xbody): every other step keeps
// the kernels of before.
bool batch_exact() {
  static const bool v = getenv("DSGB10_BATCH_EXACT") && atoi(getenv("DSGB10_BATCH_EXACT")) != 0;
  return v;
}
int batch_exact_maxr() {
  static const int v = [] {
    const char* e = getenv("DSGB10_BATCH_EXACT_MAXR");
    int m = (e && *e) ? atoi(e) : 64;
    if (m < 0) m = 0;
    if (m > 64) m = 64;
    return m;
  }();
  return v;
}
int wide_exact() {
  static const int v = getenv("DSGB10_WIDE_EXACT") ? atoi(getenv("DSGB10_WIDE_EXACT")) : 0;
  // The exact row-group kernels are instantiated for up to 64 rows; large
  // prefill/wide buckets keep the previous path.
  if (g_xrows > (g_xbody ? 64 : batch_exact_maxr())) return 0;
  return (!batch_exact() && exact_solo() && !g_xbody) ? 0 : v;
}
int wide_gq() {
  static const int v = getenv("DSGB10_WIDE_EXACT_GQ") ? atoi(getenv("DSGB10_WIDE_EXACT_GQ")) : 0;
  return v;
}
// exact wide: DSGB10_WIDE_EXACT_MT (1, 2): wo_b's row-group kernel's tiles of 8 weight rows per warp (the same bits; 2
// halves the activation reads per output: 64 rows of wo_b's input no longer fit L1)
int wide_mt() {
  static const int v = getenv("DSGB10_WIDE_EXACT_MT") ? atoi(getenv("DSGB10_WIDE_EXACT_MT")) : 1;
  return v == 2 ? 2 : 1;
}
// Wave 19A (MiaAI 0a1a6561): DSGB10_TARGET_MT2=bits (mask 227; default 3 keeps new bits 32/64/128 OFF):
//   bit 1:   wo_b (R=1..8, local copy of c8 with wk=16)
//   bit 2:   fused q_norm + wq_b (R=2..8, local copy of c8k with wk=8)
//   bit 32:  unfused wq_b (R=9..16, gemv_fp8_r16_mt2, G=1 MT=2 wk=8)
//   bit 64:  wo_b (R=9..16, gemv_fp8_r16_mt2, G=1 MT=2 wk=16)
//   bit 128: exact wide wq_b (R=17..32, G=2 MT=2 wk=8)
int target_mt2() {
  static const int v = getenv("DSGB10_TARGET_MT2") ? atoi(getenv("DSGB10_TARGET_MT2")) : 3;
  return v & 227;
}
// MEGA10A (0-ULP): DSGB10_WQB_MT2=1 switches decode MXFP4 wq_b (R=1..16) from {1,2,5} (320t, 1 CTA/SM -> 6 waves)
// to {2,1,5} (160t, 3 CTAs/SM -> 2 waves, identical nc=160 rmsnorm & wk=5 reduction); =2 uses 144-CTA persistent
// 3-CTA/SM {2,1,5} (single rmsnorm_rows per CTA, bijective SM-balanced stride); =3 applies {2,1,5} for R<=kLowRows
// only (MEGA15A bugfix: previously silently dropped to 0). Default 0 = untouched baseline.
int wqb_mt2_mode() {
  static const int v = getenv("DSGB10_WQB_MT2") ? atoi(getenv("DSGB10_WQB_MT2")) : 0;
  return (v >= 1 && v <= 3) ? v : 0;
}
// MEGA10A (0-ULP): DSGB10_WOB_MT2=1 switches decode MXFP4 wo_b (R=1..16) from {1,1,8} (320 CTAs -> 2.22 waves)
// to {2,1,8} (160 CTAs, 2 CTAs/SM -> 2 waves, 2x activation reuse, identical wk=8); =2 uses 144-CTA persistent
// 3-CTA/SM {1,1,8} (bijective SM-balanced stride across 320 tiles, kills 22% tail wave). Default 0 = untouched baseline.
int wob_mt2_mode() {
  static const int v = getenv("DSGB10_WOB_MT2") ? atoi(getenv("DSGB10_WOB_MT2")) : 0;
  return (v == 1 || v == 2) ? v : 0;
}
// exact: DSGB10_NORM_EXACT=1: the separate RMSNorm launches of a 9..64-row step (attn_norm, q_norm, ffn_norm) add each
// row's squares in the order of the fused kernels a step of at most 8 rows runs (their thread count), so a row's normed
// input has the same bits in a step of any size. 0 / unset: D / 8 threads, as before (the 1/rms may differ in its last
// bit, which flips a bf16 rounding now and then: rows of a 9..16-row step are then not those of a 1..8-row step).
// Steps of 9..16 rows only, and wide steps when DSGB10_WIDE_EXACT is set: a plain wide step is not bit-equal whatever
// its norm, and the fused order costs it about 2 % (64 CTAs of 256 threads instead of 640).
int norm_nt(const dsk::GemvCfg& c, int R) {
  static const bool on = getenv("DSGB10_NORM_EXACT") && atoi(getenv("DSGB10_NORM_EXACT"));
  if (!batch_exact() && exact_solo() && !g_xbody) return 0;  // copy drafts: the solo bodies only
  return on && (R <= kDecodeRows || wide_exact()) ? 32 * c.wn * c.wk : 0;
}
// exact: DSGB10_R16_EXACT=bits runs parts of a 9..16-row step through the kernels of a step of at most 8 rows, in two
// groups (the weights are read once per group): 1 wq_a + wkv and wq_b, 2 wo_a + wo_b, 4 the router gate, 8 the MoE,
// 16 the Engram's GEMV, 32 the head. 0 (default): the 16-row kernels.
int r16_exact() {
  static const int v = getenv("DSGB10_R16_EXACT") ? atoi(getenv("DSGB10_R16_EXACT")) : 0;
  return v;
}
// exact: DSGB10_OEA's re-routing never touches a step of one session's rows (copy steps); DSGB10_OEA_SOLO=1: it does,
// as before (any step of MINROWS rows).
bool oea_solo() {
  static const bool v = getenv("DSGB10_OEA_SOLO") && atoi(getenv("DSGB10_OEA_SOLO"));
  return v;
}

// fq: DSGB10_FQ_EXACT_LAYERS=0,1,38-39: these layers' MoE routes exactly (no DSGB10_OEA re-routing, no pruning) in
// every decode step; the rest as configured
uint64_t fq_exact_layers() {
  static const uint64_t m = [] {
    uint64_t v = 0;
    const char* e = getenv("DSGB10_FQ_EXACT_LAYERS");
    for (const char* q = e; q && *q;) {
      char* end;
      long a = strtol(q, &end, 10), b = a;
      if (end == q) break;
      q = end;
      if (*q == '-') b = strtol(q + 1, &end, 10), q = end;
      for (long l = std::max(0L, a); l <= std::min(63L, b); ++l) v |= 1ull << l;
      if (*q == ',') ++q;
    }
    if (v) fprintf(stderr, "model: DSGB10_FQ_EXACT_LAYERS=%s: those layers route exactly\n", e);
    return v;
  }();
  return m;
}

uint64_t think_exact_layers() {
  static const uint64_t m = [] {
    uint64_t v = 0;
    const char* e = getenv("DSGB10_THINK_EXACT_LAYERS");
    for (const char* q = e; q && *q;) {
      char* end = nullptr;
      const long a = strtol(q, &end, 10);
      if (end == q) break;
      long b = a;
      if (*end == '-') b = strtol(end + 1, &end, 10);
      for (long i = a; i <= b; ++i)
        if (i >= 0 && i < 64) v |= 1ull << i;
      q = (*end == ',') ? end + 1 : end;
    }
    if (v) fprintf(stderr, "model: DSGB10_THINK_EXACT_LAYERS=%s: <think> keeps 6/6 exact on those layers (non-think & OEA untouched)\n", e);
    return v;
  }();
  return m;
}

bool unfused16() {
  static const bool u = !(getenv("DSGB10_FUSED16") && atoi(getenv("DSGB10_FUSED16")));
  return u;
}

}  // namespace

Model::Impl::Impl(int r, const Options& op) : rank(r), opt(op) {
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  // the side streams' few small kernels go ahead of the main stream's queued GEMV CTAs, or they wait
  // for whole GEMVs to drain (and their results, e.g. the mixes, end up on the critical path)
  int pri_lo = 0, pri_hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&pri_lo, &pri_hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sa, cudaStreamNonBlocking, pri_hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sb, cudaStreamNonBlocking, pri_hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&smh, cudaStreamNonBlocking, pri_lo));
  if (opt.l2pf) {
    CUDA_CHECK(cudaStreamCreateWithPriority(&sc, cudaStreamNonBlocking, pri_hi));
    l2s = dalloc<dsk::L2pfState>(1);
    dsk::l2pf_tune_env(rank);  // DSGB10_L2PF
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
  for (auto& e : ev_join) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  for (auto& e : ev_pipe) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_mh_fork, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_mh_done, cudaEventDisableTiming));
  c8k.tiled = c8.tiled = true;
  const int R = kMaxRows;
  if (opt.slots < 1 || opt.slots > kMaxSlots) die("model: %d session slots (1..%d)", opt.slots, kMaxSlots);
  nslots = opt.slots;
  // big slots (Options::big_slots): unit_mul units each (DSGB10_UNIT_MUL, default kUnitMul=8),
  // small slots one unit of max_ctx / unit_mul.
  const int nbig = opt.big_slots > 0 && opt.big_slots < nslots ? opt.big_slots : nslots;
  int unit_mul = kUnitMul;
  if (const char* em = getenv("DSGB10_UNIT_MUL"); em && *em) {
    unit_mul = atoi(em);
    if (unit_mul != 1 && unit_mul != 2 && unit_mul != 4 && unit_mul != 5 && unit_mul != 8 && unit_mul != 16)
      die("model: DSGB10_UNIT_MUL=%s (allowed: 1, 2, 4, 5, 8, 16)", em);
  }
  const int mul = nbig < nslots ? unit_mul : 1;
  if (mul > 1 && opt.max_ctx % (2 * mul))
    die("model: --max-ctx %d with big slots (mul=%d): a multiple of %d", opt.max_ctx, mul, 2 * mul);
  const int unit_ctx = opt.max_ctx / mul;
  nunits = 0;
  for (int s = 0; s < nslots; ++s) {
    unit_of[s] = nunits;
    slot_ctx_[s] = s < nbig ? opt.max_ctx : unit_ctx;
    nunits += s < nbig ? mul : 1;
  }
  if (nunits > kMaxUnits) die("model: %d session units (at most %d)", nunits, kMaxUnits);
  // MEGA12: per-layer window rings & compressor carries scale with logical nslots (NOT nunits);
  // only compressed KV + indexer keys scale with physical nunits.
  for (int L = 0; L < kLayers; ++L) {
    ring_kv0[L] = dalloc<uint8_t>(nslots * kRingKvBytes);
    ring_sc0[L] = dalloc<uint8_t>(nslots * kRingScBytes);
  }
  for (int L : {2, 8, 14, 20}) {
    KvSrc& k = kvs0[kv_slot(L)];
    k.cap = unit_ctx / ratio_of(L) + 64;  // a big slot: mul of these end to end (>= max_ctx / ratio + 64)
    k.ckv = dalloc<uint8_t>(nunits * k.ckv_stride());
    k.csc = dalloc<uint8_t>(nunits * k.csc_stride());
    k.ik = dalloc<uint8_t>(nunits * k.ik_stride());
    k.iksc = dalloc<uint8_t>(nunits * k.iksc_stride());
    k.carry_kv = dalloc<float>(nslots * KvSrc::kCarryStride);
    k.carry_sc = dalloc<float>(nslots * KvSrc::kCarryStride);
  }
  if (rank == 0 && (nunits != nslots || mul != 1))
    std::printf("model: %d session slots, %d of %d positions and %d of %d (%d units, mul=%d; rings/carry/draft=%d slots)\n",
                nslots, nbig, opt.max_ctx, nslots - nbig, unit_ctx, nunits, mul, nslots);
  use_slot(0);
  if (const char* e = getenv("DSGB10_GATE_SEP")) {
    if (std::sscanf(e, "%d,%d,%d", &gate_sep, &gate_sep_lo, &gate_sep_hi) < 1 || gate_sep < 0 || gate_sep > 1)
      die("model: DSGB10_GATE_SEP=%s (MODE[,LO,HI], MODE 0 or 1)", e);
    if (rank == 0 && gate_sep) std::printf("model: DSGB10_GATE_SEP=%d in steps of %d..%d rows\n", gate_sep, gate_sep_lo, gate_sep_hi);
  }
  if (const char* rd = getenv("DSGB10_ROUTE_DUMP"); rd && rank == 0) {
    route_ring = dalloc<RouteRec>(kRouteRing);
    route_f = fopen(rd, "wb");
    if (!route_f) die("model: DSGB10_ROUTE_DUMP %s", rd);
  }
  // RAM reclaim P6: build rope_plain with max_ctx + 8 entries so Spec::rope aliases it directly (+158.7 MiB).
  rope_plain = dalloc<float2>((size_t)(opt.max_ctx + 8) * 32);
  rope_yarn = dalloc<float2>((size_t)opt.max_ctx * 32);
  attn::rope_table_build(rope_plain, opt.max_ctx + 8, false, st);
  attn::rope_table_build(rope_yarn, opt.max_ctx, true, st);
  kstride = std::max(opt.max_ctx, kPoolBlocks * 8);
  kstride = (kstride + attn::kScoreAlign - 1) / attn::kScoreAlign * attn::kScoreAlign;

  x = dalloc<bf16>((size_t)R * kHcDim);
  mid = dalloc<bf16>((size_t)R * kHcDim);
  y = dalloc<bf16>((size_t)R * kDim);
  yraw = dalloc<bf16>((size_t)R * kDim);
  // WAVE36A_LAST_HIDDEN_MODEL_CU
  slot_last_hidden = dalloc<bf16>((size_t)nslots * kDim);
  for (int i = 0; i < kMaxSlots; ++i) slot_lh_pos[i] = -1, slot_lh_handle[i] = -1;
  sub = dalloc<bf16>((size_t)R * kDim);
  part = dalloc<bf16>((size_t)R * kDim);
  qa = dalloc<bf16>((size_t)R * kQLora);
  kvx = dalloc<bf16>((size_t)R * kHead);
  q = dalloc<bf16>((size_t)R * kQ);
  iqpre = dalloc<bf16>((size_t)R * kIdxQ);
  o = dalloc<bf16>((size_t)R * kQ);
  hfin = dalloc<bf16>((size_t)R * kDim);
  for (auto& p : pm) p = dalloc<float>((size_t)R * kHc);
  a_pre = dalloc<float>((size_t)R * kHc);
  a_post = dalloc<float>((size_t)R * kHc);
  a_comb = dalloc<float>((size_t)R * kHc * kHc);
  f_post = dalloc<float>((size_t)R * kHc);
  f_comb = dalloc<float>((size_t)R * kHc * kHc);
  hc_chunks = dalloc<float>((size_t)attn::hc_chunks(0, kDim) * R * 25);
  amix = dalloc<float>((size_t)kRanks * R * ops::kMixStride);
  ckvf = dalloc<float>((size_t)R * kHead);
  cscf = dalloc<float>((size_t)R * kHead);
  wproj = dalloc<float>((size_t)R * kIdxHeads);
  {
    uint8_t* skip_ix_buf = dalloc<uint8_t>(2);
    CUDA_CHECK(cudaMemsetAsync(skip_ix_buf, 0, 2, st));
    skip_ix_register(this, skip_ix_buf);
  }
  if (rank == 0) {
    const int mt2 = target_mt2();
    const int elide = attn_elide();
    const int l2w = getenv("DSGB10_L2PF_WIDE_POST") ? atoi(getenv("DSGB10_L2PF_WIDE_POST")) : 0;
    const int pdlo = getenv("DSGB10_PDL_ATTN_OPT") ? atoi(getenv("DSGB10_PDL_ATTN_OPT")) : 0;
    const int kvpf = getenv("DSGB10_KV_L2_PREFETCH") ? atoi(getenv("DSGB10_KV_L2_PREFETCH")) : 0;
    if ((mt2 & ~3) || elide || l2w || pdlo || kvpf) {
      std::fprintf(stderr,
                   "model: rank 0: mega19a active: TARGET_MT2=%d ATTN_ELIDE=%d L2PF_WIDE_POST=%d PDL_ATTN_OPT=%d KV_L2_PREFETCH=%d (0-ULP)\n",
                   mt2, elide, l2w, pdlo, kvpf);
    }
  }
  dense_scratch = dalloc<uint32_t>(attn::index_dense_scratch() / sizeof(uint32_t));
  gl = dalloc<float>((size_t)R * kExperts);
  ridx = dalloc<int>((size_t)R * kTopK);
  rwts = dalloc<float>((size_t)R * kTopK);
  ymoe = dalloc<float>((size_t)R * kDim);
  logits = dalloc<float>((size_t)R * kVocabPart);
  // RAM reclaim P4: lgath is only used by eager kFlagLogits dumps -> lazy-allocated in forward_head (+315.6 MiB).
  lgath = nullptr;
  // RAM reclaim P5: when DSGB10_WIDE_ATTN_SPLITS > 0 (default 1) and DSGB10_ATTN_WIDE_SPLIT != 1,
  // R >= 48 always runs attn_sp == 1 (never reads/writes po/pml); 48*kMaxSplits covers R<=47 (+185.7 MiB).
  // When DSGB10_ATTN_WIDE_SPLIT=1 (climb1214 bit-exact wide-split), middle live blocks (1..last-1) use po[r],
  // so allocate full R rows for po only when == 1 (zero RAM cost when OFF or == 2).
  const int wide_sp_init = getenv("DSGB10_WIDE_ATTN_SPLITS") ? atoi(getenv("DSGB10_WIDE_ATTN_SPLITS")) : 1;
  const int wide_attn_split_init = getenv("DSGB10_ATTN_WIDE_SPLIT") ? atoi(getenv("DSGB10_ATTN_WIDE_SPLIT")) : 0;
  const size_t po_rows = (wide_sp_init > 0 && wide_attn_split_init != 1) ? std::min<size_t>(R, 48) : (size_t)R;
  po = dalloc<float>(po_rows * kMaxSplits * kHeads * kHead);
  pml = dalloc<float>(po_rows * kMaxSplits * kHeads * 2);
  if (rank == 0 && wide_attn_split_init != 0) {
    const char* minr_e = getenv("DSGB10_ATTN_WIDE_SPLIT_MINR");
    const int minr = (minr_e && *minr_e) ? std::max(17, atoi(minr_e)) : 17;
    std::fprintf(stderr,
                 "model: rank 0: DSGB10_ATTN_WIDE_SPLIT=%d (minR=%d, po_rows=%zu, %s)\n",
                 wide_attn_split_init, minr, po_rows,
                 wide_attn_split_init == 1 ? "climb1214 bit-exact single-CTA attn_kernel_wide, 0-ULP"
                                           : "single-CTA attn_sp=1 online-softmax, 0-po");
  }
  const int h128_init = getenv("DSGB10_HEADG_128") ? atoi(getenv("DSGB10_HEADG_128")) : 0;
  const int h256_init = getenv("DSGB10_HEADG_256") ? atoi(getenv("DSGB10_HEADG_256")) : 0;
  if (rank == 0 && (h128_init > 0 || h256_init > 0)) {
    std::fprintf(stderr,
                 "model: rank 0: DSGB10_HEADG_128=%d DSGB10_HEADG_256=%d (climb1214 wide LM-head %s, 0-ULP)\n",
                 h128_init, h256_init,
                 h256_init >= 2 ? "hybrid 256-row SMEM-cache for R>568/!hred"
                                : (h256_init > 0 ? "256-row 80 KiB SMEM-cache" : "128-row KU=1 32-acc/lane"));
  }
  yq = dalloc<uint8_t>((size_t)R * kDim);
  ys = dalloc<uint8_t>((size_t)R * kDim / 32);
  oq = dalloc<uint8_t>((size_t)R * kOPart);
  os = dalloc<uint8_t>((size_t)R * kOPart / 32);
  if (const char* e = getenv("DSGB10_DEC_FP4")) dec_fp4 = atoi(e);
  if (const char* e = getenv("DSGB10_DEC_GATE")) dec_gate = atoi(e);
  if (const char* e = getenv("DSGB10_WIDE_FP4")) wide_fp4 = atoi(e);
  if (rank == 0 && dec_gate) std::printf("model: rank 0: DSGB10_DEC_GATE=%d (L2..L%d)\n", dec_gate, kLayers - 2);
  if (rank == 0 && dec_fp4)
    std::printf("model: rank 0: DSGB10_DEC_FP4=%d (sh=%d wob=%d woa=%d wqb=%d)\n", dec_fp4, (dec_fp4 & 1) != 0,
                (dec_fp4 & 2) != 0, (dec_fp4 & 4) != 0, (dec_fp4 & 8) != 0);
  if (rank == 0 && (dec_fp4 & 2))
    std::printf("model: PR26 wo_b norm-aware MXFP4 midpoint packing, layers 14..%d\n", kLayers - 2);
  if (rank == 0 && wide_fp4)
    std::printf("model: rank 0: DSGB10_WIDE_FP4=%d (wqb=%d wob=%d gate=%d sh=%d woa4=%d)\n", wide_fp4,
                (wide_fp4 & 1) != 0, (wide_fp4 & 2) != 0, (wide_fp4 & 4) != 0, (wide_fp4 & 8) != 0,
                (wide_fp4 & 16) != 0);
  if (rank == 0 && batch_exact_maxr() != 64)
    std::fprintf(stderr, "model: rank 0: DSGB10_BATCH_EXACT_MAXR=%d (batch wide_exact max R; solo stays 64)\n",
                 batch_exact_maxr());
  if (rank == 0 && wqb_mt2_mode() == 3)
    std::fprintf(stderr, "model: rank 0: DSGB10_WQB_MT2=3 (decode MXFP4 wq_b {2,1,5} for R<=%d only, 0-ULP)\n",
                 dsk::kLowRows);
  const bool wide_woa_fp8_init = getenv("DSGB10_WIDE_WOA_FP8") && atoi(getenv("DSGB10_WIDE_WOA_FP8")) != 0;
  const bool wx_o8_init = (dec_fp4 & 4) && ((getenv("DSGB10_WIDE_EXACT") ? atoi(getenv("DSGB10_WIDE_EXACT")) : 0) & 66) == 66;
  if ((dec_fp4 & 4) || (wide_fp4 & (2 | 16)) || wide_woa_fp8_init) {
    const size_t o8r = ((wide_fp4 & (2 | 16)) || wide_woa_fp8_init || wx_o8_init) ? (size_t)R : (size_t)kDecodeRows;
    o8q = dalloc<uint8_t>(o8r * kQ);
    o8s = dalloc<uint8_t>(o8r * (kQ / 32));
  }
  if (wide_fp4 & 8) {
    y4q = dalloc<uint8_t>((size_t)R * (kDim / 2));
    y4s = dalloc<uint8_t>((size_t)R * (kDim / 32));
  }
  pack = dalloc<uint8_t>(ops::attn_pack_bytes(R, 2));
  // the index scans' key buffers: one group of kDecodeRows rows (wide64 steps run the indexer in groups)
  keys = dalloc<uint16_t>((size_t)kDecodeRows * kstride);
  bkeys = dalloc<uint16_t>((size_t)kDecodeRows * kstride / 8);
  for (int i = 0; i < kIdxSlots; ++i) {
    topk[i] = dalloc<int>((size_t)R * kIdxTopk);
    topkey[i] = dalloc<uint16_t>((size_t)R * kIdxTopk);
  }
  pool = dalloc<int>((size_t)R * kPoolBlocks);
  poolkey = dalloc<uint16_t>((size_t)R * kPoolBlocks);
  moe_ws = dalloc<uint8_t>(dsk::moe_workspace_bytes());
  if (const char* ep = getenv("DSGB10_L2_PERSIST_MB"); ep && atoi(ep) > 0) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.persistingL2CacheMaxSize > 0 &&
        prop.accessPolicyMaxWindowSize > 0) {
      const size_t req = (size_t)atoi(ep) << 20;
      const size_t pin = std::min(req, (size_t)prop.persistingL2CacheMaxSize);
      const size_t win = std::min(dsk::moe_workspace_bytes(), (size_t)prop.accessPolicyMaxWindowSize);
      if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin) == cudaSuccess) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = moe_ws;
        attr.accessPolicyWindow.num_bytes = win;
        attr.accessPolicyWindow.hitRatio = (win <= pin) ? 1.0f : (float)pin / (float)win;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess && rank == 0) {
          std::printf("model: DSGB10_L2_PERSIST_MB=%d -> pinned %.2f MiB persisting L2 on moe_ws (win=%.2f MiB, hit=%.2f)\n",
                      atoi(ep), pin / 1048576.0, win / 1048576.0, attr.accessPolicyWindow.hitRatio);
        }
      }
    }
  }
  moe_pws = dalloc<uint8_t>(std::max(dsk::moe_prefill_workspace_bytes(kMaxRows, kExperts), dsk::moe_rows_workspace_bytes()));  // wide64: moe_prefill's (exact wide: moe_rows')
  in_h = halloc<ops::StepIn>(ops::kInSlots);
  in_d = dalloc<ops::StepIn>(1);
  tok_d = in_d->tokens;
  pos_d = in_d->pos;
  in_ctr = dalloc<uint32_t>(1);
  fb = dalloc<int32_t>(kMaxRows);
  out_h = halloc<ops::SampleOut>(ops::kOutSlots);
  ctl_h = halloc<uint64_t>(2);
  ctl_h[0] = ctl_h[1] = 0;
  samp_ctr = dalloc<uint32_t>(1);
  dsml_state = dalloc<int32_t>(5 * kMaxUnits);  // fq: [4U..5U) the exact-session flags (guard_seed), 0 = off
  CUDA_CHECK(cudaMemset(dsml_state, 0xff, (size_t)4 * kMaxUnits * sizeof(int32_t)));
  CUDA_CHECK(cudaMemset(dsml_state + 4 * kMaxUnits, 0, (size_t)kMaxUnits * sizeof(int32_t)));
  for (auto& e : ev_beg) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_end) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_pf) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_mark) CUDA_CHECK(cudaEventCreate(&e));

  for (int e = 0; e < 2; ++e) {
    e_send[e] = halloc<uint8_t>(kEngramSegMax);
    e_off[e] = halloc<uint32_t>((size_t)R * kEngramCols);
  }
  e_done = halloc<uint64_t>(2);
  e_gath = dalloc<uint8_t>(kRanks * kEngramSegMax);
  e_xq = dalloc<uint8_t>((size_t)R * kEngramK);
  e_xs = dalloc<uint8_t>((size_t)R * kEngramK / 32);
  e_kv = dalloc<bf16>((size_t)R * kEngramN);
  e_part = dalloc<uint8_t>((size_t)R * kEngramPartBytes);
  e_pgath = dalloc<uint8_t>((size_t)kRanks * R * kEngramPartBytes);
  ids.resize((size_t)R * 2 * kEngramCols);

  // RAM reclaim P7: golden injection buffers only used in inject() -> lazy-allocated (+100 MiB GPU + 25 MiB host).
  inj_h = nullptr;
  inj_g = nullptr;
  CUDA_CHECK(cudaStreamSynchronize(st));
}

Model::Impl::~Impl() {
  for (int L = opt.first_layer; L < opt.n_layers; ++L) {
    const auto& m = lw[L].moe;
    if (m.c1.compact && m.s1) cudaFree(const_cast<uint8_t*>(m.s1));
    if (m.c3.compact && m.s3) cudaFree(const_cast<uint8_t*>(m.s3));
    if (m.c2.compact && m.s2) cudaFree(const_cast<uint8_t*>(m.s2));
  }
  loop::free_state(loop_st);
  for (int i = 0; i < loop::kCoreLayers; ++i) {
    if (loop_ring_kv0[i]) cudaFree(loop_ring_kv0[i]);
    if (loop_ring_sc0[i]) cudaFree(loop_ring_sc0[i]);
  }
  skip_ix_unregister(this);
  if (slot_last_hidden) cudaFree(slot_last_hidden);
  if (lgath) cudaFree(lgath);
  if (inj_g) cudaFree(inj_g);
  if (inj_h) cudaFreeHost(inj_h);
  for (auto& g : graphs) cudaGraphExecDestroy(g.second);
  for (auto& e : ev_pipe) if (e) cudaEventDestroy(e);
  if (ev_mh_fork) cudaEventDestroy(ev_mh_fork);
  if (ev_mh_done) cudaEventDestroy(ev_mh_done);
  if (smh) cudaStreamDestroy(smh);
  cudaStreamDestroy(sa);
  cudaStreamDestroy(sb);
}

void Model::Impl::dump(Sink* sink, int L, const char* name, int pos0, int R, const void* dev, size_t row_bytes) {
  sync();
  dump_buf.resize(R * row_bytes);
  CUDA_CHECK(cudaMemcpy(dump_buf.data(), dev, R * row_bytes, cudaMemcpyDeviceToHost));
  sink->tensor(L, name, pos0, R, dump_buf.data(), row_bytes);
}

// golden injection: rank 0's Sink::fill, all-gathered so every rank takes the same rows
void Model::Impl::inject(Sink* sink, int L, const char* name, int pos0, int R, void* dev, size_t row_bytes) {
  sync();
  if (!inj_h) inj_h = halloc<uint8_t>((size_t)kMaxRows * (kHcDim * 2 + kHc * 4));
  if (!inj_g) inj_g = dalloc<uint8_t>((size_t)kRanks * kMaxRows * (kHcDim * 2 + kHc * 4));
  if (rank == 0) sink->fill(L, name, pos0, R, inj_h, row_bytes);
  comm::allgather(ch, inj_h, inj_g, (size_t)R * row_bytes, st);
  CUDA_CHECK(cudaMemcpyAsync(dev, inj_g, (size_t)R * row_bytes, cudaMemcpyDeviceToDevice, st));
}

// ---- weights ----------------------------------------------------------------------------------

void Model::Impl::bind(dsw::WeightFile& wf, comm::Ring& ring) {
  ch = ring.dev();
  auto need = [&](const std::string& n, dsw::DType t, std::initializer_list<int64_t> shape) -> uint8_t* {
    const dsw::DeviceTensor& d = wf[n];
    if (d.dtype != t || d.ndim != (int)shape.size())
      die("weights: %s has dtype %s ndim %d", n.c_str(), dsw::dtype_name(d.dtype), d.ndim);
    int i = 0;
    for (int64_t s : shape) {
      if (s >= 0 && d.shape[i] != s)
        die("weights: %s dim %d is %lld, expected %lld", n.c_str(), i, (long long)d.shape[i], (long long)s);
      ++i;
    }
    return static_cast<uint8_t*>(d.data);
  };
  using dsw::DType;
  using dsw::Layout;
  // The kernels read tiled layouts (engine/kernels/README.md); a file from before version 2 (or a tensor
  // the converter leaves natural, e.g. Engram's wkv) is re-laid here.
  auto grow = [&](size_t bytes) {
    if (bytes <= scratch_bytes) return;
    sync();
    if (scratch) CUDA_CHECK(cudaFree(scratch));
    scratch = dalloc<uint8_t>(bytes);
    scratch_bytes = bytes;
  };
  auto layout = [&](const std::string& n) { return wf[n].layout; };
  auto tile8 = [&](const std::string& n, uint8_t* p, int N, int Kb, Layout want) {
    const Layout l = layout(n);
    if (l == want) return;
    if (l != Layout::Natural) die("weights: %s is %s, expected %s", n.c_str(), dsw::layout_name(l), dsw::layout_name(want));
    grow((size_t)N * Kb);
    dsk::tile_fp8(p, scratch, N, Kb, st);
    CUDA_CHECK(cudaMemcpyAsync(p, scratch, (size_t)N * Kb, cudaMemcpyDeviceToDevice, st));
  };
  auto tile4 = [&](const std::string& n, uint8_t* w, uint8_t* s, int N, int K) {
    const Layout l = layout(n + ".weight");
    if (l != layout(n + ".scale")) die("weights: %s values and scales differ in layout", n.c_str());
    if (l == Layout::L3) return;
    if (l != Layout::Natural) die("weights: %s is %s, expected L3", n.c_str(), dsw::layout_name(l));
    const size_t wb = (size_t)N * K / 2, sb = (size_t)N * K / 32;
    grow(wb + sb);
    dsk::tile_fp4(w, s, scratch, scratch + wb, N, K, st);
    CUDA_CHECK(cudaMemcpyAsync(w, scratch, wb, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(s, scratch + wb, sb, cudaMemcpyDeviceToDevice, st));
  };

  embed = reinterpret_cast<const bf16*>(need("embed.weight", DType::BF16, {kVocab, kDim}));
  norm_w = reinterpret_cast<const bf16*>(need("norm.weight", DType::BF16, {kDim}));
  {
    uint8_t* h = need("head.weight", DType::BF16, {kVocabPart, kDim});
    tile8("head.weight", h, kVocabPart, kDim * 2, Layout::L2);
    head = h;
  }
  float* hc_local = nullptr;
  double code_share = 0;  // the experts' scale codes: the share of 32-scale groups coded, summed over layers
  size_t code_bytes = 0;
  const bool compact_exc = getenv("DSGB10_MOE_COMPACT_EXC") && atoi(getenv("DSGB10_MOE_COMPACT_EXC")) != 0;
  size_t exc_bytes_total = 0, raw_scale_bytes_total = 0;
  uint8_t *exc_stage_h = nullptr, *exc_stage_d = nullptr;
  size_t exc_stage_cap = 0;
  auto pread_aligned = [](int fd, uint8_t* dst, size_t n, uint64_t off) {
    while (n) {
      const ssize_t r = ::pread(fd, dst, n, static_cast<off_t>(off));
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) die("model: pread(%zu at %llu): %s", n, (unsigned long long)off, r ? std::strerror(errno) : "EOF");
      dst += r;
      off += (uint64_t)r;
      n -= (size_t)r;
    }
  };
  auto load_scale_for_compact = [&](const std::string& name, int N, int KB) -> const uint8_t* {
    const dsw::DeviceTensor* t = wf.find(name);
    if (!t) die("weights: no tensor %s", name.c_str());
    if (t->dtype != DType::F8_E8M0 || t->ndim != 3 ||
        t->shape[0] != kExperts || t->shape[1] != N || t->shape[2] != KB)
      die("weights: %s bad shape/dtype for compact exc", name.c_str());
    if (t->data) return static_cast<const uint8_t*>(t->data);
    if (t->layout != Layout::L3)
      die("weights: %s unloaded with layout %s (expected L3)", name.c_str(), dsw::layout_name(t->layout));
    const int fd = wf.fd();
    if (fd < 0) die("weights: %s unloaded and file fd unavailable", name.c_str());
    const size_t aligned = (size_t)dsw::align_up(t->bytes);
    if (t->file_offset + aligned > wf.header().file_bytes)
      die("weights: %s extent past EOF (%llu + %zu > %llu)", name.c_str(),
          (unsigned long long)t->file_offset, aligned, (unsigned long long)wf.header().file_bytes);
    if (aligned > exc_stage_cap) {
      sync();
      if (exc_stage_h) std::free(exc_stage_h);
      if (exc_stage_d) CUDA_CHECK(cudaFree(exc_stage_d));
      void* hp = nullptr;
      if (posix_memalign(&hp, dsw::kAlign, aligned) != 0 || !hp)
        die("model: posix_memalign(%zu) failed", aligned);
      exc_stage_h = static_cast<uint8_t*>(hp);
      exc_stage_d = dalloc<uint8_t>(aligned);
      exc_stage_cap = aligned;
    }
    pread_aligned(fd, exc_stage_h, aligned, t->file_offset);
    CUDA_CHECK(cudaMemcpyAsync(exc_stage_d, exc_stage_h, t->bytes, cudaMemcpyHostToDevice, st));
    return exc_stage_d;
  };
  for (int L = opt.first_layer; L < opt.n_layers; ++L) {
    LayerW& w = lw[L];
    const std::string p = "layers." + std::to_string(L) + ".";
    auto f8 = [&](const std::string& n, int N, int K, const uint8_t** W, const uint8_t** S) {
      uint8_t* wp = need(p + n + ".weight", DType::F8_E4M3, {N, K});
      *S = need(p + n + ".scale", DType::F8_E8M0, {(N + 31) / 32, K / 32});
      tile8(p + n + ".weight", wp, N, K, Layout::L1);
      *W = wp;
    };
    f8("attn.wq_a", kQaPart, kDim, &w.wqa, &w.sqa);
    f8("attn.wkv", kKvPart, kDim, &w.wkv, &w.skv);
    f8("attn.wq_b", kQ, kQLora, &w.wqb, &w.sqb);
    f8("attn.wo_a", kOPart, kWoaK, &w.woa, &w.soa);
    f8("attn.wo_b", kDim, kOPart, &w.wob, &w.sob);
    w.q_norm = reinterpret_cast<const bf16*>(need(p + "attn.q_norm.weight", DType::BF16, {kQLora}));
    w.kv_norm = reinterpret_cast<const bf16*>(need(p + "attn.kv_norm.weight", DType::BF16, {kHead}));
    w.attn_norm = reinterpret_cast<const bf16*>(need(p + "attn_norm.weight", DType::BF16, {kDim}));
    w.ffn_norm = reinterpret_cast<const bf16*>(need(p + "ffn_norm.weight", DType::BF16, {kDim}));
    w.sink = reinterpret_cast<const float*>(need(p + "attn.attn_sink", DType::F32, {kHeads}));
    if (kv_src(L)) {
      // version 1 holds the whole compressor on every rank; this rank projects rows [128r, +128)
      const std::string c = p + "attn.compressor.";
      const dsw::DeviceTensor& t = wf[c + "wkv.weight"];
      const int64_t rows = t.shape[0];
      if (rows != kHead && rows != kCompPart) die("weights: %swkv.weight has %lld rows", c.c_str(), (long long)rows);
      const size_t off = rows == kHead ? (size_t)kCompPart * rank * kDim : 0;
      w.c_wkv = reinterpret_cast<const bf16*>(need(c + "wkv.weight", DType::BF16, {rows, kDim})) + off;
      if (ratio_of(L) > 1)
        w.c_wgate = reinterpret_cast<const bf16*>(need(c + "wgate.weight", DType::BF16, {rows, kDim})) + off;
      w.c_norm = reinterpret_cast<const bf16*>(need(c + "norm.weight", DType::BF16, {kHead}));
      w.c_wk = reinterpret_cast<const bf16*>(need(p + "attn.indexer.wk.weight", DType::BF16, {kIdxDim, kHead}));
      w.c_knorm = reinterpret_cast<const bf16*>(need(p + "attn.indexer.k_norm.weight", DType::BF16, {kIdxDim}));
    }
    if (idx_src(L)) {
      f8("attn.indexer.wq_b", kIdxQ, kQLora, &w.ix_wqb, &w.ix_sqb);
      w.ix_wproj = reinterpret_cast<const bf16*>(need(p + "attn.indexer.weights_proj.weight", DType::BF16, {kIdxHeads, kDim}));
    }
    {
      // replicated: all 384 router logits on every rank cost 2.9 MB more reads per layer than this
      // rank's 96 rows, less than their all-gather on the critical path (the tiles of 8 rows concatenate)
      uint8_t* g = need(p + "ffn.gate.weight", DType::BF16, {kGatePart, kDim});
      tile8(p + "ffn.gate.weight", g, kGatePart, kDim * 2, Layout::L2);
      w.gate = dalloc<uint8_t>((size_t)kExperts * kDim * 2);
      comm::allgather(ch, g, w.gate, (size_t)kGatePart * kDim * 2, st);
      if (dec_gate == 1 && L >= 2 && L < kLayers - 1) {
        w.gate_8 = dalloc<uint8_t>((size_t)kExperts * kDim);
        w.gate_8s = dalloc<uint8_t>((size_t)(kExperts / 32) * (kDim / 32));
        dsk::quant_bf16_l2_to_fp8_l1(w.gate, w.gate_8, w.gate_8s, kExperts, kDim, st);
      }
      w.gate_bias = reinterpret_cast<const float*>(need(p + "ffn.gate.bias", DType::F32, {kExperts}));
      if (const dsw::DeviceTensor* vl = wf.find(p + "ffn.gate.bias_vl"))  // vision (prefill of image spans only)
        if (vl->dtype == DType::F32 && vl->ndim == 1 && vl->shape[0] == kExperts)
          w.gate_bias_vl = reinterpret_cast<const float*>(vl->data);
    }
    {
      dsk::MoeWeights& m = w.moe;
      const std::string e = p + "ffn.experts.";
      uint8_t* w1 = need(e + "w1.weight", DType::E2M1X2, {kExperts, kInterPart, kDim / 2});
      uint8_t* w3 = need(e + "w3.weight", DType::E2M1X2, {kExperts, kInterPart, kDim / 2});
      uint8_t* w2 = need(e + "w2.weight", DType::E2M1X2, {kExperts, kDim, kInterPart / 2});
      const size_t n13 = dsk::scale_code_words(kExperts, kInterPart, kDim / 32);
      const size_t n2 = dsk::scale_code_words(kExperts, kDim, kInterPart / 32);
      uint32_t* code = dalloc<uint32_t>(2 * n13 + n2);
      int b1, b3, b2;
      if (compact_exc) {
        auto check_or_tile = [&](const std::string& nm, uint8_t* wp, int N, int K) {
          const dsw::DeviceTensor* ts = wf.find(nm + ".scale");
          if (ts && ts->data) {
            tile4(nm, wp, static_cast<uint8_t*>(ts->data), N, K);
          } else if (layout(nm + ".weight") != Layout::L3) {
            die("weights: %s.weight is %s with unloaded scale (expected L3)", nm.c_str(),
                dsw::layout_name(layout(nm + ".weight")));
          }
        };
        check_or_tile(e + "w1", w1, kExperts * kInterPart, kDim);
        check_or_tile(e + "w3", w3, kExperts * kInterPart, kDim);
        check_or_tile(e + "w2", w2, kExperts * kDim, kInterPart);
        uint8_t *exc1 = nullptr, *exc3 = nullptr, *exc2 = nullptr;
        size_t eb1 = 0, eb3 = 0, eb2 = 0;
        const uint8_t* s1_src = load_scale_for_compact(e + "w1.scale", kInterPart, kDim / 32);
        code_share += dsk::scale_code_compact(s1_src, kExperts, kInterPart, kDim / 32, code, &b1, &exc1, &eb1, st) / 3;
        const uint8_t* s3_src = load_scale_for_compact(e + "w3.scale", kInterPart, kDim / 32);
        code_share += dsk::scale_code_compact(s3_src, kExperts, kInterPart, kDim / 32, code + n13, &b3, &exc3, &eb3, st) / 3;
        const uint8_t* s2_src = load_scale_for_compact(e + "w2.scale", kDim, kInterPart / 32);
        code_share += dsk::scale_code_compact(s2_src, kExperts, kDim, kInterPart / 32, code + 2 * n13, &b2, &exc2, &eb2, st) / 3;
        m.w1 = w1, m.s1 = exc1, m.w3 = w3, m.s3 = exc3, m.w2 = w2, m.s2 = exc2;
        m.c1 = {code, (uint32_t)b1 * 0x01010101u, 1u};
        m.c3 = {code + n13, (uint32_t)b3 * 0x01010101u, 1u};
        m.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u, 1u};
        exc_bytes_total += eb1 + eb3 + eb2;
        raw_scale_bytes_total += 2 * (size_t)kExperts * kInterPart * (kDim / 32) + (size_t)kExperts * kDim * (kInterPart / 32);
      } else {
        uint8_t* s1 = need(e + "w1.scale", DType::F8_E8M0, {kExperts, kInterPart, kDim / 32});
        uint8_t* s3 = need(e + "w3.scale", DType::F8_E8M0, {kExperts, kInterPart, kDim / 32});
        uint8_t* s2 = need(e + "w2.scale", DType::F8_E8M0, {kExperts, kDim, kInterPart / 32});
        tile4(e + "w1", w1, s1, kExperts * kInterPart, kDim);
        tile4(e + "w3", w3, s3, kExperts * kInterPart, kDim);
        tile4(e + "w2", w2, s2, kExperts * kDim, kInterPart);
        m.w1 = w1, m.s1 = s1, m.w3 = w3, m.s3 = s3, m.w2 = w2, m.s2 = s2;
        // the scales' 1-bit codes (dsk::scale_code), which the decode and prefill MoE kernels read; the codes'
        // raw groups read the scales themselves, which stay
        code_share += dsk::scale_code(s1, kExperts, kInterPart, kDim / 32, code, &b1, st) / 3;  // as many groups each
        code_share += dsk::scale_code(s3, kExperts, kInterPart, kDim / 32, code + n13, &b3, st) / 3;
        code_share += dsk::scale_code(s2, kExperts, kDim, kInterPart / 32, code + 2 * n13, &b2, st) / 3;
        m.c1 = {code, (uint32_t)b1 * 0x01010101u};
        m.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
        m.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
      }
      code_bytes += (2 * n13 + n2) * 4;
      f8("ffn.shared_experts.w1", kInterPart, kDim, &m.sh_w1, &m.sh_s1);
      f8("ffn.shared_experts.w3", kInterPart, kDim, &m.sh_w3, &m.sh_s3);
      f8("ffn.shared_experts.w2", kDim, kInterPart, &m.sh_w2, &m.sh_s2);
      auto mk_fp4 = [&](const uint8_t* W8, const uint8_t* S8, int N, int K, const uint8_t** W4, const uint8_t** S4,
                        bool norm_ties = false) {
        uint8_t* qw = dalloc<uint8_t>((size_t)N * K / 2);
        uint8_t* qs = dalloc<uint8_t>((size_t)N * K / 32);
        dsk::quant_fp8_to_mxf4_l3(W8, S8, qw, qs, N, K, st, norm_ties);
        *W4 = qw;
        *S4 = qs;
      };
      const int fp4_skip = getenv("DSGB10_DEC_FP4_SKIP") ? atoi(getenv("DSGB10_DEC_FP4_SKIP")) : 0;
      const bool fp4_layer = (L >= fp4_skip) && (fp4_skip < 2 || L < kLayers - 1);
      if (fp4_layer && (dec_fp4 & 1)) {
        mk_fp4(m.sh_w1, m.sh_s1, kInterPart, kDim, &m.sh_w1_4, &m.sh_s1_4);
        mk_fp4(m.sh_w3, m.sh_s3, kInterPart, kDim, &m.sh_w3_4, &m.sh_s3_4);
        mk_fp4(m.sh_w2, m.sh_s2, kDim, kInterPart, &m.sh_w2_4, &m.sh_s2_4);
        const size_t sn13 = dsk::scale_code_words(1, kInterPart, kDim / 32);
        const size_t sn2 = dsk::scale_code_words(1, kDim, kInterPart / 32);
        uint32_t* scode = dalloc<uint32_t>(2 * sn13 + sn2);
        int sb1, sb3, sb2;
        dsk::scale_code(m.sh_s1_4, 1, kInterPart, kDim / 32, scode, &sb1, st);
        dsk::scale_code(m.sh_s3_4, 1, kInterPart, kDim / 32, scode + sn13, &sb3, st);
        dsk::scale_code(m.sh_s2_4, 1, kDim, kInterPart / 32, scode + 2 * sn13, &sb2, st);
        m.sh_c1 = {scode, (uint32_t)sb1 * 0x01010101u};
        m.sh_c3 = {scode + sn13, (uint32_t)sb3 * 0x01010101u};
        m.sh_c2 = {scode + 2 * sn13, (uint32_t)sb2 * 0x01010101u};
      }
      if (fp4_layer && (dec_fp4 & 2)) mk_fp4(w.wob, w.sob, kDim, kOPart, &w.wob_4, &w.sob_4, wob_norm_ties(L));
      if (fp4_layer && (dec_fp4 & 4)) mk_fp4(w.woa, w.soa, kOPart, kWoaK, &w.woa_4, &w.soa_4);
      if (fp4_layer && (dec_fp4 & 8)) mk_fp4(w.wqb, w.sqb, kQ, kQLora, &w.wqb_4, &w.sqb_4);
    }
    // mHC: version 1 splits hc_fn by rows (6 of 24), version 2 by columns (rank r: [5120r, +5120));
    // either way every rank gets the whole projection.
    for (int h = 0; h < 2; ++h) {
      const std::string n = p + (h ? "hc_ffn_" : "hc_attn_");
      const dsw::DeviceTensor& t = wf[n + "fn"];
      const bool by_rows = t.shape[0] == kMix / kRanks;
      const float* local = reinterpret_cast<const float*>(
          need(n + "fn", DType::F32, {by_rows ? kMix / kRanks : kMix, by_rows ? kHcDim : kDim}));
      w.hc_fn[h] = dalloc<float>((size_t)kMix * kHcDim);
      const size_t bytes = (size_t)kMix * kHcDim * 4 / kRanks;
      if (by_rows) {
        comm::allgather(ch, local, w.hc_fn[h], bytes, st);
      } else {
        if (!hc_local) hc_local = dalloc<float>((size_t)kMix * kHcDim);
        comm::allgather(ch, local, hc_local, bytes, st);
        for (int r = 0; r < kRanks; ++r)
          CUDA_CHECK(cudaMemcpy2DAsync(w.hc_fn[h] + (size_t)kDim * r, (size_t)kHcDim * 4, hc_local + (size_t)kMix * kDim * r,
                                       (size_t)kDim * 4, (size_t)kDim * 4, kMix, cudaMemcpyDeviceToDevice, st));
      }
      w.hc_base[h] = reinterpret_cast<const float*>(need(n + "base", DType::F32, {kMix}));
      w.hc_scale[h] = reinterpret_cast<const float*>(need(n + "scale", DType::F32, {3}));
    }
    if (engram_layer(L)) {
      uint8_t* ew = need(p + "engram.wkv.weight", DType::F8_E4M3, {kEngramN, kEngramK});
      w.e_skv = need(p + "engram.wkv.scale", DType::F8_E8M0, {kEngramN / 32, kEngramK / 32});
      tile8(p + "engram.wkv.weight", ew, kEngramN, kEngramK, Layout::L1);
      w.e_wkv = ew;
      const bf16* qw = reinterpret_cast<const bf16*>(need(p + "engram.q_weight", DType::BF16, {kHc, kDim}));
      const bf16* kw = reinterpret_cast<const bf16*>(need(p + "engram.k_weight", DType::BF16, {kHc, kDim}));
      w.e_w = dalloc<float>((size_t)kHc * kDim);
      ops::mul_bf16(qw, kw, w.e_w, kHc * kDim, st);
    }
  }
  sync();
  if (scratch) CUDA_CHECK(cudaFree(scratch));
  scratch = nullptr;
  scratch_bytes = 0;
  if (hc_local) CUDA_CHECK(cudaFree(hc_local));
  if (exc_stage_d) CUDA_CHECK(cudaFree(exc_stage_d));
  if (exc_stage_h) std::free(exc_stage_h);
  if (opt.n_layers > opt.first_layer) {
    std::printf("moe: the experts' scale codes, %.1f MiB: %.2f %% of their 32-scale groups coded\n", code_bytes / 1048576.0,
                100 * code_share / (opt.n_layers - opt.first_layer));
    if (compact_exc) {
      const double saved_gib = raw_scale_bytes_total > exc_bytes_total
                                   ? (double)(raw_scale_bytes_total - exc_bytes_total) / 1073741824.0
                                   : 0.0;
      std::printf("moe: DSGB10_MOE_COMPACT_EXC=1: compact exception scales %.1f MiB "
                  "(saved %.3f GiB vs %.3f GiB raw s1/s3/s2; 0-ULP GPU-verified)\n",
                  exc_bytes_total / 1048576.0, saved_gib, raw_scale_bytes_total / 1073741824.0);
    }
  }
  if (const char* ld = getenv("DSGB10_LOOP_ADAPTER")) {
    if (*ld && loop::load(loop_st, ld, rank, kRanks)) {
      loop::ensure_scratch(loop_st, 8192 + 16);
      for (int i = 0; i < loop::kCoreLayers; ++i) {
        loop_ring_kv0[i] = dalloc<uint8_t>(nslots * kRingKvBytes);
        loop_ring_sc0[i] = dalloc<uint8_t>(nslots * kRingScBytes);
        CUDA_CHECK(cudaMemset(loop_ring_kv0[i], 0, nslots * kRingKvBytes));
        CUDA_CHECK(cudaMemset(loop_ring_sc0[i], 0, nslots * kRingScBytes));
        loop_ring_kv[i] = loop_ring_kv0[i] + cur_slot * kRingKvBytes;
        loop_ring_sc[i] = loop_ring_sc0[i] + cur_slot * kRingScBytes;
      }
    }
  }
  bound = true;
}

// The head's coding: made beside the head, decoded and compared with it in full, then copied over it (the
// weight file's arena cannot give back the rest of the slot). Every reader moves at once: the head GEMVs
// here and in prefill.cu by head_coded, DSpark's bf16 head by spec_head_coded (its FP8 copy, made in bind_spec, is
// not touched). No step graph may hold the raw head's GEMV yet.
size_t Model::Impl::code_head(int* raw_tiles) {
  if (!bound || head_coded) die("model: code_head before bind, or twice");
  if (!graphs.empty()) die("model: code_head after a step was captured");
  sync();
  size_t bytes = 0;
  int raw = 0;
  uint8_t* x = dsk::bf16x_encode(head, kVocabPart, kDim, &bytes, &raw, st);
  if (const uint64_t bad = dsk::bf16x_check(x, head, kVocabPart, kDim, st))
    die("model: the coded head decodes wrong in %llu places", (unsigned long long)bad);
  if (raw_tiles) *raw_tiles = raw;
  if (bytes < (size_t)kVocabPart * kDim * 2) {
    CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(head), x, bytes, cudaMemcpyDeviceToDevice, st));
    head_coded = true;
  }
  sync();
  CUDA_CHECK(cudaFree(x));
  if (head_coded && spec) spec_head_coded();
  return head_coded ? bytes : 0;
}

// ---- session slots ----------------------------------------------------------------------------

void Model::Impl::use_slot(int s) {
  if (s < 0 || s >= nslots) die("model: slot %d of %d", s, nslots);
  const int u = unit_of[s];
  if (u != cur_unit) hist.swap(hists[cur_unit]), hist.swap(hists[u]);  // Engram's history: slot s's
  cur_slot = s, cur_unit = u;
  for (int L = 0; L < kLayers; ++L) ring_kv[L] = ring_kv0[L] + s * kRingKvBytes, ring_sc[L] = ring_sc0[L] + s * kRingScBytes;
  if (loop_st.loaded)
    for (int i = 0; i < loop::kCoreLayers; ++i)
      loop_ring_kv[i] = loop_ring_kv0[i] + s * kRingKvBytes, loop_ring_sc[i] = loop_ring_sc0[i] + s * kRingScBytes;
  for (int k = 0; k < kKvSlots; ++k) kvs[k] = kvs0[k].at(u, s);
  spec_use_slot(s);  // the draft module's windows, once bound
}

attn::Window Model::Impl::step_win(int L) const {
  const bool lp1 = loop_pass >= 1 && L >= loop::kCoreStart && L < loop::kCoreEnd && loop_ring_kv0[L - loop::kCoreStart];
  attn::Window w{lp1 ? loop_ring_kv0[L - loop::kCoreStart] : ring_kv0[L],
                 lp1 ? loop_ring_sc0[L - loop::kCoreStart] : ring_sc0[L]};
  if (nslots > 1) w.slot = in_d->raw_slot, w.kv_stride = kRingKvBytes, w.sc_stride = kRingScBytes;
  return w;
}

attn::Compressed Model::Impl::step_ckv(int k) const {
  attn::Compressed c = kvs0[k].compressed();
  if (nunits > 1) c.slot = in_d->slot, c.kv_stride = kvs0[k].ckv_stride(), c.sc_stride = kvs0[k].csc_stride();
  return c;
}

attn::IndexKeys Model::Impl::step_keys(int k) const {
  attn::IndexKeys ik = kvs0[k].keys();
  if (nunits > 1) ik.slot = in_d->slot, ik.k_stride = kvs0[k].ik_stride(), ik.sc_stride = kvs0[k].iksc_stride();
  return ik;
}

attn::CompressorCarry Model::Impl::step_carry(int k) const {
  attn::CompressorCarry c{kvs0[k].carry_kv, kvs0[k].carry_sc};
  if (nslots > 1) c.slot = in_d->raw_slot, c.stride = KvSrc::kCarryStride;
  return c;
}

// ---- Engram -----------------------------------------------------------------------------------

// Host side, once a step's tokens are known: hash the rows' n-grams and ask the store for this rank's
// records of both Engram layers (completion seqs seq[0], seq[1]); the GPU waits for them only when it
// reaches layer 1 / 14.
void Model::Impl::engram_prepare(int pos0, int R, const uint64_t seq[2]) {
  engram::hash_positions(*emap, hist.data(), nullptr, pos0, R, ids.data());
  engram_submit(R, seq);
}

void Model::Impl::engram_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot, const uint64_t seq[2],
                              int pad_to) {
  for (int r = 0; r < R; ++r) {
    std::vector<int32_t>& h = hist_of(slot[r]);
    if ((int)h.size() < pos[r]) die("model: slot %d's history ends at %zu, a row at %d", slot[r], h.size(), pos[r]);
    h.resize(pos[r]);
    h.push_back(tok[r]);
  }
  for (int r0 = 0, r1; r0 < R; r0 = r1) {  // a session's rows: consecutive positions of one slot
    for (r1 = r0 + 1; r1 < R && slot[r1] == slot[r0] && pos[r1] == pos[r1 - 1] + 1;) ++r1;
    engram::hash_positions(*emap, hist_of(slot[r0]).data(), nullptr, pos[r0], r1 - r0,
                           ids.data() + (size_t)r0 * 2 * kEngramCols);
  }
  // wide64: a wide bucket's pad rows look up row R - 1's n-grams again, so that the gathered segments and offsets
  // are the bucket's (the captured body's engram_seg) and the pad rows compute row R - 1's values
  for (int r = R; r < pad_to; ++r)
    std::copy(ids.begin() + (size_t)(R - 1) * 2 * kEngramCols, ids.begin() + (size_t)R * 2 * kEngramCols,
              ids.begin() + (size_t)r * 2 * kEngramCols);
  engram_submit(std::max(R, pad_to), seq);
}

void Model::Impl::engram_submit(int R, const uint64_t seq[2]) {
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, ids.data(), R);
    for (int i = 0; i < R * kEngramCols; ++i)
      e_off[e][i] = (uint32_t)(cm.owner[i] * engram_seg(R) + (size_t)cm.index[i] * kEngramRow);
    engram::Request rq;
    rq.layer = e;
    rq.ids = ids.data();
    rq.n_pos = R;
    rq.out = e_send[e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&e_done[e]);
    rq.seq = seq[e];
    store->submit(rq);
  }
}

void Model::Impl::engram_apply(int L, int R) {
  const int e = engram_index(L);
  const LayerW& w = lw[L];
  ops::wait_seq(&e_done[e], &in_d->e_wait[e], st);
  comm::allgather(ch, e_send[e], e_gath, engram_seg(R), st);
  ops::engram_pack(e_gath, e_off[e], R, e_xq, e_xs, st);
  const int eg = R > kDecodeRows ? ((wide_exact() & 16) ? kDecodeRows : 0) : R > dsk::kLowRows && (r16_exact() & 16) ? dsk::kLowRows : 0;
  if (eg && R > kDecodeRows && (wide_exact() & 64)) {  // exact wide: the decode GEMV's sums, one read of the weights
    const dsk::Fp8Seg es{w.e_wkv, w.e_skv, e_kv, kEngramN};
    dsk::gemv_fp8_rows(e_xq, e_xs, R, &es, 1, kEngramK, c8k, st);
  } else if (eg) {  // exact: the decode GEMV in groups
    for (int r0 = 0; r0 < R; r0 += eg)
      dsk::gemv_fp8(e_xq + (size_t)r0 * kEngramK, e_xs + (size_t)r0 * (kEngramK / 32), std::min(eg, R - r0),
                    w.e_wkv, w.e_skv, kEngramN, kEngramK, e_kv + (size_t)r0 * kEngramN, c8k, st);
  } else if (R > kDecodeRows) {  // wide64
    const dsk::Fp8Seg es{w.e_wkv, w.e_skv, e_kv, kEngramN};
    dsk::gemm_fp8_p(e_xq, e_xs, R, &es, 1, kEngramK, st);
  } else {
    dsk::gemv_fp8(e_xq, e_xs, R, w.e_wkv, w.e_skv, kEngramN, kEngramK, e_kv, c8k, st);
  }
  ops::engram_partial(x, e_kv, w.e_w, rank, R, e_part, st);
  comm::allgather(ch, e_part, e_pgath, (size_t)R * kEngramPartBytes, st);
  ops::engram_combine(x, e_pgath, R, x, st);
}

// ---- attention --------------------------------------------------------------------------------

// The index scores and top-k (layer 20: also the candidate pool) in one launch, from the indexer's
// wq_b output iqpre and head weights wproj (both made by attention()). Every rank scans everything: the
// dense scans with index_dense, the Reindex layers' (layer 20's pool) with index_dense_blocks.
// wide64: a step of more than kDecodeRows rows scans in groups of kDecodeRows rows, in row order (each row's
// selection is what it is in any call: attn.h).
void Model::Impl::indexer(int L, int R, int ctx) {
  const int ratio = ratio_of(L), slot = idx_slot(L);
  const attn::IndexKeys ik0 = step_keys(kv_slot(kv_source(L)));
  for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
    const int m = std::min(kDecodeRows, R - r0);
    attn::IndexKeys ik = ik0;
    if (ik.slot) ik.slot += r0;
    const attn::IndexSel top{kIdxTopk, topk[slot] + (size_t)r0 * kIdxTopk, nullptr, kIdxTopk};
    const uint16_t* iq = U(iqpre) + (size_t)r0 * kIdxQ;
    const float* wp = wproj + (size_t)r0 * kIdxHeads;
    const attn::TreeDevMeta* tcur =
        (ops::tree_rt().cap_active && R <= kMaxSessRows) ? static_cast<const attn::TreeDevMeta*>(ops::tree_rt().cur) : nullptr;
    const int elide = attn_elide();
    if (reindex(L)) {
      if (tcur)
        attn::index_dense_blocks_tree(iq, wp, pos_d + r0, rope_yarn, m, ratio, ik, pool + (size_t)r0 * kPoolBlocks,
                                      kPoolBlocks, keys, kstride, top, dense_scratch, tcur, true, st, -1, elide);
      else if (elide & 3)
        attn::index_dense_blocks_elide(iq, wp, pos_d + r0, rope_yarn, m, ratio, ik, pool + (size_t)r0 * kPoolBlocks,
                                       kPoolBlocks, keys, kstride, top, dense_scratch, true, st, -1, elide);
      else
        attn::index_dense_blocks(iq, wp, pos_d + r0, rope_yarn, m, ratio, ik, pool + (size_t)r0 * kPoolBlocks,
                                 kPoolBlocks, keys, kstride, top, dense_scratch, true, st);
      continue;
    }
    const attn::IndexSel ps = L == 20 ? attn::IndexSel{kPoolBlocks, pool + (size_t)r0 * kPoolBlocks,
                                                       nullptr, kPoolBlocks}
                                      : attn::IndexSel{};
    if (tcur)
      attn::index_dense_tree(iq, wp, pos_d + r0, rope_yarn, m, ratio, ik, ctx / ratio, keys, kstride, bkeys, kstride / 8,
                             top, ps, dense_scratch, tcur, true, st, -1, elide);
    else if (elide & 2)
      attn::index_dense_elide(iq, wp, pos_d + r0, rope_yarn, m, ratio, ik, ctx / ratio, keys, kstride, bkeys,
                              kstride / 8, top, ps, dense_scratch, true, st, -1, elide);
    else
      attn::index_dense(iq, wp, pos_d + r0, rope_yarn, m, ratio, ik, ctx / ratio, keys, kstride, bkeys, kstride / 8,
                        top, ps, dense_scratch, true, st);
  }
}

// A sublayer's mixes, sinkhorn(hc_fn . stream), are needed only by its own hc_post (post, comb) and
// the next sublayer's collapse (pre), both in the all-reduce ending it: each rank projects its copy of
// the stream (columns [5120 rank, +5120)) on the side stream, and the partial sums are summed across
// the ranks there too, off the critical path: riding the attention's all-gather (ops::mix_ranks then
// makes the mixes), or by a small collective of their own during the FFN (ops::mix_allreduce: the FFN
// has no collective before its all-reduce).
void Model::Impl::project(const bf16* stream, int L, int h, int R) {
  fork(sa);
  attn::hc_project(U(stream), R, lw[L].hc_fn[h], kDim * rank, kDim * (rank + 1), hc_chunks, false, sa);
}

// On entry yraw holds hc_pre(x, pre_mix) before attn_norm (the previous FFN's allreduce_hc made it).
// The attention's mix partials ride its all-gather instead (allgather_attn_mix), which comes early enough
// for the mixes to be worked out on the side stream (ops::mix_ranks) before its all-reduce needs them.
// W38_4_FUSED_AR_MHC_MODEL_ATTN_TOP: cross-sublayer handoff when DSGB10_FUSED_AR_MHC=1 (default 0)
namespace {
thread_local int g_w38_ffn_normed_layer = -1;
thread_local int g_w38_attn_normed_layer = -1;
thread_local bool g_w38_inj_active = false;
}  // namespace

void Model::Impl::attention(int L, int R, int ctx, bool dumps, bool sub_in, Sink* sink, int pos0) {
  const bool attn_norm_done = (g_w38_attn_normed_layer == L);
  g_w38_attn_normed_layer = -1;
  const LayerW& w = lw[L];
  project(x, L, 0, R);
  // attn_norm + wq_a + wkv of this rank in one launch (CTA 0 also writes the normed input y);
  // the compressor's slice, then all into the full rows by one fused all-gather
  const int ncomp = kv_src(L) ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  bf16* pqa = reinterpret_cast<bf16*>(pack);
  bf16* pkv = pqa + (size_t)R * kQaPart;
  float* pck = reinterpret_cast<float*>(pkv + (size_t)R * kKvPart);
  float* pcs = pck + (size_t)R * kCompPart;
  const dsk::Fp8Seg seg[2] = {{w.wqa, w.sqa, pqa, kQaPart}, {w.wkv, w.skv, pkv, kKvPart}};
  const bool wide = R > kDecodeRows;  // wide64 (docs/wide64.md): the prefill GEMMs
  const int wx = wide ? wide_exact() : 0;
  const int lx = R > dsk::kLowRows && !wide ? r16_exact() : 0;
  if (lx & 1) {  // exact: the fused kernels of a step of at most 8 rows, in two groups
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows) {
      const dsk::Fp8Seg g[2] = {{w.wqa, w.sqa, pqa + (size_t)r0 * kQaPart, kQaPart}, {w.wkv, w.skv, pkv + (size_t)r0 * kKvPart, kKvPart}};
      dsk::gemv_fp8_norm(yraw + (size_t)r0 * kDim, w.attn_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), g, 2, kDim, c8k, st,
                         y + (size_t)r0 * kDim);
    }
  } else if ((wx & 65) == 65) {  // exact wide: the 16-row GEMV's sums, one read of the weights
    if (!attn_norm_done) dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(c8k, R));
    dsk::gemv_fp8_rows(yq, ys, R, seg, 2, kDim, c8k, st);
  } else if (wx & 1) {  // exact: the 16-row GEMV in groups
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const dsk::Fp8Seg g[2] = {{w.wqa, w.sqa, pqa + (size_t)r0 * kQaPart, kQaPart}, {w.wkv, w.skv, pkv + (size_t)r0 * kKvPart, kKvPart}};
      dsk::gemv_fp8_multi(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), std::min(kDecodeRows, R - r0), g, 2, kDim, c8k, st);
    }
  } else if (wide) {
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(c8k, R));
    static const bool qa_small = !getenv("DSGB10_QA_SMALL_TILE") || atoi(getenv("DSGB10_QA_SMALL_TILE")) != 0;
    dsk::gemm_fp8_p(yq, ys, R, seg, 2, kDim, st, qa_small);
  } else if (attn_norm_done) {  // W41_FUSED_AR_MHC_ATTN_GEMV (R=1..16 strict 0-ULP)
    dsk::gemv_fp8_multi(yq, ys, R, seg, 2, kDim, c8k, st);
  } else if (R > dsk::kLowRows && unfused16()) {  // night: 9..16 rows: norm once, then the plain r16 GEMV (same bits)
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(c8k, R));
    dsk::gemv_fp8_multi(yq, ys, R, seg, 2, kDim, c8k, st);  // c8k: the fused call's split-K, same bits
  } else {
    dsk::gemv_fp8_norm(yraw, w.attn_norm, kNormEps, R, seg, 2, kDim, c8k, st, y);
  }
  if (dumps) dump(sink, L, "attn_in", pos0, R, y, kDim * 2);
  if (ncomp) {  // this rank's 128 rows of the compressor's wkv (and wgate)
    if (wide && !(wx & 16)) {
      // Wave 10B: single-read BF16 GEMM over all R rows instead of 24x 16-row GEMV re-reads (100% lossless)
      dsk::gemm_bf16_rows_p(y, R, kDim, U(w.c_wkv), ncomp == 2 ? U(w.c_wgate) : nullptr, kCompPart,
                            ncomp * kCompPart, pck, ncomp == 2 ? pcs : nullptr, ratio_of(L) == 1, st);
    } else {
      const attn::CompressorWeights cw{ratio_of(L), U(w.c_wkv), U(w.c_wgate), nullptr, nullptr, nullptr};
      for (int r0 = 0; r0 < R; r0 += kDecodeRows)  // attn's rows per call (wide64: groups)
        attn::compressor_project_rows(U(y) + (size_t)r0 * kDim, cw, 0, kCompPart, pck + (size_t)r0 * kCompPart,
                                      pcs + (size_t)r0 * kCompPart, std::min(kDecodeRows, R - r0), true, st);
    }
  }
  static const bool d04_skip_idx = !getenv("DSGB10_D04_SKIP_IDX") || atoi(getenv("DSGB10_D04_SKIP_IDX")) != 0;
  const int idx_skip_lim = (d04_skip_idx && !dumps && idx_src(L)) ? (kIdxTopk * ratio_of(L)) : 0;
  const uint8_t* sk_ix =
      (mh_on && !dumps && idx_src(L) && (attn_elide() & 32)) ? skip_ix_ptr_for(this, ratio_of(L)) : nullptr;
  if (idx_src(L)) {  // the indexer's head weights need only y
    fork(sb);
    if (sk_ix)
      attn::gemv_bf16_elide(U(y), R, kDim, U(w.ix_wproj), nullptr, kIdxHeads, kIdxHeads, wproj, nullptr, true, sb,
                            sk_ix);
    else
      attn::gemv_bf16_skip(U(y), R, kDim, U(w.ix_wproj), nullptr, kIdxHeads, kIdxHeads, wproj, nullptr, true, sb,
                           idx_skip_lim ? pos_d : nullptr, idx_skip_lim);
  }
  l2pf(2, L, R);
  join(sa);  // the mix partials
  ops::allgather_attn_mix(ch, pack, R, ncomp, hc_chunks, attn::hc_chunks(0, kDim), qa, kvx, ckvf, cscf, amix, st);
  fork(sa);
  ops::mix_ranks(amix, R, w.hc_scale[0], w.hc_base[0], a_pre, a_post, a_comb, sa);
  const loop::LayerLoRA* ll = active_loop_lora(L);
  if (ll) {
    loop::lora_add_bf16(qa, y, ll->wq_a, loop_st.lora_mid, R, st);
    loop::lora_add_bf16(kvx, y, ll->wkv, loop_st.lora_mid, R, st);
  }
  // window KV and compressed KV on the side; q_norm + wq_b (+ the indexer's wq_b) in one launch
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  const attn::Window win = step_win(L);
  fork(sb);
  const attn::TreeDevMeta* tcur_a =
      (ops::tree_rt().cap_active && R <= kMaxSessRows) ? static_cast<const attn::TreeDevMeta*>(ops::tree_rt().cur) : nullptr;
  if (tcur_a)
    attn::kv_write_tree(U(kvx), U(w.kv_norm), pos_d, tab, win, nullptr, R, tcur_a, sb, nullptr);
  else
    attn::kv_write(U(kvx), U(w.kv_norm), pos_d, tab, win, nullptr, R, sb, R > kDecodeRows ? &in_d->rows : nullptr);
  if (ncomp) {
    const int k = kv_slot(L);
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    // the carry keeps a call's last 16 rows: wide64 steps emit in groups of kDecodeRows rows, in row order (a
    // session split between two groups is two calls, as two steps)
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      attn::CompressorCarry ca = step_carry(k);
      attn::Compressed cc = step_ckv(k);
      attn::IndexKeys ck = step_keys(k);
      if (ca.slot) ca.slot += r0;
      if (cc.slot) cc.slot += r0;
      if (ck.slot) ck.slot += r0;
      if (tcur_a)
        attn::compressor_emit_tree(ckvf + (size_t)r0 * kHead, cscf + (size_t)r0 * kHead, pos_d + r0,
                                   std::min(kDecodeRows, R - r0), cw, ca, rope_yarn, cc, ck, tcur_a,
                                   k < 3 ? ops::tree_rt().ckv_save[k] : nullptr,
                                   k < 3 ? ops::tree_rt().csc_save[k] : nullptr, sb, nullptr, r0);
      else
        attn::compressor_emit(ckvf + (size_t)r0 * kHead, cscf + (size_t)r0 * kHead, pos_d + r0, std::min(kDecodeRows, R - r0),
                              cw, ca, rope_yarn, cc, ck, nullptr, 0, sb, R > kDecodeRows ? &in_d->rows : nullptr, r0);
    }
    if (mh_on && ncomp == 2 && R > kDecodeRows) spec_copy_save(k, R, sb);  // copy drafts (spec.h): for the carries
  }
  const dsk::Fp8Seg qseg[2] = {{w.wqb, w.sqb, q, kQ}, {w.ix_wqb, w.ix_sqb, iqpre, kIdxQ}};
  if (ll) {
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));
    if (wide) {
      dsk::gemm_fp8_p(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, st);
    } else {
      dsk::gemv_fp8(oq, os, R, w.wqb, w.sqb, kQ, kQLora, q, c8k, st);
      if (idx_src(L)) dsk::gemv_fp8(oq, os, R, w.ix_wqb, w.ix_sqb, kIdxQ, kQLora, iqpre, c8k, st);
    }
    loop::lora_add_bf16(q, o, ll->wq_b, loop_st.lora_mid, R, st);
  } else if (lx & 1) {
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows) {
      const dsk::Fp8Seg g[2] = {{w.wqb, w.sqb, q + (size_t)r0 * kQ, kQ}, {w.ix_wqb, w.ix_sqb, iqpre + (size_t)r0 * kIdxQ, kIdxQ}};
      if (sk_ix)
        dsk::gemv_fp8_norm_elide(qa + (size_t)r0 * kQLora, w.q_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), g,
                                 idx_src(L) ? 2 : 1, kQLora, c8k, st, nullptr, nullptr, nullptr, sk_ix);
      else
        dsk::gemv_fp8_norm(qa + (size_t)r0 * kQLora, w.q_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), g,
                           idx_src(L) ? 2 : 1, kQLora, c8k, st);
    }
  } else if ((wx & 65) == 65) {  // exact wide
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));
    dsk::GemvCfg cw = c8k;
    if ((target_mt2() & 128) && R > kDecodeRows && R <= 2 * kDecodeRows) cw.mt = 2;
    if (w.wqb_4) {
      dsk::gemv_mxf4_rows(oq, os, R, w.wqb_4, w.sqb_4, kQ, kQLora, q, dsk::GemvCfg{1, 2, 5}, st);
      if (idx_src(L)) {
        if (sk_ix) dsk::gemv_fp8_rows_elide(oq, os, R, &qseg[1], 1, kQLora, cw, st, sk_ix);
        else dsk::gemv_fp8_rows(oq, os, R, &qseg[1], 1, kQLora, cw, st);
      }
    } else {
      if (sk_ix) dsk::gemv_fp8_rows_elide(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, cw, st, sk_ix);
      else dsk::gemv_fp8_rows(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, cw, st);
    }
  } else if (wx & 1) {
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const dsk::Fp8Seg g[2] = {{w.wqb, w.sqb, q + (size_t)r0 * kQ, kQ}, {w.ix_wqb, w.ix_sqb, iqpre + (size_t)r0 * kIdxQ, kIdxQ}};
      if (sk_ix)
        dsk::gemv_fp8_multi_elide(oq + (size_t)r0 * kQLora, os + (size_t)r0 * (kQLora / 32),
                                  std::min(kDecodeRows, R - r0), g, idx_src(L) ? 2 : 1, kQLora, c8k, st, sk_ix);
      else
        dsk::gemv_fp8_multi(oq + (size_t)r0 * kQLora, os + (size_t)r0 * (kQLora / 32), std::min(kDecodeRows, R - r0), g,
                            idx_src(L) ? 2 : 1, kQLora, c8k, st);
    }
  } else if (wide && (wide_fp4 & 1) && w.wqb_4) {
    // Wave 10B: 1-read 160-thread RMSNorm(1280) fused directly with MXFP4-perm (and simultaneous FP8 on indexer layers)
    if (idx_src(L)) {
      uint8_t* q4 = reinterpret_cast<uint8_t*>(o);  // o [R][8192] bf16 is scratch before sparse_attn
      uint8_t* s4 = q4 + (((size_t)R * (kQLora / 2) + 255) & ~(size_t)255);
      dsk::rmsnorm_1280_mxf4(qa, w.q_norm, R, kNormEps, q4, s4, oq, os, st);
      const dsk::Fp8Seg iseg{w.ix_wqb, w.ix_sqb, iqpre, kIdxQ};
      dsk::gemm_fp8_p_skip(oq, os, R, &iseg, 1, kQLora, st, idx_skip_lim ? pos_d : nullptr, idx_skip_lim);
      dsk::gemm_mxf4_k64_p(q4, s4, R, w.wqb_4, w.sqb_4, kQ, kQLora, q, st);
    } else {
      dsk::rmsnorm_1280_mxf4(qa, w.q_norm, R, kNormEps, oq, os, nullptr, nullptr, st);
      dsk::gemm_mxf4_k64_p(oq, os, R, w.wqb_4, w.sqb_4, kQ, kQLora, q, st);
    }
  } else if (wide) {
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));
    dsk::gemm_fp8_p(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, st);
  } else if (R <= kDecodeRows && w.wqb_4) {
    dsk::GemvCfg cqb4{1, 2, 5};
    if (const int m = wqb_mt2_mode(); m && (m != 3 || R <= dsk::kLowRows)) cqb4 = (m == 2) ? dsk::GemvCfg{2, 1, 5, true, false, -1, -3} : dsk::GemvCfg{2, 1, 5};
    if (R <= dsk::kLowRows) {
      dsk::gemv_mxf4_norm(qa, w.q_norm, kNormEps, R, w.wqb_4, w.sqb_4, kQ, kQLora, q, cqb4, st,
                          idx_src(L) ? oq : nullptr, idx_src(L) ? os : nullptr);
    } else {
      dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, nullptr, oq, os, st, norm_nt(c8k, R));
      dsk::gemv_mxf4(oq, os, R, w.wqb_4, w.sqb_4, kQ, kQLora, q, cqb4, st);
    }
    if (idx_src(L)) {
      if (sk_ix)
        dsk::gemv_fp8_multi_elide(oq, os, R, &qseg[1], 1, kQLora, c8k, st, sk_ix);
      else
        dsk::gemv_fp8_skip(oq, os, R, w.ix_wqb, w.ix_sqb, kIdxQ, kQLora, iqpre, c8k, st,
                           idx_skip_lim ? pos_d : nullptr, idx_skip_lim);
    }
  } else if (R > dsk::kLowRows && unfused16()) {  // night: wq_b's input normed once (oq/os are free until wo_a)
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));  // o: scratch for the bf16 copy
    if ((target_mt2() & 32) && R > dsk::kLowRows && R <= kDecodeRows)
      dsk::gemv_fp8_r16_mt2(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st, sk_ix);
    else if (sk_ix)
      dsk::gemv_fp8_multi_elide(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st, sk_ix);
    else
      dsk::gemv_fp8_multi(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st);
  } else {
    dsk::GemvCfg cq = c8k;
    if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;
    if (sk_ix)
      dsk::gemv_fp8_norm_elide(qa, w.q_norm, kNormEps, R, qseg, idx_src(L) ? 2 : 1, kQLora, cq, st, nullptr, nullptr,
                               nullptr, sk_ix);
    else
      dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, qseg, idx_src(L) ? 2 : 1, kQLora, cq, st);
  }
  l2pf(3, L, R);
  join(sb);
  if (idx_src(L)) {
    indexer(L, R, ctx);
    if (dumps) dump(sink, L, "index_topk", pos0, R, topk[idx_slot(L)], kIdxTopk * 4);
    if (dumps && L == 20) dump(sink, L, "pool", pos0, R, pool, kPoolBlocks * 4);
  }
  // sparse attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : step_ckv(kv_slot(kv_source(L)));
  const int sp_max = 2 + kmax / 64;
  static const int wide_sp = getenv("DSGB10_WIDE_ATTN_SPLITS") ? atoi(getenv("DSGB10_WIDE_ATTN_SPLITS")) : 1;
  static const int wide_attn_split = getenv("DSGB10_ATTN_WIDE_SPLIT") ? atoi(getenv("DSGB10_ATTN_WIDE_SPLIT")) : 0;
  static const int attn_serial_split =
      getenv("DSGB10_ATTN_SERIAL_SPLIT") ? atoi(getenv("DSGB10_ATTN_SERIAL_SPLIT")) : 0;  // WAVE36B_SPARSE_ATTN_HPC
  static const int wide_attn_split_minr = [] {
    const char* e = getenv("DSGB10_ATTN_WIDE_SPLIT_MINR");
    const int v = (e && *e) ? atoi(e) : 17;
    return v < 17 ? 17 : v;
  }();
  const int attn_sp = (attn_serial_split > 0 && R >= 16 && R <= 64 && wide_attn_split != 1)
                          ? 1
                          : (wide_attn_split == 2 && R >= wide_attn_split_minr)
                                ? 1
                                : (wide_attn_split == 1 && R >= wide_attn_split_minr)
                                      ? sp_max
                                      : ((R > kDecodeRows && wide_sp > 0)
                                             ? (R >= 48 ? 1 : std::max(1, std::min(sp_max, (96 + R - 1) / R)))
                                             : sp_max);
  static const bool wide_woa_fp8 = getenv("DSGB10_WIDE_WOA_FP8") && atoi(getenv("DSGB10_WIDE_WOA_FP8")) != 0;
  static const bool wx_fuse_o8 = !getenv("DSGB10_WX_FUSE_O8") || atoi(getenv("DSGB10_WX_FUSE_O8")) != 0;
  const bool fuse_o8 = !ll && ((wide && !(wx & 2) && !(wide_fp4 & 16) && (((wide_fp4 & 2) && w.wob_4) || wide_woa_fp8)) ||
                       (wx_fuse_o8 && wide && (wx & 66) == 66 && w.woa_4) ||
                       (!wide && !(lx & 2) && R <= kDecodeRows && w.woa_4));
  if (tcur_a)
    attn::sparse_attn_tree(U(q), pos_d, attn::WinBounds{}, R, tab, win, ckv, tk, kmax, w.sink,
                           fuse_o8 ? nullptr : U(o), attn_sp, attn::AttnScratch{po, pml, kMaxSplits}, tcur_a,
                           L < 2 ? 0 : ratio_of(kv_source(L)), st, true,
                           fuse_o8 ? o8q : nullptr, fuse_o8 ? o8s : nullptr, attn_elide());
  else if (const int elide = attn_elide(); elide & 28)
    attn::sparse_attn_elide(U(q), pos_d, attn::WinBounds{}, R, tab, win, ckv, tk, kmax, w.sink,
                            fuse_o8 ? nullptr : U(o), attn_sp, attn::AttnScratch{po, pml, kMaxSplits}, st, true,
                            fuse_o8 ? o8q : nullptr, fuse_o8 ? o8s : nullptr, L < 2 ? 0 : ratio_of(kv_source(L)),
                            elide);
  else
    attn::sparse_attn(U(q), pos_d, attn::WinBounds{}, R, tab, win, ckv, tk, kmax, w.sink,
                      fuse_o8 ? nullptr : U(o), attn_sp, attn::AttnScratch{po, pml, kMaxSplits}, st, true,
                      fuse_o8 ? o8q : nullptr, fuse_o8 ? o8s : nullptr);
  // output projections; wo_b is row-parallel: partial sums, all-reduced in fp32 in rank order, then
  // hc_post into mid and the FFN's collapse (by attn_pre) in the same kernel
  const bool attn_bulk = (wide_ar() && R >= ar_bulk_min(1)) || ((size_t)R * kDim * 2 + (size_t)R * ops::kMixStride * 4 > ch.cap);
  static const int attn_pipe = [] {
    const char* e = getenv("DSGB10_WIDE_ATTN_PIPE");
    int v = e ? atoi(e) : 0;
    return (v == 2 || v == 4) ? v : 0;
  }();
  static const int attn_pipe_min = getenv("DSGB10_WIDE_ATTN_PIPE_MIN") ? atoi(getenv("DSGB10_WIDE_ATTN_PIPE_MIN")) : 64;
  static const int pipe_blocks = [] {
    const char* e = getenv("DSGB10_WIDE_PIPE_BLOCKS");
    int b = e ? atoi(e) : 12;
    return b < 1 ? 1 : b > 48 ? 48 : b;
  }();
  bool attn_ar_done = false;
  if (ll) {
    if (wide) dsk::gemm_woa_p(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, loop_st.z_woa, nullptr, nullptr, st);
    else dsk::gemv_woa(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, loop_st.z_woa, cwoa, false, st, nullptr, nullptr);
    loop::grouped_woa_lora_add(loop_st.z_woa, o, ll->wo_a, loop_st.lora_mid, R, st);
    dsk::act_quant(loop_st.z_woa, R, kOPart, oq, os, st);
    if (wide) {
      const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
      dsk::gemm_fp8_p(oq, os, R, &bseg, 1, kOPart, st);
    } else {
      dsk::gemv_fp8(oq, os, R, w.wob, w.sob, kDim, kOPart, part, c8, st);
    }
    loop::lora_add_bf16(part, loop_st.z_woa, ll->wo_b, loop_st.lora_mid, R, st);
  } else if ((wx & 66) == 66) {  // exact wide: wo_a and wo_b with the 16-row kernels' sums, one read of the weights
    if (w.woa_4) {
      if (!fuse_o8) dsk::act_quant(o, R, kQ, o8q, o8s, st);
      dsk::gemv_mxf4_woa_rows(o8q, o8s, R, w.woa_4, w.soa_4, kOPart, kWoaK, kOGroupRows, oq, os, dsk::GemvCfg{1, 2, 8}, st);
    } else {
      dsk::gemv_woa_rows(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, st, oq, os);
    }
    if (w.wob_4) {
      static const bool wx_attn_pipe = !getenv("DSGB10_WX_ATTN_PIPE") || atoi(getenv("DSGB10_WX_ATTN_PIPE")) != 0;
      const bool w42_fuse_attn = (R > kDecodeRows && R <= ops::w42_fused_attn_maxr() && !dumps && !sub_in && !ll &&
                                  (norm_nt(cgate, R) == 0 || norm_nt(cgate, R) == 256));
      if (wx_attn_pipe && attn_bulk && !w42_fuse_attn) {
        constexpr int kStrip0 = 3072, kStrip1 = kDim - kStrip0;
        bf16* pbuf0 = part;
        bf16* pbuf1 = part + (size_t)R * kStrip0;
        dsk::gemv_mxf4_rows(oq, os, R, w.wob_4, w.sob_4, kDim, kOPart, pbuf0, dsk::GemvCfg{1, 1, 8, true}, st, 0, kStrip0);
        CUDA_CHECK(cudaEventRecord(ev_pipe[0], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[0], 0));
        ops::allreduce_bulk_hc_strip(ch, pbuf0, false, true, R, 0, kStrip0, kStrip0, x, a_post, a_comb, a_pre, mid, yraw,
                                     dumps ? sub : nullptr, pipe_blocks, sa);
        dsk::gemv_mxf4_rows(oq, os, R, w.wob_4, w.sob_4, kDim, kOPart, pbuf1, dsk::GemvCfg{1, 1, 8, false}, st, kStrip0, kStrip1);
        CUDA_CHECK(cudaEventRecord(ev_pipe[1], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[1], 0));
        ops::allreduce_bulk_hc_strip(ch, pbuf1, false, true, R, kStrip0, kStrip1, kStrip1, x, a_post, a_comb, a_pre, mid, yraw,
                                     dumps ? sub : nullptr, pipe_blocks, sa);
        attn_ar_done = true;
      } else {
        dsk::gemv_mxf4_rows(oq, os, R, w.wob_4, w.sob_4, kDim, kOPart, part, dsk::GemvCfg{1, 1, 8}, st);
      }
    } else {
      const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
      dsk::GemvCfg cb = c8;
      cb.mt = wide_mt();
      dsk::gemv_fp8_rows(oq, os, R, &bseg, 1, kOPart, cb, st);
    }
  } else if ((wx | lx) & 2) {  // exact: wo_a and wo_b as the 16-row (wide) or 8-row (9..16 rows) step runs them, in groups
    const size_t ostride = (size_t)(kOPart / kOGroupRows) * kWoaK;
    const int kDecodeRows = wide ? model::kDecodeRows : dsk::kLowRows;  // the group
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      dsk::gemv_woa(o + r0 * ostride, m, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, false, st,
                    oq + (size_t)r0 * kOPart, os + (size_t)r0 * (kOPart / 32));
    }
    for (int r0 = 0; r0 < R; r0 += kDecodeRows)
      dsk::gemv_fp8(oq + (size_t)r0 * kOPart, os + (size_t)r0 * (kOPart / 32), std::min(kDecodeRows, R - r0), w.wob, w.sob,
                    kDim, kOPart, part + (size_t)r0 * kDim, c8, st);
  } else if (wide && (wide_fp4 & 16) && w.woa_4 && w.wob_4) {
    static const bool wide_fp4_attn_pipe = [&] {
      const bool v = getenv("DSGB10_WIDE_FP4_ATTN_PIPE") && atoi(getenv("DSGB10_WIDE_FP4_ATTN_PIPE")) != 0;
      if (v && rank == 0)
        std::fprintf(stderr, "model: rank 0: DSGB10_WIDE_FP4_ATTN_PIPE=1 (attn_pipe=%d minR=%d in wide_fp4&16)\n",
                     attn_pipe, attn_pipe_min);
      return v;
    }();
    dsk::quant_mxf4_perm_p(o, R, kQ, o8q, o8s, st);
    dsk::gemm_mxf4_woa_p(o8q, o8s, R, w.woa_4, w.soa_4, kOPart, kWoaK, kOGroupRows, oq, os, st);
    if (wide_fp4_attn_pipe && attn_pipe >= 2 && attn_bulk && R >= attn_pipe_min) {
      const int scols = kDim / attn_pipe;
      for (int c = 0; c < attn_pipe; ++c) {
        const int col0 = c * scols;
        bf16* pbuf = part + (size_t)c * R * scols;
        dsk::gemm_mxf4_k64_p(oq, os, R, w.wob_4 + (size_t)col0 * (kOPart / 2),
                             w.sob_4 + (size_t)col0 * (kOPart / 32), scols, kOPart, pbuf, st);
        CUDA_CHECK(cudaEventRecord(ev_pipe[c], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[c], 0));
        ops::allreduce_bulk_hc_strip(ch, pbuf, false, true, R, col0, scols, scols, x, a_post, a_comb, a_pre, mid, yraw,
                                     dumps ? sub : nullptr, pipe_blocks, sa);
      }
      attn_ar_done = true;
    } else {
      dsk::gemm_mxf4_k64_p(oq, os, R, w.wob_4, w.sob_4, kDim, kOPart, part, st);
    }
  } else if (wide && (wide_fp4 & 2) && w.wob_4) {
    if (!fuse_o8) dsk::act_quant(o, R, kQ, o8q, o8s, st);
    dsk::gemm_woa_fp8_p(o8q, o8s, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, oq, os, st, true);
    if (attn_pipe >= 2 && attn_bulk && R >= attn_pipe_min) {
      const int scols = kDim / attn_pipe;
      for (int c = 0; c < attn_pipe; ++c) {
        const int col0 = c * scols;
        bf16* pbuf = part + (size_t)c * R * scols;
        dsk::gemm_mxf4_k64_p(oq, os, R, w.wob_4 + (size_t)col0 * (kOPart / 2),
                             w.sob_4 + (size_t)col0 * (kOPart / 32), scols, kOPart, pbuf, st);
        CUDA_CHECK(cudaEventRecord(ev_pipe[c], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[c], 0));
        ops::allreduce_bulk_hc_strip(ch, pbuf, false, true, R, col0, scols, scols, x, a_post, a_comb, a_pre, mid, yraw,
                                     dumps ? sub : nullptr, pipe_blocks, sa);
      }
      attn_ar_done = true;
    } else {
      dsk::gemm_mxf4_k64_p(oq, os, R, w.wob_4, w.sob_4, kDim, kOPart, part, st);
    }
  } else if (wide) {
    if (wide_woa_fp8) {
      if (!fuse_o8) dsk::act_quant(o, R, kQ, o8q, o8s, st);
      dsk::gemm_woa_fp8_p(o8q, o8s, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, oq, os, st, false);
    } else {
      dsk::gemm_woa_p(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, oq, os, st);
    }
    if (attn_pipe >= 2 && attn_bulk && R >= attn_pipe_min) {
      const int scols = kDim / attn_pipe;
      for (int c = 0; c < attn_pipe; ++c) {
        const int col0 = c * scols;
        bf16* pbuf = part + (size_t)c * R * scols;
        const dsk::Fp8Seg bseg{w.wob + (size_t)col0 * kOPart,
                               w.sob + (size_t)(col0 / 32) * (kOPart / 32), pbuf, scols};
        dsk::gemm_fp8_p(oq, os, R, &bseg, 1, kOPart, st);
        CUDA_CHECK(cudaEventRecord(ev_pipe[c], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[c], 0));
        ops::allreduce_bulk_hc_strip(ch, pbuf, false, true, R, col0, scols, scols, x, a_post, a_comb, a_pre, mid, yraw,
                                     dumps ? sub : nullptr, pipe_blocks, sa);
      }
      attn_ar_done = true;
    } else {
      const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
      dsk::gemm_fp8_p(oq, os, R, &bseg, 1, kOPart, st);
    }
  } else {
    if (R <= kDecodeRows && w.woa_4) {
      if (!fuse_o8) dsk::act_quant(o, R, kQ, o8q, o8s, st);
      dsk::gemv_mxf4_woa(o8q, o8s, R, w.woa_4, w.soa_4, kOPart, kWoaK, kOGroupRows, oq, os, dsk::GemvCfg{1, 2, 8}, st);
    } else {
      dsk::gemv_woa(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, false, st, oq, os);
    }
    if (R <= kDecodeRows && w.wob_4) {
      dsk::GemvCfg cob4{1, 1, 8};
      if (const int m = wob_mt2_mode()) cob4 = (m == 2) ? dsk::GemvCfg{1, 1, 8, true, false, -1, -3} : dsk::GemvCfg{2, 1, 8};
      dsk::gemv_mxf4(oq, os, R, w.wob_4, w.sob_4, kDim, kOPart, part, cob4, st);
    } else {
      if ((target_mt2() & 64) && R > dsk::kLowRows && R <= kDecodeRows) {
        const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
        dsk::gemv_fp8_r16_mt2(oq, os, R, &bseg, 1, kOPart, c8, st, nullptr);
      } else {
        dsk::GemvCfg cb = c8;
        if ((target_mt2() & 1) && R >= 1 && R <= dsk::kLowRows) cb.mt = 2;
        dsk::gemv_fp8(oq, os, R, w.wob, w.sob, kDim, kOPart, part, cb, st);
      }
    }
  }
  l2pf(4, L, R);
  join(sa);
  g_w38_ffn_normed_layer = -1;
  if (!attn_ar_done) {
    const bool w42_fuse_attn = (R > kDecodeRows && R <= ops::w42_fused_attn_maxr() && !dumps && !sub_in && !ll &&
                                (norm_nt(cgate, R) == 0 || norm_nt(cgate, R) == 256));
    if (w42_fuse_attn) {
      const bool use_norm256 = (norm_nt(cgate, R) == 256);
      ops::allreduce_hc_rmsnorm_quant(ch, part, false, R, x, a_post, a_comb, a_pre, w.ffn_norm, kNormEps,
                                      mid, yq, ys, y, nullptr, nullptr, st, nullptr, nullptr, use_norm256);
      g_w38_ffn_normed_layer = L;
    } else if (attn_bulk) {  // fused bulk all-reduce + hc_post_pre (same bits, zero sub round-trip)
      ops::allreduce_bulk_hc(ch, part, false, true, R, x, a_post, a_comb, a_pre, mid, yraw, dumps ? sub : nullptr, st);
    } else if (R <= ops::fused_ar_mhc_maxr() && !dumps && !sub_in && !ll &&
               !(R > dsk::kLowRows && (r16_exact() & 4)) &&
               !(R > dsk::kLowRows && norm_nt(cgate, R) != 0 && norm_nt(cgate, R) != 256)) {  // W41_FUSED_AR_MHC_ATTN_AR
      const bool use_norm256 = (R <= dsk::kLowRows) || (norm_nt(cgate, R) == 256);
      ops::allreduce_hc_rmsnorm_quant(ch, part, false, R, x, a_post, a_comb, a_pre, w.ffn_norm, kNormEps,
                                      mid, yq, ys, y, nullptr, nullptr, st, nullptr, nullptr, use_norm256);
      g_w38_ffn_normed_layer = L;
    } else {
      ops::allreduce_hc(ch, part, false, R, x, a_post, a_comb, a_pre, mid, yraw, dumps ? sub : nullptr, st);
    }
  }
  if (dumps) {
    dump(sink, L, "attn_out", pos0, R, sub, kDim * 2);
    dump(sink, L, "mid", pos0, R, mid, kHcDim * 2);
    dump(sink, L, "hc_attn_pre", pos0, R, a_pre, kHc * 4);
    dump(sink, L, "hc_attn_post", pos0, R, a_post, kHc * 4);
    dump(sink, L, "hc_attn_comb", pos0, R, a_comb, kHc * kHc * 4);
  }
  if (sub_in) {  // the golden FFN input stream, collapsed again
    inject(sink, L, "mid", pos0, R, mid, kHcDim * 2);
    attn::hc_pre(U(mid), a_pre, R, nullptr, U(yraw), nullptr, st);
  }
}

// Options::l2pf (kernels/l2pf.cu): while the window's collective (1, 2, 4) or the attention (3) leaves DRAM idle, a
// paced prefetch into L2 of the weights layer L's step reads next, on sc. It writes nothing the model reads.
static const uint8_t* wave34d_cert_fp6_ptr();
void Model::Impl::l2pf(int win, int L, int R) {
  // WAVE34D_MODEL_DECODE: Wave 34D L2PF tail (L39 LM head + L1/L14 Engram wkv)
  static const int l2pf_wide = getenv("DSGB10_L2PF_WIDE_POST") ? atoi(getenv("DSGB10_L2PF_WIDE_POST")) : 0;
  static const bool l2pf_tail = getenv("DSGB10_L2PF_TAIL") && atoi(getenv("DSGB10_L2PF_TAIL")) != 0;
  if (!sc || (R > kDecodeRows && !l2pf_wide)) return;
  if (L >= opt.n_layers) {
    if (l2pf_tail && L == opt.n_layers && win == 1) {
      const uint8_t* h6 = cert_cap ? wave34d_cert_fp6_ptr() : nullptr;
      const void* hp = h6 ? (const void*)h6 : (const void*)head;
      if (hp) {
        fork(sc);
        dsk::l2pf_range(hp, 5u * 1024u * 1024u, opt.n_layers, 35.f, ch.ready, ch.seq, l2s, sc);
      }
    }
    return;
  }
  const LayerW& w = lw[L];
  auto s8 = [](int N, int K) { return (size_t)((N + 31) / 32) * (K / 32); };  // an f8 tensor's scales
  const size_t ix = idx_src(L) ? (size_t)kIdxQ * kQLora : 0;
  const bool fp4_lo = R <= kDecodeRows && dec_fp4 != 0;
  const bool fp4_w = R > kDecodeRows && wide_fp4 != 0;
  const bool qb4 = (fp4_lo || (fp4_w && (wide_fp4 & 1))) && w.wqb_4;
  const bool oa4 = (fp4_lo || (fp4_w && (wide_fp4 & 16))) && w.woa_4;
  const bool ob4 = (fp4_lo || (fp4_w && (wide_fp4 & (2 | 16)))) && w.wob_4;
  const bool sh4 = (fp4_lo || (fp4_w && (wide_fp4 & 8))) && w.moe.sh_w1_4;
  const bool g8 = ((R <= kDecodeRows) || (fp4_w && (wide_fp4 & 4))) && w.gate_8;
  const dsk::L2pfTarget t[dsk::kL2pfTargets] = {
      {{w.wqa, w.sqa, w.wkv, w.skv},
       {(size_t)kQaPart * kDim, s8(kQaPart, kDim), (size_t)kKvPart * kDim, s8(kKvPart, kDim)}},
      {{qb4 ? w.wqb_4 : w.wqb, qb4 ? w.sqb_4 : w.sqb, w.ix_wqb, w.ix_sqb},
       {qb4 ? (size_t)kQ * kQLora / 2 : (size_t)kQ * kQLora, qb4 ? (size_t)kQ * kQLora / 32 : s8(kQ, kQLora), ix,
        ix ? s8(kIdxQ, kQLora) : 0}},
      {{oa4 ? w.woa_4 : w.woa, oa4 ? w.soa_4 : w.soa},
       {oa4 ? (size_t)kOPart * kWoaK / 2 : (size_t)kOPart * kWoaK, oa4 ? (size_t)kOPart * kWoaK / 32 : s8(kOPart, kWoaK)}},
      {{ob4 ? w.wob_4 : w.wob, ob4 ? w.sob_4 : w.sob},
       {ob4 ? (size_t)kDim * kOPart / 2 : (size_t)kDim * kOPart, ob4 ? (size_t)kDim * kOPart / 32 : s8(kDim, kOPart)}},
      {{g8 ? w.gate_8 : w.gate, g8 ? w.gate_8s : nullptr},
       {g8 ? (size_t)kExperts * kDim : (size_t)kExperts * kDim * 2,
        g8 ? (size_t)(kExperts / 32) * (kDim / 32) : 0}},
      // the shared expert (FP8 or MXFP4 when DSGB10_DEC_FP4 bit 1 is set)
      {{sh4 ? w.moe.sh_w1_4 : w.moe.sh_w1, sh4 ? w.moe.sh_s1_4 : w.moe.sh_s1,
        sh4 ? w.moe.sh_w3_4 : w.moe.sh_w3, sh4 ? w.moe.sh_s3_4 : w.moe.sh_s3},
       {sh4 ? (size_t)kInterPart * kDim / 2 : (size_t)kInterPart * kDim,
        sh4 ? (size_t)kInterPart * kDim / 32 : s8(kInterPart, kDim),
        sh4 ? (size_t)kInterPart * kDim / 2 : (size_t)kInterPart * kDim,
        sh4 ? (size_t)kInterPart * kDim / 32 : s8(kInterPart, kDim)}},
      {{sh4 ? w.moe.sh_w2_4 : w.moe.sh_w2, sh4 ? w.moe.sh_s2_4 : w.moe.sh_s2},
       {sh4 ? (size_t)kDim * kInterPart / 2 : (size_t)kDim * kInterPart,
        sh4 ? (size_t)kDim * kInterPart / 32 : s8(kDim, kInterPart)}}};
  fork(sc);
  const bool coll = win != 3;  // the attention's window has no collective to stop it
  if (l2pf_tail && win == 1 && engram_layer(L) && store && w.e_wkv) {
    dsk::l2pf_range(w.e_wkv, (size_t)kEngramN * kEngramK, 100 + L, 12.f, ch.ready, ch.seq, l2s, sc);
  }
  const uint8_t* sk_ix =
      (mh_on && idx_src(L) && (attn_elide() & 64)) ? skip_ix_ptr_for(this, ratio_of(L)) : nullptr;
  if (sk_ix)
    dsk::l2pf_window_elide(t, L, win, R, coll ? ch.ready : nullptr, coll ? ch.seq : nullptr, l2s, sc, sk_ix);
  else
    dsk::l2pf_window(t, L, win, R, coll ? ch.ready : nullptr, coll ? ch.seq : nullptr, l2s, sc);
}

// ---- FFN ----------------------------------------------------------------------------------------

void Model::Impl::loop_shared_expert(int L, int M, const bf16* y_in, const uint8_t* yq_in, const uint8_t* ys_in,
                                     bf16* shout, const loop::LayerLoRA& ll, bool prefill_sp, int Q, int r0, int n) {
  const LayerW& w = lw[L];
  if (!prefill_sp && M <= kDecodeRows) {
    dsk::gemv_fp8(yq_in, ys_in, M, w.moe.sh_w1, w.moe.sh_s1, kInterPart, kDim, loop_st.sh_g1, c8, st);
    dsk::gemv_fp8(yq_in, ys_in, M, w.moe.sh_w3, w.moe.sh_s3, kInterPart, kDim, loop_st.sh_g3, c8, st);
  } else {
    const dsk::Fp8Seg sh13[2] = {{w.moe.sh_w1, w.moe.sh_s1, loop_st.sh_g1, kInterPart},
                                 {w.moe.sh_w3, w.moe.sh_s3, loop_st.sh_g3, kInterPart}};
    dsk::gemm_fp8_p(yq_in, ys_in, M, sh13, 2, kDim, st);
  }
  if (!prefill_sp) {
    loop::lora_add_bf16(loop_st.sh_g1, y_in, ll.sh_w1, loop_st.lora_mid, M, st);
    loop::lora_add_bf16(loop_st.sh_g3, y_in, ll.sh_w3, loop_st.lora_mid, M, st);
  } else {
    const int rk = ll.sh_w1.rank;
    if (!ll.sh_w1.is_zero) {
      if (n > 0) loop::lora_proj_a(y_in, ll.sh_w1, loop_st.lora_mid + (size_t)r0 * rk, n, st);
      comm::allgather(ch, loop_st.lora_mid + (size_t)r0 * rk, loop_st.lora_mid_g, (size_t)Q * rk * 4, st);
      loop::lora_add_b_bf16(loop_st.sh_g1, loop_st.lora_mid_g, ll.sh_w1, M, st);
    }
    if (!ll.sh_w3.is_zero) {
      if (n > 0) loop::lora_proj_a(y_in, ll.sh_w3, loop_st.lora_mid + (size_t)r0 * rk, n, st);
      comm::allgather(ch, loop_st.lora_mid + (size_t)r0 * rk, loop_st.lora_mid_g, (size_t)Q * rk * 4, st);
      loop::lora_add_b_bf16(loop_st.sh_g3, loop_st.lora_mid_g, ll.sh_w3, M, st);
    }
  }
  loop::swiglu_clamp_bf16(loop_st.sh_g1, loop_st.sh_g3, loop_st.sh_act, M * kInterPart, st);
  dsk::act_quant(loop_st.sh_act, M, kInterPart, loop_st.sh_q, loop_st.sh_s, st);
  if (!prefill_sp && M <= kDecodeRows) {
    dsk::gemv_fp8(loop_st.sh_q, loop_st.sh_s, M, w.moe.sh_w2, w.moe.sh_s2, kDim, kInterPart, shout, c8, st);
  } else {
    const dsk::Fp8Seg sh2{w.moe.sh_w2, w.moe.sh_s2, shout, kDim};
    dsk::gemm_fp8_p(loop_st.sh_q, loop_st.sh_s, M, &sh2, 1, kInterPart, st);
  }
  loop::lora_add_bf16(shout, loop_st.sh_act, ll.sh_w2, loop_st.lora_mid, M, st);
}

// On entry yraw holds hc_pre(mid, attn_pre) before ffn_norm.
void Model::Impl::ffn(int L, int R, bool dumps, Sink* sink, int pos0) {
  const bool ffn_norm_done = (g_w38_ffn_normed_layer == L);  // W38_4_FUSED_AR_MHC_MODEL_FFN_TOP
  g_w38_ffn_normed_layer = -1;
  const loop::LayerLoRA* ll = active_loop_lora(L);
  const LayerW& w = lw[L];
  float* next_pm = pm[(L + 1) & 1];
  project(mid, L, 1, R);
  ops::mix_allreduce(ch, hc_chunks, attn::hc_chunks(0, kDim), R, w.hc_scale[1], w.hc_base[1], next_pm, f_post, f_comb,
                     sa);
  if (dumps) {
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, nullptr, nullptr, st);
    dump(sink, L, "ffn_in", pos0, R, y, kDim * 2);
  }
  // ffn_norm + the router's 384 logits in one launch (CTA 0 also quantises the normed input for the
  // experts); the MoE runs the top-6 selection itself
  const bool wide = R > kDecodeRows;
  const int wx = wide ? wide_exact() : 0;
  const int* osess = oea_solo() ? nullptr : in_d->sess;  // exact: no re-routing of one session's rows
  const bool fqx = (fq_exact_layers() >> L) & 1ull;  // fq: this layer routes exactly (no re-routing, no pruning)
  dsk::g_fq_exact_moe = fqx;
  dsk::g_think_exact_moe = ((think_exact_layers() >> L) & 1ull) != 0;
  const int lx = R > dsk::kLowRows && !wide ? r16_exact() : 0;
  // the wide step's shared expert beside the gate and the router (side stream sb), whenever the wide
  // MoE (moe_prefill) runs; not with DSGB10_WIDE_EXACT's decode MoE (bit 8), which computes the shared expert itself
  static const int wide_moe_rg = getenv("DSGB10_WIDE_MOE_RG") ? atoi(getenv("DSGB10_WIDE_MOE_RG")) : 32;
  const bool use_wide_rg = wide && !(wx & 8) && wide_moe_rg > 0 && R <= wide_moe_rg && R <= 64;
  const bool wsh = wide && !(wx & 8) && !use_wide_rg && wide_sh();
  auto shared_side = [&] {
    fork(sb);
    dsk::MoePCfg sh;
    sh.phases = 2;
    if ((wide_fp4 & 8) && w.moe.sh_w1_4 && w.moe.sh_w3_4 && w.moe.sh_w2_4) {
      dsk::quant_mxf4_perm_p(y, R, kDim, y4q, y4s, sb);
      sh.sh_xq4 = y4q;
      sh.sh_xs4 = y4s;
    }
    dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, sb, sh);
  };
  static const bool wx_moe_pipe = !getenv("DSGB10_WX_MOE_PIPE") || atoi(getenv("DSGB10_WX_MOE_PIPE")) != 0;
  static const bool moe_r16_dyn = !getenv("DSGB10_MOE_R16_DYN") || atoi(getenv("DSGB10_MOE_R16_DYN")) != 0;
  static const bool down_rg32_on = !getenv("DSGB10_DOWN_RG32") || atoi(getenv("DSGB10_DOWN_RG32")) != 0;
  static const bool compact_r16_on = (!getenv("DSGB10_MOE_COMPACT") || atoi(getenv("DSGB10_MOE_COMPACT")) != 0) &&
                                     (!getenv("DSGB10_MOE_ROUTE_R16") || atoi(getenv("DSGB10_MOE_ROUTE_R16")) != 0);
  static const int pipe_blocks_ffn = [] {
    const char* e = getenv("DSGB10_WIDE_PIPE_BLOCKS");
    int b = e ? atoi(e) : 12;
    return b < 1 ? 1 : b > 48 ? 48 : b;
  }();
  static const bool bf16rs_ffn = !getenv("DSGB10_WIDE_BF16RS") || atoi(getenv("DSGB10_WIDE_BF16RS")) != 0;
  static const bool bulk_exact_ffn = getenv("DSGB10_AR_BULK_EXACT") && atoi(getenv("DSGB10_AR_BULK_EXACT")) != 0;
  const bool ffn_bulk = (wide_ar() && R >= ar_bulk_min(0)) || ((size_t)R * kDim * 4 + (size_t)R * ops::kMixStride * 4 > ch.cap);
  const bool use_bf16rs = bf16rs_ffn && !(bulk_exact_ffn && R <= kDecodeRows);
  bool ffn_ar_done = false;
  bool ymoe_bf16 = false;
  if (ll) {
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wide) dsk::gemm_bf16_p(y, R, w.gate, kExperts, kDim, gl, st);
    else dsk::gemv_bf16(y, R, w.gate, kExperts, kDim, gl, nullptr, cgate, false, st);
    dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st);
    bf16* shout = dsk::moe_prefill_shout(moe_pws, R, kExperts);
    loop_shared_expert(L, R, y, yq, ys, shout, *ll, false, 0, 0, R);
    dsk::MoePCfg mc;
    mc.phases = 1 | 4 | 8 | 16;
    dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
    goto ffn_after_moe;
  }
  if (lx & 4) {  // exact: the fused gate of a step of at most 8 rows, in two groups
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows)
      dsk::gemv_bf16_norm(yraw + (size_t)r0 * kDim, w.ffn_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), w.gate, kExperts, kDim,
                          gl + (size_t)r0 * kExperts, nullptr, cgate, st, yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32));
  } else if (wx & 4) {  // exact: the gate's 16-row GEMV in groups
    if (!ffn_norm_done) dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wsh) shared_side();
    if (wx & 64) {  // exact wide: one read of the gate (FP8 gate_8 when available)
      if (w.gate_8) dsk::gemm_fp8w_f32_p(y, R, w.gate_8, w.gate_8s, kExperts, kDim, gl, st);
      else dsk::gemv_bf16_rows(y, R, w.gate, kExperts, kDim, gl, cgate, st);
    } else {
      for (int r0 = 0; r0 < R; r0 += kDecodeRows)
        dsk::gemv_bf16(y + (size_t)r0 * kDim, std::min(kDecodeRows, R - r0), w.gate, kExperts, kDim, gl + (size_t)r0 * kExperts,
                       nullptr, cgate, false, st);
    }
  } else if (wide) {  // wide64: the gate as a GEMM, then router_topk and the grouped prefill MoE (one read of the union)
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wsh) shared_side();
    if ((wide_fp4 & 4) && w.gate_8)
      dsk::gemm_fp8w_f32_p(y, R, w.gate_8, w.gate_8s, kExperts, kDim, gl, st);
    else
      dsk::gemm_bf16_p(y, R, w.gate, kExperts, kDim, gl, st);
  } else if (R <= kDecodeRows && w.gate_8) {
    if (ffn_norm_done) {  // W41_FUSED_AR_MHC_FFN_GATE (R=1..16 strict 0-ULP)
      dsk::gemv_fp8w_f32(y, R, w.gate_8, w.gate_8s, kExperts, kDim, gl, cgate, st);
    } else if (R > dsk::kLowRows && unfused16()) {
      dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
      dsk::gemv_fp8w_f32(y, R, w.gate_8, w.gate_8s, kExperts, kDim, gl, cgate, st);
    } else {
      dsk::gemv_fp8w_f32_norm(yraw, w.ffn_norm, kNormEps, R, w.gate_8, w.gate_8s, kExperts, kDim, gl, cgate, st, yq, ys);
    }
  } else if (ffn_norm_done) {
    dsk::gemv_bf16(y, R, w.gate, kExperts, kDim, gl, nullptr, cgate, false, st);
  } else if (R > dsk::kLowRows && unfused16()) {  // night: the gate on the normed rows (y is free after the attention)
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    dsk::gemv_bf16(y, R, w.gate, kExperts, kDim, gl, nullptr, cgate, false, st);
  } else {
    dsk::gemv_bf16_norm(yraw, w.ffn_norm, kNormEps, R, w.gate, kExperts, kDim, gl, nullptr, cgate, st, yq, ys);
  }
  if (!wide && gate_sep == 1 && R >= gate_sep_lo && R <= gate_sep_hi) k_gate_sep<<<R, 128, 0, st>>>(gl, nullptr);  // WOA
  if (route_shift) route_rotate<<<R, 128, 0, st>>>(gl, route_shift, route_group);  // bench only
  {
  auto launch_moe_rows_48_32 = [&] {
    constexpr int kStrip0 = 3072, kStrip1 = kDim - kStrip0;
    const int gq = wide_gq();
    if (dsk::w36b_redasync_strip() && dsk::moe_rows_redasync_eligible(R, w.moe, gq)) {
      // WAVE36B_MODEL_REDASYNC_R64: triple overlap (Up[st] || Down-Strip0[sb] || AR-Strip0[sa] || Down-Strip1[st])
      fork(sb);
      dsk::moe_rows_strip_redasync(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, sb, gq, false, 0, kStrip0);
      CUDA_CHECK(cudaEventRecord(ev_pipe[0], sb));
      CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[0], 0));
      ops::allreduce_bulk_hc_strip(ch, ymoe, true, use_bf16rs, R, 0, kStrip0, kDim, mid, f_post, f_comb, next_pm,
                                   x, yraw, dumps ? sub : nullptr, pipe_blocks_ffn, sa);
      dsk::moe_rows(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, gq, false, 2, kStrip0, kStrip1);
      CUDA_CHECK(cudaEventRecord(ev_pipe[1], st));
      CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[1], 0));
      ops::allreduce_bulk_hc_strip(ch, ymoe, true, use_bf16rs, R, kStrip0, kStrip1, kDim, mid, f_post, f_comb, next_pm,
                                   x, yraw, dumps ? sub : nullptr, pipe_blocks_ffn, sa);
      join(sb);
      ffn_ar_done = true;
      return;
    }
    dsk::moe_rows(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, gq, false, 1);
    dsk::moe_rows(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, gq, false, 2, 0, kStrip0);
    CUDA_CHECK(cudaEventRecord(ev_pipe[0], st));
    CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[0], 0));
    ops::allreduce_bulk_hc_strip(ch, ymoe, true, use_bf16rs, R, 0, kStrip0, kDim, mid, f_post, f_comb, next_pm,
                                 x, yraw, dumps ? sub : nullptr, pipe_blocks_ffn, sa);
    dsk::moe_rows(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, gq, false, 2, kStrip0, kStrip1);
    CUDA_CHECK(cudaEventRecord(ev_pipe[1], st));
    CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[1], 0));
    ops::allreduce_bulk_hc_strip(ch, ymoe, true, use_bf16rs, R, kStrip0, kStrip1, kDim, mid, f_post, f_comb, next_pm,
                                 x, yraw, dumps ? sub : nullptr, pipe_blocks_ffn, sa);
    ffn_ar_done = true;
  };
  if ((wx & 72) == 72) {  // exact wide: the decode MoE's sums over the whole step's union, every expert read once
    static const std::pair<int, int> oea = [] {  // the wide step's re-routing (lossy), as the plain wide body below
      int k0 = 0, kp = 0, mr = 0;
      if (const char* e = getenv("DSGB10_WIDE_OEA")) std::sscanf(e, "%d,%d", &k0, &kp);
      else if (const char* e2 = getenv("DSGB10_OEA")) std::sscanf(e2, "%d,%d,%d", &k0, &kp, &mr);
      return std::make_pair(k0, kp);
    }();
    if (oea.first > 0 && !fqx)
      dsk::router_topk_oea(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, oea.first, oea.second, st, osess,
                           &in_d->rows, in_d->tokens, in_d->pos, in_d->slot, dsml_state, kMaxUnits);
    else
      dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st);
    const int wx_pipe_maxr =
        ((getenv("DSGB10_WX_MOE_PIPE_R64") && atoi(getenv("DSGB10_WX_MOE_PIPE_R64")) != 0) ||
         dsk::w35_down_r2() || dsk::w36b_redasync_strip()) ? 64 : 32;
    if (wx_moe_pipe && R <= wx_pipe_maxr && down_rg32_on && ffn_bulk && wide_ar2())
      launch_moe_rows_48_32();
    else
      dsk::moe_rows(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, wide_gq());
  } else if ((wx | lx) & 8) {  // exact: the decode MoE (its own top-6) in groups of 16 (wide) or 8 rows: each group reads its experts
    const int kDecodeRows = wide ? model::kDecodeRows : dsk::kLowRows;  // the group
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      static const bool moe_up_dyn_grp = [] {
        const char* ed = getenv("DSGB10_MOE_UP_DYN");
        if (ed) return atoi(ed) != 0;
        const char* es = getenv("DSGB10_MOE_SPLIT_ROUTE");
        return es && atoi(es) >= 2;
      }();
      dsk::MoeCfg mc{};
      mc.down = m == 1 ? 2 : 4;
      mc.dyn = (moe_up_dyn_grp && m >= 2 && m <= dsk::kLowRows) || (moe_r16_dyn && m > dsk::kLowRows && m <= model::kDecodeRows);
      dsk::moe_routed(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), m, gl + (size_t)r0 * kExperts, w.gate_bias, kExperts,
                      kRouteScale, w.moe, moe_ws, ymoe + (size_t)r0 * kDim, mc, st, ridx + (size_t)r0 * kTopK,
                      rwts + (size_t)r0 * kTopK, osess, &in_d->rows, r0, in_d->tokens, in_d->pos, in_d->slot,
                      in_d->sess, dsml_state, kMaxUnits);
    }
  } else if (wide) {
    // wide64: DSGB10_WIDE_OEA=K0,KP (default: DSGB10_OEA's K0,KP when that is set) re-routes the wide step's rows
    // toward the batch's core experts (lossy, as DSGB10_OEA in moe_routed)
    static const std::pair<int, int> oea = [] {
      int k0 = 0, kp = 0, mr = 0;
      if (const char* e = getenv("DSGB10_WIDE_OEA")) std::sscanf(e, "%d,%d", &k0, &kp);
      else if (const char* e2 = getenv("DSGB10_OEA")) std::sscanf(e2, "%d,%d,%d", &k0, &kp, &mr);
      return std::make_pair(k0, kp);
    }();
    if (oea.first > 0 && !fqx)
      dsk::router_topk_oea(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, oea.first, oea.second, st, osess,
                           &in_d->rows, in_d->tokens, in_d->pos, in_d->slot, dsml_state, kMaxUnits);
    else
      dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st);
    static const int wide_pipe = [] {
      const char* e = getenv("DSGB10_WIDE_PIPE");
      int v = e ? atoi(e) : 2;
      return (v == 2 || v == 4 || v == 5) ? v : 0;
    }();
    static const int wide_pipe_min = getenv("DSGB10_WIDE_PIPE_MIN") ? atoi(getenv("DSGB10_WIDE_PIPE_MIN")) : 64;
    static const int wide_moe_bm_cfg = [] {
      const char* e = getenv("DSGB10_WIDE_MOE_BM");
      if (!e || !*e) return 64;
      if (std::strcmp(e, "auto") == 0) return -1;
      int v = atoi(e);
      return (v == 16 || v == 32 || v == -1) ? v : 64;
    }();
    const int wide_moe_bm = wide_moe_bm_cfg < 0 ? (R <= 192 ? 16 : R <= 320 ? 32 : 64) : wide_moe_bm_cfg;
    static const bool wide_ymoe_bf16 = [&] {
      const bool v = getenv("DSGB10_WIDE_YMOE_BF16") && atoi(getenv("DSGB10_WIDE_YMOE_BF16")) != 0;
      if (v && rank == 0)
        std::fprintf(stderr, "model: rank 0: DSGB10_WIDE_YMOE_BF16=1 (direct BF16 ymoe emit for wide64 R>64)\n");
      return v;
    }();
    ymoe_bf16 = wide_ymoe_bf16 && R > 64 && !use_wide_rg && use_bf16rs && ffn_bulk && wide_ar2() && dsk::moe_prefill_fuses(R);
    const int bf16_bit = ymoe_bf16 ? 32 : 0;
    const bool do_pipe = !use_wide_rg && wide_sh() && wide_pipe >= 2 && R >= wide_pipe_min && ffn_bulk && wide_ar2() && dsk::moe_prefill_fuses(R);
    if (use_wide_rg) {
      const int wx_pipe_maxr_rg =
          ((getenv("DSGB10_WX_MOE_PIPE_R64") && atoi(getenv("DSGB10_WX_MOE_PIPE_R64")) != 0) ||
           dsk::w35_down_r2() || dsk::w36b_redasync_strip()) ? 64 : 32;
      const bool w42_fuse_ffn = (R > kDecodeRows && R <= ops::w42_fused_ffn_maxr() && !dumps && !g_w38_inj_active && !ll &&
                                 L + 1 < opt.n_layers && !active_loop_lora(L + 1) && !(engram_layer(L + 1) && store) &&
                                 (norm_nt(c8k, R) == 0 || norm_nt(c8k, R) == 256) && !(loop_depth >= 2 && loop_st.loaded));
      if (wx_moe_pipe && R <= wx_pipe_maxr_rg && down_rg32_on && ffn_bulk && wide_ar2() && !w42_fuse_ffn)
        launch_moe_rows_48_32();
      else
        dsk::moe_rows(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, wide_gq());
    } else if (do_pipe) {
      dsk::MoePCfg mc;
      mc.phases = (1 | 4) | bf16_bit;
      mc.tile_rows = wide_moe_bm;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
      join(sb);
      const int scols = kDim / wide_pipe;
      for (int c = 0; c < wide_pipe; ++c) {
        mc.phases = (8 | 16) | bf16_bit;
        mc.col0 = c * scols;
        mc.cols = scols;
        dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
        CUDA_CHECK(cudaEventRecord(ev_pipe[c], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[c], 0));
        ops::allreduce_bulk_hc_strip(ch, ymoe, !ymoe_bf16, bf16rs_ffn, R, c * scols, scols, kDim, mid, f_post, f_comb, next_pm,
                                     x, yraw, dumps ? sub : nullptr, pipe_blocks_ffn, sa);
      }
      ffn_ar_done = true;
    } else if (wide_sh()) {  // bucketing + routed up, the shared expert's join, then down (+ combine)
      dsk::MoePCfg mc;
      mc.phases = (1 | 4) | bf16_bit;
      mc.tile_rows = wide_moe_bm;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
      join(sb);
      mc.phases = (8 | 16) | bf16_bit;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
    } else {
      dsk::MoePCfg mc;
      mc.phases = 31 | bf16_bit;
      mc.tile_rows = wide_moe_bm;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
    }
  } else {
    static const bool moe_up_dyn = [&] {
      const char* ed = getenv("DSGB10_MOE_UP_DYN");
      const bool v = ed ? (atoi(ed) != 0) : (getenv("DSGB10_MOE_SPLIT_ROUTE") && atoi(getenv("DSGB10_MOE_SPLIT_ROUTE")) >= 2);
      if (v && rank == 0) std::fprintf(stderr, "model: R3-SPLIT-ROUTE dynamic k_moe_up work-stealing enabled for R=2..8 (0-ULP)\n");
      return v;
    }();
    dsk::MoeCfg mc{};
    mc.down = R == 1 ? 2 : 4;
    mc.dyn = (moe_up_dyn && R >= 2 && R <= dsk::kLowRows) || (moe_r16_dyn && R > dsk::kLowRows && R <= kDecodeRows);
    if (wx_moe_pipe && R > dsk::kLowRows && R <= kDecodeRows && compact_r16_on && ffn_bulk && wide_ar2()) {
      constexpr int kStrip0 = 3072, kStrip1 = kDim - kStrip0;
      if (dsk::w36b_redasync_strip() && dsk::moe_routed_redasync_eligible(R, w.moe, mc)) {
        // WAVE36B_MODEL_REDASYNC_R64: R=9..16 triple overlap (Up[st] || Down-Strip0[sb] || AR-Strip0[sa] || Down-Strip1[st])
        dsk::moe_routed_strip_redasync(yq, ys, R, gl, w.gate_bias, kExperts, kRouteScale, w.moe, moe_ws, ymoe,
                                       mc, st, sb, ev_pipe[2], 0, kStrip0, ridx, rwts, osess, &in_d->rows, 0,
                                       in_d->tokens, in_d->pos, in_d->slot, in_d->sess, dsml_state, kMaxUnits);
        CUDA_CHECK(cudaEventRecord(ev_pipe[0], sb));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[0], 0));
        ops::allreduce_bulk_hc_strip(ch, ymoe, true, use_bf16rs, R, 0, kStrip0, kDim, mid, f_post, f_comb, next_pm,
                                     x, yraw, dumps ? sub : nullptr, pipe_blocks_ffn, sa);
        dsk::MoeCfg c1 = mc;
        c1.phases = 2; c1.compact = true; c1.col0 = kStrip0; c1.cols = kStrip1; c1.pdl = false;
        dsk::moe(yq, ys, R, ridx, rwts, w.moe, moe_ws, ymoe, c1, st);
        CUDA_CHECK(cudaEventRecord(ev_pipe[1], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[1], 0));
        ops::allreduce_bulk_hc_strip(ch, ymoe, true, use_bf16rs, R, kStrip0, kStrip1, kDim, mid, f_post, f_comb, next_pm,
                                     x, yraw, dumps ? sub : nullptr, pipe_blocks_ffn, sa);
        join(sb);
        ffn_ar_done = true;
      } else {
        mc.phases = 1;
        dsk::moe_routed(yq, ys, R, gl, w.gate_bias, kExperts, kRouteScale, w.moe, moe_ws, ymoe, mc, st, ridx, rwts, osess,
                        &in_d->rows, 0, in_d->tokens, in_d->pos, in_d->slot, in_d->sess, dsml_state, kMaxUnits);
        dsk::MoeCfg c0 = mc;
        c0.phases = 2; c0.compact = true; c0.col0 = 0; c0.cols = kStrip0; c0.pdl = true;
        dsk::moe(yq, ys, R, ridx, rwts, w.moe, moe_ws, ymoe, c0, st);
        CUDA_CHECK(cudaEventRecord(ev_pipe[0], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[0], 0));
        ops::allreduce_bulk_hc_strip(ch, ymoe, true, use_bf16rs, R, 0, kStrip0, kDim, mid, f_post, f_comb, next_pm,
                                     x, yraw, dumps ? sub : nullptr, pipe_blocks_ffn, sa);
        dsk::MoeCfg c1 = mc;
        c1.phases = 2; c1.compact = true; c1.col0 = kStrip0; c1.cols = kStrip1; c1.pdl = false;
        dsk::moe(yq, ys, R, ridx, rwts, w.moe, moe_ws, ymoe, c1, st);
        CUDA_CHECK(cudaEventRecord(ev_pipe[1], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[1], 0));
        ops::allreduce_bulk_hc_strip(ch, ymoe, true, use_bf16rs, R, kStrip0, kStrip1, kDim, mid, f_post, f_comb, next_pm,
                                     x, yraw, dumps ? sub : nullptr, pipe_blocks_ffn, sa);
        ffn_ar_done = true;
      }
    } else {
      dsk::moe_routed(yq, ys, R, gl, w.gate_bias, kExperts, kRouteScale, w.moe, moe_ws, ymoe, mc, st, ridx, rwts, osess,
                      &in_d->rows, 0, in_d->tokens, in_d->pos, in_d->slot, in_d->sess, dsml_state, kMaxUnits);
    }
  }
  }
ffn_after_moe:
  dsk::g_fq_exact_moe = false;
  dsk::g_think_exact_moe = false;
  if (route_ring) k_route_copy<<<1, 128, 0, st>>>(ridx, in_d, L, route_ring);
  l2pf(1, L + 1, R);
  join(sa);  // the mixes (and strip-pipelined all-reduce when ffn_ar_done)
  // the experts' partial sums all-reduced, hc_post into the next block's input, and its collapse
  g_w38_attn_normed_layer = -1;
  if (!ffn_ar_done) {
    const int next_nt_w42 = norm_nt(c8k, R);
    const bool w42_fuse_ffn = (R > kDecodeRows && R <= ops::w42_fused_ffn_maxr() && !dumps && !g_w38_inj_active && !ll &&
                               L + 1 < opt.n_layers && !active_loop_lora(L + 1) && !(engram_layer(L + 1) && store) &&
                               (next_nt_w42 == 0 || next_nt_w42 == 256) && !(loop_depth >= 2 && loop_st.loaded));
    if (w42_fuse_ffn) {
      const bool next_ay = kv_src(L + 1) || idx_src(L + 1);
      const bool use_norm256 = (next_nt_w42 == 256);
      ops::allreduce_hc_rmsnorm_quant(ch, ymoe, true, R, mid, f_post, f_comb, next_pm,
                                      lw[L + 1].attn_norm, kNormEps, x, yq, ys,
                                      next_ay ? y : nullptr, nullptr, nullptr, st, nullptr, nullptr,
                                      use_norm256);
      g_w38_attn_normed_layer = L + 1;
    } else if (ffn_bulk) {  // fused bulk all-reduce + hc_post_pre (DSGB10_WIDE_BF16RS=1: bf16-wire RS like prefill)
      if (wide_ar2()) {
        ops::allreduce_bulk_hc(ch, ymoe, !ymoe_bf16, use_bf16rs, R, mid, f_post, f_comb, next_pm, x, yraw, dumps ? sub : nullptr, st);
      } else {
        comm::allreduce_bulk_f32(ch, ymoe, ymoe, (size_t)R * kDim, st);
        ops::f32_to_bf16(ymoe, sub, R * kDim, st);
        attn::hc_post_pre(U(sub), U(mid), f_post, f_comb, next_pm, R, U(x), U(yraw), st);
      }
    } else {
      const bool next_loop_boundary =
          loop_depth >= 2 && loop_st.loaded && (L + 1 == loop_st.core_start || L + 1 == loop_st.core_end);
      const int next_nt = norm_nt(c8k, R);
      const bool can_fuse_next_attn = R <= ops::fused_ar_mhc_maxr() && !dumps && !g_w38_inj_active && !ll &&
                                      !(R > dsk::kLowRows && (r16_exact() & 1)) &&
                                      !(R > dsk::kLowRows && next_nt != 0 && next_nt != 256) &&
                                      L + 1 < opt.n_layers && !active_loop_lora(L + 1) &&
                                      !(engram_layer(L + 1) && store) && !next_loop_boundary;
      if (can_fuse_next_attn) {  // W41_FUSED_AR_MHC_FFN_AR
        const bool next_ay = kv_src(L + 1) || idx_src(L + 1);
        const bool use_norm256 = (R <= dsk::kLowRows) || (next_nt == 256);
        ops::allreduce_hc_rmsnorm_quant(ch, ymoe, true, R, mid, f_post, f_comb, next_pm,
                                        lw[L + 1].attn_norm, kNormEps, x, yq, ys,
                                        next_ay ? y : nullptr, nullptr, nullptr, st, nullptr, nullptr,
                                        use_norm256);
        g_w38_attn_normed_layer = L + 1;
      } else {
        ops::allreduce_hc(ch, ymoe, true, R, mid, f_post, f_comb, next_pm, x, yraw, dumps ? sub : nullptr, st);
      }
    }
  }
  if (dumps) {
    dump(sink, L, "ffn_out", pos0, R, sub, kDim * 2);
    dump(sink, L, "route_idx", pos0, R, ridx, kTopK * 4);
    dump(sink, L, "route_w", pos0, R, rwts, kTopK * 4);
    dump(sink, L, "hc_ffn_pre", pos0, R, next_pm, kHc * 4);
    dump(sink, L, "hc_ffn_post", pos0, R, f_post, kHc * 4);
    dump(sink, L, "hc_ffn_comb", pos0, R, f_comb, kHc * kHc * 4);
    dump(sink, L, "out", pos0, R, x, kHcDim * 2);
    dump(sink, L, "pre_mix", pos0, R, next_pm, kHc * 4);
  }
}

// ---- the step -----------------------------------------------------------------------------------

ops::StepIn& Model::Impl::next_in(uint64_t n, int R, int pos0, const int32_t* tokens, const Sampling& sp) {
  if (R > kMaxSessRows)
    die("model: a step of %d rows of one session (at most %d: config.h kMaxSessRows; more rows need a batch of "
        "several sessions)", R, kMaxSessRows);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  for (int r = 0; r < kMaxRows; ++r) {
    in.tokens[r] = r < R ? tokens[r] : 0;
    const int d = R - 1 - std::min(r, R - 1);  // rows after this one (bench: set_pos_stride)
    in.pos[r] = pos0 + R - 1 - d / pos_group * pos_stride - d % pos_group;
    in.slot[r] = cur_unit;
    in.raw_slot[r] = cur_slot;
    in.sess[r] = 0;
  }
  for (ops::StepSamp& s : in.samp) s = samp_of(sp);
  in.rows = R;
  in.nsess = 1;
  in.step = (uint32_t)n;
  in.sbatch = 0;
  return in;
}

uint64_t Model::Impl::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, uint32_t flags, Sink* sink) {
  if (!bound) die("model: step before bind");
  const int pos_last = pos0 + R - 1;
  if (R < 1 || R > kMaxRows || pos0 < 0 || pos_last >= slot_ctx_[cur_slot] ||
      pos_last - (R - 1) / pos_group * pos_stride - (R - 1) % pos_group < 0)
    die("model: bad step R=%d pos0=%d", R, pos0);
  if (opt.first_layer > 0 && !(flags & kFlagInject) && (flags & (kFlagDump | kFlagLogits)))
    die("model: starting at layer %d needs golden injection", opt.first_layer);
  bool device_tokens = false;
  for (int r = 0; r < R; ++r) device_tokens |= tokens[r] < 0;
  if (device_tokens && (flags & ~kFlagProfile)) die("model: golden checks need the step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);  // its StepIn slot has been read
  ops::StepIn& in = next_in(n, R, pos0, tokens, sp);
  if (store) {
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (device_tokens) {
      if (late.on) die("model: two steps wait for their tokens");
      late.on = true, late.any = false, late.batch = false;
      late.pos0 = pos0, late.R = R, late.seq[0] = seq[0], late.seq[1] = seq[1];
    } else {
      if (late.on) die("model: a step waits for its tokens");
      if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
      hist.resize(pos0);
      for (int r = 0; r < R; ++r) hist.push_back(tokens[r]);
      engram_prepare(pos0, R, seq);
    }
  }
  return run_step(n, R, scan_ctx(pos_last), flags, sink, pos0);
}

uint64_t Model::Impl::launch_batch(const Batch& b) {
  if (!bound) die("model: step before bind");
  const int R = b.R;
  if (R < 1 || R > kMaxRows || b.nsess < 1 || b.nsess > ops::kMaxSess || b.sess[0] != 0 || b.sess[R - 1] != b.nsess - 1)
    die("model: a batch step of %d rows, %d sessions", R, b.nsess);
  if (opt.first_layer > 0 && !(b.flags & kFlagInject) && (b.flags & (kFlagDump | kFlagLogits)))
    die("model: starting at layer %d needs golden injection", opt.first_layer);
  bool device_tokens = false;
  int pos_last = 0;
  for (int r = 0; r < R; ++r) {
    const bool same = r > 0 && b.sess[r] == b.sess[r - 1];  // the session of the row before
    bool ok = b.slot[r] >= 0 && b.slot[r] < nslots && b.pos[r] >= 0 && b.pos[r] < slot_ctx_[b.slot[r]];
    if (r > 0 && !same) ok &= b.sess[r] == b.sess[r - 1] + 1;
    if (same) ok &= b.slot[r] == b.slot[r - 1] && b.pos[r] == b.pos[r - 1] + 1;
    int run = 1;  // the session's rows so far: at most kMaxSessRows (config.h: attn's race past it)
    while (run <= r && b.sess[r - run] == b.sess[r]) ++run;
    static const bool tf_sessrows = getenv("DSGB10_TF_SESSROWS") != nullptr;  // exact: batch-tf tests of long runs
    if (run > kMaxSessRows && !tf_sessrows)
      die("model: a batch step with %d rows of one session (at most %d: config.h kMaxSessRows)", run, kMaxSessRows);
    for (int q = 0; q < r; ++q) ok &= b.sess[q] == b.sess[r] || b.slot[q] != b.slot[r];  // a slot each
    if (!ok) die("model: batch row %d: position %d, slot %d, session %d", r, b.pos[r], b.slot[r], b.sess[r]);
    device_tokens |= b.tokens[r] < 0;
    pos_last = std::max(pos_last, b.pos[r]);
  }
  if (device_tokens && (b.flags & ~kFlagProfile)) die("model: golden checks need the batch step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);  // its StepIn slot has been read
  ops::StepIn& in = in_h[n % ops::kInSlots];
  for (int r = 0; r < kMaxRows; ++r) {  // the entries past R repeat the last row's
    const int q = std::min(r, R - 1);
    in.tokens[r] = r < R ? b.tokens[r] : 0;
    in.pos[r] = b.pos[q], in.slot[r] = unit_of[b.slot[q]], in.raw_slot[r] = b.slot[q], in.sess[r] = b.sess[q];
  }
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.nsess - 1)]);
  in.rows = R;
  in.nsess = b.nsess;
  in.step = (uint32_t)n;
  in.sbatch = 0;
  if (store) {
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (late.on) die("model: a step waits for its tokens");
    if (device_tokens) {
      late.on = true, late.any = false, late.batch = true;
      late.pos0 = b.pos[0], late.R = R, late.seq[0] = seq[0], late.seq[1] = seq[1];
      std::copy(b.pos, b.pos + kMaxRows, late.pos);
      std::copy(in.slot, in.slot + kMaxRows, late.slot);  // units
    } else {
      if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
      const int Rg = (R > kDecodeRows && !(b.flags & (kFlagInject | kFlagInjectSub | kFlagLogits | kFlagDump)))
                         ? ops::spec_body_rows(R)
                         : R;
      engram_rows(R, b.tokens, b.pos, in.slot, seq, Rg);
    }
  }
  const int Rg = (R > kDecodeRows && !(b.flags & (kFlagInject | kFlagInjectSub | kFlagLogits | kFlagDump)))
                     ? ops::spec_body_rows(R)
                     : R;
  return run_step(n, Rg, scan_ctx(pos_last), b.flags, b.sink, b.pos[0]);
}

uint64_t Model::Impl::run_step(uint64_t n, int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  // Golden checks run eagerly. Rank 0's dumps add no collectives, so the other ranks may still replay.
  uint32_t eager = flags & (kFlagInject | kFlagInjectSub | kFlagLogits);
  if (rank == 0 && sink) eager |= flags & kFlagDump;
  if (loop_depth > 1 && loop_st.loaded) eager = 1;
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  const bool nh = (flags & kFlagNoHead) != 0;
  const bool sa = (flags & kFlagSpecAccept) != 0;
  const int mode = (nh ? 1 : 0) | (sa ? 2 : 0);
  if (opt.graphs && !eager && warm[R][mode]) {
    CUDA_CHECK(cudaGraphLaunch(graph(R, ctx, nh, sa), st));
  } else {
    forward(R, ctx, flags, sink, pos0);
    warm[R][mode] = true;  // the kernels' one-time setup (smem attributes) has run outside a capture
  }
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

void Model::Impl::engram_late(int pos0, int R, const int32_t* tokens) {
  if (!store) return;
  if (!late.on || late.batch || (!late.any && (late.pos0 != pos0 || late.R != R)))
    die("model: engram_late(%d, %d) for a step at %d, %d rows", pos0, R, late.on ? late.pos0 : -1, late.R);
  if (R < 1 || R > kMaxRows) die("model: engram_late(%d, %d)", pos0, R);
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  if (ops::tree_verify_enabled() && ops::tree_rt().out_h && R <= kMaxSessRows) {
    const ops::TreeHostOut& th = ops::tree_rt().out_h[last_n % ops::kOutSlots];
    // WAVE37_0_TREE_HOST_OUT_SEQ: verify exact step seq & unit match before using tree metadata
    if (th.seq == (uint32_t)last_n + 1 && th.unit == cur_unit && th.next_active && th.next_pos0 == pos0 &&
        th.next_rows == R) {
      hist.resize(pos0);
      // Hash exact tree ancestor n-grams (parent[parent[r]], parent[r], r) per row!
      for (int r = 0; r < R; ++r) {
        const int p = th.next_pos[r];
        const int first = std::min(p, 3);
        int32_t win4[4] = {-1, -1, -1, -1};
        int cur = r;
        for (int s = 0; s <= first; ++s) {
          int32_t tok_s = -1;
          if (cur >= 0) {
            tok_s = th.next_tok[cur];
            cur = th.next_parent[cur];
          } else {
            const int hp = p - s;
            tok_s = (hp >= 0 && hp < (int)hist.size()) ? hist[hp] : -1;
          }
          win4[first - s] = tok_s;
        }
        engram::hash_positions(*emap, win4, nullptr, first, 1, ids.data() + (size_t)r * 2 * kEngramCols);
      }
      // Record root token at pos0; wait() will append winning emitted tokens [pos0+1 .. next_pos0-1].
      hist.push_back(tokens[0]);
      engram_submit(R, late.seq);
      late.on = false;
      return;
    }
  }
  hist.resize(pos0);
  for (int r = 0; r < R; ++r) hist.push_back(tokens[r]);
  engram_prepare(pos0, R, late.seq);
  late.on = false;
}

void Model::Impl::engram_late_batch(const int32_t* tokens) {
  if (!store) return;
  if (!late.on || !late.batch || late.any) die("model: engram_late_batch with no batch step waiting for its tokens");
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  engram_rows(late.R, tokens, late.pos, late.slot, late.seq,
              late.R > kDecodeRows ? ops::spec_body_rows(late.R) : late.R);
  late.on = false;
}

// B3: a batch verify step's rows, as the device lays them out (spec.cu k_spec_in_batch), from the host's
// copy of the step before's choices
void Model::Impl::engram_late_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot) {
  if (!store) return;
  if (!late.on || !late.batch || !late.any) die("model: engram_late_rows with no batch verify step waiting for its tokens");
  if (R < 1 || R > kMaxRows) die("model: engram_late_rows(%d)", R);
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  int32_t u[kMaxRows];  // the server's slots -> units
  for (int r = 0; r < R; ++r) u[r] = unit_of[slot[r]];
  engram_rows(R, tok, pos, u, late.seq, ops::spec_body_rows(R));  // wide64: the bucket's rows
  late.on = false;
}

const ops::SampleOut& Model::Impl::wait(uint64_t n) {
  if (n >= n_steps) die("model: wait for step %llu, %llu launched", (unsigned long long)n, (unsigned long long)n_steps);
  const ops::SampleOut& o = out_h[n % ops::kOutSlots];
  const uint32_t want = (uint32_t)n + 1;
  // DSGB10_WAIT_YIELD=1 (or DSGB10_LOW_POWER_WAITS=1, MiaAI PR #26): WFET wait via sched_yield()
  static const bool wait_yield = [] {
    const char* e = getenv("DSGB10_WAIT_YIELD");
    if (e) return atoi(e) != 0;
    const char* lp = getenv("DSGB10_LOW_POWER_WAITS");
    return lp && atoi(lp) != 0;
  }();
  for (;;) {
    const uint32_t s = __atomic_load_n(&o.seq, __ATOMIC_ACQUIRE);
    if (s == want) break;
    if ((int32_t)(s - want) > 0) die("model: the sample of step %llu was overwritten", (unsigned long long)n);
    if (wait_yield) sched_yield();
  }
  const bool first_wait = n >= n_done;
  n_done = std::max(n_done, n + 1);
  last_n = n;
  if (first_wait && ops::tree_verify_enabled() && ops::tree_rt().out_h) {
    const ops::TreeHostOut& th = ops::tree_rt().out_h[n % ops::kOutSlots];
    if (th.seq == want && th.was_tree && th.unit >= 0 && th.unit < kMaxUnits && o.pos0 >= 0 && o.rows >= 1) {
      std::vector<int32_t>& h = hist_of(th.unit);
      if (o.pos0 + 1 <= (int)h.size()) {
        h.resize(o.pos0 + 1);
        for (int j = 0; j < o.rows - 1; ++j) h.push_back(o.row[j].token);
      }
    }
  }
  if (route_f) {
    RouteRec r;
    CUDA_CHECK(cudaMemcpy(&r, route_ring + n % kRouteRing, sizeof r, cudaMemcpyDeviceToHost));
    if (r.step == (uint32_t)n) fwrite(&r, sizeof r, 1, route_f), fflush(route_f);
  }
  return o;
}

cudaGraphExec_t Model::Impl::graph(int R, int ctx, bool nohead, bool spec_acc) {
  const int mode = (nohead ? 1 : 0) | (spec_acc ? 2 : 0);
  const auto key = std::make_pair(mode * (kMaxRows + 1) + R, ctx);
  const auto it = graphs.find(key);
  if (it != graphs.end()) return it->second;
  cudaGraph_t g;
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  // copy drafts, test only (DSGB10_TF_SOLO=1 with DSGB10_EXACT_SOLO; the tool's teacher-forced runs of ONE session, --batch-tf with
  // DSGB10_TF_SESSROWS): a wide given step runs what the batch step graph's solo bodies run. Never set in serve.
  static const bool tf_solo = getenv("DSGB10_TF_SOLO") && atoi(getenv("DSGB10_TF_SOLO")) > 0;
  g_xbody = tf_solo && exact_solo() && R > kDecodeRows;
  forward(R, ctx, (nohead ? kFlagNoHead : 0) | (spec_acc ? kFlagSpecAccept : 0), nullptr, 0);
  g_xbody = false;
  CUDA_CHECK(cudaStreamEndCapture(st, &g));
  cudaGraphExec_t e;
  CUDA_CHECK(cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority));
  CUDA_CHECK(cudaGraphDestroy(g));
  graphs.emplace(key, e);
  return e;
}

void Model::Impl::forward(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  ops::step_in(in_h, in_ctr, fb, in_d, st);
  const bool sa = (flags & kFlagSpecAccept) && spec != nullptr;
  if (sa) mh_on = true;
  ops::g_head_prep_ctx = ops::HeadPrepCtx{nullptr, 0, false, true};
  ops::g_head_part_ctas = 0;
  forward_rows(R, ctx, flags, sink, pos0);
  if (sa) {
    mh_on = false;
    spec_batch_accept(R);
  }
  if (flags & kFlagNoHead) {
    ops::stamp_nohead(in_d, out_h, st);
  } else {
    // bucketed sampler grid (8/16/32/64/96/128/256/640): <= 8 rows keeps legacy launch
    const int hp_ctas = ops::g_head_part_ctas;
    const void* hp_ptr = hp_ctas > 0 ? (const void*)(logits + (size_t)ops::kHeadPartRowOff * kVocabPart) : nullptr;
    ops::sample_fused(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, R, dsml_state,
                      nullptr, hp_ptr, hp_ctas);
  }
}

// ---- stack4: the certified head ------------------------------------------------------------------------------------
namespace {
constexpr int kCertRowsCta = 16;                       // the head GEMV's output rows per CTA (chead: mt 2, wn 1)
constexpr int kCertCtas = kVocabPart / kCertRowsCta;
constexpr int kCertRows = 64;                           // Wave 34D: step rows of a certified body, up to 64 (argmax_rows: even)
static_assert(kVocabPart % kCertRowsCta == 0 && kMaxSessRows <= kCertRows, "cert");

// Row b = blockIdx.x: xn[b] = an upper bound of ||x_b||_2 (x the normed final hidden); cand[b] = this rank's largest
// lower bound of a logit, coarse - xn B (B[v]: the row's residual norm plus the rounding slack of both kernels).
// Block 0 clears the CTA mask and counts the step.
__global__ void __launch_bounds__(1024) k_cert_lo(const float* C, const bf16* x, const float* B, int R, int vocab0,
                                                  float* xn, comm::ArgMax* cand, uint8_t* mask, uint32_t* stats,
                                                  float bscale, const ops::StepIn* in_d, bool sampled) {
  __shared__ float sv[1024];
  __shared__ int si[1024];
  const int b = blockIdx.x, t = threadIdx.x;
  if (b == 0) {
    for (int i = t; i < kCertCtas; i += 1024) mask[i] = 0;
    if (t == 0) stats[0] += 1;
  }
  if (b >= R) {
    if (t == 0) cand[b] = comm::ArgMax{-INFINITY, INT_MAX};
    return;
  }
  float s = 0.f;
  for (int i = t; i < kDim; i += 1024) {
    const float v = __bfloat162float(x[(size_t)b * kDim + i]);
    s = fmaf(v, v, s);
  }
  sv[t] = s;
  __syncthreads();
  if (t == 0) {
    float a = 0.f;
    for (int i = 0; i < 1024; ++i) a += sv[i];
    si[0] = __float_as_int(sqrtf(a) * 1.001f * bscale);
    xn[b] = __int_as_float(si[0]);
  }
  __syncthreads();
  const float n = __int_as_float(si[0]);
  __syncthreads();
  const float* c = C + (size_t)b * kVocabPart;
  bool use_gum = false;
  float invT = 1.f;
  uint64_t base = 0;
  if (sampled && in_d) {
    const ops::StepSamp& sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
    if (sp.temperature > 0.f) {
      use_gum = true;
      invT = 1.f / sp.temperature;
      base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
    }
  }
  const float nscale = n * invT * 1.0001f;
  const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
  float m = -INFINITY;
  int mi = INT_MAX;
  for (int i = t; i < kVocabPart; i += 1024) {
    const float score =
        use_gum ? (c[i] * invT + ops::gumbel_noise(ops::mix64(base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull)))
                : c[i];
    const float lo = score - nscale * B[i];
    if (lo > m) m = lo, mi = vocab0 + i;
  }
  sv[t] = m, si[t] = mi;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 1024; ++i)
      if (sv[i] > m || (sv[i] == m && si[i] < mi)) m = sv[i], mi = si[i];
    cand[b] = comm::ArgMax{m - eps, mi};
  }
}
// Row b: with g[b].v the largest lower bound over the ranks, a vocabulary row whose upper bound reaches it may hold
// the argmax (or Gumbel-max when DSGB10_CERT=2 and T > 0): its CTA's mask byte is set. Every logit of the row becomes
// -inf; the masked exact GEMV then writes the surviving CTAs' logits. Bit-identical to the full BF16X head.
__global__ void __launch_bounds__(1024) k_cert_mask(const float* C, const float* B, const float* xn,
                                                    const comm::ArgMax* g, int R, float* logits, uint8_t* mask,
                                                    uint32_t* stats, int force, const ops::StepIn* in_d, int vocab0,
                                                    bool relax_ok, bool sampled, bool skip_logits_init) {
  const int b = blockIdx.x, t = threadIdx.x;
  if (b >= R) return;
  const float T = g[b].v, n = xn[b];
  const bool forced = force > 0 && stats[0] % (uint32_t)force == 0;
  if (b == 0 && t == 0 && forced) stats[6] += 1;
  bool use_gum = false;
  float invT = 1.f;
  uint64_t base = 0;
  if (sampled && in_d) {
    const ops::StepSamp& sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
    if (sp.temperature > 0.f) {
      use_gum = true;
      invT = 1.f / sp.temperature;
      base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
    }
  }
  const float nscale = n * invT * 1.0001f;
  const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
  const bool all = forced || !(fabsf(T) < INFINITY) || !(n < INFINITY) || !(nscale < INFINITY);
  const float* c = C + (size_t)b * kVocabPart;
  float* l = logits + (size_t)b * kVocabPart;
  for (int i = t; i < kVocabPart; i += 1024) {
    if (!skip_logits_init) l[i] = (relax_ok && !use_gum) ? c[i] : -INFINITY;
    const float score =
        use_gum ? (c[i] * invT + ops::gumbel_noise(ops::mix64(base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull)))
                : c[i];
    if (all || !(score + nscale * B[i] + eps < T)) mask[i / kCertRowsCta] = 1;
  }
  if (relax_ok && !use_gum && t == 0 && in_d && in_d->spec == ops::kSpecVerify && !in_d->sbatch && b + 1 < R) {
    const int d = in_d->tokens[b + 1];
    if (d >= vocab0 && d < vocab0 + kVocabPart) mask[(d - vocab0) / kCertRowsCta] = 1;
  }
}
// DSGB10_CERT_CHECK: row b's argmax (or Gumbel-max when sampled) in the certified logits against the full head's (l2).
__global__ void __launch_bounds__(1024) k_cert_check(const float* logits, const float* l2, const float* C, const float* B,
                                                     const float* xn, int R, const uint8_t* mask, uint32_t* stats,
                                                     const comm::ArgMax* g, const ops::StepIn* in_d, int vocab0,
                                                     bool sampled) {
  __shared__ float sv[1024], sw[1024], sr[1024];
  __shared__ int si[1024], sj[1024];
  const int b = blockIdx.x, t = threadIdx.x;
  if (b == 0) {
    int cnt = 0;
    for (int i = t; i < kCertCtas; i += 1024) cnt += mask[i] != 0;
    si[t] = cnt;
    __syncthreads();
    if (t == 0) {
      int tot = 0;
      for (int i = 0; i < 1024; ++i) tot += si[i];
      stats[3] += (uint32_t)tot;
      if ((uint32_t)tot > stats[5]) stats[5] = (uint32_t)tot;
    }
    __syncthreads();
  }
  if (b >= R) return;
  bool use_gum = false;
  float invT = 1.f;
  uint64_t base = 0;
  if (sampled && in_d) {
    const ops::StepSamp& sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
    if (sp.temperature > 0.f) {
      use_gum = true;
      invT = 1.f / sp.temperature;
      base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
    }
  }
  const float* a = logits + (size_t)b * kVocabPart;
  const float* e = l2 + (size_t)b * kVocabPart;
  const float* c = C + (size_t)b * kVocabPart;
  const float n = xn[b];
  float m1 = -INFINITY, m2 = -INFINITY, rt = 0.f;
  int i1 = INT_MAX, i2 = INT_MAX;
  for (int i = t; i < kVocabPart; i += 1024) {
    const float gn =
        use_gum ? ops::gumbel_noise(ops::mix64(base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull)) : 0.f;
    const float v1 = use_gum ? (a[i] > -INFINITY ? a[i] * invT + gn : -INFINITY) : a[i];
    const float v2 = use_gum ? (e[i] * invT + gn) : e[i];
    if (v1 > m1) m1 = v1, i1 = i;
    if (v2 > m2) m2 = v2, i2 = i;
    rt = fmaxf(rt, fabsf(c[i] - e[i]) / (n * B[i]));
  }
  sv[t] = m1, si[t] = i1, sw[t] = m2, sj[t] = i2, sr[t] = rt;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 1024; ++i) {
      if (sv[i] > m1 || (sv[i] == m1 && si[i] < i1)) m1 = sv[i], i1 = si[i];
      if (sw[i] > m2 || (sw[i] == m2 && sj[i] < i2)) m2 = sw[i], i2 = sj[i];
      rt = fmaxf(rt, sr[i]);
    }
    atomicAdd(stats + 1, 1u);
    const bool same = __float_as_uint(m1) == __float_as_uint(m2) && i1 == i2;
    if (same) atomicAdd(stats + 7, 1u);
    else if (!(m2 < g[b].v)) atomicAdd(stats + 2, 1u);
    atomicMax(stats + 4, __float_as_uint(rt));
  }
}

// WAVE36B_MODEL_CERT_LMHEAD_G16: Row norm + StepIn sampling metadata prep for knapcio LMHEAD_G16 (STACK: 0).
__global__ void __launch_bounds__(256)
    k_cert_g16_meta(const bf16* __restrict__ x, int R, int ncand, int vocab0, float bscale,
                    const ops::StepIn* __restrict__ in_d, bool sampled, bool relax_ok, float* __restrict__ xn,
                    dsk::lmhead_g16::RowMeta* __restrict__ meta, int32_t* __restrict__ n_surv,
                    uint32_t* __restrict__ stats, comm::ArgMax* __restrict__ cand) {
  __shared__ float sv[8];
  const int b = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  if (b == 0 && t == 0) {
    n_surv[0] = 0;
    n_surv[1] = 0;
    stats[0] += 1u;
    for (int k = R; k < ncand; ++k) cand[k] = comm::ArgMax{-INFINITY, INT_MAX};
  }
  if (b >= R) return;
  float s = 0.f;
  for (int i = t; i < kDim; i += 256) {
    const float v = __bfloat162float(x[(size_t)b * kDim + i]);
    s = fmaf(v, v, s);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
  if (lane == 0) sv[warp] = s;
  __syncthreads();
  if (t == 0) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) a += sv[w];
    const float n = sqrtf(a) * 1.001f * bscale;
    xn[b] = n;
    bool use_gum = false;
    float invT = 1.f;
    uint64_t base = 0ull;
    if (sampled && in_d) {
      const ops::StepSamp& sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
      if (sp.temperature > 0.f) {
        use_gum = true;
        invT = 1.f / sp.temperature;
        base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
      }
    }
    const float nscale = n * invT * 1.0001f;
    const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
    int32_t draft_col = -1;
    if (relax_ok && !use_gum && in_d && in_d->spec == ops::kSpecVerify && !in_d->sbatch && b + 1 < R) {
      const int d = in_d->tokens[b + 1];
      if (d >= vocab0 && d < vocab0 + kVocabPart) draft_col = d - vocab0;
    }
    const uint32_t flags = (use_gum ? dsk::lmhead_g16::kRowFlagGumbel : 0u) |
                           ((n < INFINITY && nscale < INFINITY) ? dsk::lmhead_g16::kRowFlagFiniteOk : 0u);
    meta[b] = dsk::lmhead_g16::RowMeta{base, invT, nscale, eps, draft_col, flags, 0u};
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

}  // namespace

namespace {
struct CertFp4 { bool on = false; const uint8_t *h4 = nullptr, *h4s = nullptr; float* B4 = nullptr; } g_cert_fp4;
struct CertFp6 { bool on = false; uint8_t *h6 = nullptr, *h6s = nullptr; float* B6 = nullptr; } g_cert_fp6;
struct CertG16 {
  bool on = false;
  int maxr = 64;
  dsk::lmhead_g16::Planes pl{};
  dsk::lmhead_g16::Scratch sc{};
} g_cert_g16;
static_assert(sizeof(comm::ArgMax) == sizeof(dsk::lmhead_g16::ArgMax) &&
                  offsetof(comm::ArgMax, v) == offsetof(dsk::lmhead_g16::ArgMax, v) &&
                  offsetof(comm::ArgMax, i) == offsetof(dsk::lmhead_g16::ArgMax, i),
              "ArgMax ABI");
}  // namespace
static const uint8_t* wave34d_cert_fp6_ptr() {
  return g_cert_g16.on ? g_cert_g16.pl.a1 : (g_cert_fp6.on ? g_cert_fp6.h6 : nullptr);
}

void Model::Impl::cert_setup_fp4(const uint8_t* head_raw, const uint8_t* q4, const uint8_t* s4) {
  if (!cert.on || !q4 || !s4) return;
  const char* ef = getenv("DSGB10_CERT_FP4");
  if (!ef || atoi(ef) == 0) return;
  double* acc = dalloc<double>((size_t)3 * kVocabPart);
  CUDA_CHECK(cudaMemsetAsync(acc, 0, (size_t)3 * kVocabPart * 8, st));
  dspark::head_fp4_bound(head_raw, q4, s4, acc, st);
  sync();
  std::vector<double> h((size_t)3 * kVocabPart);
  CUDA_CHECK(cudaMemcpy(h.data(), acc, h.size() * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(acc));
  std::vector<float> B(kVocabPart);
  double sum = 0, mx = 0;
  for (int v = 0; v < kVocabPart; ++v) {
    const double b = 1.001 * (std::sqrt(h[3 * v]) + kDim * 0x1p-21 * (std::sqrt(h[3 * v + 1]) + std::sqrt(h[3 * v + 2])));
    B[v] = std::nextafter((float)b, INFINITY);
    sum += b, mx = std::max(mx, b);
  }
  g_cert_fp4.B4 = dalloc<float>(kVocabPart);
  CUDA_CHECK(cudaMemcpy(g_cert_fp4.B4, B.data(), (size_t)kVocabPart * 4, cudaMemcpyHostToDevice));
  g_cert_fp4.h4 = q4; g_cert_fp4.h4s = s4; g_cert_fp4.on = true;
  if (rank == 0)
    std::fprintf(stderr, "cert: rank 0: MXFP4 coarse head enabled (bound mean %.4f max %.4f)\n", sum / kVocabPart, mx);
}

void Model::Impl::cert_head(int R) {
  if (R > kCertRows) {  // W38_3_MODEL_CERT_HEAD_MP
    if (g_cert_g16.on && dsk::w38::g16_mp_enabled() && R <= dsk::w38::g16_mp_maxr()) {
      const bool use_hred = ops::head_fused_red_enabled() && ops::g_head_prep_ctx.allow_red &&
                            !cert.relax_ok && !cert.check && chead.wn == 1 && chead.mt == 2;
      if (use_hred) {
        ops::prep_head_row_info(in_d, ops::g_head_prep_ctx.mctx, ops::g_head_prep_ctx.max_mode,
                                ops::g_head_prep_ctx.has_ss, kVocabPart * rank, R,
                                logits + (size_t)ops::kHeadInfoRowOff * kVocabPart, st);
      }
      dsk::w38::launch_cert_g16_multipart(yraw, norm_w, kNormEps, hfin, R, g_cert_g16.maxr,
                                          kVocabPart * rank, kVocabPart, g_cert_g16.pl, head, head_coded,
                                          g_cert_g16.sc, ch, cert.cand, cert.gcand, cert.xn, cert.stats,
                                          cert.bscale, cert.force, cert.sampled, cert.relax_ok,
                                          (const ops::StepIn*)in_d, use_hred, logits, chead, st);
      return;
    }
    if (dsk::w38::wide_cert_enabled() && dsk::w38::wide_cert_state().on && head_coded && R <= kMaxRows) {
      dsk::w38::launch_cert_head_wide(yraw, norm_w, kNormEps, hfin, yq, ys, R, kVocabPart * rank, head,
                                      cert.h8, cert.h8s, cert.B, ch, (const ops::StepIn*)in_d, cert.sampled,
                                      cert.relax_ok, cert.force, cert.bscale, cert.check, cert.stats, logits, st);
      return;
    }
    die("model: a certified body of %d rows", R);
  }
  const int ncand = (R + 1) & ~1;
  const bool use_hred = ops::head_fused_red_enabled() && ops::g_head_prep_ctx.allow_red && !cert.relax_ok &&
                        !cert.check && chead.wn == 1 && chead.mt == 2;
  if (use_hred) {
    ops::prep_head_row_info(in_d, ops::g_head_prep_ctx.mctx, ops::g_head_prep_ctx.max_mode,
                            ops::g_head_prep_ctx.has_ss, kVocabPart * rank, R,
                            logits + (size_t)ops::kHeadInfoRowOff * kVocabPart, st);
  }
  const bool use_g16 = g_cert_g16.on && R <= g_cert_g16.maxr;
  dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st,
               use_g16 ? 32 * chead.wn * chead.wk : 0);
  if (use_g16) {
    dsk::lmhead_g16::ArgMax* cand_g = reinterpret_cast<dsk::lmhead_g16::ArgMax*>(cert.cand);
    const dsk::lmhead_g16::ArgMax* gcand_g = reinterpret_cast<const dsk::lmhead_g16::ArgMax*>(cert.gcand);
    attn::launch(k_cert_g16_meta, dim3(R), dim3(256), 0, st, true, (const bf16*)hfin, R, ncand, kVocabPart * rank,
                 cert.bscale, (const ops::StepIn*)in_d, cert.sampled, cert.relax_ok, cert.xn, g_cert_g16.sc.meta,
                 g_cert_g16.sc.n_surv, cert.stats, cert.cand);
    dsk::lmhead_g16::stage1_and_seed(hfin, R, g_cert_g16.pl, head, head_coded, kVocabPart * rank, g_cert_g16.sc.meta,
                                     g_cert_g16.sc, cand_g, st);
    comm::argmax_rows(ch, cert.cand, cert.gcand, ncand, st);
    const dsk::HeadRedArgs hred{
        use_hred ? reinterpret_cast<dsk::HeadCtaPart*>(logits + (size_t)ops::kHeadPartRowOff * kVocabPart) : nullptr,
        use_hred ? reinterpret_cast<const dsk::HeadRowInfo*>(logits + (size_t)ops::kHeadInfoRowOff * kVocabPart)
                 : nullptr,
        kVocabPart * rank, 0};
    dsk::lmhead_g16::filter_stage2_exact(hfin, R, g_cert_g16.pl, head, head_coded, kVocabPart * rank,
                                         g_cert_g16.sc.meta, gcand_g, g_cert_g16.sc, logits, cert.stats, cert.force,
                                         cert.relax_ok, use_hred, hred, kVocabPart / kCertRowsCta, st);
    ops::g_head_part_ctas = use_hred ? (kVocabPart / kCertRowsCta) : 0;
    if (cert.check) {
      for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
        const int m = std::min(kDecodeRows, R - r0);
        dsk::gemv_bf16x_norm(yraw + (size_t)r0 * kDim, norm_w, kNormEps, m, head, kVocabPart, kDim,
                             cert.logits2 + (size_t)r0 * kVocabPart, nullptr, chead, st);
      }
      attn::launch(k_cert_check, dim3(ncand), dim3(1024), 0, st, false, (const float*)logits,
                   (const float*)cert.logits2, (const float*)cert.clog, (const float*)g_cert_g16.pl.b1,
                   (const float*)cert.xn, R, (const uint8_t*)cert.mask, cert.stats, (const comm::ArgMax*)cert.gcand,
                   (const ops::StepIn*)in_d, kVocabPart * rank, cert.sampled);
    }
    return;
  }
  const bool fp4 = g_cert_fp4.on && R <= dsk::kLowRows;
  const bool fp6 = !fp4 && g_cert_fp6.on;
  const float* Bptr = fp4 ? g_cert_fp4.B4 : (fp6 ? g_cert_fp6.B6 : cert.B);
  if (R > dsk::kMaxRows) {
    if (fp6)
      dsk::gemm_fp6w_f32_p(hfin, R, g_cert_fp6.h6, g_cert_fp6.h6s, kVocabPart, kDim, cert.clog, st);
    else
      dsk::gemm_fp8w_f32_p(hfin, R, cert.h8, cert.h8s, kVocabPart, kDim, cert.clog, st);
  } else if (fp4) {
    dsk::gemv_fp4w_f32(hfin, R, g_cert_fp4.h4, g_cert_fp4.h4s, kVocabPart, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);
  } else if (fp6) {
    dsk::gemv_fp6w_f32(hfin, R, g_cert_fp6.h6, g_cert_fp6.h6s, kVocabPart, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);
  } else {
    dsk::gemv_fp8w_f32(hfin, R, cert.h8, cert.h8s, kVocabPart, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);
  }
  attn::launch(k_cert_lo, dim3(ncand), dim3(1024), 0, st, false, (const float*)cert.clog, (const bf16*)hfin,
               (const float*)Bptr, R, kVocabPart * rank, cert.xn, cert.cand, cert.mask, cert.stats, cert.bscale,
               (const ops::StepIn*)in_d, cert.sampled);
  comm::argmax_rows(ch, cert.cand, cert.gcand, ncand, st);
  attn::launch(k_cert_mask, dim3(ncand), dim3(1024), 0, st, false, (const float*)cert.clog, (const float*)Bptr,
               (const float*)cert.xn, (const comm::ArgMax*)cert.gcand, R, logits, cert.mask, cert.stats, cert.force,
               (const ops::StepIn*)in_d, kVocabPart * rank, cert.relax_ok, cert.sampled, use_hred);
  if (use_hred) {
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      const dsk::HeadRedArgs hred{reinterpret_cast<dsk::HeadCtaPart*>(logits + (size_t)ops::kHeadPartRowOff * kVocabPart),
                                  reinterpret_cast<const dsk::HeadRowInfo*>(logits + (size_t)ops::kHeadInfoRowOff * kVocabPart),
                                  kVocabPart * rank, r0};
      dsk::gemv_bf16x_masked_red(hfin + (size_t)r0 * kDim, m, head, kVocabPart, kDim,
                                 logits + (size_t)r0 * kVocabPart, chead, cert.mask, hred, st);
    }
    ops::g_head_part_ctas = kVocabPart / kCertRowsCta;
  } else {
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      dsk::gemv_bf16x_masked(hfin + (size_t)r0 * kDim, m, head, kVocabPart, kDim,
                             logits + (size_t)r0 * kVocabPart, chead, cert.mask, st);
    }
    ops::g_head_part_ctas = 0;
  }
  if (cert.check) {
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      dsk::gemv_bf16x_norm(yraw + (size_t)r0 * kDim, norm_w, kNormEps, m, head, kVocabPart, kDim,
                           cert.logits2 + (size_t)r0 * kVocabPart, nullptr, chead, st);
    }
    attn::launch(k_cert_check, dim3(ncand), dim3(1024), 0, st, false, (const float*)logits, (const float*)cert.logits2,
                 (const float*)cert.clog, (const float*)Bptr, (const float*)cert.xn, R, (const uint8_t*)cert.mask,
                 cert.stats, (const comm::ArgMax*)cert.gcand, (const ops::StepIn*)in_d, kVocabPart * rank, cert.sampled);
  }
}

// The bound of every vocabulary row of this rank's slice, from the raw bf16 head and its FP8 copy (bind_spec, before the
// head is coded): B[v] = 1.001 (||w_v - w8_v|| + K 2^-21 (||w_v|| + ||w8_v||)). Then |exact kernel's logit - FP8 kernel's|
// <= ||x|| B[v]: Cauchy-Schwarz on the residual, and each kernel's fp32 sums within K 2^-21 sum |w x| of the true dot.
void Model::Impl::cert_setup(const uint8_t* head_raw, const uint8_t* q, const uint8_t* s) {
  const char* e = getenv("DSGB10_CERT");
  const int cm = e ? atoi(e) : 0;
  if (cm == 0) return;
  cert.relax_ok = getenv("DSGB10_RELAX") != nullptr || getenv("DSGB10_RELAX_P") != nullptr;
  // Opt in only when RELAX is greedy-only. k_spec_in still excludes top-k,
  // truncated top-p and logprob requests; k_cert_mask keeps greedy draft logits.
  const char* split = getenv("DSGB10_CERT_GREEDY_RELAX");
  const char* max_t = getenv("DSGB10_RELAX_MAXT");
  const bool greedy_only = split && !std::strcmp(split, "1") && max_t && !std::strcmp(max_t, "0");
  cert.sampled = (cm >= 2) && (!cert.relax_ok || greedy_only);
  double* acc = dalloc<double>((size_t)3 * kVocabPart);
  CUDA_CHECK(cudaMemsetAsync(acc, 0, (size_t)3 * kVocabPart * 8, st));
  dspark::head_fp8_bound(head_raw, q, s, acc, st);
  sync();
  std::vector<double> h((size_t)3 * kVocabPart);
  CUDA_CHECK(cudaMemcpy(h.data(), acc, h.size() * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(acc));
  std::vector<float> B(kVocabPart);
  double sum = 0, mx = 0;
  for (int v = 0; v < kVocabPart; ++v) {
    const double b = 1.001 * (std::sqrt(h[3 * v]) + kDim * 0x1p-21 * (std::sqrt(h[3 * v + 1]) + std::sqrt(h[3 * v + 2])));
    B[v] = std::nextafter((float)b, INFINITY);
    sum += b, mx = std::max(mx, b);
  }
  cert.B = dalloc<float>(kVocabPart);
  CUDA_CHECK(cudaMemcpy(cert.B, B.data(), (size_t)kVocabPart * 4, cudaMemcpyHostToDevice));
  cert.h8 = q, cert.h8s = s;
  cert.clog = dalloc<float>((size_t)kCertRows * kVocabPart);
  cert.xn = dalloc<float>(kCertRows);
  cert.cand = dalloc<comm::ArgMax>(kCertRows);
  cert.gcand = dalloc<comm::ArgMax>(kCertRows);
  cert.mask = dalloc<uint8_t>(kCertCtas);
  cert.stats = dalloc<uint32_t>(8);
  CUDA_CHECK(cudaMemset(cert.stats, 0, 32));
  CUDA_CHECK(cudaMemset(cert.mask, 0, kCertCtas));
  cert.check = getenv("DSGB10_CERT_CHECK") && atoi(getenv("DSGB10_CERT_CHECK")) != 0;
  if (cert.check) cert.logits2 = dalloc<float>((size_t)kCertRows * kVocabPart);
  cert.force = getenv("DSGB10_CERT_FORCE") ? atoi(getenv("DSGB10_CERT_FORCE")) : 0;
  cert.bscale = getenv("DSGB10_CERT_BSCALE") ? (float)atof(getenv("DSGB10_CERT_BSCALE")) : 1.f;
  if (!(cert.bscale >= 1.f)) die("model: DSGB10_CERT_BSCALE below 1");
  cert.on = true;
  std::fprintf(stderr, "cert: rank %d: certified head on (FP8 coarse read; sampled %d; bound mean %.4f max %.4f; check %d force %d bscale %g relax_ok %d)\n",
               rank, (int)cert.sampled, sum / kVocabPart, mx, (int)cert.check, cert.force, cert.bscale, (int)cert.relax_ok);
  if (dsk::w38::wide_cert_enabled()) {  // W38_3_MODEL_CERT_SETUP
    dsk::w38::init_wide_cert(rank, kVocabPart, kDim, h.data(), cert.check);
  }
  const char* eg16 = getenv("DSGB10_LMHEAD_G16");
  if (eg16 && atoi(eg16) != 0) {
    const int sms = dsk::lmhead_g16::configure();
    g_cert_g16.pl.a1 = dalloc<uint8_t>((size_t)(kVocabPart / dsk::lmhead_g16::kTileRows) * dsk::lmhead_g16::kTileBytes);
    g_cert_g16.pl.a2 = dalloc<uint8_t>((size_t)kVocabPart * dsk::lmhead_g16::kRowBytes);
    g_cert_g16.pl.b1 = dalloc<float>(kVocabPart);
    g_cert_g16.pl.b2 = dalloc<float>(kVocabPart);
    double g16_stats[4] = {};
    dsk::lmhead_g16::encode_bf16_l2(head_raw, kVocabPart, kDim, g_cert_g16.pl, g16_stats, st);
    g_cert_g16.sc.y1 = cert.clog;
    g_cert_g16.sc.ub1 = dalloc<float>((size_t)kCertRows * kVocabPart);
    g_cert_g16.sc.cand_u64 = dalloc<uint64_t>((size_t)kCertRows * sms * dsk::lmhead_g16::kScanWarps);
    g_cert_g16.sc.ids1 = dalloc<int32_t>(kVocabPart);
    g_cert_g16.sc.ids2 = dalloc<int32_t>(kVocabPart);
    g_cert_g16.sc.masks1 = dalloc<uint64_t>(kVocabPart);
    g_cert_g16.sc.masks2 = dalloc<uint64_t>(kVocabPart);
    g_cert_g16.sc.n_surv = dalloc<int32_t>(4);
    g_cert_g16.sc.meta = dalloc<dsk::lmhead_g16::RowMeta>(kCertRows);
    g_cert_g16.sc.sms = sms;
    CUDA_CHECK(cudaMemset(g_cert_g16.sc.n_surv, 0, 16));
    const char* eg16m = getenv("DSGB10_LMHEAD_G16_MAXR");
    g_cert_g16.maxr = (eg16m && atoi(eg16m) > 0) ? atoi(eg16m) : 64;
    g_cert_g16.on = true;
    if (rank == 0) {  // W38_3_MODEL_CERT_SETUP_G16_LOG
      std::fprintf(stderr,
                   "cert: rank 0: LMHEAD_G16 two-plane 4-bit G16 enabled (A1=%.2f MB + A2=%.2f MB, sms=%d; "
                   "B1 mean %.4f max %.4f, B2 mean %.4f max %.4f)\n",
                   (double)(kVocabPart / 8) * dsk::lmhead_g16::kTileBytes / 1e6,
                   (double)kVocabPart * dsk::lmhead_g16::kRowBytes / 1e6, sms, g16_stats[0], g16_stats[1],
                   g16_stats[2], g16_stats[3]);
      if (dsk::w38::g16_mp_enabled())
        std::fprintf(stderr,
                     "w38: rank 0: DSGB10_LMHEAD_G16_MP=1 (Multi-Part LMHEAD_G16 for M=65..%d in %d-row chunks, 0-ULP)\n",
                     dsk::w38::g16_mp_maxr(), g_cert_g16.maxr);
    }
  }
  const char* e6 = getenv("DSGB10_CERT_FP6");
  if ((!g_cert_g16.on && (!e6 || atoi(e6) != 0)) || (e6 && atoi(e6) != 0)) {
    const size_t ntiles = (size_t)(kVocabPart / 8) * (kDim / 64);
    g_cert_fp6.h6 = dalloc<uint8_t>(ntiles * 384);
    g_cert_fp6.h6s = dalloc<uint8_t>(ntiles * 16);
    double* acc6 = dalloc<double>((size_t)3 * kVocabPart);
    CUDA_CHECK(cudaMemsetAsync(acc6, 0, (size_t)3 * kVocabPart * 8, st));
    dsk::quant_bf16_l2_to_mxf6_bound(head_raw, g_cert_fp6.h6, g_cert_fp6.h6s, acc6, kVocabPart, kDim, st);
    sync();
    std::vector<double> h6v((size_t)3 * kVocabPart);
    CUDA_CHECK(cudaMemcpy(h6v.data(), acc6, h6v.size() * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(acc6));
    std::vector<float> B6(kVocabPart);
    double sum6 = 0, mx6 = 0;
    for (int v = 0; v < kVocabPart; ++v) {
      const double b = 1.001 * (std::sqrt(h6v[3 * v]) + kDim * 0x1p-21 * (std::sqrt(h6v[3 * v + 1]) + std::sqrt(h6v[3 * v + 2])));
      B6[v] = std::nextafter((float)b, INFINITY);
      sum6 += b, mx6 = std::max(mx6, b);
    }
    g_cert_fp6.B6 = dalloc<float>(kVocabPart);
    CUDA_CHECK(cudaMemcpy(g_cert_fp6.B6, B6.data(), (size_t)kVocabPart * 4, cudaMemcpyHostToDevice));
    g_cert_fp6.on = true;
    if (rank == 0)
      std::fprintf(stderr, "cert: rank 0: MXFP6 E2M3 coarse head enabled (129.3 MB vs 165.5 MB FP8; bound mean %.4f max %.4f)\n",
                   sum6 / kVocabPart, mx6);
  }
}

void Model::Impl::forward_rows(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  detail::g_xrows = R;
  const bool lead = rank == 0 && sink;
  const bool inj = flags & kFlagInject, sub_in = flags & kFlagInjectSub, dumps = (flags & kFlagDump) && lead;
  g_w38_ffn_normed_layer = -1;  // W38_4_FUSED_AR_MHC_MODEL_FWD_RESET
  g_w38_attn_normed_layer = -1;
  g_w38_inj_active = inj;
  ops::embed(embed, tok_d, R, x, pm[0], st);
  // Each sublayer starts from yraw, its input collapsed by the pre mix but not yet normed: the
  // all-reduce kernel ending the previous sublayer makes it; here only where the stream changed since.
  if (loop_depth >= 2 && loop_st.loaded && opt.first_layer == 0 && opt.n_layers == kLayers) {
    loop_pass = 0;
    for (int L = 0; L < loop_st.core_start; ++L) {
      bool fresh = L == 0;
      if (engram_layer(L) && store) {
        engram_apply(L, R);
        fresh = true;
      }
      if (fresh) attn::hc_pre(U(x), pm[L & 1], R, nullptr, U(yraw), nullptr, st);
      attention(L, R, ctx, dumps, sub_in, sink, pos0);
      ffn(L, R, dumps, sink, pos0);
    }
    CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_x, x, (size_t)R * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_pm, pm[loop_st.core_start & 1], (size_t)R * kHc * 4, cudaMemcpyDeviceToDevice, st));
    for (int p = 0; p < loop_depth; ++p) {
      loop_pass = p;
      if (p > 0) {
        if (p == loop_depth - 1 && loop_st.cd_omega != 0.f)
          CUDA_CHECK(cudaMemcpyAsync(loop_st.s_prev, x, (size_t)R * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
        loop::entry_apply(x, loop_st.anchor_x, x, loop_st.entry_for_pass(p), loop_st, R, st);
        CUDA_CHECK(cudaMemcpyAsync(pm[loop_st.core_start & 1], loop_st.anchor_pm, (size_t)R * kHc * 4, cudaMemcpyDeviceToDevice, st));
        attn::hc_pre(U(x), pm[loop_st.core_start & 1], R, nullptr, U(yraw), nullptr, st);
      }
      for (int L = loop_st.core_start; L < loop_st.core_end; ++L) {
        attention(L, R, ctx, dumps, sub_in, sink, pos0);
        ffn(L, R, dumps, sink, pos0);
      }
    }
    loop_pass = 0;
    if (loop_st.cd_omega != 0.f) {
      loop::loop_cd(x, x, loop_st.s_prev, loop_st.cd_omega, R, st);
      attn::hc_pre(U(x), pm[loop_st.core_end & 1], R, nullptr, U(yraw), nullptr, st);
    }
    for (int L = loop_st.core_end; L < opt.n_layers; ++L) {
      if (mh_on && L >= kSpecLayer0) spec_hidden(L, R);
      attention(L, R, ctx, dumps, sub_in, sink, pos0);
      ffn(L, R, dumps, sink, pos0);
    }
  } else {
    loop_pass = 0;
    bool mh_async_launched = false;
    for (int L = opt.first_layer; L < opt.n_layers; ++L) {
      bool fresh = L == opt.first_layer;
      if (inj && L > 0) {  // golden block inputs
        inject(sink, L, "x", pos0, R, x, kHcDim * 2);
        inject(sink, L, "pre_mix", pos0, R, pm[L & 1], kHc * 4);
        fresh = true;
      }
      if (engram_layer(L) && store) {
        engram_apply(L, R);
        if (dumps) dump(sink, L, "engram_out", pos0, R, x, kHcDim * 2);
        fresh = true;
      }
      if (mh_on && L >= kSpecLayer0) {
        spec_hidden(L, R);  // DSpark's main_hidden: the layer's input stream
        if (L == opt.n_layers - 1 && mh_async_mode > 0 && spec && spec->draft) {
          if (mh_async_mode == 1) {
            CUDA_CHECK(cudaEventRecord(ev_mh_fork, st));
            CUDA_CHECK(cudaStreamWaitEvent(smh, ev_mh_fork, 0));
            spec->draft->accept_async_proj(spec->mh, R, smh);
            mh_async_launched = true;
          } else if (mh_async_mode == 2 && R >= 2 && R <= 256) {
            CUDA_CHECK(cudaEventRecord(ev_mh_fork, st));
            CUDA_CHECK(cudaStreamWaitEvent(smh, ev_mh_fork, 0));
            spec->draft->accept_wide_async_proj(spec->mh, R, smh);
            mh_async_launched = true;
          }
        }
      }
      if (fresh) attn::hc_pre(U(x), pm[L & 1], R, nullptr, U(yraw), nullptr, st);
      attention(L, R, ctx, dumps, sub_in, sink, pos0);
      ffn(L, R, dumps, sink, pos0);
    }
    if (mh_async_launched && ((flags & kFlagNoHead) && !(flags & kFlagLogits))) {
      CUDA_CHECK(cudaEventRecord(ev_mh_done, smh));
      CUDA_CHECK(cudaStreamWaitEvent(st, ev_mh_done, 0));
      mh_async_launched = false;
    }
    { static const int l2w_j = getenv("DSGB10_L2PF_WIDE_POST") ? atoi(getenv("DSGB10_L2PF_WIDE_POST")) : 0; if (sc && (R <= kDecodeRows || l2w_j)) join(sc); }
    if (dumps) {
      dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st);
      dump(sink, -1, "final_pre_norm", pos0, R, yraw, kDim * 2);
      dump(sink, -1, "final_hidden", pos0, R, hfin, kDim * 2);
    }
    if ((flags & kFlagNoHead) && !(flags & kFlagLogits)) return;
    forward_head(R, cert_cap, flags, sink, pos0);
    if (mh_async_launched) {
      CUDA_CHECK(cudaEventRecord(ev_mh_done, smh));
      CUDA_CHECK(cudaStreamWaitEvent(st, ev_mh_done, 0));
    }
    return;
  }
  { static const int l2w_j = getenv("DSGB10_L2PF_WIDE_POST") ? atoi(getenv("DSGB10_L2PF_WIDE_POST")) : 0; if (sc && (R <= kDecodeRows || l2w_j)) join(sc); }
  // final norm (fused into the vocab-split head; yraw is the final collapse) and the sampling
  if (dumps) {
    dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st);
    dump(sink, -1, "final_pre_norm", pos0, R, yraw, kDim * 2);
    dump(sink, -1, "final_hidden", pos0, R, hfin, kDim * 2);
  }
  if ((flags & kFlagNoHead) && !(flags & kFlagLogits)) return;
  forward_head(R, cert_cap, flags, sink, pos0);
}

void Model::Impl::forward_head(int R, bool use_cert, uint32_t flags, Sink* sink, int pos0) {
  const bool lead = rank == 0 && sink;
  const bool dumps = (flags & kFlagDump) && lead;
  const bool want_logits = (flags & kFlagLogits) != 0;
  const bool hred_ok = ops::head_fused_red_enabled() && ops::g_head_prep_ctx.allow_red && !dumps && !want_logits;
  ops::g_head_part_ctas = 0;
  static const bool headg = !getenv("DSGB10_HEADG") || atoi(getenv("DSGB10_HEADG")) != 0;
  if (use_cert) {
    if (want_logits || dumps) {
      const bool prev_allow = ops::g_head_prep_ctx.allow_red;
      ops::g_head_prep_ctx.allow_red = false;
      cert_head(R);
      ops::g_head_prep_ctx.allow_red = prev_allow;
    } else {
      cert_head(R);
    }
  } else if (R > kCertRows && R <= kMaxRows && cert.on && dsk::w38::wide_cert_enabled() &&
             dsk::w38::wide_cert_state().on && head_coded && !dumps && !want_logits && !detail::g_xbody) {
    // W38_3_MODEL_FORWARD_HEAD_WIDE_CERT
    dsk::w38::launch_cert_head_wide(yraw, norm_w, kNormEps, hfin, yq, ys, R, kVocabPart * rank, head,
                                    cert.h8, cert.h8s, cert.B, ch, (const ops::StepIn*)in_d, cert.sampled,
                                    cert.relax_ok, cert.force, cert.bscale, cert.check, cert.stats, logits, st);
  } else if (R > kDecodeRows && headg) {
    static const int h128 = getenv("DSGB10_HEADG_128") ? atoi(getenv("DSGB10_HEADG_128")) : 0;
    static const int h256 = getenv("DSGB10_HEADG_256") ? atoi(getenv("DSGB10_HEADG_256")) : 0;
    static const bool headg_climb = (h128 > 0 || h256 > 0);
    static const char* head_gemm_env = getenv("DSGB10_HEAD_GEMM");
    static const bool head_gemm = head_gemm_env ? (atoi(head_gemm_env) != 0) : !(h128 > 0 || h256 == 1);
    static const int head_gemm_min = [] {
      const char* e = getenv("DSGB10_HEAD_GEMM_MIN");
      int v = e ? atoi(e) : 20;
      return v < kDecodeRows + 1 ? kDecodeRows + 1 : v;
    }();
    const bool hybrid_256_skip_gemm = (h256 >= 2) && (!hred_ok || R > ops::kHeadPartRowOff);
    if (head_gemm && !hybrid_256_skip_gemm && head_coded && !dumps && !detail::g_xbody && R >= head_gemm_min && R <= 640) {
      if (hred_ok && R <= ops::kHeadPartRowOff) {
        ops::prep_head_row_info(in_d, ops::g_head_prep_ctx.mctx, ops::g_head_prep_ctx.max_mode,
                                ops::g_head_prep_ctx.has_ss, kVocabPart * rank, R,
                                logits + (size_t)ops::kHeadInfoRowOff * kVocabPart, st);
        const dsk::HeadRedArgs hred{
            reinterpret_cast<dsk::HeadCtaPart*>(logits + (size_t)ops::kHeadPartRowOff * kVocabPart),
            reinterpret_cast<const dsk::HeadRowInfo*>(logits + (size_t)ops::kHeadInfoRowOff * kVocabPart),
            kVocabPart * rank, 0};
        dsk::gemm_bf16x_head_red(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, logits, hfin, hred, st);
        ops::g_head_part_ctas = kVocabPart / 64;
      } else {
        dsk::gemm_bf16x_head(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, logits, hfin, st);
      }
    } else {
      static const bool headpre = getenv("DSGB10_HEADG") && atoi(getenv("DSGB10_HEADG")) >= 2;
      // gemv_bf16_norm_rows supports up to 256 rows per call with prenorm (G=2..16), 64 without;
      // DSGB10_HEADG_128=1 / DSGB10_HEADG_256=1|2 routes to climb1214 bounded 32-acc/lane KU=1 & 80 KiB SMEM-cache.
      const int hchunk = headg_climb ? (h256 > 0 ? 256 : 128) : ((headpre && !dumps) ? 256 : 64);
      for (int r0 = 0; r0 < R; r0 += hchunk) {
        const int m = std::min(hchunk, R - r0);
        const bf16* hin = yraw + (size_t)r0 * kDim;
        float* lo = logits + (size_t)r0 * kVocabPart;
        bf16* hp = (headpre || (headg_climb && m > 64)) && !dumps ? hfin + (size_t)r0 * kDim : nullptr;
        if (m > kDecodeRows)
          dsk::gemv_bf16_norm_rows(hin, norm_w, kNormEps, m, head, head_coded, kVocabPart, kDim, lo, chead, st, hp);
        else if (head_coded)
          dsk::gemv_bf16x_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, st);
        else
          dsk::gemv_bf16_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, st);
      }
    }
  } else {
    const bool use_r16_hred = hred_ok && R <= kDecodeRows && chead.wn * 8 * chead.mt == 16;
    if (use_r16_hred) {
      ops::prep_head_row_info(in_d, ops::g_head_prep_ctx.mctx, ops::g_head_prep_ctx.max_mode,
                              ops::g_head_prep_ctx.has_ss, kVocabPart * rank, R,
                              logits + (size_t)ops::kHeadInfoRowOff * kVocabPart, st);
    }
    for (int r0 = 0, hg = R > dsk::kLowRows && R <= kDecodeRows && (r16_exact() & 32) ? dsk::kLowRows : kDecodeRows; r0 < R; r0 += hg) {  // wide64: the head GEMVs in groups of kDecodeRows rows (exact: of 8)
      const int m = std::min(hg, R - r0);
      const bf16* hin = yraw + (size_t)r0 * kDim;
      float* lo = logits + (size_t)r0 * kVocabPart;
      if (use_r16_hred) {
        const dsk::HeadRedArgs hred{
            reinterpret_cast<dsk::HeadCtaPart*>(logits + (size_t)ops::kHeadPartRowOff * kVocabPart),
            reinterpret_cast<const dsk::HeadRowInfo*>(logits + (size_t)ops::kHeadInfoRowOff * kVocabPart),
            kVocabPart * rank, r0};
        if (head_coded) dsk::gemv_bf16x_norm_red(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, chead, hred, st);
        else dsk::gemv_bf16_norm_red(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, chead, hred, st);
      } else {
        if (head_coded) dsk::gemv_bf16x_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, st);
        else dsk::gemv_bf16_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, st);
      }
    }
    if (use_r16_hred) ops::g_head_part_ctas = kVocabPart / 16;
  }
  if (flags & kFlagLogits) {
    if (!lgath) lgath = dalloc<float>((size_t)kRanks * kMaxRows * kVocabPart);
    comm::allgather(ch, logits, lgath, (size_t)R * kVocabPart * 4, st);
    if (lead) {
      sync();
      std::vector<float> g((size_t)kRanks * R * kVocabPart), full((size_t)R * kVocab);
      CUDA_CHECK(cudaMemcpy(g.data(), lgath, g.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < kRanks; ++r)
        for (int p = 0; p < R; ++p)
          std::memcpy(&full[(size_t)p * kVocab + (size_t)r * kVocabPart], &g[((size_t)r * R + p) * kVocabPart],
                      kVocabPart * 4);
      sink->logits(pos0, R, full.data());
    }
  }
}

// 0-layer exact-hit warm replay: RMSNorm + LM head + ops::sample on the slot's 10 KB last_hidden.
uint64_t Model::Impl::launch_sample_hidden(int pos, int32_t tok, const Sampling& sp, int handle) {
  if (!bound) die("model: sample_hidden before bind");
  const int s = cur_slot;
  if (s < 0 || s >= nslots || slot_lh_pos[s] != pos + 1)
    die("model: sample_hidden at pos %d on slot %d, but slot_lh_pos=%d", pos, s,
        (s >= 0 && s < nslots) ? slot_lh_pos[s] : -1);
  if (handle >= 0) slot_lh_handle[s] = handle;
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  const int ev_slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[ev_slot], st));
  ops::StepIn& in = next_in(n, 1, pos, &tok, sp);
  in.spec = ops::kSpecOff;
  ops::step_in(in_h, in_ctr, fb, in_d, st);
  const bf16* last = slot_last_hidden + (size_t)s * kDim;
  if (head_coded)
    dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
  else
    dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
  ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, kDecodeRows, dsml_state);
  CUDA_CHECK(cudaEventRecord(ev_end[ev_slot], st));
  n_steps = n + 1;
  return n;
}

// ---- Model ----------------------------------------------------------------------------------------

Model::Model(int rank, const Options& opt) : d_(std::make_unique<Impl>(rank, opt)) {}
Model::~Model() = default;
void Model::bind(dsw::WeightFile& wf, comm::Ring& ring) { d_->bind(wf, ring); }
void Model::bind_ring2(comm::Ring& ring) { d_->ch2 = ring.dev(), d_->has_ch2 = true; }
size_t Model::code_head(int* raw_tiles) { return d_->code_head(raw_tiles); }
void Model::use_slot(int s) { d_->use_slot(s); }
int Model::slot() const { return d_->cur_slot; }
int Model::slots() const { return d_->nslots; }
int Model::slot_ctx(int s) const { return d_->slot_ctx_[s]; }
void Model::set_engram(const engram::HashMap* map, engram::Store* store) {
  d_->emap = map;
  d_->store = store;
}
uint64_t Model::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, uint32_t flags, Sink* sink) {
  return d_->launch(R, pos0, tokens, sp, flags, sink);
}
void Model::engram_late(int pos0, int R, const int32_t* tokens) { d_->engram_late(pos0, R, tokens); }
uint64_t Model::launch_batch(const Batch& b) { return d_->launch_batch(b); }
uint64_t Model::launch_sample_hidden(int pos, int32_t tok, const Sampling& sp, int handle) {
  return d_->launch_sample_hidden(pos, tok, sp, handle);
}
void Model::engram_late_batch(const int32_t* tokens) { d_->engram_late_batch(tokens); }
void Model::engram_late_rows(int R, const int32_t* tokens, const int32_t* pos, const int32_t* slot) {
  d_->engram_late_rows(R, tokens, pos, slot);
}
const SampleOut& Model::wait(uint64_t n) { return d_->wait(n); }
void Model::guard_seed(int slot, int pos0, int32_t tok0, int32_t guard) {
  static const bool off = getenv("DSGB10_GUARD_SEED") && atoi(getenv("DSGB10_GUARD_SEED")) == 0;  // fq: A/B only
  if (off || !(guard & kGuardSeeded) || !d_->dsml_state || slot < 0 || slot >= d_->nslots) return;
  const int u = std::min(std::max(d_->unit_of[slot], 0), kMaxUnits - 1);
  k_guard_seed<<<1, 32, 0, d_->st>>>(d_->dsml_state, u, pos0, tok0, guard);
  CUDA_CHECK(cudaGetLastError());
}
void Model::set_ctl(uint64_t v, uint64_t hi) {
  __atomic_store_n(d_->ctl_h + 1, hi, __ATOMIC_RELEASE);
  __atomic_store_n(d_->ctl_h, v, __ATOMIC_RELEASE);
}
void Model::step(const Ctl& c, int32_t* sampled, Sink* sink) {
  Sampling sp;
  sp.temperature = c.temperature;
  sp.seed = c.seed;
  const SampleOut& o = d_->wait(d_->launch(c.rows, c.pos0, c.tokens, sp, c.flags, sink));
  for (int r = 0; r < c.rows; ++r) sampled[r] = o.row[r].token;
}
void Model::reset() { d_->hist.clear(); }
void Model::set_images(int n, const int32_t* lo, const int32_t* hi, const uint16_t* rows) {
  Impl& I = *d_;
  I.img_span.clear(), I.img_row0.clear();
  size_t total = 0;
  for (int i = 0; i < n; ++i) {
    if (hi[i] <= lo[i] || lo[i] < 0 || (i && lo[i] < hi[i - 1])) die("model: image span %d [%d, %d)", i, lo[i], hi[i]);
    I.img_span.emplace_back(lo[i], hi[i]), I.img_row0.push_back(total), total += hi[i] - lo[i];
  }
  if (!n) return;
  if (total > I.img_cap) {
    I.drain();  // a chunk in flight may still read the old buffer
    if (I.img_rows) CUDA_CHECK(cudaFreeHost(I.img_rows));
    I.img_cap = std::max(total, (size_t)2048);
    I.img_rows = detail::halloc<uint16_t>(I.img_cap * kDim);
  }
  I.drain();
  std::memcpy(I.img_rows, rows, total * kDim * 2);
}
void Model::set_pos_stride(int stride, int group) {
  d_->pos_stride = std::max(1, stride);
  d_->pos_group = std::max(1, group);
}

void Model::set_route_shift(int shift, int group) {
  group = std::max(1, group);
  if (shift == d_->route_shift && group == d_->route_group) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  for (auto& g : d_->graphs) CUDA_CHECK(cudaGraphExecDestroy(g.second));
  d_->graphs.clear();
  d_->route_shift = shift;
  d_->route_group = group;
}
float Model::last_gpu_ms() const {
  const int slot = (int)(d_->last_n % ops::kOutSlots);
  CUDA_CHECK(cudaEventSynchronize(d_->ev_end[slot]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_beg[slot], d_->ev_end[slot]));
  return ms;
}
void Model::prefill_split(float ms[4]) const {
  CUDA_CHECK(cudaEventSynchronize(d_->ev_pf[4]));
  for (int i = 0; i < 4; ++i) CUDA_CHECK(cudaEventElapsedTime(&ms[i], d_->ev_pf[i], d_->ev_pf[i + 1]));
}
void Model::mark(int i) { CUDA_CHECK(cudaEventRecord(d_->ev_mark[i], d_->st)); }
float Model::mark_ms(int i, int j) const {
  CUDA_CHECK(cudaEventSynchronize(d_->ev_mark[j]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_mark[i], d_->ev_mark[j]));
  return ms;
}
float Model::last_logit(int r) const { return d_->out_h[d_->last_n % ops::kOutSlots].row[r].value; }
int Model::graph_count() const { return (int)d_->graphs.size(); }
bool Model::cert_stats(uint32_t out[8]) const {
  if (!d_->cert.on) return false;
  CUDA_CHECK(cudaMemcpy(out, d_->cert.stats, 32, cudaMemcpyDeviceToHost));
  return true;
}
void Model::set_loop_depth(int d) { d_->loop_depth = (d >= 2 && d_->loop_st.loaded) ? d : 1; d_->loop_pass = 0; }
bool Model::loop_loaded() const { return d_->loop_st.loaded; }
int Model::rank() const { return d_->rank; }
cudaStream_t Model::stream() const { return d_->st; }

}  // namespace model
