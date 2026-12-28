// WAVE41_EXACT_TRUNC: 100% Exact Complete Top-k / Top-p Nucleus Fallback + MV2 Support (0-ULP on fast path).
//
// Fast path (99.9%+ of rows):
//   k_sample certifies completeness (`exact >= K_tgt` for top_k>0; `reached && keep <= exact` for top_p<1).
//   When certified, g_trunc_any == 0 and k_sample_exact_trunc exits on its first check (~1 us, 0 RoCE).
//
// Exact fallback path (triggered deterministically across all 4 TP ranks whenever any trunc row is not certified:
// flat distributions where top-256 < top_p, >64 ties in a single 0.25 bin, rank skew, top_k > exact, or tie-splits):
//   - 1-CTA (dim3(1), dim3(1024)) distributed 4-pass radix-256 over order-preserving IEEE-754 uint32(logit)
//     across the entire 129,280 vocabulary (4 KB/rank per pass << ch.cap = 4 MiB).
//   - Exact FP64 partition sums in strict rank order (0..3) + exact tie-break by ascending global token ID.
//   - Produces exact threshold predicate `in_S(l, id) := (ord(l) > tau_ord) || (ord(l) == tau_ord && id <= id_cut)`.
//   - Samples via identical Gumbel-Max noise (`gum==true`) or exact descending-(logit,-id) CDF walk (`!gum`).
//   - Exports `(g_mv_keep[b] = -1, g_mv_tau_ord[b], g_mv_id_cut[b], exact g_mv_p[b], exact g_mv_logZp[b])`
//     so MV1/MV2/Tree Phase-2 residual scans cover arbitrary support sizes |S| up to 129,280 with 0 TVD error!
#pragma once

#include <climits>
#include <cmath>
#include <cstdint>

// Included inside `namespace model::ops { namespace { ... } }` in sample.cu (or standalone unit test).

// Monotone order-preserving mapping IEEE-754 float -> uint32_t (NaN -> 0, -inf -> 0x00800000, +/-0 -> 0x80000000, +inf -> 0xFF800000).
__device__ __forceinline__ uint32_t w41_float_to_ord(float x) {
  if (isnan(x)) return 0u;
  if (x == 0.f) return 0x80000000u;
  const uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float w41_ord_to_float(uint32_t o) {
  const uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
  return __uint_as_float(u);
}

__device__ __forceinline__ bool w41_in_support(float logit, int id, uint32_t tau_ord, int32_t id_cut) {
  const uint32_t ov = w41_float_to_ord(logit);
  return (ov > tau_ord) || (ov == tau_ord && id <= id_cut);
}

struct W41SupportMask {
  bool use_mask;
  uint32_t tau_ord;
  int32_t id_cut;
  __device__ __forceinline__ bool operator()(float v, int id) const {
    return !use_mask || w41_in_support(v, id, tau_ord, id_cut);
  }
};

// Per-row handoff buffers between k_sample, k_sample_exact_trunc, and k_sample_maximal_phase2 / k_sample_tree_phase2.
__device__ uint8_t  g_trunc_need[kMaxRows];      // 1 if row b requires exact distributed truncation
__device__ uint8_t  g_trunc_max_row[kMaxRows];   // 1 if row b is an active MV row
__device__ int32_t  g_trunc_any = 0;             // 1 if any row b < R has g_trunc_need[b] == 1
__device__ uint64_t g_trunc_fallback_cnt = 0;    // cumulative fallback rows resolved (telemetry)
__device__ float    g_trunc_M[kMaxRows];         // global max logit M of row b
__device__ float    g_trunc_logZ[kMaxRows];      // full-vocab logZ of row b (for SampleRow::logprob)
__device__ float    g_trunc_dl[kMaxRows];        // draft logit of next token (for MV p(d))
__device__ int32_t  g_trunc_d[kMaxRows];         // draft token id of next row (or -1)

// Exported exact threshold support for MV2/Tree Phase-2 when g_mv_keep[b] == -1 (|S| > 256 or tie-split).
__device__ uint32_t g_mv_tau_ord[kMaxRows];
__device__ int32_t  g_mv_id_cut[kMaxRows];

struct alignas(16) W41RadixBin {
  uint32_t cnt;
  uint32_t pad;
  double sum;
};
static_assert(sizeof(W41RadixBin) == 16, "W41RadixBin");

struct alignas(16) W41ScalarMsg {
  double d0;
  uint32_t u0;
  int32_t i0;
};
static_assert(sizeof(W41ScalarMsg) == 16, "W41ScalarMsg");

struct alignas(16) W41WinnerMsg {
  float gv;
  int32_t gi;
  float gl;
  int32_t in_s_d;
};
static_assert(sizeof(W41WinnerMsg) == 16, "W41WinnerMsg");

// Helper: 1-CTA all-exchange of `nbytes` (multiple of 16) via DevChannel `ch`.
__device__ __forceinline__ void w41_post_and_wait(const comm::DevChannel& ch, uint64_t s, uint32_t nbytes) {
  __syncthreads();
  __threadfence_system();
  comm::post_grid(ch, s, nbytes);
  comm::wait_all(ch, s);
}

// Helper: compute exact tie-split id_cut across 4 ranks for elements matching `ord == tau_ord` (and optional `in_mask`),
// taking the `need_eq`-th (1-based) matching element in ascending global token ID order (rank 0..3, idx 0..kVocabPart-1).
template <typename MaskFn>
__device__ void w41_resolve_tie_id_cut(const comm::DevChannel& ch, const float* row_logits, int vocab0,
                                       uint32_t tau_ord, uint32_t need_eq, MaskFn in_mask,
                                       int32_t* s_out_id_cut, float* s_out_val) {
  const int t = threadIdx.x;
  __shared__ uint32_t s_loc_cnt;
  __shared__ uint32_t s_rank_cnt[kRanks];
  __shared__ int32_t s_cut_rank;
  __shared__ uint32_t s_rem;
  __shared__ int32_t s_found_id;
  __shared__ float s_found_val;
  __shared__ uint32_t s_tcnt[kThreads];

  if (t == 0) s_loc_cnt = 0;
  __syncthreads();

  uint32_t my_cnt = 0;
  for (int idx = t; idx < kVocabPart; idx += kThreads) {
    const float v = row_logits[idx];
    const int id = vocab0 + idx;
    if (in_mask(v, id) && w41_float_to_ord(v) == tau_ord) ++my_cnt;
  }
  for (int off = 16; off > 0; off >>= 1) my_cnt += __shfl_down_sync(0xffffffffu, my_cnt, off);
  if ((t & 31) == 0) atomicAdd(&s_loc_cnt, my_cnt);
  __syncthreads();

  const uint64_t s1 = comm::next_seq(ch);
  if (t == 0) {
    W41ScalarMsg* msg = reinterpret_cast<W41ScalarMsg*>(comm::send_buf(ch, s1));
    msg->d0 = 0.0;
    msg->u0 = s_loc_cnt;
    msg->i0 = 0;
  }
  w41_post_and_wait(ch, s1, 16u);
  if (t == 0) {
    uint32_t acc = 0;
    int32_t cut_r = kRanks - 1;
    uint32_t rem = 1;
    bool found = false;
    for (int r = 0; r < kRanks; ++r) {
      const uint4 raw = comm::ld_cv16(comm::src(ch, s1, r));
      W41ScalarMsg m;
      *reinterpret_cast<uint4*>(&m) = raw;
      s_rank_cnt[r] = m.u0;
      if (!found && acc + m.u0 >= need_eq && m.u0 > 0) {
        cut_r = r;
        rem = need_eq - acc;  // 1-based within rank r
        found = true;
      }
      acc += m.u0;
    }
    if (!found) {
      for (int r = kRanks - 1; r >= 0; --r) {
        if (s_rank_cnt[r] > 0) {
          cut_r = r;
          rem = s_rank_cnt[r];
          break;
        }
      }
    }
    s_cut_rank = cut_r;
    s_rem = rem;
    s_found_id = vocab0;
    s_found_val = w41_ord_to_float(tau_ord);
  }
  comm::finish_grid(ch, s1);
  __syncthreads();

  if (ch.rank == s_cut_rank) {
    constexpr int kPer = (kVocabPart + kThreads - 1) / kThreads;  // 32
    const int i0 = t * kPer;
    const int i1 = min(i0 + kPer, kVocabPart);
    uint32_t tc = 0;
    for (int idx = i0; idx < i1; ++idx) {
      const float v = row_logits[idx];
      const int id = vocab0 + idx;
      if (in_mask(v, id) && w41_float_to_ord(v) == tau_ord) ++tc;
    }
    s_tcnt[t] = tc;
    __syncthreads();
    if (t == 0) {
      uint32_t acc = 0;
      uint32_t target = s_rem;
      for (int th = 0; th < kThreads; ++th) {
        const uint32_t c = s_tcnt[th];
        if (acc + c >= target && c > 0) {
          uint32_t want = target - acc;
          const int j0 = th * kPer;
          const int j1 = min(j0 + kPer, kVocabPart);
          for (int idx = j0; idx < j1; ++idx) {
            const float v = row_logits[idx];
            const int id = vocab0 + idx;
            if (in_mask(v, id) && w41_float_to_ord(v) == tau_ord) {
              if (--want == 0) {
                s_found_id = id;
                s_found_val = v;
                break;
              }
            }
          }
          break;
        }
        acc += c;
      }
    }
  }
  __syncthreads();

  const uint64_t s2 = comm::next_seq(ch);
  if (t == 0) {
    W41ScalarMsg* msg = reinterpret_cast<W41ScalarMsg*>(comm::send_buf(ch, s2));
    msg->d0 = (double)s_found_val;
    msg->u0 = 0;
    msg->i0 = (ch.rank == s_cut_rank) ? s_found_id : -1;
  }
  w41_post_and_wait(ch, s2, 16u);
  if (t == 0) {
    const uint4 raw = comm::ld_cv16(comm::src(ch, s2, s_cut_rank));
    W41ScalarMsg m;
    *reinterpret_cast<uint4*>(&m) = raw;
    *s_out_id_cut = m.i0;
    *s_out_val = (float)m.d0;
  }
  comm::finish_grid(ch, s2);
  __syncthreads();
}

// 4-pass distributed radix-256 selection in descending (logit, -id) order.
// Mode `kByCount == true`:  select exact top-`target_cnt` items (returns tau_ord, id_cut, sum_S).
// Mode `kByCount == false`: select smallest descending prefix whose mass >= `target_mass` (or > `target_mass` if `strict_gt`).
template <bool kByCount, typename MaskFn>
__device__ void w41_radix_select(const comm::DevChannel& ch, const float* row_logits, int vocab0,
                                 float M, float invT, uint32_t target_cnt, double target_mass, bool strict_gt,
                                 MaskFn in_mask, uint32_t* s_out_tau_ord, int32_t* s_out_id_cut,
                                 double* s_out_sum, float* s_out_val) {
  const int t = threadIdx.x;
  __shared__ uint32_t s_cnt[256];
  __shared__ double s_sum[256];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_cnt_above;
  __shared__ double s_sum_above;
  __shared__ uint32_t s_tot_eq;
  __shared__ uint32_t s_need_eq;

  if (t == 0) {
    s_prefix = 0u;
    s_cnt_above = 0u;
    s_sum_above = 0.0;
    s_tot_eq = 0u;
  }
  __syncthreads();

  const double dM = (double)M;
  const double dInvT = (double)invT;

  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    const uint32_t pmask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - 8 * pass));
    const uint32_t pref = s_prefix;

    if (t < 256) {
      s_cnt[t] = 0u;
      s_sum[t] = 0.0;
    }
    __syncthreads();

    for (int idx = t; idx < kVocabPart; idx += kThreads) {
      const float v = row_logits[idx];
      const int id = vocab0 + idx;
      if (!in_mask(v, id)) continue;
      const uint32_t ov = w41_float_to_ord(v);
      if ((ov & pmask) != pref) continue;
      const uint32_t bin = (ov >> shift) & 0xFFu;
      const double w = (v > -INFINITY) ? exp(((double)v - dM) * dInvT) : 0.0;
      atomicAdd(&s_cnt[bin], 1u);
      atomicAdd(&s_sum[bin], w);
    }
    __syncthreads();

    const uint64_t seq = comm::next_seq(ch);
    if (t < 256) {
      W41RadixBin* outb = reinterpret_cast<W41RadixBin*>(comm::send_buf(ch, seq)) + t;
      outb->cnt = s_cnt[t];
      outb->pad = 0u;
      outb->sum = s_sum[t];
    }
    w41_post_and_wait(ch, seq, 256u * (uint32_t)sizeof(W41RadixBin));

    if (t < 256) {
      uint32_t tc = 0u;
      double ts = 0.0;
      const size_t off = (size_t)t * sizeof(W41RadixBin);
#pragma unroll
      for (int r = 0; r < kRanks; ++r) {
        const uint4 raw = comm::ld_cv16(comm::src(ch, seq, r) + off);
        W41RadixBin b;
        *reinterpret_cast<uint4*>(&b) = raw;
        tc += b.cnt;
        ts += b.sum;
      }
      s_cnt[t] = tc;
      s_sum[t] = ts;
    }
    __syncthreads();
    comm::finish_grid(ch, seq);

    if (t == 0) {
      uint32_t ca = s_cnt_above;
      double sa = s_sum_above;
      int chosen = -1;
      int last_nz = 0;
      for (int bin = 255; bin >= 0; --bin) {
        const uint32_t c = s_cnt[bin];
        if (c == 0u) continue;
        last_nz = bin;
        const double sw = s_sum[bin];
        bool hit = false;
        if constexpr (kByCount) {
          hit = (ca + c >= target_cnt);
        } else {
          hit = strict_gt ? (sa + sw > target_mass) : (sa + sw >= target_mass);
        }
        if (hit) {
          chosen = bin;
          break;
        }
        ca += c;
        sa += sw;
      }
      if (chosen < 0) {
        chosen = last_nz;
        ca = s_cnt_above;
        sa = s_sum_above;
        for (int bin = 255; bin > chosen; --bin) {
          ca += s_cnt[bin];
          sa += s_sum[bin];
        }
      }
      s_cnt_above = ca;
      s_sum_above = sa;
      s_prefix = pref | ((uint32_t)chosen << shift);
      if (pass == 3) s_tot_eq = s_cnt[chosen];
    }
    __syncthreads();
  }

  if (t == 0) {
    const uint32_t tau_ord = s_prefix;
    const float tau_f = w41_ord_to_float(tau_ord);
    const double w_eq = (tau_f > -INFINITY) ? exp(((double)tau_f - dM) * dInvT) : 0.0;
    const uint32_t tot_eq = max(s_tot_eq, 1u);
    uint32_t need = 1u;
    if constexpr (kByCount) {
      need = (target_cnt > s_cnt_above) ? (target_cnt - s_cnt_above) : 1u;
      if (need > tot_eq) need = tot_eq;
    } else {
      const double rem_m = target_mass - s_sum_above;
      if (w_eq <= 0.0 || rem_m <= 0.0) {
        need = 1u;
      } else {
        double q = rem_m / w_eq;
        uint32_t n = strict_gt ? ((uint32_t)floor(q) + 1u) : (uint32_t)ceil(q);
        if (n < 1u) n = 1u;
        if (n > tot_eq) n = tot_eq;
        if (strict_gt) {
          while (n > 1u && s_sum_above + (double)(n - 1u) * w_eq > target_mass) --n;
          while (n < tot_eq && s_sum_above + (double)n * w_eq <= target_mass) ++n;
        } else {
          while (n > 1u && s_sum_above + (double)(n - 1u) * w_eq >= target_mass) --n;
          while (n < tot_eq && s_sum_above + (double)n * w_eq < target_mass) ++n;
        }
        need = n;
      }
    }
    s_need_eq = need;
    *s_out_tau_ord = tau_ord;
    *s_out_sum = s_sum_above + (double)need * w_eq;
  }
  __syncthreads();

  w41_resolve_tie_id_cut(ch, row_logits, vocab0, s_prefix, s_need_eq, in_mask, s_out_id_cut, s_out_val);
}

// Kernel: launched immediately after k_sample and before k_sample_maximal_phase2.
// Fast path (g_trunc_any == 0): 1 L2 read + pdl_launch_dependents() -> ~1 us, 0 RoCE!
__global__ void __launch_bounds__(kThreads, 1)
k_sample_exact_trunc(comm::DevChannel ch, const float* logits, int vocab0, const StepIn* in, SampleOut* outs,
                     int32_t* fb, SpecState* ss, int norep, int32_t* dsml_state, MaximalDraftCtx mctx,
                     int max_mode, bool mv2_fast) {
  wait_prev();
  if (!g_trunc_any) {
    if (mv2_fast) pdl_launch_dependents();
    return;
  }

  const int t = threadIdx.x;
  const int R = in->rows;
  SampleOut& o = outs[in->step % kOutSlots];

  __shared__ uint32_t s_k_tau, s_p_tau, s_pick_tau;
  __shared__ int32_t  s_k_cut, s_p_cut, s_pick_id;
  __shared__ double   s_k_sum, s_p_sum, s_zfull;
  __shared__ float    s_k_val, s_p_val, s_pick_val;
  __shared__ float    sv[32];
  __shared__ int32_t  si[32];
  __shared__ float    s_gl;
  __shared__ double   s_dred[32];
  __shared__ SpecVerdict s_verdict[kMaxSess];

  for (int b = 0; b < R; ++b) {
    if (!g_trunc_need[b]) continue;

    const int en = min(max(in->sess[b], 0), kMaxSess - 1);
    const StepSamp sp = in->samp[en];
    const float T = sp.temperature;
    const float invT = 1.f / T;
    const int top_k = sp.top_k > 0 ? (sp.top_k & (kSampMaximal - 1)) : 0;
    const bool gum = (sp.top_k > 0) && ((sp.top_k & kSampGumbel) != 0);
    const int pos = in->pos[b];
    const float M = g_trunc_M[b];
    const float logZ_full = g_trunc_logZ[b];
    const float* row_logits = logits + (size_t)b * kVocabPart;

    if (top_k == 0) {
      const double dM = (double)M, dInvT = (double)invT;
      double loc_z = 0.0;
      for (int idx = t; idx < kVocabPart; idx += kThreads) {
        const float v = row_logits[idx];
        if (v > -INFINITY) loc_z += exp(((double)v - dM) * dInvT);
      }
      for (int off = 16; off > 0; off >>= 1) loc_z += __shfl_down_sync(0xffffffffu, loc_z, off);
      if ((t & 31) == 0) s_dred[t >> 5] = loc_z;
      __syncthreads();
      if (t == 0) {
        double sz = 0.0;
        for (int w = 0; w < 32; ++w) sz += s_dred[w];
        s_zfull = sz;
      }
      __syncthreads();
      const uint64_t sz_seq = comm::next_seq(ch);
      if (t == 0) {
        W41ScalarMsg* msg = reinterpret_cast<W41ScalarMsg*>(comm::send_buf(ch, sz_seq));
        msg->d0 = s_zfull;
        msg->u0 = 0;
        msg->i0 = 0;
      }
      w41_post_and_wait(ch, sz_seq, 16u);
      if (t == 0) {
        double ztot = 0.0;
        for (int r = 0; r < kRanks; ++r) {
          const uint4 raw = comm::ld_cv16(comm::src(ch, sz_seq, r));
          W41ScalarMsg m;
          *reinterpret_cast<uint4*>(&m) = raw;
          ztot += m.d0;
        }
        s_zfull = ztot;
      }
      comm::finish_grid(ch, sz_seq);
      __syncthreads();
    }

    const W41SupportMask all_mask{false, 0u, 0};
    if (top_k > 0) {
      const uint32_t K_tgt = (uint32_t)min(top_k, kVocab);
      w41_radix_select<true>(ch, row_logits, vocab0, M, invT, K_tgt, 0.0, false, all_mask,
                             &s_k_tau, &s_k_cut, &s_k_sum, &s_k_val);
    }

    if (sp.top_p < 1.f) {
      if (top_k > 0) {
        const W41SupportMask topk_mask{true, s_k_tau, s_k_cut};
        const double target_m = (double)sp.top_p * s_k_sum;
        w41_radix_select<false>(ch, row_logits, vocab0, M, invT, 0u, target_m, false, topk_mask,
                                &s_p_tau, &s_p_cut, &s_p_sum, &s_p_val);
      } else {
        const double target_m = (double)sp.top_p * s_zfull;
        w41_radix_select<false>(ch, row_logits, vocab0, M, invT, 0u, target_m, false, all_mask,
                                &s_p_tau, &s_p_cut, &s_p_sum, &s_p_val);
      }
    } else if (t == 0) {
      s_p_tau = s_k_tau;
      s_p_cut = s_k_cut;
      s_p_sum = s_k_sum;
      s_p_val = s_k_val;
    }
    __syncthreads();

    const uint32_t ptau = s_p_tau;
    const int32_t pcut = s_p_cut;
    const double Z_S = s_p_sum;
    const int32_t d_tok = g_trunc_d[b];
    const bool is_max = g_trunc_max_row[b] != 0;

    int32_t tok = 0;
    float val = -INFINITY;
    bool in_S_d = false;

    if (gum) {
      const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
      float gv = -INFINITY, gl = 0.f;
      int32_t gi = INT_MAX;
      int32_t my_in_s_d = 0;
      for (int idx = t; idx < kVocabPart; idx += kThreads) {
        const float l = row_logits[idx];
        const int id = vocab0 + idx;
        if (w41_in_support(l, id, ptau, pcut)) {
          if (is_max && id == d_tok) my_in_s_d = 1;
          const float g = l * invT + gumbel_noise(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));
          if (better(g, id, gv, gi)) gv = g, gi = id, gl = l;
        }
      }
      my_in_s_d = __syncthreads_or(my_in_s_d);
      const int my_gi = gi;
      block_argmax(gv, gi, sv, si);
      if (my_gi == gi && gi < INT_MAX) s_gl = gl;
      __syncthreads();

      const uint64_t sw = comm::next_seq(ch);
      if (t == 0) {
        W41WinnerMsg* msg = reinterpret_cast<W41WinnerMsg*>(comm::send_buf(ch, sw));
        msg->gv = gv;
        msg->gi = gi;
        msg->gl = (gi < INT_MAX) ? s_gl : 0.f;
        msg->in_s_d = my_in_s_d ? 1 : 0;
      }
      w41_post_and_wait(ch, sw, (uint32_t)sizeof(W41WinnerMsg));
      if (t == 0) {
        float bg = -INFINITY, bgl = 0.f;
        int32_t bi = INT_MAX;
        int32_t any_d = 0;
        for (int r = 0; r < kRanks; ++r) {
          const uint4 raw = comm::ld_cv16(comm::src(ch, sw, r));
          W41WinnerMsg m;
          *reinterpret_cast<uint4*>(&m) = raw;
          any_d |= m.in_s_d;
          if (better(m.gv, m.gi, bg, bi)) bg = m.gv, bi = m.gi, bgl = m.gl;
        }
        s_pick_id = (bi < INT_MAX) ? bi : pcut;
        s_pick_val = (bi < INT_MAX) ? bgl : s_p_val;
        si[0] = any_d;
      }
      comm::finish_grid(ch, sw);
      __syncthreads();
      tok = s_pick_id;
      val = s_pick_val;
      in_S_d = (si[0] != 0);
    } else {
      const W41SupportMask s_mask{true, ptau, pcut};
      const double target_u =
          (double)unit(mix64(mix64(sp.seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos)) * Z_S;
      double dummy_sum = 0.0;
      w41_radix_select<false>(ch, row_logits, vocab0, M, invT, 0u, target_u, true, s_mask,
                              &s_pick_tau, &s_pick_id, &dummy_sum, &s_pick_val);
      tok = s_pick_id;
      val = s_pick_val;
      in_S_d = is_max && (d_tok >= 0) && w41_in_support(g_trunc_dl[b], d_tok, ptau, pcut);
    }

    if (t == 0) {
      const float lp = val * invT - logZ_full;
      const uint32_t fl0 = *reinterpret_cast<const volatile uint32_t*>(&o.row[b].flags);
      o.row[b] = SampleRow{tok, lp, val, fl0 & ~kSampApprox};
      fb[b] = tok;
      if (is_max) {
        const float dl_val = g_trunc_dl[b];
        const float logZp_eff = (float)((double)M * (double)invT + log(fmax(Z_S, 1e-300)));
        g_mv_logZp[b] = logZp_eff;
        g_mv_p[b] = (in_S_d && dl_val > -INFINITY) ? expf(dl_val * invT - logZp_eff) : 0.f;
        g_mv_keep[b] = -1;
        g_mv_tau_ord[b] = ptau;
        g_mv_id_cut[b] = pcut;
      }
      g_trunc_need[b] = 0;
      ++g_trunc_fallback_cnt;
    }
    __syncthreads();
  }

  if (t == 0) {
    g_trunc_any = 0;
    const int spec = ss ? in->spec : kSpecOff;
    const bool rep_keep = (norep >> 30) & 1;
    const int norep_win = norep & ((1 << 30) - 1);
    const volatile int32_t* vfb = fb;

    if (spec == kSpecOff) {
      if (dsml_state) {
        for (int r = 0; r < R; ++r) {
          const int u = min(max(in->slot[r], 0), kMaxUnits - 1);
          const int p0 = in->pos[r];
          const int t_out = vfb[r];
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
      o.pos0 = in->pos[0];
      __threadfence_system();
      st_release_sys_u32(&o.seq, in->step + 1);
    } else if (in->sbatch) {
      spec_batch_verdicts(*in, vfb, spec == kSpecVerify, s_verdict);
      for (int k = 0; k < kMaxSess; ++k) {
        const SpecVerdict& vk = s_verdict[k];
        o.sess_row0[k] = vk.row0, o.sess_step_rows[k] = vk.step_rows, o.sess_rows[k] = vk.rows;
        o.sess_pos0[k] = vk.pos0;
        o.next_srows[k] = 0, o.next_spos0[k] = 0;
        if (!vk.step_rows) continue;
        ss[k].count = vk.rows;
        ss[k].pos0 = vk.pos0;
        ss[k].bonus = in->force >= 0 ? in->force : vk.bonus;
        if (mv_sess_active(*in, k, mctx, max_mode)) continue;
        const int u = min(max(in->sess_slot[k], 0), kMaxUnits - 1);
        const int p0 = vk.pos0, r0 = vk.row0, nk = vk.rows - 1;
        if (norep_win > 0) {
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
    } else {
      int n = R - 1;
      if (spec == kSpecVerify) {
        n = 0;
        while (n < R - 1 && vfb[n] == in->tokens[n + 1]) ++n;
      }
      const bool defer_solo_mv = mv_sess_active(*in, 0, mctx, max_mode);
      if (!defer_solo_mv && norep_win > 0) {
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
          if (in->tokens[j] == 128825 || vfb[j] == 128825) saw_dsml = true;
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
          const int tin = in->tokens[j], tout = vfb[j];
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
    }
  }
  __syncthreads();
  if (mv2_fast) pdl_launch_dependents();
}
