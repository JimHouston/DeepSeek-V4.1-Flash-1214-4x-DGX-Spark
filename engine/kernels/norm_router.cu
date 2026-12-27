// RMSNorm (fp32 math, bf16 out, optionally fused with act_quant of the output) and the router's
// selection step (sqrt(softplus), bias for selection only, top-k, normalise, scale), as model.py.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cub/block/block_radix_sort.cuh>
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace dsk {

namespace {

// One CTA per row (K/8 threads, at most 1024).
__global__ void __launch_bounds__(1024) k_rmsnorm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                  int D, float eps, __nv_bfloat16* __restrict__ y, uint8_t* __restrict__ q,
                                                  uint8_t* __restrict__ s) {
  __shared__ float red[264];
  const size_t row = blockIdx.x;
  pdl_launch_dependents();
  pdl_wait();
  rmsnorm_rows(x + row * D, D, w, 1, D, eps, red, y + row * D, D, q ? q + row * D : nullptr, D,
               s ? s + row * (D / 32) : nullptr, nullptr, nullptr);
}

// One warp per row.
__global__ void k_router_topk(const float* __restrict__ logits, const float* __restrict__ bias, int E, int M,
                              int* __restrict__ idx, float* __restrict__ wts, float route_scale) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  pdl_wait();
  // Mega6C DSGB10_MOE_UP_RG_SH_EARLY: gate GEMM (+ earlier rmsnorm writing yq/ys) is 100% complete once
  // pdl_wait() returns; trigger k_moe_up_rg immediately so 18 SMs run shared expert during routing.
  pdl_launch_dependents();
  if (warp >= M) return;
  int id;
  float wv;
  router_row(logits + (size_t)warp * E, bias, E, route_scale, id, wv);
  if (lane < kTopK) idx[warp * kTopK + lane] = id, wts[warp * kTopK + lane] = wv;
}

// mega19c (DSGB10_ROUTER_REDUX=1, default 0): hardware REDUX.SYNC top-k with kPer=12 for E==384 (0-ULP).
template <int kPer>
__global__ void k_router_topk_redux(const float* __restrict__ logits, const float* __restrict__ bias, int E, int M,
                                    int* __restrict__ idx, float* __restrict__ wts, float route_scale) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  pdl_wait();
  pdl_launch_dependents();
  if (warp >= M) return;
  int id;
  float wv;
  router_row_redux<kPer>(logits + (size_t)warp * E, bias, E, route_scale, id, wv);
  if (lane < kTopK) idx[warp * kTopK + lane] = id, wts[warp * kTopK + lane] = wv;
}

// fq: 0 a plain row, 1 inside <think> (when check_think), 2 exact (an exact session's, or a DSML block's when dsml_guard)
__device__ __forceinline__ int oea_row_kind(int r, int M, const int* sess, const int* rows, const int32_t* tok,
                                            const int32_t* pos, const int32_t* slot, const int32_t* state,
                                            int max_units, bool dsml_guard, bool check_think) {
  if (!state || !tok || !pos || !slot || max_units <= 0 || (!dsml_guard && !check_think)) return 0;
  const int live_end = rows ? min(max(*rows, 1), M) : M;
  if (r >= live_end) return 0;
  const int my_sess = sess ? sess[r] : 0;
  int r0 = r;
  if (sess) {
    while (r0 > 0 && sess[r0 - 1] == my_sess) --r0;
  } else {
    r0 = 0;
  }
  const int u = min(max(slot[r0], 0), max_units - 1);
  if (state[4 * max_units + u] == 1) return 2;  // fq: an exact session (Model::guard_seed)
  if (dsml_guard) {
    const int dp = state[u];
    if (dp >= 0 && dp == pos[r0] && state[max_units + u] == tok[r0]) return 2;
    for (int j = r0; j <= r; ++j)
      if (tok[j] == 128825) return 2;
  }
  if (check_think) {
    const int tp = state[2 * max_units + u];
    bool th = (tp >= 0 && tp == pos[r0] && state[3 * max_units + u] == tok[r0]);
    for (int j = r0; j <= r; ++j) {
      const int tj = tok[j];
      if (tj == 128821) th = true;
      else if (tj == 128822 || tj == 1) th = false;
    }
    if (th) return 1;
  }
  return 0;
}

// Row r's own top picks that stay, and that the batch's core takes: k0; a <think> row's thk when set (DSGB10_THINK_OEA's K0
// on steps whose <think> rows are not routed exactly, else fq's DSGB10_FQ_THINK_K0); fq (DSGB10_FQ_ROW0_K0=K): at least K
// for a session's first row (the token committed whatever the drafts)
__device__ __forceinline__ int fq_row_k0(int r, const int* sess, int k0, int k0r, int kind = 0, int thk = 0) {
  int k = (kind == 1 && thk > 0) ? thk : k0;
  if (k0r > k && (r == 0 || (sess && sess[r - 1] != sess[r]))) k = k0r;
  return k;
}

// wide64: batch-aware re-routing (night T3, common.cuh router_row_oea) for a whole step's rows in one CTA: the
// batch's core (every row's top k0), then each row's picks preferring the core among its top kp.
__global__ void __launch_bounds__(1024) k_router_topk_oea(const float* __restrict__ logits, const float* __restrict__ bias,
                                                          int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                          float route_scale, int k0, int kp, int thk, int thp,
                                                          const int* sess, const int* rows, float prune_tau, int prune_min_k,
                                                          int core_only, const int32_t* tok, const int32_t* pos,
                                                          const int32_t* slot, const int32_t* state, int max_units,
                                                          bool dsml_guard, bool think_guard, float alpha, int k0r, int ak,
                                                          float ath) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  pdl_wait();
  // Mega6C DSGB10_MOE_UP_RG_SH_EARLY: gate GEMM (+ earlier rmsnorm writing yq/ys) is 100% complete once
  // pdl_wait() returns; trigger k_moe_up_rg immediately so 18 SMs run shared expert while 1 CTA runs OEA.
  pdl_launch_dependents();
  if (tid < 16) cmask[tid] = 0;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  const bool check_think = think_guard || thk > 0;
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    int id;
    float w;
    router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
    const int kind = thk > 0 ? oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, false, true) : 0;
    if (fq_core_lane(lane, fq_row_k0(r, sess, k0, k0r, kind, thk), w, ak, ath)) atomicOr(&cmask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    const int kind = oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, dsml_guard, check_think);
    const bool row_ex = kind == 2 || (kind == 1 && think_guard && thk <= 0);
    int id;
    float w;
    if (multi && !row_ex)
      router_row_oea(logits + (size_t)r * E, bias, E, route_scale, cmask, fq_row_k0(r, sess, k0, k0r, kind, thk),
                     (kind == 1 && thk > 0) ? thp : kp, id, w, alpha);
    else
      router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);  // exact: one session's or <think>/DSML rows
    // a <think> row re-routed gently (DSGB10_THINK_OEA, or fq's DSGB10_FQ_THINK_K0) keeps its picks: no pruning
    const bool do_prune = !row_ex && !(kind == 1 && thk > 0) &&
                          ((prune_tau > 0.f && prune_min_k < kTopK) || (core_only > 0 && multi));
    if (do_prune) {
      float allw[kTopK];
      int allid[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        allw[k] = __shfl_sync(0xffffffffu, w, k);
        allid[k] = __shfl_sync(0xffffffffu, id, k);
      }
      if (lane < kTopK) {
        float tot = 0.f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) tot += allw[k];
        const float thresh = prune_tau * tot;
        float ksum = 0.f;
        bool keep_me = false;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
          int rkj = 0;
#pragma unroll
          for (int j = 0; j < kTopK; ++j)
            if (allw[j] > allw[k] || (allw[j] == allw[k] && j < k)) ++rkj;
          const int ek = allid[k];
          const bool in_core = (ek >= 0 && ek < E) && ((cmask[ek >> 5] >> (ek & 31)) & 1u);
          bool kp_k = true;
          if (core_only >= 2 && multi) {
            kp_k = in_core && ((rkj < prune_min_k) || (allw[k] >= thresh));
          } else if (core_only == 1 && multi) {
            kp_k = (rkj < prune_min_k) || (in_core && allw[k] >= thresh);
          } else {
            kp_k = (rkj < prune_min_k) || (allw[k] >= thresh);
          }
          if (kp_k) ksum += allw[k];
          if (k == lane) keep_me = kp_k;
        }
        if (keep_me) {
          idx[r * kTopK + lane] = id;
          wts[r * kTopK + lane] = ksum > 0.f ? w * fq_renorm(tot / ksum, alpha) : w;
        } else {
          idx[r * kTopK + lane] = -1;
          wts[r * kTopK + lane] = 0.f;
        }
      }
    } else {
      if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
    }
  }
}

// Mega10C DSGB10_ROUTER_OEA_512=1: sibling 512-thread (16 warps, <=2 rows/warp for M<=32) OEA router.
// Lifting __launch_bounds__(1024) (64 regs/thr -> STACK:80 = 81.9 KB local spill) to __launch_bounds__(512)
// gives 128 regs/thr budget -> REG~76..88, STACK:0 while keeping single-CTA SMEM cmask & immediate
// pdl_launch_dependents() for k_moe_up_rg ShEarly overlap. Bit-for-bit 0-ULP identical to k_router_topk_oea.
__global__ void __launch_bounds__(512) k_router_topk_oea_512(const float* __restrict__ logits, const float* __restrict__ bias,
                                                             int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                             float route_scale, int k0, int kp, int thk, int thp,
                                                             const int* sess, const int* rows, float prune_tau, int prune_min_k,
                                                             int core_only, const int32_t* tok, const int32_t* pos,
                                                             const int32_t* slot, const int32_t* state, int max_units,
                                                             bool dsml_guard, bool think_guard, float alpha, int k0r, int ak,
                                                             float ath) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  pdl_wait();
  pdl_launch_dependents();
  if (tid < 16) cmask[tid] = 0;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  const bool check_think = think_guard || thk > 0;
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    int id;
    float w;
    router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
    const int kind = thk > 0 ? oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, false, true) : 0;
    if (fq_core_lane(lane, fq_row_k0(r, sess, k0, k0r, kind, thk), w, ak, ath)) atomicOr(&cmask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    const int kind = oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, dsml_guard, check_think);
    const bool row_ex = kind == 2 || (kind == 1 && think_guard && thk <= 0);
    int id;
    float w;
    if (multi && !row_ex)
      router_row_oea(logits + (size_t)r * E, bias, E, route_scale, cmask, fq_row_k0(r, sess, k0, k0r, kind, thk),
                     (kind == 1 && thk > 0) ? thp : kp, id, w, alpha);
    else
      router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
    const bool do_prune = !row_ex && !(kind == 1 && thk > 0) &&
                          ((prune_tau > 0.f && prune_min_k < kTopK) || (core_only > 0 && multi));
    if (do_prune) {
      float allw[kTopK];
      int allid[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        allw[k] = __shfl_sync(0xffffffffu, w, k);
        allid[k] = __shfl_sync(0xffffffffu, id, k);
      }
      if (lane < kTopK) {
        float tot = 0.f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) tot += allw[k];
        const float thresh = prune_tau * tot;
        float ksum = 0.f;
        bool keep_me = false;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
          int rkj = 0;
#pragma unroll
          for (int j = 0; j < kTopK; ++j)
            if (allw[j] > allw[k] || (allw[j] == allw[k] && j < k)) ++rkj;
          const int ek = allid[k];
          const bool in_core = (ek >= 0 && ek < E) && ((cmask[ek >> 5] >> (ek & 31)) & 1u);
          bool kp_k = true;
          if (core_only >= 2 && multi) {
            kp_k = in_core && ((rkj < prune_min_k) || (allw[k] >= thresh));
          } else if (core_only == 1 && multi) {
            kp_k = (rkj < prune_min_k) || (in_core && allw[k] >= thresh);
          } else {
            kp_k = (rkj < prune_min_k) || (allw[k] >= thresh);
          }
          if (kp_k) ksum += allw[k];
          if (k == lane) keep_me = kp_k;
        }
        if (keep_me) {
          idx[r * kTopK + lane] = id;
          wts[r * kTopK + lane] = ksum > 0.f ? w * fq_renorm(tot / ksum, alpha) : w;
        } else {
          idx[r * kTopK + lane] = -1;
          wts[r * kTopK + lane] = 0.f;
        }
      }
    } else {
      if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
    }
  }
}  // end k_router_topk_oea_512

// Multi-CTA OEA router for wide steps (M > 32): 1 warp per row across all SMs, bit-identical to k_router_topk_oea.
__device__ uint32_t g_oea_cmask[16];

__global__ void k_oea_zero() {
  pdl_launch_dependents();
  pdl_wait();
  if (threadIdx.x < 16) g_oea_cmask[threadIdx.x] = 0u;
}

__global__ void __launch_bounds__(128) k_oea_pass1(const float* __restrict__ logits, const float* __restrict__ bias,
                                                   int E, int M, float route_scale, int k0, int thk, const int* sess,
                                                   const int* rows, int k0r, const int32_t* tok, const int32_t* pos,
                                                   const int32_t* slot, const int32_t* state, int max_units, int ak,
                                                   float ath) {
  pdl_wait();
  pdl_launch_dependents();
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  if (!multi) return;
  const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (r >= M) return;
  int id;
  float w;
  router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
  const int kind = thk > 0 ? oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, false, true) : 0;
  if (fq_core_lane(lane, fq_row_k0(r, sess, k0, k0r, kind, thk), w, ak, ath)) atomicOr(&g_oea_cmask[id >> 5], 1u << (id & 31));
}

__global__ void __launch_bounds__(128) k_oea_pass2(const float* __restrict__ logits, const float* __restrict__ bias,
                                                   int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                   float route_scale, int k0, int kp, int thk, int thp,
                                                   const int* sess, const int* rows, float prune_tau, int prune_min_k,
                                                   int core_only, const int32_t* tok, const int32_t* pos,
                                                   const int32_t* slot, const int32_t* state, int max_units,
                                                   bool dsml_guard, bool think_guard, float alpha, int k0r, bool race) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  // fq: pass 1's core is visible only after griddepcontrol.wait (this kernel is a programmatic dependent launch); it
  // was read without, so a step could see part of the core or none, and its rows kept little more than their top 2
  // (core_only pruning) at random. DSGB10_FQ_OEA_RACE=1: the old read (A/B only).
  if (!race) pdl_wait();
  if (tid < 16) cmask[tid] = g_oea_cmask[tid];
  __syncthreads();
  pdl_launch_dependents();
  const int r = (blockIdx.x * blockDim.x + tid) >> 5;
  if (r >= M) return;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  const int kind = oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, dsml_guard, think_guard || thk > 0);
  const bool row_ex = kind == 2 || (kind == 1 && think_guard && thk <= 0);
  int id;
  float w;
  if (multi && !row_ex)
    router_row_oea(logits + (size_t)r * E, bias, E, route_scale, cmask, fq_row_k0(r, sess, k0, k0r, kind, thk),
                   (kind == 1 && thk > 0) ? thp : kp, id, w, alpha);
  else
    router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
  // a <think> row re-routed gently (DSGB10_THINK_OEA, or fq's DSGB10_FQ_THINK_K0) keeps its picks: no pruning
  const bool do_prune = !row_ex && !(kind == 1 && thk > 0) &&
                        ((prune_tau > 0.f && prune_min_k < kTopK) || (core_only > 0 && multi));
  if (do_prune) {
    float allw[kTopK];
    int allid[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      allw[k] = __shfl_sync(0xffffffffu, w, k);
      allid[k] = __shfl_sync(0xffffffffu, id, k);
    }
    if (lane < kTopK) {
      float tot = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) tot += allw[k];
      const float thresh = prune_tau * tot;
      float ksum = 0.f;
      bool keep_me = false;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        int rkj = 0;
#pragma unroll
        for (int j = 0; j < kTopK; ++j)
          if (allw[j] > allw[k] || (allw[j] == allw[k] && j < k)) ++rkj;
        const int ek = allid[k];
        const bool in_core = (ek >= 0 && ek < E) && ((cmask[ek >> 5] >> (ek & 31)) & 1u);
        bool kp_k = true;
        if (core_only >= 2 && multi) {
          kp_k = in_core && ((rkj < prune_min_k) || (allw[k] >= thresh));
        } else if (core_only == 1 && multi) {
          kp_k = (rkj < prune_min_k) || (in_core && allw[k] >= thresh);
        } else {
          kp_k = (rkj < prune_min_k) || (allw[k] >= thresh);
        }
        if (kp_k) ksum += allw[k];
        if (k == lane) keep_me = kp_k;
      }
      if (keep_me) {
        idx[r * kTopK + lane] = id;
        wts[r * kTopK + lane] = ksum > 0.f ? w * fq_renorm(tot / ksum, alpha) : w;
      } else {
        idx[r * kTopK + lane] = -1;
        wts[r * kTopK + lane] = 0.f;
      }
    }
  } else {
    if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
  }
}

__device__ __forceinline__ float route_raw(float x) {
  return sqrtf(x > 20.f ? x : log1pf(expf(x)));
}

__device__ __forceinline__ int best_expert(float score, int id) {
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    const float s = __shfl_xor_sync(0xffffffffu, score, d);
    const int e = __shfl_xor_sync(0xffffffffu, id, d);
    if (s > score || (s == score && e < id)) score = s, id = e;
  }
  return id;
}

// Single-CTA fallback (opt.scratch == nullptr, M <= 256): one warp per row, biased keys in registers.
__global__ void __launch_bounds__(1024) k_router_topk_oea_cap(
    const float* logits, const float* bias, int E, int M, int* idx, float* wts, float scale,
    int u, int k0, int kp, bool soft, const int* sess, const int* rows) {
  __shared__ uint16_t ids[256][16], hot[512];
  __shared__ float raw[256][16];
  __shared__ int votes[512];
  __shared__ unsigned mask[16];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  pdl_wait();
  // Mega6C DSGB10_MOE_UP_RG_SH_EARLY: gate GEMM (+ earlier bmix writing bxq/bxs) is 100% complete once
  // pdl_wait() returns; trigger k_moe_up_rg immediately so 18 SMs run shared expert while 1 CTA runs cap OEA.
  pdl_launch_dependents();
  const int live = rows ? min(max(*rows, 1), M) : M;
  if (sess && sess[live - 1] == sess[0]) {
    for (int r = warp; r < M; r += 32) {
      int id;
      float w;
      router_row(logits + r * E, bias, E, scale, id, w);
      if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
    }
    return;
  }
  if (t < E) votes[t] = 0;
  if (t < 16) mask[t] = 0;
  __syncthreads();
  for (int r = warp; r < live; r += 32) {
    float keys[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int e = lane + 32 * j;
      keys[j] = e < E ? route_raw(logits[r * E + e]) + bias[e] : -INFINITY;
    }
    for (int k = 0; k < kp; ++k) {
      float best = -INFINITY;
      int id = E;
#pragma unroll
      for (int j = 0; j < 16; ++j)
        if (keys[j] > best) best = keys[j], id = lane + 32 * j;
      id = best_expert(best, id);
#pragma unroll
      for (int j = 0; j < 16; ++j)
        if (lane + 32 * j == id) keys[j] = -INFINITY;
      if (lane == k) {
        ids[r][k] = id;
        raw[r][k] = route_raw(logits[r * E + id]);
        if (k < k0) atomicAdd(votes + id, k ? 1 : 4);
      }
    }
  }
  __syncthreads();
  if (t < E) {
    const int v = votes[t];
    int rank = 0;
    for (int e = 0; e < E; ++e) rank += votes[e] > v || (votes[e] == v && e < t);
    if (rank < u) {
      hot[rank] = t;
      atomicOr(mask + (t >> 5), 1u << lane);
    }
  }
  __syncthreads();
  for (int row = warp; row < M; row += 32) {
    const int r = min(row, live - 1);
    int n = 0, id = 0;
    float score = 0.f;
    for (int k = 0; k < kp && n < kTopK; ++k) {
      const int e = ids[r][k];
      if ((soft && !k) || (mask[e >> 5] & (1u << (e & 31)))) {
        if (lane == n) id = e, score = raw[r][k];
        ++n;
      }
    }
    int last = ids[r][kp - 1];
    float limit = raw[r][kp - 1] + bias[last];
    for (; n < kTopK; ++n) {
      int pick = E;
      float best = -INFINITY;
      for (int i = lane; i < u; i += 32) {
        const int e = hot[i];
        const float key = route_raw(logits[r * E + e]) + bias[e];
        if ((key < limit || (key == limit && e > last)) && (key > best || (key == best && e < pick)))
          pick = e, best = key;
      }
      last = best_expert(best, pick);
      const float s = route_raw(logits[r * E + last]);
      limit = s + bias[last];
      if (lane == n) id = last, score = s;
    }
    auto at = [&](int k) { return __shfl_sync(0xffffffffu, score, k); };
    const float sum = (((at(0) + at(4)) + at(2)) + ((at(1) + at(5)) + at(3))) + 1e-20f;
    if (lane < kTopK) idx[row * kTopK + lane] = id, wts[row * kTopK + lane] = score / sum * scale;
  }
}

struct CapBatch {
  const float *logits, *bias;
  int M, E, *idx;
  float *wts, scale;
  int u, k0, kp;
  bool soft;
  const int *sess, *rows;
  CapOptions opt;

  __device__ int live() const { return rows ? min(max(*rows, 1), M) : M; }
  __device__ bool solo() const { return sess && sess[live() - 1] == sess[0]; }
};

__device__ __forceinline__ float cap_sum(float score, int picks) {
  auto at = [&](int k) { return __shfl_sync(0xffffffffu, score, k); };
  if (picks == 3) return ((at(0) + at(2)) + at(1)) + 1e-20f;
  return (((at(0) + at(4)) + at(2)) + ((at(1) + at(5)) + at(3))) + 1e-20f;
}

__global__ void k_cap_vote(CapBatch a) {
  pdl_launch_dependents();
  pdl_wait();
  const int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (r >= a.M) return;
  const float* logits = a.logits + (size_t)r * a.E;
  if (a.solo()) {
    int id;
    float w;
    router_row(logits, a.bias, a.E, a.scale, id, w);
    if (lane < kTopK) a.idx[r * kTopK + lane] = id, a.wts[r * kTopK + lane] = w;
    return;
  }
  if (r >= a.live()) return;
  float keys[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int e = lane + 32 * j;
    keys[j] = e < a.E ? route_raw(logits[e]) + a.bias[e] : -INFINITY;
  }
  int id = 0;
  for (int k = 0; k < a.kp; ++k) {
    float best = -INFINITY;
    int pick = a.E;
#pragma unroll
    for (int j = 0; j < 16; ++j)
      if (keys[j] > best) best = keys[j], pick = lane + 32 * j;
    pick = best_expert(best, pick);
#pragma unroll
    for (int j = 0; j < 16; ++j)
      if (lane + 32 * j == pick) keys[j] = -INFINITY;
    if (lane == k) id = pick;
  }
  CapScratch* s = a.opt.scratch;
  const float raw = route_raw(logits[id]);
  if (lane < a.kp) s->ids[r][lane] = id, s->raw[r][lane] = raw;
  const float sum = cap_sum(raw, a.opt.picks);
  if (lane < a.k0) {
    // Natural probability before route_scale; reconstruct from cached raw score.
    int v = a.opt.mass ? max(1, __float2int_rn(raw / sum * 4096.f)) : (lane ? 1 : 4);
    if (a.opt.forced && a.sess && a.opt.forced[a.sess[r]]) v *= a.opt.boost;
    atomicAdd(s->votes + id, v);
  }
}

// Up to kCapMaxRows rows x 4096 fits 23 bits (saturated for boost=2). Ascending packed keys give
// descending vote with an ascending ID tie break, including zero votes.
__global__ void k_cap_hot(CapBatch a) {
  using Sort = cub::BlockRadixSort<unsigned, 128, 4>;
  __shared__ typename Sort::TempStorage tmp;
  pdl_launch_dependents();
  pdl_wait();
  if (a.solo()) return;
  CapScratch* s = a.opt.scratch;
  const int t = threadIdx.x;
  if (t < 16) s->mask[t] = 0;
  unsigned keys[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = t + j * 128;
    const unsigned vv = min(unsigned(s->votes[e]), (1u << 23) - 1u);
    keys[j] = e < a.E ? ((~vv << 9) | unsigned(e)) : ~0u;
    s->votes[e] = 0;
  }
  __syncthreads();
  Sort(tmp).Sort(keys);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int rank = t * 4 + j, e = keys[j] & 511;
    if (rank < a.u) {
      s->hot[rank] = e;
      atomicOr(s->mask + (e >> 5), 1u << (e & 31));
    }
  }
}

__global__ void k_cap_select(CapBatch a) {
  pdl_wait();
  // Mega6C DSGB10_MOE_UP_RG_SH_EARLY: k_cap_hot (+ earlier gate/bmix writing bxq/bxs) is 100% complete once
  // pdl_wait() returns; trigger k_moe_up_rg immediately so 18 SMs run shared expert during cap select.
  pdl_launch_dependents();
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= a.M || a.solo()) return;
  const int r = min(row, a.live() - 1);
  const CapScratch* s = a.opt.scratch;
  const int e = lane < a.kp ? s->ids[r][lane] : 0;
  const float raw = lane < a.kp ? s->raw[r][lane] : 0.f;
  unsigned bits = __ballot_sync(0xffffffffu, lane < a.kp &&
      ((a.soft && !lane) || (s->mask[e >> 5] & (1u << (e & 31)))));
  int id = 0, n = 0;
  float score = 0.f;
  for (; bits && n < a.opt.picks; ++n, bits &= bits - 1) {
    int src = __ffs(bits) - 1;
    int pick = __shfl_sync(0xffffffffu, e, src);
    float w = __shfl_sync(0xffffffffu, raw, src);
    if (lane == n) id = pick, score = w;
  }
  if (n < a.opt.picks) {
    // Cache the hot tail once per warp, excluding all candidates above the KP cutoff.
    const int last = __shfl_sync(0xffffffffu, e, a.kp - 1);
    const float limit = __shfl_sync(0xffffffffu, raw, a.kp - 1) + a.bias[last];
    float keys[16];
    int ids[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int i = lane + 32 * j, h = i < a.u ? s->hot[i] : a.E;
      const float key = i < a.u ? route_raw(a.logits[(size_t)r * a.E + h]) + a.bias[h] : -INFINITY;
      ids[j] = h;
      keys[j] = key < limit || (key == limit && h > last) ? key : -INFINITY;
    }
    for (; n < a.opt.picks; ++n) {
      int pick = a.E;
      float best = -INFINITY;
#pragma unroll
      for (int j = 0; j < 16; ++j)
        if (keys[j] > best || (keys[j] == best && ids[j] < pick)) pick = ids[j], best = keys[j];
      pick = best_expert(best, pick);
#pragma unroll
      for (int j = 0; j < 16; ++j)
        if (ids[j] == pick) keys[j] = -INFINITY;
      if (lane == n) id = pick, score = route_raw(a.logits[(size_t)r * a.E + pick]);
    }
  }
  const float sum = cap_sum(score, a.opt.picks);
  const int base = row * a.opt.stride;
  if (lane < a.opt.picks) {
    a.idx[base + lane] = id;
    a.wts[base + lane] = score / sum * a.scale;
    if (a.opt.stride > a.opt.picks) {
      a.idx[base + lane + 3] = id;
      a.wts[base + lane + 3] = 0.f;
    }
  }
}

}  // namespace

bool cap_profile(const char* text, int experts, int (&out)[40]) {
  int n = 0;
  while (text && *text && n < 40) {
    char* end;
    long u = std::strtol(text, &end, 10);
    if (end == text || u < kTopK || u > experts) return false;
    out[n++] = int(u);
    if (!*end) break;
    if (*end != ',' || !end[1] || n == 40) return false;
    text = end + 1;
  }
  if (n == 2) {
    const int edge = out[0], mid = out[1];
    for (int i = 0; i < 40; ++i) out[i] = i < 2 || i == 19 || i == 20 || i >= 38 ? edge : mid;
  }
  return n == 2 || n == 40;
}

void router_topk_oea_cap(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float scale,
                         int u, int k0, int kp, bool soft, cudaStream_t st, const int* sess, const int* rows,
                         CapOptions opt) {
  const int max_m = opt.scratch ? kCapMaxRows : 256;
  if ((opt.picks == 3 ? (!opt.scratch || sess || (opt.stride != 3 && opt.stride != 6))
                      : (opt.picks != kTopK || opt.stride != kTopK)) ||
      M < 1 || M > max_m || E > 512 || u < opt.picks || u > E || k0 < 1 || k0 > kTopK ||
      kp < kTopK || kp > 16 || kp > E || (sess && !rows))
    die("router_topk_oea_cap: M=%d E=%d U=%d K0=%d KP=%d", M, E, u, k0, kp);
  if (opt.scratch) {
    if (opt.boost != 1 && opt.boost != 2) die("DSGB10_OEA_PF_BOOST requires 1 or 2");
    CapBatch a{logits, bias, M, E, idx, wts, scale, u, k0, kp, soft, sess, rows, opt};
    const dim3 grid((M + 3) / 4);
    launch_pdl(k_cap_vote, grid, dim3(128), 0, st, true, a);
    launch_pdl(k_cap_hot, dim3(1), dim3(128), 0, st, true, a);
    launch_pdl(k_cap_select, grid, dim3(128), 0, st, true, a);
    return;
  }
  launch_pdl(k_router_topk_oea_cap, dim3(1), dim3(1024), 0, st, true, logits, bias, E, M, idx, wts,
             scale, u, k0, kp, soft, sess, rows);
}

void router_topk_oea(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale, int k0,
                     int kp, cudaStream_t st, const int* sess, const int* rows, const int32_t* tok, const int32_t* pos,
                     const int32_t* slot, const int32_t* state, int max_units) {
  if (E > 512 || k0 < 1 || k0 >= kTopK || kp < kTopK || kp > 24) die("router_topk_oea: E=%d k0=%d kp=%d", E, k0, kp);
  struct Wp {
    float tau;
    int min_k;
    int core_only;
  };
  static const Wp wp = [] {
    float t = 0.f;
    int mk = kTopK, co = 0;
    if (const char* e = std::getenv("DSGB10_MOE_PRUNE_WIDE")) {
      std::sscanf(e, "%f,%d,%d", &t, &mk, &co);
      if (mk < 1) mk = 1;
      if (mk > kTopK) mk = kTopK;
    }
    return Wp{t, mk, co};
  }();
  static const bool dsml_exact = [] {
    const char* e = std::getenv("DSGB10_DSML_EXACT");
    return !e || std::atoi(e) != 0;
  }();
  static const bool think_exact = [] {
    const char* e = std::getenv("DSGB10_THINK_EXACT");
    int v = e ? std::atoi(e) : 1;
    return (v & 4) != 0;
  }();
  static const int think_wide_maxr = [] {
    const char* e = std::getenv("DSGB10_THINK_EXACT_WIDE_MAXR");
    return e ? std::atoi(e) : 128;
  }();
  static const float alpha = getenv("DSGB10_FQ_RENORM") ? (float)atof(getenv("DSGB10_FQ_RENORM")) : 1.f;  // fq
  static const int k0r = getenv("DSGB10_FQ_ROW0_K0") ? std::min(std::max(atoi(getenv("DSGB10_FQ_ROW0_K0")), 0), kTopK - 1) : 0;
  static const bool race = getenv("DSGB10_FQ_OEA_RACE") && atoi(getenv("DSGB10_FQ_OEA_RACE"));
  static const std::pair<int, float> adapt = [] {  // fq: DSGB10_FQ_OEA_ADAPT=K,T (common.cuh fq_core_lane)
    int k = 0;
    float t = 2.f;
    if (const char* e = getenv("DSGB10_FQ_OEA_ADAPT")) std::sscanf(e, "%d,%f", &k, &t);
    return std::make_pair(std::min(std::max(k, 0), kTopK), t);
  }();
  static const int k0t = getenv("DSGB10_FQ_THINK_K0") ? std::min(std::max(atoi(getenv("DSGB10_FQ_THINK_K0")), 0), kTopK - 1) : 0;
  struct ThinkOea {
    int k0;
    int kp;
  };
  static const ThinkOea toea = [] {
    ThinkOea t{0, 0};
    if (const char* e = std::getenv("DSGB10_THINK_OEA")) {
      int a = 0, b = 0;
      if (std::sscanf(e, "%d,%d", &a, &b) == 2 && a >= 1 && a < kTopK && b >= kTopK && b <= 24) {
        t = {a, b};
        std::fprintf(stderr, "router: DSGB10_THINK_OEA=%d,%d (per-row gentle OEA inside <think>; DSML stays 6/6 exact)\n", a, b);
      } else {
        die("DSGB10_THINK_OEA=%s: expected K0,KP with 1 <= K0 < 6, 6 <= KP <= 24", e);
      }
    }
    return t;
  }();
  const bool use_think = think_exact && (think_wide_maxr == 0 || M <= think_wide_maxr);
  // a <think> row's own picks: DSGB10_FQ_THINK_K0 where <think> rows would route exactly, DSGB10_THINK_OEA elsewhere
  const int thk = use_think ? k0t : toea.k0;
  const int thp = use_think ? kp : toea.kp;
  const int32_t* st_ptr = (dsml_exact || use_think || thk > 0) ? state : nullptr;
  static const int router_oea_512 = [] {
    const char* e = std::getenv("DSGB10_ROUTER_OEA_512");
    const int v = e ? std::atoi(e) : 0;
    if (v == 1)
      std::fprintf(stderr, "router: DSGB10_ROUTER_OEA_512=1 (512t 16-warp STACK:0 k_router_topk_oea_512 for M<=32, 0-ULP)\n");
    else if (v >= 2)
      std::fprintf(stderr, "router: DSGB10_ROUTER_OEA_512=%d (multi-CTA STACK:0 k_oea_pass1/pass2 for M>=17, 512t for M<=16, 0-ULP)\n", v);
    return v;
  }();
  if (M > 32 || (router_oea_512 >= 2 && M >= 17)) {
    const dim3 grid((M + 3) / 4);
    launch_pdl(k_oea_zero, dim3(1), dim3(32), 0, st, true);
    launch_pdl(k_oea_pass1, grid, dim3(128), 0, st, true, logits, bias, E, M, route_scale, k0, thk, sess, rows, k0r,
               tok, pos, slot, st_ptr, max_units, adapt.first, adapt.second);
    launch_pdl(k_oea_pass2, grid, dim3(128), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp, thk, thp,
               sess, rows, wp.tau, wp.min_k, wp.core_only, tok, pos, slot, st_ptr, max_units, dsml_exact, use_think,
               alpha, k0r, race);
  } else if (router_oea_512 >= 1) {
    launch_pdl(k_router_topk_oea_512, dim3(1), dim3(512), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp, thk,
               thp, sess, rows, wp.tau, wp.min_k, wp.core_only, tok, pos, slot, st_ptr, max_units, dsml_exact, use_think,
               alpha, k0r, adapt.first, adapt.second);
  } else {
    launch_pdl(k_router_topk_oea, dim3(1), dim3(1024), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp, thk,
               thp, sess, rows, wp.tau, wp.min_k, wp.core_only, tok, pos, slot, st_ptr, max_units, dsml_exact, use_think,
               alpha, k0r, adapt.first, adapt.second);
  }
}

// Wave 8A: 1-read 320-thread RMSNorm for D=5120 (caches 2x uint4 = 16 bf16/thread in registers, halving x DRAM reads).
__global__ void __launch_bounds__(320) k_rmsnorm_5120(const __nv_bfloat16* __restrict__ x,
                                                      const __nv_bfloat16* __restrict__ w, float eps,
                                                      __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ q,
                                                      uint8_t* __restrict__ qs) {
  __shared__ float ws[10];
  const size_t row = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();
  const __nv_bfloat16* xr = x + row * 5120;
  const uint4 v0 = *reinterpret_cast<const uint4*>(xr + 8 * tid);
  const uint4 v1 = *reinterpret_cast<const uint4*>(xr + 8 * (tid + 320));
  float ss = 0.f;
  auto acc8 = [&](const uint4& v) {
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = bf16_lo(vv[j]), b = bf16_hi(vv[j]);
      ss = fmaf(a, a, ss);
      ss = fmaf(b, b, ss);
    }
  };
  acc8(v0);
  acc8(v1);
  ss = warp_sum(ss);
  if (lane == 0) ws[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tot += ws[i];
    ws[0] = rsqrtf(tot * (1.0f / 5120.f) + eps);
  }
  __syncthreads();
  const float r = ws[0];
  auto emit8 = [&](const uint4& v, int c) {
    const uint4 wv = *reinterpret_cast<const uint4*>(w + 8 * c);
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
      y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
    }
    if (yb) {
      uint4 o;
      o.x = pack_bf16x2(y[0], y[1]);
      o.y = pack_bf16x2(y[2], y[3]);
      o.z = pack_bf16x2(y[4], y[5]);
      o.w = pack_bf16x2(y[6], y[7]);
      *reinterpret_cast<uint4*>(yb + row * 5120 + 8 * c) = o;
    }
    if (q) {
      float amax = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(y[j]));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t e = act_scale_byte(amax);
      const float inv = __uint_as_float((254u - e) << 23);
      const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv), e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
      *reinterpret_cast<uint2*>(q + row * 5120 + 8 * c) = qv;
      if ((tid & 3) == 0 && qs) qs[row * 160 + (c >> 2)] = (uint8_t)e;
    }
  };
  emit8(v0, tid);
  emit8(v1, tid + 320);
}

// Wave 10B: 1-read 160-thread RMSNorm for D=1280 (caches 1x uint4 = 8 bf16/thread in registers), with optional
// fused BF16, FP8 (q8/s8), and lane-matched MXFP4 (q4/s4) outputs — bit-identical to rmsnorm + quant_mxf4_perm_p.
__global__ void __launch_bounds__(160) k_rmsnorm_1280(const __nv_bfloat16* __restrict__ x,
                                                      const __nv_bfloat16* __restrict__ w, float eps,
                                                      __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ q8,
                                                      uint8_t* __restrict__ s8, uint8_t* __restrict__ q4,
                                                      uint8_t* __restrict__ s4) {
  __shared__ float ws[5];
  const size_t row = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();
  const uint4 v = *reinterpret_cast<const uint4*>(x + row * 1280 + 8 * tid);
  const uint32_t* vv = &v.x;
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a = bf16_lo(vv[j]), b = bf16_hi(vv[j]);
    ss = fmaf(a, a, ss);
    ss = fmaf(b, b, ss);
  }
  ss = warp_sum(ss);
  if (lane == 0) ws[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = ws[0] + ws[1] + ws[2] + ws[3] + ws[4];
    ws[0] = rsqrtf(tot * (1.0f / 1280.f) + eps);
  }
  __syncthreads();
  const float r = ws[0];
  const uint4 wv = *reinterpret_cast<const uint4*>(w + 8 * tid);
  const uint32_t* wp = &wv.x;
  float y[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
    y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
  }
  if (yb) {
    uint4 o;
    o.x = pack_bf16x2(y[0], y[1]);
    o.y = pack_bf16x2(y[2], y[3]);
    o.z = pack_bf16x2(y[4], y[5]);
    o.w = pack_bf16x2(y[6], y[7]);
    *reinterpret_cast<uint4*>(yb + row * 1280 + 8 * tid) = o;
  }
  if (q8 || q4) {
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(y[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const int blk = tid >> 2, t = tid & 3;
    if (q8) {
      const uint32_t e = act_scale_byte(amax);
      const float inv = __uint_as_float((254u - e) << 23);
      const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv), e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
      *reinterpret_cast<uint2*>(q8 + row * 1280 + 8 * tid) = qv;
      if (t == 0 && s8) s8[row * 40 + blk] = (uint8_t)e;
    }
    if (q4) {
      const uint32_t ex = act_scale_byte_fp4(amax);
      const float inv = __uint_as_float((254u - ex) << 23);
      const uint32_t w4 = e2m1x2_pack(y[0] * inv, y[1] * inv) | (e2m1x2_pack(y[2] * inv, y[3] * inv) << 8) |
                          (e2m1x2_pack(y[4] * inv, y[5] * inv) << 16) | (e2m1x2_pack(y[6] * inv, y[7] * inv) << 24);
      reinterpret_cast<uint32_t*>(q4 + row * 640 + blk * 16)[t] = w4;
      if (t == 0 && s4) s4[row * 40 + blk] = (uint8_t)ex;
    }
  }
}

void rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, int D, float eps, __nv_bfloat16* y, uint8_t* q,
             uint8_t* s, cudaStream_t st, int threads) {
  if (D % 256 || D > 8192 || threads < 0 || threads % 32 || threads > 1024) die("rmsnorm: D=%d threads=%d", D, threads);
  if (D == 5120 && threads == 0) {
    launch_pdl(k_rmsnorm_5120, dim3(M), dim3(320), 0, st, true, x, w, eps, y, q, s);
    return;
  }
  if (D == 1280 && threads == 0) {
    launch_pdl(k_rmsnorm_1280, dim3(M), dim3(160), 0, st, true, x, w, eps, y, q, s, (uint8_t*)nullptr, (uint8_t*)nullptr);
    return;
  }
  launch_pdl(k_rmsnorm, dim3(M), dim3(threads ? threads : D / 8), 0, st, true, x, w, D, eps, y, q, s);
}

void rmsnorm_1280_mxf4(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, float eps, uint8_t* q4, uint8_t* s4,
                       uint8_t* q8, uint8_t* s8, cudaStream_t st) {
  launch_pdl(k_rmsnorm_1280, dim3(M), dim3(160), 0, st, true, x, w, eps, (__nv_bfloat16*)nullptr, q8, s8, q4, s4);
}

void router_topk(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                 cudaStream_t st) {
  if (E > 512) die("router_topk: E=%d", E);
  static const bool use_redux = [] {
    const char* e = std::getenv("DSGB10_ROUTER_REDUX");
    const bool on = e && std::atoi(e) != 0;
    if (on) std::fprintf(stderr, "dsk: DSGB10_ROUTER_REDUX=1 (REDUX.SYNC monotonic u32 top-k, kPer=12 for E=384)\n");
    return on;
  }();
  if (use_redux) {
    if (E == 384)
      launch_pdl(k_router_topk_redux<12>, dim3((M + 3) / 4), dim3(128), 0, st, true, logits, bias, E, M, idx, wts,
                 route_scale);
    else
      launch_pdl(k_router_topk_redux<16>, dim3((M + 3) / 4), dim3(128), 0, st, true, logits, bias, E, M, idx, wts,
                 route_scale);
    return;
  }
  launch_pdl(k_router_topk, dim3((M + 3) / 4), dim3(128), 0, st, true, logits, bias, E, M, idx, wts, route_scale);
}

}  // namespace dsk
