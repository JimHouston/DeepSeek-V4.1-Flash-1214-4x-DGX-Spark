#pragma once
// ============================================================================
// dspark/w38_5_c1_drafter.hpp — W38-5 C1 Strictly Lossless Drafter Suite
//   Ported from knapcio/ds41-fast v0.19 (0-TVD / 0-KL / 0-ULP greedy):
//     1. DSGB10_SAM_SOFT_PRIOR=1   (default 0) — Continuous SAM/TAGE Soft-Prior
//        Fusion into DSpark proposal logits (ds41_oco_sam_hfd.hpp)
//     2. DSGB10_YTREE=1            (default 0) — Multi-Token Y-Tree Fork
//        (L_fork = 1..3, arbitrary fork_d for T=0 greedy, L_fork = 1..3 for T>0
//        Maximal Verify; ds41_ytree_cont.hpp + ds41_ytree_markov.hpp)
//     3. DSGB10_HFD_FASTWEIGHTS=1  (default 0) — HFD-1214 Per-Request L2-Resident
//        SWR Prompt Priming + Online PA Fast-Weights + <think> Guard
//        (ds41_hfd_fastweights.hpp + ds41_hfd_fastweights_cuda.cuh)
//
// Invariants:
//   - All 3 features default to 0 (disabled -> 0-ULP identical to baseline).
//   - Modifies ONLY DSpark proposal logits / tree topology (NEVER target logits
//     or target sampling distributions -> strictly 0-TVD / 0-KL lossless).
//   - Zero extra RoCE bytes for SAM Soft-Prior & HFD-1214 (100% TP4 bit-exact).
//   - Zero heap allocations on the per-step hot path.
//   - Compiles cleanly under both g++ -std=gnu++20 and nvcc -std=c++20 sm_121a.
// ============================================================================
// MARKER: W38_5_C1_DRAFTER_HPP_V1

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#if defined(__CUDACC__)
#define W38_5_HD __host__ __device__ __forceinline__
#else
#define W38_5_HD inline
#endif

namespace dspark {
namespace w38_5 {

// ============================================================================
// Shared Env Parsing & Safe Math Helpers
// ============================================================================

inline bool parse_env_bool(const char* name, bool def) noexcept {
  const char* v = std::getenv(name);
  if (!v || !*v) return def;
  if (v[0] == '0' && v[1] == '\0') return false;
  if ((v[0] == 'f' || v[0] == 'F') && (v[1] == 'a' || v[1] == 'A')) return false;
  if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
  if ((v[0] == 'n' || v[0] == 'N') && (v[1] == 'o' || v[1] == 'O')) return false;
  return std::atoi(v) != 0 || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
}

inline int32_t parse_env_int(const char* name, int32_t def, int32_t lo, int32_t hi) noexcept {
  const char* v = std::getenv(name);
  if (!v || !*v) return def;
  int32_t x = static_cast<int32_t>(std::atoi(v));
  if (x < lo) x = lo;
  if (x > hi) x = hi;
  return x;
}

inline float parse_env_float(const char* name, float def, float lo, float hi) noexcept {
  const char* v = std::getenv(name);
  if (!v || !*v) return def;
  char* end = nullptr;
  float x = std::strtof(v, &end);
  if (end == v || !std::isfinite(x)) return def;
  if (x < lo) x = lo;
  if (x > hi) x = hi;
  return x;
}

W38_5_HD bool isfinite_f32(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

W38_5_HD float clamp_f32(float x, float lo, float hi) noexcept {
  if (!isfinite_f32(x)) return lo;
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}

W38_5_HD float safe_logf(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return logf(x);
#else
  return std::log(x);
#endif
}

W38_5_HD uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

W38_5_HD uint32_t f32_to_u32_bits(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(x);
#else
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

W38_5_HD float u32_bits_to_f32(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
#endif
}

W38_5_HD uint16_t f32_to_bf16_bits_finite(float x) noexcept {
  if (!isfinite_f32(x)) return 0u;
  uint32_t u = f32_to_u32_bits(x);
  // Round-to-nearest-even to BF16
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

W38_5_HD float bf16_bits_to_f32_safe(uint16_t b) noexcept {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  const float x = u32_bits_to_f32(u);
  return isfinite_f32(x) ? x : 0.0f;
}

// ============================================================================
// Feature 1: Continuous SAM/TAGE Soft-Prior Fusion (DSGB10_SAM_SOFT_PRIOR=1)
//   Ported from knapcio/ds41-fast v0.19 (ds41_oco_sam_hfd.hpp)
// ============================================================================

inline constexpr int32_t kSoftPriorCtxLen    = 5;
inline constexpr int32_t kSoftPriorMinOrder  = 2;
inline constexpr int32_t kSoftPriorTableSize = 128;  // power of 2 (128 * 16 B = 2 KiB)
inline constexpr int32_t kSoftPriorTableMask = kSoftPriorTableSize - 1;
inline constexpr float   kSoftPriorHardCap   = 3.5f;
inline constexpr int32_t kSoftPriorRingSlots = 8;    // matches model::ops::kInSlots

struct SamSoftPriorConfig {
  bool    enabled       = false;  // DSGB10_SAM_SOFT_PRIOR (default 0)
  int32_t min_match_len = 2;      // DSGB10_SAM_SOFT_PRIOR_MIN_LEN (default 2, range 2..5)
  float   w_sam         = 1.25f;  // DSGB10_SAM_SOFT_PRIOR_W (default 1.25)
  float   delta_max     = 3.00f;  // DSGB10_SAM_SOFT_PRIOR_MAX (default 3.0, <= 3.5)
  float   min_tage_conf = 0.35f;  // DSGB10_SAM_SOFT_PRIOR_TAGE_MIN (default 0.35)
  int32_t max_scan      = 512;    // DSGB10_SAM_SOFT_PRIOR_SCAN (default 512)

  static const SamSoftPriorConfig& get() noexcept {
    static const SamSoftPriorConfig cfg = [] {
      SamSoftPriorConfig c{};
      c.enabled       = parse_env_bool("DSGB10_SAM_SOFT_PRIOR", false);
      c.min_match_len = parse_env_int("DSGB10_SAM_SOFT_PRIOR_MIN_LEN", 2, kSoftPriorMinOrder, kSoftPriorCtxLen);
      c.w_sam         = parse_env_float("DSGB10_SAM_SOFT_PRIOR_W", 1.25f, 0.0f, 3.0f);
      c.delta_max     = parse_env_float("DSGB10_SAM_SOFT_PRIOR_MAX", 3.00f, 0.0f, kSoftPriorHardCap);
      c.min_tage_conf = parse_env_float("DSGB10_SAM_SOFT_PRIOR_TAGE_MIN", 0.35f, 0.05f, 1.0f);
      c.max_scan      = parse_env_int("DSGB10_SAM_SOFT_PRIOR_SCAN", 512, 32, 4096);
      return c;
    }();
    return cfg;
  }
};

W38_5_HD float bounded_soft_prior_delta(int32_t length, float confidence, const SamSoftPriorConfig& cfg) noexcept {
  const float dmax = clamp_f32(cfg.delta_max, 0.0f, kSoftPriorHardCap);
  const float w = clamp_f32(cfg.w_sam, 0.0f, 3.0f);
  if (dmax <= 0.0f || w <= 0.0f || length <= 0) return 0.0f;
  const float delta = w * safe_logf(1.0f + static_cast<float>(length)) * clamp_f32(confidence, 0.0f, 1.0f);
  return clamp_f32(delta, 0.0f, dmax);
}

W38_5_HD float compute_sam_soft_prior_delta(int32_t match_len, const SamSoftPriorConfig& cfg) noexcept {
  if (!cfg.enabled || match_len < kSoftPriorMinOrder || match_len < cfg.min_match_len) return 0.0f;
  return bounded_soft_prior_delta(match_len, 1.0f, cfg);
}

W38_5_HD float compute_tage_soft_prior_delta(int32_t provider_len, float confidence,
                                             const SamSoftPriorConfig& cfg) noexcept {
  if (!cfg.enabled || !isfinite_f32(confidence) || confidence < cfg.min_tage_conf) return 0.0f;
  return bounded_soft_prior_delta(provider_len > 0 ? provider_len : 1, confidence, cfg);
}

W38_5_HD uint64_t soft_prior_ngram_hash(const int32_t* ctx, int32_t ctx_len, int32_t order) noexcept {
  if (!ctx || order < kSoftPriorMinOrder || ctx_len < order) return 0ULL;
  uint64_t h = splitmix64(static_cast<uint64_t>(order) * 0x517CC1B727220A95ULL ^ 0x53504632ULL);
  const int32_t start = ctx_len - order;
  for (int32_t i = 0; i < order; ++i) {
    const uint64_t tk = static_cast<uint64_t>(static_cast<uint32_t>(ctx[start + i]));
    h = splitmix64(h ^ (tk + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2)));
  }
  return (h == 0ULL) ? 1ULL : h;
}

struct alignas(8) SoftPriorHashEntry {
  uint64_t key_hash;  // 0 => empty
  int32_t  sam_tok;   // >= 0
  float    delta;     // bounded log-odds boost in (0, delta_max]
};
static_assert(sizeof(SoftPriorHashEntry) == 16, "SoftPriorHashEntry must be 16 bytes");

struct alignas(16) DeviceSamSoftPriorTable {
  uint32_t step_tag;                    // exact step id for race-free ring validation
  uint32_t active;                      // 1 if active for this step
  uint32_t max_order;                   // <= kSoftPriorCtxLen
  int32_t  init_ctx_len;                // [0..kSoftPriorCtxLen]
  int32_t  init_ctx[kSoftPriorCtxLen];  // committed prefix tail ending with step root
  int32_t  tage_tok0;                   // optional depth-0 TAGE/RAS hint (-1 if none)
  float    tage_delta0;                 // optional depth-0 TAGE/RAS boost
  uint32_t pad0;
  SoftPriorHashEntry table[kSoftPriorTableSize];
};
static_assert(std::is_trivially_copyable<DeviceSamSoftPriorTable>::value,
              "DeviceSamSoftPriorTable must be trivially copyable");
static_assert((sizeof(DeviceSamSoftPriorTable) & 15u) == 0u,
              "DeviceSamSoftPriorTable must be 16-byte aligned");

W38_5_HD void soft_prior_table_clear(DeviceSamSoftPriorTable& tbl) noexcept {
  tbl.step_tag     = 0u;
  tbl.active       = 0u;
  tbl.max_order    = static_cast<uint32_t>(kSoftPriorCtxLen);
  tbl.init_ctx_len = 0;
  for (int32_t i = 0; i < kSoftPriorCtxLen; ++i) tbl.init_ctx[i] = -1;
  tbl.tage_tok0    = -1;
  tbl.tage_delta0  = 0.0f;
  tbl.pad0         = 0u;
  for (int32_t i = 0; i < kSoftPriorTableSize; ++i) {
    tbl.table[i].key_hash = 0ULL;
    tbl.table[i].sam_tok  = -1;
    tbl.table[i].delta    = 0.0f;
  }
}

W38_5_HD void soft_prior_push_ctx_tok(int32_t* ctx, int32_t& ctx_len, int32_t tok) noexcept {
  if (tok < 0) return;
  if (ctx_len < kSoftPriorCtxLen) {
    ctx[ctx_len++] = tok;
  } else {
    for (int32_t i = 0; i + 1 < kSoftPriorCtxLen; ++i) ctx[i] = ctx[i + 1];
    ctx[kSoftPriorCtxLen - 1] = tok;
  }
}

W38_5_HD bool soft_prior_table_insert(DeviceSamSoftPriorTable& tbl, uint64_t key_hash,
                                      int32_t sam_tok, float delta) noexcept {
  if (key_hash == 0ULL || sam_tok < 0 || !isfinite_f32(delta) || !(delta > 0.0f)) return false;
  const float d_safe = clamp_f32(delta, 0.0f, kSoftPriorHardCap);
  const uint32_t start = static_cast<uint32_t>(key_hash) & static_cast<uint32_t>(kSoftPriorTableMask);
  for (uint32_t p = 0; p < 8u; ++p) {
    const uint32_t idx = (start + p) & static_cast<uint32_t>(kSoftPriorTableMask);
    auto& e = tbl.table[idx];
    if (e.key_hash == 0ULL || e.key_hash == key_hash) {
      e.key_hash = key_hash;
      e.sam_tok  = sam_tok;
      e.delta    = d_safe;
      return true;
    }
  }
  // Overwrite primary slot on full probe window (most recent recency wins)
  tbl.table[start].key_hash = key_hash;
  tbl.table[start].sam_tok  = sam_tok;
  tbl.table[start].delta    = d_safe;
  return true;
}

W38_5_HD bool lookup_sam_soft_prior(const DeviceSamSoftPriorTable& tbl, const int32_t* ctx,
                                    int32_t ctx_len, int32_t depth_j,
                                    int32_t& out_tok, float& out_delta) noexcept {
  out_tok = -1;
  out_delta = 0.0f;
  if (!tbl.active) return false;
  if (ctx && ctx_len >= kSoftPriorMinOrder) {
    const int32_t max_ord = (static_cast<int32_t>(tbl.max_order) < kSoftPriorCtxLen)
        ? static_cast<int32_t>(tbl.max_order) : kSoftPriorCtxLen;
    const int32_t hi = (ctx_len < max_ord) ? ctx_len : max_ord;
    for (int32_t ord = hi; ord >= kSoftPriorMinOrder; --ord) {
      const uint64_t h = soft_prior_ngram_hash(ctx, ctx_len, ord);
      if (h == 0ULL) continue;
      const uint32_t start = static_cast<uint32_t>(h) & static_cast<uint32_t>(kSoftPriorTableMask);
      for (uint32_t p = 0; p < 8u; ++p) {
        const uint32_t idx = (start + p) & static_cast<uint32_t>(kSoftPriorTableMask);
        const auto& e = tbl.table[idx];
        if (e.key_hash == 0ULL) break;
        if (e.key_hash == h && e.sam_tok >= 0 && e.delta > 0.0f) {
          out_tok = e.sam_tok;
          out_delta = clamp_f32(e.delta, 0.0f, kSoftPriorHardCap);
          break;
        }
      }
      if (out_tok >= 0) break;
    }
  }
  if (depth_j == 0 && tbl.tage_tok0 >= 0 && tbl.tage_delta0 > out_delta) {
    out_tok = tbl.tage_tok0;
    out_delta = clamp_f32(tbl.tage_delta0, 0.0f, kSoftPriorHardCap);
  }
  return (out_tok >= 0 && out_delta > 0.0f);
}

// Host builder: scans recent committed history (prompt tail + generated tokens) in < 4 us.
inline void build_sam_soft_prior_table(
    DeviceSamSoftPriorTable& tbl,
    const int32_t* prompt, size_t prompt_len,
    const int32_t* gen, size_t gen_len,
    const SamSoftPriorConfig& cfg,
    int32_t tage_tok0 = -1, int32_t tage_len0 = 0, float tage_conf0 = 0.0f
) noexcept {
  soft_prior_table_clear(tbl);
  if (!cfg.enabled) return;

  const size_t total = (prompt ? prompt_len : 0u) + (gen ? gen_len : 0u);
  const size_t cap = static_cast<size_t>(cfg.max_scan > 0 ? cfg.max_scan : 512);
  const size_t take = (total > cap) ? cap : total;

  int32_t stack_buf[516];
  std::vector<int32_t> heap_buf;
  int32_t* buf = stack_buf;
  if (take > 516u) {
    heap_buf.resize(take);
    buf = heap_buf.data();
  }

  const size_t start_global = total - take;
  size_t out_i = 0;
  if (prompt && start_global < prompt_len) {
    const size_t p_cnt = std::min(prompt_len - start_global, take);
    std::memcpy(buf, prompt + start_global, p_cnt * sizeof(int32_t));
    out_i += p_cnt;
  }
  if (gen && out_i < take) {
    const size_t g_start = (start_global > prompt_len) ? (start_global - prompt_len) : 0u;
    const size_t g_cnt = std::min(gen_len - g_start, take - out_i);
    std::memcpy(buf + out_i, gen + g_start, g_cnt * sizeof(int32_t));
    out_i += g_cnt;
  }

  // Populate init_ctx with last kSoftPriorCtxLen tokens
  const size_t tail_n = (out_i > static_cast<size_t>(kSoftPriorCtxLen))
      ? static_cast<size_t>(kSoftPriorCtxLen) : out_i;
  for (size_t i = 0; i < tail_n; ++i) {
    const int32_t tk = buf[out_i - tail_n + i];
    if (tk >= 0) soft_prior_push_ctx_tok(tbl.init_ctx, tbl.init_ctx_len, tk);
  }

  bool any = false;
  if (tage_tok0 >= 0) {
    const float d0 = compute_tage_soft_prior_delta(tage_len0, tage_conf0, cfg);
    if (d0 > 0.0f) {
      tbl.tage_tok0 = tage_tok0;
      tbl.tage_delta0 = d0;
      any = true;
    }
  }

  const float d2 = compute_sam_soft_prior_delta(2, cfg);
  const float d3 = compute_sam_soft_prior_delta(3, cfg);
  const float d4 = compute_sam_soft_prior_delta(4, cfg);
  const float d5 = compute_sam_soft_prior_delta(5, cfg);

  for (size_t pos = static_cast<size_t>(kSoftPriorMinOrder); pos < out_i; ++pos) {
    const int32_t next_tok = buf[pos];
    if (next_tok < 0) continue;
    if (d2 > 0.0f && pos >= 2u && buf[pos - 1] >= 0 && buf[pos - 2] >= 0) {
      any |= soft_prior_table_insert(tbl, soft_prior_ngram_hash(buf + pos - 2u, 2, 2), next_tok, d2);
    }
    if (d3 > 0.0f && pos >= 3u && buf[pos - 3] >= 0) {
      any |= soft_prior_table_insert(tbl, soft_prior_ngram_hash(buf + pos - 3u, 3, 3), next_tok, d3);
    }
    if (d4 > 0.0f && pos >= 4u && buf[pos - 4] >= 0) {
      any |= soft_prior_table_insert(tbl, soft_prior_ngram_hash(buf + pos - 4u, 4, 4), next_tok, d4);
    }
    if (d5 > 0.0f && pos >= 5u && buf[pos - 5] >= 0) {
      any |= soft_prior_table_insert(tbl, soft_prior_ngram_hash(buf + pos - 5u, 5, 5), next_tok, d5);
    }
  }
  tbl.active = any ? 1u : 0u;
}

// Saved single logit entry per Markov depth so b.logits stays clean for Y-Tree branch-1!
struct SamSoftPriorSave {
  int32_t idx;       // local vocab index modified, or -1 if none
  float   orig_val;  // original unmodified b.logits value
};

// ============================================================================
// Feature 2: Multi-Token Y-Tree Fork (DSGB10_YTREE=1)
//   Ported from knapcio/ds41-fast v0.19 (ds41_ytree_cont.hpp + ds41_ytree_markov.hpp)
// ============================================================================

inline constexpr int32_t kYTreeMaxDepths  = 5;  // scan depths 0..4 (up to nd - 2)
inline constexpr int32_t kYTreeMaxForkLen = 3;  // alt_d + cont_1 + cont_2

struct YTreeConfig {
  bool    enabled      = false;  // DSGB10_YTREE (default 0)
  int32_t max_fork_len = 3;      // DSGB10_YTREE_MAX_FORK_LEN (default 3, range 1..3)
  float   min_ev       = 0.06f;  // DSGB10_YTREE_MIN_EV (default 0.06)
  int32_t max_depth    = 4;      // DSGB10_YTREE_MAX_DEPTH (default 4, range 0..4)

  static const YTreeConfig& get() noexcept {
    static const YTreeConfig cfg = [] {
      YTreeConfig c{};
      c.enabled      = parse_env_bool("DSGB10_YTREE", false);
      c.max_fork_len = parse_env_int("DSGB10_YTREE_MAX_FORK_LEN", 3, 1, kYTreeMaxForkLen);
      c.min_ev       = parse_env_float("DSGB10_YTREE_MIN_EV", 0.06f, 0.0f, 0.50f);
      c.max_depth    = parse_env_int("DSGB10_YTREE_MAX_DEPTH", 4, 0, kYTreeMaxDepths - 1);
      return c;
    }();
    return cfg;
  }
};

// Shared POD between dspark/dspark.cu and model/spec.cu (backward-compatible prefix!)
struct YTreeDraftInfoPod {
  int32_t active;    // 0: off, 1: solo T>0 MV, 2: solo T=0 Greedy
  int32_t c[3];      // distinct top-3 candidates at depth fork_d
  float   q0[3];     // exact proposal probabilities at depth fork_d
  int32_t b1_tok;    // Branch-1 continuation 1 (depth fork_d + 1)
  float   b1_q_est;  // calibrated confidence for b1_tok
  int32_t fork_d;    // fork depth in [0..nd-2] (always 0 for T>0 MV)
  int32_t b1_tok2;   // Branch-1 continuation 2 (depth fork_d + 2, for L_fork = 3)
  float   b1_q_est2; // calibrated confidence for b1_tok2
};

W38_5_HD float ytree_logit(float p) noexcept {
  const float c = clamp_f32(p, 1e-5f, 1.0f - 1e-5f);
  return safe_logf(c / (1.0f - c));
}

W38_5_HD float ytree_sig(float z) noexcept {
#if defined(__CUDA_ARCH__)
  return 1.0f / (1.0f + expf(-z));
#else
  return 1.0f / (1.0f + std::exp(-z));
#endif
}

// Frozen knapcio/ds41-fast logistic sibling calibration for greedy C1 tree/Y-tree.
W38_5_HD float ytree_calibrated_p1(float s_d, float q_prim, float q_alt) noexcept {
  const float lc = ytree_logit(s_d);
  const float q0_cal = ytree_sig(-0.4152f + 0.6650f * lc + 0.4123f * ytree_logit(q_prim));
  const float rem = (1.0f - q0_cal) > 0.0f ? (1.0f - q0_cal) : 0.0f;
  const float denom = (1.0f - q_prim) > 1e-4f ? (1.0f - q_prim) : 1e-4f;
  const float q1_cond = clamp_f32(q_alt / denom, 1e-5f, 1.0f - 1e-5f);
  const float p1 = rem * ytree_sig(-0.6747f + 0.5876f * ytree_logit(q1_cond) + 0.4436f * lc);
  return (p1 < rem) ? p1 : rem;
}

// ============================================================================
// Feature 3: HFD-1214 Fast-Weights + <think> Guard (DSGB10_HFD_FASTWEIGHTS=1)
//   Ported from knapcio/ds41-fast v0.19 (ds41_hfd_fastweights.hpp / cuda.cuh)
// ============================================================================

inline constexpr int32_t  kHfdRank       = 32;     // 32320 * 32 * 2 B = 2.07 MB (L2-resident!)
inline constexpr int32_t  kHfdVFull      = 129280; // DeepSeek-1214 vocab
inline constexpr float    kHfdHardCap    = 3.0f;
inline constexpr uint64_t kHfdKeySaltMk  = 0x9E3779B97F4A7C15ULL;

struct HfdConfig {
  bool  enabled     = false;  // DSGB10_HFD_FASTWEIGHTS (default 0)
  bool  think_guard = true;   // DSGB10_HFD_THINK_GUARD (default 1 when HFD on)
  float prime_scale = 0.35f;  // DSGB10_HFD_PRIME_SCALE (SWR prompt priming)
  float prime_min   = -0.60f;
  float prime_max   = 1.40f;
  float pa_eta_b    = 0.20f;  // DSGB10_HFD_PA_ETA_B (online PA unigram step)
  float pa_eta_f    = 0.40f;  // DSGB10_HFD_PA_ETA_F (online PA associative step)
  float decay_b     = 0.990f; // DSGB10_HFD_DECAY_B
  float decay_f     = 0.985f; // DSGB10_HFD_DECAY_F
  float clamp_b     = 2.00f;
  float clamp_f     = 1.50f;
  float max_delta   = 3.00f;  // DSGB10_HFD_MAX_DELTA (<= 3.0)

  static const HfdConfig& get() noexcept {
    static const HfdConfig cfg = [] {
      HfdConfig c{};
      c.enabled     = parse_env_bool("DSGB10_HFD_FASTWEIGHTS", false);
      c.think_guard = parse_env_bool("DSGB10_HFD_THINK_GUARD", true);
      c.prime_scale = parse_env_float("DSGB10_HFD_PRIME_SCALE", 0.35f, 0.0f, 1.5f);
      c.pa_eta_b    = parse_env_float("DSGB10_HFD_PA_ETA_B", 0.20f, 0.0f, 1.0f);
      c.pa_eta_f    = parse_env_float("DSGB10_HFD_PA_ETA_F", 0.40f, 0.0f, 1.5f);
      c.decay_b     = parse_env_float("DSGB10_HFD_DECAY_B", 0.990f, 0.90f, 1.0f);
      c.decay_f     = parse_env_float("DSGB10_HFD_DECAY_F", 0.985f, 0.90f, 1.0f);
      c.max_delta   = parse_env_float("DSGB10_HFD_MAX_DELTA", 3.00f, 0.0f, kHfdHardCap);
      return c;
    }();
    return cfg;
  }
};

W38_5_HD float det_rademacher_sign(uint64_t salt, uint32_t idx) noexcept {
  const uint64_t h = splitmix64(salt ^ (static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL));
  return (h & 1ULL) ? 1.0f : -1.0f;
}

// Host SWR prompt priming on this rank's local vocab shard [vbase, vbase + vlocal).
// Deterministic across all 4 TP ranks, zero RoCE bytes, < 30 us on Grace CPU.
inline void hfd_compute_swr_prime_host(
    const int32_t* prompt, size_t n,
    int32_t vbase, int32_t vlocal,
    const HfdConfig& cfg,
    uint16_t* out_b_bf16,
    int32_t* scratch_counts
) noexcept {
  if (!out_b_bf16 || !scratch_counts || vlocal <= 0) return;
  std::memset(out_b_bf16, 0, static_cast<size_t>(vlocal) * sizeof(uint16_t));
  if (!cfg.enabled || !prompt || n == 0u || !(cfg.prime_scale > 0.0f)) return;

  std::memset(scratch_counts, 0, static_cast<size_t>(vlocal) * sizeof(int32_t));
  for (size_t i = 0; i < n; ++i) {
    const int32_t t = prompt[i];
    if (t >= vbase && t < vbase + vlocal) {
      ++scratch_counts[t - vbase];
    }
  }
  const double expected = static_cast<double>(n) / static_cast<double>(kHfdVFull);
  const double denom = expected + 1.0;
  for (int32_t v = 0; v < vlocal; ++v) {
    const int32_t cnt = scratch_counts[v];
    if (cnt > 0) {
      const double lift = static_cast<double>(cfg.prime_scale) *
                          std::log((static_cast<double>(cnt) + 1.0) / denom);
      const float val = clamp_f32(
          clamp_f32(static_cast<float>(lift), cfg.prime_min, cfg.prime_max),
          -cfg.clamp_b, cfg.clamp_b);
      out_b_bf16[v] = f32_to_bf16_bits_finite(val);
    }
  }
}

}  // namespace w38_5
}  // namespace dspark
