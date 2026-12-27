// Unified calibrated per-(active S, body bucket) step-latency tables for batch speculative decoding (V7).
// Adapted for repo-pr26/exp-mia3a (kMaxSess=126, kMaxRows=640, kNumWideBuckets=30 -> 46 valid buckets):
//   b = 0      : invalid
//   b = 1..16  : exact decode bodies R = 1..16
//   b = 17..24 : wide64 buckets {20, 24, 28, 32, 40, 48, 56, 64}
//   b = 25..46 : wide640 buckets {80, 96, ..., 640}
// Calibrated to live 4x DGX Spark (GB10 sm_121a) exp-mia3a/exp-mia3b THINK_EXACT=7 telemetry.
// Deterministic integer microseconds used identically on all 4 TP ranks.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "model/spec_batch.h"

namespace model {

constexpr int kBatchCostBuckets = kDecodeRows + ops::kNumWideBuckets + 1;  // 16 + 30 + 1 = 47
static_assert(kBatchCostBuckets == 47, "StepIn::batch_cost_us[47] layout");
static_assert(kBatchCostBuckets <= 64, "uint64_t batch_allowed_mask holds all buckets");

// Representative full-step GPU microseconds C[S][b] for active session count S = 1..16, buckets b = 0..24
// (R=1..16 exact, Rb=20,24,28,32,40,48,56,64). Buckets b=25..46 (Rb=80..640) and S>16 are filled
// deterministically by fill_batch_cost_us().
// Live anchors (exp-mia3a/b THINK_EXACT=7, rank.0.log):
//   S=1: 16.0, 19.4, 22.5, 25.6, 28.5, 31.3, 35.8, 36.2 ms (R=1..8)
//   S=2: 22.4 (3), 25.9 (4), 28.7 (5), 31.3 (6), 37.4 (8), 40.0 (10)
//   S=4: 25.0 (4), 28.3 (5), 30.9 (6), 35.4 (7), 38.6 (8), 41.0 (9), 41.8 (10),
//        43.7 (11), 45.9 (12), 47.7 (13), 50.0 (14), 52.9 (15), 53.2 (16)
//   S=8: 38.5 (8), 41.5 (10), 47.4 (12), 50.0 (14), 53.7 (15), 53.8 (16),
//        [63.0 (20), 69.0 (24), 73.8 (28)], 77.8 (32), 83.9 (40), [92.5 (48)]
inline constexpr uint32_t kBatchCostUsV7Base[17][25] = {
    {0},
    // S = 1 (exact 1..16, wide 20,24,28,32,40,48,56,64)
    {0, 16000, 19400, 22500, 25600, 28500, 31300, 35800, 36200, 38800, 41200, 43400, 45600, 47800, 50000, 52200, 54400,
     61000, 67000, 72000, 76000, 82000, 90500, 99500, 108500},
    // S = 2
    {0, 16200, 19500, 22400, 25900, 28700, 31300, 35500, 37400, 38900, 40200, 42400, 44400, 46600, 48800, 51000, 52800,
     61300, 67300, 72200, 76200, 82200, 90700, 99700, 108700},
    // S = 3
    {0, 16300, 19600, 22600, 25500, 28500, 31100, 35400, 38000, 40000, 41000, 43000, 45100, 47100, 49400, 52000, 53000,
     61600, 67600, 72500, 76500, 82500, 91000, 100000, 109000},
    // S = 4
    {0, 16400, 19700, 22700, 25000, 28300, 30900, 35400, 38600, 41000, 41800, 43700, 45900, 47700, 50000, 52900, 53200,
     62000, 68000, 72800, 76800, 82800, 91300, 100300, 109300},
    // S = 5
    {0, 16600, 19900, 22900, 25200, 28500, 31100, 35600, 38800, 41200, 42000, 43900, 46100, 47900, 50200, 53100, 53400,
     62300, 68300, 73100, 77100, 83100, 91600, 100600, 109600},
    // S = 6 (DRAFT1=6 single-pass wide drafter starts here)
    {0, 16800, 20100, 23100, 25400, 28700, 31300, 35800, 38800, 41000, 41800, 44000, 46400, 48400, 50200, 53300, 53500,
     62500, 68500, 73300, 77300, 83300, 91800, 100800, 109800},
    // S = 7
    {0, 17000, 20300, 23300, 25600, 28900, 31500, 36000, 38700, 40800, 41700, 44200, 46900, 49000, 50100, 53500, 53600,
     62800, 68800, 73600, 77600, 83600, 92100, 101100, 110100},
    // S = 8 (live Exact7: R=16: 53.8ms, Rb=32: 77.8ms, Rb=40: 83.9ms; Rb=20,24,28 fit via V4 curve + Exact7 delta)
    {0, 17200, 20500, 23500, 26000, 28600, 33200, 35600, 38500, 40500, 41500, 44500, 47400, 49000, 50000, 53700, 53800,
     63000, 69000, 73800, 77800, 83900, 92500, 102000, 111500},
    // S = 9
    {0, 17600, 20900, 23900, 26400, 29000, 33600, 36000, 38900, 40900, 41900, 44900, 47800, 49400, 50400, 54100, 54200,
     63400, 69400, 74200, 78200, 84300, 92900, 102400, 111900},
    // S = 10
    {0, 18000, 21300, 24300, 26800, 29400, 34000, 36400, 39300, 41300, 42300, 45300, 48200, 49800, 50800, 54500, 54600,
     63800, 69800, 74600, 78600, 84700, 93300, 102800, 112300},
    // S = 11
    {0, 18400, 21700, 24700, 27200, 29800, 34400, 36800, 39700, 41700, 42700, 45700, 48600, 50200, 51200, 54900, 55000,
     64200, 70200, 75000, 79000, 85100, 93700, 103200, 112700},
    // S = 12
    {0, 18800, 22100, 25100, 27600, 30200, 34800, 37200, 40100, 42100, 43100, 46100, 49000, 50600, 51600, 55300, 55400,
     64600, 70600, 75400, 79400, 85500, 94100, 103600, 113100},
    // S = 13
    {0, 19200, 22500, 25500, 28000, 30600, 35200, 37600, 40500, 42500, 43500, 46500, 49400, 51000, 52000, 55700, 55800,
     65000, 71000, 75800, 79800, 85900, 94500, 104000, 113500},
    // S = 14
    {0, 19600, 22900, 25900, 28400, 31000, 35600, 38000, 40900, 42900, 43900, 46900, 49800, 51400, 52400, 56100, 56200,
     65400, 71400, 76200, 80200, 86300, 94900, 104400, 113900},
    // S = 15
    {0, 20000, 23300, 26300, 28800, 31400, 36000, 38400, 41300, 43300, 44300, 47300, 50200, 51800, 52800, 56500, 56600,
     65800, 71800, 76600, 80600, 86700, 95300, 104800, 114300},
    // S = 16
    {0, 20400, 23700, 26700, 29200, 31800, 36400, 38800, 41700, 43700, 44700, 47700, 50600, 52200, 53200, 56900, 57000,
     66200, 72200, 77000, 81000, 87100, 95700, 105200, 114700},
};

inline uint32_t batch_cost_us(int S, int b) {
  if (S < 1 || b < 1 || b >= kBatchCostBuckets) return 0;
  const int s_clamped = S <= 16 ? S : 16;
  const uint32_t s_extra = S > 16 ? (uint32_t)(S - 16) * 400u : 0u;
  if (b <= 24) return kBatchCostUsV7Base[s_clamped][b] + s_extra;
  // Buckets 25..46: Rb = wide_bucket_rows(b - 1 - kDecodeRows) in {80, 96, ..., 640}
  const int rb = ops::wide_bucket_rows(b - 1 - kDecodeRows);
  const uint32_t base64 = kBatchCostUsV7Base[s_clamped][24] + s_extra;
  // ~1.15 ms/row from 64..192, ~1.05 ms/row above 192
  if (rb <= 192) return base64 + (uint32_t)(rb - 64) * 1150u;
  return base64 + (uint32_t)(192 - 64) * 1150u + (uint32_t)(rb - 192) * 1050u;
}

inline void fill_batch_cost_us(int S, uint32_t out[kBatchCostBuckets]) {
  out[0] = 0;
  for (int b = 1; b < kBatchCostBuckets; ++b) out[b] = batch_cost_us(S, b);
}

inline uint32_t batch_tail_us(int S, int b) {
  const uint32_t base = batch_cost_us(S, b);
  if (!base) return 0;
  return b <= kDecodeRows ? (base * 106u) / 100u : (base * 108u) / 100u;
}

// Per-S ITL latency cap in microseconds (DSGB10_BATCH_MAX_STEP_US: "0" [default, uncapped for max throughput],
// "auto" [ITL tail caps], or explicit microseconds).
inline uint32_t batch_max_step_us(int S) {
  static const int mode = [] {
    const char* v = std::getenv("DSGB10_BATCH_MAX_STEP_US");
    if (!v || !*v) return 0;  // default 0: uncapped so C8 prose (Rb=20..32) and PR26 d8 (Rb=40..48) run at full tok/s
    if (std::strcmp(v, "auto") == 0) return -1;
    return std::atoi(v);
  }();
  if (mode >= 0) return (uint32_t)mode;
  if (S <= 5) return 0;
  if (S <= 8) return 85000u;   // Exact7 S=8 allows up to Rb=32 (77.8ms * 1.08 = 84.0ms)
  if (S <= 12) return 96000u;  // allows up to Rb=40
  return 108000u;
}

inline uint64_t batch_allowed_mask(int S, int rows_cap, uint32_t max_step_us) {
  if (S < 1 || S > ops::kMaxSess) return 0;
  uint64_t mask = 0;
  const int lim = rows_cap < kMaxRows ? rows_cap : kMaxRows;
  for (int R = S; R <= lim; ++R) {
    const int b = ops::spec_body(R) + 1;
    if (b >= 1 && b < kBatchCostBuckets && batch_cost_us(S, b) > 0) {
      if (max_step_us == 0 || batch_tail_us(S, b) <= max_step_us) mask |= (1ULL << b);
    }
  }
  const int b0 = ops::spec_body(S) + 1;
  if (b0 >= 1 && b0 < kBatchCostBuckets) mask |= (1ULL << b0);
  return mask;
}

}  // namespace model
