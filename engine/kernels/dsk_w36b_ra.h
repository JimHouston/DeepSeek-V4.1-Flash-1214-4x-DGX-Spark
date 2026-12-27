#pragma once
// WAVE36B_DSK_W36B_RA_H: Wave 36B C=8 Rocket #1 — Strip-Aware RedAsync Up->Down Overlap (R=9..64, 0-ULP).
// Isolated header so kernels/dsk.h stays untouched for fast incremental builds.
#include "kernels/dsk.h"

namespace dsk {

// Runtime flag accessors/overrides for Wave 36B Strip RedAsync (lazily initialized from env vars:
//   DSGB10_MOE_REDASYNC_STRIP=0|1 (default 0 for clean A/B),
//   DSGB10_MOE_REDASYNC_UPGRID=<int> (0 = auto: SM count = 48 CTAs on GB10 for 1+1 co-residency)).
// Test harnesses can call w36b_set_redasync_strip() to A/B 0 vs 1 in a single process.
void w36b_set_redasync_strip(int mode, int up_grid = -1);
void w36b_reset_redasync_strip_from_env();
bool w36b_redasync_strip();
int w36b_redasync_upgrid();

// Eligibility checks for Strip-Aware RedAsync Up->Down overlap.
bool moe_rows_redasync_eligible(int M, const MoeWeights& w, int gq = 0);
bool moe_routed_redasync_eligible(int M, const MoeWeights& w, const MoeCfg& cfg);

// R=17..64 (also supports R=1..64 in standalone tests):
// Launches Up (k_moe_up_rg_2cta / k_moe_up_rg) on st_up and concurrently launches Strip-0 Down
// (k_moe_down_rg_compact32_ra_2cta for M<=32 or k_moe_down_rg_compact64_ra_2cta for M<=64) on st_dn.
// Precondition: st_dn must already wait on an event recorded on st_up AFTER router_topk wrote idx/wts.
// Postcondition: Up finishes on st_up (ready for Strip-1 Down on st_up); Strip-0 Down finishes on st_dn
// (ready for Strip-0 AR on sa; caller MUST join st_dn back to st_up before graph exit / next layer).
void moe_rows_strip_redasync(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts,
                             const MoeWeights& w, void* ws, float* y, cudaStream_t st_up, cudaStream_t st_dn,
                             int gq = 0, bool top3 = false, int col0 = 0, int cols = 3072);

// R=9..16:
// Runs k_moe_route_r16 on st_up -> records ev_route on st_up -> st_dn waits on ev_route ->
// launches Up (k_moe_up_r16_2cta) on st_up and concurrently launches Strip-0 Down
// (k_moe_down_r16_strip_ra_2cta) on st_dn.
// Caller launches Strip-0 AR on sa waiting on st_dn, Strip-1 Down on st_up, Strip-1 AR on sa waiting on st_up,
// and MUST join st_dn back to st_up before graph exit / next layer.
void moe_routed_strip_redasync(const uint8_t* xq, const uint8_t* xs, int M, const float* logits, const float* bias,
                               int E, float route_scale, const MoeWeights& w, void* ws, float* y, MoeCfg cfg,
                               cudaStream_t st_up, cudaStream_t st_dn, cudaEvent_t ev_route,
                               int col0, int cols,
                               int* idx_out = nullptr, float* wts_out = nullptr,
                               const int* oea_sess = nullptr, const int* oea_rows = nullptr, int oea_row0 = 0,
                               const int32_t* dsml_tokens = nullptr, const int32_t* dsml_pos_in = nullptr,
                               const int32_t* dsml_slot_in = nullptr, const int32_t* dsml_sess_in = nullptr,
                               const int32_t* dsml_state = nullptr, int dsml_max_units = 0);

// Standalone R=9..16 helper when idx/wts are already computed (e.g. unit tests & synthetic benchmarks).
void moe_strip_redasync(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts,
                        const MoeWeights& w, void* ws, float* y, MoeCfg cfg,
                        cudaStream_t st_up, cudaStream_t st_dn, int col0 = 0, int cols = 3072);

}  // namespace dsk
