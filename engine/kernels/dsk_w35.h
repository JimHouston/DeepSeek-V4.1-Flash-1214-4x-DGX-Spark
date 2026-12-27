#pragma once
// WAVE35B_DSK_W35_H: Wave 35B C=8 0-ULP MoE declarations (isolated header so dsk.h stays untouched for fast builds)
#include "kernels/dsk.h"

namespace dsk {
// Runtime flag accessors/overrides for Wave 35B (lazily initialized from env vars:
//   DSGB10_MOE_DOWN_R2=0|1, DSGB10_MOE_WEIGHT_EF=0|1, DSGB10_MOE_FAST_M8=0|1|2|3).
// Test harnesses can call w35_set_flags() to A/B every flag combination in a single process.
void w35_set_flags(int down_r2, int weight_ef, int fast_m8);
void w35_reset_flags_from_env();
bool w35_down_r2();
bool w35_weight_ef();
int w35_fast_m8();
}  // namespace dsk
