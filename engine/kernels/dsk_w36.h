#pragma once
// WAVE36A_DSK_W36_H: Wave 36A Prefill Micro-Wins declarations (isolated header; kernels/dsk.h untouched)
#include "kernels/dsk.h"

namespace dsk {

// Fused 0-ULP RMSNorm(kQLora=1280) + MXFP8 act_quant (4 warps/CTA in SMEM, bit-identical to
// attn::q_norm followed by dsk::act_quant).
void rmsnorm_1280_fp8_p(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, float eps, uint8_t* q, uint8_t* s,
                        cudaStream_t st);

}  // namespace dsk
