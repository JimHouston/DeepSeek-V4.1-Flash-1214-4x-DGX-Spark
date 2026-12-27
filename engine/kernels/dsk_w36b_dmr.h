#pragma once
// WAVE36B_DSK_W36B_DMR_H: Wave 36B Prefill Rocket #2 — Fused Direct-MR TX inside
// k_moe_down_reg_chunk_fp4 (isolated header; kernels/dsk.h untouched).
#include "kernels/dsk.h"

namespace dsk {

// Fused register-stationary 1.0x MXFP4 W2 Down -> Direct-MR TX (comm::send_buf) + concurrent
// slim k_rs_finish_dmr_strips (post-RX retired TX zero-clear). Strictly 0-ULP vs
// moe_prefill_down_at(PF_DOWN_REG) + moe_strip_rs when !add_ws_shout && bf16_strip == bf16_wire.
//
// Returns false with zero side effects if any precondition fails (e.g. max strip_bytes > ch.cap),
// allowing the caller to cleanly fall back to ymoe_strip + moe_strip_rs.
// reg_mode: 0 = read DSGB10_PF_DOWN_REG (default 1: CHUNK=512); 1 = CHUNK=512; 2 = CHUNK=256; 3 = s1.
bool moe_down_reg_dmr_fp4(const comm::DevChannel& ch, void* ws, int M, int E, int rq, const MoeWeights& w,
                          const __nv_bfloat16* sh_sub, __nv_bfloat16* out, size_t ld_out, bool bf16_wire,
                          int n_strips, const int* scols, cudaStream_t st, cudaStream_t cs, int ab_qh = 0,
                          int reg_mode = 0);

}  // namespace dsk
