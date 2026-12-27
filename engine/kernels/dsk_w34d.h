#pragma once
// WAVE34D_DSK_DECLS: Wave 34D declarations (isolated header to avoid recompiling untouched prefill/dspark TUs)
#include "kernels/dsk.h"
namespace dsk {
void gemm_fp6w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W6, const uint8_t* S6, int N, int K, float* yf,
                     cudaStream_t st);
void l2pf_range(const void* ptr, size_t bytes, int layer, float us, const unsigned long long* arrived,
                const unsigned long long* finished, L2pfState* state, cudaStream_t s);
}  // namespace dsk
