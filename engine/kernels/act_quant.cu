// act_quant: bf16 -> e4m3 per 32 elements with a power-of-two (ue8m0) scale, as the reference.
// Wave 13: vectorized uint4 (8x bf16) load, 4 lanes per 32-block, hardware cvt.rn.satfinite.e4m3x2.f32, uint2 store.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/dsk_w36.h"

namespace dsk {

__global__ void k_act_quant(const __nv_bfloat16* __restrict__ x, int n8, uint8_t* __restrict__ q,
                            uint8_t* __restrict__ s) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;  // n is a multiple of 32 -> n8 is a multiple of 4 (full 4-lane sub-warps)
  const uint4 u = reinterpret_cast<const uint4*>(x)[i];
  const float v0 = bf16_lo(u.x), v1 = bf16_hi(u.x);
  const float v2 = bf16_lo(u.y), v3 = bf16_hi(u.y);
  const float v4 = bf16_lo(u.z), v5 = bf16_hi(u.z);
  const float v6 = bf16_lo(u.w), v7 = bf16_hi(u.w);
  float m = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                  fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  const uint32_t e = act_scale_byte(m);
  const float inv = __uint_as_float((254u - e) << 23);
  reinterpret_cast<uint2*>(q)[i] = make_uint2(e4m3x4_hw(v0, v1, v2, v3, inv), e4m3x4_hw(v4, v5, v6, v7, inv));
  if ((threadIdx.x & 3) == 0) s[i >> 2] = (uint8_t)e;
}

void act_quant(const __nv_bfloat16* x, int M, int K, uint8_t* q, uint8_t* s, cudaStream_t st) {
  const int n8 = (M * K) >> 3;
  k_act_quant<<<(n8 + 255) / 256, 256, 0, st>>>(x, n8, q, s);
  CUDA_CHECK(cudaGetLastError());
}


// WAVE36A_RMSNORM_1280_FP8_P: 0-ULP fused RMSNorm(1280) + MXFP8 act_quant in SMEM (4 warps/CTA).
// Matches attn::q_norm_kernel's exact strided lane layout (lane + 32*j, j=0..39), __fadd_rn/__fmul_rn
// accumulation, warp_sum (__shfl_xor_sync 16,8,4,2,1), rsqrtf, BF16 rounding, and k_act_quant's
// 4-lane sub-warp MXFP8 quantization bit-for-bit.
__global__ void __launch_bounds__(128) k_rmsnorm_1280_fp8_p(const __nv_bfloat16* __restrict__ x,
                                                            const __nv_bfloat16* __restrict__ w, int M, float eps,
                                                            uint8_t* __restrict__ q, uint8_t* __restrict__ s) {
  __shared__ __align__(16) uint16_t sm[4][1280];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  pdl_launch_dependents();
  pdl_wait();
  if (row >= M) return;

  constexpr int kD = 1280;
  constexpr int kJ = kD / 32;  // 40
  const uint16_t* __restrict__ x16 = reinterpret_cast<const uint16_t*>(x) + (size_t)row * kD;
  const uint16_t* __restrict__ w16 = reinterpret_cast<const uint16_t*>(w);
  float v[kJ];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < kJ; ++j) {
    const float vj = __uint_as_float((uint32_t)x16[lane + 32 * j] << 16);
    v[j] = vj;
    ss = __fadd_rn(ss, __fmul_rn(vj, vj));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.0f / (float)kD), eps));

  uint16_t* sm_row = sm[warp];
#pragma unroll
  for (int j = 0; j < kJ; ++j) {
    const float wf = __uint_as_float((uint32_t)__ldg(w16 + lane + 32 * j) << 16);
    const float y = __fmul_rn(wf, __fmul_rn(v[j], r));
    sm_row[lane + 32 * j] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
  }
  __syncwarp();

  const uint4* sm4 = reinterpret_cast<const uint4*>(sm_row);
  uint2* q_row = reinterpret_cast<uint2*>(q + (size_t)row * kD);
  uint8_t* s_row = s + (size_t)row * (kD / 32);
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const int idx8 = b * 32 + lane;
    const uint4 u = sm4[idx8];
    const float v0 = bf16_lo(u.x), v1 = bf16_hi(u.x);
    const float v2 = bf16_lo(u.y), v3 = bf16_hi(u.y);
    const float v4 = bf16_lo(u.z), v5 = bf16_hi(u.z);
    const float v6 = bf16_lo(u.w), v7 = bf16_hi(u.w);
    float m = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                    fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const uint32_t e = act_scale_byte(m);
    const float inv = __uint_as_float((254u - e) << 23);
    q_row[idx8] = make_uint2(e4m3x4_hw(v0, v1, v2, v3, inv), e4m3x4_hw(v4, v5, v6, v7, inv));
    if ((lane & 3) == 0) s_row[idx8 >> 2] = (uint8_t)e;
  }
}

void rmsnorm_1280_fp8_p(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, float eps, uint8_t* q, uint8_t* s,
                        cudaStream_t st) {
  if (M <= 0) return;
  launch_pdl(k_rmsnorm_1280_fp8_p, dim3((unsigned)((M + 3) / 4)), dim3(128), 0, st, true, x, w, M, eps, q, s);
}

}  // namespace dsk
