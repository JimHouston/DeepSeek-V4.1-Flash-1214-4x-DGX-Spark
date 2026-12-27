#pragma once
// WAVE38_1_PF_DOWN_256: 256-col CTA (16 warps = 512 threads, 1 CTA/SM, <=38 KB static SMEM,
// 0 STACK/LOCAL spills, strictly 0-ULP) register-stationary 1.0x W2 Down kernels.
// Shares ONE double-buffered sA/sS/sTok across all 16 warps (256 output cols/CTA) to cut
// hq + hs DRAM/L2 reads 2x on large prefill chunks. Supports both standard moe_prefill_down_at
// (DSGB10_PF_DOWN_256=1) and Wave 36B fused Direct-MR moe_down_reg_dmr_fp4.
// Handles strips with cols % 256 == 128 (e.g. 384, 640) via clean warp-uniform full256 mask.

// Included inside namespace dsk in kernels/prefill.cu right before moe_down_reg_dmr_fp4().

template <int TR, int CHUNK, bool H, bool CS, bool kBf16Strip, bool Compact = false>
__global__ void __launch_bounds__(512, 1) k_moe_down_reg_256_fp4(
    MoePArgs a, void* __restrict__ y_strip_v, int strip_cols, int ab_qh) {
  static_assert(TR == 32 && (CHUNK == 0 || (CHUNK % 64 == 0)), "TR=32, CHUNK=0 (s1) or multiple of 64");
  constexpr int MT = 2;
  constexpr int LDA = kDownAtFp4Ld;  // 304 B
  constexpr int LDS = 20;            // >= kKB2P (18), 4B aligned
  constexpr int LDO_BF16 = 256 + 8;  // 264 bf16 (528 B; bank-conflict-free)
  constexpr int LDO_F32 = 256 + 8;   // 264 float (1056 B; bank-conflict-free for float2)
  static_assert(TR * LDO_BF16 / 2 == 16 * LDO_F32, "sO size match (16896 B)");

  pdl_launch_dependents();
  pdl_wait();

  int e = 0, base = 0, n_my = 0;
  uint64_t pol_w = 0;
  if constexpr (CHUNK == 0) {
    e = blockIdx.y;
    n_my = a.cnt[e];
    if (n_my <= 0) return;
    base = a.off[e];
    pol_w = l2_policy(1);
  } else {
    const int tile = blockIdx.y;
    if (tile >= *a.ntiles) return;
    const int4 te = a.tiles[tile];
    e = te.x;
    base = te.y;
    const int off_e = a.off[e];
    const int rel = base - off_e;
    if ((rel & (CHUNK - 1)) != 0) return;
    const int rem_e = te.w - rel;
    n_my = rem_e < CHUNK ? rem_e : CHUNK;
    if (n_my <= 0) return;
    pol_w = l2_policy(te.w <= CHUNK ? 1 : 0);
  }

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c_base = blockIdx.x * 256;
  const bool full256 = (c_base + 256 <= strip_cols);
  const bool warp_active = (warp < 8) || full256;

  // Total static SMEM: 19456 (sA) + 1280 (sS) + 256 (sTok) + 16896 (sO) = 37888 B (~37.0 KB).
  __shared__ __align__(16) uint8_t sA[2][TR * LDA];
  __shared__ __align__(16) uint8_t sS[2][TR * LDS];
  __shared__ int sTok[2][TR];
  __shared__ __align__(16) uint32_t sO[TR * LDO_BF16 / 2];

  const uint64_t pol_h = l2_policy((a.l2 & 8) ? 1 : (a.l2 & 4 ? 2 : 0));

  auto prefetch_tile = [&](int stg, int r_off) {
    const int rem = n_my - r_off;
    const int n = rem < TR ? rem : TR;
    if (tid < n) {
      int tk = a.perm_tok[base + r_off + tid];
      if (ab_qh > 0) {
        const int mh = 4 * ab_qh, hid = tk >= mh ? 1 : 0, loc = tk - hid * mh, rid = loc / ab_qh;
        tk = rid * (ab_qh << 1) + hid * ab_qh + (loc - rid * ab_qh);
      }
      sTok[stg][tid] = tk;
    }
    const uint32_t sA_base = smem_addr(sA[stg]);
#pragma unroll
    for (int i = tid; i < TR * kKB2P; i += 512) {
      const int r = i / kKB2P, blk = i % kKB2P;
      const bool ok = r < n;
      cp_async16<H>(sA_base + r * LDA + 16 * blk,
                    a.hq + (size_t)(base + r_off + (ok ? r : 0)) * kInterP4 + 16 * blk, ok, pol_h);
      sS[stg][r * LDS + blk] = ok ? a.hs[(size_t)(base + r_off + r) * kKB2P + blk] : 127;
    }
    dsk::cp_async_commit();
  };

  prefetch_tile(0, 0);

  constexpr bool kCmp2 = CS && Compact;
  uint4 w[kP2P];
  uint32_t sw[kP2P];
  if (warp_active) {
    const int t16 = a.cb0 * 8 + blockIdx.x * 16 + warp;
    const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)t16 * kP2P * 32 + lane) * 16;
    const uint8_t* s0 = kCmp2 ? (a.w.s2 + g * 4) : (a.w.s2 + (size_t)e * kS2P + ((size_t)t16 * kP2P * 8 + g) * 4);
    const uint32_t* c0 = CS ? (a.w.c2.code + ((size_t)e * kT2P + t16) * kB2P) : nullptr;
    const uint32_t fl = CS ? __ldg(c0 + kP2P) : 0u;
#pragma unroll
    for (int p = 0; p < kP2P; ++p) {
      w[p] = ldg128<true>(w0 + (size_t)p * 512, pol_w);
      uint32_t sr;
      if constexpr (CS) {
        sr = ldg32_cs_scale_t<true, kCmp2>(fl, 1u << p, kCmp2 ? nullptr : (s0 + (size_t)p * 32), c0 + p, s0, pol_w);
        if (!((fl >> p) & 1u)) sr = ((sr >> g) & 0x01010101u) + a.w.c2.base4;
      } else {
        sr = ldg32<true>(s0 + (size_t)p * 32, pol_w);
      }
      sw[p] = sr;
    }
  }

  int stg = 0;
  for (int r_off = 0; r_off < n_my; r_off += TR) {
    const int n_cur = min(TR, n_my - r_off);
    const int mt_cur = (n_cur + 15) >> 4;
    const bool has_next = (r_off + TR < n_my);
    if (has_next) {
      prefetch_tile(stg ^ 1, r_off + TR);
      dsk::cp_async_wait<1>();
    } else {
      dsk::cp_async_wait<0>();
    }
    __syncthreads();

    float acc[MT][2][4];
    if (warp_active) {
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        acc[mi][0][0] = acc[mi][0][1] = acc[mi][0][2] = acc[mi][0][3] = 0.f;
        acc[mi][1][0] = acc[mi][1][1] = acc[mi][1][2] = acc[mi][1][3] = 0.f;
      }

      const uint8_t* __restrict__ curA = sA[stg];
      const uint8_t* __restrict__ curS = sS[stg];
#pragma unroll
      for (int p = 0; p < kP2P; ++p) {
        const int b0 = 2 * p, b1 = 2 * p + 1;
        const uint32_t sw_lo = sw[p] & 0xFFFFu, sw_hi = sw[p] >> 16;
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt_cur) break;
          const int r0 = mi * 16 + g, r1 = r0 + 8;
          const uint32_t af0 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b0 + 4 * t);
          const uint32_t af1 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b0 + 4 * t);
          const uint32_t af2 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b1 + 4 * t);
          const uint32_t af3 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b1 + 4 * t);
          const int ar = r0 + 8 * (lane & 1);
          const uint32_t sfa = *reinterpret_cast<const uint16_t*>(curS + ar * LDS + b0);
          mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w[p].x, w[p].y, sfa, sw_lo);
          mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w[p].z, w[p].w, sfa, sw_hi);
        }
      }
    }

    if constexpr (kBf16Strip) {
      __nv_bfloat16* sOb = reinterpret_cast<__nv_bfloat16*>(sO);
      if (warp_active) {
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt_cur) break;
          const int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int c = 16 * warp + 8 * j + 2 * t;
            *reinterpret_cast<uint32_t*>(&sOb[r0 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
            *reinterpret_cast<uint32_t*>(&sOb[r1 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < n_cur; r += 16) {
        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_strip_v) + (size_t)sTok[stg][r] * strip_cols + c_base;
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(&sOb[r * LDO_BF16]);
        red_add_bf16x2_raw(dst + 2 * lane, src32[lane]);
        red_add_bf16x2_raw(dst + 64 + 2 * lane, src32[32 + lane]);
        if (full256) {
          red_add_bf16x2_raw(dst + 128 + 2 * lane, src32[64 + lane]);
          red_add_bf16x2_raw(dst + 192 + 2 * lane, src32[96 + lane]);
        }
      }
      if (has_next) __syncthreads();
    } else {
      float* sOf = reinterpret_cast<float*>(sO);
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
        if (mi >= mt_cur) break;
        if (mi > 0) __syncthreads();
        if (warp_active) {
          const int r0 = g, r1 = g + 8;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int c = 16 * warp + 8 * j + 2 * t;
            *reinterpret_cast<float2*>(&sOf[r0 * LDO_F32 + c]) = make_float2(acc[mi][j][0], acc[mi][j][1]);
            *reinterpret_cast<float2*>(&sOf[r1 * LDO_F32 + c]) = make_float2(acc[mi][j][2], acc[mi][j][3]);
          }
        }
        __syncthreads();
        const int n_h = min(16, n_cur - mi * 16);
        if (warp < n_h) {
          float* dst = static_cast<float*>(y_strip_v) + (size_t)sTok[stg][mi * 16 + warp] * strip_cols + c_base;
          const float2* src2 = reinterpret_cast<const float2*>(&sOf[warp * LDO_F32]);
          const float2 v0 = src2[lane], v1 = src2[32 + lane];
          red_add_f32x2(dst + 2 * lane, v0.x, v0.y);
          red_add_f32x2(dst + 64 + 2 * lane, v1.x, v1.y);
          if (full256) {
            const float2 v2 = src2[64 + lane], v3 = src2[96 + lane];
            red_add_f32x2(dst + 128 + 2 * lane, v2.x, v2.y);
            red_add_f32x2(dst + 192 + 2 * lane, v3.x, v3.y);
          }
        }
      }
      if (has_next) __syncthreads();
    }
    stg ^= 1;
  }
}

template <int TR, int CHUNK, bool H, bool CS, bool kBf16Strip, bool Compact = false>
__global__ void __launch_bounds__(512, 1) k_moe_down_reg_256_dmr_fp4(MoePArgs a, W36bDmrPost dmr) {
  static_assert(TR == 32 && (CHUNK == 0 || (CHUNK % 64 == 0)), "TR=32, CHUNK=0 (s1) or multiple of 64");
  constexpr int MT = 2;
  constexpr int LDA = kDownAtFp4Ld;  // 304 B
  constexpr int LDS = 20;            // >= kKB2P (18), 4B aligned
  constexpr int LDO_BF16 = 256 + 8;  // 264 bf16 (528 B; bank-conflict-free)
  constexpr int LDO_F32 = 256 + 8;   // 264 float (1056 B; bank-conflict-free for float2)
  static_assert(TR * LDO_BF16 / 2 == 16 * LDO_F32, "sO size match (16896 B)");

  __shared__ __align__(16) uint8_t sA[2][TR * LDA];
  __shared__ __align__(16) uint8_t sS[2][TR * LDS];
  __shared__ int sTok[2][TR];
  __shared__ __align__(16) uint32_t sO[TR * LDO_BF16 / 2];

  bool do_work = false;
  int e = 0, base = 0, n_my = 0;
  int te_w = 0;
  if constexpr (CHUNK == 0) {
    e = blockIdx.y;
    n_my = a.cnt[e];
    if (n_my > 0) {
      base = a.off[e];
      do_work = true;
    }
  } else {
    const int tile = blockIdx.y;
    if (tile < *a.ntiles) {
      const int4 te = a.tiles[tile];
      e = te.x;
      base = te.y;
      te_w = te.w;
      const int off_e = a.off[e];
      const int rel = base - off_e;
      if ((rel & (CHUNK - 1)) == 0) {
        const int rem_e = te_w - rel;
        n_my = rem_e < CHUNK ? rem_e : CHUNK;
        if (n_my > 0) do_work = true;
      }
    }
  }

  if (do_work) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int c_base = blockIdx.x * 256;
    const int strip_cols = dmr.strip_cols;
    const int ab_qh = dmr.ab_qh;
    const bool full256 = (c_base + 256 <= strip_cols);
    const bool warp_active = (warp < 8) || full256;
    const uint64_t s_work = comm::next_seq(dmr.ch) + (uint64_t)dmr.strip_idx;
    void* __restrict__ y_strip_v = comm::send_buf(dmr.ch, s_work);

    const uint64_t pol_w = l2_policy((CHUNK == 0 || te_w <= CHUNK) ? 1 : 0);
    const uint64_t pol_h = l2_policy((a.l2 & 8) ? 1 : (a.l2 & 4 ? 2 : 0));

    auto prefetch_tile = [&](int stg, int r_off) {
      const int rem = n_my - r_off;
      const int n = rem < TR ? rem : TR;
      if (tid < n) {
        int tk = a.perm_tok[base + r_off + tid];
        if (ab_qh > 0) {
          const int mh = 4 * ab_qh, hid = tk >= mh ? 1 : 0, loc = tk - hid * mh, rid = loc / ab_qh;
          tk = rid * (ab_qh << 1) + hid * ab_qh + (loc - rid * ab_qh);
        }
        sTok[stg][tid] = tk;
      }
      const uint32_t sA_base = smem_addr(sA[stg]);
#pragma unroll
      for (int i = tid; i < TR * kKB2P; i += 512) {
        const int r = i / kKB2P, blk = i % kKB2P;
        const bool ok = r < n;
        cp_async16<H>(sA_base + r * LDA + 16 * blk,
                      a.hq + (size_t)(base + r_off + (ok ? r : 0)) * kInterP4 + 16 * blk, ok, pol_h);
        sS[stg][r * LDS + blk] = ok ? a.hs[(size_t)(base + r_off + r) * kKB2P + blk] : 127;
      }
      dsk::cp_async_commit();
    };

    prefetch_tile(0, 0);

    constexpr bool kCmp2 = CS && Compact;
    uint4 w[kP2P];
    uint32_t sw[kP2P];
    if (warp_active) {
      const int t16 = a.cb0 * 8 + blockIdx.x * 16 + warp;
      const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)t16 * kP2P * 32 + lane) * 16;
      const uint8_t* s0 = kCmp2 ? (a.w.s2 + g * 4) : (a.w.s2 + (size_t)e * kS2P + ((size_t)t16 * kP2P * 8 + g) * 4);
      const uint32_t* c0 = CS ? (a.w.c2.code + ((size_t)e * kT2P + t16) * kB2P) : nullptr;
      const uint32_t fl = CS ? __ldg(c0 + kP2P) : 0u;
#pragma unroll
      for (int p = 0; p < kP2P; ++p) {
        w[p] = ldg128<true>(w0 + (size_t)p * 512, pol_w);
        uint32_t sr;
        if constexpr (CS) {
          sr = ldg32_cs_scale_t<true, kCmp2>(fl, 1u << p, kCmp2 ? nullptr : (s0 + (size_t)p * 32), c0 + p, s0, pol_w);
          if (!((fl >> p) & 1u)) sr = ((sr >> g) & 0x01010101u) + a.w.c2.base4;
        } else {
          sr = ldg32<true>(s0 + (size_t)p * 32, pol_w);
        }
        sw[p] = sr;
      }
    }

    int stg = 0;
    for (int r_off = 0; r_off < n_my; r_off += TR) {
      const int n_cur = min(TR, n_my - r_off);
      const int mt_cur = (n_cur + 15) >> 4;
      const bool has_next = (r_off + TR < n_my);
      if (has_next) {
        prefetch_tile(stg ^ 1, r_off + TR);
        dsk::cp_async_wait<1>();
      } else {
        dsk::cp_async_wait<0>();
      }
      __syncthreads();

      float acc[MT][2][4];
      if (warp_active) {
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          acc[mi][0][0] = acc[mi][0][1] = acc[mi][0][2] = acc[mi][0][3] = 0.f;
          acc[mi][1][0] = acc[mi][1][1] = acc[mi][1][2] = acc[mi][1][3] = 0.f;
        }

        const uint8_t* __restrict__ curA = sA[stg];
        const uint8_t* __restrict__ curS = sS[stg];
#pragma unroll
        for (int p = 0; p < kP2P; ++p) {
          const int b0 = 2 * p, b1 = 2 * p + 1;
          const uint32_t sw_lo = sw[p] & 0xFFFFu, sw_hi = sw[p] >> 16;
#pragma unroll
          for (int mi = 0; mi < MT; ++mi) {
            if (mi >= mt_cur) break;
            const int r0 = mi * 16 + g, r1 = r0 + 8;
            const uint32_t af0 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b0 + 4 * t);
            const uint32_t af1 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b0 + 4 * t);
            const uint32_t af2 = *reinterpret_cast<const uint32_t*>(curA + r0 * LDA + 16 * b1 + 4 * t);
            const uint32_t af3 = *reinterpret_cast<const uint32_t*>(curA + r1 * LDA + 16 * b1 + 4 * t);
            const int ar = r0 + 8 * (lane & 1);
            const uint32_t sfa = *reinterpret_cast<const uint16_t*>(curS + ar * LDS + b0);
            mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w[p].x, w[p].y, sfa, sw_lo);
            mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w[p].z, w[p].w, sfa, sw_hi);
          }
        }
      }

      if constexpr (kBf16Strip) {
        __nv_bfloat16* sOb = reinterpret_cast<__nv_bfloat16*>(sO);
        if (warp_active) {
#pragma unroll
          for (int mi = 0; mi < MT; ++mi) {
            if (mi >= mt_cur) break;
            const int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int c = 16 * warp + 8 * j + 2 * t;
              *reinterpret_cast<uint32_t*>(&sOb[r0 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
              *reinterpret_cast<uint32_t*>(&sOb[r1 * LDO_BF16 + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
            }
          }
        }
        __syncthreads();
        for (int r = warp; r < n_cur; r += 16) {
          __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_strip_v) + (size_t)sTok[stg][r] * strip_cols + c_base;
          const uint32_t* src32 = reinterpret_cast<const uint32_t*>(&sOb[r * LDO_BF16]);
          red_add_bf16x2_raw(dst + 2 * lane, src32[lane]);
          red_add_bf16x2_raw(dst + 64 + 2 * lane, src32[32 + lane]);
          if (full256) {
            red_add_bf16x2_raw(dst + 128 + 2 * lane, src32[64 + lane]);
            red_add_bf16x2_raw(dst + 192 + 2 * lane, src32[96 + lane]);
          }
        }
        if (has_next) __syncthreads();
      } else {
        float* sOf = reinterpret_cast<float*>(sO);
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt_cur) break;
          if (mi > 0) __syncthreads();
          if (warp_active) {
            const int r0 = g, r1 = g + 8;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int c = 16 * warp + 8 * j + 2 * t;
              *reinterpret_cast<float2*>(&sOf[r0 * LDO_F32 + c]) = make_float2(acc[mi][j][0], acc[mi][j][1]);
              *reinterpret_cast<float2*>(&sOf[r1 * LDO_F32 + c]) = make_float2(acc[mi][j][2], acc[mi][j][3]);
            }
          }
          __syncthreads();
          const int n_h = min(16, n_cur - mi * 16);
          if (warp < n_h) {
            float* dst = static_cast<float*>(y_strip_v) + (size_t)sTok[stg][mi * 16 + warp] * strip_cols + c_base;
            const float2* src2 = reinterpret_cast<const float2*>(&sOf[warp * LDO_F32]);
            const float2 v0 = src2[lane], v1 = src2[32 + lane];
            red_add_f32x2(dst + 2 * lane, v0.x, v0.y);
            red_add_f32x2(dst + 64 + 2 * lane, v1.x, v1.y);
            if (full256) {
              const float2 v2 = src2[64 + lane], v3 = src2[96 + lane];
              red_add_f32x2(dst + 128 + 2 * lane, v2.x, v2.y);
              red_add_f32x2(dst + 192 + 2 * lane, v3.x, v3.y);
            }
          }
        }
        if (has_next) __syncthreads();
      }
      stg ^= 1;
    }
  }

  w36b_dmr_post_grid(dmr, do_work);
}

namespace {

inline int pf_down_256_env() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_PF_DOWN_256");
    const int x = e ? std::atoi(e) : 0;
    if (x > 0)
      std::fprintf(stderr,
                   "dsk: DSGB10_PF_DOWN_256=%d (Wave 38-1 256-col 16-warp register-stationary W2 Down, 0-ULP)\n", x);
    return x;
  }();
  return v;
}

using W38Down256DmrFn = void (*)(MoePArgs, W36bDmrPost);

inline W38Down256DmrFn pick_moe_down_reg_256_dmr_fn(int mode, bool h, int cs2_mode, bool bf16_wire) {
  static const W38Down256DmrFn ks_d1[2][3][2] = {
      {{k_moe_down_reg_256_dmr_fp4<32, 512, false, false, false, false>, k_moe_down_reg_256_dmr_fp4<32, 512, false, false, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 512, false, true, false, false>,  k_moe_down_reg_256_dmr_fp4<32, 512, false, true, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 512, false, true, false, true>,   k_moe_down_reg_256_dmr_fp4<32, 512, false, true, true, true>}},
      {{k_moe_down_reg_256_dmr_fp4<32, 512, true, false, false, false>,  k_moe_down_reg_256_dmr_fp4<32, 512, true, false, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 512, true, true, false, false>,   k_moe_down_reg_256_dmr_fp4<32, 512, true, true, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 512, true, true, false, true>,    k_moe_down_reg_256_dmr_fp4<32, 512, true, true, true, true>}},
  };
  static const W38Down256DmrFn ks_d2[2][3][2] = {
      {{k_moe_down_reg_256_dmr_fp4<32, 256, false, false, false, false>, k_moe_down_reg_256_dmr_fp4<32, 256, false, false, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 256, false, true, false, false>,  k_moe_down_reg_256_dmr_fp4<32, 256, false, true, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 256, false, true, false, true>,   k_moe_down_reg_256_dmr_fp4<32, 256, false, true, true, true>}},
      {{k_moe_down_reg_256_dmr_fp4<32, 256, true, false, false, false>,  k_moe_down_reg_256_dmr_fp4<32, 256, true, false, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 256, true, true, false, false>,   k_moe_down_reg_256_dmr_fp4<32, 256, true, true, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 256, true, true, false, true>,    k_moe_down_reg_256_dmr_fp4<32, 256, true, true, true, true>}},
  };
  static const W38Down256DmrFn ks_d3[2][3][2] = {
      {{k_moe_down_reg_256_dmr_fp4<32, 0, false, false, false, false>, k_moe_down_reg_256_dmr_fp4<32, 0, false, false, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 0, false, true, false, false>,  k_moe_down_reg_256_dmr_fp4<32, 0, false, true, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 0, false, true, false, true>,   k_moe_down_reg_256_dmr_fp4<32, 0, false, true, true, true>}},
      {{k_moe_down_reg_256_dmr_fp4<32, 0, true, false, false, false>,  k_moe_down_reg_256_dmr_fp4<32, 0, true, false, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 0, true, true, false, false>,   k_moe_down_reg_256_dmr_fp4<32, 0, true, true, true, false>},
       {k_moe_down_reg_256_dmr_fp4<32, 0, true, true, false, true>,    k_moe_down_reg_256_dmr_fp4<32, 0, true, true, true, true>}},
  };
  return (mode == 1) ? ks_d1[h][cs2_mode][bf16_wire]
                     : (mode == 2 ? ks_d2[h][cs2_mode][bf16_wire] : ks_d3[h][cs2_mode][bf16_wire]);
}

inline bool try_launch_moe_down_reg_256(const MoePArgs& a, void* y_strip, int cols, int ab_qh, int maxt, int E,
                                        bool h, int cs2_mode, bool bf16_strip, int pf_down_reg, cudaStream_t st) {
  const int m256 = pf_down_256_env();
  if (m256 <= 0) return false;
  const int mode = (m256 >= 2 && m256 <= 3) ? m256 : ((pf_down_reg >= 1 && pf_down_reg <= 3) ? pf_down_reg : 1);
  const int gx = (a.ncb + 1) / 2;
  using KR = void (*)(MoePArgs, void*, int, int);
  if (mode == 1) {
    static const KR ksr1[2][3][2] = {
        {{k_moe_down_reg_256_fp4<32, 512, false, false, false, false>, k_moe_down_reg_256_fp4<32, 512, false, false, true, false>},
         {k_moe_down_reg_256_fp4<32, 512, false, true, false, false>,  k_moe_down_reg_256_fp4<32, 512, false, true, true, false>},
         {k_moe_down_reg_256_fp4<32, 512, false, true, false, true>,   k_moe_down_reg_256_fp4<32, 512, false, true, true, true>}},
        {{k_moe_down_reg_256_fp4<32, 512, true, false, false, false>,  k_moe_down_reg_256_fp4<32, 512, true, false, true, false>},
         {k_moe_down_reg_256_fp4<32, 512, true, true, false, false>,   k_moe_down_reg_256_fp4<32, 512, true, true, true, false>},
         {k_moe_down_reg_256_fp4<32, 512, true, true, false, true>,    k_moe_down_reg_256_fp4<32, 512, true, true, true, true>}},
    };
    launch_pdl(ksr1[h][cs2_mode][bf16_strip], dim3(gx, maxt), dim3(512), 0, st, true, a, y_strip, cols, ab_qh);
  } else if (mode == 2) {
    static const KR ksr2[2][3][2] = {
        {{k_moe_down_reg_256_fp4<32, 256, false, false, false, false>, k_moe_down_reg_256_fp4<32, 256, false, false, true, false>},
         {k_moe_down_reg_256_fp4<32, 256, false, true, false, false>,  k_moe_down_reg_256_fp4<32, 256, false, true, true, false>},
         {k_moe_down_reg_256_fp4<32, 256, false, true, false, true>,   k_moe_down_reg_256_fp4<32, 256, false, true, true, true>}},
        {{k_moe_down_reg_256_fp4<32, 256, true, false, false, false>,  k_moe_down_reg_256_fp4<32, 256, true, false, true, false>},
         {k_moe_down_reg_256_fp4<32, 256, true, true, false, false>,   k_moe_down_reg_256_fp4<32, 256, true, true, true, false>},
         {k_moe_down_reg_256_fp4<32, 256, true, true, false, true>,    k_moe_down_reg_256_fp4<32, 256, true, true, true, true>}},
    };
    launch_pdl(ksr2[h][cs2_mode][bf16_strip], dim3(gx, maxt), dim3(512), 0, st, true, a, y_strip, cols, ab_qh);
  } else {
    static const KR ksr3[2][3][2] = {
        {{k_moe_down_reg_256_fp4<32, 0, false, false, false, false>, k_moe_down_reg_256_fp4<32, 0, false, false, true, false>},
         {k_moe_down_reg_256_fp4<32, 0, false, true, false, false>,  k_moe_down_reg_256_fp4<32, 0, false, true, true, false>},
         {k_moe_down_reg_256_fp4<32, 0, false, true, false, true>,   k_moe_down_reg_256_fp4<32, 0, false, true, true, true>}},
        {{k_moe_down_reg_256_fp4<32, 0, true, false, false, false>,  k_moe_down_reg_256_fp4<32, 0, true, false, true, false>},
         {k_moe_down_reg_256_fp4<32, 0, true, true, false, false>,   k_moe_down_reg_256_fp4<32, 0, true, true, true, false>},
         {k_moe_down_reg_256_fp4<32, 0, true, true, false, true>,    k_moe_down_reg_256_fp4<32, 0, true, true, true, true>}},
    };
    launch_pdl(ksr3[h][cs2_mode][bf16_strip], dim3(gx, E), dim3(512), 0, st, true, a, y_strip, cols, ab_qh);
  }
  return true;
}

}  // namespace
