// Wave 41 GPU Proof Test: 4-Rank Real DevChannel Execution of k_sample + k_sample_exact_trunc + k_sample_maximal_phase2
// Compares GPU output against independent CPU FP64 full-vocab reference on 12 adversarial & fast-path cases.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "model/sample.cu"


namespace model::ops {
int maximal_verify_mode() { return 2; }
}

using namespace model;
using namespace model::ops;

namespace {

struct CpuRefResult {
  std::vector<int> support_ids;
  double logZp_eff;
  double logZ_full;
  int tok;
  double p_d;
  double z_res;
  int res_tok;
};

static CpuRefResult cpu_fp64_reference(const std::vector<float>& full_logits, float T, float top_p, int top_k,
                                       bool gum, uint64_t seed, int pos, int d_tok,
                                       const std::vector<float>* draft_logits, float inv_td, uint32_t step) {
  const int V = (int)full_logits.size();
  std::vector<int> order(V);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    if (full_logits[a] != full_logits[b]) return full_logits[a] > full_logits[b];
    return a < b;
  });
  const double M = (double)full_logits[order[0]];
  const double invT = (T > 0.f) ? (1.0 / (double)T) : 1.0;
  double Z_full = 0.0;
  for (int i = 0; i < V; ++i) {
    if (full_logits[i] > -INFINITY) Z_full += std::exp(((double)full_logits[i] - M) * invT);
  }
  const double logZ_full = M * invT + std::log(Z_full);

  CpuRefResult res{};
  res.logZ_full = logZ_full;
  if (!(T > 0.f)) {
    res.tok = order[0];
    res.support_ids = {order[0]};
    res.logZp_eff = logZ_full;
    return res;
  }

  int K = (top_k > 0 && top_k < V) ? top_k : V;
  double Z_base = Z_full;
  if (top_k > 0) {
    Z_base = 0.0;
    for (int i = 0; i < K; ++i) {
      if (full_logits[order[i]] > -INFINITY) Z_base += std::exp(((double)full_logits[order[i]] - M) * invT);
    }
  }
  int keep = K;
  if (top_p < 1.f) {
    double cum = 0.0;
    const double tgt = (double)top_p * Z_base;
    for (int i = 0; i < K; ++i) {
      if (full_logits[order[i]] > -INFINITY) cum += std::exp(((double)full_logits[order[i]] - M) * invT);
      if (cum >= tgt) {
        keep = i + 1;
        break;
      }
    }
  }
  res.support_ids.assign(order.begin(), order.begin() + keep);
  double Z_S = 0.0;
  for (int id : res.support_ids) {
    if (full_logits[id] > -INFINITY) Z_S += std::exp(((double)full_logits[id] - M) * invT);
  }
  res.logZp_eff = M * invT + std::log(Z_S);

  if (gum) {
    const uint64_t base = mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
    float bg = -INFINITY;
    int bi = INT_MAX;
    for (int id : res.support_ids) {
      const float g = full_logits[id] * (float)invT + gumbel_noise(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));
      if (g > bg || (g == bg && id < bi)) bg = g, bi = id;
    }
    res.tok = bi;
  } else {
    const double tgt = (double)unit_f32(mix64(mix64(seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos)) * Z_S;
    double acc = 0.0;
    res.tok = res.support_ids.back();
    for (int id : res.support_ids) {
      if (full_logits[id] > -INFINITY) acc += std::exp(((double)full_logits[id] - M) * invT);
      if (acc > tgt) {
        res.tok = id;
        break;
      }
    }
  }

  if (draft_logits && d_tok >= 0) {
    std::vector<uint8_t> in_s(V, 0);
    for (int id : res.support_ids) in_s[id] = 1;
    res.p_d = in_s[d_tok] ? std::exp((double)full_logits[d_tok] * invT - res.logZp_eff) : 0.0;

    const double invTq = (double)inv_td * invT;
    double Mq = -INFINITY;
    for (float x : *draft_logits) Mq = std::max(Mq, (double)x);
    double Zq = 0.0;
    for (float x : *draft_logits)
      if (x > -INFINITY) Zq += std::exp(((double)x - Mq) * invTq);
    const double logZq = Mq * invTq + std::log(Zq);

    const uint64_t res_base =
        mix64(seed ^ 0x517CC1B727220A95ull ^ ((uint64_t)step * 0xBF58476D1CE4E5B9ull)) ^
        ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull) ^
        ((uint64_t)(uint32_t)0 * 0x94D049BB133111EBull);
    double zr = 0.0;
    float bg = -INFINITY;
    int bi = INT_MAX;
    for (int id : res.support_ids) {
      const float pv = std::exp(full_logits[id] * (float)invT - (float)res.logZp_eff);
      const float qv = std::exp((*draft_logits)[id] * (float)invTq - (float)logZq);
      const float w = fmaf(1.f, pv, -qv);
      if (w > 0.f) {
        zr += w;
        const float sc = std::log(w) + gumbel_noise(mix64(res_base + (uint64_t)id * 0xD1B54A32D192ED03ull));
        if (sc > bg || (sc == bg && id < bi)) bg = sc, bi = id;
      }
    }
    res.z_res = zr;
    res.res_tok = bi;
  }
  return res;
}

struct RankBuffers {
  cudaStream_t st = nullptr;
  float* d_logits = nullptr;
  float* d_draft = nullptr;
  uint8_t* d_qvalid = nullptr;
  StepIn* d_in = nullptr;
  uint64_t* d_ctl = nullptr;
  SampleOut* h_outs = nullptr;
  int32_t* d_fb = nullptr;
  uint32_t* d_ctr = nullptr;
  SpecState* d_ss = nullptr;
  void init() {
    CUDA_CHECK(cudaStreamCreate(&st));
    CUDA_CHECK(cudaMalloc(&d_logits, 2 * (size_t)kVocabPart * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_draft, (size_t)kVocabPart * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qvalid, kMaxSess));
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(StepIn)));
    CUDA_CHECK(cudaMalloc(&d_ctl, 2 * sizeof(uint64_t)));
    CUDA_CHECK(cudaHostAlloc(&h_outs, kOutSlots * sizeof(SampleOut), cudaHostAllocMapped));
    CUDA_CHECK(cudaMalloc(&d_fb, kMaxRows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ctr, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ss, kMaxSess * sizeof(SpecState)));
    CUDA_CHECK(cudaMemset(d_ctl, 0, 2 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_ctr, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_ss, 0, kMaxSess * sizeof(SpecState)));
  }
};

struct ShmRing {
  uint8_t bufs[comm::kSlots][kRanks][1u << 16];
  comm::Flag post_f[kRanks][comm::kSlots];
  comm::Flag wait_f[kRanks][comm::kSlots][comm::kNumWait];
  std::atomic<int> ready_ranks;
  std::atomic<int> case_idx;
  std::atomic<int> done_ranks;
  int32_t got_tok;
  uint32_t got_flags;
  float got_mv_p;
  float got_mv_logZp;
  int32_t got_mv_keep;
  float got_mv_zres;
  int32_t got_mv_restok;
  uint64_t got_fb_cnt;
};

struct TestCase {
  const char* name;
  int kind;
  float T;
  float top_p;
  int top_k;
  bool gum;
  bool mv2;
  bool exact_trunc;
  uint64_t seed;
  int pos;
  int d_tok;
};

static void fill_case_logits(int kind, std::vector<float>& full, std::vector<float>& draft) {
  full.assign(kVocab, -100.f);
  draft.assign(kVocab, -100.f);
  if (kind == 0 || kind == 6 || kind == 7) {
    for (int r = 0; r < kRanks; ++r) {
      int v0 = r * kVocabPart;
      for (int i = 0; i < 64; ++i) full[v0 + i] = 0.0f;
      for (int i = 64; i < 128; ++i) full[v0 + i] = -0.5f;
    }
    if (kind == 7) {
      for (int i = 0; i < kVocab; ++i) draft[i] = -20.f;
      draft[0] = 6.0f;  // q(0) ~= 0.997 >> p(0) ~= 0.0025 -> guarantees rejection + Phase-2 residual scan!
      draft[64] = 0.0f;
    }
  } else if (kind == 1) {
    for (int r = 0; r < kRanks; ++r) {
      int v0 = r * kVocabPart;
      for (int i = 0; i < 65; ++i) full[v0 + i] = 0.0f;
    }
  } else if (kind == 2) {
    for (int r = 0; r < 3; ++r) {
      int v0 = r * kVocabPart;
      for (int i = 0; i < 65; ++i) full[v0 + i] = 0.0f;
    }
    int v3 = 3 * kVocabPart;
    for (int i = 0; i < 10; ++i) full[v3 + i] = -1.0f;
  } else if (kind == 3) {
    full.assign(kVocab, 0.0f);
  } else if (kind == 4 || kind == 5) {
    for (int r = 0; r < kRanks; ++r) {
      int v0 = r * kVocabPart;
      for (int i = 0; i < 200; ++i) full[v0 + i] = -0.002f * (float)(i * 4 + r);
    }
  } else if (kind == 8 || kind == 9) {
    full[42] = 10.0f;
    full[100] = 7.0f;
    full[kVocabPart + 7] = 6.5f;
    full[2 * kVocabPart + 3] = 5.0f;
  }
}

}  // namespace

int main() {
  const std::vector<TestCase> cases = {
      {"[RED-CHECK] 64+64 flat (EXACT_TRUNC=0 old)",     0, 1.0f, 0.95f, 0, true, false, false, 12345ULL, 10, -1},
      {"[1] 64+64 flat counterexample (p=0.95, gum)",     0, 1.0f, 0.95f, 0, true, false, true,  12345ULL, 10, -1},
      {"[2] 65 equal maxes/rank (nu==0 in old)",          1, 1.0f, 0.95f, 0, true, false, true,  22222ULL, 11, -1},
      {"[3] Rank skew (r0..2 nc=0, r3 nc=10)",            2, 1.0f, 0.95f, 0, true, false, true,  33333ULL, 12, -1},
      {"[4] All 129,280 ties (p=0.50, |S|=64640)",        3, 1.0f, 0.50f, 0, true, false, true,  44444ULL, 13, -1},
      {"[5] Large top_k=500, top_p=1.0",                  4, 1.0f, 1.00f, 500, true, false, true, 55555ULL, 14, -1},
      {"[6] Combined top_k=500 + top_p=0.90",             5, 1.0f, 0.90f, 500, true, false, true, 66666ULL, 15, -1},
      {"[7] Legacy seeded !gum CDF walk on 64+64",        6, 1.0f, 0.95f, 0, false, false, true, 77777ULL, 16, -1},
      {"[8a] MV2 p(d=64) inside [256..478] |S|=479",      7, 1.0f, 0.95f, 0, true, true, true,   88888ULL, 17, 64},
      {"[8b] MV2 reject d=0 -> Phase-2 Z_res & res_tok",  7, 1.0f, 0.95f, 0, true, true, true,   88889ULL, 17, 0},
      {"[9] Sharp normal distribution (FAST PATH)",       8, 1.0f, 0.95f, 0, true, false, true,  99999ULL, 18, -1},
      {"[10] Greedy T=0 (FAST PATH)",                     9, 0.0f, 1.00f, 0, false, false, true, 11111ULL, 19, -1},
  };

  ShmRing* shm = (ShmRing*)mmap(nullptr, sizeof(ShmRing), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (shm == MAP_FAILED) { perror("mmap"); return 1; }
  std::memset(shm, 0, sizeof(ShmRing));
  shm->case_idx.store(-1);

  pid_t pids[kRanks];
  for (int rank = 0; rank < kRanks; ++rank) {
    pid_t pid = fork();
    if (pid == 0) {
      CUDA_CHECK(cudaSetDevice(0));
      CUDA_CHECK(cudaHostRegister(shm, sizeof(ShmRing), cudaHostRegisterMapped));
      ShmRing* d_shm = nullptr;
      CUDA_CHECK(cudaHostGetDevicePointer(&d_shm, shm, 0));

      comm::DevChannel ch{};
      ch.rank = rank;
      ch.cap = 1u << 16;
      CUDA_CHECK(cudaMalloc(&ch.seq, sizeof(unsigned long long)));
      CUDA_CHECK(cudaMalloc(&ch.ready, sizeof(unsigned long long)));
      CUDA_CHECK(cudaMalloc(&ch.arrive, sizeof(unsigned int)));
      CUDA_CHECK(cudaMalloc(&ch.depart, sizeof(unsigned int)));
      CUDA_CHECK(cudaMemset(ch.seq, 0, sizeof(unsigned long long)));
      CUDA_CHECK(cudaMemset(ch.ready, 0, sizeof(unsigned long long)));
      CUDA_CHECK(cudaMemset(ch.arrive, 0, sizeof(unsigned int)));
      CUDA_CHECK(cudaMemset(ch.depart, 0, sizeof(unsigned int)));
      for (int s = 0; s < comm::kSlots; ++s) {
        ch.post[s] = &d_shm->post_f[rank][s];
        for (int k = 0; k < comm::kNumWait; ++k) ch.wait[s][k] = &d_shm->wait_f[rank][s][k];
        for (int r = 0; r < kRanks; ++r) ch.src[s][r] = d_shm->bufs[s][r];
      }

      RankBuffers rb;
      rb.init();
      const int vocab0 = rank * kVocabPart;
      std::vector<float> full, draft;
      StepIn h_in{};
      uint8_t h_qv[kMaxSess] = {};

      shm->ready_ranks.fetch_add(1);
      int prev_ci = -1;
      for (;;) {
        int ci = shm->case_idx.load(std::memory_order_acquire);
        if (ci == -2) break;
        if (ci == prev_ci) { std::this_thread::yield(); continue; }
        prev_ci = ci;

        const TestCase& tc = cases[ci];
        fill_case_logits(tc.kind, full, draft);
        CUDA_CHECK(cudaMemcpyAsync(rb.d_logits, full.data() + vocab0, (size_t)kVocabPart * sizeof(float),
                                   cudaMemcpyHostToDevice, rb.st));
        CUDA_CHECK(cudaMemcpyAsync(rb.d_logits + kVocabPart, full.data() + vocab0, (size_t)kVocabPart * sizeof(float),
                                   cudaMemcpyHostToDevice, rb.st));
        CUDA_CHECK(cudaMemcpyAsync(rb.d_draft, draft.data() + vocab0, (size_t)kVocabPart * sizeof(float),
                                   cudaMemcpyHostToDevice, rb.st));
        std::memset(&h_in, 0, sizeof(h_in));
        h_in.step = (uint32_t)(ci + 1);
        h_in.rows = tc.mv2 ? 2 : 1;
        h_in.nsess = 1;
        h_in.sbatch = 0;
        h_in.spec = tc.mv2 ? kSpecVerify : kSpecOff;
        h_in.pos[0] = tc.pos;
        h_in.pos[1] = tc.pos + 1;
        h_in.tokens[0] = 10;
        h_in.tokens[1] = tc.mv2 ? tc.d_tok : 11;
        h_in.slot[0] = 0;
        h_in.slot[1] = 0;
        h_in.sess[0] = 0;
        h_in.sess[1] = 0;
        int32_t tk = tc.top_k;
        if (tc.gum) tk |= kSampGumbel;
        if (tc.mv2) tk |= kSampMaximal;
        h_in.samp[0] = StepSamp{tc.seed, tc.T, tc.top_p, tk, 0};
        CUDA_CHECK(cudaMemcpyAsync(rb.d_in, &h_in, sizeof(StepIn), cudaMemcpyHostToDevice, rb.st));

        h_qv[0] = tc.mv2 ? 1 : 0;
        CUDA_CHECK(cudaMemcpyAsync(rb.d_qvalid, h_qv, kMaxSess, cudaMemcpyHostToDevice, rb.st));

        MaximalDraftCtx mctx{};
        mctx.solo_dl_f32 = rb.d_draft;
        mctx.q_valid = rb.d_qvalid;
        for (int j = 0; j < kDrafts; ++j) mctx.inv_td[j] = 1.0f;

        const int max_mode = tc.mv2 ? 2 : 0;
        SpecState* ss_ptr = tc.mv2 ? rb.d_ss : nullptr;

        k_sample<kLowRows><<<sample_grid<kLowRows>(), kThreads, 0, rb.st>>>(
            ch, rb.d_logits, vocab0, rb.d_in, rb.d_ctl, rb.h_outs, rb.d_fb, rb.d_ctr, ss_ptr,
            0.f, -INFINITY, 0.f, 0.f, 0, 0.f, -INFINITY, nullptr, false, false, 0.f, 1.f, 0.f, 0,
            mctx, max_mode, true, 0.f, false, nullptr, 0, nullptr, nullptr, tc.exact_trunc);
        if (tc.exact_trunc) {
          k_sample_exact_trunc<<<1, kThreads, 0, rb.st>>>(
              ch, rb.d_logits, vocab0, rb.d_in, rb.h_outs, rb.d_fb, ss_ptr, 0, nullptr, mctx, max_mode, true);
        }
        if (tc.mv2) {
          k_sample_maximal_phase2<kLowRows, true><<<sample_grid<kLowRows>(), kThreads, 0, rb.st>>>(
              ch, rb.d_logits, vocab0, rb.d_in, rb.h_outs, rb.d_fb, rb.d_ctr, ss_ptr, mctx, max_mode, 0, nullptr,
              false, 0.f, true, false, nullptr);
        }
        CUDA_CHECK(cudaStreamSynchronize(rb.st));

        if (rank == 0) {
          const SampleOut& o = rb.h_outs[h_in.step % kOutSlots];
          shm->got_tok = o.row[0].token;
          shm->got_flags = o.row[0].flags;
          float mv_p = 0.f, mv_lz = 0.f, mv_zr = 0.f;
          int32_t mv_k = 0, mv_rt = -1;
          uint64_t fb_cnt = 0;
          CUDA_CHECK(cudaMemcpyFromSymbol(&mv_p, g_mv_p, sizeof(float), 0));
          CUDA_CHECK(cudaMemcpyFromSymbol(&mv_lz, g_mv_logZp, sizeof(float), 0));
          CUDA_CHECK(cudaMemcpyFromSymbol(&mv_k, g_mv_keep, sizeof(int32_t), 0));
          CUDA_CHECK(cudaMemcpyFromSymbol(&mv_zr, g_mv_zres, sizeof(float), 0));
          CUDA_CHECK(cudaMemcpyFromSymbol(&mv_rt, g_mv_res_tok, sizeof(int32_t), 0));
          CUDA_CHECK(cudaMemcpyFromSymbol(&fb_cnt, g_trunc_fallback_cnt, sizeof(uint64_t), 0));
          shm->got_mv_p = mv_p;
          shm->got_mv_logZp = mv_lz;
          shm->got_mv_keep = mv_k;
          shm->got_mv_zres = mv_zr;
          shm->got_mv_restok = mv_rt;
          shm->got_fb_cnt = fb_cnt;
        }
        shm->done_ranks.fetch_add(1);
      }
      _exit(0);
    }
    pids[rank] = pid;
  }

  std::atomic<bool> stop_proxy{false};
  std::thread proxy([&] {
    uint64_t next_s = 1;
    while (!stop_proxy.load(std::memory_order_relaxed)) {
      const int sl = (int)(next_s % comm::kSlots);
      bool all_posted = true;
      for (int r = 0; r < kRanks; ++r) {
        if (__atomic_load_n(&shm->post_f[r][sl].seq, __ATOMIC_ACQUIRE) < next_s) {
          all_posted = false;
          break;
        }
      }
      if (all_posted) {
        for (int r = 0; r < kRanks; ++r) {
          for (int k = 0; k < comm::kNumWait; ++k) {
            __atomic_store_n(&shm->wait_f[r][sl][k].seq, next_s, __ATOMIC_RELEASE);
          }
        }
        ++next_s;
      }
    }
  });

  while (shm->ready_ranks.load() < kRanks) std::this_thread::yield();

  int fails = 0;
  uint64_t prev_fb = 0;
  std::vector<float> full, draft;
  for (int ci = 0; ci < (int)cases.size(); ++ci) {
    const TestCase& tc = cases[ci];
    shm->done_ranks.store(0);
    shm->case_idx.store(ci, std::memory_order_release);
    while (shm->done_ranks.load(std::memory_order_acquire) < kRanks) std::this_thread::yield();

    fill_case_logits(tc.kind, full, draft);
    CpuRefResult ref = cpu_fp64_reference(full, tc.T, tc.top_p, tc.top_k, tc.gum, tc.seed, tc.pos,
                                          tc.d_tok, tc.mv2 ? &draft : nullptr, 1.0f, (uint32_t)(ci + 1));

    const uint64_t fb_delta = shm->got_fb_cnt - prev_fb;
    prev_fb = shm->got_fb_cnt;

    if (!tc.exact_trunc) {
      std::printf("  %-48s | old_tok=%d ref_tok=%d flags=%u (RED-CHECK)\n",
                  tc.name, shm->got_tok, ref.tok, shm->got_flags);
      continue;
    }

    bool ok = true;
    if (tc.mv2) {
      const double p_err = std::fabs((double)shm->got_mv_p - ref.p_d);
      const double lz_err = std::fabs((double)shm->got_mv_logZp - ref.logZp_eff);
      if (tc.d_tok == 0) {
        // Rejection guaranteed (p(0) ~= 0.0025 << q(0) ~= 0.997): verify Phase-2 Z_res and res_tok!
        const double zr_err = std::fabs((double)shm->got_mv_zres - ref.z_res);
        const bool rtok_ok = (shm->got_mv_restok == ref.res_tok) && (shm->got_tok == ref.res_tok);
        ok = (shm->got_mv_keep == -1) && (p_err < 1e-5) && (lz_err < 1e-4) && (zr_err < 1e-4) && rtok_ok && (fb_delta == 2);
        std::printf("  %-48s | keep=%d p_err=%.1e zr_err=%.1e rtok=%d(ref=%d) fb=%llu -> %s\n",
                    tc.name, shm->got_mv_keep, p_err, zr_err, shm->got_mv_restok, ref.res_tok,
                    (unsigned long long)fb_delta, ok ? "PASS" : "FAIL");
      } else {
        ok = (shm->got_mv_keep == -1) && (p_err < 1e-5) && (lz_err < 1e-4) && (fb_delta == 2);
        std::printf("  %-48s | keep=%d p(64)=%.6f(ref=%.6f) p_err=%.1e lz_err=%.1e -> %s\n",
                    tc.name, shm->got_mv_keep, shm->got_mv_p, ref.p_d, p_err, lz_err, ok ? "PASS" : "FAIL");
      }
    } else {
      const bool expect_fast = (tc.kind == 8 || tc.kind == 9);
      const bool tok_ok = (shm->got_tok == ref.tok);
      const bool fl_ok = ((shm->got_flags & kSampApprox) == 0);
      const bool fb_ok = expect_fast ? (fb_delta == 0) : (fb_delta == 1);
      ok = tok_ok && fl_ok && fb_ok;
      std::printf("  %-48s | gpu=%d ref=%d |S|=%zu fl=%u fb=%llu -> %s\n",
                  tc.name, shm->got_tok, ref.tok, ref.support_ids.size(), shm->got_flags,
                  (unsigned long long)fb_delta, ok ? "PASS" : "FAIL");
    }
    if (!ok) ++fails;
  }

  shm->case_idx.store(-2, std::memory_order_release);
  stop_proxy.store(true);
  proxy.join();
  for (int r = 0; r < kRanks; ++r) {
    int st = 0;
    waitpid(pids[r], &st, 0);
  }
  munmap(shm, sizeof(ShmRing));

  std::printf("\n=== WAVE41_TOPP_EXACT_TEST: %s (fails=%d) ===\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
  return fails == 0 ? 0 : 1;
}
