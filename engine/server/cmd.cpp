// Rank 0's commands and what every rank runs alike (cmd.h).
#include <cstdlib>
#include "dspark/dspark.h"
#include "server/cmd.h"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <utility>

#include "common/check.h"
#include "model/batch_cost.h"

namespace model {
void engram_draft_pf_wait_pump(uint64_t step_id);
}

namespace dspark {
bool w38_5_sam_enabled();
bool w38_5_hfd_enabled();
void w38_5_sam_prepare_host(const int32_t* prompt, size_t prompt_len,
                            const int32_t* gen, size_t gen_len,
                            int32_t tage_tok0, int32_t tage_len0, float tage_conf0);
void w38_5_hfd_host_prime(const int32_t* prompt, size_t n);
}

namespace {
// Wave 36B-5 (DSGB10_BATCH_ADAPT_BLK=1): censored-run EMA tracker ported from knapcio/ds41-fast
// (ds41_dspark_adapt_blk.hpp). Deterministic across all 4 TP ranks; 0-ULP lossless.
struct AdaptRunScore {
  static constexpr int kShortBlk = 3;
  static constexpr int kMidBlk = 5;
  static constexpr int kLongBlk = 7;
  static constexpr float kStartScore = 1.5f;
  static constexpr float kWeight = 0.2f;
  static constexpr float kMidScore = 1.8f;
  static constexpr float kLongScore = 3.0f;

  float value = kStartScore;
  float p_ema = 0.70f;
  int next_pos = -1;

  void sync_pos(int pos0) {
    if (next_pos != pos0) {
      value = kStartScore;
      p_ema = 0.70f;
      next_pos = pos0;
    }
  }
  void observe(int verified, int accepted, int new_pos) {
    next_pos = new_pos;
    if (verified <= 0) return;
    const int n = std::min(verified, kLongBlk);
    const int a = std::max(0, std::min(accepted, n));
    float run = 0.f;
    if (a < n || n >= kMidBlk) {
      run = (float)std::min(a, kMidBlk);
    } else {
      // Right-censored all-accepted run (a == n < 5): extrapolate depths n..4 via smoothed geometric tail
      // so a batch at blk=3 can climb above 3.0 and promote cleanly.
      const float p_step = (float)(a + 1) / (float)(n + 1.5f);
      const float p_cont = std::clamp(0.5f * p_ema + 0.5f * p_step, 0.50f, 0.92f);
      run = (float)n;
      float s = 1.f;
      for (int d = n; d < kMidBlk; ++d) {
        s *= p_cont;
        run += s;
      }
    }
    value += kWeight * (run - value);
    p_ema += kWeight * (((float)a / (float)n) - p_ema);
  }
};
}  // namespace
#include "model/nvtx.h"
#include "model/spec_batch.h"
#include "server/copy.h"

namespace srv {

std::vector<double> g_t_wait, g_t_late, g_t_launch;

// ---- copy drafts (server/copy.h) --------------------------------------------------------------------
namespace {
CopyCorpus g_corpus[model::kMaxSlots];         // each slot's prompt, kept between requests
std::vector<int32_t> g_pred[model::kMaxSlots];  // each slot's prediction
int g_corpus_handle[model::kMaxSlots] = {};     // handle last bound to slot (0 = none), for kStFree SAM release
void copy_slot_handle(int slot, int h) {
  if (slot >= 0 && slot < model::kMaxSlots && h > 0) g_corpus_handle[slot] = h;
}
void copy_free_handle(int h) {
  if (h <= 0) return;
  for (int s = 0; s < model::kMaxSlots; ++s) {
    if (g_corpus_handle[s] == h) {
      g_corpus[s].clear(true);
      g_corpus_handle[s] = 0;
    }
  }
}
// slot's copy state for a run from `token` at pos0: the sequence before it is the model's history of the slot
// (every rank holds it whole with DSGB10_COPY: serve sends the prompt from position 0)
bool copy_init(model::Model& m, int slot, int pos0, int32_t token, CopySrc& s) {
  const std::vector<int32_t>& h = m.history(slot);
  if (slot < 0 || slot >= model::kMaxSlots || pos0 < 1 || (int)h.size() < pos0) return false;
  g_corpus[slot].set(h.data(), pos0);
  s.init(&g_corpus[slot], h.data(), pos0, token, g_pred[slot]);
  return true;
}
}  // namespace

void set_prediction(int slot, const int32_t* t, int n) {
  if (slot < 0 || slot >= model::kMaxSlots) return;
  g_pred[slot].assign(t, t + std::max(0, n));
}

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void pin_self(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

Watchdog::Watchdog(int timeout_s, comm::Ring& ring) {
  th = std::thread([this, timeout_s, &ring] {
    while (!stop) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      const double t = started;
      if (t > 0 && now_s() - t > timeout_s) {
        std::fprintf(stderr, "watchdog: step running for %d s, aborting\n%s\n", timeout_s, ring.describe().c_str());
        std::fflush(stderr);
        _exit(3);
      }
    }
  });
}

Watchdog::~Watchdog() {
  stop = true;
  th.join();
}

void apply_state(model::Model& m, const StateOp& o) {
  switch (o.op) {
    case kStSave: m.state_save(o.h, o.a, o.b); break;
    case kStSnapEnd: m.state_snap_end(o.h, o.a); break;
    case kStLoad: m.state_load(o.h, o.a); break;
    case kStRestore: m.state_restore(o.h, o.a); break;
    case kStRestoreEnd: m.state_restore_end(o.h); break;
    case kStDrop: m.state_drop(o.h, o.a); break;
    case kStFree:
      m.state_free(o.h);
      if (CopyKnobs::get().sam) copy_free_handle(o.h);
      break;
    case kStCopySnaps: m.state_copy_snaps(o.h, o.a, o.b); break;
    case kStDropSnap: m.state_drop_snap(o.h, o.a); break;
    case kStSnap: m.state_snap(o.h, o.a); break;
    case kStSpill: m.state_spill(o.h); break;
    case kStUnspill: m.state_unspill(o.h); break;
    case kStKeep: m.state_keep((uint64_t)(uint32_t)o.a | (uint64_t)(uint32_t)o.b << 32); break;
    default: die("state: unknown operation %d", o.op);
  }
}

void apply_ops(model::Model& m, const Cmd& c) {
  if (c.slot >= 0) m.use_slot(c.slot);
  if (c.slot >= 0 && c.handle > 0 && CopyKnobs::get().sam) copy_slot_handle(c.slot, c.handle);
  std::vector<int> pin;
  for (int i = 0; i < c.n_ops; ++i) {
    pin.push_back(c.ops[i].h);
    if (c.ops[i].op == kStCopySnaps) pin.push_back(c.ops[i].a);
  }
  if (c.handle >= 0) pin.push_back(c.handle);
  for (const int32_t h : c.live)
    if (h > 0) pin.push_back(h);
  m.state_pin(pin);
  for (int i = 0; i < c.n_ops; ++i) apply_state(m, c.ops[i]);
}

Cmd bcast(comm::Ring& ring, const Cmd& mine) {
  Cmd all[4];
  ring.allgather_host(&mine, all, sizeof(Cmd));
  return all[0];
}

void bcast_payload(comm::Ring& ring, void* data, size_t nbytes, int rank) {
  constexpr size_t kPiece = 65536;  // allgather_host's limit
  std::vector<uint8_t> all(4 * kPiece), mine(kPiece);
  for (size_t off = 0; off < nbytes; off += kPiece) {
    const size_t n = std::min(kPiece, nbytes - off);
    if (rank == 0) std::memcpy(mine.data(), static_cast<uint8_t*>(data) + off, n);
    ring.allgather_host(mine.data(), all.data(), n);
    if (rank != 0) std::memcpy(static_cast<uint8_t*>(data) + off, all.data(), n);
  }
}

model::Ctl to_ctl(const Cmd& c) {
  model::Ctl t{};
  t.op = model::kOpStep;
  t.rows = c.rows;
  t.pos0 = c.pos0;
  t.flags = c.flags;
  std::memcpy(t.tokens, c.tokens, sizeof t.tokens);
  t.temperature = c.sp.temperature;
  t.seed = (uint32_t)c.sp.seed;
  return t;
}

struct LoopScope {
  model::Model& m;
  LoopScope(model::Model& m_, uint32_t fl) : m(m_) { m.set_loop_depth((fl & kCmdLoop) ? 2 : 1); }
  ~LoopScope() { m.set_loop_depth(1); }
};

// WAVE35_PROMPT_LOGPROBS_CMD_CPP
uint64_t run_prefill(model::Model& m, const Cmd& c, float* prompt_lp_out) {
  LoopScope _ls(m, c.flags);
  const std::vector<int> snaps(c.snaps, c.snaps + c.n_snaps);
  const bool want_plp = (c.flags & kPfPromptLogprobs) != 0;
  const uint64_t n =
      m.prefill(c.pos0, c.rows, (c.flags & kPfSample) ? &c.sp : nullptr, c.handle, snaps,
                (c.flags & kPfCed) != 0, want_plp, c.prompt_len);
  // WAVE36A_LAST_HIDDEN_CMD_CPP
  if (c.flags & kPfSample) {
    if (!want_plp && !(c.flags & kCmdLoop))
      m.state_capture_last_hidden(c.handle, c.pos0 + c.rows, 0, (c.flags & kPfCed) ? 128 : c.rows);
    else
      m.state_clear_last_hidden();
  }
  if (c.next > 0) m.prefill_lookup(c.pos0 + c.rows, c.next);
  if (want_plp && prompt_lp_out) {
    const int n_scored = std::max(0, std::min(c.rows, (c.prompt_len - 1) - c.pos0));
    if (n_scored > 0) {
      m.drain();
      m.copy_prompt_logprobs(prompt_lp_out, n_scored);
    }
  }
  return n;
}

uint64_t run_rows(model::Model& m, const Cmd& c) {
  LoopScope _ls(m, c.flags);
  uint64_t n;
  if (m.spec() && !(c.flags & kCmdLoop)) {  // the rows go into the draft module's windows too
    model::SpecCfg sc;
    sc.max_drafts = 0;
    sc.pos_end = c.pos0 + c.rows + 1;
    sc.force = c.spec_force;
    std::copy(c.spec_probe, c.spec_probe + model::ops::kDrafts, sc.probe);
    n = m.launch_spec(c.rows, c.pos0, c.tokens, c.sp, sc);
  } else {
    n = m.launch(c.rows, c.pos0, c.tokens, c.sp);
  }
  if (!(c.flags & kCmdLoop))
    m.state_capture_last_hidden(c.handle, c.pos0 + c.rows, 1, c.rows - 1);
  else
    m.state_clear_last_hidden();
  for (int i = 0; i < c.n_snaps; ++i) m.state_snap(c.handle, c.snaps[i]);
  return n;
}

void SpecRate::add(const Cmd& c, int emitted, int rows) {
  constexpr double a = 1.0 / 16;
  if (c.spec_gate != model::ops::kGateThresh) {
    if (ms == 0) ms = c.spec_row_ms[0];
    tok += a * (emitted - tok);
    ms += a * (c.spec_row_ms[std::clamp(rows - 1, 0, model::ops::kDrafts)] - ms);
    return;
  }
  if (ms == 0) ms = c.spec_cost[0] + c.spec_cost[2];
  tok += a * (emitted - tok);
  ms += a * (c.spec_cost[0] + (rows - 1) * c.spec_cost[1] + c.spec_cost[2] - ms);
}

float SpecRate::thresh(const Cmd& c) const {
  if (c.spec_gate != model::ops::kGateThresh) return (float)(tok / (ms > 0 ? ms : c.spec_row_ms[0]));
  if (c.spec_thresh >= 0) return c.spec_thresh;
  const double m = ms > 0 ? ms : c.spec_cost[0] + c.spec_cost[2];
  return (float)(tok / m * c.spec_cost[1]);
}

namespace {

// decode_loop with DSpark (cmd.h)
// cs (copy drafts, decode_loop): the request's copy state, fed every token; once `enter` tokens in a row repeat a
// source the loop ends with kEndSwitch, as a stop does (the request goes on in copy steps)
DecodeEnd spec_loop(model::Model& m, const Cmd& c, Watchdog& wd, const OnSample& on, CopySrc* cs = nullptr,
                    int enter = 0, int enter_after = 0) {
  constexpr int kD = model::ops::kDrafts;
  DecodeEnd e;
  e.written = c.pos0;
  // verify rows stay below pos_end: the tokens they emit stay within max_new and the context. As in
  // plain decode, the step after the last token still runs (up to `feed`), so the KV of every emitted
  // token is there for the session's next request.
  const int pos_end = (int)std::min<int64_t>(c.limit, (int64_t)c.pos0 + c.max_new);
  const int feed = std::min(pos_end, c.limit - 1);  // the last position a step may start at
  e.spec_tok = c.spec_tok, e.spec_ms = c.spec_ms;
  if (c.max_new < 1 || c.pos0 >= c.limit) {
    e.why = c.max_new < 1 ? kEndLength : kEndContext;
    return e;
  }
  SpecRate rate{c.spec_tok, c.spec_ms};
  // DSGB10_SOLO_NET (default 0=baseline; 1=kGateNet Dinkelbach, 2=kGateRatio, 3=kGateMarginal)
  static const int solo_net = std::getenv("DSGB10_SOLO_NET") ? std::atoi(std::getenv("DSGB10_SOLO_NET")) : 0;
  static const float solo_lam_scale =
      std::getenv("DSGB10_SOLO_LAMBDA_SCALE") ? (float)std::atof(std::getenv("DSGB10_SOLO_LAMBDA_SCALE")) : 0.92f;
  static const std::pair<bool, std::array<float, model::ops::kDrafts + 1>> solo_row_env = [] {
    std::array<float, model::ops::kDrafts + 1> r = {16.00f, 19.40f, 22.50f, 25.60f, 28.50f, 31.30f, 35.80f, 36.20f};
    const char* e = std::getenv("DSGB10_SOLO_ROW_MS");
    if (!e || !*e) return std::make_pair(false, r);
    const int got = std::sscanf(e, "%f,%f,%f,%f,%f,%f,%f,%f", &r[0], &r[1], &r[2], &r[3], &r[4], &r[5], &r[6], &r[7]);
    if (got == 6) {
      const float d = r[5] - r[4];
      r[6] = r[5] + d;
      r[7] = r[6] + d;
      return std::make_pair(true, r);
    }
    return std::make_pair(got == 8, r);
  }();
  Cmd c_eff = c;
  if (solo_net > 0 && c_eff.spec_gate == model::ops::kGateThresh && c_eff.spec_thresh < 0) {
    c_eff.spec_gate = solo_net == 1 ? model::ops::kGateNet
                      : solo_net == 2 ? model::ops::kGateRatio
                                      : model::ops::kGateMarginal;
    // If --spec-row-ms was left at main.cpp's stale Nov-2026 default (21.10ms), use calibrated Exact7 or env override.
    if (solo_row_env.first || std::fabs(c_eff.spec_row_ms[0] - 21.10f) < 1e-3f) {
      std::copy(solo_row_env.second.begin(), solo_row_env.second.end(), c_eff.spec_row_ms);
    }
  } else if (solo_row_env.first) {
    std::copy(solo_row_env.second.begin(), solo_row_env.second.end(), c_eff.spec_row_ms);
  }
  model::SpecCfg cfg;
  cfg.max_drafts = c_eff.spec_drafts;
  cfg.pos_end = pos_end;
  cfg.gate = c_eff.spec_gate;
  std::copy(c_eff.spec_row_ms, c_eff.spec_row_ms + model::ops::kDrafts + 1, cfg.step_ms);
  // c1fast: DSGB10_RELAX_THRESH=T: a greedy one-session decode verifies drafts while survival >= T (fixed), the gate
  // that pairs with DSGB10_RELAX's relaxed accept (sample.cu); sampled requests and batch steps keep the default gate
  static const float relax_thresh = [] {
    const char* v = getenv("DSGB10_RELAX_THRESH");
    return v ? (float)atof(v) : -1.f;
  }();
  static const float relax_maxt = [] {
    const char* v = getenv("DSGB10_RELAX_MAXT");
    return v && atof(v) > 0. ? (float)atof(v) : 0.f;
  }();
  const bool rgate = relax_thresh >= 0.f && (!(c.sp.temperature > 0.f) || (relax_maxt > 0.f && c.sp.temperature <= relax_maxt));
  // stack4: DSGB10_CF_ALPHA=A scales the one-session gate's threshold (the confidence MLP's calibration differs from the
  // shipped head's; a threshold only decides which drafts are verified, never a token)
  static const float cf_alpha = getenv("DSGB10_CF_ALPHA") ? (float)atof(getenv("DSGB10_CF_ALPHA")) : 1.f;
  auto gate_of = [&] {
    if (rgate) return relax_thresh;
    const float sc = c_eff.spec_gate == model::ops::kGateNet ? solo_lam_scale : cf_alpha;
    return rate.thresh(c_eff) * sc;
  };
  std::vector<int32_t> toks{c.tokens[0]};  // tok_0, tok_1, ...: positions pos0, pos0 + 1, ...
  const std::vector<int32_t>& w38_5_hist = m.history(m.slot());
  const size_t w38_5_prompt_n = std::min<size_t>(w38_5_hist.size(), (size_t)std::max(0, c.pos0));
  auto w38_5_stage_sam = [&]() {
    if (!dspark::w38_5_sam_enabled()) return;
    dspark::w38_5_sam_prepare_host(w38_5_prompt_n > 0 ? w38_5_hist.data() : nullptr, w38_5_prompt_n,
                                   toks.data(), toks.size(), -1, 0, 0.0f);
  };
  auto verify = [&](int bound) {
    w38_5_stage_sam();
    cfg.thresh = gate_of();
    e.gate(cfg.thresh);
    return m.launch_verify(c.sp, cfg, std::min(bound, c.limit - 1));
  };
  int next_snap = c.snap_every > 0 ? (c.pos0 / c.snap_every + 1) * c.snap_every : INT32_MAX;
  cfg.thresh = gate_of();
  e.gate(cfg.thresh);
  static FILE* const slog = [] {
    const char* v = getenv("DSGB10_STEP_LOG");
    return v && *v ? std::fopen(v, "a") : (FILE*)nullptr;
  }();
  static FILE* const mhf = [&] {  // stack4 (DSGB10_MH_DUMP=DIR on the rank that holds the pinned ring): DIR/mh.bin
    const char* v = getenv("DSGB10_MH_DUMP");
    if (!v || !*v || !m.mh_dump(0)) return (FILE*)nullptr;
    std::string p = v;
    if (p.rfind("~/", 0) == 0 && getenv("HOME")) p = std::string(getenv("HOME")) + p.substr(1);
    return std::fopen((p + "/mh.bin").c_str(), "ab");
  }();
  if (mhf) {
    const int32_t hd[4] = {-1, c.pos0, c.max_new, 0};
    std::fwrite(hd, 4, 4, mhf);
  }
  std::vector<int32_t> slog_in{c.tokens[0]};
  int32_t rec_in[model::ops::kSessTok] = {c.tokens[0]};
  int rec_in_n = 1;
  const bool rec_on = cs && CopyKnobs::get().sam && CopyKnobs::get().sam_recycle;
  if (slog) std::fprintf(slog, "{\"req\":1,\"pos0\":%d,\"max_new\":%d,\"temp\":%.3f,\"n_top\":%d}\n", c.pos0, c.max_new, c.sp.temperature, c.sp.n_top);
  if (dspark::w38_5_hfd_enabled()) {
    dspark::w38_5_hfd_host_prime(w38_5_prompt_n > 0 ? w38_5_hist.data() : nullptr, w38_5_prompt_n);
  }
  w38_5_stage_sam();
  const uint64_t first = m.launch_spec(1, c.pos0, c.tokens, c.sp, cfg);
  int launched = 1, prev_rows = 1;
  const bool sw_on = cs && CopyKnobs::get().sw;  // copy drafts
  bool sw_wait = false;
  if (c.ahead && c.pos0 + 1 <= feed) verify(c.pos0 + 1 + kD), ++launched;
  for (int i = 0;; ++i) {
    wd.started = now_s();
    model::engram_draft_pf_wait_pump(first + i);
    const model::SampleOut& o = m.wait(first + i);
    wd.started = 0;
    g_t_wait.push_back(now_s());
    if (i + 1 < launched) m.engram_late(o.next_pos0, o.next_rows, o.next_tok);  // step i + 1's rows
    if (mhf) {  // stack4: the step's rows of main_hidden
      const int32_t hd[4] = {i, o.pos0, o.step_rows, o.rows};
      std::fwrite(hd, 4, 4, mhf);
      std::fwrite(m.mh_dump(first + i), 2 * 15360, (size_t)std::max(0, std::min(o.step_rows, 8)), mhf);
    }
    if (slog) {  // stack4 (DSGB10_STEP_LOG, measurement only): every row's sample, the rejected rows' too
      std::fprintf(slog, "{\"i\":%d,\"p\":%d,\"R\":%d,\"n\":%d,\"in\":[", i, o.pos0, o.step_rows, o.rows);
      for (size_t j = 0; j < slog_in.size(); ++j) std::fprintf(slog, "%s%d", j ? "," : "", slog_in[j]);
      std::fprintf(slog, "],\"out\":[");
      for (int j = 0; j < o.step_rows; ++j) std::fprintf(slog, "%s%d", j ? "," : "", o.row[j].token);
      std::fprintf(slog, "],\"lp\":[");
      for (int j = 0; j < o.step_rows; ++j) std::fprintf(slog, "%s%.4f", j ? "," : "", o.row[j].logprob);
      std::fprintf(slog, "],\"np\":%d,\"nt\":[", o.next_pos0);
      for (int j = 0; j < o.next_rows; ++j) std::fprintf(slog, "%s%d", j ? "," : "", o.next_tok[j]);
      std::fprintf(slog, "],\"d\":[");
      for (int j = 0; j < kD; ++j) std::fprintf(slog, "%s%d", j ? "," : "", o.drafts[j]);
      std::fprintf(slog, "],\"s\":[");
      for (int j = 0; j < kD; ++j) std::fprintf(slog, "%s%.5f", j ? "," : "", o.survival[j]);
      std::fprintf(slog, "]");
      static const bool slog_cf = getenv("DSGB10_CF_MLP") != nullptr;
      if (slog_cf) {
        std::fprintf(slog, ",\"cf\":[");
        for (int j = 0; j < 15; ++j) std::fprintf(slog, "%s%.4f", j ? "," : "", o.cf[j]);
        std::fprintf(slog, "]");
      }
      if (c.sp.n_top > 0) {
        std::fprintf(slog, ",\"ti\":[");
        for (int j = 0; j < o.step_rows; ++j) {
          std::fprintf(slog, "%s[", j ? "," : "");
          for (int k = 0; k < c.sp.n_top; ++k) std::fprintf(slog, "%s%d", k ? "," : "", o.top_id[j][k]);
          std::fprintf(slog, "]");
        }
        std::fprintf(slog, "],\"tl\":[");
        for (int j = 0; j < o.step_rows; ++j) {
          std::fprintf(slog, "%s[", j ? "," : "");
          for (int k = 0; k < c.sp.n_top; ++k) std::fprintf(slog, "%s%.3f", k ? "," : "", o.top_lp[j][k] > -1e30f ? o.top_lp[j][k] : -99.f);
          std::fprintf(slog, "]");
        }
        std::fprintf(slog, "]");
      }
      std::fprintf(slog, "}\n");
      slog_in.assign(o.next_tok, o.next_tok + std::max(0, std::min<int>(o.next_rows, model::kMaxRows)));
    }
    g_t_late.push_back(now_s());
    e.written = std::max(e.written, o.pos0 + std::max(o.step_rows, o.rows + dspark::draft_rows()));  // blk7: the block's rows
    if (i > 0) {
      ++e.vsteps, e.verified += o.step_rows - 1, e.accepted += o.rows - 1;
      ++e.rows_hist[std::min(o.step_rows - 1, kD)];
    }
    if (i > 4)  // the step before (done; past the graphs' captures): its GPU time by its rows
      e.gpu_ms[prev_rows] += m.gpu_ms(first + i - 1), ++e.gpu_n[prev_rows];
    prev_rows = o.step_rows;
    rate.add(c_eff, o.rows, o.step_rows);
    e.spec_tok = rate.tok, e.spec_ms = rate.ms;
    if (rec_on) {
      const int sr_rec = std::min(o.step_rows, std::min(rec_in_n, (int)model::ops::kSessTok));
      for (int j = 0; j < sr_rec; ++j) {
        int32_t prev_t = -1;
        if (j == 0) {
          if (cs->tail.size() >= 2 && cs->tail.back() == rec_in[0]) prev_t = cs->tail[cs->tail.size() - 2];
        } else {
          prev_t = rec_in[j - 1];
        }
        cs->record_target_row(prev_t, rec_in[j], o.row[j].token, o.row[j].logprob,
                              o.n_top, o.top_id[j], o.top_lp[j], o.row[j].flags);
      }
      rec_in_n = std::max(0, std::min<int>(o.next_rows, model::ops::kSessTok));
      for (int j = 0; j < rec_in_n; ++j) rec_in[j] = o.next_tok[j];
    }
    // the tokens it emits, until a stop
    bool stop = false;
    int u = 0;
    for (int j = 0; j < o.rows && !stop; ++j) {
      const int32_t t = o.row[j].token;
      if (on) on(e.sampled, o, j);
      ++e.sampled, ++u;
      toks.push_back(t);
      if (cs) cs->feed(t);
      if (ctl_any(o)) stop = true, e.why = kEndCancel;
      for (int k = 0; !stop && k < c.n_stop; ++k)
        if (t == c.stop[k]) stop = true, e.why = kEndStop;
      if (!stop && e.sampled >= c.max_new) stop = true, e.why = kEndLength;
    }
    if (!stop && o.next_pos0 >= pos_end) stop = true, e.why = kEndContext;
    if (!stop && cs && e.sampled >= enter_after && cs->ready(enter)) {
      // copy drafts (DSGB10_COPY_SW): the step queued behind this one runs and its tokens count; the change comes after it
      // (if the source still matches then), with nothing queued
      if (sw_on && i + 1 < launched) sw_wait = true;
      else stop = true, e.why = kEndSwitch;
    } else {
      sw_wait = false;
    }
    // positions o.pos0 .. F hold their final KV; the history now ends at H (F + 1: the token after them,
    // whose KV the next step's first row makes)
    const int F = o.pos0 + o.rows - 1, H = o.pos0 + u;
    bool next_ran = false;
    // (copy drafts: not at a change of step kind: the other loop's first row is that token)
    if (stop && i + 1 == launched && H > F && H <= feed && !(sw_on && e.why == kEndSwitch)) {  // the step that feeds the last token
      verify(H), ++launched;
      m.engram_late(o.next_pos0, o.next_rows, o.next_tok);
    }
    if (stop && i + 1 < launched) {  // the queued step still runs
      wd.started = now_s();
      const model::SampleOut& q = m.wait(first + i + 1);
      wd.started = 0;
      e.written = std::max(e.written, q.pos0 + std::max(q.step_rows, q.rows + kD));
      next_ran = true;
    }
    const int kv_end = H <= F || next_ran ? H + 1 : F + 1;  // positions [pos0, kv_end) hold the history's KV
    for (; next_snap <= kv_end; next_snap += c.snap_every)  // window snapshots (the ring holds s - 128 .. s - 1)
      if (c.handle >= 0 && next_snap > c.pos0 && next_snap >= 128) m.state_snap(c.handle, next_snap);
    if (stop) {
      if (slog) std::fflush(slog);
      if (mhf) std::fflush(mhf);
      static const bool cert_log = getenv("DSGB10_CERT_CHECK") || getenv("DSGB10_CERT_LOG");
      if (uint32_t cs[8]; cert_log && m.cert_stats(cs)) {
        float ratio;
        std::memcpy(&ratio, &cs[4], 4);
        std::fprintf(stderr, "cert: steps %u, rows checked %u, mismatches %u, rows whose winner is on this rank or equal %u, "
                             "surviving CTAs %u (most in a step %u), largest |coarse - exact| / bound %.4f, forced steps %u\n",
                     cs[0], cs[1], cs[2], cs[7], cs[3], cs[5], ratio, cs[6]);
      }
      e.fed = kv_end - c.pos0;
      e.last = toks[e.fed - 1];
      return e;
    }
    if (i + 1 == launched) {  // not queued ahead: the rows are known now
      verify(o.next_pos0 + o.next_rows - 1), ++launched;
      m.engram_late(o.next_pos0, o.next_rows, o.next_tok);
    }
    // the step after it starts at most at next_pos0 + next_rows (every draft accepted)
    if (c.ahead && !sw_wait && launched == i + 2 && o.next_pos0 + o.next_rows <= feed)
      verify(o.next_pos0 + o.next_rows + kD), ++launched;
    g_t_launch.push_back(now_s());
  }
}

// decode_loop with DSpark and copy drafts (server/copy.h): the speculative loop while the reply is new text; once it
// repeats a source for CopyKnobs::enter tokens, batch spec steps of this one request (spec_batch_loop, solo), whose
// rows may be copy windows; back after CopyKnobs::exit steps without a copy. Each change ends one loop as a stop
// does and starts the other from the last token, as a request's slices do. One DecodeEnd for the whole run.
int g_bits_mode = 0;  // exact (DSGB10_BITS_LOG): 0 the speculative loop, 1 batch spec steps of one request (copy steps)
DecodeEnd copy_loop(model::Model& m, const Cmd& c, Watchdog& wd, const OnSample& on) {
  const CopyKnobs& kn = CopyKnobs::get();
  CopySrc cs;
  if (c.max_new < 1 || c.pos0 >= c.limit || !copy_init(m, m.slot(), c.pos0, c.tokens[0], cs)) return spec_loop(m, c, wd, on);
  DecodeEnd tot;
  tot.written = c.pos0;
  tot.spec_tok = c.spec_tok, tot.spec_ms = c.spec_ms;
  Cmd cc = c;
  int32_t last = c.tokens[0];
  int32_t guard = c.guard;  // fq: the guards as of `last` (each sub-run reseeds them: the one before discarded a step)
  bool copy = kn.mintok <= 0 && cs.ready(kn.enter);
  int switches = 0, bsteps = 0, at0 = copy ? 0 : -1, src0 = cs.src, mlen0 = cs.mlen;
  int unprod = 0;  // copy drafts (DSGB10_COPY_SW): visits to copy steps in a row that ended with under kn.enter copied tokens
  for (bool first = true;; first = false) {
    const int base = tot.sampled;
    DecodeEnd e;
    cc.guard = guard;
    if (!copy) {
      if (!first) m.guard_seed(m.slot(), cc.pos0, cc.tokens[0], cc.guard);
      e = spec_loop(m, cc, wd, [&](int i, const model::SampleOut& o, int row) {
        last = o.row[row].token;
        guard = guard_step(guard, last);
        if (on) on(base + i, o, row);
      }, &cs, kn.sw ? kn.enter << std::min(unprod, 3) : kn.enter, kn.mintok - base);
    } else {
      g_bits_mode = 1;
      cs.visit0 = cs.acc;
      BatchEntry x;
      x.slot = m.slot(), x.handle = cc.handle, x.pos0 = cc.pos0, x.token = cc.tokens[0];
      x.max_new = cc.max_new, x.limit = cc.limit, x.snap_every = cc.snap_every;
      x.n_stop = cc.n_stop;
      std::copy(cc.stop, cc.stop + kMaxStop, x.stop);
      x.sp = cc.sp;
      x.spec_tok = cc.spec_tok, x.spec_ms = cc.spec_ms;
      x.guard = cc.guard;
      Cmd cb = cc;
      cb.n = 1, cb.flags = 0;
      int i = 0;
      SpecBatchStats st;
      e = spec_batch_loop(m, cb, std::vector<BatchEntry>{x}, wd, [&](int, const model::SampleOut& o, int row) {
        last = o.row[row].token;
        guard = guard_step(guard, last);
        if (on) on(base + i, o, row);
        ++i;
      }, &st, &cs, kn.exit)[0];
      for (int r = 0; r <= model::kMaxRows; ++r) e.gpu_ms[r] = st.gpu_ms[r], e.gpu_n[r] = st.gpu_n[r];
    }
    g_bits_mode = 0;
    if (copy) bsteps += e.vsteps;
    if (copy) unprod = cs.acc - cs.visit0 >= kn.enter ? 0 : unprod + 1;
    tot.sampled += e.sampled;
    tot.fed = cc.pos0 - c.pos0 + e.fed, tot.last = e.last, tot.why = e.why;
    tot.written = std::max(tot.written, e.written);
    tot.vsteps += e.vsteps, tot.verified += e.verified, tot.accepted += e.accepted;
    for (int r = 0; r <= model::ops::kDrafts; ++r) tot.rows_hist[r] += e.rows_hist[r];
    for (int r = 0; r <= model::kMaxRows; ++r) tot.gpu_ms[r] += e.gpu_ms[r], tot.gpu_n[r] += e.gpu_n[r];
    if (e.gate_n) {
      tot.gate_min = tot.gate_n ? std::min(tot.gate_min, e.gate_min) : e.gate_min;
      tot.gate_max = tot.gate_n ? std::max(tot.gate_max, e.gate_max) : e.gate_max;
      tot.gate_sum += e.gate_sum, tot.gate_n += e.gate_n;
    }
    tot.spec_tok = e.spec_tok, tot.spec_ms = e.spec_ms;
    (void)first;
    if (e.why != kEndSwitch) break;
    if (tot.sampled >= c.max_new) {  // never: a loop ends with kEndLength first
      tot.why = kEndLength;
      break;
    }
    // the other kind of step, from the last token sampled (it goes in again when a step fed it already)
    cc.pos0 = c.pos0 + tot.sampled, cc.tokens[0] = last, cc.max_new = c.max_new - tot.sampled;
    cc.spec_tok = e.spec_tok, cc.spec_ms = e.spec_ms;
    copy = !copy, ++switches;
    if (copy && at0 < 0) at0 = tot.sampled, src0 = cs.src, mlen0 = cs.mlen;
    cs.idle = 0;
  }
  tot.copy_steps = cs.steps, tot.copy_rows = cs.rows, tot.copy_acc = cs.acc;
  if (kn.log && on)
    std::fprintf(stderr, "copy: one request: %d tokens, %d copy steps (%d whole), %d drafts, %d accepted, %d switches, %d "
                         "batch steps; first copy mode at token %d (source %d, %d matched), prompt %d\n",
                 tot.sampled, cs.steps, cs.whole, cs.rows, cs.acc, switches, bsteps, at0, src0, mlen0, c.pos0);
  return tot;
}

}  // namespace

DecodeEnd decode_loop(model::Model& m, const Cmd& c, Watchdog& wd, const OnSample& on0) {
  LoopScope _ls(m, c.flags);
  g_t_wait.clear(), g_t_late.clear(), g_t_launch.clear();
  m.guard_seed(m.slot(), c.pos0, c.tokens[0], c.guard);  // fq: before the run's first step
  // exact (DSGB10_BITS_LOG=FILE, measurement only, rank 0): every emitted token with the bits of its logit and of its
  // log-probability, and the step that computed it (mode, the step's rows, the row)
  static FILE* const blog = [] {
    const char* v = getenv("DSGB10_BITS_LOG");
    return v && *v ? std::fopen(v, "a") : (FILE*)nullptr;
  }();
  OnSample onb;
  if (blog && on0) {
    std::fprintf(blog, "# req pos0 %d max_new %d temp %.3f seed %llu\n", c.pos0, c.max_new, c.sp.temperature,
                 (unsigned long long)c.sp.seed);
    onb = [&](int i, const model::SampleOut& o, int row) {
      uint32_t vb, lb;
      std::memcpy(&vb, &o.row[row].value, 4), std::memcpy(&lb, &o.row[row].logprob, 4);
      std::fprintf(blog, "%d %d %08x %08x %d %d %d\n", i, o.row[row].token, vb, lb, g_bits_mode, o.step_rows, row);
      on0(i, o, row);
    };
  }
  const OnSample& on = blog && on0 ? onb : on0;
  struct BlogFlush {
    ~BlogFlush() { if (blog) std::fflush(blog); }
  } blog_flush;
  if (c.spec && CopyKnobs::get().on && m.spec_copy()) return copy_loop(m, c, wd, on);
  if (c.spec) return spec_loop(m, c, wd, on);
  auto may_run = [&](int i) { return i <= c.max_new && c.pos0 + i < c.limit; };
  // a step at position pos; the window snapshot at pos first (the ring then holds pos - 128 .. pos - 1)
  auto launch = [&](int pos, const int32_t* tok) {
    if (c.snap_every > 0 && c.handle >= 0 && pos > c.pos0 && pos >= 128 && pos % c.snap_every == 0)
      m.state_snap(c.handle, pos);
    return m.launch(1, pos, tok, c.sp);
  };
  DecodeEnd e;
  if (c.max_new < 1 || !may_run(0)) {
    e.why = c.max_new < 1 ? kEndLength : kEndContext;
    e.written = c.pos0;
    return e;
  }
  const int32_t from_device = -1;
  const uint64_t first = launch(c.pos0, c.tokens);
  int launched = 1;
  if (c.ahead && may_run(1)) launch(c.pos0 + 1, &from_device), ++launched;
  int32_t fed = c.tokens[0];
  for (int i = 0;; ++i) {
    wd.started = now_s();
    const model::SampleOut& o = m.wait(first + i);
    wd.started = 0;
    g_t_wait.push_back(now_s());
    const int32_t t = o.row[0].token;
    if (on) on(i, o, 0);
    e.sampled = i + 1;
    if (!c.ahead && i + 1 <= c.max_new && may_run(i + 1)) {  // diagnostics: launch only now
      bool stop = ctl_any(o) || i + 1 >= c.max_new;
      for (int k = 0; k < c.n_stop; ++k) stop |= t == c.stop[k];
      if (!stop) launch(c.pos0 + i + 1, &t), ++launched;
    }
    if (c.ahead && i + 1 < launched) m.engram_late(c.pos0 + i + 1, 1, &t);  // step i + 1 feeds t
    g_t_late.push_back(now_s());
    bool stop = false;
    if (ctl_any(o)) stop = true, e.why = kEndCancel;
    for (int k = 0; !stop && k < c.n_stop; ++k)
      if (t == c.stop[k]) stop = true, e.why = kEndStop;
    if (!stop && i + 1 >= c.max_new) stop = true, e.why = kEndLength;
    if (!stop && i + 1 >= launched) stop = true, e.why = kEndContext;
    if (stop) {
      if (i + 1 < launched) {  // the queued step: its KV counts, its sample does not
        wd.started = now_s();
        m.wait(first + i + 1);
        wd.started = 0;
        e.fed = i + 2, e.last = t;
      } else {
        e.fed = i + 1, e.last = fed;
      }
      e.written = c.pos0 + e.fed;
      return e;
    }
    fed = t;
    if (c.ahead && may_run(i + 2)) launch(c.pos0 + i + 2, &from_device), ++launched;
    g_t_launch.push_back(now_s());
  }
}

std::vector<BatchEnd> batch_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e, Watchdog& wd,
                                 const OnBatch& on) {
  LoopScope _ls(m, c.flags);
  g_t_wait.clear(), g_t_late.clear(), g_t_launch.clear();
  const int n = (int)e.size(), slot0 = m.slot();
  std::vector<BatchEnd> end(n);
  // per entry: its steps launched, its row in the last step launched, sampling (live) or with its last
  // row still queued (ending)
  const bool no_ahead = (c.flags & kCmdLoop) != 0;
  std::vector<int> launched(n, 0), last_row(n, -1);
  std::vector<int32_t> next_tok(n);
  for (int k = 0; k < n; ++k) next_tok[k] = e[k].token;
  std::vector<char> live(n, 1), ending(n, 0);
  auto may_run = [&](int k, int j) { return j <= e[k].max_new && e[k].pos0 + j < e[k].limit; };
  std::vector<int> pin;
  for (const int32_t h : c.live)
    if (h > 0) pin.push_back(h);
  for (int k = 0; k < n; ++k) {
    if (e[k].handle >= 0) pin.push_back(e[k].handle);
    if (!may_run(k, 0)) live[k] = 0, end[k].why = e[k].max_new < 1 ? kEndLength : kEndContext;
  }
  m.state_pin(pin);  // the sessions' stored state, while snapshots make room
  for (int k = 0; k < n; ++k) m.guard_seed(e[k].slot, e[k].pos0, e[k].token, e[k].guard);  // fq
  struct Step {
    uint64_t id = 0;
    int R = 0;
    int ent[model::kMaxRows] = {};  // row r's entry
  };
  std::deque<Step> q;  // launched, not yet waited for
  // the next step of every session still decoding, a row each; its window snapshot first (the ring then
  // holds pos - 128 .. pos - 1)
  auto launch = [&] {
    model::Batch b;
    Step s;
    for (int k = 0; k < n; ++k) {
      const int j = launched[k];
      if (!live[k] || ending[k] || !may_run(k, j)) {
        last_row[k] = -1;
        continue;
      }
      const int r = b.R++, pos = e[k].pos0 + j;
      if (e[k].snap_every > 0 && e[k].handle >= 0 && j > 0 && pos >= 128 && pos % e[k].snap_every == 0) {
        m.use_slot(e[k].slot);
        m.state_snap(e[k].handle, pos);
      }
      b.tokens[r] = (j == 0 || no_ahead) ? next_tok[k] : -1 - last_row[k];  // the step before holds its row
      b.pos[r] = pos, b.slot[r] = e[k].slot, b.sess[r] = r, b.sp[r] = e[k].sp;
      s.ent[r] = k;
      last_row[k] = r;
      ++launched[k];
    }
    if (!b.R) return;
    b.nsess = s.R = b.R;
    s.id = m.launch_batch(b);
    q.push_back(s);
  };
  // entry k ends with why after its sample tok_{sampled}: its row in the step queued, if any, still runs
  auto stop = [&](int k, uint32_t why) {
    end[k].why = why;
    if (launched[k] > end[k].sampled) ending[k] = 1;
    else live[k] = 0, end[k].fed = launched[k];
  };
  launch();
  if (!no_ahead) launch();  // queued behind the first, its tokens from the device
  while (!q.empty()) {
    const Step s = q.front();
    q.pop_front();
    wd.started = now_s();
    const model::SampleOut& o = m.wait(s.id);
    wd.started = 0;
    g_t_wait.push_back(now_s());
    std::vector<int> row_of(n, -1);  // entry -> its row in this step
    for (int r = 0; r < s.R; ++r) row_of[s.ent[r]] = r;
    if (!q.empty()) {  // the step queued behind this one feeds its samples: their Engram lookups
      const Step& nx = q.front();
      int32_t t[model::kMaxRows];
      for (int r = 0; r < nx.R; ++r) t[r] = o.row[row_of[nx.ent[r]]].token;
      m.engram_late_batch(t);
    }
    g_t_late.push_back(now_s());
    for (int r = 0; r < s.R; ++r) {
      const int k = s.ent[r];
      BatchEnd& x = end[k];
      if (ending[k]) {  // its row behind its end: the KV counts; the sample too on a pause, within max_new
        if (x.why == kEndPause && x.sampled < e[k].max_new) {
          if (on) on(k, o, r);
          ++x.sampled;
        }
        live[k] = 0, ending[k] = 0, x.fed = launched[k];
        continue;
      }
      const int32_t t = o.row[r].token;
      next_tok[k] = t;
      if (on) on(k, o, r);
      ++x.sampled;
      if (ctl_slot(o, e[k].slot)) stop(k, kEndCancel);
      else if (std::find(e[k].stop, e[k].stop + e[k].n_stop, t) != e[k].stop + e[k].n_stop) stop(k, kEndStop);
      else if (x.sampled >= e[k].max_new) stop(k, kEndLength);
      else if (ctl_pause(o)) stop(k, kEndPause);                // one that ends here ends, not pauses
      else if (no_ahead ? !may_run(k, launched[k]) : launched[k] <= x.sampled) stop(k, kEndContext);  // no room for its next step
    }
    if ((c.flags & kBatchSolo) && n > 1) {  // one session left decoding: it pauses, for the drafts
      int left = 0, k1 = -1;
      for (int k = 0; k < n; ++k)
        if (live[k] && !ending[k]) ++left, k1 = k;
      if (left == 1) stop(k1, kEndPause);
    }
    launch();
    g_t_launch.push_back(now_s());
  }
  m.use_slot(slot0);
  return end;
}

void bcast_tf(comm::Ring& ring, const Cmd& c, std::vector<BatchEntry>& e, std::vector<std::vector<int32_t>>& tokens,
              int rank) {
  if (rank != 0) e.assign(c.n, BatchEntry{}), tokens.assign(c.n, {});
  if (c.n < 1 || (int)e.size() != c.n || (int)tokens.size() != c.n) die("batch_tf: %d entries", c.n);
  bcast_payload(ring, e.data(), e.size() * sizeof(BatchEntry), rank);
  size_t total = 0;
  for (int k = 0; k < c.n; ++k) total += (size_t)std::max(0, e[k].max_new);
  std::vector<int32_t> all;
  if (rank == 0)
    for (const std::vector<int32_t>& t : tokens) all.insert(all.end(), t.begin(), t.end());
  else
    all.resize(total);
  if (all.size() != total) die("batch_tf: %zu tokens for %zu", all.size(), total);
  if (total) bcast_payload(ring, all.data(), total * 4, rank);
  if (rank != 0)
    for (int k = 0, off = 0; k < c.n; off += e[k].max_new, ++k)
      tokens[k].assign(all.begin() + off, all.begin() + off + std::max(0, e[k].max_new));
}

std::vector<float> batch_tf_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e,
                                 const std::vector<std::vector<int32_t>>& tokens, Watchdog& wd, const OnBatch& on,
                                 model::Sink* sink) {
  const int n = (int)e.size(), G = c.rows;
  const int gmax = getenv("DSGB10_TF_SESSROWS") ? model::kMaxRows : model::kMaxSessRows;  // exact: a test of long runs
  if (n < 1 || n > model::ops::kMaxSess || G < 1 || G > gmax || (int)tokens.size() != n)
    die("batch_tf: %d entries, %d rows of each per step (1..%d)", n, G, gmax);
  for (int k = 0; k < n; ++k)
    if (e[k].max_new < 0 || (int)tokens[k].size() != e[k].max_new || e[k].pos0 < 0 ||
        e[k].pos0 + e[k].max_new > e[k].limit)
      die("batch_tf: entry %d: %d tokens at %d, limit %d", k, e[k].max_new, e[k].pos0, e[k].limit);
  std::vector<int> fed(n, 0);
  std::vector<float> ms;
  for (;;) {
    model::Batch b;
    int ent[model::kMaxRows] = {};  // row r's entry
    bool any_last = false, any_near_end = false;
    for (int k = 0; k < n; ++k) {
      const int rows = std::min(G, e[k].max_new - fed[k]);
      if (rows <= 0) continue;
      if (b.R + rows > model::kMaxRows) die("batch_tf: a step of more than %d rows", model::kMaxRows);
      const int s = b.nsess++;
      b.sp[s] = e[k].sp;
      for (int i = 0; i < rows; ++i) {
        const int r = b.R++;
        b.tokens[r] = tokens[k][fed[k] + i];
        b.pos[r] = e[k].pos0 + fed[k] + i;
        b.slot[r] = e[k].slot;
        b.sess[r] = s;
        ent[r] = k;
      }
      fed[k] += rows;
      if (fed[k] == e[k].max_new) any_last = true;
      if (e[k].max_new - fed[k] < 128) any_near_end = true;
    }
    if (!b.R) break;
    uint32_t fl = (c.flags & model::kFlagNoHead) ? (any_last ? (c.flags & ~model::kFlagNoHead) : c.flags) : c.flags;
    if ((fl & model::kFlagSpecAccept) && !any_near_end) fl &= ~model::kFlagSpecAccept;
    b.flags = fl;
    b.sink = sink;
    wd.started = now_s();
    const model::SampleOut& o = m.wait(m.launch_batch(b));
    ms.push_back(m.last_gpu_ms());
    wd.started = 0;
    if (on)
      for (int r = 0; r < b.R; ++r) on(ent[r], o, r);
  }
  return ms;
}

void batch_prefill_packed(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e,
                          const std::vector<std::vector<int32_t>>& tokens, Watchdog& wd, const OnBatch& on) {
  const int n = (int)e.size();
  std::vector<int> slots(n), lens(n), pos0(n);
  std::vector<model::Sampling> sps(n);
  std::vector<int32_t> flat;
  size_t total = 0;
  for (int k = 0; k < n; ++k) total += tokens[k].size();
  flat.reserve(total);
  bool any_warm = false;
  for (int k = 0; k < n; ++k) {
    slots[k] = e[k].slot;
    lens[k] = (int)tokens[k].size();
    pos0[k] = e[k].pos0;
    if (e[k].pos0 > 0) any_warm = true;
    sps[k] = e[k].sp;
    flat.insert(flat.end(), tokens[k].begin(), tokens[k].end());
  }
  wd.started = now_s();
  const uint64_t step_n = m.prefill_batch(n, slots.data(), lens.data(), flat.data(), sps.data(),
                                          (c.flags & model::kFlagSpecAccept) != 0, any_warm ? pos0.data() : nullptr,
                                          (c.flags & model::kFlagPrefillCed) != 0);
  for (int k = 0; k < n; ++k)
    m.state_capture_last_hidden(e[k].handle, e[k].pos0 + lens[k], 1, k, e[k].slot);
  const model::SampleOut& o = m.wait(step_n);
  wd.started = 0;
  if (on)
    for (int k = 0; k < n; ++k) on(k, o, k);
}

// B3 (cmd.h): spec_loop's accounting per entry, over batch spec steps
std::vector<DecodeEnd> spec_batch_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e, Watchdog& wd,
                                       const OnBatch& on, SpecBatchStats* st, CopySrc* ext, int solo) {
  constexpr int kD = model::ops::kDrafts;
  g_t_wait.clear(), g_t_late.clear(), g_t_launch.clear();
  const int n = (int)e.size(), slot0 = m.slot();
  if (n < 1 || n > model::ops::kMaxSess || n > m.spec_batch_entries())
    die("spec batch: %d entries (the model takes %d)", n, m.spec_batch_entries());
  std::vector<DecodeEnd> end(n);
  SpecBatchStats stats;
  // per entry: the rows' bounds (spec_loop's pos_end and feed), live (not finished), ending (stopped, its
  // rows of one more step still to run: queued already (pend), or in the next step launched), the rows
  // of its next step as the last result chose them (nx), the drafts' rate, its history and snapshots
  std::vector<int> pos_end(n), feed(n), next_snap(n), F(n, 0), H(n, 0);
  std::vector<char> live(n, 1), ending(n, 0), pend(n, 0);
  std::vector<SpecRate> rate(n);
  std::vector<std::vector<int32_t>> toks(n);  // tok_0, tok_1, ..: positions pos0, pos0 + 1, ..
  struct Next {
    int rows = 1, pos0 = 0;
    int32_t tok[model::ops::kSessTok] = {};
  };
  std::vector<Next> nx(n);
  // copy drafts (server/copy.h): each entry's copy state (src[k], off: none), its rows in the newest step laid out
  // (run_rows: the one running), the steps launched (the windows' turn when more entries copy than a step has windows)
  const CopyKnobs& kn = CopyKnobs::get();
  const bool copy = kn.on && m.spec_copy();
  std::vector<CopySrc> own;
  std::vector<CopySrc*> src(n, nullptr);
  std::vector<int> run_rows(n, 1);
  int n_launch = 0;
  if (copy && ext) {
    src[0] = ext;
  } else if (copy) {
    own.resize(n);
    for (int k = 0; k < n; ++k)
      if (e[k].max_new >= 1 && e[k].pos0 < e[k].limit && copy_init(m, e[k].slot, e[k].pos0, e[k].token, own[k])) src[k] = &own[k];
  }
  std::vector<int> pin;
  for (const int32_t h : c.live)
    if (h > 0) pin.push_back(h);
  for (int k = 0; k < n; ++k) {
    const BatchEntry& x = e[k];
    DecodeEnd& d = end[k];
    d.written = x.pos0;
    d.spec_tok = x.spec_tok, d.spec_ms = x.spec_ms;
    rate[k] = SpecRate{x.spec_tok, x.spec_ms};
    pos_end[k] = (int)std::min<int64_t>(x.limit, (int64_t)x.pos0 + x.max_new);
    feed[k] = std::min(pos_end[k], x.limit - 1);
    toks[k].push_back(x.token);
    nx[k].pos0 = x.pos0, nx[k].tok[0] = x.token;
    next_snap[k] = x.snap_every > 0 ? (x.pos0 / x.snap_every + 1) * x.snap_every : INT32_MAX;
    if (x.handle >= 0) {
      pin.push_back(x.handle);
      if (copy && kn.sam) copy_slot_handle(x.slot, x.handle);
    }
    if (x.max_new < 1 || x.pos0 >= x.limit) live[k] = 0, d.why = x.max_new < 1 ? kEndLength : kEndContext;
  }
  m.state_pin(pin);  // the sessions' stored state, while snapshots make room
  for (int k = 0; k < n; ++k) m.guard_seed(e[k].slot, e[k].pos0, e[k].token, e[k].guard);  // fq
  // entry k's window snapshots up to kv_end (positions below it hold its history's KV; the ring holds
  // s - 128 .. s - 1), in its slot
  auto snaps = [&](int k, int kv_end) {
    for (; next_snap[k] <= kv_end; next_snap[k] += e[k].snap_every)
      if (e[k].handle >= 0 && next_snap[k] > e[k].pos0 && next_snap[k] >= 128) {
        m.use_slot(e[k].slot);
        m.state_snap(e[k].handle, next_snap[k]);
      }
  };
  // entry k is done: positions [pos0, kv_end) hold its history's KV
  auto finish = [&](int k, int kv_end) {
    live[k] = 0, ending[k] = 0, pend[k] = 0;
    end[k].fed = kv_end - e[k].pos0;
    end[k].last = toks[k][end[k].fed - 1];
  };
  struct Step {
    uint64_t id = 0;
    bool late = false;  // a verify step whose Engram lookups wait for its rows (engram_late_rows)
    char on[model::ops::kMaxSess] = {};
    bool copy = false;                     // copy drafts: it carries windows
    int rows[model::ops::kMaxSess] = {};   // each entry's rows as the host laid them out (0: not laid out)
    int ncopy[model::ops::kMaxSess] = {};  // of them, drafts from a copy window
    int launch_S = 0;                      // active session count at launch (for active-S EMA)
    int adapt_blk_used = 0;                // Wave 36B-5: max dynamic DSpark block depth for d.written bound
    bool ema_eligible = false;             // true when step has no KV-only retirees, copy windows, or 1-row bootstrap
    std::vector<int32_t> rec_in_tok;       // DSGB10_SKELETON_SAM: step input tokens for TargetLogitRecycler
    int rec_row0[model::ops::kMaxSess] = {};
    int rec_rows[model::ops::kMaxSess] = {};
  };
  std::deque<Step> q;  // launched, not yet waited for: the one running, then the one queued behind it
  auto on_now = [&](int k) { return live[k] && !(ending[k] && pend[k]); };
  // a verify step's rows, as the device lays them out (the entries on in order, each its nx), for its
  // Engram lookups: once the step before it has reported (nx), and before it is waited for
  auto late_rows = [&](Step& s) {
    int32_t t[model::kMaxRows], p[model::kMaxRows], sl[model::kMaxRows];
    int R = 0;
    if (s.copy) {  // the device's layout with the windows (spec_batch.h), by the same function
      static thread_local model::ops::SpecState ss[model::ops::kMaxSess];
      static thread_local model::ops::StepIn d;
      for (int k = 0; k < n; ++k) {
        ss[k].next_rows = nx[k].rows, ss[k].next_pos0 = nx[k].pos0;
        std::copy(nx[k].tok, nx[k].tok + model::ops::kSessTok, ss[k].next_tok);
      }
      R = m.spec_layout(s.id, ss, &d, s.ncopy);
      for (int r = 0; r < R; ++r) {
        const int k = d.sess[r];
        if (k < 0 || k >= n || !s.on[k]) die("spec batch: a copy step's row %d is entry %d's", r, k);
        t[r] = d.tokens[r], p[r] = d.pos[r], sl[r] = e[k].slot;
        ++s.rows[k];
      }
      for (int k = 0; k < n; ++k)
        if (s.on[k]) run_rows[k] = s.rows[k];
      if (copy && kn.sam && kn.sam_recycle) {
        s.rec_in_tok.assign(t, t + R);
        int roff = 0;
        for (int k = 0; k < n; ++k) {
          s.rec_row0[k] = roff;
          s.rec_rows[k] = s.rows[k];
          roff += s.rows[k];
        }
      }
      m.engram_late_rows(R, t, p, sl);
      s.late = false;
      return;
    }
    for (int k = 0; k < n; ++k)
      if (s.on[k]) run_rows[k] = s.rows[k] = nx[k].rows;
    for (int k = 0; k < n; ++k) {
      if (!s.on[k]) continue;
      if (nx[k].rows < 1 || nx[k].rows > model::ops::kSessTok || R + nx[k].rows > model::kMaxRows)
        die("spec batch: entry %d brings %d rows to a step of %d", k, nx[k].rows, R);
      for (int j = 0; j < nx[k].rows; ++j, ++R) t[R] = nx[k].tok[j], p[R] = nx[k].pos0 + j, sl[R] = e[k].slot;
    }
    if (copy && kn.sam && kn.sam_recycle) {
      s.rec_in_tok.assign(t, t + R);
      int roff = 0;
      for (int k = 0; k < n; ++k) {
        s.rec_row0[k] = roff;
        s.rec_rows[k] = s.on[k] ? s.rows[k] : 0;
        roff += s.rec_rows[k];
      }
    }
    m.engram_late_rows(R, t, p, sl);
    s.late = false;
  };
  // A launch: the entries on (live, or ending with their rows still to run), each with the drafts' cap
  // by their count; the first step given (one row per entry), the others verify steps (the rows the step
  // before chose), bound by their rows' last position at most: queued ahead, every draft of the step
  // before accepted and kD more rows after them.
  // Active-S deterministic rate EMA for DSGB10_BATCH_ALLOC_V7 (default local per batch loop to avoid
  // cross-workload contamination between e.g. PR26 d8 and C8 prose; DSGB10_BATCH_EMA_PERSIST=1 for persistent).
  static const bool ema_persist =
      std::getenv("DSGB10_BATCH_EMA_PERSIST") && std::atoi(std::getenv("DSGB10_BATCH_EMA_PERSIST")) != 0;
  static double g_btok[model::ops::kMaxSess + 1] = {};
  static double g_bms[model::ops::kMaxSess + 1] = {};
  double l_btok[model::ops::kMaxSess + 1] = {};
  double l_bms[model::ops::kMaxSess + 1] = {};
  double* const btok_arr = ema_persist ? g_btok : l_btok;
  double* const bms_arr = ema_persist ? g_bms : l_bms;
  static const bool adapt_blk_on =
      std::getenv("DSGB10_BATCH_ADAPT_BLK") && std::atoi(std::getenv("DSGB10_BATCH_ADAPT_BLK")) > 0;
  static AdaptRunScore g_adapt_rs[model::ops::kMaxSess];
  if (adapt_blk_on) {
    for (int k = 0; k < n; ++k) {
      const int sl = e[k].slot;
      if (sl >= 0 && sl < model::ops::kMaxSess) g_adapt_rs[sl].sync_pos(e[k].pos0);
    }
  }
  auto launch = [&](bool given, bool ahead) {
    model::SpecBatch b;
    Step s;
    int S = 0, act_live = 0, bound = 0, lim = INT32_MAX;
    for (int k = 0; k < n; ++k) {
      if (on_now(k)) {
        ++S;
        if (!ending[k]) ++act_live;
      }
    }
    // night T2/T4 (DSGB10_BUDGET=1): every entry may draft up to the rows left after one per entry, and the
    // device's gate keeps the step within kMaxRows by survival across the entries (lossless)
    static const bool budget = getenv("DSGB10_BUDGET") && atoi(getenv("DSGB10_BUDGET")) > 0;
    // wide64: with DSGB10_WIDE (the model's spec_batch_rows() > 16), steps of at least DSGB10_WIDE_S entries (6) may
    // reach those rows; fewer entries keep the 16-row steps
    static const int wide_s = getenv("DSGB10_WIDE_S") ? atoi(getenv("DSGB10_WIDE_S")) : 6;
    const int rows_cap = S >= wide_s ? m.spec_batch_rows() : model::kDecodeRows;
    const int kDb = dspark::draft_rows_batch();  // blk7: the batch passes' rows
    const int cap = !S ? 0 : budget ? std::min({kDb, c.spec_drafts, rows_cap - S})
                                    : std::min({kDb, c.spec_drafts, (rows_cap - S) / S});
    int cap_k[model::ops::kMaxSess];
    int step_max_blk = kDb;
    for (int k = 0; k < n; ++k) cap_k[k] = cap;
    if (adapt_blk_on && S >= 2 && S <= 16 && c.spec_drafts >= AdaptRunScore::kMidBlk) {
      const int row_lim_k = budget ? std::max(0, rows_cap - S) : std::max(0, (rows_cap - S) / S);
      const bool fits7 = (S * AdaptRunScore::kLongBlk <= 128) && (AdaptRunScore::kLongBlk <= row_lim_k) &&
                         (budget || S * (AdaptRunScore::kLongBlk + 1) <= rows_cap);
      if (S < 8) {
        // C=2..7: promote high-accept individual slots (score > 3.0) to K=7.
        for (int k = 0; k < n; ++k) {
          if (!on_now(k) || ending[k]) continue;
          const int sl = e[k].slot;
          const float sc = (sl >= 0 && sl < model::ops::kMaxSess) ? g_adapt_rs[sl].value : AdaptRunScore::kStartScore;
          if (fits7 && sc > AdaptRunScore::kLongScore && cap >= AdaptRunScore::kMidBlk) {
            cap_k[k] = std::min(AdaptRunScore::kLongBlk, row_lim_k);
            step_max_blk = std::max(step_max_blk, cap_k[k]);
          }
        }
      } else {
        // C=8..16: choose one shared block blk in {3, 5, 7} from active batch mean_score.
        float sum_sc = 0.f;
        int cnt_sc = 0;
        for (int k = 0; k < n; ++k) {
          if (!on_now(k) || ending[k]) continue;
          const int sl = e[k].slot;
          sum_sc += (sl >= 0 && sl < model::ops::kMaxSess) ? g_adapt_rs[sl].value : AdaptRunScore::kStartScore;
          ++cnt_sc;
        }
        const float mean_sc = cnt_sc > 0 ? (sum_sc / (float)cnt_sc) : AdaptRunScore::kStartScore;
        int blk = AdaptRunScore::kShortBlk;
        if (mean_sc > AdaptRunScore::kLongScore && fits7) {
          blk = AdaptRunScore::kLongBlk;
        } else if (mean_sc > AdaptRunScore::kMidScore && S * AdaptRunScore::kMidBlk <= 128) {
          blk = AdaptRunScore::kMidBlk;
        }
        const int eff_blk = std::min(blk, row_lim_k);
        for (int k = 0; k < n; ++k) cap_k[k] = eff_blk;
        step_max_blk = eff_blk;
      }
    }
    s.adapt_blk_used = step_max_blk;
    b.budget = budget ? rows_cap : 0;
    b.n = n;
    b.cfg.max_drafts = std::max(0, std::min(kD, std::max(c.spec_drafts, step_max_blk)));
    b.cfg.gate = c.spec_gate;
    std::copy(c.spec_row_ms, c.spec_row_ms + kD + 1, b.cfg.step_ms);
    // Unified nonlinear V7 batch allocator (DSGB10_BATCH_ALLOC_V7: 0=baseline [default], 1=Dinkelbach, 2=Myopic).
    static const int alloc_v7 = std::getenv("DSGB10_BATCH_ALLOC_V7") ? std::atoi(std::getenv("DSGB10_BATCH_ALLOC_V7")) : 0;
    static const double batch_lam_scale =
        std::getenv("DSGB10_BATCH_LAM_SCALE") ? std::atof(std::getenv("DSGB10_BATCH_LAM_SCALE")) : 1.0;
    if (alloc_v7 > 0 && budget && S >= 2 && !(c.spec_thresh >= 0.f)) {
      const int S_idx = std::clamp(S, 1, (int)model::ops::kMaxSess);
      const double btok_s = btok_arr[S_idx];
      const double bms_s = bms_arr[S_idx];
      const int r_seed = std::min(rows_cap, std::max(S_idx, S_idx * 2));
      const int b_seed = model::ops::spec_body(r_seed) + 1;
      const double init_ms = (double)model::batch_cost_us(S_idx, b_seed) / 1000.0;
      const double cur_lam = bms_s > 0.0 ? (btok_s / bms_s) : ((S_idx * 1.6) / std::max(1.0, init_ms));
      const double lam_eff = std::clamp(cur_lam * batch_lam_scale, 0.02, 1.20);
      b.global_r16 = (alloc_v7 == 2) ? 1 : 2;  // 2=Dinkelbach (default when V7=1), 1=Myopic (when V7=2)
      b.lambda_q = (uint32_t)(lam_eff * 1000000.0 + 0.5);
      b.allowed_mask = model::batch_allowed_mask(S_idx, rows_cap, model::batch_max_step_us(S_idx));
      model::fill_batch_cost_us(S_idx, b.cost_us);
    }
    static const bool relax_batch_on = getenv("DSGB10_RELAX_BATCH") && atoi(getenv("DSGB10_RELAX_BATCH")) > 0;
    static const float relax_bthresh = [] {
      const char* v = getenv("DSGB10_RELAX_BATCH_THRESH");
      return v ? (float)atof(v) : -1.f;
    }();
    static const float relax_bmaxt = [] {
      const char* v = getenv("DSGB10_RELAX_MAXT");
      return v && atof(v) > 0. ? (float)atof(v) : 0.f;
    }();
    static const float wide_thresh = [] {
      const char* v = getenv("DSGB10_WIDE_THRESH");
      return v ? (float)atof(v) : -1.f;
    }();
    for (int k = 0; k < n; ++k) {
      b.on[k] = s.on[k] = on_now(k) ? 1 : 0;
      b.slot[k] = e[k].slot, b.sp[k] = e[k].sp, b.cap[k] = cap_k[k], b.pos_end[k] = pos_end[k];
      b.token[k] = nx[k].tok[0], b.pos0[k] = nx[k].pos0;
      b.cfg.pos_end = std::max(b.cfg.pos_end, pos_end[k]);
      if (!b.on[k]) continue;
      const bool rb_ok = relax_batch_on && relax_bthresh >= 0.f &&
                         (!(e[k].sp.temperature > 0.f) || (relax_bmaxt > 0.f && e[k].sp.temperature <= relax_bmaxt));
      float th = rb_ok ? relax_bthresh : rate[k].thresh(c);
      if (!rb_ok && S >= wide_s && wide_thresh >= 0.f) th = std::min(th, wide_thresh);
      b.thresh[k] = th;
      end[k].gate(b.thresh[k]);
      bound = std::max(bound, ahead ? nx[k].pos0 + run_rows[k] + kD : nx[k].pos0 + nx[k].rows - 1);
      lim = std::min(lim, e[k].limit);
      if (ending[k]) pend[k] = 1;
    }
    // copy drafts: a window for each entry whose reply repeats a source (at most kCopyWin a step, in turns). Its
    // first token is the entry's last real one (nx's, at nx.pos0); then what the source predicts after it: the rows
    // of the step running (run_rows: all may be accepted) and this step's drafts.
    if (copy && !given && (S == 1 || kn.shared > 0)) {  // DSGB10_COPY_SHARED=0 keeps shared steps as they are
      int cand[model::ops::kMaxSess], nc = 0;
      for (int j = 0; j < n; ++j) {
        const int k = (j + n_launch) % n;
        if (b.on[k] && !ending[k] && src[k] && src[k]->ready(kn.match) && (ext || end[k].sampled >= kn.mintok)) cand[nc++] = k;
      }
      nc = std::min(nc, (int)model::ops::kCopyWin);
      const int rows_all = std::min(S == 1 ? kn.rows : kn.shared, m.spec_batch_rows());
      b.copy_cap = rows_all;
      int off = 0, nw = 0;
      for (int j = 0; j < nc; ++j) {
        const int k = cand[j];
        const int width = std::min(src[k]->width, std::max(1, (rows_all - S) / nc));
        const int a = ahead ? run_rows[k] : 0;
        const int room = model::ops::kCopyTok / nc;
        const int want = std::min(1 + a + width, room);
        b.copy_tok[off] = nx[k].tok[0];
        const int got = 1 + src[k]->window(b.copy_tok + off + 1, want - 1);
        if (got < 2 + a) continue;  // nothing past the step running
        b.copy[nw++] = model::ops::CopyWin{k, nx[k].pos0, off, got, width, kn.mode};
        off += got;
        bound = std::max(bound, nx[k].pos0 + a + width);
      }
      for (int w = nw; w < model::ops::kCopyWin; ++w) b.copy[w].ent = -1, b.copy[w].n = 0;
      b.copy_on = s.copy = nw > 0;
    }
    ++n_launch;
    b.pos_bound = std::min(bound, lim - 1);
    if (given && copy && kn.sam && kn.sam_recycle) {
      s.rec_in_tok.reserve(n);
      for (int k = 0; k < n; ++k) {
        s.rec_row0[k] = (int)s.rec_in_tok.size();
        if (s.on[k]) {
          s.rec_rows[k] = 1;
          s.rec_in_tok.push_back(nx[k].tok[0]);
        }
      }
    }
    s.id = given ? m.launch_spec_batch(b) : m.launch_verify_batch(b);
    s.launch_S = S;
    s.ema_eligible = !given && !s.copy && (act_live == S) && S >= 2;
    s.late = !given;  // a given step's rows are the host's: launch_spec_batch looked them up
    q.push_back(s);
  };
  // the next step may be queued before the one running ends when every entry decoding fits it: its
  // rows start at most where the running step's end (every draft accepted), at or below feed
  auto fits = [&] {
    int any = 0;
    for (int k = 0; k < n; ++k) {
      if (!live[k] || ending[k]) continue;
      if (nx[k].pos0 + run_rows[k] > feed[k]) return false;
      ++any;
    }
    return any > 0;
  };
  bool any_live = false;
  for (int k = 0; k < n; ++k) any_live |= live[k] != 0;
  if (any_live) {
    launch(true, false);
    if (c.ahead && fits()) launch(false, true);
  }
  uint64_t prev_id = 0;
  int prev_R = 0;
  bool sw_exit = false;  // copy drafts: the entry leaves for the speculative loop after the step queued
  for (int i = 0; !q.empty(); ++i) {
    const Step s = q.front();
    q.pop_front();
    wd.started = now_s();
    model::engram_draft_pf_wait_pump(s.id);
    const model::SampleOut& o = m.wait(s.id);
    wd.started = 0;
    g_t_wait.push_back(now_s());
    {  // fq (DSGB10_BSTEP_LOG=FILE, measurement only): each entry's rows of the step: its inputs (the step before's
       // choice), outputs and what was emitted
      static FILE* const bl = [] {
        const char* v = getenv("DSGB10_BSTEP_LOG");
        return v && *v ? std::fopen(v, "a") : (FILE*)nullptr;
      }();
      if (bl) {
        for (int k = 0; k < n; ++k) {
          if (!s.on[k]) continue;
          const int p0 = o.sess_pos0[k], sr = o.sess_step_rows[k], er = o.sess_rows[k], r0 = o.sess_row0[k];
          std::fprintf(bl, "%d %d slot=%d h=%d R=%d p0=%d r0=%d sr=%d er=%d cp=%d inp=%d in=", i, k, e[k].slot, e[k].handle,
                       o.step_rows, p0, r0, sr, er, (int)s.copy, nx[k].pos0);
          for (int j = 0; j < std::min(nx[k].rows, (int)model::ops::kSessTok); ++j) std::fprintf(bl, "%s%d", j ? "," : "", nx[k].tok[j]);
          std::fprintf(bl, " out=");
          for (int j = 0; j < sr && r0 + j < model::kMaxRows; ++j) std::fprintf(bl, "%s%d", j ? "," : "", o.row[r0 + j].token);
          std::fprintf(bl, "\n");
        }
        std::fflush(bl);
      }
    }
    for (int k = 0; k < n; ++k) {  // each entry's next rows, the device's choice
      if (!s.on[k]) continue;
      nx[k].rows = o.next_srows[k], nx[k].pos0 = o.next_spos0[k];
      std::copy(o.next_stok[k], o.next_stok[k] + model::ops::kSessTok, nx[k].tok);
    }
    if (!q.empty() && q.front().late) late_rows(q.front());  // the step queued ahead: its rows are known now
    g_t_late.push_back(now_s());
    if (i > 4)  // the step before (done; past the graphs' captures): its GPU time by its rows
      stats.gpu_ms[std::min(prev_R, model::kMaxRows)] += m.gpu_ms(prev_id), ++stats.gpu_n[std::min(prev_R, model::kMaxRows)];
    prev_id = s.id, prev_R = o.step_rows;
    ++stats.steps, stats.rows += o.step_rows;
    if (s.ema_eligible && s.launch_S >= 2) {
      int act_s = 0, step_emit = 0;
      for (int k = 0; k < n; ++k)
        if (s.on[k] && !ending[k]) ++act_s, step_emit += o.sess_rows[k];
      if (act_s == s.launch_S && o.step_rows >= 1 && o.step_rows <= model::kMaxRows) {
        const int S_idx = std::clamp(act_s, 1, (int)model::ops::kMaxSess);
        const int b_idx = model::ops::spec_body(o.step_rows) + 1;
        const double est_ms = (double)model::batch_cost_us(S_idx, b_idx) / 1000.0;
        double& btok_s = btok_arr[S_idx];
        double& bms_s = bms_arr[S_idx];
        if (bms_s == 0.0) {
          btok_s = (double)step_emit;
          bms_s = est_ms;
        } else {
          constexpr double a = 1.0 / 12.0;
          btok_s += a * ((double)step_emit - btok_s);
          bms_s += a * (est_ms - bms_s);
        }
      }
    }
    for (int k = 0; k < n; ++k) {
      if (!s.on[k]) continue;
      DecodeEnd& d = end[k];
      const int p0 = o.sess_pos0[k], sr = o.sess_step_rows[k], er = o.sess_rows[k], r0 = o.sess_row0[k];
      if (sr < 1 || er < 1 || er > sr || r0 < 0 || r0 + sr > o.step_rows)
        die("spec batch: entry %d: rows %d (%d emitted) from row %d of %d", k, sr, er, r0, o.step_rows);
      if (s.copy && s.rows[k] && s.rows[k] != sr)  // the host's layout is the device's (the Engram lookups were the rows')
        die("spec batch: entry %d: %d rows on the device, %d laid out here (%d from a copy window)", k, sr, s.rows[k],
            s.ncopy[k]);
      const int eff_db = std::max(dspark::draft_rows_batch(), s.adapt_blk_used);
      d.written = std::max(d.written, p0 + std::max(sr, er + eff_db));  // blk7 / adapt_blk
      if (ending[k]) {  // its rows behind its end: their KV counts, their tokens do not
        snaps(k, H[k] + 1);
        finish(k, H[k] + 1);
        continue;
      }
      if (i > 0) {
        ++d.vsteps, d.verified += sr - 1, d.accepted += er - 1;
        ++d.rows_hist[std::min(sr - 1, kD)];
      }
      if (s.ncopy[k] > 0) {  // a copy step: its width from here on; the drafts' rate is the draft module's alone
        src[k]->copied(sr - 1, er - 1, std::max(1, std::min(kn.rows, m.spec_batch_rows()) - 1));
        ++d.copy_steps, d.copy_rows += sr - 1, d.copy_acc += er - 1;
      } else {
        rate[k].add(c, er, sr);
        if (adapt_blk_on && i > 0) {
          const int sl = e[k].slot;
          if (sl >= 0 && sl < model::ops::kMaxSess) g_adapt_rs[sl].observe(sr - 1, er - 1, nx[k].pos0);
        }
        if (src[k]) ++src[k]->idle;
      }
      d.spec_tok = rate[k].tok, d.spec_ms = rate[k].ms;
      if (src[k] && kn.sam && kn.sam_recycle && s.rec_rows[k] == sr &&
          s.rec_row0[k] + sr <= (int)s.rec_in_tok.size()) {
        const int in0 = s.rec_row0[k];
        for (int j = 0; j < sr; ++j) {
          int32_t prev_t = -1;
          if (j == 0) {
            if (src[k]->tail.size() >= 2 && src[k]->tail.back() == s.rec_in_tok[in0])
              prev_t = src[k]->tail[src[k]->tail.size() - 2];
          } else {
            prev_t = s.rec_in_tok[in0 + j - 1];
          }
          const int r = r0 + j;
          src[k]->record_target_row(prev_t, s.rec_in_tok[in0 + j], o.row[r].token, o.row[r].logprob,
                                    o.n_top, o.top_id[r], o.top_lp[r], o.row[r].flags);
        }
      }
      // the tokens it emits, until a stop
      bool stop = false;
      int u = 0;
      for (int j = 0; j < er && !stop; ++j) {
        const int r = r0 + j;
        const int32_t t = o.row[r].token;
        if (on) on(k, o, r);
        ++d.sampled, ++u, ++stats.emitted;
        toks[k].push_back(t);
        if (src[k]) src[k]->feed(t);
        if (solo ? ctl_any(o) : ctl_slot(o, e[k].slot)) stop = true, d.why = kEndCancel;
        for (int q2 = 0; !stop && q2 < e[k].n_stop; ++q2)
          if (t == e[k].stop[q2]) stop = true, d.why = kEndStop;
        if (!stop && d.sampled >= e[k].max_new) stop = true, d.why = kEndLength;
      }
      if (!stop && ctl_pause(o)) stop = true, d.why = kEndPause;
      if (!stop && nx[k].pos0 >= pos_end[k]) stop = true, d.why = kEndContext;
      // positions p0 .. F hold their final KV; the history now ends at H
      F[k] = p0 + er - 1, H[k] = p0 + u;
      if (!stop) {
        snaps(k, H[k]);
        continue;
      }
      ending[k] = 1;
      if (!q.empty() && q.front().on[k]) {  // its rows in the step queued still run: the KV of its last token too
        pend[k] = 1;
      } else if (H[k] > F[k] && H[k] <= feed[k] && d.why != kEndPause) {  // the next step launched feeds its last token
        pend[k] = 0;
      } else {
        const int kv_end = H[k] <= F[k] ? H[k] + 1 : F[k] + 1;
        snaps(k, kv_end);
        finish(k, kv_end);
      }
    }
    // copy drafts, one request alone (decode_loop): `solo` steps without a copy, and no source in sight: it goes on
    // in the speculative loop
    // copy drafts (DSGB10_COPY_SW): a visit that has not had kn.enter copied tokens accepted leaves at its first step without
    // a copy; and the change waits for the step queued (its tokens count), then ends with nothing queued
    bool sw_now = solo > 0 && n == 1 && live[0] && !ending[0] && src[0] && !src[0]->ready(kn.match) &&
                  src[0]->idle >= (kn.sw && src[0]->acc - src[0]->visit0 < kn.enter ? 1 : solo);
    sw_exit = false;
    if (sw_now && kn.sw && !q.empty() && q.front().on[0]) sw_exit = true, sw_now = false;
    if (sw_now) {
      end[0].why = kEndSwitch;
      ending[0] = 1;
      if (!q.empty() && q.front().on[0]) {
        pend[0] = 1;
      } else {
        const int kv_end = H[0] <= F[0] ? H[0] + 1 : F[0] + 1;
        snaps(0, kv_end);
        finish(0, kv_end);
      }
    }
    if ((c.flags & kBatchSolo) && n > 1) {  // one entry left decoding: it pauses, to go on alone
      int left = 0, k1 = -1;
      for (int k = 0; k < n; ++k)
        if (live[k] && !ending[k]) ++left, k1 = k;
      if (left == 1) {
        end[k1].why = kEndPause;
        ending[k1] = 1;
        if (!q.empty() && q.front().on[k1]) {
          pend[k1] = 1;
        } else {
          const int kv_end = H[k1] <= F[k1] ? H[k1] + 1 : F[k1] + 1;
          snaps(k1, kv_end);
          finish(k1, kv_end);
        }
      }
    }
    bool any = false;
    for (int k = 0; k < n; ++k) any |= on_now(k);
    if (q.empty() && any) {  // not queued ahead: the rows are known now, its lookups go at once
      launch(false, false);
      late_rows(q.back());
    }
    if (c.ahead && !sw_exit && q.size() == 1 && fits()) launch(false, true);
    g_t_launch.push_back(now_s());
  }
  m.use_slot(slot0);
  if (st) *st = stats;
  if (copy && kn.log && on && !solo)
    for (int k = 0; k < n; ++k)
      if (src[k] && src[k]->steps)
        std::fprintf(stderr, "copy: entry %d of %d (slot %d): %d tokens, %d copy steps (%d whole), %d drafts, %d accepted\n",
                     k, n, e[k].slot, end[k].sampled, src[k]->steps, src[k]->whole, src[k]->rows, src[k]->acc);
  return end;
}

void follow(model::Model& m, comm::Ring& ring, Watchdog& wd, int rank) {
  bool prof = false;
  int32_t sampled[model::kMaxRows];
  for (;;) {
    const Cmd c = bcast(ring, Cmd{});
    if (c.op == kCmdStop) break;
    NVTX_RANGE("cmd %d pos0 %d rows %d n %d", c.op, c.pos0, c.rows, c.n);
    if ((c.flags & model::kFlagProfile) && !prof) {
      CUDA_CHECK(cudaProfilerStart());
      prof = true;
    }
    apply_ops(m, c);         // first, whatever the command
    (void)m.state_evicted();  // rank 0's server keeps track of the sessions
    if (c.op == kCmdStep) {
      wd.started = now_s();
      m.step(to_ctl(c), sampled, nullptr);
      wd.started = 0;
    } else if (c.op == kCmdDecode) {
      decode_loop(m, c, wd, nullptr);
    } else if (c.op == kCmdBatch || c.op == kCmdSpecBatch) {
      std::vector<BatchEntry> e(c.n);
      bcast_payload(ring, e.data(), e.size() * sizeof(BatchEntry), rank);
      if (c.op == kCmdSpecBatch) spec_batch_loop(m, c, e, wd, nullptr);
      else batch_loop(m, c, e, wd, nullptr);
    } else if (c.op == kCmdBatchTf) {
      std::vector<BatchEntry> e;
      std::vector<std::vector<int32_t>> t;
      bcast_tf(ring, c, e, t, rank);
      batch_tf_loop(m, c, e, t, wd, nullptr);
    } else if (c.op == kCmdBatchPrefill) {
      std::vector<BatchEntry> e;
      std::vector<std::vector<int32_t>> t;
      bcast_tf(ring, c, e, t, rank);
      batch_prefill_packed(m, c, e, t, wd, nullptr);
    } else if (c.op == kCmdTokens) {
      std::vector<int32_t> t(c.n);
      bcast_payload(ring, t.data(), t.size() * 4, rank);
      if (c.delta) {  // copy drafts (DSGB10_COPY_DELTA): this rank's history below pos0 is rank 0's, or the matchers part
        const std::vector<int32_t>& hh = m.history(c.slot);
        if ((int)hh.size() < c.pos0 || copy_hist_hash(hh.data(), c.pos0) != c.hist_hash)
          die("copy delta: rank %d's history of slot %d (%zu tokens) is not rank 0's below %d", rank, c.slot, hh.size(),
              c.pos0);
      }
      m.set_tokens(c.pos0, c.n, t.data());
      std::vector<int32_t> pr(std::max(0, c.n_pred));  // copy drafts: the request's prediction
      if (c.n_pred > 0) bcast_payload(ring, pr.data(), pr.size() * 4, rank);
      set_prediction(m.slot(), pr.data(), (int)pr.size());
    } else if (c.op == kCmdImages) {
      if (c.n <= 0) {
        m.set_images(0, nullptr, nullptr, nullptr);
      } else {
        std::vector<int32_t> lh(2 * c.n);
        bcast_payload(ring, lh.data(), lh.size() * 4, rank);
        size_t rows = 0;
        for (int i = 0; i < c.n; ++i) rows += lh[c.n + i] - lh[i];
        std::vector<uint16_t> img(rows * 5120);
        bcast_payload(ring, img.data(), img.size() * 2, rank);
        m.set_images(c.n, lh.data(), lh.data() + c.n, img.data());
      }
    } else if (c.op == kCmdPrefill) {
      wd.started = now_s();
      const uint64_t n = run_prefill(m, c);
      if (n != ~0ull) m.wait(n);
      m.drain();
      wd.started = 0;
    } else if (c.op == kCmdRows) {
      wd.started = now_s();
      m.wait(run_rows(m, c));
      wd.started = 0;
    } else if (c.op == kCmdSampleHidden) {
      wd.started = now_s();
      m.wait(m.launch_sample_hidden(c.pos0, c.tokens[0], c.sp, c.handle));
      wd.started = 0;
    } else if (c.op != kCmdState) {
      die("rank %d: unknown command %d", rank, c.op);
    }
  }
  if (prof) CUDA_CHECK(cudaProfilerStop());
}

}  // namespace srv
