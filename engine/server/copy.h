// Copy drafts' host side (docs/copy.md): when a reply repeats text that is already in the prompt (a file rewrite, an
// edit, an agent echoing code) or in the client's `prediction`, the tokens that followed the same text there are
// offered to the verify step as drafts (model::ops::CopyWin). Every draft is verified by the model as the draft
// module's are, so they change which rows a step runs, never a token. Host-only and deterministic: every rank runs
// the same matcher over the same tokens and so writes the same StepIn.
//
// Knobs (environment, read once; the same on every rank). DSGB10_COPY=1 turns the feature on; unset or 0: nothing
// below is used and the engine's steps are the ones of before.
//   DSGB10_COPY_ROWS=R     rows of a step, at most, when one request decodes and copies (default 16: the decode
//                          kernels' steps; past 16 the step runs the wide body, whose rows differ from theirs by ulps)
//   DSGB10_COPY_SHARED=R   the same when several requests share the step (default: COPY_ROWS)
//   DSGB10_COPY_MATCH=M    tokens that must match before a copy is offered (default 8)
//   DSGB10_COPY_N0=N       drafts of the first copy step (default 15); each copy accepted whole doubles it (+1)
//   DSGB10_COPY_RESET=0|1  after a rejected copy: back to N0 (0, default) or half the width (1)
//   DSGB10_COPY_MODE=0|1   1: only when the draft module's own gated drafts agree with the copy
//   DSGB10_COPY_ENTER=M    one request alone: matched tokens that move it to copy steps (default 16)
//   DSGB10_COPY_EXIT=S     one request alone: steps without a copy that move it back (default 24)
//   DSGB10_COPY_BACKOFF=0|1 1 (default): every copy in a row that was not accepted whole doubles the match the next
//                          one needs (up to 8x); a copy accepted whole resets it. Text that only half repeats a
//                          source (numbered lines, reformatted code) then stops paying for rejected rows.
//   DSGB10_COPY_MINTOK=N   a reply's first N tokens never copy (default 0): short tool-call turns stay in the
//                          speculative loop and pay for no change of step kind
//   DSGB10_COPY_SW=1       copy drafts (docs/copy.md), one request alone: (a) a change of step kind waits for the step
//                          already queued and uses its tokens, and feeds no token twice (before: the queued step's
//                          tokens were dropped and one more step fed the last token); (b) a visit to copy steps that
//                          has not yet had COPY_ENTER copied tokens accepted ends at its first step without a copy
//                          (a productive one after COPY_EXIT such steps, as before); (c) every visit that ends
//                          unproductive doubles the match the next one needs (up to 8x), a productive one resets it.
//                          0 (default): the behaviour of before
//   DSGB10_COPY_DELTA=1    copy drafts: a request's prompt goes to the other ranks from the first token their history of
//                          the slot does not hold already (at most 3 before the restart point, as without copy
//                          drafts), with a hash of what is not sent; 0 (default): from position 0
//   DSGB10_COPY_LOG=1      a line per request on rank 0's stderr
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "skeleton_sam.hpp"
#include "tage_ras.hpp"  // WAVE36B_C1_PLD_TAGE_RAS_COPY_H_V1

namespace srv {

struct CopyKnobs {
  int on = 0, rows = 16, shared = 16, match = 8, n0 = 15, reset = 0, mode = 0, enter = 16, exit = 24, log = 0, backoff = 1;
  int mintok = 0;
  int sw = 0, delta = 0;  // copy drafts
  int sam = 0, sam_recycle = 1, sam_max_hist = 131072;  // DSGB10_SKELETON_SAM (opt-in, default 0)
  // Wave 36B: Instant C1_PLD (match >= 6) + Grace L3 TAGE_RAS + Post-DSpark Tail Chaining (opt-in, 0-ULP)
  int c1_pld = 0, c1_pld_match = 6, c1_pld_min_cont = 3;
  int tage_ras = 0, tage_ras_min_cont = 3, tage_ras_warm = 4096;
  int tail_chain = 1;
  static int env(const char* k, int d) {
    const char* v = getenv(k);
    return v && *v ? atoi(v) : d;
  }
  static const CopyKnobs& get() {
    static const CopyKnobs k = [] {
      CopyKnobs c;
      c.on = env("DSGB10_COPY", 0) > 0;
      c.rows = std::max(2, env("DSGB10_COPY_ROWS", 16));
      // DSGB10_COPY_SHARED=0: no copy window in a step that holds two or more requests (a copy adds rows to the
      // shared step, and DSGB10_OEA's re-routing then couples the other requests' experts to them: their texts change)
      c.shared = env("DSGB10_COPY_SHARED", c.rows);
      if (c.shared != 0) c.shared = std::max(2, c.shared);
      c.match = std::max(1, env("DSGB10_COPY_MATCH", 8));
      c.n0 = std::max(1, env("DSGB10_COPY_N0", 15));
      c.reset = env("DSGB10_COPY_RESET", 0);
      c.mode = env("DSGB10_COPY_MODE", 0);
      c.enter = std::max(1, env("DSGB10_COPY_ENTER", 16));
      c.exit = std::max(1, env("DSGB10_COPY_EXIT", 24));
      c.log = env("DSGB10_COPY_LOG", 0);
      c.backoff = env("DSGB10_COPY_BACKOFF", 1);
      c.mintok = std::max(0, env("DSGB10_COPY_MINTOK", 0));
      c.sw = env("DSGB10_COPY_SW", 0) > 0;
      c.delta = env("DSGB10_COPY_DELTA", 0) > 0;
      c.sam = c.on && env("DSGB10_SKELETON_SAM", 0) > 0;
      c.sam_recycle = env("DSGB10_SKELETON_SAM_RECYCLE", 1) > 0;
      c.sam_max_hist = std::max(1024, env("DSGB10_SKELETON_SAM_MAX_HIST", 131072));
      c.c1_pld = c.on && env("DSGB10_C1_PLD", 0) > 0;
      c.c1_pld_match = std::max(4, env("DSGB10_C1_PLD_MATCH", 6));
      c.c1_pld_min_cont = std::max(1, env("DSGB10_C1_PLD_MIN_CONT", 3));
      c.tage_ras = c.on && env("DSGB10_TAGE_RAS", 0) > 0;
      c.tage_ras_min_cont = std::max(1, env("DSGB10_TAGE_RAS_MIN_CONT", 3));
      c.tage_ras_warm = std::max(64, env("DSGB10_TAGE_RAS_WARM", 4096));
      c.tail_chain = env("DSGB10_TAIL_CHAIN", 1) > 0;
      return c;
    }();
    return k;
  }
};

// Where every run of kGram tokens of a corpus last ended, chained to the earlier ends of the same hash.
class CopyIndex {
 public:
  static constexpr int kGram = 4, kChain = 256, kBack = 64;
  void clear() {
    head_.clear(), prev_.clear();
    n_ = 0;
  }
  int size() const { return n_; }
  // the corpus grew to n tokens (c[0 .. n_) are the ones indexed before)
  void extend(const int32_t* c, int n) {
    if (n <= n_) return;
    if ((size_t)n * 2 > head_.size()) {  // rehash: every gram again
      size_t cap = 1024;
      while (cap < (size_t)n * 3) cap *= 2;
      head_.assign(cap, -1);
      n_ = 0;
    }
    prev_.resize(n, -1);
    const uint32_t mask = (uint32_t)head_.size() - 1;
    for (int e = std::max(n_, kGram - 1); e < n; ++e) {
      const int32_t* g = c + e - kGram + 1;
      if ((g[0] | g[1] | g[2] | g[3]) < 0) continue;  // image positions, separators
      const uint32_t h = hash(g) & mask;
      prev_[e] = head_[h];
      head_[h] = e;
    }
    n_ = n;
  }
  // The corpus index after the occurrence whose text best matches the tail's end (the longest match backwards, up
  // to kBack tokens; among equals the latest), -1 for none; *len: the tokens matched. Occurrences ending at or after
  // `below` are skipped (the tail itself, when it is part of the corpus). near (>= 0): among equal matches the first
  // one at or after it (where the last copy stood: a rewrite goes on further down the same file).
  int find(const int32_t* c, const int32_t* tail, int tn, int below, int* len, int near = -1) const {
    *len = 0;
    if (tn < kGram || head_.empty()) return -1;
    const int32_t* g = tail + tn - kGram;
    if ((g[0] | g[1] | g[2] | g[3]) < 0) return -1;
    int best = -1;
    int e = head_[hash(g) & ((uint32_t)head_.size() - 1)];
    for (int walk = 0; e >= 0 && walk < kChain; e = prev_[e], ++walk) {
      if (e + 1 >= n_ || e >= below) continue;
      if (std::memcmp(c + e - kGram + 1, g, kGram * 4) != 0) continue;
      int l = kGram;
      while (l < tn && l < kBack && e - l >= 0 && c[e - l] == tail[tn - 1 - l] && c[e - l] >= 0) ++l;
      if (l > *len || (l == *len && near >= 0 && e + 1 >= near)) *len = l, best = e + 1;
    }
    return best;
  }

 private:
  static uint32_t hash(const int32_t* g) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < kGram; ++i) h = (h ^ (uint32_t)g[i]) * 16777619u, h ^= h >> 15;
    return h;
  }
  std::vector<int32_t> head_, prev_;
  int n_ = 0;
};

// A corpus and its index; a session slot's prompt is kept between requests and extended when the new one starts
// with the old one (an agent's next turn).
struct CopyCorpus {
  std::vector<int32_t> c;
  CopyIndex ix;
  SkeletonSamIndex sam;
  size_t sam_base = 0;

  void clear(bool release = false) {
    c.clear();
    ix.clear();
    sam.reset(release);
    sam_base = 0;
    if (release) std::vector<int32_t>().swap(c);
  }

  void set(const int32_t* t, int n) {
    size_t keep = c.size();
    if (keep > (size_t)n || (keep && std::memcmp(c.data(), t, keep * 4) != 0)) {
      keep = 0;
      c.clear();
      ix.clear();
      sam.reset();
      sam_base = 0;
    }
    c.insert(c.end(), t + keep, t + n);
    ix.extend(c.data(), n);
    const CopyKnobs& kn = CopyKnobs::get();
    if (kn.sam) {
      const size_t max_h = static_cast<size_t>(kn.sam_max_hist);
      const size_t cur_end = sam_base + sam.history_size();
      if (cur_end != keep || static_cast<size_t>(n) - sam_base > max_h) {
        sam.reset();
        sam_base = static_cast<size_t>(n) > max_h ? static_cast<size_t>(n) - max_h : 0;
        if (static_cast<size_t>(n) > sam_base) {
          sam.append_tokens(c.data() + sam_base, static_cast<size_t>(n) - sam_base);
        }
      } else if (static_cast<size_t>(n) > cur_end) {
        sam.append_tokens(c.data() + cur_end, static_cast<size_t>(n) - cur_end);
      }
    }
  }
};

// One request's copy state: its sources (the prompt and, when the client sent one, the prediction), where the copy
// stands, how wide it may be, and its figures.
struct CopySrc {
  const CopyCorpus* prompt = nullptr;
  CopyCorpus pred;
  std::vector<int32_t> tail;  // the last tokens of the sequence (kBack at most are read)
  int src = -1, sp = -1;      // the copy: source (0 prompt, 1 prediction) and the index of the token predicted next
  int mlen = 0;               // tokens in a row that matched behind it
  int near[2] = {-1, -1};     // where the last copy of each source stood
  int width = 0;              // drafts of the next copy step
  int idle = 0;               // steps without a copy since the last one
  int fails = 0;              // copies in a row that were not accepted whole (CopyKnobs::backoff)
  int steps = 0, rows = 0, acc = 0, whole = 0;  // copy steps, their drafts, the accepted ones, steps accepted whole
  int visit0 = 0;             // copy drafts: acc when the request's current visit to copy steps began
  // DSGB10_SKELETON_SAM state (0 bytes allocated when CopyKnobs::sam == 0)
  SkeletonSamIndex sam_gen{1u << 16};  // per-request generated-token SAM (<= 768 KiB cap)
  TargetLogitRecycler recycler;        // lazy 96 KiB (prev, cur) -> top1 target logit cache
  int sam_src = -1;                    // 0: prompt, 1: pred, 2: sam_gen
  int sam_sp = -1;                     // next index in selected SAM corpus
  int sam_mlen = 0;                    // consecutive Baker-matched tokens (grows for COPY_ENTER)
  int sam_wlen = 0;                    // matched window length (12, 8, or 5)
  int sam_map_len = 0;                 // active Baker variable bindings
  int sam_new_streak = 0;              // consecutive newly-bound vars (capped at 1 to prevent drift)
  int32_t sam_map_from[SkeletonSamIndex::kMaxBakerMap] = {};
  int32_t sam_map_to[SkeletonSamIndex::kMaxBakerMap] = {};
  // Wave 36B: C1_PLD (4-byte pool lease -> 576 KiB <= 640 KiB ring) + TAGE_RAS (~3.85 KiB slot state)
  tage_ras::C1PldLease pld_lease_{};
  tage_ras::SlotState tage_st_{};
  size_t gen_tok_count_ = 0;
  int pld_fails_ = 0;
  int tage_fails_ = 0;
  int tage_cooldown_ = 0;
  mutable uint8_t last_win_kind_ = 0u;  // 0=none, 1=verbatim, 2=pld, 3=sam, 4=tage_ras, 5=recycler
  mutable bool tage_cache_valid_ = false;
  mutable tage_ras::PredictChainResult tage_cache_{};

  void sam_clear_cursor() noexcept {
    sam_src = sam_sp = -1;
    sam_mlen = sam_wlen = sam_map_len = sam_new_streak = 0;
  }

  void reset(bool release_mem = false) {
    prompt = nullptr;
    pred.clear(release_mem);
    tail.clear();
    if (release_mem) std::vector<int32_t>().swap(tail);
    src = sp = -1, mlen = 0, idle = 0, fails = 0;
    near[0] = near[1] = -1;
    width = CopyKnobs::get().n0;
    steps = rows = acc = whole = visit0 = 0;
    sam_clear_cursor();
    sam_gen.reset(release_mem);
    recycler.reset(release_mem);
    if (release_mem) pld_lease_.release();
    else if (auto* r = pld_lease_.ring()) r->reset_o1();
    tage_st_.reset();
    gen_tok_count_ = 0;
    pld_fails_ = tage_fails_ = tage_cooldown_ = 0;
    last_win_kind_ = 0u;
    tage_cache_valid_ = false;
  }

  CopySrc fork_copy() const { return *this; }

  // Roll back generated state to `new_gen_len` tokens (e.g. after discarding speculative suffix).
  void rollback(size_t new_gen_len) {
    const CopyKnobs& kn = CopyKnobs::get();
    if (!kn.sam && !kn.c1_pld && !kn.tage_ras) return;
    const size_t cur_gen = kn.sam ? sam_gen.history_size() : gen_tok_count_;
    if (new_gen_len >= cur_gen) return;
    const size_t drop = cur_gen - new_gen_len;
    if (kn.sam) sam_gen.truncate(new_gen_len);
    gen_tok_count_ = new_gen_len;
    if (drop < tail.size()) tail.resize(tail.size() - drop);
    else tail.clear();
    src = sp = -1, mlen = 0;
    near[0] = near[1] = -1;
    sam_clear_cursor();
    if (kn.c1_pld && pld_lease_.ring()) {
      pld_lease_.ring()->rollback(static_cast<int32_t>(drop), kn.c1_pld_min_cont);
    }
    if (kn.tage_ras) {
      tage_ras::TageRasEngine::global(sam_detail::kDs1214LiteralBits, sam_detail::kDs1214BitWords)
          .rollback_state(tage_st_, static_cast<uint32_t>(drop));
    }
    tage_cache_valid_ = false;
    // Re-establish verbatim and SAM cursors cleanly on rolled-back tail.
    if (!tail.empty()) {
      int l0 = 0, l1 = 0;
      const int n = (int)tail.size();
      const int a = prompt ? prompt->ix.find(prompt->c.data(), tail.data(), n, (int)prompt->c.size(), &l0, -1) : -1;
      const int b = pred.c.empty() ? -1 : pred.ix.find(pred.c.data(), tail.data(), n, (int)pred.c.size(), &l1, -1);
      if (b >= 0 && l1 >= l0) src = 1, sp = b, mlen = l1;
      else if (a >= 0) src = 0, sp = a, mlen = l0;
      if (kn.sam) sam_rematch();
    }
  }

  // hist: the sequence before this run (n tokens: the prompt and what was generated before); first: the token the
  // run starts from (at position n); pr: the prediction's tokens (may be empty)
  void init(const CopyCorpus* p, const int32_t* hist, int n, int32_t first, const std::vector<int32_t>& pr) {
    prompt = p;
    pred.clear();
    if (!pr.empty()) pred.set(pr.data(), (int)pr.size());
    const int t = std::min(n, (int)CopyIndex::kBack);
    tail.assign(hist + n - t, hist + n);
    src = sp = -1, mlen = 0, idle = 0, fails = 0;
    near[0] = near[1] = -1;
    width = CopyKnobs::get().n0;
    sam_clear_cursor();
    const CopyKnobs& kn = CopyKnobs::get();
    if (kn.sam) {
      sam_gen.reset();
      if (kn.sam_recycle) recycler.enable(4096);
      else recycler.reset();
    }
    gen_tok_count_ = 0;
    pld_fails_ = tage_fails_ = tage_cooldown_ = 0;
    last_win_kind_ = 0u;
    tage_cache_valid_ = false;
    if (kn.c1_pld) {
      if (auto* ring = pld_lease_.acquire_or_reset()) {
        int32_t pred_take = 0;
        if (!pr.empty()) {
          pred_take = std::min<int32_t>(static_cast<int32_t>(pr.size()), 8192);
          ring->seed_bulk(pr.data(), pred_take);
          ring->push_separator();
        }
        const int32_t budget = static_cast<int32_t>(tage_ras::kPldRingCap) - pred_take - 1025;
        const int32_t h_take = std::min<int32_t>(n, std::max<int32_t>(0, budget));
        if (h_take > 0) ring->seed_bulk(hist + (n - h_take), h_take);
      }
    }
    if (kn.tage_ras) {
      auto& eng = tage_ras::TageRasEngine::global(sam_detail::kDs1214LiteralBits, sam_detail::kDs1214BitWords);
      tage_st_.reset();
      const int32_t warm_n = std::min<int32_t>(n, kn.tage_ras_warm);
      if (warm_n > 0) eng.on_tokens_state(tage_st_, hist + (n - warm_n), static_cast<size_t>(warm_n));
    }
    feed(first);
  }
  const CopyCorpus* corpus(int s) const { return s == 1 ? &pred : prompt; }
  const SkeletonSamIndex* sam_corpus(int s) const noexcept {
    if (s == 1) return &pred.sam;
    if (s == 2) return &sam_gen;
    return prompt ? &prompt->sam : nullptr;
  }

  // Record a verified target-model row (accepted OR rejected!) into TargetLogitRecycler.
  // 100% lossless at T >= 0: recycled tokens are only proposed as target-verified drafts.
  void record_target_row(int32_t prev_tok, int32_t cur_tok, int32_t out_tok, float out_lp,
                         int n_top, const int32_t* top_id, const float* top_lp,
                         uint32_t samp_flags) noexcept {
    const CopyKnobs& kn = CopyKnobs::get();
    if (!kn.sam || !kn.sam_recycle || !recycler.enabled()) return;
    // Never recycle special/control/DSML/thinking tokens (0..1, >= 128799) or approx samples.
    if (prev_tok < 0 || cur_tok < 0 || out_tok <= 1 || out_tok >= 128799) return;
    if (samp_flags != 0u || !std::isfinite(out_lp)) return;
    if (n_top >= 2 && top_id && top_lp && top_id[0] > 1 && top_id[0] < 128799 &&
        top_id[1] >= 0 && std::isfinite(top_lp[0]) && std::isfinite(top_lp[1])) {
      recycler.record(prev_tok, cur_tok, top_id[0], top_id[1], top_lp[0], top_lp[1]);
      return;
    }
    // Exact conservative margin lower bound when n_top < 2:
    // p1 = exp(out_lp) > 0.78 => p1 > 0.5 (unique argmax) and p2 <= 1 - p1.
    if (out_lp < -0.25f) return;
    const float p1 = std::exp(out_lp);
    const float rem = std::max(1e-6f, 1.0f - p1);
    recycler.record(prev_tok, cur_tok, out_tok, -1, out_lp, std::log(rem));
  }

  void verbatim_feed(int32_t t) {
    if (sp >= 0) {
      const CopyCorpus* c = corpus(src);
      if (sp < (int)c->c.size() && c->c[sp] == t) {
        ++sp, ++mlen;
        if (sp < (int)c->c.size() && c->c[sp] >= 0) return;  // the copy goes on
      }
    }
    if (sp >= 0) near[src] = sp;
    src = sp = -1, mlen = 0;
    int l0 = 0, l1 = 0;
    const int n = (int)tail.size();
    const int a = prompt ? prompt->ix.find(prompt->c.data(), tail.data(), n, (int)prompt->c.size(), &l0, near[0]) : -1;
    const int b = pred.c.empty() ? -1 : pred.ix.find(pred.c.data(), tail.data(), n, (int)pred.c.size(), &l1, near[1]);
    if (b >= 0 && l1 >= l0) src = 1, sp = b, mlen = l1;  // equal matches: the prediction
    else if (a >= 0) src = 0, sp = a, mlen = l0;
  }

  void sam_rematch() noexcept {
    sam_clear_cursor();
    if (tail.size() < 5) return;
    const int32_t* td = tail.data();
    const size_t tn = tail.size();
    SkeletonSamIndex::MatchResult best;
    int best_src = -1;
    auto try_src = [&](int s_id, const SkeletonSamIndex* idx, int max_end) {
      if (!idx || idx->history_size() < 7) return;
      const auto m = idx->match_and_extend(td, tn, 16, max_end);
      if (m.match_pos >= 0 && m.cont_len >= 1) {
        if (best_src < 0 || m.win_len > best.win_len ||
            (m.win_len == best.win_len && m.cont_len > best.cont_len)) {
          best = m;
          best_src = s_id;
        }
      }
    };
    // Priority on equal (win_len, cont_len): prediction > self-generated (in-flight format) > prompt
    if (!pred.c.empty()) try_src(1, &pred.sam, std::numeric_limits<int>::max());
    const int gen_max_end = (int)sam_gen.history_size() - SkeletonSamIndex::kMinCont;
    if (gen_max_end > 0) try_src(2, &sam_gen, gen_max_end);
    if (prompt) try_src(0, &prompt->sam, std::numeric_limits<int>::max());
    if (best_src >= 0) {
      sam_src = best_src;
      sam_sp = best.match_pos + best.win_len;
      sam_wlen = best.win_len;
      sam_mlen = best.win_len;
      sam_map_len = best.map_len;
      sam_new_streak = 0;
      for (int m = 0; m < best.map_len; ++m) {
        sam_map_from[m] = best.map_from[m];
        sam_map_to[m] = best.map_to[m];
      }
    }
  }

  void sam_feed(int32_t t) {
    bool advanced = false;
    if (sam_sp >= 0 && t >= 0) {
      const SkeletonSamIndex* idx = sam_corpus(sam_src);
      if (idx && sam_sp < (int)idx->history_size()) {
        const int32_t h_tok = idx->history_at((size_t)sam_sp);
        if (h_tok >= 0) {
          if (idx->is_literal(h_tok)) {
            if (h_tok == t) {
              ++sam_sp, ++sam_mlen, sam_new_streak = 0;
              advanced = true;
            }
          } else if (!idx->is_literal(t)) {
            int found = -1;
            for (int m = 0; m < sam_map_len; ++m) {
              if (sam_map_from[m] == h_tok) { found = m; break; }
            }
            if (found >= 0) {
              if (sam_map_to[found] == t) {
                ++sam_sp, ++sam_mlen, sam_new_streak = 0;
                advanced = true;
              }
            } else if (sam_new_streak == 0 && sam_map_len < SkeletonSamIndex::kMaxBakerMap) {
              bool q_used = false;
              for (int m = 0; m < sam_map_len; ++m) {
                if (sam_map_to[m] == t) { q_used = true; break; }
              }
              if (!q_used) {
                sam_map_from[sam_map_len] = h_tok;
                sam_map_to[sam_map_len] = t;
                ++sam_map_len;
                ++sam_sp, ++sam_mlen, sam_new_streak = 1;
                advanced = true;
              }
            }
          }
        }
        if (advanced) {
          sam_wlen = std::max(sam_wlen, std::min(sam_mlen, SkeletonSamIndex::kMaxWin));
          if (sam_sp >= (int)idx->history_size() || idx->history_at((size_t)sam_sp) < 0) {
            advanced = false;
          }
        }
      }
    }
    // Bound per-request generated history (<= 32K tokens) while keeping recent tail hot.
    if (sam_gen.history_size() < 32768u) sam_gen.append_token(t);
    if (!advanced) sam_rematch();
  }

  // a token the model wrote
  void feed(int32_t t) {
    const CopyKnobs& kn = CopyKnobs::get();
    tail.push_back(t);
    if (tail.size() > 4096) tail.erase(tail.begin(), tail.end() - CopyIndex::kBack);
    ++gen_tok_count_;
    verbatim_feed(t);
    if (kn.sam) sam_feed(t);
    if (kn.c1_pld) {
      if (auto* ring = pld_lease_.ring()) ring->feed(t, kn.c1_pld_min_cont);
    }
    if (kn.tage_ras) {
      tage_ras::TageRasEngine::global(sam_detail::kDs1214LiteralBits, sam_detail::kDs1214BitWords)
          .on_token_state(tage_st_, t);
      if (tage_cooldown_ > 0) --tage_cooldown_;
      tage_cache_valid_ = false;
    }
  }

  // Critical Priority Rule (Round 1): prefer verbatim CopyIndex ONLY when
  // v_mlen >= max(8, min_match) && v_mlen >= sam_wlen && v_mlen >= sam_mlen;
  // otherwise use SkeletonSAM (when active).
  bool prefer_verbatim(int min_match) const noexcept {
    if (sp < 0) return false;
    if (!CopyKnobs::get().sam || sam_sp < 0) return true;
    const int v_floor = std::max(8, min_match);
    return mlen >= v_floor && mlen >= sam_wlen && mlen >= sam_mlen;
  }

  int sam_window(int32_t* out, int cap) const noexcept {
    if (sam_sp < 0 || !out || cap <= 0) return 0;
    const SkeletonSamIndex* idx = sam_corpus(sam_src);
    if (!idx) return 0;
    const int hist_n = (int)idx->history_size();
    int n = 0;
    for (; n < cap && sam_sp + n < hist_n; ++n) {
      const int32_t cand = idx->history_at((size_t)(sam_sp + n));
      if (cand < 0) break;
      if (idx->is_literal(cand)) {
        out[n] = cand;
      } else {
        int found = -1;
        for (int m = 0; m < sam_map_len; ++m) {
          if (sam_map_from[m] == cand) { found = m; break; }
        }
        if (found < 0) break;  // Strict unmapped non-literal stop
        out[n] = sam_map_to[found];
      }
    }
    return n;
  }

  int verbatim_window(int32_t* out, int cap) const noexcept {
    if (sp < 0 || !out || cap <= 0) return 0;
    const CopyCorpus* c = corpus(src);
    int n = 0;
    for (; n < cap && sp + n < (int)c->c.size() && c->c[sp + n] >= 0; ++n) out[n] = c->c[sp + n];
    return n;
  }

  int pld_req_match(int min_match) const noexcept {
    const CopyKnobs& kn = CopyKnobs::get();
    int req = kn.c1_pld_match << (kn.backoff ? std::min(pld_fails_, 2) : 0);
    if (kn.sw && min_match > kn.enter) req = std::min(min_match, req + 2);
    return req;
  }

  bool pld_ready_now(int min_match) const noexcept {
    const CopyKnobs& kn = CopyKnobs::get();
    if (!kn.c1_pld) return false;
    const int preq = pld_req_match(min_match);
    if (const auto* ring = pld_lease_.ring()) {
      if (ring->ready(preq, kn.c1_pld_min_cont)) return true;
    }
    // Also accelerate > 32K prompt verbatim matches at instant match >= 6!
    if (sp >= 0 && mlen >= preq) {
      int32_t tmp[8];
      const int need = std::min(kn.c1_pld_min_cont, 8);
      if (verbatim_window(tmp, need) >= need) return true;
    }
    return false;
  }

  const tage_ras::PredictChainResult& tage_eval_cached() const noexcept {
    if (!tage_cache_valid_) {
      const auto& eng = tage_ras::TageRasEngine::global(
          sam_detail::kDs1214LiteralBits, sam_detail::kDs1214BitWords);
      tage_cache_ = eng.predict_chain_state(tage_st_, tage_ras::kMaxDraftSteps);
      tage_cache_valid_ = true;
    }
    return tage_cache_;
  }

  bool tage_ready_now() const noexcept {
    const CopyKnobs& kn = CopyKnobs::get();
    if (!kn.tage_ras || tage_cooldown_ > 0 || tage_st_.valid_len == 0u) return false;
    const auto& ch = tage_eval_cached();
    if (ch.ras_explicit_prefix >= 2) return true;
    return ch.skip_dspark_eligible && ch.length >= kn.tage_ras_min_cont;
  }

  // Read-only Post-DSpark Tail Chaining: extends a DSpark draft prefix with
  // verified C1_PLD or TAGE_RAS continuation tokens without mutating committed state.
  int post_dspark_chain(const int32_t* dspark_toks, int dspark_len, int32_t* out, int max_extra) const noexcept {
    if (!out || max_extra <= 0 || !dspark_toks || dspark_len <= 0) return 0;
    const CopyKnobs& kn = CopyKnobs::get();
    if (!kn.tail_chain) return 0;
    int n = 0;
    if (kn.c1_pld) {
      if (const auto* ring = pld_lease_.ring()) {
        n = ring->query_tail_chain(dspark_toks, dspark_len, kn.c1_pld_match, out, max_extra);
      }
    }
    if (n == 0 && kn.tage_ras && tage_st_.valid_len > 0u) {
      const auto& eng = tage_ras::TageRasEngine::global(
          sam_detail::kDs1214LiteralBits, sam_detail::kDs1214BitWords);
      n = eng.query_post_dspark_chain_state(tage_st_, dspark_toks, dspark_len, max_extra, out, 0.72f);
    }
    return n;
  }

  bool ready(int min_match) const {
    const CopyKnobs& kn = CopyKnobs::get();
    const int req = min_match << (kn.backoff ? std::min(fails, 3) : 0);
    if (!kn.sam && !kn.c1_pld && !kn.tage_ras) return sp >= 0 && mlen >= req;
    const bool want_v = prefer_verbatim(min_match);
    if (want_v && sp >= 0 && mlen >= req) return true;
    if (pld_ready_now(min_match)) return true;
    if (kn.sam && sam_sp >= 0 && sam_mlen >= req) {
      int32_t tmp[2];
      if (sam_window(tmp, 2) >= 2) return true;
    }
    if (tage_ready_now()) return true;
    if (kn.sam && kn.sam_recycle && min_match <= kn.match && fails == 0 && tail.size() >= 2) {
      int32_t tmp[2];
      if (recycler.extend_chain(tail[tail.size() - 2], tail.back(), tmp, 2, 2.0f) >= 2) return true;
    }
    return false;
  }

  // the tokens predicted next, at most cap of them: how many
  int window(int32_t* out, int cap) const {
    if (!out || cap <= 0) return 0;
    const CopyKnobs& kn = CopyKnobs::get();
    if (!kn.sam && !kn.c1_pld && !kn.tage_ras) {
      last_win_kind_ = 1u;
      return verbatim_window(out, cap);
    }
    // 1. Verbatim CopyIndex when strongly matched and preferred over SAM & C1_PLD
    const int vreq = kn.match << (kn.backoff ? std::min(fails, 3) : 0);
    const bool want_v = prefer_verbatim(kn.match);
    const int pld_mlen = (kn.c1_pld && pld_lease_.ring()) ? pld_lease_.ring()->match_len() : 0;
    if (want_v && sp >= 0 && mlen >= vreq && mlen >= pld_mlen) {
      last_win_kind_ = 1u;
      int n = verbatim_window(out, cap);
      if (n > 0 && n < cap && kn.tage_ras && kn.tail_chain && tage_st_.valid_len > 0u) {
        const auto& eng = tage_ras::TageRasEngine::global(
            sam_detail::kDs1214LiteralBits, sam_detail::kDs1214BitWords);
        n += eng.query_post_dspark_chain_state(tage_st_, out, n, cap - n, out + n, 0.80f);
      }
      return n;
    }
    // 2. Instant C1_PLD (match >= 6, >= 3 continuation tokens, covers prompt + pred + <think>/output!)
    if (kn.c1_pld) {
      const int preq = pld_req_match(kn.match);
      const auto* ring = pld_lease_.ring();
      const bool ring_ok = ring && ring->ready(preq, kn.c1_pld_min_cont);
      const bool verb_pld_ok = (sp >= 0 && mlen >= preq);
      if (ring_ok || verb_pld_ok) {
        int n = 0;
        if (ring_ok && (!verb_pld_ok || ring->match_len() >= mlen)) {
          n = ring->window(out, cap);
        } else if (verb_pld_ok) {
          n = verbatim_window(out, cap);
        }
        if (n >= kn.c1_pld_min_cont) {
          last_win_kind_ = 2u;
          // Seamless Post-Draft Tail Chaining with high-confidence TAGE_RAS
          if (n < cap && kn.tage_ras && kn.tail_chain && tage_st_.valid_len > 0u) {
            const auto& eng = tage_ras::TageRasEngine::global(
                sam_detail::kDs1214LiteralBits, sam_detail::kDs1214BitWords);
            n += eng.query_post_dspark_chain_state(tage_st_, out, n, cap - n, out + n, 0.80f);
          }
          return n;
        }
      }
    }
    // 3. SkeletonSAM (when enabled)
    if (kn.sam && sam_sp >= 0) {
      last_win_kind_ = 3u;
      return sam_window(out, cap);
    }
    // 4. Grace L3 TAGE_RAS (zero-cost prose/code/JSON/structured continuation drafts)
    if (tage_ready_now()) {
      const auto& ch = tage_eval_cached();
      const int n = std::min(cap, ch.length);
      for (int i = 0; i < n; ++i) out[i] = ch.tokens[i];
      last_win_kind_ = 4u;
      return n;
    }
    // 5. TargetLogitRecycler fallback (when SAM enabled)
    if (kn.sam && kn.sam_recycle && recycler.enabled() && tail.size() >= 2) {
      last_win_kind_ = 5u;
      return recycler.extend_chain(tail[tail.size() - 2], tail.back(), out, cap, 2.0f);
    }
    // Fallback verbatim if sp >= 0
    if (sp >= 0) {
      last_win_kind_ = 1u;
      return verbatim_window(out, cap);
    }
    last_win_kind_ = 0u;
    return 0;
  }
  // a copy step of `drafts` drafts ended with `accepted` of them accepted
  void copied(int drafts, int accepted, int max_width) {
    const CopyKnobs& k = CopyKnobs::get();
    ++steps, rows += drafts, acc += accepted, idle = 0;
    if (last_win_kind_ == 2u) {
      if (accepted >= drafts) {
        ++whole, fails = 0, pld_fails_ = 0, width = std::min(2 * width + 1, max_width);
      } else if (accepted >= 2) {
        pld_fails_ = 0, fails = 0, width = std::max(k.n0, std::min(width, max_width));
      } else {
        ++pld_fails_, ++fails, width = k.reset ? std::max(k.n0, width / 2) : k.n0;
      }
    } else if (last_win_kind_ == 4u) {
      if (accepted >= drafts) {
        ++whole, fails = 0, tage_fails_ = 0, tage_cooldown_ = 0, width = std::min(2 * width + 1, max_width);
      } else if (accepted >= 2) {
        tage_fails_ = 0, tage_cooldown_ = 0;
      } else {
        ++tage_fails_;
        tage_cooldown_ = std::min(32, 4 << std::min(tage_fails_ - 1, 3));
      }
    } else {
      if (accepted >= drafts) ++whole, fails = 0, width = std::min(2 * width + 1, max_width);
      else ++fails, width = k.reset ? std::max(k.n0, width / 2) : k.n0;
    }
    width = std::max(1, std::min(width, max_width));
  }
};

// copy drafts (DSGB10_COPY_DELTA): a hash of n token ids (every rank's history of a slot below the first token sent)
inline uint64_t copy_hist_hash(const int32_t* t, int n) {
  uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t)n;
  int i = 0;
  for (; i + 2 <= n; i += 2) {
    uint64_t w;
    std::memcpy(&w, t + i, 8);
    h = (h ^ w) * 0xD6E8FEB86659FD93ull, h ^= h >> 32;
  }
  if (i < n) h = (h ^ (uint32_t)t[i]) * 0xD6E8FEB86659FD93ull, h ^= h >> 32;
  return h;
}

}  // namespace srv
