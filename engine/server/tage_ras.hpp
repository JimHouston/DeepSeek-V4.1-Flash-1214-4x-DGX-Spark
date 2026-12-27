#pragma once
// ============================================================================
// server/tage_ras.hpp — Wave 36B (WAVE36B_TAGE_RAS_HPP_V1)
//   Grace L3-Resident 8-Table Geometric Tagged TAGE (<= 3.5 MiB)
//   + 64-Deep Structural RAS (<think>, </think>, {[(, DSML/XML, LaTeX,
//     JSON keys/quotes, Markdown fences & tables)
//   + Zero-Alloc <= 640 KiB 4-Gram C1_PLD Ring (Instant match >= 6 -> >= 3 cont)
//   + Read-Only Post-DSpark Tail Chaining
//
// Strictly 100% 0-ULP Lossless Invariants:
//   1. Draft-only proposal: every emitted token flows through CopyWin and is
//      verified by the full target model (exact logits/sampling/guards untouched).
//   2. 100% bit-deterministic across all 4 TP ranks: compile-time DeepSeek-1214
//      syntax table, deterministic splitmix64/polynomial hashes, zero RNG/clock/I/O.
//   3. Zero heap allocations on hot path: all tables, RAS stacks, rollout buffers,
//      and C1_PLD rings live in fixed static/stack storage.
//   4. Fast on 1,800 MHz Grace ARM CPU (< 20 us/step): O(1) incremental rolling
//      polynomial hashes, O(1) generation-tracked C1_PLD reset, cached rollout.
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace srv {
namespace tage_ras {

// ============================================================================
// Fixed Geometry & Hard Footprint Ceilings
// ============================================================================

inline constexpr int32_t  kVocabSize         = 129280;  // DeepSeek-V4.1-Flash-1214
inline constexpr int32_t  kNumTables         = 8;
inline constexpr int32_t  kExactTables       = 5;       // T0..T4: exact token IDs
inline constexpr int32_t  kPathTables        = 3;       // T5..T7: structural PHIST + T2 fold
inline constexpr int32_t  kHistoryLengths[kNumTables] = {1, 2, 3, 5, 8, 13, 21, 34};
inline constexpr int32_t  kMaxHistoryLen     = 34;

inline constexpr uint32_t kTableEntries      = 32768u;  // 2^15 entries/table
inline constexpr uint32_t kTableMask         = kTableEntries - 1u;

inline constexpr int32_t  kMaxDraftSteps     = 24;      // clears ahead + nk verify windows
inline constexpr int32_t  kSlotRingCap       = 128;     // power-of-2 ring >= 34 + rollback
inline constexpr uint32_t kSlotRingMask      = static_cast<uint32_t>(kSlotRingCap - 1);

inline constexpr int32_t  kRasDepth          = 64;      // 64 nested structural scopes
inline constexpr int32_t  kRasUndoCap        = 32;      // exact push/pop/capture undo log
inline constexpr int32_t  kMaxCloseSeq       = 4;       // up to 4 closing tokens per frame
inline constexpr int32_t  kMaxDirectPairs    = 256;     // direct open->close token pairs
inline constexpr int32_t  kMaxJsonKeys       = 16;      // recent JSON key schema ring
inline constexpr int32_t  kMaxJsonKeyToks    = 4;       // tokens per cached JSON key
inline constexpr int32_t  kMaxActiveSlots    = 16;      // standalone slot-indexed API

inline constexpr uint8_t  kRasProviderLen    = 255u;    // sentinel for explicit RAS hit
inline constexpr size_t   kMaxFootprintBytes = 3670016u; // 3.5 MiB hard ceiling (L3 resident)

// Zero-alloc C1_PLD 4-gram ring constants (<= 640 KiB hard ceiling!)
inline constexpr uint32_t kPldRingCap        = 32768u;  // 2^15 recent tokens (128 KiB)
inline constexpr uint32_t kPldRingMask       = kPldRingCap - 1u;
inline constexpr uint32_t kPldBuckets        = 65536u;  // 2^16 hash buckets (256 KiB)
inline constexpr uint32_t kPldBucketMask     = kPldBuckets - 1u;
inline constexpr int32_t  kPldGram           = 4;
inline constexpr int32_t  kPldMaxChain       = 128;
inline constexpr int32_t  kPldMaxBack        = 64;
inline constexpr size_t   kPldMaxBytes       = 655360u; // 640 KiB hard ceiling
inline constexpr int32_t  kMaxPldPoolSlots   = 16;      // matches kMaxSess; C=1 touches slot 0 only

// ============================================================================
// Hashing Primitives (O(1) Rolling Polynomial mod 2^64 + splitmix64)
// ============================================================================

inline uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline uint64_t hash_symbol_u64(uint32_t sym) noexcept {
  return splitmix64(static_cast<uint64_t>(sym) ^ 0xA5A55A5A13572468ULL);
}

inline uint64_t hash4_u64(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
  const uint64_t lo = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                      static_cast<uint64_t>(static_cast<uint32_t>(b));
  const uint64_t hi = (static_cast<uint64_t>(static_cast<uint32_t>(c)) << 32) |
                      static_cast<uint64_t>(static_cast<uint32_t>(d));
  return splitmix64(lo ^ (splitmix64(hi) * 0x9E3779B97F4A7C15ULL));
}

inline constexpr uint64_t kPolyBase[kNumTables] = {
    0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL,
    0x94D049BB133111EBULL, 0xD6E8FEB86659FD93ULL,
    0xA0761D6478BD642FULL, 0xE7037ED1A0B428DBULL,
    0x8EBC6AF09C88C6E3ULL, 0x589965CC75374CC3ULL,
};

inline constexpr uint64_t kTableSalt[kNumTables] = {
    0x243F6A8885A308D3ULL, 0x13198A2E03707344ULL,
    0xA4093822299F31D0ULL, 0x082EFA98EC4E6C89ULL,
    0x452821E638D01377ULL, 0xBE5466CF34E90C6CULL,
    0xC0AC29B7C97C50DDULL, 0x3F84D5B5B5470917ULL,
};

inline constexpr uint64_t pow_u64(uint64_t base, int32_t exp) noexcept {
  uint64_t r = 1ULL;
  uint64_t b = base;
  int32_t e = exp;
  while (e > 0) {
    if (e & 1) r *= b;
    b *= b;
    e >>= 1;
  }
  return r;
}

// ============================================================================
// Zero-Alloc <= 640 KiB 4-Gram C1_PLD Ring (Prompt + Pred + Self-Generated!)
// ============================================================================
// Covers the latest 32,768 tokens (prompt tail + prediction + in-flight output,
// including <think>...</think> echoes into the final answer!).
// Uses monotonic min_valid_pos_ for O(1) reset between requests (zero memset!).

class C1PldRing {
 public:
  C1PldRing() noexcept { hard_clear(); }

  static constexpr size_t memory_footprint_bytes() noexcept { return sizeof(C1PldRing); }

  void hard_clear() noexcept {
    head_.fill(-1);
    write_pos_ = 0;
    min_valid_pos_ = 0;
    match_pos_ = -1;
    match_len_ = 0;
    last_near_ = -1;
    initialized_ = true;
  }

  // O(1) reset between requests (zero memset unless write_pos_ approaches int32 max).
  void reset_o1() noexcept {
    if (!initialized_ || write_pos_ > 0x70000000) {
      hard_clear();
      return;
    }
    min_valid_pos_ = write_pos_;
    match_pos_ = -1;
    match_len_ = 0;
    last_near_ = -1;
  }

  int32_t valid_len() const noexcept {
    const int32_t span = write_pos_ - min_valid_pos_;
    return (span > static_cast<int32_t>(kPldRingCap)) ? static_cast<int32_t>(kPldRingCap) : span;
  }

  int32_t match_len() const noexcept { return match_len_; }
  int32_t match_pos() const noexcept { return match_pos_; }

  // Bulk-seed tokens (e.g., prompt tail or prediction) without per-token rematching.
  void seed_bulk(const int32_t* toks, int32_t n) noexcept {
    if (!toks || n <= 0) return;
    for (int32_t i = 0; i < n; ++i) {
      push_and_index(toks[i]);
    }
  }

  // Push a single negative separator (e.g., between prediction and prompt) so no
  // 4-gram bridges across unrelated sources.
  void push_separator() noexcept { push_and_index(-1); }

  // Incremental hot-path feed for one newly generated/committed token (~5 ns on hit!).
  void feed(int32_t t, int32_t min_cont = 3) noexcept {
    const int32_t lo = ring_lo();
    bool advanced = false;
    if (match_pos_ >= 0 && t >= 0) {
      if (match_pos_ >= lo && match_pos_ < write_pos_ &&
          ring_[static_cast<uint32_t>(match_pos_) & kPldRingMask] == t) {
        ++match_pos_;
        ++match_len_;
        advanced = true;
      }
    }

    push_and_index(t);

    if (advanced) {
      // Ensure the cursor still has valid continuation tokens available (otherwise rematch!).
      if (avail_cont_from(match_pos_, min_cont) < min_cont) {
        last_near_ = match_pos_;
        match_pos_ = -1;
        match_len_ = 0;
        rematch(min_cont);
      }
      return;
    }

    if (match_pos_ >= 0) last_near_ = match_pos_;
    match_pos_ = -1;
    match_len_ = 0;
    rematch(min_cont);
  }

  // Rewind the last `n_rewind` pushed tokens and re-establish cursor.
  void rollback(int32_t n_rewind, int32_t min_cont = 3) noexcept {
    if (n_rewind <= 0) return;
    const int32_t avail = write_pos_ - min_valid_pos_;
    if (n_rewind >= avail) {
      reset_o1();
      return;
    }
    write_pos_ -= n_rewind;
    match_pos_ = -1;
    match_len_ = 0;
    last_near_ = -1;
    rematch(min_cont);
  }

  // Instant C1_PLD readiness check: match >= min_match (default 6) AND >= min_cont (default 3)
  // valid continuation tokens immediately available!
  bool ready(int32_t min_match, int32_t min_cont = 3) const noexcept {
    if (match_pos_ < 0 || match_len_ < min_match) return false;
    return avail_cont_from(match_pos_, min_cont) >= min_cont;
  }

  // Copy up to `cap` continuation tokens from the active match cursor.
  int32_t window(int32_t* out, int32_t cap) const noexcept {
    if (!out || cap <= 0 || match_pos_ < 0) return 0;
    const int32_t lo = ring_lo();
    if (match_pos_ < lo || match_pos_ >= write_pos_) return 0;
    int32_t n = 0;
    for (; n < cap && match_pos_ + n < write_pos_; ++n) {
      const int32_t tok = ring_[static_cast<uint32_t>(match_pos_ + n) & kPldRingMask];
      if (tok < 0) break;
      out[n] = tok;
    }
    return n;
  }

  // Read-only Post-DSpark tail-chaining query: given a speculative prefix `prefix[0..plen-1]`
  // appended virtually after the current ring tail, check if the combined suffix matches an
  // earlier span with match >= min_match and emit up to `cap` continuation tokens!
  int32_t query_tail_chain(const int32_t* prefix, int32_t plen,
                           int32_t min_match, int32_t* out, int32_t cap) const noexcept {
    if (!out || cap <= 0 || plen <= 0 || !prefix) return 0;
    const int32_t lo = ring_lo();
    const int32_t hist_n = write_pos_ - lo;
    const int32_t take_h = std::min<int32_t>(hist_n, kPldMaxBack);
    const int32_t take_p = std::min<int32_t>(plen, kPldMaxBack);
    int32_t qbuf[kPldMaxBack * 2];
    int32_t qn = 0;
    for (int32_t i = 0; i < take_h; ++i) {
      qbuf[qn++] = ring_[static_cast<uint32_t>(write_pos_ - take_h + i) & kPldRingMask];
    }
    for (int32_t i = 0; i < take_p; ++i) {
      qbuf[qn++] = prefix[i];
    }
    if (qn < kPldGram) return 0;
    const int32_t g0 = qbuf[qn - 4];
    const int32_t g1 = qbuf[qn - 3];
    const int32_t g2 = qbuf[qn - 2];
    const int32_t g3 = qbuf[qn - 1];
    if ((g0 | g1 | g2 | g3) < 0) return 0;

    const uint64_t h = hash4_u64(g0, g1, g2, g3);
    const uint32_t b = static_cast<uint32_t>(h) & kPldBucketMask;
    const uint16_t sig = static_cast<uint16_t>(h >> 16);

    int32_t best_e = -1;
    int32_t best_l = 0;
    int32_t e = head_[b];
    for (int32_t walk = 0; e >= lo + (kPldGram - 1) && walk < kPldMaxChain; ++walk) {
      if (e < write_pos_ && sig_[static_cast<uint32_t>(e) & kPldRingMask] == sig) {
        if (ring_[static_cast<uint32_t>(e - 3) & kPldRingMask] == g0 &&
            ring_[static_cast<uint32_t>(e - 2) & kPldRingMask] == g1 &&
            ring_[static_cast<uint32_t>(e - 1) & kPldRingMask] == g2 &&
            ring_[static_cast<uint32_t>(e) & kPldRingMask] == g3) {
          if (avail_cont_from(e + 1, 1) >= 1) {
            int32_t l = kPldGram;
            const int32_t max_l = std::min<int32_t>(kPldMaxBack, std::min<int32_t>(qn, e - lo + 1));
            while (l < max_l) {
              const int32_t rt = ring_[static_cast<uint32_t>(e - l) & kPldRingMask];
              if (rt < 0 || rt != qbuf[qn - 1 - l]) break;
              ++l;
            }
            if (l > best_l) {
              best_l = l;
              best_e = e;
            }
          }
        }
      }
      const int32_t nxt = prev_[static_cast<uint32_t>(e) & kPldRingMask];
      if (nxt >= e) break;
      e = nxt;
    }

    if (best_e < 0 || best_l < min_match) return 0;
    int32_t n = 0;
    const int32_t start = best_e + 1;
    for (; n < cap && start + n < write_pos_; ++n) {
      const int32_t tok = ring_[static_cast<uint32_t>(start + n) & kPldRingMask];
      if (tok < 0) break;
      out[n] = tok;
    }
    return n;
  }

 private:
  inline int32_t ring_lo() const noexcept {
    const int32_t cap_lo = (write_pos_ > static_cast<int32_t>(kPldRingCap))
                               ? (write_pos_ - static_cast<int32_t>(kPldRingCap))
                               : 0;
    return (min_valid_pos_ > cap_lo) ? min_valid_pos_ : cap_lo;
  }

  inline int32_t avail_cont_from(int32_t pos, int32_t need) const noexcept {
    const int32_t lo = ring_lo();
    if (pos < lo || pos >= write_pos_) return 0;
    int32_t n = 0;
    const int32_t lim = std::min<int32_t>(need, write_pos_ - pos);
    for (; n < lim; ++n) {
      if (ring_[static_cast<uint32_t>(pos + n) & kPldRingMask] < 0) break;
    }
    return n;
  }

  inline void push_and_index(int32_t t) noexcept {
    const int32_t pos = write_pos_;
    ring_[static_cast<uint32_t>(pos) & kPldRingMask] = t;
    ++write_pos_;
    const int32_t lo = ring_lo();
    if (pos - (kPldGram - 1) >= lo) {
      const int32_t g0 = ring_[static_cast<uint32_t>(pos - 3) & kPldRingMask];
      const int32_t g1 = ring_[static_cast<uint32_t>(pos - 2) & kPldRingMask];
      const int32_t g2 = ring_[static_cast<uint32_t>(pos - 1) & kPldRingMask];
      const int32_t g3 = t;
      if ((g0 | g1 | g2 | g3) >= 0) {
        const uint64_t h = hash4_u64(g0, g1, g2, g3);
        const uint32_t b = static_cast<uint32_t>(h) & kPldBucketMask;
        const uint16_t s = static_cast<uint16_t>(h >> 16);
        const uint32_t slot = static_cast<uint32_t>(pos) & kPldRingMask;
        prev_[slot] = head_[b];
        sig_[slot] = s;
        head_[b] = pos;
      } else {
        const uint32_t slot = static_cast<uint32_t>(pos) & kPldRingMask;
        prev_[slot] = -1;
        sig_[slot] = 0u;
      }
    } else {
      const uint32_t slot = static_cast<uint32_t>(pos) & kPldRingMask;
      prev_[slot] = -1;
      sig_[slot] = 0u;
    }
  }

  void rematch(int32_t min_cont) noexcept {
    const int32_t lo = ring_lo();
    const int32_t cur_end = write_pos_ - 1;
    if (cur_end - (kPldGram - 1) < lo) return;

    const int32_t g0 = ring_[static_cast<uint32_t>(cur_end - 3) & kPldRingMask];
    const int32_t g1 = ring_[static_cast<uint32_t>(cur_end - 2) & kPldRingMask];
    const int32_t g2 = ring_[static_cast<uint32_t>(cur_end - 1) & kPldRingMask];
    const int32_t g3 = ring_[static_cast<uint32_t>(cur_end) & kPldRingMask];
    if ((g0 | g1 | g2 | g3) < 0) return;

    const uint64_t h = hash4_u64(g0, g1, g2, g3);
    const uint32_t b = static_cast<uint32_t>(h) & kPldBucketMask;
    const uint16_t sig = static_cast<uint16_t>(h >> 16);

    // Start from the chain below cur_end (automatically skips cur_end itself!)
    int32_t e = head_[b];
    if (e == cur_end) {
      e = prev_[static_cast<uint32_t>(cur_end) & kPldRingMask];
    }

    int32_t best_e = -1;
    int32_t best_l = 0;
    const int32_t want_cont = std::max<int32_t>(1, min_cont);

    for (int32_t walk = 0; e >= lo + (kPldGram - 1) && walk < kPldMaxChain; ++walk) {
      if (e < cur_end && sig_[static_cast<uint32_t>(e) & kPldRingMask] == sig) {
        if (ring_[static_cast<uint32_t>(e - 3) & kPldRingMask] == g0 &&
            ring_[static_cast<uint32_t>(e - 2) & kPldRingMask] == g1 &&
            ring_[static_cast<uint32_t>(e - 1) & kPldRingMask] == g2 &&
            ring_[static_cast<uint32_t>(e) & kPldRingMask] == g3) {
          if (avail_cont_from(e + 1, want_cont) >= want_cont) {
            int32_t l = kPldGram;
            const int32_t max_l = std::min<int32_t>(
                kPldMaxBack, std::min<int32_t>(cur_end - lo + 1, e - lo + 1));
            while (l < max_l) {
              const int32_t a = ring_[static_cast<uint32_t>(e - l) & kPldRingMask];
              const int32_t c = ring_[static_cast<uint32_t>(cur_end - l) & kPldRingMask];
              if (a < 0 || a != c) break;
              ++l;
            }
            if (l > best_l || (l == best_l && last_near_ >= 0 && e + 1 >= last_near_)) {
              best_l = l;
              best_e = e;
            }
          }
        }
      }
      const int32_t nxt = prev_[static_cast<uint32_t>(e) & kPldRingMask];
      if (nxt >= e) break;
      e = nxt;
    }

    if (best_e >= 0) {
      match_pos_ = best_e + 1;
      match_len_ = best_l;
    }
  }

  // Exact fixed storage: 128 + 128 + 64 + 256 = 576 KiB (strictly <= 640 KiB!)
  std::array<int32_t, kPldRingCap>  ring_{};
  std::array<int32_t, kPldRingCap>  prev_{};
  std::array<uint16_t, kPldRingCap> sig_{};
  std::array<int32_t, kPldBuckets>  head_{};
  int32_t write_pos_     = 0;
  int32_t min_valid_pos_ = 0;
  int32_t match_pos_     = -1;
  int32_t match_len_     = 0;
  int32_t last_near_     = -1;
  bool    initialized_   = false;
};

static_assert(sizeof(C1PldRing) <= kPldMaxBytes,
              "C1PldRing must be strictly <= 640 KiB (zero-alloc L2/L3 resident)!");

// Static zero-alloc pool of C1PldRings (C=1 touches only slot 0 = 576 KiB!).
// CopySrc holds a 4-byte RAII C1PldLease so CopySrc stays tiny on the stack.
class C1PldPool {
 public:
  static C1PldPool& get() noexcept {
    static C1PldPool pool;
    return pool;
  }

  int32_t acquire() noexcept {
    for (int32_t i = 0; i < kMaxPldPoolSlots; ++i) {
      const uint32_t bit = 1u << static_cast<uint32_t>(i);
      if ((in_use_ & bit) == 0u) {
        in_use_ |= bit;
        rings_[static_cast<size_t>(i)].reset_o1();
        return i;
      }
    }
    return -1;
  }

  void release(int32_t idx) noexcept {
    if (idx < 0 || idx >= kMaxPldPoolSlots) return;
    in_use_ &= ~(1u << static_cast<uint32_t>(idx));
  }

  C1PldRing* at(int32_t idx) noexcept {
    if (idx < 0 || idx >= kMaxPldPoolSlots) return nullptr;
    return &rings_[static_cast<size_t>(idx)];
  }

 private:
  C1PldPool() = default;
  std::array<C1PldRing, static_cast<size_t>(kMaxPldPoolSlots)> rings_{};
  uint32_t in_use_ = 0u;
};

class C1PldLease {
 public:
  C1PldLease() noexcept = default;
  ~C1PldLease() noexcept { release(); }

  C1PldLease(const C1PldLease& o) noexcept {
    if (o.idx_ >= 0) {
      idx_ = C1PldPool::get().acquire();
      if (idx_ >= 0) {
        *C1PldPool::get().at(idx_) = *C1PldPool::get().at(o.idx_);
      }
    }
  }

  C1PldLease& operator=(const C1PldLease& o) noexcept {
    if (this == &o) return *this;
    release();
    if (o.idx_ >= 0) {
      idx_ = C1PldPool::get().acquire();
      if (idx_ >= 0) {
        *C1PldPool::get().at(idx_) = *C1PldPool::get().at(o.idx_);
      }
    }
    return *this;
  }

  C1PldLease(C1PldLease&& o) noexcept : idx_(o.idx_) { o.idx_ = -1; }

  C1PldLease& operator=(C1PldLease&& o) noexcept {
    if (this == &o) return *this;
    release();
    idx_ = o.idx_;
    o.idx_ = -1;
    return *this;
  }

  C1PldRing* acquire_or_reset() noexcept {
    if (idx_ < 0) {
      idx_ = C1PldPool::get().acquire();
      return (idx_ >= 0) ? C1PldPool::get().at(idx_) : nullptr;
    }
    C1PldRing* r = C1PldPool::get().at(idx_);
    if (r) r->reset_o1();
    return r;
  }

  void release() noexcept {
    if (idx_ >= 0) {
      C1PldPool::get().release(idx_);
      idx_ = -1;
    }
  }

  C1PldRing* ring() noexcept { return (idx_ >= 0) ? C1PldPool::get().at(idx_) : nullptr; }
  const C1PldRing* ring() const noexcept { return (idx_ >= 0) ? C1PldPool::get().at(idx_) : nullptr; }
  bool active() const noexcept { return idx_ >= 0; }

 private:
  int32_t idx_ = -1;
};

// ============================================================================
// Compact 12-Byte TAGE Entry (8 x 32,768 x 12 B = 3,145,728 B = 3.000 MiB!)
// ============================================================================

struct TageEntry {
  int32_t  pred_tok = -1;  // 4 B: predicted next token ID (-1 = empty)
  int32_t  alt_tok  = -1;  // 4 B: secondary observed token
  uint16_t tag      = 0u;  // 2 B: 16-bit tag (0 = empty; valid tags in 1..65535)
  int8_t   ctr      = 0;   // 1 B: 3-bit signed saturating confidence [-4..+3]
  uint8_t  meta     = 0u;  // 1 B: bits[0..1] = u [0..3], bits[2..5] = run_hint [0..15]

  inline uint8_t usefulness() const noexcept { return static_cast<uint8_t>(meta & 0x03u); }
  inline void set_usefulness(uint8_t u) noexcept {
    meta = static_cast<uint8_t>((meta & 0xFCu) | (u & 0x03u));
  }
  inline uint8_t run_hint() const noexcept { return static_cast<uint8_t>((meta >> 2) & 0x0Fu); }
  inline void set_run_hint(uint8_t rh) noexcept {
    meta = static_cast<uint8_t>((meta & 0xC3u) | ((rh & 0x0Fu) << 2));
  }
  inline bool empty() const noexcept { return tag == 0u || pred_tok < 0; }
};
static_assert(sizeof(TageEntry) == 12u, "TageEntry must be exactly 12 bytes");

// ============================================================================
// Vocab Syntax Classifier (126 KiB Static Table, Built-In DeepSeek-1214 IDs!)
// ============================================================================

enum class SyntaxClass : uint8_t {
  Unknown     = 0,
  Identifier  = 1,
  Number      = 2,
  Keyword     = 3,
  Operator    = 4,
  Punctuation = 5,
  Whitespace  = 6,
  Newline     = 7,
  OpenDelim   = 8,
  CloseDelim  = 9,
  XmlOpen     = 10,
  XmlClose    = 11,
  Fence       = 12,
  LatexBegin  = 13,
  LatexEnd    = 14,
  StringLit   = 15,
};

inline constexpr uint8_t kSubDelimBrace   = 0u;
inline constexpr uint8_t kSubDelimBracket = 1u;
inline constexpr uint8_t kSubDelimParen   = 2u;

inline constexpr uint8_t kSubXmlLt          = 0u;  // "<"
inline constexpr uint8_t kSubXmlOpenPrefix  = 1u;  // "<tag"
inline constexpr uint8_t kSubXmlOpenDirect  = 2u;  // "<tag>"
inline constexpr uint8_t kSubXmlDsmlOpen    = 3u;  // "<dsml:"

inline constexpr uint8_t kSubXmlGt          = 0u;  // ">"
inline constexpr uint8_t kSubXmlClosePrefix = 1u;  // "</"
inline constexpr uint8_t kSubXmlSelfClose   = 2u;  // "/>"
inline constexpr uint8_t kSubXmlCloseDirect = 3u;  // "</tag>"
inline constexpr uint8_t kSubXmlDsmlClose   = 4u;  // "</dsml:"

inline constexpr uint8_t kSubLatexWithBrace = 0u;  // "\begin{" or "\end{"
inline constexpr uint8_t kSubLatexBare      = 1u;  // "\begin" or "\end"

inline constexpr uint8_t kSubQuoteBare      = 0u;  // '"' or "'"
inline constexpr uint8_t kSubQuoteColon     = 1u;  // '":' (JSON key close + colon!)

enum class ScopeKind : uint8_t {
  None     = 0,
  Brace    = 1,
  Bracket  = 2,
  Paren    = 3,
  XmlTag   = 4,
  LatexEnv = 5,
  Fence    = 6,
  DsmlTag  = 7,
};

struct DirectScopePair {
  int32_t open_tok     = -1;
  int32_t close_tok[2] = {-1, -1};
  uint8_t close_len    = 0u;
  uint8_t kind         = 0u;
  uint8_t open_sub     = 0u;  // 0=complete open (<think>), 1=partial open (<tag awaiting '>')
  uint8_t pad          = 0u;
};
static_assert(sizeof(DirectScopePair) == 16u, "DirectScopePair must be 16 bytes");

struct VocabSyntaxTable {
  std::array<uint8_t, static_cast<size_t>(kVocabSize)> meta_{};
  std::array<DirectScopePair, static_cast<size_t>(kMaxDirectPairs)> pairs_{};
  const uint64_t* literal_bits_ = nullptr;
  size_t  literal_words_        = 0u;
  int32_t num_pairs_            = 0;
  int32_t vocab_size_           = 0;
  bool    initialized_          = false;

  // Canonical structural token IDs
  int32_t tok_lbrace           = -1;
  int32_t tok_rbrace           = -1;
  int32_t tok_lbracket         = -1;
  int32_t tok_rbracket         = -1;
  int32_t tok_lparen           = -1;
  int32_t tok_rparen           = -1;
  int32_t tok_lt               = -1;
  int32_t tok_gt               = -1;
  int32_t tok_xml_close_prefix = -1;
  int32_t tok_xml_self_close   = -1;
  int32_t tok_fence            = -1;
  int32_t tok_latex_begin_br   = -1;
  int32_t tok_latex_end_br     = -1;
  int32_t tok_quote            = -1;
  int32_t tok_quote_colon      = -1;
  int32_t tok_colon            = -1;
  int32_t tok_pipe             = -1;
  int32_t tok_newline          = -1;

  void reset() noexcept {
    meta_.fill(0u);
    pairs_.fill(DirectScopePair{});
    literal_bits_ = nullptr;
    literal_words_ = 0u;
    num_pairs_ = 0;
    vocab_size_ = 0;
    initialized_ = false;
    tok_lbrace = tok_rbrace = tok_lbracket = tok_rbracket = -1;
    tok_lparen = tok_rparen = tok_lt = tok_gt = -1;
    tok_xml_close_prefix = tok_xml_self_close = tok_fence = -1;
    tok_latex_begin_br = tok_latex_end_br = -1;
    tok_quote = tok_quote_colon = tok_colon = tok_pipe = tok_newline = -1;
  }

  void set_literal_bits(const uint64_t* bits, size_t nwords) noexcept {
    literal_bits_ = bits;
    literal_words_ = nwords;
  }

  inline SyntaxClass get_class(int32_t tok) const noexcept {
    if (!initialized_ || tok < 0 || tok >= vocab_size_ || tok >= kVocabSize) {
      return SyntaxClass::Unknown;
    }
    return static_cast<SyntaxClass>(meta_[static_cast<size_t>(tok)] & 0x0Fu);
  }

  inline uint8_t get_sub(int32_t tok) const noexcept {
    if (!initialized_ || tok < 0 || tok >= vocab_size_ || tok >= kVocabSize) {
      return 0u;
    }
    return static_cast<uint8_t>((meta_[static_cast<size_t>(tok)] >> 4) & 0x0Fu);
  }

  inline void set_meta(int32_t tok, SyntaxClass cls, uint8_t sub = 0u) noexcept {
    if (tok < 0 || tok >= kVocabSize) return;
    meta_[static_cast<size_t>(tok)] =
        static_cast<uint8_t>((static_cast<uint8_t>(cls) & 0x0Fu) | ((sub & 0x0Fu) << 4));
    if (tok + 1 > vocab_size_) vocab_size_ = tok + 1;
  }

  inline uint32_t path_symbol(int32_t tok) const noexcept {
    if (!initialized_ || tok < 0 || tok >= vocab_size_ || tok >= kVocabSize) {
      return static_cast<uint32_t>(tok);
    }
    const uint8_t m = meta_[static_cast<size_t>(tok)];
    const SyntaxClass c = static_cast<SyntaxClass>(m & 0x0Fu);
    if (c == SyntaxClass::Identifier) return 0x7FFF0001u;
    if (c == SyntaxClass::Number)     return 0x7FFF0002u;
    if (c == SyntaxClass::Whitespace) return 0x7FFF0100u | static_cast<uint32_t>((m >> 4) & 0x0Fu);
    if (c == SyntaxClass::Unknown && literal_bits_ != nullptr) {
      const size_t w = static_cast<size_t>(tok) >> 6;
      if (w < literal_words_) {
        const bool is_lit = ((literal_bits_[w] >> (static_cast<uint32_t>(tok) & 63u)) & 1ULL) != 0ULL;
        if (!is_lit) return 0x7FFF0001u;  // abstract non-literal identifiers/numbers in T5..T7!
      }
    }
    return static_cast<uint32_t>(tok);
  }

  inline const DirectScopePair* find_pair(int32_t open_tok) const noexcept {
    for (int32_t i = 0; i < num_pairs_; ++i) {
      if (pairs_[static_cast<size_t>(i)].open_tok == open_tok) {
        return &pairs_[static_cast<size_t>(i)];
      }
    }
    return nullptr;
  }

  bool register_pair(int32_t open_tok, const int32_t* close_seq, uint8_t close_len,
                     ScopeKind kind, uint8_t open_sub = 0u) noexcept {
    if (open_tok < 0 || !close_seq || close_len == 0u || close_len > 2u) return false;
    for (int32_t i = 0; i < num_pairs_; ++i) {
      auto& p = pairs_[static_cast<size_t>(i)];
      if (p.open_tok == open_tok) {
        p.close_tok[0] = close_seq[0];
        p.close_tok[1] = (close_len >= 2u) ? close_seq[1] : -1;
        p.close_len = close_len;
        p.kind = static_cast<uint8_t>(kind);
        p.open_sub = open_sub;
        return true;
      }
    }
    if (num_pairs_ >= kMaxDirectPairs) return false;
    auto& p = pairs_[static_cast<size_t>(num_pairs_++)];
    p.open_tok = open_tok;
    p.close_tok[0] = close_seq[0];
    p.close_tok[1] = (close_len >= 2u) ? close_seq[1] : -1;
    p.close_len = close_len;
    p.kind = static_cast<uint8_t>(kind);
    p.open_sub = open_sub;
    return true;
  }

  // Zero-I/O, zero-alloc exact DeepSeek-V4.1-Flash-1214 built-in structural table.
  // Verified directly against ckpt-official/tokenizer.json (129,280 tokens).
  void init_ds1214_builtin(const uint64_t* literal_bits = nullptr, size_t literal_words = 0u) noexcept {
    reset();
    vocab_size_ = kVocabSize;
    literal_bits_ = literal_bits;
    literal_words_ = literal_words;
    initialized_ = true;

    // Canonical single-token delimiters
    tok_lbrace           = 93;     // '{'
    tok_rbrace           = 95;     // '}'
    tok_lbracket         = 61;     // '['
    tok_rbracket         = 63;     // ']'
    tok_lparen           = 10;     // '('
    tok_rparen           = 11;     // ')'
    tok_lt               = 30;     // '<'
    tok_gt               = 32;     // '>'
    tok_xml_close_prefix = 1718;   // '</'
    tok_xml_self_close   = 33589;  // '/>'
    tok_fence            = 9854;   // '```'
    tok_quote            = 4;      // '"'
    tok_quote_colon      = 3362;   // '":'
    tok_colon            = 28;     // ':'
    tok_pipe             = 94;     // '|'
    tok_newline          = 201;    // '\n'

    // Open delimiters (bare, leading-space, trailing-newline BPE variants)
    set_meta(93,    SyntaxClass::OpenDelim,  kSubDelimBrace);    // '{'
    set_meta(680,   SyntaxClass::OpenDelim,  kSubDelimBrace);    // ' {'
    set_meta(2054,  SyntaxClass::OpenDelim,  kSubDelimBrace);    // '{\n'
    set_meta(61,    SyntaxClass::OpenDelim,  kSubDelimBracket);  // '['
    set_meta(764,   SyntaxClass::OpenDelim,  kSubDelimBracket);  // ' ['
    set_meta(46543, SyntaxClass::OpenDelim,  kSubDelimBracket);  // '[\n'
    set_meta(10,    SyntaxClass::OpenDelim,  kSubDelimParen);    // '('
    set_meta(343,   SyntaxClass::OpenDelim,  kSubDelimParen);    // ' ('

    // Close delimiters (bare, leading-space, trailing-comma/newline BPE variants)
    set_meta(95,    SyntaxClass::CloseDelim, kSubDelimBrace);    // '}'
    set_meta(837,   SyntaxClass::CloseDelim, kSubDelimBrace);    // ' }'
    set_meta(1778,  SyntaxClass::CloseDelim, kSubDelimBrace);    // '}\n'
    set_meta(6989,  SyntaxClass::CloseDelim, kSubDelimBrace);    // '},'
    set_meta(10656, SyntaxClass::CloseDelim, kSubDelimBrace);    // '},\n'
    set_meta(63,    SyntaxClass::CloseDelim, kSubDelimBracket);  // ']'
    set_meta(6105,  SyntaxClass::CloseDelim, kSubDelimBracket);  // ' ]'
    set_meta(2296,  SyntaxClass::CloseDelim, kSubDelimBracket);  // ']\n'
    set_meta(3031,  SyntaxClass::CloseDelim, kSubDelimBracket);  // '],'
    set_meta(10736, SyntaxClass::CloseDelim, kSubDelimBracket);  // '],\n'
    set_meta(11,    SyntaxClass::CloseDelim, kSubDelimParen);    // ')'
    set_meta(1900,  SyntaxClass::CloseDelim, kSubDelimParen);    // ' )'

    // Quotes, punctuation, markdown table pipes, newlines
    set_meta(4,     SyntaxClass::StringLit,  kSubQuoteBare);     // '"'
    set_meta(582,   SyntaxClass::StringLit,  kSubQuoteBare);     // ' "'
    set_meta(9,     SyntaxClass::StringLit,  kSubQuoteBare);     // '\''
    set_meta(3362,  SyntaxClass::StringLit,  kSubQuoteColon);    // '":'
    set_meta(28,    SyntaxClass::Punctuation, 0u);               // ':'
    set_meta(14,    SyntaxClass::Punctuation, 0u);               // ','
    set_meta(989,   SyntaxClass::Punctuation, 0u);               // ',\n'
    set_meta(29,    SyntaxClass::Punctuation, 0u);               // ';'
    set_meta(510,   SyntaxClass::Punctuation, 0u);               // ';\n'
    set_meta(94,    SyntaxClass::Punctuation, 1u);               // '|' (markdown table)
    set_meta(369,   SyntaxClass::Punctuation, 1u);               // ' |'
    set_meta(201,   SyntaxClass::Newline,    0u);                // '\n'
    set_meta(271,   SyntaxClass::Newline,    0u);                // '\n\n'

    // Markdown code fences
    set_meta(9854,  SyntaxClass::Fence,      0u);                // '```'
    set_meta(28986, SyntaxClass::Fence,      1u);                // '```\n'
    set_meta(20759, SyntaxClass::Fence,      1u);                // '```\n\n'

    // XML / DSML open & close markers
    set_meta(30,     SyntaxClass::XmlOpen,   kSubXmlLt);         // '<'
    set_meta(32,     SyntaxClass::XmlClose,  kSubXmlGt);         // '>'
    set_meta(1718,   SyntaxClass::XmlClose,  kSubXmlClosePrefix);// '</'
    set_meta(33589,  SyntaxClass::XmlClose,  kSubXmlSelfClose);  // '/>'
    set_meta(128840, SyntaxClass::XmlOpen,   kSubXmlDsmlOpen);   // '<dsml:'
    set_meta(128841, SyntaxClass::XmlClose,  kSubXmlDsmlClose);  // '</dsml:'

    // LaTeX environments
    set_meta(18832, SyntaxClass::LatexBegin, kSubLatexBare);     // '\begin'
    set_meta(21259, SyntaxClass::LatexEnd,   kSubLatexBare);     // '\end'

    // Direct structural pairs (DeepSeek-1214 special tags including <think> -> </think>!)
    auto reg1 = [&](int32_t op, int32_t cl) noexcept {
      set_meta(op, SyntaxClass::XmlOpen,  kSubXmlOpenDirect);
      set_meta(cl, SyntaxClass::XmlClose, kSubXmlCloseDirect);
      const int32_t seq[1] = {cl};
      register_pair(op, seq, 1u, ScopeKind::XmlTag, 0u);
    };
    reg1(128821, 128822);  // <think> -> </think>
    reg1(128806, 128807);  // <｜tool▁calls▁begin｜> -> <｜tool▁calls▁end｜>
    reg1(128808, 128809);  // <｜tool▁call▁begin｜> -> <｜tool▁call▁end｜>
    reg1(128810, 128811);  // <｜tool▁outputs▁begin｜> -> <｜tool▁outputs▁end｜>
    reg1(128812, 128813);  // <｜tool▁output▁begin｜> -> <｜tool▁output▁end｜>
    reg1(128842, 128843);  // <｜search▁begin｜> -> <｜search▁end｜>
    reg1(128819, 128820);  // <｜begin▁of▁file｜> -> <｜end▁of▁file｜>
    reg1(129272, 129271);  // <｜polygon｜> -> <｜/polygon｜>
    reg1(129274, 129273);  // <｜point｜> -> <｜/point｜>
    reg1(129276, 129275);  // <｜box｜> -> <｜/box｜>
    reg1(129278, 129277);  // <｜ref｜> -> <｜/ref｜>
  }

  // Optional startup initialization from explicit token strings (for custom vocab / tests).
  void init_from_vocab(const char* const* token_strs, int32_t vocab_size) {
    reset();
    if (!token_strs || vocab_size <= 0) return;
    const int32_t V = std::min(vocab_size, kVocabSize);
    vocab_size_ = V;
    initialized_ = true;

    auto is_keyword = [](const char* s, size_t n) noexcept -> bool {
      static constexpr const char* kKws[] = {
          "if", "else", "elif", "for", "while", "return", "def", "class",
          "struct", "void", "int", "float", "double", "bool", "const", "auto",
          "namespace", "template", "typename", "public", "private", "static",
          "inline", "constexpr", "switch", "case", "break", "continue", "try",
          "catch", "import", "from", "as", "with", "yield", "async", "await",
          "fn", "let", "mut", "pub", "impl", "match", "enum", "true", "false",
          "null", "nullptr", "None", "True", "False", "function", "export",
      };
      for (const char* kw : kKws) {
        if (std::strlen(kw) == n && std::memcmp(s, kw, n) == 0) return true;
      }
      return false;
    };
    auto is_ident_str = [](const char* s, size_t n) noexcept -> bool {
      if (n == 0u) return false;
      const unsigned char c0 = static_cast<unsigned char>(s[0]);
      if (!std::isalpha(c0) && c0 != '_') return false;
      for (size_t i = 1; i < n; ++i) {
        const unsigned char ci = static_cast<unsigned char>(s[i]);
        if (!std::isalnum(ci) && ci != '_') return false;
      }
      return true;
    };
    auto is_number_str = [](const char* s, size_t n) noexcept -> bool {
      if (n == 0u) return false;
      bool any_digit = false;
      for (size_t i = 0; i < n; ++i) {
        const unsigned char ci = static_cast<unsigned char>(s[i]);
        if (std::isdigit(ci)) any_digit = true;
        else if (ci != '.' && ci != '_' && !(i == 0u && (ci == '-' || ci == '+'))) return false;
      }
      return any_digit;
    };

    for (int32_t v = 0; v < V; ++v) {
      const char* raw = token_strs[v];
      if (!raw || !*raw) continue;
      const size_t raw_len = std::strlen(raw);
      if (raw_len == 1u) {
        const char c = raw[0];
        if (c == '{') { tok_lbrace = v; set_meta(v, SyntaxClass::OpenDelim, kSubDelimBrace); continue; }
        if (c == '}') { tok_rbrace = v; set_meta(v, SyntaxClass::CloseDelim, kSubDelimBrace); continue; }
        if (c == '[') { tok_lbracket = v; set_meta(v, SyntaxClass::OpenDelim, kSubDelimBracket); continue; }
        if (c == ']') { tok_rbracket = v; set_meta(v, SyntaxClass::CloseDelim, kSubDelimBracket); continue; }
        if (c == '(') { tok_lparen = v; set_meta(v, SyntaxClass::OpenDelim, kSubDelimParen); continue; }
        if (c == ')') { tok_rparen = v; set_meta(v, SyntaxClass::CloseDelim, kSubDelimParen); continue; }
        if (c == '<') { tok_lt = v; set_meta(v, SyntaxClass::XmlOpen, kSubXmlLt); continue; }
        if (c == '>') { tok_gt = v; set_meta(v, SyntaxClass::XmlClose, kSubXmlGt); continue; }
        if (c == '\n') { tok_newline = v; set_meta(v, SyntaxClass::Newline, 0u); continue; }
        if (c == '"') { tok_quote = v; set_meta(v, SyntaxClass::StringLit, kSubQuoteBare); continue; }
        if (c == '\'') { set_meta(v, SyntaxClass::StringLit, kSubQuoteBare); continue; }
        if (c == ':') { tok_colon = v; set_meta(v, SyntaxClass::Punctuation, 0u); continue; }
        if (c == '|') { tok_pipe = v; set_meta(v, SyntaxClass::Punctuation, 1u); continue; }
        if (c == ',' || c == ';' || c == '.') { set_meta(v, SyntaxClass::Punctuation, 0u); continue; }
        if (c == '=' || c == '+' || c == '-' || c == '*' || c == '/' || c == '%' ||
            c == '!' || c == '&' || c == '^' || c == '~') {
          set_meta(v, SyntaxClass::Operator, 0u);
          continue;
        }
      }
      if (raw_len == 2u && std::memcmp(raw, "</", 2) == 0) {
        tok_xml_close_prefix = v;
        set_meta(v, SyntaxClass::XmlClose, kSubXmlClosePrefix);
        continue;
      }
      if (raw_len == 2u && std::memcmp(raw, "/>", 2) == 0) {
        tok_xml_self_close = v;
        set_meta(v, SyntaxClass::XmlClose, kSubXmlSelfClose);
        continue;
      }
      if (raw_len == 2u && std::memcmp(raw, "\":", 2) == 0) {
        tok_quote_colon = v;
        set_meta(v, SyntaxClass::StringLit, kSubQuoteColon);
        continue;
      }
      if (raw_len == 6u && std::memcmp(raw, "<dsml:", 6) == 0) {
        set_meta(v, SyntaxClass::XmlOpen, kSubXmlDsmlOpen);
        continue;
      }
      if (raw_len == 7u && std::memcmp(raw, "</dsml:", 7) == 0) {
        set_meta(v, SyntaxClass::XmlClose, kSubXmlDsmlClose);
        continue;
      }
      if (raw_len >= 3u && std::memcmp(raw, "```", 3) == 0) {
        if (raw_len == 3u) tok_fence = v;
        set_meta(v, SyntaxClass::Fence, static_cast<uint8_t>(raw_len == 3u ? 0u : 1u));
        continue;
      }
      if (raw_len == 7u && std::memcmp(raw, "\\begin{", 7) == 0) {
        tok_latex_begin_br = v;
        set_meta(v, SyntaxClass::LatexBegin, kSubLatexWithBrace);
        continue;
      }
      if (raw_len == 6u && std::memcmp(raw, "\\begin", 6) == 0) {
        set_meta(v, SyntaxClass::LatexBegin, kSubLatexBare);
        continue;
      }
      if (raw_len == 5u && std::memcmp(raw, "\\end{", 5) == 0) {
        tok_latex_end_br = v;
        set_meta(v, SyntaxClass::LatexEnd, kSubLatexWithBrace);
        continue;
      }
      if (raw_len == 4u && std::memcmp(raw, "\\end", 4) == 0) {
        set_meta(v, SyntaxClass::LatexEnd, kSubLatexBare);
        continue;
      }

      bool all_space = true;
      for (size_t i = 0; i < raw_len; ++i) {
        if (raw[i] != ' ' && raw[i] != '\t') { all_space = false; break; }
      }
      if (all_space) {
        set_meta(v, SyntaxClass::Whitespace, static_cast<uint8_t>(std::min<size_t>(15u, raw_len / 2u)));
        continue;
      }
      if (raw[0] == '\n') {
        bool rest_space = true;
        for (size_t i = 1; i < raw_len; ++i) {
          if (raw[i] != ' ' && raw[i] != '\t' && raw[i] != '\n') { rest_space = false; break; }
        }
        if (rest_space) {
          set_meta(v, SyntaxClass::Newline, static_cast<uint8_t>(std::min<size_t>(15u, (raw_len - 1u) / 2u)));
          continue;
        }
      }

      const char* trim = raw;
      size_t tlen = raw_len;
      const uint8_t has_lead_ws = (raw[0] == ' ' || raw[0] == '\t') ? 1u : 0u;
      while (tlen > 0u && (*trim == ' ' || *trim == '\t')) { ++trim; --tlen; }
      if (tlen == 0u) { set_meta(v, SyntaxClass::Whitespace, 0u); continue; }

      if (tlen == 1u) {
        const char c = trim[0];
        if (c == '{') { set_meta(v, SyntaxClass::OpenDelim, kSubDelimBrace); continue; }
        if (c == '}') { set_meta(v, SyntaxClass::CloseDelim, kSubDelimBrace); continue; }
        if (c == '[') { set_meta(v, SyntaxClass::OpenDelim, kSubDelimBracket); continue; }
        if (c == ']') { set_meta(v, SyntaxClass::CloseDelim, kSubDelimBracket); continue; }
        if (c == '(') { set_meta(v, SyntaxClass::OpenDelim, kSubDelimParen); continue; }
        if (c == ')') { set_meta(v, SyntaxClass::CloseDelim, kSubDelimParen); continue; }
      }
      if (tlen >= 3u && trim[0] == '<' && trim[1] == '/') {
        set_meta(v, SyntaxClass::XmlClose, (trim[tlen - 1] == '>') ? kSubXmlCloseDirect : kSubXmlClosePrefix);
        continue;
      }
      if (tlen >= 2u && trim[0] == '<' && trim[1] != '/' && trim[1] != '=' && trim[1] != '<' &&
          trim[1] != ' ' && !std::isdigit(static_cast<unsigned char>(trim[1]))) {
        if (trim[tlen - 1] == '>' && !(tlen >= 3u && trim[tlen - 2] == '/')) {
          set_meta(v, SyntaxClass::XmlOpen, kSubXmlOpenDirect);
        } else if (trim[tlen - 1] != '>') {
          set_meta(v, SyntaxClass::XmlOpen, kSubXmlOpenPrefix);
        } else {
          set_meta(v, SyntaxClass::Punctuation, 0u);
        }
        continue;
      }

      if (is_keyword(trim, tlen)) set_meta(v, SyntaxClass::Keyword, has_lead_ws);
      else if (is_ident_str(trim, tlen)) set_meta(v, SyntaxClass::Identifier, has_lead_ws);
      else if (is_number_str(trim, tlen)) set_meta(v, SyntaxClass::Number, has_lead_ws);
      else if (trim[0] == '"' || trim[0] == '\'' || trim[tlen - 1] == '"') {
        set_meta(v, SyntaxClass::StringLit, has_lead_ws);
      } else {
        bool any_alnum = false;
        for (size_t i = 0; i < tlen; ++i) {
          if (std::isalnum(static_cast<unsigned char>(trim[i]))) { any_alnum = true; break; }
        }
        set_meta(v, any_alnum ? SyntaxClass::Identifier : SyntaxClass::Operator, has_lead_ws);
      }
    }

    std::vector<std::pair<std::string, int32_t>> str_to_id;
    str_to_id.reserve(static_cast<size_t>(V));
    for (int32_t v = 0; v < V; ++v) {
      if (token_strs[v] && *token_strs[v]) str_to_id.emplace_back(token_strs[v], v);
    }
    std::sort(str_to_id.begin(), str_to_id.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    auto find_exact = [&](const std::string& key) -> int32_t {
      auto it = std::lower_bound(str_to_id.begin(), str_to_id.end(), key,
                                 [](const auto& p, const std::string& k) { return p.first < k; });
      return (it != str_to_id.end() && it->first == key) ? it->second : -1;
    };

    for (int32_t v = 0; v < V; ++v) {
      if (get_class(v) != SyntaxClass::XmlOpen) continue;
      const uint8_t sub = get_sub(v);
      const char* s = token_strs[v];
      if (!s) continue;
      const size_t len = std::strlen(s);
      if (sub == kSubXmlOpenDirect && len >= 3u && s[0] == '<' && s[len - 1] == '>') {
        std::string close_s = "</";
        close_s.append(s + 1, len - 1);
        const int32_t cid = find_exact(close_s);
        if (cid >= 0) {
          const int32_t seq[1] = {cid};
          register_pair(v, seq, 1u, ScopeKind::XmlTag, 0u);
        } else if (tok_gt >= 0) {
          std::string tag_name(s + 1, len - 2);
          const int32_t tid = find_exact(tag_name);
          if (tid >= 0) {
            const int32_t seq[2] = {tid, tok_gt};
            register_pair(v, seq, 2u, ScopeKind::XmlTag, 0u);
          }
        }
      } else if (sub == kSubXmlOpenPrefix && len >= 2u && s[0] == '<') {
        std::string tag_name(s + 1, len - 1);
        const int32_t tid_gt = find_exact(tag_name + ">");
        const int32_t tid = find_exact(tag_name);
        if (tid_gt >= 0) {
          const int32_t seq[1] = {tid_gt};
          register_pair(v, seq, 1u, ScopeKind::XmlTag, 1u);
        } else if (tid >= 0 && tok_gt >= 0) {
          const int32_t seq[2] = {tid, tok_gt};
          register_pair(v, seq, 2u, ScopeKind::XmlTag, 1u);
        }
      }
    }
  }
};

// ============================================================================
// 64-Deep Structural Return-Address Stack (StructuralRas + Exact Undo Log)
// ============================================================================

struct RasFrame {
  int32_t  close_toks[kMaxCloseSeq]{-1, -1, -1, -1};
  uint32_t open_pos     = 0u;
  uint8_t  close_len    = 0u;
  uint8_t  kind         = 0u;
  uint8_t  explicit_trg = 0u;
  uint8_t  indent_lvl   = 0u;
};
static_assert(sizeof(RasFrame) == 24u, "RasFrame must be 24 bytes");

enum class RasCaptureMode : uint8_t {
  None           = 0,
  XmlTagName     = 1,
  XmlAttrs       = 2,
  XmlClosing     = 3,
  LatexNeedBrace = 4,
  LatexEnvName   = 5,
  LatexEndNeedBr = 6,
  LatexEndEnv    = 7,
  DsmlTagName    = 8,
  DsmlClosing    = 9,
};

struct RasCaptureState {
  int32_t toks[3]{-1, -1, -1};
  uint8_t len        = 0u;
  uint8_t mode       = 0u;
  uint8_t explicit_f = 0u;
  uint8_t pad        = 0u;
};
static_assert(sizeof(RasCaptureState) == 16u, "RasCaptureState must be 16 bytes");

enum class RasUndoOp : uint8_t {
  None = 0,
  Push = 1,
  Pop  = 2,
};

struct RasUndoRecord {
  RasFrame frame{};
  uint32_t pos       = 0u;
  uint8_t  op        = 0u;
  uint8_t  pop_idx   = 0u;
  uint8_t  prev_mode = 0u;
  uint8_t  pad       = 0u;
};
static_assert(sizeof(RasUndoRecord) == 32u, "RasUndoRecord must be 32 bytes");

struct RasCaptureUndo {
  RasCaptureState prev{};
  uint32_t pos = 0u;
};
static_assert(sizeof(RasCaptureUndo) == 20u, "RasCaptureUndo must be 20 bytes");

// Lightweight stack-allocated ephemeral snapshot for read-only multi-step rollout.
struct RasEvalSnapshot {
  std::array<RasFrame, static_cast<size_t>(kRasDepth)> frames{};
  int32_t         sp = 0;
  RasCaptureState cap{};
  uint8_t         cur_indent_lvl = 0u;
  int32_t         last_tok = -1;
  int32_t         active_seq[kMaxCloseSeq]{-1, -1, -1, -1};
  uint8_t         active_len = 0u;
  uint8_t         active_idx = 0u;
  uint8_t         active_explicit = 0u;

  inline const RasFrame* find_top_kind(ScopeKind k) const noexcept {
    for (int32_t i = sp - 1; i >= 0; --i) {
      if (frames[static_cast<size_t>(i)].kind == static_cast<uint8_t>(k)) {
        return &frames[static_cast<size_t>(i)];
      }
    }
    return nullptr;
  }

  inline const RasFrame* top_frame() const noexcept {
    return (sp > 0) ? &frames[static_cast<size_t>(sp - 1)] : nullptr;
  }

  inline void push_frame_ephemeral(const RasFrame& f) noexcept {
    if (sp < kRasDepth) {
      frames[static_cast<size_t>(sp++)] = f;
    } else {
      for (int32_t i = 0; i + 1 < kRasDepth; ++i) {
        frames[static_cast<size_t>(i)] = frames[static_cast<size_t>(i + 1)];
      }
      frames[static_cast<size_t>(kRasDepth - 1)] = f;
    }
  }

  inline void pop_matching_ephemeral(ScopeKind k, int32_t max_search = 4) noexcept {
    const int32_t lo = std::max<int32_t>(0, sp - max_search);
    for (int32_t i = sp - 1; i >= lo; --i) {
      if (frames[static_cast<size_t>(i)].kind == static_cast<uint8_t>(k)) {
        if (k == ScopeKind::Fence) {
          sp = i;
        } else {
          for (int32_t j = i; j + 1 < sp; ++j) {
            frames[static_cast<size_t>(j)] = frames[static_cast<size_t>(j + 1)];
          }
          --sp;
        }
        return;
      }
    }
  }

  bool query_next(const VocabSyntaxTable& vocab,
                  int32_t& out_tok,
                  float& out_conf,
                  bool& out_explicit) const noexcept {
    out_tok = -1;
    out_conf = 0.0f;
    out_explicit = false;

    if (active_idx < active_len && active_seq[active_idx] >= 0) {
      out_tok = active_seq[active_idx];
      out_conf = active_explicit ? 0.96f : 0.72f;
      out_explicit = (active_explicit != 0u);
      return true;
    }

    const RasCaptureMode cm = static_cast<RasCaptureMode>(cap.mode);
    if (cm == RasCaptureMode::XmlClosing) {
      const RasFrame* f = find_top_kind(ScopeKind::XmlTag);
      if (f && f->close_len > 0u && f->close_toks[0] >= 0 && f->explicit_trg) {
        out_tok = f->close_toks[0];
        out_conf = 0.96f;
        out_explicit = true;
        return true;
      }
    }
    if (cm == RasCaptureMode::DsmlClosing) {
      const RasFrame* f = find_top_kind(ScopeKind::DsmlTag);
      if (f && f->close_len > 0u && f->close_toks[0] >= 0 && f->explicit_trg) {
        out_tok = f->close_toks[0];
        out_conf = 0.97f;
        out_explicit = true;
        return true;
      }
    }
    if (cm == RasCaptureMode::LatexEndEnv) {
      const RasFrame* f = find_top_kind(ScopeKind::LatexEnv);
      if (f && f->close_len > 0u && f->close_toks[0] >= 0) {
        out_tok = f->close_toks[0];
        out_conf = 0.97f;
        out_explicit = true;
        return true;
      }
    }
    if (cm == RasCaptureMode::LatexEndNeedBr) {
      const RasFrame* f = find_top_kind(ScopeKind::LatexEnv);
      if (f && f->close_len > 0u && vocab.tok_lbrace >= 0) {
        out_tok = vocab.tok_lbrace;
        out_conf = 0.95f;
        out_explicit = true;
        return true;
      }
    }

    const RasFrame* top = top_frame();
    if (top && top->close_len > 0u && top->close_toks[0] >= 0 && !top->explicit_trg) {
      out_tok = top->close_toks[0];
      const SyntaxClass last_cls = vocab.get_class(last_tok);
      if (last_cls == SyntaxClass::CloseDelim &&
          (top->kind == static_cast<uint8_t>(ScopeKind::Brace) ||
           top->kind == static_cast<uint8_t>(ScopeKind::Bracket) ||
           top->kind == static_cast<uint8_t>(ScopeKind::Paren))) {
        out_conf = 0.64f;
      } else {
        out_conf = 0.45f;
      }
      out_explicit = false;
      return true;
    }
    return false;
  }

  void step_ephemeral(int32_t tok, uint32_t pos, const VocabSyntaxTable& vocab) noexcept {
    last_tok = tok;
    if (active_idx < active_len) {
      if (tok == active_seq[active_idx]) {
        ++active_idx;
        if (active_idx >= active_len) {
          active_len = 0u;
          active_idx = 0u;
          active_explicit = 0u;
        }
      } else {
        active_len = 0u;
        active_idx = 0u;
        active_explicit = 0u;
      }
    }

    const SyntaxClass cls = vocab.get_class(tok);
    const uint8_t sub = vocab.get_sub(tok);
    const RasCaptureMode cm = static_cast<RasCaptureMode>(cap.mode);

    if (cm == RasCaptureMode::XmlClosing) {
      if ((cls == SyntaxClass::XmlClose && sub == kSubXmlGt) || tok == vocab.tok_gt) {
        pop_matching_ephemeral(ScopeKind::XmlTag, 4);
        cap = RasCaptureState{};
      }
      return;
    }
    if (cm == RasCaptureMode::DsmlClosing) {
      if ((cls == SyntaxClass::XmlClose && sub == kSubXmlGt) || tok == vocab.tok_gt) {
        pop_matching_ephemeral(ScopeKind::DsmlTag, 4);
        cap = RasCaptureState{};
      }
      return;
    }
    if (cm == RasCaptureMode::LatexEndNeedBr) {
      if (cls == SyntaxClass::OpenDelim && sub == kSubDelimBrace) {
        cap.mode = static_cast<uint8_t>(RasCaptureMode::LatexEndEnv);
        const RasFrame* f = find_top_kind(ScopeKind::LatexEnv);
        if (f && f->close_len > 0u) {
          for (uint8_t i = 0u; i < f->close_len && i < kMaxCloseSeq; ++i) {
            active_seq[i] = f->close_toks[i];
          }
          active_len = f->close_len;
          active_idx = 0u;
          active_explicit = 1u;
        }
        return;
      }
      cap = RasCaptureState{};
    } else if (cm == RasCaptureMode::LatexEndEnv) {
      if (cls == SyntaxClass::CloseDelim && sub == kSubDelimBrace) {
        pop_matching_ephemeral(ScopeKind::LatexEnv, 4);
        cap = RasCaptureState{};
      }
      return;
    }

    if (cls == SyntaxClass::XmlClose && sub == kSubXmlClosePrefix) {
      cap = RasCaptureState{};
      cap.mode = static_cast<uint8_t>(RasCaptureMode::XmlClosing);
      const RasFrame* f = find_top_kind(ScopeKind::XmlTag);
      if (f && f->close_len > 0u && f->explicit_trg) {
        for (uint8_t i = 0u; i < f->close_len && i < kMaxCloseSeq; ++i) {
          active_seq[i] = f->close_toks[i];
        }
        active_len = f->close_len;
        active_idx = 0u;
        active_explicit = 1u;
      }
      return;
    }
    if (cls == SyntaxClass::XmlClose && sub == kSubXmlDsmlClose) {
      cap = RasCaptureState{};
      cap.mode = static_cast<uint8_t>(RasCaptureMode::DsmlClosing);
      const RasFrame* f = find_top_kind(ScopeKind::DsmlTag);
      if (f && f->close_len > 0u && f->explicit_trg) {
        for (uint8_t i = 0u; i < f->close_len && i < kMaxCloseSeq; ++i) {
          active_seq[i] = f->close_toks[i];
        }
        active_len = f->close_len;
        active_idx = 0u;
        active_explicit = 1u;
      }
      return;
    }
    if (cls == SyntaxClass::LatexEnd) {
      cap = RasCaptureState{};
      if (sub == kSubLatexWithBrace) {
        cap.mode = static_cast<uint8_t>(RasCaptureMode::LatexEndEnv);
        const RasFrame* f = find_top_kind(ScopeKind::LatexEnv);
        if (f && f->close_len > 0u) {
          for (uint8_t i = 0u; i < f->close_len && i < kMaxCloseSeq; ++i) {
            active_seq[i] = f->close_toks[i];
          }
          active_len = f->close_len;
          active_idx = 0u;
          active_explicit = 1u;
        }
      } else {
        cap.mode = static_cast<uint8_t>(RasCaptureMode::LatexEndNeedBr);
      }
      return;
    }

    if (cls == SyntaxClass::CloseDelim) {
      const ScopeKind k = (sub == kSubDelimBrace)   ? ScopeKind::Brace
                        : (sub == kSubDelimBracket) ? ScopeKind::Bracket
                                                    : ScopeKind::Paren;
      pop_matching_ephemeral(k, 4);
      return;
    }
    if (cls == SyntaxClass::XmlClose && sub == kSubXmlCloseDirect) {
      pop_matching_ephemeral(ScopeKind::XmlTag, 4);
      return;
    }
    if (cls == SyntaxClass::Fence) {
      if (find_top_kind(ScopeKind::Fence) != nullptr) {
        pop_matching_ephemeral(ScopeKind::Fence, kRasDepth);
      } else if (vocab.tok_fence >= 0) {
        RasFrame f{};
        f.close_toks[0] = vocab.tok_fence;
        f.close_len = 1u;
        f.open_pos = pos;
        f.kind = static_cast<uint8_t>(ScopeKind::Fence);
        f.explicit_trg = 0u;
        push_frame_ephemeral(f);
      }
      return;
    }

    if (cls == SyntaxClass::OpenDelim) {
      RasFrame f{};
      f.open_pos = pos;
      f.close_len = 1u;
      f.explicit_trg = 0u;
      if (sub == kSubDelimBrace && vocab.tok_rbrace >= 0) {
        f.kind = static_cast<uint8_t>(ScopeKind::Brace);
        f.close_toks[0] = vocab.tok_rbrace;
        push_frame_ephemeral(f);
      } else if (sub == kSubDelimBracket && vocab.tok_rbracket >= 0) {
        f.kind = static_cast<uint8_t>(ScopeKind::Bracket);
        f.close_toks[0] = vocab.tok_rbracket;
        push_frame_ephemeral(f);
      } else if (sub == kSubDelimParen && vocab.tok_rparen >= 0) {
        f.kind = static_cast<uint8_t>(ScopeKind::Paren);
        f.close_toks[0] = vocab.tok_rparen;
        push_frame_ephemeral(f);
      }
    }
  }
};

class StructuralRas {
 public:
  void reset() noexcept {
    sp_ = 0;
    cap_ = RasCaptureState{};
    undo_head_ = 0u;
    undo_count_ = 0u;
    cap_undo_head_ = 0u;
    cap_undo_count_ = 0u;
    cur_indent_lvl_ = 0u;
    last_tok_ = -1;
  }

  int32_t depth() const noexcept { return sp_; }
  const RasFrame* top() const noexcept { return (sp_ > 0) ? &frames_[static_cast<size_t>(sp_ - 1)] : nullptr; }

  RasEvalSnapshot snapshot(const VocabSyntaxTable& vocab) const noexcept {
    RasEvalSnapshot snap{};
    snap.sp = sp_;
    for (int32_t i = 0; i < sp_; ++i) {
      snap.frames[static_cast<size_t>(i)] = frames_[static_cast<size_t>(i)];
    }
    snap.cap = cap_;
    snap.cur_indent_lvl = cur_indent_lvl_;
    snap.last_tok = last_tok_;

    const RasCaptureMode cm = static_cast<RasCaptureMode>(cap_.mode);
    if (cm == RasCaptureMode::XmlClosing) {
      const RasFrame* f = snap.find_top_kind(ScopeKind::XmlTag);
      if (f && f->close_len > 0u && f->explicit_trg) {
        for (uint8_t i = 0u; i < f->close_len && i < kMaxCloseSeq; ++i) snap.active_seq[i] = f->close_toks[i];
        snap.active_len = f->close_len;
        snap.active_idx = 0u;
        snap.active_explicit = 1u;
      }
    } else if (cm == RasCaptureMode::DsmlClosing) {
      const RasFrame* f = snap.find_top_kind(ScopeKind::DsmlTag);
      if (f && f->close_len > 0u && f->explicit_trg) {
        for (uint8_t i = 0u; i < f->close_len && i < kMaxCloseSeq; ++i) snap.active_seq[i] = f->close_toks[i];
        snap.active_len = f->close_len;
        snap.active_idx = 0u;
        snap.active_explicit = 1u;
      }
    } else if (cm == RasCaptureMode::LatexEndEnv) {
      const RasFrame* f = snap.find_top_kind(ScopeKind::LatexEnv);
      if (f && f->close_len > 0u) {
        for (uint8_t i = 0u; i < f->close_len && i < kMaxCloseSeq; ++i) snap.active_seq[i] = f->close_toks[i];
        snap.active_len = f->close_len;
        snap.active_idx = 0u;
        snap.active_explicit = 1u;
      }
    } else if (cm == RasCaptureMode::LatexEndNeedBr) {
      const RasFrame* f = snap.find_top_kind(ScopeKind::LatexEnv);
      if (f && f->close_len > 0u && vocab.tok_lbrace >= 0) {
        snap.active_seq[0] = vocab.tok_lbrace;
        uint8_t k = 1u;
        for (uint8_t i = 0u; i < f->close_len && k < kMaxCloseSeq; ++i) snap.active_seq[k++] = f->close_toks[i];
        snap.active_len = k;
        snap.active_idx = 0u;
        snap.active_explicit = 1u;
      }
    }
    return snap;
  }

  void on_token(int32_t tok, uint32_t pos, const VocabSyntaxTable& vocab) noexcept {
    last_tok_ = tok;
    if (!vocab.initialized_ || tok < 0) return;

    const RasCaptureState prev_cap = cap_;
    const SyntaxClass cls = vocab.get_class(tok);
    const uint8_t sub = vocab.get_sub(tok);

    if (cls == SyntaxClass::Newline) cur_indent_lvl_ = sub;
    else if (cls == SyntaxClass::Whitespace && cur_indent_lvl_ == 0u) cur_indent_lvl_ = sub;

    const RasCaptureMode cm = static_cast<RasCaptureMode>(cap_.mode);

    // 1. Active multi-token capture state machines (XML / DSML / LaTeX)
    if (cm == RasCaptureMode::XmlTagName || cm == RasCaptureMode::DsmlTagName) {
      const ScopeKind sk = (cm == RasCaptureMode::DsmlTagName) ? ScopeKind::DsmlTag : ScopeKind::XmlTag;
      if ((cls == SyntaxClass::XmlClose && sub == kSubXmlGt) || tok == vocab.tok_gt) {
        if (cap_.len > 0u && vocab.tok_gt >= 0) {
          RasFrame f{};
          f.open_pos = pos;
          f.kind = static_cast<uint8_t>(sk);
          f.explicit_trg = 1u;
          f.indent_lvl = cur_indent_lvl_;
          uint8_t n = 0u;
          for (uint8_t i = 0u; i < cap_.len && n + 1u < kMaxCloseSeq; ++i) f.close_toks[n++] = cap_.toks[i];
          f.close_toks[n++] = vocab.tok_gt;
          f.close_len = n;
          push_frame(f, pos);
        }
        cap_ = RasCaptureState{};
        record_cap_undo(prev_cap, pos);
        return;
      }
      if ((cls == SyntaxClass::XmlClose && sub == kSubXmlSelfClose) || tok == vocab.tok_xml_self_close) {
        cap_ = RasCaptureState{};
        record_cap_undo(prev_cap, pos);
        return;
      }
      if (cls == SyntaxClass::Whitespace || cls == SyntaxClass::Newline) {
        if (cap_.len > 0u) {
          cap_.mode = static_cast<uint8_t>(RasCaptureMode::XmlAttrs);
          cap_.pad = static_cast<uint8_t>(sk);
        } else {
          cap_ = RasCaptureState{};
        }
        record_cap_undo(prev_cap, pos);
        return;
      }
      if (cap_.len < 2u && cls != SyntaxClass::OpenDelim && cls != SyntaxClass::CloseDelim &&
          cls != SyntaxClass::XmlOpen && cls != SyntaxClass::XmlClose) {
        cap_.toks[cap_.len++] = tok;
        record_cap_undo(prev_cap, pos);
        return;
      }
      if (cap_.len > 0u) {
        cap_.mode = static_cast<uint8_t>(RasCaptureMode::XmlAttrs);
        cap_.pad = static_cast<uint8_t>(sk);
      } else {
        cap_ = RasCaptureState{};
      }
      record_cap_undo(prev_cap, pos);
      return;
    }

    if (cm == RasCaptureMode::XmlAttrs) {
      if ((cls == SyntaxClass::XmlClose && sub == kSubXmlGt) || tok == vocab.tok_gt) {
        if (cap_.len > 0u) {
          RasFrame f{};
          f.open_pos = pos;
          f.kind = (cap_.pad != 0u) ? cap_.pad : static_cast<uint8_t>(ScopeKind::XmlTag);
          f.explicit_trg = (cap_.explicit_f != 0u) ? 1u : 0u;
          f.indent_lvl = cur_indent_lvl_;
          uint8_t n = 0u;
          for (uint8_t i = 0u; i < cap_.len && n < kMaxCloseSeq; ++i) f.close_toks[n++] = cap_.toks[i];
          if (cap_.explicit_f == 1u && n > 0u && f.close_toks[n - 1] != vocab.tok_gt &&
              vocab.tok_gt >= 0 && n < kMaxCloseSeq) {
            f.close_toks[n++] = vocab.tok_gt;
          }
          f.close_len = n;
          push_frame(f, pos);
        }
        cap_ = RasCaptureState{};
        record_cap_undo(prev_cap, pos);
        return;
      }
      if ((cls == SyntaxClass::XmlClose && sub == kSubXmlSelfClose) || tok == vocab.tok_xml_self_close) {
        cap_ = RasCaptureState{};
        record_cap_undo(prev_cap, pos);
        return;
      }
      if (cls == SyntaxClass::XmlOpen) {
        cap_ = RasCaptureState{};
        record_cap_undo(prev_cap, pos);
      } else {
        return;
      }
    }

    if (cm == RasCaptureMode::XmlClosing || cm == RasCaptureMode::DsmlClosing) {
      const ScopeKind sk = (cm == RasCaptureMode::DsmlClosing) ? ScopeKind::DsmlTag : ScopeKind::XmlTag;
      if ((cls == SyntaxClass::XmlClose && sub == kSubXmlGt) || tok == vocab.tok_gt) {
        pop_matching(sk, pos, 4);
        cap_ = RasCaptureState{};
        record_cap_undo(prev_cap, pos);
        return;
      }
      if (cls == SyntaxClass::Newline || cls == SyntaxClass::OpenDelim || cls == SyntaxClass::CloseDelim) {
        cap_ = RasCaptureState{};
        record_cap_undo(prev_cap, pos);
      } else {
        if (cls == SyntaxClass::XmlClose && sub == kSubXmlCloseDirect) {
          pop_matching(sk, pos, 4);
          cap_ = RasCaptureState{};
          record_cap_undo(prev_cap, pos);
        }
        return;
      }
    }

    if (cm == RasCaptureMode::LatexNeedBrace) {
      if (cls == SyntaxClass::OpenDelim && sub == kSubDelimBrace) {
        cap_.mode = static_cast<uint8_t>(RasCaptureMode::LatexEnvName);
        cap_.len = 0u;
        record_cap_undo(prev_cap, pos);
        return;
      }
      cap_ = RasCaptureState{};
      record_cap_undo(prev_cap, pos);
    } else if (cm == RasCaptureMode::LatexEnvName) {
      if (cls == SyntaxClass::CloseDelim && sub == kSubDelimBrace) {
        if (cap_.len > 0u && vocab.tok_rbrace >= 0) {
          RasFrame f{};
          f.open_pos = pos;
          f.kind = static_cast<uint8_t>(ScopeKind::LatexEnv);
          f.explicit_trg = 1u;
          f.indent_lvl = cur_indent_lvl_;
          uint8_t n = 0u;
          for (uint8_t i = 0u; i < cap_.len && n + 1u < kMaxCloseSeq; ++i) f.close_toks[n++] = cap_.toks[i];
          f.close_toks[n++] = vocab.tok_rbrace;
          f.close_len = n;
          push_frame(f, pos);
        }
        cap_ = RasCaptureState{};
        record_cap_undo(prev_cap, pos);
        return;
      }
      if (cap_.len < 2u && cls != SyntaxClass::Newline && cls != SyntaxClass::Whitespace) {
        cap_.toks[cap_.len++] = tok;
        record_cap_undo(prev_cap, pos);
        return;
      }
      cap_ = RasCaptureState{};
      record_cap_undo(prev_cap, pos);
    } else if (cm == RasCaptureMode::LatexEndNeedBr) {
      if (cls == SyntaxClass::OpenDelim && sub == kSubDelimBrace) {
        cap_.mode = static_cast<uint8_t>(RasCaptureMode::LatexEndEnv);
        record_cap_undo(prev_cap, pos);
        return;
      }
      cap_ = RasCaptureState{};
      record_cap_undo(prev_cap, pos);
    } else if (cm == RasCaptureMode::LatexEndEnv) {
      if (cls == SyntaxClass::CloseDelim && sub == kSubDelimBrace) {
        pop_matching(ScopeKind::LatexEnv, pos, 4);
        cap_ = RasCaptureState{};
        record_cap_undo(prev_cap, pos);
        return;
      }
      if (cls == SyntaxClass::Newline) {
        cap_ = RasCaptureState{};
        record_cap_undo(prev_cap, pos);
      }
      return;
    }

    // 2. Registered direct pairs (<think> -> </think>, tool_call_begin -> tool_call_end, etc.)
    if (const DirectScopePair* dp = vocab.find_pair(tok)) {
      if (dp->open_sub == 0u) {
        RasFrame f{};
        f.open_pos = pos;
        f.kind = dp->kind;
        f.close_len = dp->close_len;
        f.close_toks[0] = dp->close_tok[0];
        f.close_toks[1] = dp->close_tok[1];
        f.explicit_trg = (dp->close_len >= 2u) ? 1u : 0u;
        f.indent_lvl = cur_indent_lvl_;
        push_frame(f, pos);
        return;
      } else {
        cap_ = RasCaptureState{};
        cap_.mode = static_cast<uint8_t>(RasCaptureMode::XmlAttrs);
        cap_.len = dp->close_len;
        cap_.toks[0] = dp->close_tok[0];
        cap_.toks[1] = dp->close_tok[1];
        cap_.explicit_f = 2u;
        cap_.pad = dp->kind;
        record_cap_undo(prev_cap, pos);
        return;
      }
    }

    // 3. Standard syntax-class openers & closers
    switch (cls) {
      case SyntaxClass::OpenDelim: {
        RasFrame f{};
        f.open_pos = pos;
        f.close_len = 1u;
        f.explicit_trg = 0u;
        f.indent_lvl = cur_indent_lvl_;
        if (sub == kSubDelimBrace && vocab.tok_rbrace >= 0) {
          f.kind = static_cast<uint8_t>(ScopeKind::Brace);
          f.close_toks[0] = vocab.tok_rbrace;
          push_frame(f, pos);
        } else if (sub == kSubDelimBracket && vocab.tok_rbracket >= 0) {
          f.kind = static_cast<uint8_t>(ScopeKind::Bracket);
          f.close_toks[0] = vocab.tok_rbracket;
          push_frame(f, pos);
        } else if (sub == kSubDelimParen && vocab.tok_rparen >= 0) {
          f.kind = static_cast<uint8_t>(ScopeKind::Paren);
          f.close_toks[0] = vocab.tok_rparen;
          push_frame(f, pos);
        }
        break;
      }
      case SyntaxClass::CloseDelim: {
        const ScopeKind k = (sub == kSubDelimBrace)   ? ScopeKind::Brace
                          : (sub == kSubDelimBracket) ? ScopeKind::Bracket
                                                      : ScopeKind::Paren;
        pop_matching(k, pos, 4);
        break;
      }
      case SyntaxClass::XmlOpen: {
        if (sub == kSubXmlLt) {
          cap_ = RasCaptureState{};
          cap_.mode = static_cast<uint8_t>(RasCaptureMode::XmlTagName);
          cap_.explicit_f = 1u;
          record_cap_undo(prev_cap, pos);
        } else if (sub == kSubXmlDsmlOpen) {
          cap_ = RasCaptureState{};
          cap_.mode = static_cast<uint8_t>(RasCaptureMode::DsmlTagName);
          cap_.explicit_f = 1u;
          record_cap_undo(prev_cap, pos);
        }
        break;
      }
      case SyntaxClass::XmlClose: {
        if (sub == kSubXmlClosePrefix) {
          cap_ = RasCaptureState{};
          cap_.mode = static_cast<uint8_t>(RasCaptureMode::XmlClosing);
          record_cap_undo(prev_cap, pos);
        } else if (sub == kSubXmlDsmlClose) {
          cap_ = RasCaptureState{};
          cap_.mode = static_cast<uint8_t>(RasCaptureMode::DsmlClosing);
          record_cap_undo(prev_cap, pos);
        } else if (sub == kSubXmlCloseDirect) {
          pop_matching(ScopeKind::XmlTag, pos, 4);
        }
        break;
      }
      case SyntaxClass::LatexBegin: {
        cap_ = RasCaptureState{};
        cap_.mode = static_cast<uint8_t>((sub == kSubLatexWithBrace) ? RasCaptureMode::LatexEnvName
                                                                     : RasCaptureMode::LatexNeedBrace);
        record_cap_undo(prev_cap, pos);
        break;
      }
      case SyntaxClass::LatexEnd: {
        cap_ = RasCaptureState{};
        cap_.mode = static_cast<uint8_t>((sub == kSubLatexWithBrace) ? RasCaptureMode::LatexEndEnv
                                                                     : RasCaptureMode::LatexEndNeedBr);
        record_cap_undo(prev_cap, pos);
        break;
      }
      case SyntaxClass::Fence: {
        bool has_fence = false;
        for (int32_t i = sp_ - 1; i >= 0; --i) {
          if (frames_[static_cast<size_t>(i)].kind == static_cast<uint8_t>(ScopeKind::Fence)) {
            has_fence = true;
            break;
          }
        }
        if (has_fence) {
          while (sp_ > 0) {
            const bool is_f = (frames_[static_cast<size_t>(sp_ - 1)].kind ==
                               static_cast<uint8_t>(ScopeKind::Fence));
            pop_at(sp_ - 1, pos);
            if (is_f) break;
          }
        } else if (vocab.tok_fence >= 0) {
          RasFrame f{};
          f.open_pos = pos;
          f.kind = static_cast<uint8_t>(ScopeKind::Fence);
          f.close_toks[0] = vocab.tok_fence;
          f.close_len = 1u;
          f.explicit_trg = 0u;
          f.indent_lvl = cur_indent_lvl_;
          push_frame(f, pos);
        }
        break;
      }
      default:
        break;
    }
  }

  void rollback_to(uint32_t new_pos) noexcept {
    while (undo_count_ > 0u) {
      const uint32_t idx = (undo_head_ + static_cast<uint32_t>(kRasUndoCap) - 1u) %
                           static_cast<uint32_t>(kRasUndoCap);
      const RasUndoRecord& rec = undo_[idx];
      if (rec.pos < new_pos) break;
      undo_head_ = idx;
      --undo_count_;

      if (rec.op == static_cast<uint8_t>(RasUndoOp::Push)) {
        if (sp_ > 0) --sp_;
      } else if (rec.op == static_cast<uint8_t>(RasUndoOp::Pop)) {
        if (sp_ < kRasDepth) {
          const int32_t ins = std::min<int32_t>(sp_, static_cast<int32_t>(rec.pop_idx));
          for (int32_t j = sp_; j > ins; --j) {
            frames_[static_cast<size_t>(j)] = frames_[static_cast<size_t>(j - 1)];
          }
          frames_[static_cast<size_t>(ins)] = rec.frame;
          ++sp_;
        }
      }
    }
    while (sp_ > 0 && frames_[static_cast<size_t>(sp_ - 1)].open_pos >= new_pos) {
      --sp_;
    }

    bool cap_rewound = false;
    while (cap_undo_count_ > 0u) {
      const uint32_t idx = (cap_undo_head_ + static_cast<uint32_t>(kRasUndoCap) - 1u) %
                           static_cast<uint32_t>(kRasUndoCap);
      const RasCaptureUndo& crec = cap_undo_[idx];
      if (crec.pos < new_pos) break;
      cap_ = crec.prev;
      cap_undo_head_ = idx;
      --cap_undo_count_;
      cap_rewound = true;
    }
    if (!cap_rewound && cap_.mode != 0u && undo_count_ == 0u && cap_undo_count_ == 0u) {
      cap_ = RasCaptureState{};
    }
  }

 private:
  void push_frame(const RasFrame& f, uint32_t pos) noexcept {
    if (sp_ < kRasDepth) {
      frames_[static_cast<size_t>(sp_++)] = f;
    } else {
      for (int32_t i = 0; i + 1 < kRasDepth; ++i) {
        frames_[static_cast<size_t>(i)] = frames_[static_cast<size_t>(i + 1)];
      }
      frames_[static_cast<size_t>(kRasDepth - 1)] = f;
    }
    RasUndoRecord rec{};
    rec.pos = pos;
    rec.op = static_cast<uint8_t>(RasUndoOp::Push);
    undo_[undo_head_] = rec;
    undo_head_ = (undo_head_ + 1u) % static_cast<uint32_t>(kRasUndoCap);
    if (undo_count_ < static_cast<uint32_t>(kRasUndoCap)) ++undo_count_;
  }

  void pop_at(int32_t idx, uint32_t pos) noexcept {
    if (idx < 0 || idx >= sp_) return;
    RasUndoRecord rec{};
    rec.frame = frames_[static_cast<size_t>(idx)];
    rec.pos = pos;
    rec.op = static_cast<uint8_t>(RasUndoOp::Pop);
    rec.pop_idx = static_cast<uint8_t>(idx);
    undo_[undo_head_] = rec;
    undo_head_ = (undo_head_ + 1u) % static_cast<uint32_t>(kRasUndoCap);
    if (undo_count_ < static_cast<uint32_t>(kRasUndoCap)) ++undo_count_;

    for (int32_t j = idx; j + 1 < sp_; ++j) {
      frames_[static_cast<size_t>(j)] = frames_[static_cast<size_t>(j + 1)];
    }
    --sp_;
  }

  void pop_matching(ScopeKind k, uint32_t pos, int32_t max_search) noexcept {
    const int32_t lo = std::max<int32_t>(0, sp_ - max_search);
    for (int32_t i = sp_ - 1; i >= lo; --i) {
      if (frames_[static_cast<size_t>(i)].kind == static_cast<uint8_t>(k)) {
        pop_at(i, pos);
        return;
      }
    }
  }

  void record_cap_undo(const RasCaptureState& prev, uint32_t pos) noexcept {
    cap_undo_[cap_undo_head_] = RasCaptureUndo{prev, pos};
    cap_undo_head_ = (cap_undo_head_ + 1u) % static_cast<uint32_t>(kRasUndoCap);
    if (cap_undo_count_ < static_cast<uint32_t>(kRasUndoCap)) ++cap_undo_count_;
  }

  std::array<RasFrame, static_cast<size_t>(kRasDepth)>        frames_{};
  std::array<RasUndoRecord, static_cast<size_t>(kRasUndoCap)> undo_{};
  std::array<RasCaptureUndo, static_cast<size_t>(kRasUndoCap)> cap_undo_{};
  RasCaptureState cap_{};
  int32_t  sp_             = 0;
  uint32_t undo_head_      = 0u;
  uint32_t undo_count_     = 0u;
  uint32_t cap_undo_head_  = 0u;
  uint32_t cap_undo_count_ = 0u;
  int32_t  last_tok_       = -1;
  uint8_t  cur_indent_lvl_ = 0u;
};

// ============================================================================
// TAGE Lookup & Rollout Results
// ============================================================================

struct TageSingleLookup {
  int32_t pred_tok            = -1;
  int32_t alt_tok             = -1;
  int32_t prov_table          = -1;
  int32_t alt_table           = -1;
  uint8_t provider_len        = 0u;
  int8_t  provider_ctr        = 0;
  uint8_t provider_u          = 0u;
  uint8_t run_hint            = 0u;
  float   p_hat               = 0.0f;
  bool    used_alt            = false;
  bool    skip_dspark_eligible = false;
};

struct PredictChainResult {
  int32_t length               = 0;
  int32_t skip_eligible_prefix = 0;
  int32_t ras_explicit_prefix  = 0;
  int32_t tokens[kMaxDraftSteps]{};
  float   p_hat[kMaxDraftSteps]{};
  int32_t alt_token[kMaxDraftSteps]{};
  uint8_t provider_len[kMaxDraftSteps]{};
  int8_t  provider_ctr[kMaxDraftSteps]{};
  uint8_t provider_u[kMaxDraftSteps]{};
  uint8_t from_ras[kMaxDraftSteps]{};
  bool    skip_dspark_eligible = false;
  float   expected_accepted    = 0.0f;
};

struct TageRasStats {
  uint64_t tokens_committed  = 0u;
  uint64_t tage_hits         = 0u;
  uint64_t tage_misses       = 0u;
  uint64_t tage_allocs       = 0u;
  uint64_t tage_u_decrements = 0u;
  uint64_t ras_explicit_hits = 0u;
  uint64_t age_sweeps        = 0u;
};

struct TageRasConfig {
  int32_t  bypass_min_len          = 3;
  int32_t  bypass_min_prov_len     = 3;
  int8_t   bypass_min_ctr          = 2;
  uint8_t  bypass_min_u            = 0u;
  float    bypass_min_expected_acc = 2.1f;
  float    rollout_min_step_p      = 0.52f;
  bool     dual_cold_alloc         = true;
  uint32_t age_stride_entries      = 4u;
};

// ============================================================================
// Per-Request Rolling History + Hash + 64-Deep RAS State (~3.85 KiB, 0 alloc!)
// ============================================================================

struct SlotState {
  std::array<int32_t, static_cast<size_t>(kSlotRingCap)> tok_ring{};
  std::array<uint64_t, static_cast<size_t>(kNumTables)>  hashes{};
  uint32_t      total_len = 0u;
  uint32_t      valid_len = 0u;
  StructuralRas ras{};

  void reset() noexcept {
    tok_ring.fill(0);
    hashes.fill(0ULL);
    total_len = 0u;
    valid_len = 0u;
    ras.reset();
  }

  inline int32_t recent_tok(uint32_t age) const noexcept {
    if (age >= valid_len) return -1;
    const uint32_t idx = (total_len - 1u - age) & kSlotRingMask;
    return tok_ring[static_cast<size_t>(idx)];
  }
};

// ============================================================================
// Grace L3-Resident 8-Table Geometric Tagged TAGE + 64-Deep RAS (<= 3.5 MiB!)
// ============================================================================

class TageRasEngine {
 public:
  explicit TageRasEngine(const TageRasConfig& cfg = TageRasConfig{}) noexcept : cfg_(cfg) {
    init_pow_tables();
    reset_all();
    vocab_.init_ds1214_builtin();
  }

  static constexpr size_t memory_footprint_bytes() noexcept { return sizeof(TageRasEngine); }
  static constexpr size_t tage_tables_bytes() noexcept { return sizeof(tables_); }

  const TageRasConfig& config() const noexcept { return cfg_; }
  void set_config(const TageRasConfig& cfg) noexcept { cfg_ = cfg; }
  const TageRasStats& stats() const noexcept { return stats_; }
  void reset_stats() noexcept { stats_ = TageRasStats{}; }

  VocabSyntaxTable& vocab() noexcept { return vocab_; }
  const VocabSyntaxTable& vocab() const noexcept { return vocab_; }

  void init_ds1214(const uint64_t* literal_bits = nullptr, size_t literal_words = 0u) noexcept {
    vocab_.init_ds1214_builtin(literal_bits, literal_words);
    for (int32_t s = 0; s < kMaxActiveSlots; ++s) {
      if (slots_[static_cast<size_t>(s)].valid_len > 0u) {
        recompute_slot_hashes(slots_[static_cast<size_t>(s)]);
      }
    }
  }

  void init_vocab(const char* const* token_strs, int32_t vocab_size) {
    vocab_.init_from_vocab(token_strs, vocab_size);
    for (int32_t s = 0; s < kMaxActiveSlots; ++s) {
      if (slots_[static_cast<size_t>(s)].valid_len > 0u) {
        recompute_slot_hashes(slots_[static_cast<size_t>(s)]);
      }
    }
  }

  void reset_all() noexcept {
    for (int32_t t = 0; t < kNumTables; ++t) {
      tables_[static_cast<size_t>(t)].fill(TageEntry{});
    }
    for (int32_t s = 0; s < kMaxActiveSlots; ++s) {
      slots_[static_cast<size_t>(s)].reset();
    }
    use_alt_on_na_ = 0;
    age_cursor_ = 0u;
    alloc_tick_ = 0u;
    stats_ = TageRasStats{};
  }

  void reset_slot(int32_t slot_id) noexcept {
    if (slot_id < 0 || slot_id >= kMaxActiveSlots) return;
    slots_[static_cast<size_t>(slot_id)].reset();
  }

  const StructuralRas* slot_ras(int32_t slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= kMaxActiveSlots) return nullptr;
    return &slots_[static_cast<size_t>(slot_id)].ras;
  }

  // ---- External SlotState API (used by CopySrc for zero-contention per-request state) ----

  void on_token_state(SlotState& st, int32_t actual) noexcept {
    if (actual < 0) return;
    if (st.valid_len > 0u) {
      update_tage_tables(st.hashes.data(), st.valid_len, actual);
    }
    const uint32_t pos = st.total_len;
    advance_slot_hashes_o1(st, actual);
    st.tok_ring[static_cast<size_t>(pos & kSlotRingMask)] = actual;
    ++st.total_len;
    if (st.valid_len < static_cast<uint32_t>(kSlotRingCap)) ++st.valid_len;
    st.ras.on_token(actual, pos, vocab_);
    ++stats_.tokens_committed;
    if (cfg_.age_stride_entries > 0u) {
      age_entries_amortized(cfg_.age_stride_entries);
    }
  }

  void on_tokens_state(SlotState& st, const int32_t* tokens, size_t n) noexcept {
    if (!tokens || n == 0u) return;
    for (size_t i = 0; i < n; ++i) {
      on_token_state(st, tokens[i]);
    }
  }

  void rollback_state(SlotState& st, uint32_t n_rewind) const noexcept {
    if (n_rewind == 0u) return;
    if (n_rewind >= st.total_len) {
      st.reset();
      return;
    }
    st.total_len -= n_rewind;
    st.valid_len = (n_rewind >= st.valid_len) ? 0u : (st.valid_len - n_rewind);
    recompute_slot_hashes(st);
    st.ras.rollback_to(st.total_len);
  }

  TageSingleLookup lookup_state(const SlotState& st) const noexcept {
    if (st.valid_len == 0u) return TageSingleLookup{};
    return lookup_tage_tables(st.hashes.data(), st.valid_len);
  }

  // Strictly read-only multi-step rollout from SlotState (stack-only, zero heap allocs!).
  PredictChainResult predict_chain_state(const SlotState& st,
                                         int32_t max_len = kMaxDraftSteps) const noexcept {
    PredictChainResult out{};
    if (st.valid_len == 0u || max_len <= 0) return out;
    const int32_t steps = std::min(max_len, kMaxDraftSteps);

    int32_t win[kMaxHistoryLen + kMaxDraftSteps]{};
    const uint32_t keep = std::min<uint32_t>(st.valid_len, static_cast<uint32_t>(kMaxHistoryLen));
    for (uint32_t i = 0u; i < keep; ++i) {
      win[i] = st.recent_tok(keep - 1u - i);
    }
    uint64_t hashes[kNumTables];
    for (int32_t t = 0; t < kNumTables; ++t) hashes[t] = st.hashes[static_cast<size_t>(t)];
    RasEvalSnapshot ras_snap = st.ras.snapshot(vocab_);
    return rollout_internal(win, keep, hashes, &ras_snap, st.total_len, steps);
  }

  // Strictly read-only Post-DSpark / Post-PLD tail chaining:
  // Virtually advances [st, prefix[0..plen-1]] without mutating committed tables or RAS,
  // then rolls out high-confidence TAGE_RAS continuations!
  int32_t query_post_dspark_chain_state(const SlotState& st,
                                        const int32_t* prefix,
                                        int32_t plen,
                                        int32_t max_extra,
                                        int32_t* out_tokens,
                                        float min_step_p = 0.72f) const noexcept {
    if (!out_tokens || max_extra <= 0) return 0;
    if (st.valid_len == 0u && (!prefix || plen <= 0)) return 0;

    int32_t win[kMaxHistoryLen + kMaxDraftSteps + 32]{};
    const uint32_t keep = std::min<uint32_t>(st.valid_len, static_cast<uint32_t>(kMaxHistoryLen));
    size_t cur_len = 0u;
    for (uint32_t i = 0u; i < keep; ++i) {
      win[cur_len++] = st.recent_tok(keep - 1u - i);
    }

    uint64_t hashes[kNumTables];
    for (int32_t t = 0; t < kNumTables; ++t) hashes[t] = st.hashes[static_cast<size_t>(t)];
    RasEvalSnapshot ras_snap = st.ras.snapshot(vocab_);

    uint32_t sim_pos = st.total_len;
    const int32_t d_take = (prefix && plen > 0) ? std::min<int32_t>(plen, 32) : 0;
    for (int32_t d = 0; d < d_take; ++d) {
      const int32_t dt = prefix[d];
      if (dt < 0) break;
      advance_hashes_with_win(hashes, win, cur_len, dt);
      if (cur_len < sizeof(win) / sizeof(win[0])) {
        win[cur_len++] = dt;
      }
      ras_snap.step_ephemeral(dt, sim_pos++, vocab_);
    }

    int32_t tail[kMaxHistoryLen + kMaxDraftSteps]{};
    const size_t tkeep = std::min<size_t>(cur_len, static_cast<size_t>(kMaxHistoryLen));
    for (size_t i = 0u; i < tkeep; ++i) {
      tail[i] = win[cur_len - tkeep + i];
    }

    const int32_t steps = std::min(max_extra, kMaxDraftSteps);
    const PredictChainResult ch = rollout_internal(tail, tkeep, hashes, &ras_snap, sim_pos, steps);

    int32_t n = 0;
    for (int32_t j = 0; j < ch.length; ++j) {
      const bool strong = (ch.from_ras[j] != 0u && ch.p_hat[j] >= 0.90f) ||
                          (ch.provider_len[j] >= 3u && ch.p_hat[j] >= min_step_p) ||
                          (ch.provider_ctr[j] >= 3 && ch.p_hat[j] >= 0.88f);
      if (!strong) break;
      out_tokens[n++] = ch.tokens[j];
    }
    return n;
  }

  // ---- Standalone slot-ID API (for tests & direct callers) ----

  void on_tokens_committed(int32_t slot_id, const int32_t* tokens, size_t n) noexcept {
    if (slot_id < 0 || slot_id >= kMaxActiveSlots) return;
    on_tokens_state(slots_[static_cast<size_t>(slot_id)], tokens, n);
  }

  void rollback_slot(int32_t slot_id, uint32_t n_rewind) noexcept {
    if (slot_id < 0 || slot_id >= kMaxActiveSlots) return;
    rollback_state(slots_[static_cast<size_t>(slot_id)], n_rewind);
  }

  PredictChainResult predict_chain_slot(int32_t slot_id,
                                        int32_t max_len = kMaxDraftSteps) const noexcept {
    if (slot_id < 0 || slot_id >= kMaxActiveSlots) return PredictChainResult{};
    return predict_chain_state(slots_[static_cast<size_t>(slot_id)], max_len);
  }

  int32_t query_post_dspark_chain(int32_t slot_id,
                                  const int32_t* dspark_tokens,
                                  int32_t dspark_len,
                                  int32_t max_extra,
                                  int32_t* out_tokens,
                                  float min_step_p = 0.72f) const noexcept {
    if (slot_id < 0 || slot_id >= kMaxActiveSlots) return 0;
    return query_post_dspark_chain_state(slots_[static_cast<size_t>(slot_id)],
                                         dspark_tokens, dspark_len, max_extra,
                                         out_tokens, min_step_p);
  }

  // Global lazy L3-resident engine singleton (0 bytes touched when DSGB10_TAGE_RAS=0).
  static TageRasEngine& global(const uint64_t* literal_bits = nullptr,
                               size_t literal_words = 0u) noexcept {
    static TageRasEngine eng;
    if (literal_bits && eng.vocab_.literal_bits_ == nullptr) {
      eng.vocab_.set_literal_bits(literal_bits, literal_words);
    }
    return eng;
  }

 private:
  void init_pow_tables() noexcept {
    for (int32_t t = 0; t < kNumTables; ++t) {
      pow_b_len_m1_[static_cast<size_t>(t)] = pow_u64(kPolyBase[t], kHistoryLengths[t] - 1);
    }
  }

  inline uint64_t symbol_hash_for_table(int32_t t, int32_t tok) const noexcept {
    const uint32_t sym = (t < kExactTables) ? static_cast<uint32_t>(tok) : vocab_.path_symbol(tok);
    return hash_symbol_u64(sym);
  }

  inline void compute_idx_tag(int32_t t, const uint64_t* hashes,
                              uint32_t& out_idx, uint16_t& out_tag) const noexcept {
    // T0..T4 (L=1,2,3,5,8) hash exact token IDs;
    // T5..T7 (L=13,21,34) hash pure structural PHIST (abstracting free identifiers/numbers
    // while preserving exact keywords/punctuation/delimiters/quotes/tags) so JSON keys,
    // table columns, and code structure predict cleanly right across unseen variable values!
    const uint64_t m = splitmix64(hashes[t] ^ kTableSalt[t]);
    out_idx = static_cast<uint32_t>(m) & kTableMask;
    uint16_t tg = static_cast<uint16_t>((m >> 16) & 0xFFFFu);
    if (tg == 0u) tg = 1u;
    out_tag = tg;
  }

  static inline float calibrate_p_hat(int8_t ctr, uint8_t u, uint8_t prov_len) noexcept {
    float base = 0.25f;
    if (ctr >= 3)      base = 0.88f;
    else if (ctr == 2) base = 0.78f;
    else if (ctr == 1) base = 0.64f;
    else if (ctr == 0) base = 0.46f;
    else               base = 0.18f;

    if (prov_len >= 13u)     base += 0.05f;
    else if (prov_len >= 5u) base += 0.03f;
    if (u >= 2u)             base += 0.03f;
    else if (u >= 1u)        base += 0.02f;
    return std::min(0.97f, std::max(0.05f, base));
  }

  static inline float compute_expected_acc(const float* p_hat, int32_t len) noexcept {
    float surv = 1.0f;
    float e = 0.0f;
    for (int32_t j = 0; j < len; ++j) {
      surv *= std::max(0.0f, std::min(1.0f, p_hat[j]));
      e += surv;
    }
    return e;
  }

  void recompute_slot_hashes(SlotState& st) const noexcept {
    for (int32_t t = 0; t < kNumTables; ++t) {
      const uint32_t L = static_cast<uint32_t>(kHistoryLengths[t]);
      const uint32_t take = std::min<uint32_t>(st.valid_len, L);
      uint64_t h = 0ULL;
      for (uint32_t i = 0u; i < take; ++i) {
        const int32_t tok = st.recent_tok(take - 1u - i);
        h = h * kPolyBase[t] + symbol_hash_for_table(t, tok);
      }
      st.hashes[static_cast<size_t>(t)] = h;
    }
  }

  void advance_slot_hashes_o1(SlotState& st, int32_t new_tok) const noexcept {
    for (int32_t t = 0; t < kNumTables; ++t) {
      const uint32_t L = static_cast<uint32_t>(kHistoryLengths[t]);
      const uint64_t h_new = symbol_hash_for_table(t, new_tok);
      if (L == 1u) {
        st.hashes[0] = h_new;
      } else if (st.valid_len + 1u <= L) {
        st.hashes[static_cast<size_t>(t)] = st.hashes[static_cast<size_t>(t)] * kPolyBase[t] + h_new;
      } else {
        const int32_t old_tok = st.recent_tok(L - 1u);
        const uint64_t h_old = symbol_hash_for_table(t, old_tok);
        const uint64_t dropped = st.hashes[static_cast<size_t>(t)] -
                                 h_old * pow_b_len_m1_[static_cast<size_t>(t)];
        st.hashes[static_cast<size_t>(t)] = dropped * kPolyBase[t] + h_new;
      }
    }
  }

  void advance_hashes_with_win(uint64_t hashes[kNumTables],
                               const int32_t* win,
                               size_t cur_len,
                               int32_t new_tok) const noexcept {
    for (int32_t t = 0; t < kNumTables; ++t) {
      const size_t L = static_cast<size_t>(kHistoryLengths[t]);
      const uint64_t h_new = symbol_hash_for_table(t, new_tok);
      if (L == 1u) {
        hashes[0] = h_new;
      } else if (cur_len + 1u < L) {
        hashes[t] = hashes[t] * kPolyBase[t] + h_new;
      } else if (cur_len + 1u == L) {
        uint64_t h = 0ULL;
        for (size_t i = 0u; i < cur_len; ++i) {
          h = h * kPolyBase[t] + symbol_hash_for_table(t, win[i]);
        }
        hashes[t] = h * kPolyBase[t] + h_new;
      } else {
        const int32_t old_tok = win[cur_len - L];
        const uint64_t h_old = symbol_hash_for_table(t, old_tok);
        const uint64_t dropped = hashes[t] - h_old * pow_b_len_m1_[static_cast<size_t>(t)];
        hashes[t] = dropped * kPolyBase[t] + h_new;
      }
    }
  }

  TageSingleLookup lookup_tage_tables(const uint64_t* hashes, uint32_t valid_len) const noexcept {
    TageSingleLookup res{};
    int32_t prov_t = -1;
    int32_t alt_t = -1;
    uint32_t prov_idx = 0u;
    uint32_t alt_idx = 0u;

    for (int32_t t = kNumTables - 1; t >= 0; --t) {
      if (valid_len < static_cast<uint32_t>(kHistoryLengths[t])) continue;
      uint32_t idx = 0u;
      uint16_t tag = 0u;
      compute_idx_tag(t, hashes, idx, tag);
      const TageEntry& e = tables_[static_cast<size_t>(t)][idx];
      if (e.tag == tag && e.pred_tok >= 0) {
        if (prov_t < 0) {
          prov_t = t;
          prov_idx = idx;
        } else {
          alt_t = t;
          alt_idx = idx;
          break;
        }
      }
    }

    if (prov_t < 0) return res;

    const TageEntry& prov = tables_[static_cast<size_t>(prov_t)][prov_idx];
    res.prov_table = prov_t;
    res.alt_table = alt_t;

    bool choose_alt = false;
    if (alt_t >= 0) {
      const TageEntry& alt = tables_[static_cast<size_t>(alt_t)][alt_idx];
      if (((prov.ctr <= 0 && prov.usefulness() == 0u && use_alt_on_na_ > 0) || prov.ctr < 0) &&
          alt.ctr >= 1) {
        choose_alt = true;
      }
      if (choose_alt) {
        res.used_alt = true;
        res.pred_tok = alt.pred_tok;
        res.alt_tok = (prov.pred_tok != alt.pred_tok) ? prov.pred_tok : alt.alt_tok;
        res.provider_len = static_cast<uint8_t>(kHistoryLengths[alt_t]);
        res.provider_ctr = alt.ctr;
        res.provider_u = alt.usefulness();
        res.run_hint = alt.run_hint();
      } else {
        res.pred_tok = prov.pred_tok;
        res.alt_tok = (alt.pred_tok != prov.pred_tok)
                          ? alt.pred_tok
                          : ((prov.alt_tok >= 0 && prov.alt_tok != prov.pred_tok) ? prov.alt_tok : -1);
        res.provider_len = static_cast<uint8_t>(kHistoryLengths[prov_t]);
        res.provider_ctr = prov.ctr;
        res.provider_u = prov.usefulness();
        res.run_hint = prov.run_hint();
      }
    } else {
      res.pred_tok = prov.pred_tok;
      res.alt_tok = (prov.alt_tok >= 0 && prov.alt_tok != prov.pred_tok) ? prov.alt_tok : -1;
      res.provider_len = static_cast<uint8_t>(kHistoryLengths[prov_t]);
      res.provider_ctr = prov.ctr;
      res.provider_u = prov.usefulness();
      res.run_hint = prov.run_hint();
    }

    res.p_hat = calibrate_p_hat(res.provider_ctr, res.provider_u, res.provider_len);
    res.skip_dspark_eligible =
        ((static_cast<int32_t>(res.provider_len) >= cfg_.bypass_min_prov_len) &&
         (res.provider_ctr >= cfg_.bypass_min_ctr) &&
         (res.provider_u >= cfg_.bypass_min_u)) ||
        (res.provider_ctr >= 3 && res.provider_u >= 1u && res.p_hat >= 0.88f);
    return res;
  }

  void update_tage_tables(const uint64_t* hashes, uint32_t valid_len, int32_t actual) noexcept {
    uint32_t idxs[kNumTables]{};
    uint16_t tags[kNumTables]{};
    int32_t prov_t = -1;
    int32_t alt_t = -1;

    for (int32_t t = kNumTables - 1; t >= 0; --t) {
      if (valid_len < static_cast<uint32_t>(kHistoryLengths[t])) continue;
      compute_idx_tag(t, hashes, idxs[t], tags[t]);
      const TageEntry& e = tables_[static_cast<size_t>(t)][idxs[t]];
      if (e.tag == tags[t] && e.pred_tok >= 0) {
        if (prov_t < 0) prov_t = t;
        else if (alt_t < 0) alt_t = t;
      }
    }

    const TageSingleLookup lk = lookup_tage_tables(hashes, valid_len);
    const bool overall_correct = (lk.pred_tok == actual);
    if (overall_correct) ++stats_.tage_hits;
    else                 ++stats_.tage_misses;

    if (prov_t >= 0 && alt_t >= 0) {
      const TageEntry& prov = tables_[static_cast<size_t>(prov_t)][idxs[prov_t]];
      const TageEntry& alt  = tables_[static_cast<size_t>(alt_t)][idxs[alt_t]];
      if (prov.ctr == 0 && prov.usefulness() == 0u && prov.pred_tok != alt.pred_tok) {
        if (alt.pred_tok == actual) {
          if (use_alt_on_na_ < 7) ++use_alt_on_na_;
        } else if (prov.pred_tok == actual) {
          if (use_alt_on_na_ > -8) --use_alt_on_na_;
        }
      }
    }

    if (prov_t >= 0) {
      TageEntry& prov = tables_[static_cast<size_t>(prov_t)][idxs[prov_t]];
      const bool prov_correct = (prov.pred_tok == actual);
      const bool alt_correct = (alt_t >= 0)
                                   ? (tables_[static_cast<size_t>(alt_t)][idxs[alt_t]].pred_tok == actual)
                                   : false;
      uint8_t u = prov.usefulness();
      if (prov_correct != alt_correct) {
        if (prov_correct) {
          if (u < 3u) ++u;
        } else {
          if (u > 0u) --u;
        }
        prov.set_usefulness(u);
      } else if (prov_correct && prov.ctr >= 2 && u == 0u) {
        u = 1u;
        prov.set_usefulness(u);
      }

      if (prov_correct) {
        prov.ctr = static_cast<int8_t>(std::min<int>(3, static_cast<int>(prov.ctr) + 1));
        const uint8_t rh = prov.run_hint();
        if (rh < 15u) prov.set_run_hint(static_cast<uint8_t>(rh + 1u));
      } else {
        prov.ctr = static_cast<int8_t>(std::max<int>(-4, static_cast<int>(prov.ctr) - 1));
        prov.set_run_hint(static_cast<uint8_t>(prov.run_hint() >> 1));
        if (prov.ctr < 0 && (u == 0u || prov.ctr <= -2)) {
          prov.alt_tok = prov.pred_tok;
          prov.pred_tok = actual;
          prov.ctr = 0;
          prov.set_usefulness(0u);
        } else if (prov.alt_tok < 0 || prov.alt_tok == prov.pred_tok) {
          prov.alt_tok = actual;
        }
      }

      if (lk.used_alt && alt_t >= 0) {
        TageEntry& alt = tables_[static_cast<size_t>(alt_t)][idxs[alt_t]];
        if (alt.pred_tok == actual) {
          alt.ctr = static_cast<int8_t>(std::min<int>(3, static_cast<int>(alt.ctr) + 1));
        } else {
          alt.ctr = static_cast<int8_t>(std::max<int>(-4, static_cast<int>(alt.ctr) - 1));
        }
      }
    }

    if (!overall_correct) {
      const int32_t start_t = (prov_t < 0) ? 0 : (prov_t + 1);
      if (start_t < kNumTables) {
        int32_t first_u0 = -1;
        int32_t second_empty = -1;
        int32_t path_empty = -1;
        int32_t eligible_cnt = 0;

        for (int32_t t = start_t; t < kNumTables; ++t) {
          if (valid_len < static_cast<uint32_t>(kHistoryLengths[t])) break;
          ++eligible_cnt;
          const TageEntry& e = tables_[static_cast<size_t>(t)][idxs[t]];
          if (e.empty() || e.usefulness() == 0u) {
            if (first_u0 < 0) {
              first_u0 = t;
            } else if (cfg_.dual_cold_alloc && second_empty < 0 && e.empty() &&
                       t >= first_u0 + 2 && kHistoryLengths[t] >= cfg_.bypass_min_prov_len) {
              second_empty = t;
            }
            if (cfg_.dual_cold_alloc && path_empty < 0 && t >= kExactTables && e.empty()) {
              path_empty = t;
            }
          }
        }

        if (first_u0 >= 0) {
          auto alloc_at = [&](int32_t t) noexcept {
            TageEntry& dst = tables_[static_cast<size_t>(t)][idxs[t]];
            const int32_t prev_tok = (!dst.empty() && dst.pred_tok != actual) ? dst.pred_tok : -1;
            dst.pred_tok = actual;
            dst.alt_tok = prev_tok;
            dst.tag = tags[t];
            dst.ctr = 0;
            dst.meta = 0u;
            ++stats_.tage_allocs;
          };
          alloc_at(first_u0);
          if (second_empty >= 0) alloc_at(second_empty);
          if (path_empty >= 0 && path_empty != first_u0 && path_empty != second_empty) {
            alloc_at(path_empty);
          }
        } else if (eligible_cnt > 0) {
          for (int32_t t = start_t; t < kNumTables; ++t) {
            if (valid_len < static_cast<uint32_t>(kHistoryLengths[t])) break;
            TageEntry& e = tables_[static_cast<size_t>(t)][idxs[t]];
            const uint8_t u = e.usefulness();
            if (u > 0u) {
              e.set_usefulness(static_cast<uint8_t>(u - 1u));
              ++stats_.tage_u_decrements;
            }
          }
        }
      }
      ++alloc_tick_;
    }
  }

  void age_entries_amortized(uint32_t count) noexcept {
    constexpr uint32_t kTotalEntries = static_cast<uint32_t>(kNumTables) * kTableEntries;
    for (uint32_t k = 0u; k < count; ++k) {
      const uint32_t t = age_cursor_ >> 15;
      const uint32_t i = age_cursor_ & kTableMask;
      TageEntry& e = tables_[t][i];
      const uint8_t u = e.usefulness();
      if (u > 0u) e.set_usefulness(static_cast<uint8_t>(u >> 1));
      ++age_cursor_;
      if (age_cursor_ >= kTotalEntries) {
        age_cursor_ = 0u;
        ++stats_.age_sweeps;
      }
    }
  }

  PredictChainResult rollout_internal(int32_t* win,
                                      size_t cur_len,
                                      uint64_t hashes[kNumTables],
                                      RasEvalSnapshot* ras_snap,
                                      uint32_t sim_pos,
                                      int32_t steps) const noexcept {
    PredictChainResult out{};
    bool in_skip_prefix = true;
    bool in_ras_prefix = true;

    for (int32_t j = 0; j < steps; ++j) {
      const uint32_t eff_len = static_cast<uint32_t>(
          std::min<size_t>(cur_len, static_cast<size_t>(kMaxHistoryLen)));
      const TageSingleLookup tl = lookup_tage_tables(hashes, eff_len);

      int32_t ras_tok = -1;
      float ras_conf = 0.0f;
      bool ras_explicit = false;
      const bool has_ras = ras_snap ? ras_snap->query_next(vocab_, ras_tok, ras_conf, ras_explicit) : false;

      int32_t next_tok = -1;
      float p_hat = 0.0f;
      int32_t alt_tok = -1;
      uint8_t plen = 0u;
      int8_t pctr = 0;
      uint8_t pu = 0u;
      uint8_t from_ras = 0u;
      bool step_skip_elig = false;

      if (has_ras && ras_explicit) {
        next_tok = ras_tok;
        p_hat = ras_conf;
        plen = kRasProviderLen;
        pctr = 3;
        pu = 3u;
        from_ras = 1u;
        alt_tok = (tl.pred_tok >= 0 && tl.pred_tok != ras_tok) ? tl.pred_tok : -1;
        step_skip_elig = true;
      } else if (tl.pred_tok >= 0 && tl.provider_ctr >= 0 &&
                 (j == 0 || tl.p_hat >= cfg_.rollout_min_step_p)) {
        next_tok = tl.pred_tok;
        p_hat = tl.p_hat;
        plen = tl.provider_len;
        pctr = tl.provider_ctr;
        pu = tl.provider_u;
        step_skip_elig = tl.skip_dspark_eligible;
        if (has_ras && ras_tok == tl.pred_tok) {
          p_hat = std::min(0.97f, p_hat + 0.10f);
          if (static_cast<int32_t>(plen) >= cfg_.bypass_min_prov_len && pctr >= 1) {
            step_skip_elig = true;
          }
          alt_tok = tl.alt_tok;
        } else {
          alt_tok = (tl.alt_tok >= 0) ? tl.alt_tok : ((has_ras && ras_tok != next_tok) ? ras_tok : -1);
        }
      } else if (has_ras && ras_tok >= 0 && ras_conf >= 0.60f) {
        next_tok = ras_tok;
        p_hat = ras_conf;
        plen = kRasProviderLen;
        pctr = 1;
        pu = 1u;
        from_ras = 1u;
        alt_tok = -1;
        step_skip_elig = false;
      } else {
        break;
      }

      out.tokens[j] = next_tok;
      out.p_hat[j] = p_hat;
      out.alt_token[j] = alt_tok;
      out.provider_len[j] = plen;
      out.provider_ctr[j] = pctr;
      out.provider_u[j] = pu;
      out.from_ras[j] = from_ras;
      ++out.length;

      if (in_skip_prefix && step_skip_elig) ++out.skip_eligible_prefix;
      else in_skip_prefix = false;

      if (in_ras_prefix && from_ras != 0u && p_hat >= 0.90f) ++out.ras_explicit_prefix;
      else in_ras_prefix = false;

      advance_hashes_with_win(hashes, win, cur_len, next_tok);
      win[cur_len++] = next_tok;
      if (ras_snap) ras_snap->step_ephemeral(next_tok, sim_pos++, vocab_);
    }

    out.expected_accepted = compute_expected_acc(out.p_hat, out.length);
    out.skip_dspark_eligible =
        (out.length > 0) &&
        ((out.skip_eligible_prefix >= cfg_.bypass_min_len &&
          compute_expected_acc(out.p_hat, out.skip_eligible_prefix) >= cfg_.bypass_min_expected_acc) ||
         out.ras_explicit_prefix >= 2);
    return out;
  }

  // Fixed-size Grace L3-resident members (Total <= 3.5 MiB verified below!)
  std::array<std::array<TageEntry, kTableEntries>, static_cast<size_t>(kNumTables)> tables_{};
  VocabSyntaxTable vocab_{};
  std::array<SlotState, static_cast<size_t>(kMaxActiveSlots)> slots_{};
  std::array<uint64_t, static_cast<size_t>(kNumTables)> pow_b_len_m1_{};
  TageRasConfig cfg_{};
  TageRasStats  stats_{};
  int8_t        use_alt_on_na_ = 0;
  uint32_t      age_cursor_    = 0u;
  uint32_t      alloc_tick_    = 0u;
};

static_assert(sizeof(TageRasEngine) <= kMaxFootprintBytes,
              "TageRasEngine total memory footprint must be strictly <= 3.5 MiB (Grace L3 resident)!");
static_assert(TageRasEngine::tage_tables_bytes() == 3145728u,
              "8-table TAGE storage must be exactly 3.0 MiB (8 x 32768 x 12 B)!");

}  // namespace tage_ras
}  // namespace srv
