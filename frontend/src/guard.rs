//! Stop strings and the repetition-loop guard, applied to the generated stream.

/// Finds the client's stop strings in streamed text, holding back a tail that could be the start
/// of one. The stop string itself is not passed on.
pub struct StopMatcher {
    stops: Vec<String>,
    buf: String,
    /// the stop string that ended the text, once one has
    matched: Option<String>,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        StopMatcher { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), buf: String::new(), matched: None }
    }

    /// Text that can be passed on, and whether a stop string ended it.
    pub fn push(&mut self, s: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (s.to_string(), false);
        }
        self.buf.push_str(s);
        // the earliest match; of two at the same place, the one listed first
        if let Some((p, st)) = self.stops.iter().filter_map(|st| self.buf.find(st.as_str()).map(|p| (p, st))).min_by_key(|(p, _)| *p) {
            let out = self.buf[..p].to_string();
            self.matched = Some(st.clone());
            self.buf.clear();
            return (out, true);
        }
        let mut keep = 0;
        for st in &self.stops {
            for k in (1..st.len().min(self.buf.len() + 1)).rev() {
                let at = self.buf.len() - k;
                if self.buf.is_char_boundary(at) && st.starts_with(&self.buf[at..]) {
                    keep = keep.max(k);
                    break;
                }
            }
        }
        let n = self.buf.len() - keep;
        let out = self.buf[..n].to_string();
        self.buf.drain(..n);
        (out, false)
    }

    /// The stop string that ended the text, if one did (the Anthropic API reports it).
    pub fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// End of the stream: the held-back tail is ordinary text after all.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

/// The kit's loop abort (adapter/loop_abort.py), same defaults: stop when the last `repeats`
/// copies of an n-gram of `ngram..=ngram_max` tokens are identical, when one token repeats
/// `identical` times, or when the last `line_repeats` non-empty lines (at least `line_min` chars)
/// of the last 512 tokens' text are identical.
#[derive(Clone, Debug)]
pub struct LoopGuard {
    pub ngram: usize,
    pub ngram_max: usize,
    pub repeats: usize,
    pub identical: usize,
    pub line_repeats: usize,
    pub line_min: usize,
}

pub const LINE_WINDOW_TOKENS: usize = 512;

impl Default for LoopGuard {
    fn default() -> Self {
        LoopGuard { ngram: 32, ngram_max: 256, repeats: 4, identical: 64, line_repeats: 8, line_min: 16 }
    }
}

/// Python's str.splitlines boundaries.
fn is_line_break(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

fn py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

impl LoopGuard {
    /// The number of tokens to keep if the output is looping (one copy of the cycle, or one token
    /// of a run; all of it for repeated lines), else None. `tail_text` is the text of the last
    /// LINE_WINDOW_TOKENS ids.
    pub fn check(&self, ids: &[u32], tail_text: &str) -> Option<usize> {
        let n = ids.len();
        if n == 0 {
            return None;
        }
        if self.identical > 0 && n >= self.identical {
            let last = ids[n - 1];
            let run = ids.iter().rev().take_while(|&&x| x == last).count();
            if run >= self.identical {
                return Some(n - run + 1);
            }
        }
        if self.ngram > 0 && self.repeats > 0 {
            let max_p = self.ngram_max.max(self.ngram).min(n / self.repeats);
            for period in self.ngram..=max_p {
                let unit = &ids[n - period..];
                if (1..self.repeats).all(|r| &ids[n - (r + 1) * period..n - r * period] == unit) {
                    return Some(n - (self.repeats - 1) * period);
                }
            }
        }
        if self.line_repeats > 0 && self.line_min > 0 {
            let lines: Vec<&str> =
                tail_text.split(is_line_break).filter(|l| !l.trim_matches(py_space).is_empty()).map(|l| l.trim_end_matches(py_space)).collect();
            if lines.len() >= self.line_repeats {
                let last = lines[lines.len() - 1];
                if last.chars().count() >= self.line_min && lines[lines.len() - self.line_repeats..].iter().all(|l| *l == last) {
                    return Some(n);
                }
            }
        }
        None
    }

    /// Soft-loop detector for paraphrased reasoning loops inside `<think>`:
    /// computes repeated word-trigram fraction over a recent window of reasoning text.
    /// Returns true if words >= 300 and repeated trigram fraction >= threshold (e.g. 0.55).
    pub fn check_reasoning_trigram_loop(tail_text: &str, min_words: usize, threshold: f64) -> bool {
        let words: Vec<&str> = tail_text.split_whitespace().collect();
        if words.len() < min_words || words.len() < 3 {
            return false;
        }
        let total = words.len() - 2;
        let mut seen = std::collections::HashSet::with_capacity(total);
        for w in words.windows(3) {
            seen.insert((w[0], w[1], w[2]));
        }
        let repeated = total.saturating_sub(seen.len());
        (repeated as f64) / (total as f64) >= threshold
    }

    /// W41_LOOPGUARD_V3: Language-agnostic token-ID trigram repetition detector for `<think>`.
    /// Catches CJK / no-whitespace / punctuation-heavy loops missed by `split_whitespace()`.
    pub fn check_reasoning_token_trigram_loop(ids: &[u32], window: usize, threshold: f64) -> bool {
        if window < 64 || ids.len() < window {
            return false;
        }
        let slice = &ids[ids.len() - window..];
        let total = slice.len() - 2;
        let mut seen = std::collections::HashSet::with_capacity(total);
        for w in slice.windows(3) {
            seen.insert((w[0], w[1], w[2]));
        }
        let repeated = total.saturating_sub(seen.len());
        (repeated as f64) / (total as f64) >= threshold
    }

    /// W41B_ENUM_FIND_START: Returns the byte offset inside `tail_text` where a runaway quoted-item
    /// enumeration starts (so the caller can trim the junk tail cleanly before pivoting to `</think>`).
    pub fn find_enumeration_loop_start(tail_text: &str, min_items: usize, min_coverage: f64) -> Option<usize> {
        if tail_text.len() < 512 || min_items < 32 {
            return None;
        }
        let b = tail_text.as_bytes();
        let n = b.len();
        let mut i = 0usize;
        let mut run_items = 0usize;
        let mut best_items = 0usize;
        let mut best_bytes = 0usize;
        let mut best_start = 0usize;
        let mut cur_start = 0usize;
        while i < n {
            let q = b[i];
            if q == b'"' || q == b'\'' {
                let mut j = i + 1;
                let max_j = (i + 42).min(n);
                while j < max_j && b[j] != q && b[j] != b'\n' {
                    if b[j] == b'\\' && j + 1 < max_j {
                        j += 2;
                    } else {
                        j += 1;
                    }
                }
                if j < n && b[j] == q && j > i + 1 {
                    let mut k = j + 1;
                    while k < n && matches!(b[k], b' ' | b'\t' | b'\r' | b'\n') {
                        k += 1;
                    }
                    if k < n && b[k] == b',' {
                        k += 1;
                        while k < n && matches!(b[k], b' ' | b'\t' | b'\r' | b'\n') {
                            k += 1;
                        }
                        if run_items == 0 {
                            cur_start = i;
                        }
                        run_items += 1;
                        let run_bytes = k - cur_start;
                        if run_items > best_items {
                            best_items = run_items;
                            best_bytes = run_bytes;
                            best_start = cur_start;
                        }
                        i = k;
                        continue;
                    }
                }
            }
            run_items = 0;
            i += 1;
        }
        if best_items >= min_items && (best_bytes as f64) / (n as f64) >= min_coverage {
            Some(best_start)
        } else {
            None
        }
    }

    pub fn check_reasoning_enumeration_loop(tail_text: &str, min_items: usize, min_coverage: f64) -> bool {
        Self::find_enumeration_loop_start(tail_text, min_items, min_coverage).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_strings() {
        let mut m = StopMatcher::new(vec!["STOP".into(), "\n\n".into()]);
        let (a, s1) = m.push("hello ST");
        assert_eq!((a.as_str(), s1), ("hello ", false));
        let (b, s2) = m.push("ORM");
        assert_eq!((b.as_str(), s2), ("STORM", false));
        let (c, s3) = m.push("x\n");
        assert_eq!((c.as_str(), s3), ("x", false));
        assert_eq!(m.matched(), None);
        let (d, s4) = m.push("\nrest");
        assert_eq!((d.as_str(), s4), ("", true));
        assert_eq!(m.matched(), Some("\n\n"));
        // the earliest match is the one reported
        let mut m = StopMatcher::new(vec!["b".into(), "a".into()]);
        assert_eq!(m.push("xaby"), ("x".to_string(), true));
        assert_eq!(m.matched(), Some("a"));
    }

    #[test]
    fn loops() {
        let g = LoopGuard::default();
        let cycle: Vec<u32> = (0..6).collect();
        let ids: Vec<u32> = cycle.iter().cycle().take(36 * 4).cloned().collect();
        assert_eq!(g.check(&ids, ""), Some(36));
        assert_eq!(g.check(&ids[..36 * 4 - 1], ""), None);
        assert_eq!(g.check(&vec![7; 64], ""), Some(1));
        let text = "line that repeats itself\n".repeat(8);
        assert_eq!(g.check(&[1, 2, 3], &text), Some(3));
        assert_eq!(g.check(&[1, 2, 3], &"short\n".repeat(8)), None);
    }

    #[test]
    fn w41_loopguard_v3_token_trigram_and_enum_loop() {
        // W41_LOOPGUARD_V3_TESTS
        let mut loop_ids = Vec::new();
        for _ in 0..80 {
            loop_ids.extend_from_slice(&[100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]);
        }
        assert!(LoopGuard::check_reasoning_token_trigram_loop(&loop_ids, 1024, 0.65));
        let diverse_ids: Vec<u32> = (0..1200).collect();
        assert!(!LoopGuard::check_reasoning_token_trigram_loop(&diverse_ids, 1024, 0.65));

        let runaway: String = (0..140).map(|i| format!("\"word{i}\", ")).collect();
        assert!(!LoopGuard::check_reasoning_trigram_loop(&runaway, 100, 0.55));
        assert!(LoopGuard::check_reasoning_enumeration_loop(&runaway, 96, 0.75));

        let normal = format!(
            "Let me define common company suffixes and parse the table carefully.\nSUFFIXES = [{}] \nNow let me check each row date format and balance arithmetic carefully.{}",
            (0..25).map(|i| format!("\"s{i}\", ")).collect::<String>(),
            " Normal reasoning text about parsing PDF columns.".repeat(12)
        );
        assert!(!LoopGuard::check_reasoning_enumeration_loop(&normal, 96, 0.75));
        // W41B_ENUM_START_TEST: verify start offset lands right at the runaway list
        let prefixed = format!("Clean planning before list:\n{}", runaway);
        let start = LoopGuard::find_enumeration_loop_start(&prefixed, 96, 0.75).expect("should find runaway start");
        assert!(prefixed[start..].starts_with("\"word0\""));
    }
}
