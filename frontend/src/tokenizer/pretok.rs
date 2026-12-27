//! The DeepSeek-V4.1 pre-tokeniser, hand-written instead of run through a regex engine.
//!
//! tokenizer.json chains three `Split` (behaviour `Isolated`) pre-tokenisers, then a byte-level map:
//!
//! 1. `\p{N}{1,3}`
//! 2. `[一-龥぀-ゟ゠-ヿ]+`
//! 3. ``[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+``
//!
//! Each split runs over every piece the previous one produced; matches and the gaps between them
//! both become pieces. Pattern 3 is matched leftmost-first, as Oniguruma does, and `match_at` below
//! spells out what each alternative's backtracking amounts to. L and M only ever appear together
//! (an M can open the optional prefix of alternative 2, but the match then ends where a run starting
//! at it would), and P and S likewise, so the class table keeps four flags.

use super::unicode_tables::CLASS_RANGES;
use std::sync::OnceLock;

pub const N: u8 = 1;
pub const LM: u8 = 2;
pub const PS: u8 = 4;
pub const WS: u8 = 8;

/// Exact Unicode class flags for all 128 ASCII bytes (matches `CLASS_RANGES` 1:1), resident in L1.
const ASCII_CLASS: [u8; 128] = [
    // 0x00..0x0F: \t(0x09), \n(0x0A), \x0B, \x0C, \r(0x0D) are WS
    0, 0, 0, 0, 0, 0, 0, 0, 0, WS, WS, WS, WS, WS, 0, 0,
    // 0x10..0x1F
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // 0x20..0x2F: space is WS, '!'..'/' are PS
    WS, PS, PS, PS, PS, PS, PS, PS, PS, PS, PS, PS, PS, PS, PS, PS,
    // 0x30..0x3F: '0'..'9' are N, ':'..'?' are PS
    N, N, N, N, N, N, N, N, N, N, PS, PS, PS, PS, PS, PS,
    // 0x40..0x4F: '@' is PS, 'A'..'O' are LM
    PS, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM,
    // 0x50..0x5F: 'P'..'Z' are LM, '['..'_' are PS
    LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, PS, PS, PS, PS, PS,
    // 0x60..0x6F: '`' is PS, 'a'..'o' are LM
    PS, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM,
    // 0x70..0x7F: 'p'..'z' are LM, '{'..'~' are PS, DEL is 0
    LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, LM, PS, PS, PS, PS, 0,
];

fn class_table() -> &'static [u8] {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = vec![0u8; 0x110000];
        for &(a, b, f) in CLASS_RANGES {
            for cp in a..=b {
                t[cp as usize] = f;
            }
        }
        t
    })
}

#[inline]
pub fn class_of(c: char) -> u8 {
    let u = c as u32;
    if u < 128 {
        ASCII_CLASS[u as usize]
    } else {
        class_table()[u as usize]
    }
}

/// Fast 8-byte SWAR check for pure-ASCII byte slices.
#[inline]
fn is_all_ascii(b: &[u8]) -> bool {
    let mut chunks = b.chunks_exact(8);
    for c in &mut chunks {
        if u64::from_ne_bytes(c.try_into().unwrap()) & 0x8080_8080_8080_8080 != 0 {
            return false;
        }
    }
    chunks.remainder().iter().all(|&x| x < 0x80)
}

/// True iff `cut` is a guaranteed DeepSeek-V4.1 pre-tokeniser piece boundary where
/// `pretokenize(&s[..cut]) ++ pretokenize(&s[cut..]) == pretokenize(s)`.
///
/// Safe cases (every rule proven against Patterns 1-3 in `pretok.rs`):
/// 1. Newline (`\n` or `\r`) followed by a non-whitespace char (`fn_ & WS == 0`).
/// 2. Transition into or out of a `\p{N}` digit run (Pattern 1 isolates `\p{N}{1,3}`).
/// 3. Transition into or out of a CJK run (Pattern 2 isolates `[一-龥぀-ゟ゠-ヿ]+`).
/// 4. End of a `\p{L}/\p{M}` run followed by non-`LM` (Pattern 3 alts 1 & 2 terminate here).
/// 5. End of a `\p{P}/\p{S}` run followed by non-newline whitespace (Pattern 3 alt 3 only
///    absorbs trailing `[\r\n]*`, never space or tab).
#[inline]
pub fn is_safe_boundary(s: &str, cut: usize) -> bool {
    let b = s.as_bytes();
    if cut == 0 || cut == b.len() {
        return true;
    }
    if cut > b.len() || !s.is_char_boundary(cut) {
        return false;
    }
    let pb = b[cut - 1];
    let nb = b[cut];
    if pb < 0x80 && nb < 0x80 {
        let fp = ASCII_CLASS[pb as usize];
        let fn_ = ASCII_CLASS[nb as usize];
        if (pb == b'\n' || pb == b'\r') && (fn_ & WS == 0) {
            return true;
        }
        if (fp & N != 0) != (fn_ & N != 0) {
            return true;
        }
        if (fp & LM != 0) && (fn_ & LM == 0) {
            return true;
        }
        if (fp & PS != 0) && (fn_ & WS != 0) && nb != b'\r' && nb != b'\n' {
            return true;
        }
        return false;
    }
    let prev = s[..cut].chars().next_back().unwrap();
    let next = s[cut..].chars().next().unwrap();
    let fp = class_of(prev);
    let fn_ = class_of(next);
    if (prev == '\n' || prev == '\r') && (fn_ & WS == 0) {
        return true;
    }
    if (fp & N != 0) != (fn_ & N != 0) {
        return true;
    }
    if is_cjk(prev) != is_cjk(next) {
        return true;
    }
    if (fp & LM != 0) && (fn_ & LM == 0) {
        return true;
    }
    if (fp & PS != 0) && (fn_ & WS != 0) && next != '\r' && next != '\n' {
        return true;
    }
    false
}

#[inline]
fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF)
}

#[inline]
fn is_ascii_punct(c: char) -> bool {
    c.is_ascii_punctuation()
}

/// Decode the char starting at byte `pos` (which must be a char boundary).
#[inline]
fn char_at(s: &str, pos: usize) -> char {
    // SAFETY-free: slicing at a boundary and taking the first char.
    s[pos..].chars().next().unwrap()
}

/// End (byte offset) of the run of chars from `pos` whose class has any bit of `flag`.
#[inline]
fn run(s: &str, mut pos: usize, flag: u8) -> usize {
    let b = s.as_bytes();
    while pos < b.len() {
        let x = b[pos];
        if x < 0x80 {
            if class_of(x as char) & flag == 0 {
                break;
            }
            pos += 1;
        } else {
            let c = char_at(s, pos);
            if class_of(c) & flag == 0 {
                break;
            }
            pos += c.len_utf8();
        }
    }
    pos
}

/// The end of the match of pattern 3 starting at `pos`, if any alternative matches there.
fn match_at(s: &str, pos: usize) -> Option<usize> {
    let b = s.as_bytes();
    let c0 = char_at(s, pos);
    let f0 = class_of(c0);
    let p1 = pos + c0.len_utf8();
    let c1 = if p1 < b.len() { Some(char_at(s, p1)) } else { None };

    // 1: one ASCII punctuation char, then ASCII letters.
    if c0.is_ascii() && is_ascii_punct(c0) {
        if let Some(c1) = c1 {
            if c1.is_ascii_alphabetic() {
                let mut e = p1;
                while e < b.len() && b[e].is_ascii_alphabetic() {
                    e += 1;
                }
                return Some(e);
            }
        }
    }
    // 2: an optional prefix that is not \r, \n, L, P or S, then a run of L/M.
    if f0 & LM != 0 {
        return Some(run(s, pos, LM));
    }
    if c0 != '\r' && c0 != '\n' && f0 & PS == 0 {
        if let Some(c1) = c1 {
            if class_of(c1) & LM != 0 {
                return Some(run(s, p1, LM));
            }
        }
    }
    // 3: an optional space, a run of P/S, then any \r and \n.
    let ps_start = if f0 & PS != 0 {
        Some(pos)
    } else if c0 == ' ' && c1.map_or(false, |c| class_of(c) & PS != 0) {
        Some(p1)
    } else {
        None
    };
    if let Some(start) = ps_start {
        let mut e = run(s, start, PS);
        while e < b.len() && (b[e] == b'\r' || b[e] == b'\n') {
            e += 1;
        }
        return Some(e);
    }
    // 4-6: whitespace.
    if f0 & WS != 0 {
        let j = run(s, pos, WS);
        // 4: \s*[\r\n]+ ends just after the last \r or \n of the run.
        if let Some(k) = b[pos..j].iter().rposition(|&x| x == b'\r' || x == b'\n') {
            return Some(pos + k + 1);
        }
        // 5: \s+(?!\S): the whole run at the end of the piece, else the run minus its last char.
        if j == b.len() {
            return Some(j);
        }
        let mut last = j - 1;
        while !s.is_char_boundary(last) {
            last -= 1;
        }
        if last > pos {
            return Some(last);
        }
        // 6: \s+
        return Some(j);
    }
    None
}

/// Pattern 3 over one piece: matches and the gaps between them.
fn split3<'a>(s: &'a str, emit: &mut impl FnMut(&'a str)) {
    let b = s.as_bytes();
    let (mut pos, mut last) = (0usize, 0usize);
    while pos < b.len() {
        match match_at(s, pos) {
            Some(end) => {
                if pos > last {
                    emit(&s[last..pos]);
                }
                emit(&s[pos..end]);
                pos = end;
                last = end;
            }
            None => {
                pos += if b[pos] < 0x80 { 1 } else { char_at(s, pos).len_utf8() };
            }
        }
    }
    if last < b.len() {
        emit(&s[last..]);
    }
}

#[inline]
fn match_ws_ascii(b: &[u8], pos: usize) -> usize {
    let mut j = pos + 1;
    while j < b.len() && ASCII_CLASS[b[j] as usize] == WS {
        j += 1;
    }
    // 4: \s*[\r\n]+ ends just after the last \r or \n of the run.
    if let Some(k) = b[pos..j].iter().rposition(|&x| x == b'\r' || x == b'\n') {
        return pos + k + 1;
    }
    // 5: \s+(?!\S): the whole run at the end of the piece, else the run minus its last byte.
    if j == b.len() {
        return j;
    }
    if j - 1 > pos {
        return j - 1;
    }
    // 6: \s+
    j
}

/// Pure-ASCII Pattern 3 (caller guarantees `s` is ASCII and contains no digits).
fn split3_ascii<'a>(s: &'a str, emit: &mut impl FnMut(&'a str)) {
    let b = s.as_bytes();
    let len = b.len();
    let (mut pos, mut last) = (0usize, 0usize);
    while pos < len {
        let x0 = b[pos];
        let f0 = ASCII_CLASS[x0 as usize];
        let end = if f0 == LM {
            let mut e = pos + 1;
            while e < len && ASCII_CLASS[b[e] as usize] == LM {
                e += 1;
            }
            Some(e)
        } else if f0 == PS {
            // Alt 1: [ascii_punct][A-Za-z]+ (all ASCII PS bytes are ascii_punctuation)
            if pos + 1 < len && ASCII_CLASS[b[pos + 1] as usize] == LM {
                let mut e = pos + 2;
                while e < len && ASCII_CLASS[b[e] as usize] == LM {
                    e += 1;
                }
                Some(e)
            } else {
                // Alt 3: [\p{P}\p{S}]+[\r\n]*
                let mut e = pos + 1;
                while e < len && ASCII_CLASS[b[e] as usize] == PS {
                    e += 1;
                }
                while e < len && (b[e] == b'\r' || b[e] == b'\n') {
                    e += 1;
                }
                Some(e)
            }
        } else if x0 == b' ' {
            if pos + 1 < len {
                let f1 = ASCII_CLASS[b[pos + 1] as usize];
                if f1 == LM {
                    let mut e = pos + 2;
                    while e < len && ASCII_CLASS[b[e] as usize] == LM {
                        e += 1;
                    }
                    Some(e)
                } else if f1 == PS {
                    let mut e = pos + 2;
                    while e < len && ASCII_CLASS[b[e] as usize] == PS {
                        e += 1;
                    }
                    while e < len && (b[e] == b'\r' || b[e] == b'\n') {
                        e += 1;
                    }
                    Some(e)
                } else {
                    Some(match_ws_ascii(b, pos))
                }
            } else {
                Some(len)
            }
        } else if f0 == WS {
            if x0 != b'\r' && x0 != b'\n' && pos + 1 < len && ASCII_CLASS[b[pos + 1] as usize] == LM {
                let mut e = pos + 2;
                while e < len && ASCII_CLASS[b[e] as usize] == LM {
                    e += 1;
                }
                Some(e)
            } else {
                Some(match_ws_ascii(b, pos))
            }
        } else if pos + 1 < len && ASCII_CLASS[b[pos + 1] as usize] == LM {
            let mut e = pos + 2;
            while e < len && ASCII_CLASS[b[e] as usize] == LM {
                e += 1;
            }
            Some(e)
        } else {
            None
        };
        match end {
            Some(e) => {
                if pos > last {
                    emit(&s[last..pos]);
                }
                emit(&s[pos..e]);
                pos = e;
                last = e;
            }
            None => pos += 1,
        }
    }
    if last < len {
        emit(&s[last..]);
    }
}

/// Pure-ASCII pre-tokeniser: single pass splitting 1..=3 digit chunks directly and running
/// `split3_ascii` on non-digit gaps (skips UTF-8 decoding, CJK scan, and the 1.1 MiB table).
fn pretokenize_ascii<'a>(s: &'a str, emit: &mut impl FnMut(&'a str)) {
    let b = s.as_bytes();
    let len = b.len();
    let mut gap_start = 0usize;
    let mut i = 0usize;
    while i < len {
        if b[i].is_ascii_digit() {
            if i > gap_start {
                split3_ascii(&s[gap_start..i], emit);
            }
            let d_start = i;
            i += 1;
            while i < len && b[i].is_ascii_digit() {
                i += 1;
            }
            // Emit 1..=3 digit chunks directly: Pattern 3 never splits pure-digit runs.
            let mut p = d_start;
            while p < i {
                let e = (p + 3).min(i);
                emit(&s[p..e]);
                p = e;
            }
            gap_start = i;
        } else {
            i += 1;
        }
    }
    if gap_start < len {
        split3_ascii(&s[gap_start..], emit);
    }
}

/// Pattern 2 (CJK runs isolated), then pattern 3 on every resulting piece.
fn split2<'a>(s: &'a str, emit: &mut impl FnMut(&'a str)) {
    let mut start = 0usize;
    let mut in_cjk = false;
    for (i, c) in s.char_indices() {
        let cjk = is_cjk(c);
        if cjk != in_cjk {
            if i > start {
                let seg = &s[start..i];
                if !in_cjk && is_all_ascii(seg.as_bytes()) {
                    split3_ascii(seg, emit);
                } else {
                    split3(seg, emit);
                }
            }
            start = i;
            in_cjk = cjk;
        }
    }
    if start < s.len() {
        let seg = &s[start..];
        if !in_cjk && is_all_ascii(seg.as_bytes()) {
            split3_ascii(seg, emit);
        } else {
            split3(seg, emit);
        }
    }
}

/// Unicode fallback pre-tokeniser (reference path for non-ASCII inputs).
fn pretokenize_unicode<'a>(s: &'a str, emit: &mut impl FnMut(&'a str)) {
    // Pattern 1: runs of \p{N} cut into chunks of at most three chars, each isolated; the text
    // between them goes on to pattern 2.
    let mut gap_start = 0usize;
    let mut chunk_start = 0usize;
    let mut chunk_len = 0usize;
    for (i, c) in s.char_indices() {
        if class_of(c) & N != 0 {
            if chunk_len == 0 {
                if i > gap_start {
                    split2(&s[gap_start..i], emit);
                }
                chunk_start = i;
            } else if chunk_len == 3 {
                split3(&s[chunk_start..i], emit);
                chunk_start = i;
                chunk_len = 0;
            }
            chunk_len += 1;
        } else if chunk_len > 0 {
            split3(&s[chunk_start..i], emit);
            chunk_len = 0;
            gap_start = i;
        }
    }
    if chunk_len > 0 {
        split3(&s[chunk_start..], emit);
    } else if gap_start < s.len() {
        split2(&s[gap_start..], emit);
    }
}

/// The full pre-tokeniser: calls `emit` for every piece, in order.
pub fn pretokenize<'a>(s: &'a str, emit: &mut impl FnMut(&'a str)) {
    if is_all_ascii(s.as_bytes()) {
        pretokenize_ascii(s, emit);
    } else {
        pretokenize_unicode(s, emit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(s: &str) -> Vec<&str> {
        let mut v = Vec::new();
        pretokenize(s, &mut |p| v.push(p));
        v
    }

    #[test]
    fn basics() {
        assert_eq!(pieces("Hello world"), ["Hello", " world"]);
        assert_eq!(pieces("a  b"), ["a", " ", " b"]);
        assert_eq!(pieces("x = 12345;\n\n  y"), ["x", " =", " ", "123", "45", ";\n\n", " ", " y"]);
        assert_eq!(pieces("file.py's"), ["file", ".py", "'s"]);
        assert_eq!(pieces("中文abc"), ["中文", "abc"]);
        assert_eq!(pieces("  \n  x"), ["  \n", " ", " x"]);
        assert_eq!(pieces("end  "), ["end", "  "]);
    }

    #[test]
    fn ascii_fast_path_matches_unicode_table_and_reference() {
        let tbl = class_table();
        for b in 0u8..128 {
            assert_eq!(ASCII_CLASS[b as usize], tbl[b as usize], "ASCII_CLASS mismatch at 0x{b:02x}");
        }
        let samples = [
            "Hello world!   \n\n\t\r\n  x = 1234567890; file.py's\x00abc\x01\x02def\x7fghi",
            "{\"key\":\"value\",\"nums\":[1,22,333,4444,55555],\"nested\":{\"a\":true,\"b\":null}}",
            "   \t  \n  \r\n  a  b   c\t\td   ",
            "!!??..foo.bar_baz-qux/path::item  --flag=123",
            "0123456789",
            "\x00\x01\x02a\x03\x04\n\r\n   ",
        ];
        for s in samples {
            let mut fast = Vec::new();
            pretokenize(s, &mut |p| fast.push(p));
            let mut slow = Vec::new();
            pretokenize_unicode(s, &mut |p| slow.push(p));
            assert_eq!(fast, slow, "ASCII fast path diverged on {s:?}");
        }
    }

    #[test]
    fn is_safe_boundary_guarantees_exact_piece_concatenation() {
        let samples = [
            "Hello world! x = 12345;\n\n  y = 67890\r\nz",
            "{\"alpha\":\"beta\",\"gamma\":123456,\"arr\":[\"one\",\"two\",\"three\"]}",
            "中文abc123defカタカナひらがな  \n  end  ",
            "cafe\u{0301}  na\u{00ef}ve  \u{1F680}rocket  a.b'c  ; \n\nfoo",
            "a  b   \n  c\t\td\x00e   12345   !@# $%^",
        ];
        for s in samples {
            let full = pieces(s);
            let mut safe_count = 0usize;
            for cut in 0..=s.len() {
                if !s.is_char_boundary(cut) {
                    assert!(!is_safe_boundary(s, cut));
                    continue;
                }
                if is_safe_boundary(s, cut) {
                    safe_count += 1;
                    let mut split = pieces(&s[..cut]);
                    split.extend(pieces(&s[cut..]));
                    assert_eq!(split, full, "unsafe boundary reported at cut={cut} in {s:?}");
                }
            }
            assert!(safe_count >= 4, "expected multiple safe boundaries in {s:?}, got {safe_count}");
        }
    }
}
