//! Byte-level BPE tokenizer for `inkling2` (`pre` type: GPT-4o splitter).
//! Ports llama.cpp `llama-vocab.cpp` BPE + `unicode.cpp` GPT-4o regex split.

#[cfg(test)]
use fancy_regex::Regex;
use inkwell_gguf::{GgufFile, GgufStr, MetaValue};
use rustc_hash::FxHashMap;
#[cfg(test)]
use std::sync::OnceLock;
use thiserror::Error;

/// Errors from building or running the tokenizer.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum TokError {
    /// required metadata key missing or mistyped
    #[error("missing/bad tokenizer key {0}")]
    BadKey(&'static str),
    /// a pre-tokenizer pattern failed to compile; retained for compatibility,
    /// [`Tokenizer::from_gguf`] uses the built-in splitter and cannot fail here
    #[error("regex: {0}")]
    Regex(String),
    /// a token id outside the vocabulary was decoded
    #[error("token id {0} out of range")]
    BadId(u32),
    /// the merge table refers to symbols absent from the token table
    #[error("inconsistent tokenizer merge table")]
    BadMerge,
    /// a byte-level base token is absent from the token table
    #[error("incomplete byte-level tokenizer vocabulary")]
    MissingByteToken,
    /// the vocabulary or merge table does not fit the `u32` id / offset space
    #[error("{0} exceeds the u32 id space")]
    TooBig(&'static str),
}

/// One resolved merge-table row, before the CSR table is built.
#[derive(Debug, Clone, Copy)]
struct MergeEntry {
    /// left symbol id
    left: u32,
    /// right symbol id
    right: u32,
    /// token id the pair merges into
    merged: u32,
    /// merge precedence; lower wins
    rank: u32,
}

/// One slot of the counting-sorted merge table: 12 bytes per merge.
#[derive(Debug, Clone, Copy)]
struct MergeSlot {
    /// right symbol id
    right: u32,
    /// token id the pair merges into
    merged: u32,
    /// merge precedence; lower wins
    rank: u32,
}

/// Merge table in counting-sorted (CSR) form: `offsets[left]..offsets[left + 1]`
/// is the bucket of pairs for one left symbol, sorted by right symbol.
///
/// Replaces an `FxHashMap<(u32, u32), (u32, u32)>`, which costs ~40 bytes per
/// entry plus table slack; 424k merges fit in 5 MB here and every lookup is one
/// offset read plus a short scan of adjacent memory.
#[derive(Debug)]
struct MergeTable {
    /// left id → bucket bounds into `slots`; length is `vocab_len + 1`
    offsets: Vec<u32>,
    /// bucket contents, grouped by `left` and sorted by `right`
    slots: Vec<MergeSlot>,
}

// The active llama.cpp GPT4O branch (llama-vocab.cpp): the o200k case-aware
// pattern, not the HF "gpt-4o" simplification. Test-only reference: encoding
// runs the equivalent splitter below.
#[cfg(test)]
const GPT4O_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pre-tokens at or below this length use the direct rescan loop: for a
/// handful of symbols it beats allocating the linked list and heap.
const BPE_SCAN_LIMIT: usize = 16;

// ---------------------------------------------------------------------------
// Hand-written GPT-4o pre-tokenizer.
//
// `fancy_regex` runs the pattern through a backtracking VM, which costs more
// than the BPE merges themselves on prose. The functions below reproduce the
// same match boundaries with one forward scan per pre-token, no allocation and
// no backtracking: `split_end` mirrors the alternatives in pattern order.
// `splits_match_the_regex` holds the two to the same answer on a corpus and
// `class_tables_match_the_regex` checks the Unicode tables below against the
// regex for every scalar value.
// ---------------------------------------------------------------------------

/// The reference implementation of [`GPT4O_PATTERN`], test-only: production
/// encoding never compiles a regex.
#[cfg(test)]
fn split_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(GPT4O_PATTERN).expect("GPT4O pattern compiles"))
}

/// `\s`: the Unicode `White_Space` set, the same set as [`char::is_whitespace`].
const CLASS_SPACE: u8 = 1;
/// `\p{L}`.
const CLASS_LETTER: u8 = 2;
/// `\p{M}`: a word character for the pattern's `(?=[\p{L}\p{M}])` lookaheads,
/// but the exclusion classes `[^\r\n\p{L}\p{N}]` and `[^\s\p{L}\p{N}]` test
/// `\p{L}` only, so a combining mark joins a symbol run instead of a word.
const CLASS_MARK: u8 = 4;
/// `\p{N}`.
const CLASS_NUMBER: u8 = 8;
/// `\p{L}` or `\p{M}`.
const CLASS_WORD: u8 = CLASS_LETTER | CLASS_MARK;

/// Class bits for every ASCII code point, so the ASCII fast path is a table
/// read instead of a range search.
const ASCII_CLASS: [u8; 128] = {
    let mut table = [0u8; 128];
    let mut b = 0usize;
    while b < 128 {
        table[b] = match b {
            0x09..=0x0d | 0x20 => CLASS_SPACE,
            0x30..=0x39 => CLASS_NUMBER,
            0x41..=0x5a | 0x61..=0x7a => CLASS_LETTER,
            _ => 0,
        };
        b += 1;
    }
    table
};

/// Class bits of `c` (`\s`, `\p{L}`, `\p{M}`, `\p{N}`).
#[inline]
fn char_class(c: char) -> u8 {
    let cp = u32::from(c);
    if cp < 0x80 {
        return ASCII_CLASS[usize::try_from(cp).expect("below 0x80")];
    }
    let mut class = 0u8;
    if c.is_whitespace() {
        class |= CLASS_SPACE;
    }
    // `L`, `M` and `N` are disjoint general categories, so at most one table
    // can contain `c`.
    if in_ranges(&LETTER_RANGES, cp) {
        class |= CLASS_LETTER;
    } else if in_ranges(&MARK_RANGES, cp) {
        class |= CLASS_MARK;
    } else if in_ranges(&NUMBER_RANGES, cp) {
        class |= CLASS_NUMBER;
    }
    class
}

/// Whether `cp` is in one of the sorted, disjoint `(lo, hi)` ranges.
fn in_ranges(table: &[(u32, u32)], cp: u32) -> bool {
    table
        .binary_search_by(|&(lo, hi)| {
            if hi < cp {
                std::cmp::Ordering::Less
            } else if lo > cp {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// The char at byte offset `i`, or `None` past the end of `s`.
#[inline]
fn char_at(s: &str, i: usize) -> Option<char> {
    let b = *s.as_bytes().get(i)?;
    if b < 0x80 {
        Some(char::from(b))
    } else {
        s.get(i..)?.chars().next()
    }
}

/// End offset of the GPT-4o pre-token that starts at `pos`, or `None` when
/// `pos` is the end of `s`.
///
/// Tries the pattern's seven alternatives in order at `pos`. Every alternative
/// consumes at least one character, so a non-empty tail always yields a
/// token: the splitter can never stall or leave a gap.
fn split_end(s: &str, pos: usize) -> Option<usize> {
    let c0 = char_at(s, pos)?;
    let class = char_class(c0);

    // 1 and 2: `[^\r\n\p{L}\p{N}]?` then `A*B+` / `A+B*`, then a contraction.
    // The optional prefix is a `?`, so the engine tries it consumed and then
    // empty; both attempts belong to an alternative before the next one is
    // considered. A prefix can only be a mark here: a space or symbol cannot
    // start a word run, and letters and digits are excluded from the prefix.
    let prefixed = class & (CLASS_LETTER | CLASS_NUMBER) == 0 && c0 != '\r' && c0 != '\n';
    let prefixed_at = if prefixed { Some(pos + c0.len_utf8()) } else { None };
    if let Some(end) = word_match(s, pos, prefixed_at) {
        return Some(end);
    }

    // 3: `\p{N}{1,3}`.
    let mut i = pos;
    let mut digits = 0usize;
    while digits < 3 {
        let Some(c) = char_at(s, i) else { break };
        if char_class(c) & CLASS_NUMBER == 0 {
            break;
        }
        i += c.len_utf8();
        digits += 1;
    }
    if digits > 0 {
        return Some(i);
    }

    // 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`.
    let mut i = if c0 == ' ' { pos + 1 } else { pos };
    while let Some(c) = char_at(s, i) {
        if char_class(c) & (CLASS_SPACE | CLASS_LETTER | CLASS_NUMBER) != 0 {
            break;
        }
        i += c.len_utf8();
    }
    if i > pos + usize::from(c0 == ' ') {
        while matches!(char_at(s, i), Some('\r' | '\n' | '/')) {
            i += 1;
        }
        return Some(i);
    }

    // 5, 6 and 7 all match a whitespace run; scan it once.
    if class & CLASS_SPACE == 0 {
        return None;
    }
    let mut i = pos;
    let mut last_break = None;
    let mut last_char = pos;
    while let Some(c) = char_at(s, i) {
        if char_class(c) & CLASS_SPACE == 0 {
            break;
        }
        if c == '\r' || c == '\n' {
            last_break = Some(i);
        }
        last_char = i;
        i += c.len_utf8();
    }
    // 5: `\s*[\r\n]+` — the greedy `\s*` gives back to the last line break.
    if let Some(j) = last_break {
        return Some(j + 1);
    }
    // 6: `\s+(?!\S)` — trailing whitespace keeps every char, whitespace
    // followed by text gives back its last char.
    if i == s.len() {
        return Some(i);
    }
    if last_char > pos {
        return Some(last_char);
    }
    // 7: `\s+`, a single whitespace char followed by text.
    Some(i)
}

/// End of the word run at `pos` plus its optional contraction suffix: the
/// pattern's first two alternatives, tried in the engine's own order.
fn word_match(s: &str, pos: usize, prefixed_at: Option<usize>) -> Option<usize> {
    // `[^\r\n\p{L}\p{N}]?` consumed, then not consumed.
    let starts = match prefixed_at {
        Some(at) => [Some(at), Some(pos)],
        None => [Some(pos), None],
    };
    // Alternative 1 (`A*B+`) with both prefix attempts, then alternative 2.
    for start in starts {
        if let Some(end) = start.and_then(|at| a_star_b_plus(s, at)) {
            return Some(contraction_end(s, end));
        }
    }
    for start in starts {
        if let Some(end) = start.and_then(|at| a_plus_b_star(s, at)) {
            return Some(contraction_end(s, end));
        }
    }
    None
}

/// `A*B+`: a run of word characters, split so the tail is made of `B`.
fn a_star_b_plus(s: &str, pos: usize) -> Option<usize> {
    let mut i = pos;
    // The last `A` in the run that also matches `B`: the greedy `A*` gives
    // characters back from the right until `B+` can start.
    let mut split = None;
    while let Some(c) = char_at(s, i) {
        if !is_a(c) {
            break;
        }
        if is_b(c) {
            split = Some(i);
        }
        i += c.len_utf8();
    }
    let start = match char_at(s, i) {
        Some(c) if is_b(c) => i,
        _ => split?,
    };
    Some(b_run_end(s, start))
}

/// `A+B*`: a run of word characters, the head made of `A`.
fn a_plus_b_star(s: &str, pos: usize) -> Option<usize> {
    let mut i = pos;
    while let Some(c) = char_at(s, i) {
        if !is_a(c) {
            break;
        }
        i += c.len_utf8();
    }
    if i > pos {
        Some(b_run_end(s, i))
    } else {
        None
    }
}

/// End of the `B` run starting at `pos`.
fn b_run_end(s: &str, pos: usize) -> usize {
    let mut i = pos;
    while let Some(c) = char_at(s, i) {
        if !is_b(c) {
            break;
        }
        i += c.len_utf8();
    }
    i
}

/// `([^a-z])` guarded by `(?=[\p{L}\p{M}])`.
#[inline]
fn is_a(c: char) -> bool {
    char_class(c) & CLASS_WORD != 0 && !c.is_ascii_lowercase()
}

/// `([^A-Z])` guarded by `(?=[\p{L}\p{M}])`.
#[inline]
fn is_b(c: char) -> bool {
    char_class(c) & CLASS_WORD != 0 && !c.is_ascii_uppercase()
}

/// End of one of `'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d` (any case) at
/// `pos`, or `pos` when none matches.
fn contraction_end(s: &str, pos: usize) -> usize {
    let Some(rest) = s.as_bytes().get(pos..) else {
        return pos;
    };
    if rest.len() < 2 || rest[0] != b'\'' {
        return pos;
    }
    let lower = |at: usize| rest.get(at).map(u8::to_ascii_lowercase);
    match lower(1) {
        Some(b's' | b't' | b'm' | b'd') => pos + 2,
        Some(b'r' | b'v') if lower(2) == Some(b'e') => pos + 3,
        Some(b'l') if lower(2) == Some(b'l') => pos + 3,
        _ => pos,
    }
}

/// Unicode `\p{L}` code point ranges, sorted and disjoint: one table per
/// general category, so a non-ASCII character costs one binary search.
static LETTER_RANGES: [(u32, u32); 677] = [
    (0x00041, 0x0005a), (0x00061, 0x0007a), (0x000aa, 0x000aa), (0x000b5, 0x000b5), (0x000ba, 0x000ba), (0x000c0, 0x000d6),
    (0x000d8, 0x000f6), (0x000f8, 0x002c1), (0x002c6, 0x002d1), (0x002e0, 0x002e4), (0x002ec, 0x002ec), (0x002ee, 0x002ee),
    (0x00370, 0x00374), (0x00376, 0x00377), (0x0037a, 0x0037d), (0x0037f, 0x0037f), (0x00386, 0x00386), (0x00388, 0x0038a),
    (0x0038c, 0x0038c), (0x0038e, 0x003a1), (0x003a3, 0x003f5), (0x003f7, 0x00481), (0x0048a, 0x0052f), (0x00531, 0x00556),
    (0x00559, 0x00559), (0x00560, 0x00588), (0x005d0, 0x005ea), (0x005ef, 0x005f2), (0x00620, 0x0064a), (0x0066e, 0x0066f),
    (0x00671, 0x006d3), (0x006d5, 0x006d5), (0x006e5, 0x006e6), (0x006ee, 0x006ef), (0x006fa, 0x006fc), (0x006ff, 0x006ff),
    (0x00710, 0x00710), (0x00712, 0x0072f), (0x0074d, 0x007a5), (0x007b1, 0x007b1), (0x007ca, 0x007ea), (0x007f4, 0x007f5),
    (0x007fa, 0x007fa), (0x00800, 0x00815), (0x0081a, 0x0081a), (0x00824, 0x00824), (0x00828, 0x00828), (0x00840, 0x00858),
    (0x00860, 0x0086a), (0x00870, 0x00887), (0x00889, 0x0088e), (0x008a0, 0x008c9), (0x00904, 0x00939), (0x0093d, 0x0093d),
    (0x00950, 0x00950), (0x00958, 0x00961), (0x00971, 0x00980), (0x00985, 0x0098c), (0x0098f, 0x00990), (0x00993, 0x009a8),
    (0x009aa, 0x009b0), (0x009b2, 0x009b2), (0x009b6, 0x009b9), (0x009bd, 0x009bd), (0x009ce, 0x009ce), (0x009dc, 0x009dd),
    (0x009df, 0x009e1), (0x009f0, 0x009f1), (0x009fc, 0x009fc), (0x00a05, 0x00a0a), (0x00a0f, 0x00a10), (0x00a13, 0x00a28),
    (0x00a2a, 0x00a30), (0x00a32, 0x00a33), (0x00a35, 0x00a36), (0x00a38, 0x00a39), (0x00a59, 0x00a5c), (0x00a5e, 0x00a5e),
    (0x00a72, 0x00a74), (0x00a85, 0x00a8d), (0x00a8f, 0x00a91), (0x00a93, 0x00aa8), (0x00aaa, 0x00ab0), (0x00ab2, 0x00ab3),
    (0x00ab5, 0x00ab9), (0x00abd, 0x00abd), (0x00ad0, 0x00ad0), (0x00ae0, 0x00ae1), (0x00af9, 0x00af9), (0x00b05, 0x00b0c),
    (0x00b0f, 0x00b10), (0x00b13, 0x00b28), (0x00b2a, 0x00b30), (0x00b32, 0x00b33), (0x00b35, 0x00b39), (0x00b3d, 0x00b3d),
    (0x00b5c, 0x00b5d), (0x00b5f, 0x00b61), (0x00b71, 0x00b71), (0x00b83, 0x00b83), (0x00b85, 0x00b8a), (0x00b8e, 0x00b90),
    (0x00b92, 0x00b95), (0x00b99, 0x00b9a), (0x00b9c, 0x00b9c), (0x00b9e, 0x00b9f), (0x00ba3, 0x00ba4), (0x00ba8, 0x00baa),
    (0x00bae, 0x00bb9), (0x00bd0, 0x00bd0), (0x00c05, 0x00c0c), (0x00c0e, 0x00c10), (0x00c12, 0x00c28), (0x00c2a, 0x00c39),
    (0x00c3d, 0x00c3d), (0x00c58, 0x00c5a), (0x00c5d, 0x00c5d), (0x00c60, 0x00c61), (0x00c80, 0x00c80), (0x00c85, 0x00c8c),
    (0x00c8e, 0x00c90), (0x00c92, 0x00ca8), (0x00caa, 0x00cb3), (0x00cb5, 0x00cb9), (0x00cbd, 0x00cbd), (0x00cdd, 0x00cde),
    (0x00ce0, 0x00ce1), (0x00cf1, 0x00cf2), (0x00d04, 0x00d0c), (0x00d0e, 0x00d10), (0x00d12, 0x00d3a), (0x00d3d, 0x00d3d),
    (0x00d4e, 0x00d4e), (0x00d54, 0x00d56), (0x00d5f, 0x00d61), (0x00d7a, 0x00d7f), (0x00d85, 0x00d96), (0x00d9a, 0x00db1),
    (0x00db3, 0x00dbb), (0x00dbd, 0x00dbd), (0x00dc0, 0x00dc6), (0x00e01, 0x00e30), (0x00e32, 0x00e33), (0x00e40, 0x00e46),
    (0x00e81, 0x00e82), (0x00e84, 0x00e84), (0x00e86, 0x00e8a), (0x00e8c, 0x00ea3), (0x00ea5, 0x00ea5), (0x00ea7, 0x00eb0),
    (0x00eb2, 0x00eb3), (0x00ebd, 0x00ebd), (0x00ec0, 0x00ec4), (0x00ec6, 0x00ec6), (0x00edc, 0x00edf), (0x00f00, 0x00f00),
    (0x00f40, 0x00f47), (0x00f49, 0x00f6c), (0x00f88, 0x00f8c), (0x01000, 0x0102a), (0x0103f, 0x0103f), (0x01050, 0x01055),
    (0x0105a, 0x0105d), (0x01061, 0x01061), (0x01065, 0x01066), (0x0106e, 0x01070), (0x01075, 0x01081), (0x0108e, 0x0108e),
    (0x010a0, 0x010c5), (0x010c7, 0x010c7), (0x010cd, 0x010cd), (0x010d0, 0x010fa), (0x010fc, 0x01248), (0x0124a, 0x0124d),
    (0x01250, 0x01256), (0x01258, 0x01258), (0x0125a, 0x0125d), (0x01260, 0x01288), (0x0128a, 0x0128d), (0x01290, 0x012b0),
    (0x012b2, 0x012b5), (0x012b8, 0x012be), (0x012c0, 0x012c0), (0x012c2, 0x012c5), (0x012c8, 0x012d6), (0x012d8, 0x01310),
    (0x01312, 0x01315), (0x01318, 0x0135a), (0x01380, 0x0138f), (0x013a0, 0x013f5), (0x013f8, 0x013fd), (0x01401, 0x0166c),
    (0x0166f, 0x0167f), (0x01681, 0x0169a), (0x016a0, 0x016ea), (0x016f1, 0x016f8), (0x01700, 0x01711), (0x0171f, 0x01731),
    (0x01740, 0x01751), (0x01760, 0x0176c), (0x0176e, 0x01770), (0x01780, 0x017b3), (0x017d7, 0x017d7), (0x017dc, 0x017dc),
    (0x01820, 0x01878), (0x01880, 0x01884), (0x01887, 0x018a8), (0x018aa, 0x018aa), (0x018b0, 0x018f5), (0x01900, 0x0191e),
    (0x01950, 0x0196d), (0x01970, 0x01974), (0x01980, 0x019ab), (0x019b0, 0x019c9), (0x01a00, 0x01a16), (0x01a20, 0x01a54),
    (0x01aa7, 0x01aa7), (0x01b05, 0x01b33), (0x01b45, 0x01b4c), (0x01b83, 0x01ba0), (0x01bae, 0x01baf), (0x01bba, 0x01be5),
    (0x01c00, 0x01c23), (0x01c4d, 0x01c4f), (0x01c5a, 0x01c7d), (0x01c80, 0x01c8a), (0x01c90, 0x01cba), (0x01cbd, 0x01cbf),
    (0x01ce9, 0x01cec), (0x01cee, 0x01cf3), (0x01cf5, 0x01cf6), (0x01cfa, 0x01cfa), (0x01d00, 0x01dbf), (0x01e00, 0x01f15),
    (0x01f18, 0x01f1d), (0x01f20, 0x01f45), (0x01f48, 0x01f4d), (0x01f50, 0x01f57), (0x01f59, 0x01f59), (0x01f5b, 0x01f5b),
    (0x01f5d, 0x01f5d), (0x01f5f, 0x01f7d), (0x01f80, 0x01fb4), (0x01fb6, 0x01fbc), (0x01fbe, 0x01fbe), (0x01fc2, 0x01fc4),
    (0x01fc6, 0x01fcc), (0x01fd0, 0x01fd3), (0x01fd6, 0x01fdb), (0x01fe0, 0x01fec), (0x01ff2, 0x01ff4), (0x01ff6, 0x01ffc),
    (0x02071, 0x02071), (0x0207f, 0x0207f), (0x02090, 0x0209c), (0x02102, 0x02102), (0x02107, 0x02107), (0x0210a, 0x02113),
    (0x02115, 0x02115), (0x02119, 0x0211d), (0x02124, 0x02124), (0x02126, 0x02126), (0x02128, 0x02128), (0x0212a, 0x0212d),
    (0x0212f, 0x02139), (0x0213c, 0x0213f), (0x02145, 0x02149), (0x0214e, 0x0214e), (0x02183, 0x02184), (0x02c00, 0x02ce4),
    (0x02ceb, 0x02cee), (0x02cf2, 0x02cf3), (0x02d00, 0x02d25), (0x02d27, 0x02d27), (0x02d2d, 0x02d2d), (0x02d30, 0x02d67),
    (0x02d6f, 0x02d6f), (0x02d80, 0x02d96), (0x02da0, 0x02da6), (0x02da8, 0x02dae), (0x02db0, 0x02db6), (0x02db8, 0x02dbe),
    (0x02dc0, 0x02dc6), (0x02dc8, 0x02dce), (0x02dd0, 0x02dd6), (0x02dd8, 0x02dde), (0x02e2f, 0x02e2f), (0x03005, 0x03006),
    (0x03031, 0x03035), (0x0303b, 0x0303c), (0x03041, 0x03096), (0x0309d, 0x0309f), (0x030a1, 0x030fa), (0x030fc, 0x030ff),
    (0x03105, 0x0312f), (0x03131, 0x0318e), (0x031a0, 0x031bf), (0x031f0, 0x031ff), (0x03400, 0x04dbf), (0x04e00, 0x0a48c),
    (0x0a4d0, 0x0a4fd), (0x0a500, 0x0a60c), (0x0a610, 0x0a61f), (0x0a62a, 0x0a62b), (0x0a640, 0x0a66e), (0x0a67f, 0x0a69d),
    (0x0a6a0, 0x0a6e5), (0x0a717, 0x0a71f), (0x0a722, 0x0a788), (0x0a78b, 0x0a7cd), (0x0a7d0, 0x0a7d1), (0x0a7d3, 0x0a7d3),
    (0x0a7d5, 0x0a7dc), (0x0a7f2, 0x0a801), (0x0a803, 0x0a805), (0x0a807, 0x0a80a), (0x0a80c, 0x0a822), (0x0a840, 0x0a873),
    (0x0a882, 0x0a8b3), (0x0a8f2, 0x0a8f7), (0x0a8fb, 0x0a8fb), (0x0a8fd, 0x0a8fe), (0x0a90a, 0x0a925), (0x0a930, 0x0a946),
    (0x0a960, 0x0a97c), (0x0a984, 0x0a9b2), (0x0a9cf, 0x0a9cf), (0x0a9e0, 0x0a9e4), (0x0a9e6, 0x0a9ef), (0x0a9fa, 0x0a9fe),
    (0x0aa00, 0x0aa28), (0x0aa40, 0x0aa42), (0x0aa44, 0x0aa4b), (0x0aa60, 0x0aa76), (0x0aa7a, 0x0aa7a), (0x0aa7e, 0x0aaaf),
    (0x0aab1, 0x0aab1), (0x0aab5, 0x0aab6), (0x0aab9, 0x0aabd), (0x0aac0, 0x0aac0), (0x0aac2, 0x0aac2), (0x0aadb, 0x0aadd),
    (0x0aae0, 0x0aaea), (0x0aaf2, 0x0aaf4), (0x0ab01, 0x0ab06), (0x0ab09, 0x0ab0e), (0x0ab11, 0x0ab16), (0x0ab20, 0x0ab26),
    (0x0ab28, 0x0ab2e), (0x0ab30, 0x0ab5a), (0x0ab5c, 0x0ab69), (0x0ab70, 0x0abe2), (0x0ac00, 0x0d7a3), (0x0d7b0, 0x0d7c6),
    (0x0d7cb, 0x0d7fb), (0x0f900, 0x0fa6d), (0x0fa70, 0x0fad9), (0x0fb00, 0x0fb06), (0x0fb13, 0x0fb17), (0x0fb1d, 0x0fb1d),
    (0x0fb1f, 0x0fb28), (0x0fb2a, 0x0fb36), (0x0fb38, 0x0fb3c), (0x0fb3e, 0x0fb3e), (0x0fb40, 0x0fb41), (0x0fb43, 0x0fb44),
    (0x0fb46, 0x0fbb1), (0x0fbd3, 0x0fd3d), (0x0fd50, 0x0fd8f), (0x0fd92, 0x0fdc7), (0x0fdf0, 0x0fdfb), (0x0fe70, 0x0fe74),
    (0x0fe76, 0x0fefc), (0x0ff21, 0x0ff3a), (0x0ff41, 0x0ff5a), (0x0ff66, 0x0ffbe), (0x0ffc2, 0x0ffc7), (0x0ffca, 0x0ffcf),
    (0x0ffd2, 0x0ffd7), (0x0ffda, 0x0ffdc), (0x10000, 0x1000b), (0x1000d, 0x10026), (0x10028, 0x1003a), (0x1003c, 0x1003d),
    (0x1003f, 0x1004d), (0x10050, 0x1005d), (0x10080, 0x100fa), (0x10280, 0x1029c), (0x102a0, 0x102d0), (0x10300, 0x1031f),
    (0x1032d, 0x10340), (0x10342, 0x10349), (0x10350, 0x10375), (0x10380, 0x1039d), (0x103a0, 0x103c3), (0x103c8, 0x103cf),
    (0x10400, 0x1049d), (0x104b0, 0x104d3), (0x104d8, 0x104fb), (0x10500, 0x10527), (0x10530, 0x10563), (0x10570, 0x1057a),
    (0x1057c, 0x1058a), (0x1058c, 0x10592), (0x10594, 0x10595), (0x10597, 0x105a1), (0x105a3, 0x105b1), (0x105b3, 0x105b9),
    (0x105bb, 0x105bc), (0x105c0, 0x105f3), (0x10600, 0x10736), (0x10740, 0x10755), (0x10760, 0x10767), (0x10780, 0x10785),
    (0x10787, 0x107b0), (0x107b2, 0x107ba), (0x10800, 0x10805), (0x10808, 0x10808), (0x1080a, 0x10835), (0x10837, 0x10838),
    (0x1083c, 0x1083c), (0x1083f, 0x10855), (0x10860, 0x10876), (0x10880, 0x1089e), (0x108e0, 0x108f2), (0x108f4, 0x108f5),
    (0x10900, 0x10915), (0x10920, 0x10939), (0x10980, 0x109b7), (0x109be, 0x109bf), (0x10a00, 0x10a00), (0x10a10, 0x10a13),
    (0x10a15, 0x10a17), (0x10a19, 0x10a35), (0x10a60, 0x10a7c), (0x10a80, 0x10a9c), (0x10ac0, 0x10ac7), (0x10ac9, 0x10ae4),
    (0x10b00, 0x10b35), (0x10b40, 0x10b55), (0x10b60, 0x10b72), (0x10b80, 0x10b91), (0x10c00, 0x10c48), (0x10c80, 0x10cb2),
    (0x10cc0, 0x10cf2), (0x10d00, 0x10d23), (0x10d4a, 0x10d65), (0x10d6f, 0x10d85), (0x10e80, 0x10ea9), (0x10eb0, 0x10eb1),
    (0x10ec2, 0x10ec4), (0x10f00, 0x10f1c), (0x10f27, 0x10f27), (0x10f30, 0x10f45), (0x10f70, 0x10f81), (0x10fb0, 0x10fc4),
    (0x10fe0, 0x10ff6), (0x11003, 0x11037), (0x11071, 0x11072), (0x11075, 0x11075), (0x11083, 0x110af), (0x110d0, 0x110e8),
    (0x11103, 0x11126), (0x11144, 0x11144), (0x11147, 0x11147), (0x11150, 0x11172), (0x11176, 0x11176), (0x11183, 0x111b2),
    (0x111c1, 0x111c4), (0x111da, 0x111da), (0x111dc, 0x111dc), (0x11200, 0x11211), (0x11213, 0x1122b), (0x1123f, 0x11240),
    (0x11280, 0x11286), (0x11288, 0x11288), (0x1128a, 0x1128d), (0x1128f, 0x1129d), (0x1129f, 0x112a8), (0x112b0, 0x112de),
    (0x11305, 0x1130c), (0x1130f, 0x11310), (0x11313, 0x11328), (0x1132a, 0x11330), (0x11332, 0x11333), (0x11335, 0x11339),
    (0x1133d, 0x1133d), (0x11350, 0x11350), (0x1135d, 0x11361), (0x11380, 0x11389), (0x1138b, 0x1138b), (0x1138e, 0x1138e),
    (0x11390, 0x113b5), (0x113b7, 0x113b7), (0x113d1, 0x113d1), (0x113d3, 0x113d3), (0x11400, 0x11434), (0x11447, 0x1144a),
    (0x1145f, 0x11461), (0x11480, 0x114af), (0x114c4, 0x114c5), (0x114c7, 0x114c7), (0x11580, 0x115ae), (0x115d8, 0x115db),
    (0x11600, 0x1162f), (0x11644, 0x11644), (0x11680, 0x116aa), (0x116b8, 0x116b8), (0x11700, 0x1171a), (0x11740, 0x11746),
    (0x11800, 0x1182b), (0x118a0, 0x118df), (0x118ff, 0x11906), (0x11909, 0x11909), (0x1190c, 0x11913), (0x11915, 0x11916),
    (0x11918, 0x1192f), (0x1193f, 0x1193f), (0x11941, 0x11941), (0x119a0, 0x119a7), (0x119aa, 0x119d0), (0x119e1, 0x119e1),
    (0x119e3, 0x119e3), (0x11a00, 0x11a00), (0x11a0b, 0x11a32), (0x11a3a, 0x11a3a), (0x11a50, 0x11a50), (0x11a5c, 0x11a89),
    (0x11a9d, 0x11a9d), (0x11ab0, 0x11af8), (0x11bc0, 0x11be0), (0x11c00, 0x11c08), (0x11c0a, 0x11c2e), (0x11c40, 0x11c40),
    (0x11c72, 0x11c8f), (0x11d00, 0x11d06), (0x11d08, 0x11d09), (0x11d0b, 0x11d30), (0x11d46, 0x11d46), (0x11d60, 0x11d65),
    (0x11d67, 0x11d68), (0x11d6a, 0x11d89), (0x11d98, 0x11d98), (0x11ee0, 0x11ef2), (0x11f02, 0x11f02), (0x11f04, 0x11f10),
    (0x11f12, 0x11f33), (0x11fb0, 0x11fb0), (0x12000, 0x12399), (0x12480, 0x12543), (0x12f90, 0x12ff0), (0x13000, 0x1342f),
    (0x13441, 0x13446), (0x13460, 0x143fa), (0x14400, 0x14646), (0x16100, 0x1611d), (0x16800, 0x16a38), (0x16a40, 0x16a5e),
    (0x16a70, 0x16abe), (0x16ad0, 0x16aed), (0x16b00, 0x16b2f), (0x16b40, 0x16b43), (0x16b63, 0x16b77), (0x16b7d, 0x16b8f),
    (0x16d40, 0x16d6c), (0x16e40, 0x16e7f), (0x16f00, 0x16f4a), (0x16f50, 0x16f50), (0x16f93, 0x16f9f), (0x16fe0, 0x16fe1),
    (0x16fe3, 0x16fe3), (0x17000, 0x187f7), (0x18800, 0x18cd5), (0x18cff, 0x18d08), (0x1aff0, 0x1aff3), (0x1aff5, 0x1affb),
    (0x1affd, 0x1affe), (0x1b000, 0x1b122), (0x1b132, 0x1b132), (0x1b150, 0x1b152), (0x1b155, 0x1b155), (0x1b164, 0x1b167),
    (0x1b170, 0x1b2fb), (0x1bc00, 0x1bc6a), (0x1bc70, 0x1bc7c), (0x1bc80, 0x1bc88), (0x1bc90, 0x1bc99), (0x1d400, 0x1d454),
    (0x1d456, 0x1d49c), (0x1d49e, 0x1d49f), (0x1d4a2, 0x1d4a2), (0x1d4a5, 0x1d4a6), (0x1d4a9, 0x1d4ac), (0x1d4ae, 0x1d4b9),
    (0x1d4bb, 0x1d4bb), (0x1d4bd, 0x1d4c3), (0x1d4c5, 0x1d505), (0x1d507, 0x1d50a), (0x1d50d, 0x1d514), (0x1d516, 0x1d51c),
    (0x1d51e, 0x1d539), (0x1d53b, 0x1d53e), (0x1d540, 0x1d544), (0x1d546, 0x1d546), (0x1d54a, 0x1d550), (0x1d552, 0x1d6a5),
    (0x1d6a8, 0x1d6c0), (0x1d6c2, 0x1d6da), (0x1d6dc, 0x1d6fa), (0x1d6fc, 0x1d714), (0x1d716, 0x1d734), (0x1d736, 0x1d74e),
    (0x1d750, 0x1d76e), (0x1d770, 0x1d788), (0x1d78a, 0x1d7a8), (0x1d7aa, 0x1d7c2), (0x1d7c4, 0x1d7cb), (0x1df00, 0x1df1e),
    (0x1df25, 0x1df2a), (0x1e030, 0x1e06d), (0x1e100, 0x1e12c), (0x1e137, 0x1e13d), (0x1e14e, 0x1e14e), (0x1e290, 0x1e2ad),
    (0x1e2c0, 0x1e2eb), (0x1e4d0, 0x1e4eb), (0x1e5d0, 0x1e5ed), (0x1e5f0, 0x1e5f0), (0x1e7e0, 0x1e7e6), (0x1e7e8, 0x1e7eb),
    (0x1e7ed, 0x1e7ee), (0x1e7f0, 0x1e7fe), (0x1e800, 0x1e8c4), (0x1e900, 0x1e943), (0x1e94b, 0x1e94b), (0x1ee00, 0x1ee03),
    (0x1ee05, 0x1ee1f), (0x1ee21, 0x1ee22), (0x1ee24, 0x1ee24), (0x1ee27, 0x1ee27), (0x1ee29, 0x1ee32), (0x1ee34, 0x1ee37),
    (0x1ee39, 0x1ee39), (0x1ee3b, 0x1ee3b), (0x1ee42, 0x1ee42), (0x1ee47, 0x1ee47), (0x1ee49, 0x1ee49), (0x1ee4b, 0x1ee4b),
    (0x1ee4d, 0x1ee4f), (0x1ee51, 0x1ee52), (0x1ee54, 0x1ee54), (0x1ee57, 0x1ee57), (0x1ee59, 0x1ee59), (0x1ee5b, 0x1ee5b),
    (0x1ee5d, 0x1ee5d), (0x1ee5f, 0x1ee5f), (0x1ee61, 0x1ee62), (0x1ee64, 0x1ee64), (0x1ee67, 0x1ee6a), (0x1ee6c, 0x1ee72),
    (0x1ee74, 0x1ee77), (0x1ee79, 0x1ee7c), (0x1ee7e, 0x1ee7e), (0x1ee80, 0x1ee89), (0x1ee8b, 0x1ee9b), (0x1eea1, 0x1eea3),
    (0x1eea5, 0x1eea9), (0x1eeab, 0x1eebb), (0x20000, 0x2a6df), (0x2a700, 0x2b739), (0x2b740, 0x2b81d), (0x2b820, 0x2cea1),
    (0x2ceb0, 0x2ebe0), (0x2ebf0, 0x2ee5d), (0x2f800, 0x2fa1d), (0x30000, 0x3134a), (0x31350, 0x323af),
];
/// Unicode `\p{M}` code point ranges, sorted and disjoint.
static MARK_RANGES: [(u32, u32); 321] = [
    (0x00300, 0x0036f), (0x00483, 0x00489), (0x00591, 0x005bd), (0x005bf, 0x005bf), (0x005c1, 0x005c2), (0x005c4, 0x005c5),
    (0x005c7, 0x005c7), (0x00610, 0x0061a), (0x0064b, 0x0065f), (0x00670, 0x00670), (0x006d6, 0x006dc), (0x006df, 0x006e4),
    (0x006e7, 0x006e8), (0x006ea, 0x006ed), (0x00711, 0x00711), (0x00730, 0x0074a), (0x007a6, 0x007b0), (0x007eb, 0x007f3),
    (0x007fd, 0x007fd), (0x00816, 0x00819), (0x0081b, 0x00823), (0x00825, 0x00827), (0x00829, 0x0082d), (0x00859, 0x0085b),
    (0x00897, 0x0089f), (0x008ca, 0x008e1), (0x008e3, 0x00903), (0x0093a, 0x0093c), (0x0093e, 0x0094f), (0x00951, 0x00957),
    (0x00962, 0x00963), (0x00981, 0x00983), (0x009bc, 0x009bc), (0x009be, 0x009c4), (0x009c7, 0x009c8), (0x009cb, 0x009cd),
    (0x009d7, 0x009d7), (0x009e2, 0x009e3), (0x009fe, 0x009fe), (0x00a01, 0x00a03), (0x00a3c, 0x00a3c), (0x00a3e, 0x00a42),
    (0x00a47, 0x00a48), (0x00a4b, 0x00a4d), (0x00a51, 0x00a51), (0x00a70, 0x00a71), (0x00a75, 0x00a75), (0x00a81, 0x00a83),
    (0x00abc, 0x00abc), (0x00abe, 0x00ac5), (0x00ac7, 0x00ac9), (0x00acb, 0x00acd), (0x00ae2, 0x00ae3), (0x00afa, 0x00aff),
    (0x00b01, 0x00b03), (0x00b3c, 0x00b3c), (0x00b3e, 0x00b44), (0x00b47, 0x00b48), (0x00b4b, 0x00b4d), (0x00b55, 0x00b57),
    (0x00b62, 0x00b63), (0x00b82, 0x00b82), (0x00bbe, 0x00bc2), (0x00bc6, 0x00bc8), (0x00bca, 0x00bcd), (0x00bd7, 0x00bd7),
    (0x00c00, 0x00c04), (0x00c3c, 0x00c3c), (0x00c3e, 0x00c44), (0x00c46, 0x00c48), (0x00c4a, 0x00c4d), (0x00c55, 0x00c56),
    (0x00c62, 0x00c63), (0x00c81, 0x00c83), (0x00cbc, 0x00cbc), (0x00cbe, 0x00cc4), (0x00cc6, 0x00cc8), (0x00cca, 0x00ccd),
    (0x00cd5, 0x00cd6), (0x00ce2, 0x00ce3), (0x00cf3, 0x00cf3), (0x00d00, 0x00d03), (0x00d3b, 0x00d3c), (0x00d3e, 0x00d44),
    (0x00d46, 0x00d48), (0x00d4a, 0x00d4d), (0x00d57, 0x00d57), (0x00d62, 0x00d63), (0x00d81, 0x00d83), (0x00dca, 0x00dca),
    (0x00dcf, 0x00dd4), (0x00dd6, 0x00dd6), (0x00dd8, 0x00ddf), (0x00df2, 0x00df3), (0x00e31, 0x00e31), (0x00e34, 0x00e3a),
    (0x00e47, 0x00e4e), (0x00eb1, 0x00eb1), (0x00eb4, 0x00ebc), (0x00ec8, 0x00ece), (0x00f18, 0x00f19), (0x00f35, 0x00f35),
    (0x00f37, 0x00f37), (0x00f39, 0x00f39), (0x00f3e, 0x00f3f), (0x00f71, 0x00f84), (0x00f86, 0x00f87), (0x00f8d, 0x00f97),
    (0x00f99, 0x00fbc), (0x00fc6, 0x00fc6), (0x0102b, 0x0103e), (0x01056, 0x01059), (0x0105e, 0x01060), (0x01062, 0x01064),
    (0x01067, 0x0106d), (0x01071, 0x01074), (0x01082, 0x0108d), (0x0108f, 0x0108f), (0x0109a, 0x0109d), (0x0135d, 0x0135f),
    (0x01712, 0x01715), (0x01732, 0x01734), (0x01752, 0x01753), (0x01772, 0x01773), (0x017b4, 0x017d3), (0x017dd, 0x017dd),
    (0x0180b, 0x0180d), (0x0180f, 0x0180f), (0x01885, 0x01886), (0x018a9, 0x018a9), (0x01920, 0x0192b), (0x01930, 0x0193b),
    (0x01a17, 0x01a1b), (0x01a55, 0x01a5e), (0x01a60, 0x01a7c), (0x01a7f, 0x01a7f), (0x01ab0, 0x01ace), (0x01b00, 0x01b04),
    (0x01b34, 0x01b44), (0x01b6b, 0x01b73), (0x01b80, 0x01b82), (0x01ba1, 0x01bad), (0x01be6, 0x01bf3), (0x01c24, 0x01c37),
    (0x01cd0, 0x01cd2), (0x01cd4, 0x01ce8), (0x01ced, 0x01ced), (0x01cf4, 0x01cf4), (0x01cf7, 0x01cf9), (0x01dc0, 0x01dff),
    (0x020d0, 0x020f0), (0x02cef, 0x02cf1), (0x02d7f, 0x02d7f), (0x02de0, 0x02dff), (0x0302a, 0x0302f), (0x03099, 0x0309a),
    (0x0a66f, 0x0a672), (0x0a674, 0x0a67d), (0x0a69e, 0x0a69f), (0x0a6f0, 0x0a6f1), (0x0a802, 0x0a802), (0x0a806, 0x0a806),
    (0x0a80b, 0x0a80b), (0x0a823, 0x0a827), (0x0a82c, 0x0a82c), (0x0a880, 0x0a881), (0x0a8b4, 0x0a8c5), (0x0a8e0, 0x0a8f1),
    (0x0a8ff, 0x0a8ff), (0x0a926, 0x0a92d), (0x0a947, 0x0a953), (0x0a980, 0x0a983), (0x0a9b3, 0x0a9c0), (0x0a9e5, 0x0a9e5),
    (0x0aa29, 0x0aa36), (0x0aa43, 0x0aa43), (0x0aa4c, 0x0aa4d), (0x0aa7b, 0x0aa7d), (0x0aab0, 0x0aab0), (0x0aab2, 0x0aab4),
    (0x0aab7, 0x0aab8), (0x0aabe, 0x0aabf), (0x0aac1, 0x0aac1), (0x0aaeb, 0x0aaef), (0x0aaf5, 0x0aaf6), (0x0abe3, 0x0abea),
    (0x0abec, 0x0abed), (0x0fb1e, 0x0fb1e), (0x0fe00, 0x0fe0f), (0x0fe20, 0x0fe2f), (0x101fd, 0x101fd), (0x102e0, 0x102e0),
    (0x10376, 0x1037a), (0x10a01, 0x10a03), (0x10a05, 0x10a06), (0x10a0c, 0x10a0f), (0x10a38, 0x10a3a), (0x10a3f, 0x10a3f),
    (0x10ae5, 0x10ae6), (0x10d24, 0x10d27), (0x10d69, 0x10d6d), (0x10eab, 0x10eac), (0x10efc, 0x10eff), (0x10f46, 0x10f50),
    (0x10f82, 0x10f85), (0x11000, 0x11002), (0x11038, 0x11046), (0x11070, 0x11070), (0x11073, 0x11074), (0x1107f, 0x11082),
    (0x110b0, 0x110ba), (0x110c2, 0x110c2), (0x11100, 0x11102), (0x11127, 0x11134), (0x11145, 0x11146), (0x11173, 0x11173),
    (0x11180, 0x11182), (0x111b3, 0x111c0), (0x111c9, 0x111cc), (0x111ce, 0x111cf), (0x1122c, 0x11237), (0x1123e, 0x1123e),
    (0x11241, 0x11241), (0x112df, 0x112ea), (0x11300, 0x11303), (0x1133b, 0x1133c), (0x1133e, 0x11344), (0x11347, 0x11348),
    (0x1134b, 0x1134d), (0x11357, 0x11357), (0x11362, 0x11363), (0x11366, 0x1136c), (0x11370, 0x11374), (0x113b8, 0x113c0),
    (0x113c2, 0x113c2), (0x113c5, 0x113c5), (0x113c7, 0x113ca), (0x113cc, 0x113d0), (0x113d2, 0x113d2), (0x113e1, 0x113e2),
    (0x11435, 0x11446), (0x1145e, 0x1145e), (0x114b0, 0x114c3), (0x115af, 0x115b5), (0x115b8, 0x115c0), (0x115dc, 0x115dd),
    (0x11630, 0x11640), (0x116ab, 0x116b7), (0x1171d, 0x1172b), (0x1182c, 0x1183a), (0x11930, 0x11935), (0x11937, 0x11938),
    (0x1193b, 0x1193e), (0x11940, 0x11940), (0x11942, 0x11943), (0x119d1, 0x119d7), (0x119da, 0x119e0), (0x119e4, 0x119e4),
    (0x11a01, 0x11a0a), (0x11a33, 0x11a39), (0x11a3b, 0x11a3e), (0x11a47, 0x11a47), (0x11a51, 0x11a5b), (0x11a8a, 0x11a99),
    (0x11c2f, 0x11c36), (0x11c38, 0x11c3f), (0x11c92, 0x11ca7), (0x11ca9, 0x11cb6), (0x11d31, 0x11d36), (0x11d3a, 0x11d3a),
    (0x11d3c, 0x11d3d), (0x11d3f, 0x11d45), (0x11d47, 0x11d47), (0x11d8a, 0x11d8e), (0x11d90, 0x11d91), (0x11d93, 0x11d97),
    (0x11ef3, 0x11ef6), (0x11f00, 0x11f01), (0x11f03, 0x11f03), (0x11f34, 0x11f3a), (0x11f3e, 0x11f42), (0x11f5a, 0x11f5a),
    (0x13440, 0x13440), (0x13447, 0x13455), (0x1611e, 0x1612f), (0x16af0, 0x16af4), (0x16b30, 0x16b36), (0x16f4f, 0x16f4f),
    (0x16f51, 0x16f87), (0x16f8f, 0x16f92), (0x16fe4, 0x16fe4), (0x16ff0, 0x16ff1), (0x1bc9d, 0x1bc9e), (0x1cf00, 0x1cf2d),
    (0x1cf30, 0x1cf46), (0x1d165, 0x1d169), (0x1d16d, 0x1d172), (0x1d17b, 0x1d182), (0x1d185, 0x1d18b), (0x1d1aa, 0x1d1ad),
    (0x1d242, 0x1d244), (0x1da00, 0x1da36), (0x1da3b, 0x1da6c), (0x1da75, 0x1da75), (0x1da84, 0x1da84), (0x1da9b, 0x1da9f),
    (0x1daa1, 0x1daaf), (0x1e000, 0x1e006), (0x1e008, 0x1e018), (0x1e01b, 0x1e021), (0x1e023, 0x1e024), (0x1e026, 0x1e02a),
    (0x1e08f, 0x1e08f), (0x1e130, 0x1e136), (0x1e2ae, 0x1e2ae), (0x1e2ec, 0x1e2ef), (0x1e4ec, 0x1e4ef), (0x1e5ee, 0x1e5ef),
    (0x1e8d0, 0x1e8d6), (0x1e944, 0x1e94a), (0xe0100, 0xe01ef),
];
/// Unicode `\p{N}` code point ranges, sorted and disjoint.
static NUMBER_RANGES: [(u32, u32); 144] = [
    (0x00030, 0x00039), (0x000b2, 0x000b3), (0x000b9, 0x000b9), (0x000bc, 0x000be), (0x00660, 0x00669), (0x006f0, 0x006f9),
    (0x007c0, 0x007c9), (0x00966, 0x0096f), (0x009e6, 0x009ef), (0x009f4, 0x009f9), (0x00a66, 0x00a6f), (0x00ae6, 0x00aef),
    (0x00b66, 0x00b6f), (0x00b72, 0x00b77), (0x00be6, 0x00bf2), (0x00c66, 0x00c6f), (0x00c78, 0x00c7e), (0x00ce6, 0x00cef),
    (0x00d58, 0x00d5e), (0x00d66, 0x00d78), (0x00de6, 0x00def), (0x00e50, 0x00e59), (0x00ed0, 0x00ed9), (0x00f20, 0x00f33),
    (0x01040, 0x01049), (0x01090, 0x01099), (0x01369, 0x0137c), (0x016ee, 0x016f0), (0x017e0, 0x017e9), (0x017f0, 0x017f9),
    (0x01810, 0x01819), (0x01946, 0x0194f), (0x019d0, 0x019da), (0x01a80, 0x01a89), (0x01a90, 0x01a99), (0x01b50, 0x01b59),
    (0x01bb0, 0x01bb9), (0x01c40, 0x01c49), (0x01c50, 0x01c59), (0x02070, 0x02070), (0x02074, 0x02079), (0x02080, 0x02089),
    (0x02150, 0x02182), (0x02185, 0x02189), (0x02460, 0x0249b), (0x024ea, 0x024ff), (0x02776, 0x02793), (0x02cfd, 0x02cfd),
    (0x03007, 0x03007), (0x03021, 0x03029), (0x03038, 0x0303a), (0x03192, 0x03195), (0x03220, 0x03229), (0x03248, 0x0324f),
    (0x03251, 0x0325f), (0x03280, 0x03289), (0x032b1, 0x032bf), (0x0a620, 0x0a629), (0x0a6e6, 0x0a6ef), (0x0a830, 0x0a835),
    (0x0a8d0, 0x0a8d9), (0x0a900, 0x0a909), (0x0a9d0, 0x0a9d9), (0x0a9f0, 0x0a9f9), (0x0aa50, 0x0aa59), (0x0abf0, 0x0abf9),
    (0x0ff10, 0x0ff19), (0x10107, 0x10133), (0x10140, 0x10178), (0x1018a, 0x1018b), (0x102e1, 0x102fb), (0x10320, 0x10323),
    (0x10341, 0x10341), (0x1034a, 0x1034a), (0x103d1, 0x103d5), (0x104a0, 0x104a9), (0x10858, 0x1085f), (0x10879, 0x1087f),
    (0x108a7, 0x108af), (0x108fb, 0x108ff), (0x10916, 0x1091b), (0x109bc, 0x109bd), (0x109c0, 0x109cf), (0x109d2, 0x109ff),
    (0x10a40, 0x10a48), (0x10a7d, 0x10a7e), (0x10a9d, 0x10a9f), (0x10aeb, 0x10aef), (0x10b58, 0x10b5f), (0x10b78, 0x10b7f),
    (0x10ba9, 0x10baf), (0x10cfa, 0x10cff), (0x10d30, 0x10d39), (0x10d40, 0x10d49), (0x10e60, 0x10e7e), (0x10f1d, 0x10f26),
    (0x10f51, 0x10f54), (0x10fc5, 0x10fcb), (0x11052, 0x1106f), (0x110f0, 0x110f9), (0x11136, 0x1113f), (0x111d0, 0x111d9),
    (0x111e1, 0x111f4), (0x112f0, 0x112f9), (0x11450, 0x11459), (0x114d0, 0x114d9), (0x11650, 0x11659), (0x116c0, 0x116c9),
    (0x116d0, 0x116e3), (0x11730, 0x1173b), (0x118e0, 0x118f2), (0x11950, 0x11959), (0x11bf0, 0x11bf9), (0x11c50, 0x11c6c),
    (0x11d50, 0x11d59), (0x11da0, 0x11da9), (0x11f50, 0x11f59), (0x11fc0, 0x11fd4), (0x12400, 0x1246e), (0x16130, 0x16139),
    (0x16a60, 0x16a69), (0x16ac0, 0x16ac9), (0x16b50, 0x16b59), (0x16b5b, 0x16b61), (0x16d70, 0x16d79), (0x16e80, 0x16e96),
    (0x1ccf0, 0x1ccf9), (0x1d2c0, 0x1d2d3), (0x1d2e0, 0x1d2f3), (0x1d360, 0x1d378), (0x1d7ce, 0x1d7ff), (0x1e140, 0x1e149),
    (0x1e2f0, 0x1e2f9), (0x1e4f0, 0x1e4f9), (0x1e5f1, 0x1e5fa), (0x1e8c7, 0x1e8cf), (0x1e950, 0x1e959), (0x1ec71, 0x1ecab),
    (0x1ecad, 0x1ecaf), (0x1ecb1, 0x1ecb4), (0x1ed01, 0x1ed2d), (0x1ed2f, 0x1ed3d), (0x1f100, 0x1f10c), (0x1fbf0, 0x1fbf9),
];

/// Hash of a token's bytes, used as the tag of [`Vocab`]'s index slots.
///
/// The tag only has to be consistent and well spread: equality is always
/// confirmed against the stored bytes, so a collision costs one wasted compare.
fn token_hash(bytes: &[u8]) -> u32 {
    /// Odd 64-bit multiplier, in the shape of `FxHash`'s constant.
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut hash = 0u64;
    let (chunks, tail) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        hash = (hash.rotate_left(5) ^ word).wrapping_mul(K);
    }
    if !tail.is_empty() {
        let mut word = 0u64;
        for (at, &byte) in tail.iter().enumerate() {
            word |= u64::from(byte) << (8 * at);
        }
        hash = (hash.rotate_left(5) ^ word).wrapping_mul(K);
    }
    hash = (hash.rotate_left(5) ^ u64::try_from(bytes.len()).unwrap_or(u64::MAX)).wrapping_mul(K);
    // The multiply leaves the entropy in the high half.
    u32::try_from(hash >> 32).expect("high half is 32 bits")
}

/// Pack `(hash tag, id + 1)` into one index slot.
///
/// The tag sits in the high half so a mismatched slot is rejected by a single
/// compare, without loading `spans` or `buf`. The low half is `id + 1`, which is
/// never zero, so `0` still means "empty slot".
fn pack_slot(hash: u32, id: u32) -> u64 {
    (u64::from(hash) << 32) | (u64::from(id) + 1)
}

/// Hash tag of a non-empty slot.
fn slot_hash(slot: u64) -> u32 {
    u32::try_from(slot >> 32).expect("hash tag is 32 bits")
}

/// Token id of a non-empty slot.
fn slot_id(slot: u64) -> u32 {
    u32::try_from(slot & u64::from(u32::MAX)).expect("packed id is 32 bits") - 1
}

/// Vocabulary stored as one contiguous `String` plus per-id spans, with an
/// open-addressed hash index for reverse lookup.
///
/// The old representation was `Vec<Arc<str>>` + `FxHashMap<Arc<str>, u32>`: one
/// allocation per token string (200k for `inkling2`) and one per `Arc`. Here
/// construction grows three flat buffers and nothing is allocated per token.
#[derive(Debug)]
struct Vocab {
    buf: String,
    /// `(start, len)` in `buf`, indexed by token id
    spans: Vec<(u32, u32)>,
    /// open-addressed `(hash << 32) | (id + 1)` slots (0 = empty), power of two
    slots: Vec<u64>,
    mask: usize,
}

impl Vocab {
    fn with_capacity(n: usize) -> Self {
        let cap = n.saturating_mul(2).next_power_of_two().max(8);
        // Token strings average ~10 bytes (`inkling2`: 1.9 MB for 200k tokens).
        // Reserving that much up front turns the arena's ~18 doublings into a
        // single allocation; a vocabulary with longer tokens just grows once
        // more than this estimate.
        let mut buf = String::new();
        buf.reserve(n.saturating_mul(10));
        Self {
            buf,
            spans: Vec::with_capacity(n),
            slots: vec![0; cap],
            mask: cap - 1,
        }
    }

    fn len(&self) -> usize {
        self.spans.len()
    }

    /// Token bytes for `id`; panics only on an out-of-range id.
    fn get(&self, id: usize) -> &str {
        let (start, len) = self.spans[id];
        &self.buf[start as usize..(start + len) as usize]
    }

    /// Token id of `s`, if present.
    fn find(&self, s: &str) -> Option<u32> {
        let hash = token_hash(s.as_bytes());
        let (at, found) = self.probe(&self.slots, self.mask, s, hash);
        if found {
            Some(slot_id(self.slots[at]))
        } else {
            None
        }
    }

    /// Token id of `a` followed by `b`, if present.
    ///
    /// Merge rows resolve `left + right` 424k times on `inkling2`. The join is
    /// at most a few dozen bytes, so it is copied to the stack and hashed in
    /// place instead of allocating; two valid UTF-8 strings concatenate to
    /// valid UTF-8 and the copy is two `memcpy`s.
    fn find_concat(&self, a: &str, b: &str) -> Option<u32> {
        /// Merge results longer than this are rare enough to allocate for.
        const STACK: usize = 64;
        let total = a.len() + b.len();
        if total > STACK {
            let mut joined = String::with_capacity(total);
            joined.push_str(a);
            joined.push_str(b);
            return self.find(&joined);
        }
        let mut buf = [0u8; STACK];
        buf[..a.len()].copy_from_slice(a.as_bytes());
        buf[a.len()..total].copy_from_slice(b.as_bytes());
        // Two valid UTF-8 strings concatenated are valid UTF-8.
        let joined = std::str::from_utf8(&buf[..total]).ok()?;
        self.find(joined)
    }

    /// Walk the probe sequence for `hash`: the slot index holding `s` (second
    /// value `true`), or the free slot where `s` belongs (`false`).
    ///
    /// Shared by [`Self::find`], [`Self::insert`], [`Self::build_index`] and
    /// [`Self::grow`], so the slot layout has one implementation and the four
    /// call sites cannot drift apart.
    fn probe(&self, slots: &[u64], mask: usize, s: &str, hash: u32) -> (usize, bool) {
        let mut at = usize::try_from(hash).expect("u32 fits usize") & mask;
        loop {
            let slot = slots[at];
            if slot == 0 {
                return (at, false);
            }
            if slot_hash(slot) == hash && self.get(slot_id(slot) as usize) == s {
                return (at, true);
            }
            at = (at + 1) & mask;
        }
    }

    /// Append a token to the arena without indexing it.
    fn push(&mut self, s: &str) -> Result<u32, TokError> {
        // `id + 1` is the slot payload, so ids stop one short of the u32 space.
        let id = u32::try_from(self.spans.len())
            .ok()
            .filter(|&i| i < u32::MAX)
            .ok_or(TokError::TooBig("vocabulary"))?;
        let start = u32::try_from(self.buf.len()).map_err(|_| TokError::TooBig("vocabulary"))?;
        let len = u32::try_from(s.len()).map_err(|_| TokError::TooBig("vocabulary"))?;
        start.checked_add(len).ok_or(TokError::TooBig("vocabulary"))?;
        self.buf.push_str(s);
        self.spans.push((start, len));
        Ok(id)
    }

    /// Append a token and index it. A duplicate string keeps the later id,
    /// matching `HashMap::insert` (llama.cpp keeps the last occurrence).
    ///
    /// Test-only: [`Self::from_gguf`] appends with [`Self::push`] and indexes
    /// once with [`Self::build_index`], which never rehashes.
    #[cfg(test)]
    fn insert(&mut self, s: &str) -> Result<u32, TokError> {
        let id = self.push(s)?;
        let hash = token_hash(s.as_bytes());
        let (at, _) = self.probe(&self.slots, self.mask, s, hash);
        // New token or duplicate: the newest id wins either way.
        self.slots[at] = pack_slot(hash, id);
        if self.spans.len().saturating_mul(2) > self.slots.len() {
            self.grow();
        }
        Ok(id)
    }

    /// Index every token in the arena, hashing across cores.
    ///
    /// Two-phase: all tokens are appended first, the hashes are computed in
    /// parallel chunks, then the slots are filled serially in id order so a
    /// duplicate token keeps its highest id (same as [`Self::insert`]).
    fn build_index(&mut self) {
        let n = self.spans.len();
        let cap = n.saturating_mul(2).next_power_of_two().max(8);
        if self.slots.len() < cap {
            self.slots = vec![0; cap];
            self.mask = cap - 1;
        } else {
            // Rebuilding over a live index: start from empty slots.
            self.slots.fill(0);
        }
        let mut hashes = vec![0u32; n];
        let nth = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8);
        if nth <= 1 || n < 16_384 {
            for (hash, id) in hashes.iter_mut().zip(0..n) {
                *hash = token_hash(self.get(id).as_bytes());
            }
        } else {
            let chunk = n.div_ceil(nth);
            let spans = &self.spans;
            let buf = &self.buf;
            std::thread::scope(|scope| {
                let mut jobs = Vec::with_capacity(nth);
                for (ci, out) in hashes.chunks_mut(chunk).enumerate() {
                    let lo = ci * chunk;
                    jobs.push(scope.spawn(move || {
                        for (hash, &(start, len)) in out.iter_mut().zip(&spans[lo..]) {
                            *hash = token_hash(&buf.as_bytes()[start as usize..(start + len) as usize]);
                        }
                    }));
                }
                for job in jobs {
                    job.join().expect("hash worker panicked");
                }
            });
        }
        for (id, &hash) in hashes.iter().enumerate() {
            let s = self.get(id);
            let (at, _) = self.probe(&self.slots, self.mask, s, hash);
            self.slots[at] = pack_slot(hash, u32::try_from(id).expect("id fits u32"));
        }
    }

    /// Rebuild the index at twice the size, keeping the highest id per token.
    #[cfg(test)]
    fn grow(&mut self) {
        let cap = self.slots.len().saturating_mul(2);
        let mask = cap - 1;
        let mut slots = vec![0u64; cap];
        for id in 0..self.spans.len() {
            let s = self.get(id);
            let hash = token_hash(s.as_bytes());
            let (at, _) = self.probe(&slots, mask, s, hash);
            slots[at] = pack_slot(hash, u32::try_from(id).expect("id fits u32"));
        }
        self.slots = slots;
        self.mask = mask;
    }
}

impl MergeTable {
    /// Build from chunked rows in any order; a repeated `(left, right)` pair
    /// keeps its lowest rank, matching llama.cpp's first-wins merge table.
    fn build(vocab_len: usize, parts: &[&[MergeEntry]]) -> Result<Self, TokError> {
        // Count rows per left symbol.
        let mut counts = vec![0u32; vocab_len];
        let mut total = 0usize;
        for part in parts {
            total = total
                .checked_add(part.len())
                .ok_or(TokError::TooBig("merge table"))?;
            for e in *part {
                let left = usize::try_from(e.left).map_err(|_| TokError::BadMerge)?;
                let Some(c) = counts.get_mut(left) else {
                    return Err(TokError::BadMerge);
                };
                *c = c.checked_add(1).ok_or(TokError::TooBig("merge table"))?;
            }
        }
        // Prefix sum into bucket bounds.
        let mut offsets = Vec::with_capacity(vocab_len + 1);
        let mut acc = 0u32;
        offsets.push(acc);
        for &c in &counts {
            acc = acc.checked_add(c).ok_or(TokError::TooBig("merge table"))?;
            offsets.push(acc);
        }
        // Scatter directly from chunks into one contiguous slot array.
        let mut slots = vec![
            MergeSlot {
                right: 0,
                merged: 0,
                rank: 0,
            };
            total
        ];
        let mut next = offsets[..vocab_len].to_vec();
        for part in parts {
            for e in *part {
                let left = usize::try_from(e.left).map_err(|_| TokError::BadMerge)?;
                let Some(at) = next.get_mut(left) else {
                    return Err(TokError::BadMerge);
                };
                let slot_at = usize::try_from(*at).map_err(|_| TokError::TooBig("merge table"))?;
                *at = at.checked_add(1).ok_or(TokError::TooBig("merge table"))?;
                let Some(slot) = slots.get_mut(slot_at) else {
                    return Err(TokError::BadMerge);
                };
                *slot = MergeSlot {
                    right: e.right,
                    merged: e.merged,
                    rank: e.rank,
                };
            }
        }
        // Sort each bucket in place and detect whether any duplicate `right`
        // exists. Real BPE tables have zero duplicates, so the fast path avoids
        // allocating or copying a second 5 MiB slot array.
        if !sort_buckets(&offsets, &mut slots)? {
            return Ok(Self { offsets, slots });
        }
        // Slow path: compact in place, keeping the lowest-rank row per `right`.
        let mut write = 0usize;
        let mut prev_hi = 0usize;
        for off in offsets.iter_mut().skip(1) {
            let hi = usize::try_from(*off).expect("offset fits usize");
            let mut last_right: Option<u32> = None;
            for read in prev_hi..hi {
                let slot = slots[read];
                if last_right == Some(slot.right) {
                    continue;
                }
                last_right = Some(slot.right);
                slots[write] = slot;
                write += 1;
            }
            prev_hi = hi;
            *off = u32::try_from(write).map_err(|_| TokError::TooBig("merge table"))?;
        }
        slots.truncate(write);
        Ok(Self { offsets, slots })
    }

    /// `(rank, merged)` for the pair `left + right`, if the table has it.
    #[inline]
    fn find(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let left = usize::try_from(left).ok()?;
        let lo = usize::try_from(*self.offsets.get(left)?).ok()?;
        let hi = usize::try_from(*self.offsets.get(left + 1)?).ok()?;
        let bucket = self.slots.get(lo..hi)?;
        // Wide buckets are sorted by `right`, so skip the scan.
        if bucket.len() > 8 {
            let at = bucket.binary_search_by_key(&right, |s| s.right).ok()?;
            let slot = bucket.get(at)?;
            return Some((slot.rank, slot.merged));
        }
        for slot in bucket {
            if slot.right == right {
                return Some((slot.rank, slot.merged));
            }
        }
        None
    }
}

/// Sort every bucket by `(right, rank)`, across cores, and report whether any
/// bucket holds the same `right` twice.
///
/// Buckets are disjoint ranges of `slots`, so a thread can own a contiguous
/// run of them. 424k rows spread over 200k mostly tiny buckets is the second
/// largest phase of tokenizer construction, and every bucket is independent.
fn sort_buckets(offsets: &[u32], slots: &mut [MergeSlot]) -> Result<bool, TokError> {
    let buckets = offsets.len().saturating_sub(1);
    let nth = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);
    if nth <= 1 || buckets < 4_096 {
        return sort_bucket_range(offsets, slots);
    }
    let per = buckets.div_ceil(nth);
    let mut has_dup = false;
    let mut rest = slots;
    std::thread::scope(|scope| -> Result<(), TokError> {
        let mut jobs = Vec::with_capacity(nth);
        for t in 0..nth {
            let lo = t * per;
            let hi = (lo + per).min(buckets);
            if lo >= hi {
                break;
            }
            let slot_lo = usize::try_from(offsets[lo]).map_err(|_| TokError::BadMerge)?;
            let slot_hi = usize::try_from(offsets[hi]).map_err(|_| TokError::BadMerge)?;
            let len = slot_hi.checked_sub(slot_lo).ok_or(TokError::BadMerge)?;
            let (head, tail) = rest.split_at_mut(len);
            rest = tail;
            let range = &offsets[lo..=hi];
            jobs.push(scope.spawn(move || sort_bucket_range(range, head)));
        }
        for job in jobs {
            has_dup |= job.join().expect("bucket sorter panicked")?;
        }
        Ok(())
    })?;
    Ok(has_dup)
}

/// [`sort_buckets`] over the buckets delimited by `offsets`, whose first entry
/// is the absolute slot offset of `slots[0]`.
fn sort_bucket_range(offsets: &[u32], slots: &mut [MergeSlot]) -> Result<bool, TokError> {
    let base = usize::try_from(offsets.first().copied().unwrap_or(0))
        .map_err(|_| TokError::BadMerge)?;
    let mut has_dup = false;
    for w in offsets.windows(2) {
        let lo = usize::try_from(w[0])
            .map_err(|_| TokError::BadMerge)?
            .checked_sub(base)
            .ok_or(TokError::BadMerge)?;
        let hi = usize::try_from(w[1])
            .map_err(|_| TokError::BadMerge)?
            .checked_sub(base)
            .ok_or(TokError::BadMerge)?;
        if hi <= lo + 1 {
            continue;
        }
        let bucket = slots.get_mut(lo..hi).ok_or(TokError::BadMerge)?;
        if bucket.len() == 2 {
            // Branching beats the sort machinery for the average bucket.
            if bucket[0].right > bucket[1].right
                || (bucket[0].right == bucket[1].right && bucket[0].rank > bucket[1].rank)
            {
                bucket.swap(0, 1);
            }
            has_dup |= bucket[0].right == bucket[1].right;
            continue;
        }
        bucket.sort_unstable_by_key(|s| (s.right, s.rank));
        if !has_dup && bucket.windows(2).any(|p| p[0].right == p[1].right) {
            has_dup = true;
        }
    }
    Ok(has_dup)
}

/// Byte-level BPE tokenizer (GPT-2 byte map, GPT-4o pre-split, rank merges).
#[derive(Debug)]
pub struct Tokenizer {
    /// token strings, contiguous
    vocab: Vocab,
    /// `(left, right) -> (merge_rank, merged_token)` in counting-sorted form.
    /// Interning merge strings as token ids avoids nearly a million small
    /// allocations for the 424k-merge inkling vocabulary and makes every hot
    /// BPE lookup one offset read plus a short scan instead of two string
    /// hashes.
    merges: MergeTable,
    byte_token: [u32; 256],
    char_to_byte: [u16; 512],
    eos_id: u32,
    /// ids of `<|...|>` tokens, longest token first
    special_tokens: Vec<u32>,
    /// exact string → id for the same `<|...|>` tokens
    specials: FxHashMap<String, u32>,
}

/// The GPT-2 bytes-to-unicode map: printable bytes map to themselves,
/// others (whitespace, controls, >=0x80) map to 0x100+n in insertion order.
/// Also build the reverse table. Mapped values never reach U+0200, so a
/// fixed 512-entry table replaces two hash lookups per decoded character.
fn byte_maps() -> ([char; 256], [u16; 512]) {
    let mut b2c = ['\0'; 256];
    let mut c2b = [u16::MAX; 512];
    let mut n: u32 = 0;
    for b in 0u32..256 {
        let printable = matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
        let c = if printable {
            char::from_u32(b).expect("bmp char")
        } else {
            let c = char::from_u32(0x100 + n).expect("bmp char");
            n += 1;
            c
        };
        let b = u8::try_from(b).expect("0..255");
        b2c[usize::from(b)] = c;
        c2b[c as usize] = u16::from(b);
    }
    (b2c, c2b)
}

/// Offset of the space separating the two halves of a merge row.
fn merge_separator(s: &str) -> Result<usize, TokError> {
    // The separator is the first space after byte 0 (byte 1 may sit inside a
    // multi-byte char, so search bytes).
    let bytes = s.as_bytes();
    if bytes.len() < 3 {
        return Err(TokError::BadMerge);
    }
    let sep = bytes[1..]
        .iter()
        .position(|&b| b == b' ')
        .map(|p| p + 1)
        .ok_or(TokError::BadMerge)?;
    if sep + 1 >= bytes.len() {
        return Err(TokError::BadMerge);
    }
    Ok(sep)
}

/// Id of a single printable-ASCII string, or `None` when a probe is needed.
///
/// Printable ASCII maps to itself in the byte-level alphabet, so the token
/// holding one such char *is* the byte token for it and its id is already in
/// the byte table. Roughly half of all merge rows have such a right half.
#[inline]
fn ascii_char_token(byte_token: &[u32; 256], s: &str) -> Option<u32> {
    let bytes = s.as_bytes();
    if bytes.len() != 1 {
        return None;
    }
    match bytes[0] {
        0x21..=0x7e => Some(byte_token[usize::from(bytes[0])]),
        _ => None,
    }
}

/// Resolve one chunk of the merge table: split `"first second"`, map both
/// halves and the concatenation to token ids.
fn parse_merge_chunk(
    vocab: &Vocab,
    byte_token: &[u32; 256],
    g: &GgufFile,
    chunk: &[GgufStr],
    base: usize,
) -> Result<Vec<MergeEntry>, TokError> {
    let mut entries = Vec::with_capacity(chunk.len());
    for (j, span) in chunk.iter().enumerate() {
        let text = g.str_val(*span);
        let sep = merge_separator(&text)?;
        let (a, b) = (&text[..sep], &text[sep + 1..]);
        // The three probes are independent, so the out-of-order window already
        // overlaps their misses; software prefetching a block ahead measured no
        // gain on the 424k-merge vocabulary and cost a second hash pass.
        let left = match ascii_char_token(byte_token, a) {
            Some(id) => id,
            None => vocab.find(a).ok_or(TokError::BadMerge)?,
        };
        let right = match ascii_char_token(byte_token, b) {
            Some(id) => id,
            None => vocab.find(b).ok_or(TokError::BadMerge)?,
        };
        let merged = vocab.find_concat(a, b).ok_or(TokError::BadMerge)?;
        let rank = u32::try_from(base + j).map_err(|_| TokError::TooBig("merge table"))?;
        entries.push(MergeEntry {
            left,
            right,
            merged,
            rank,
        });
    }
    Ok(entries)
}

/// An integer metadata value as `u64`, whatever width the writer used.
fn meta_integer(value: &MetaValue) -> Option<u64> {
    match value {
        MetaValue::U8(v) => Some(u64::from(*v)),
        MetaValue::U16(v) => Some(u64::from(*v)),
        MetaValue::U32(v) => Some(u64::from(*v)),
        MetaValue::U64(v) => Some(*v),
        MetaValue::I8(v) => u64::try_from(*v).ok(),
        MetaValue::I16(v) => u64::try_from(*v).ok(),
        MetaValue::I32(v) => u64::try_from(*v).ok(),
        MetaValue::I64(v) => u64::try_from(*v).ok(),
        _ => None,
    }
}

/// End-of-sequence id: the metadata value when it addresses the vocabulary,
/// else the known end-of-sampling token, else the last id.
///
/// The metadata id is honoured for every integer width, not just `u32`: the
/// format allows `u64`/`i32`/`i64` and treating those as absent silently moved
/// `eos_id` to a different token. An out-of-vocab id would index past the
/// vocabulary on the first sample, so it still falls back.
fn eos_id(g: &GgufFile, vocab: &Vocab) -> u32 {
    let from_meta = g
        .meta
        .get("tokenizer.ggml.eos_token_id")
        .and_then(meta_integer)
        .and_then(|id| u32::try_from(id).ok())
        .filter(|&id| usize::try_from(id).is_ok_and(|i| i < vocab.len()));
    from_meta
        .or_else(|| vocab.find("<|content_model_end_sampling|>"))
        .or_else(|| u32::try_from(vocab.len().saturating_sub(1)).ok())
        .unwrap_or(0)
}

impl Tokenizer {
    /// Build from GGUF metadata (`tokenizer.ggml.{tokens,merges}`).
    ///
    /// The vocabulary and merge strings are read as zero-copy spans into the
    /// GGUF bytes; only the compact id arrays are allocated.
    ///
    /// # Errors
    /// `BadKey` when a required array is absent or has the wrong element type,
    /// `BadMerge`/`MissingByteToken` when the vocabulary is internally
    /// inconsistent, or `TooBig` when it does not fit the `u32` id space.
    ///
    /// # Panics
    /// If a merge-parsing worker thread panics, which only happens on an
    /// internal bug (the parser itself returns `Result`).
    pub fn from_gguf(g: &GgufFile) -> Result<Self, TokError> {
        let toks = g
            .meta_str_arr("tokenizer.ggml.tokens")
            .ok_or(TokError::BadKey("tokenizer.ggml.tokens"))?;
        // Two-phase build: append every token to the arena (one pass over the
        // GGUF spans, no per-token allocation), then hash across cores and fill
        // the index once.
        let mut vocab = Vocab::with_capacity(toks.len());
        for span in g.str_arr_iter(toks) {
            vocab.push(&g.str_val(span))?;
        }
        vocab.build_index();

        let merge_arr = g
            .meta_str_arr("tokenizer.ggml.merges")
            .ok_or(TokError::BadKey("tokenizer.ggml.merges"))?;
        let n_merges = merge_arr.len();
        // Resolving merge strings into token ids is read-only against the
        // vocabulary and dominates tokenizer construction (424k merges on
        // inkling). Split it over the cores; the compact rows are collected in
        // order and the table is built once after. Capped at 8 because the
        // parse is memory-bound well before that.
        let spans: Vec<GgufStr> = g.str_arr_iter(merge_arr).collect();
        let nth = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8);
        let (byte_to_char, char_to_byte) = byte_maps();
        let mut byte_token = [u32::MAX; 256];
        let mut one = [0u8; 4];
        for (b, id) in byte_token.iter_mut().enumerate() {
            let s = byte_to_char[b].encode_utf8(&mut one);
            *id = vocab.find(s).ok_or(TokError::MissingByteToken)?;
        }

        let parts: Vec<Vec<MergeEntry>> = if nth <= 1 || n_merges < 16_384 {
            vec![parse_merge_chunk(&vocab, &byte_token, g, &spans, 0)?]
        } else {
            let chunk_len = n_merges.div_ceil(nth);
            let results: Vec<Result<Vec<MergeEntry>, TokError>> = std::thread::scope(|scope| {
                let mut jobs = Vec::with_capacity(nth);
                for (ci, chunk) in spans.chunks(chunk_len).enumerate() {
                    let (vocab, byte_token) = (&vocab, &byte_token);
                    jobs.push(scope.spawn(move || {
                        parse_merge_chunk(vocab, byte_token, g, chunk, ci * chunk_len)
                    }));
                }
                jobs.into_iter()
                    .map(|job| job.join().expect("merge parser panicked"))
                    .collect()
            });
            let mut out = Vec::with_capacity(results.len());
            for part in results {
                out.push(part?);
            }
            out
        };
        drop(spans);
        let slices: Vec<&[MergeEntry]> = parts.iter().map(Vec::as_slice).collect();
        let merges = MergeTable::build(vocab.len(), &slices)?;
        drop(parts);

        let eos_id = eos_id(g, &vocab);
        let mut special_tokens: Vec<u32> = (0..vocab.len())
            .filter(|&i| {
                let s = vocab.get(i);
                s.starts_with("<|") && s.ends_with("|>")
            })
            .map(|i| u32::try_from(i).expect("token ids fit u32"))
            .collect();
        // Longest first, so `<|content_text|>` wins over a `<|content|>` prefix.
        special_tokens.sort_by_key(|&id| std::cmp::Reverse(vocab.get(id as usize).len()));
        // Exact-string index for the single most common match: `<|` + the next
        // `|>` is one hash lookup instead of a scan over every special.
        let specials: FxHashMap<String, u32> = special_tokens
            .iter()
            .map(|&id| (vocab.get(id as usize).to_owned(), id))
            .collect();

        Ok(Self {
            vocab,
            merges,
            byte_token,
            char_to_byte,
            eos_id,
            special_tokens,
            specials,
        })
    }

    /// End-of-sequence / end-of-turn token id.
    #[must_use]
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    /// Look up an exact vocabulary token string (including special tokens).
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab.find(token)
    }

    /// Token bytes by id, borrowed from the arena.
    fn token_str(&self, id: usize) -> &str {
        self.vocab.get(id)
    }

    fn token_str_checked(&self, id: u32) -> Result<&str, TokError> {
        let i = id as usize;
        (i < self.vocab.len())
            .then(|| self.token_str(i))
            .ok_or(TokError::BadId(id))
    }

    /// Encode text while recognizing `<|...|>` special tokens verbatim.
    ///
    /// A special token is the registered `<|...|>` string ending at the first
    /// `|>` after the marker; the exact-string index answers that in one hash
    /// lookup, with the length-sorted table as the fallback for exotic tokens
    /// whose body contains `|>`.
    ///
    /// The closing-marker search is bounded by the longest special token, so a
    /// run of unmatched `<|` markers costs a constant window each instead of a
    /// rescan of the remaining text: `"<|".repeat(100_000)` encodes in linear
    /// time.
    #[must_use]
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 4 + 8);
        // `special_tokens` is longest first, and every entry both starts with
        // `<|` and ends with `|>`, so no match can be longer than this.
        let Some(&longest) = self.special_tokens.first() else {
            self.encode_into(text, &mut out);
            return out;
        };
        let window = self.token_str(longest as usize).len();
        let mut rest = text;
        while !rest.is_empty() {
            // Scan once for the next `<|` instead of running one full-string
            // search per special token (60 tokens on inkling).
            let mut next_match: Option<(usize, usize, u32)> = None;
            let mut search = 0usize;
            while let Some(rel) = rest[search..].find("<|") {
                let pos = search + rel;
                // A match has to close its `|>` inside the longest-token
                // window. When the first `|>` sits past it, no registered
                // special can start here, so there is nothing to hash or scan.
                let lo = pos + 2;
                let hi = (pos + window).min(rest.len());
                let close = if lo <= hi {
                    rest.as_bytes()[lo..hi]
                        .windows(2)
                        .position(|w| w == b"|>")
                } else {
                    None
                };
                let mut hit = None;
                if let Some(e) = close {
                    // `|>` is ASCII, so `pos + e + 4` is a char boundary.
                    if let Some(&id) = self.specials.get(&rest[pos..pos + e + 4]) {
                        hit = Some(id);
                    } else {
                        let tail = &rest[pos..];
                        hit = self
                            .special_tokens
                            .iter()
                            .copied()
                            .find(|&id| tail.starts_with(self.token_str(id as usize)));
                    }
                }
                if let Some(id) = hit {
                    next_match = Some((pos, self.token_str(id as usize).len(), id));
                    break;
                }
                search = pos + 2;
                if search >= rest.len() {
                    break;
                }
            }
            let Some((pos, len, id)) = next_match else {
                self.encode_into(rest, &mut out);
                break;
            };
            if pos > 0 {
                self.encode_into(&rest[..pos], &mut out);
            }
            out.push(id);
            rest = &rest[pos + len..];
        }
        out
    }

    /// Decode a single token id into raw UTF-8 bytes (for streaming decoders).
    ///
    /// # Errors
    /// `BadId` when `id` is out of range.
    pub fn decode_bytes(&self, id: u32) -> Result<Vec<u8>, TokError> {
        let mut out = Vec::new();
        self.decode_bytes_into(id, &mut out)?;
        Ok(out)
    }

    /// Append one token's raw UTF-8 bytes to `out`, reusing its capacity.
    ///
    /// # Errors
    /// `BadId` when `id` is out of range.
    pub fn decode_bytes_into(&self, id: u32, out: &mut Vec<u8>) -> Result<(), TokError> {
        let tok = self.token_str_checked(id)?;
        // ASCII tokens are their own bytes under the GPT-2 byte map, so skip
        // the per-character table walk entirely (most merge results land here).
        if tok.is_ascii() {
            out.extend_from_slice(tok.as_bytes());
            return Ok(());
        }
        out.reserve(tok.len());
        out.extend(tok.chars().filter_map(|c| self.decode_byte_char(c)));
        Ok(())
    }

    #[inline]
    fn decode_byte_char(&self, c: char) -> Option<u8> {
        let x = self
            .char_to_byte
            .get(c as usize)
            .copied()
            .unwrap_or(u16::MAX);
        (x != u16::MAX).then_some(u8::try_from(x).expect("byte table stores u8"))
    }

    /// Encode text to token ids (no BOS — inkling2 has none by default).
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 4 + 8);
        self.encode_into(text, &mut out);
        out
    }

    /// Encode text to token ids, appending to `out` (no BOS).
    ///
    /// Reusing `out` keeps `encode_with_special` from allocating a temporary
    /// `Vec<u32>` per special-token-delimited segment.
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        // GPT-4o pre-split runs on the RAW text (llama.cpp order). Initial
        // byte-level token ids are table lookups, so no per-word byte-mapped
        // Unicode string is materialized at all.
        out.reserve(text.len() / 4 + 8);
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        // `split_end` reproduces the reference regex: matches start at `pos`,
        // never leave a gap and always advance, so the loop is a plain scan.
        while let Some(end) = split_end(text, pos) {
            self.bpe_word_into(&bytes[pos..end], out);
            pos = end;
        }
    }

    /// Decode token ids back to text (lossy on invalid UTF-8).
    ///
    /// # Errors
    /// `BadId` when a token id is out of range.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokError> {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            self.decode_bytes_into(id, &mut bytes)?;
        }
        // Single copy when the tokens already spell valid UTF-8 (the common
        // case for a complete sequence); lossy repair only for split chars.
        match String::from_utf8(bytes) {
            Ok(s) => Ok(s),
            Err(e) => Ok(String::from_utf8_lossy(e.as_bytes()).into_owned()),
        }
    }

    /// BPE-merge one pre-token word directly into `out`.
    fn bpe_word_into(&self, bytes: &[u8], out: &mut Vec<u32>) {
        const STACK: usize = 64;
        if bytes.len() == 1 {
            out.push(self.byte_token[usize::from(bytes[0])]);
            return;
        }
        if bytes.len() <= STACK {
            let mut buf = [0u32; STACK];
            for (dst, &b) in buf.iter_mut().zip(bytes) {
                *dst = self.byte_token[usize::from(b)];
            }
            self.bpe_symbols(&mut buf[..bytes.len()], out);
        } else {
            let mut buf: Vec<u32> = bytes
                .iter()
                .map(|&b| self.byte_token[usize::from(b)])
                .collect();
            self.bpe_symbols(&mut buf, out);
        }
    }

    /// Merge a symbol buffer in place and append the final token ids.
    /// Symbol equality is exactly the old string equality because constructor
    /// interning maps every distinct byte-level string to its canonical id.
    fn bpe_symbols(&self, syms: &mut [u32], out: &mut Vec<u32>) {
        if syms.len() > BPE_SCAN_LIMIT {
            self.bpe_symbols_heap(syms, out);
            return;
        }
        let mut len = syms.len();
        while len > 1 {
            // Find the minimum-rank adjacent pair. Strict comparison keeps the
            // first pair on equal rank, matching the old left-to-right scan.
            let mut best: Option<(usize, u32, u32)> = None;
            for i in 0..len - 1 {
                if let Some((rank, merged)) = self.merges.find(syms[i], syms[i + 1]) {
                    if best.is_none_or(|(_, br, _)| rank < br) {
                        best = Some((i, rank, merged));
                    }
                }
            }
            let Some((i, _, merged)) = best else { break };
            syms[i] = merged;
            syms.copy_within(i + 2..len, i + 1);
            len -= 1;
        }
        out.extend_from_slice(&syms[..len]);
    }

    /// `O(n log n)` BPE: a doubly linked list of symbols plus a min-heap of
    /// `(merge_rank, left_index)`.
    ///
    /// Heap order reproduces the reference exactly: the smallest rank wins,
    /// and among equal ranks the smallest left index (i.e. the leftmost pair
    /// in the surviving symbol order) wins. Entries are validated on pop
    /// instead of being deleted eagerly, so a stale entry simply drops out
    /// when the pair it names no longer exists at that rank.
    ///
    /// Pre-tokens up to [`BPE_STACK_SYMS`] symbols run on stack scratch, so
    /// the whole 17..=64 symbol band merges without touching the allocator.
    fn bpe_symbols_heap(&self, syms: &[u32], out: &mut Vec<u32>) {
        // Fewer than two symbols cannot be merged (and `n == 0` would underflow
        // the `n - 1` pair loop below).
        if syms.len() < 2 {
            out.extend_from_slice(syms);
            return;
        }
        if syms.len() <= BPE_STACK_SYMS {
            let mut nodes = [Sym::EMPTY; BPE_STACK_SYMS];
            // One entry per initial pair, plus one net entry per merge.
            let mut pairs = [(0u32, 0usize); 2 * BPE_STACK_SYMS];
            self.bpe_merge(syms, out, &mut nodes[..syms.len()], &mut pairs);
        } else {
            let mut nodes = vec![Sym::EMPTY; syms.len()];
            // At most one live entry per initial pair, plus one net entry per
            // merge, so `2n` slots hold the worst case.
            let mut pairs = vec![(0u32, 0usize); 2 * syms.len()];
            self.bpe_merge(syms, out, &mut nodes, &mut pairs);
        }
    }

    /// The linked-list merge shared by the stack and heap scratch paths.
    /// `pairs` is the heap's storage and has to hold `2 * syms.len()` entries.
    fn bpe_merge(
        &self,
        syms: &[u32],
        out: &mut Vec<u32>,
        nodes: &mut [Sym],
        pairs: &mut [(u32, usize)],
    ) {
        /// End-of-list sentinel.
        const END: usize = usize::MAX;
        let n = syms.len();
        for (i, (node, &tok)) in nodes.iter_mut().zip(syms).enumerate() {
            *node = Sym {
                tok,
                prev: i.wrapping_sub(1),
                next: if i + 1 < n { i + 1 } else { END },
            };
        }
        let mut heap = PairHeap { items: pairs, len: 0 };
        for i in 0..n - 1 {
            if let Some((rank, _)) = self.merges.find(syms[i], syms[i + 1]) {
                heap.push((rank, i));
            }
        }
        // The symbol count is the hard bound on old and new pairs, and `pairs`
        // reserves at least that much, so a full heap is impossible.
        while let Some((rank, l)) = heap.pop() {
            let r = nodes[l].next;
            if r == END {
                continue;
            }
            // Stale-entry check: the pair must still exist at this rank.
            let Some((cur_rank, merged)) = self.merges.find(nodes[l].tok, nodes[r].tok) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }
            nodes[l].tok = merged;
            let rn = nodes[r].next;
            nodes[l].next = rn;
            if rn != END {
                nodes[rn].prev = l;
            }
            let p = nodes[l].prev;
            if p != END {
                if let Some((prank, _)) = self.merges.find(nodes[p].tok, nodes[l].tok) {
                    heap.push((prank, p));
                }
            }
            if rn != END {
                if let Some((nrank, _)) = self.merges.find(nodes[l].tok, nodes[rn].tok) {
                    heap.push((nrank, l));
                }
            }
        }
        let mut i = 0usize;
        while i != END {
            out.push(nodes[i].tok);
            i = nodes[i].next;
        }
    }
}

/// Pre-tokens up to this many symbols merge out of stack scratch.
const BPE_STACK_SYMS: usize = 64;

/// One symbol of the linked list the heap merge walks.
#[derive(Debug, Clone, Copy)]
struct Sym {
    /// token id of the symbol run
    tok: u32,
    /// previous symbol, or [`usize::MAX`] at the head
    prev: usize,
    /// next symbol, or [`usize::MAX`] at the tail
    next: usize,
}

impl Sym {
    /// Placeholder for the stack array; every slot is overwritten before use.
    const EMPTY: Self = Self {
        tok: 0,
        prev: 0,
        next: 0,
    };
}

/// Min-heap of `(merge_rank, left_index)` over caller-provided storage.
///
/// A `BinaryHeap` would be the obvious choice, but it owns a `Vec`: this keeps
/// the small pre-tokens that dominate real text off the allocator while
/// reproducing the same pop order (ascending rank, then ascending index).
struct PairHeap<'a> {
    /// backing storage, at least as long as the number of live entries
    items: &'a mut [(u32, usize)],
    /// live entries, a heap in `items[..len]`
    len: usize,
}

impl PairHeap<'_> {
    /// Push one pair, keeping the min-heap invariant.
    fn push(&mut self, item: (u32, usize)) {
        // The caller reserves more slots than the merge can ever produce, so
        // reaching the end means the reservation is wrong, not that the input
        // is unusual. Dropping the entry would silently break BPE parity.
        assert!(self.len < self.items.len(), "BPE heap overflow");
        self.items[self.len] = item;
        let mut at = self.len;
        self.len += 1;
        while at > 0 {
            let up = (at - 1) / 2;
            if self.items[up] <= self.items[at] {
                break;
            }
            self.items.swap(up, at);
            at = up;
        }
    }

    /// Pop the smallest pair, or `None` when the heap is empty.
    fn pop(&mut self) -> Option<(u32, usize)> {
        if self.len == 0 {
            return None;
        }
        let last = self.len - 1;
        self.items.swap(0, last);
        let out = self.items[last];
        self.len = last;
        let mut at = 0usize;
        loop {
            let (left, right) = (2 * at + 1, 2 * at + 2);
            let mut min = at;
            if left < self.len && self.items[left] < self.items[min] {
                min = left;
            }
            if right < self.len && self.items[right] < self.items[min] {
                min = right;
            }
            if min == at {
                break;
            }
            self.items.swap(min, at);
            at = min;
        }
        Some(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn push_str_array(out: &mut Vec<u8>, items: &[&str]) {
        out.extend_from_slice(&9u32.to_le_bytes()); // array
        out.extend_from_slice(&8u32.to_le_bytes()); // string elements
        out.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
            push_str(out, s);
        }
    }

    enum TestEntry<'a> {
        Strs(&'a [&'a str]),
        U32s(&'a [u32]),
        U32(u32),
        U64(u64),
        I32(i32),
        I64(i64),
    }

    /// Minimal GGUF (header + metadata, no tensors) around `entries`.
    fn gguf_meta(entries: &[(&str, TestEntry)]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (key, entry) in entries {
            push_str(&mut out, key);
            match entry {
                TestEntry::Strs(items) => push_str_array(&mut out, items),
                TestEntry::U32s(items) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for x in *items {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                TestEntry::U32(x) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                TestEntry::U64(x) => {
                    out.extend_from_slice(&10u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                TestEntry::I32(x) => {
                    out.extend_from_slice(&5u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                TestEntry::I64(x) => {
                    out.extend_from_slice(&11u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out
    }

    fn gguf_tokenizer(tokens: &[&str], merges: &[&str], eos: Option<u32>) -> Vec<u8> {
        let mut entries = vec![
            ("tokenizer.ggml.tokens", TestEntry::Strs(tokens)),
            ("tokenizer.ggml.merges", TestEntry::Strs(merges)),
        ];
        if let Some(eos) = eos {
            entries.push(("tokenizer.ggml.eos_token_id", TestEntry::U32(eos)));
        }
        gguf_meta(&entries)
    }

    fn load(bytes: &[u8]) -> Result<Tokenizer, TokError> {
        let g = GgufFile::from_bytes(bytes.to_vec()).expect("valid gguf fixture");
        Tokenizer::from_gguf(&g)
    }

    /// The 256 single-byte tokens, in byte order (ids 0..256).
    fn byte_tokens() -> Vec<String> {
        let (b2c, _) = byte_maps();
        (0..256).map(|b| b2c[b].to_string()).collect()
    }

    fn as_strs(v: &[String]) -> Vec<&str> {
        v.iter().map(String::as_str).collect()
    }

    /// Byte-level vocabulary plus `hello` merges (printable ASCII maps to
    /// itself, so the merge strings are plain text) and two special tokens.
    fn hello_fixture(eos: Option<u32>) -> Vec<Tokenizer> {
        let mut tokens = byte_tokens();
        tokens.extend(
            [
                "he",
                "hel",
                "hell",
                "hello",
                "<|end|>",
                "<|content_model_end_sampling|>",
            ]
            .map(String::from),
        );
        let tokens = as_strs(&tokens);
        let bytes = gguf_tokenizer(&tokens, &["h e", "he l", "hel l", "hell o"], eos);
        vec![load(&bytes).expect("tokenizer builds")]
    }

    #[test]
    fn from_gguf_maps_bytes_merges_and_specials() {
        let tk = hello_fixture(Some(42)).pop().expect("one tokenizer");
        assert_eq!(tk.eos_id(), 42);
        assert_eq!(tk.vocab.len(), 256 + 6);
        // the 256 byte tokens round-trip both directions
        for b in 0..256usize {
            assert_eq!(tk.byte_token[b], u32::try_from(b).expect("fits u32"));
            assert_eq!(
                tk.decode_bytes(u32::try_from(b).expect("fits u32"))
                    .expect("valid id"),
                vec![u8::try_from(b).expect("0..=255")]
            );
            assert_eq!(tk.token_str(b), byte_tokens()[b]);
        }
        // merges resolve to ranks and merged ids
        let id = |s: &str| tk.token_id(s).unwrap_or_else(|| panic!("{s} in vocab"));
        assert_eq!(
            tk.merges.find(id("h"), id("e")),
            Some((0, id("he"))),
            "first merge has rank 0"
        );
        assert_eq!(tk.merges.find(id("hell"), id("o")), Some((3, id("hello"))));
        assert_eq!(tk.merges.find(id("o"), id("hell")), None, "pairs are ordered");
        assert_eq!(tk.encode("hello"), vec![id("hello")]);
        assert_eq!(
            tk.encode("hell"),
            vec![id("hell")],
            "the longest merge wins"
        );
        assert_eq!(tk.decode(&tk.encode("hello")).expect("valid ids"), "hello");
        // specials: detected from `<|...|>`, longest first, matched verbatim
        assert_eq!(
            tk.special_tokens,
            vec![id("<|content_model_end_sampling|>"), id("<|end|>")]
        );
        let mut want = tk.encode("hi");
        want.push(id("<|end|>"));
        assert_eq!(tk.encode_with_special("hi<|end|>"), want);
        assert_eq!(tk.token_id("not a token"), None);
    }

    #[test]
    fn from_gguf_duplicate_merge_keeps_the_first_rank() {
        let mut tokens = byte_tokens();
        tokens.push("ab".to_owned());
        let tokens = as_strs(&tokens);
        let bytes = gguf_tokenizer(&tokens, &["a b", "a b"], None);
        let tk = load(&bytes).expect("tokenizer builds");
        let (a, b) = (
            tk.token_id("a").expect("a"),
            tk.token_id("b").expect("b"),
        );
        assert_eq!(
            tk.merges.find(a, b).expect("a b merge").0,
            0,
            "llama.cpp keeps the first"
        );
    }

    #[test]
    fn merge_table_duplicate_pairs_keep_the_lowest_rank() {
        let mut entries = vec![
            MergeEntry {
                left: 3,
                right: 1,
                merged: 10,
                rank: 5,
            },
            MergeEntry {
                left: 3,
                right: 1,
                merged: 11,
                rank: 2,
            },
            MergeEntry {
                left: 3,
                right: 2,
                merged: 12,
                rank: 9,
            },
            MergeEntry {
                left: 0,
                right: 1,
                merged: 13,
                rank: 0,
            },
        ];
        let table = MergeTable::build(4, &[&entries]).expect("table builds");
        assert_eq!(table.find(3, 1), Some((2, 11)), "lowest rank wins");
        assert_eq!(table.find(3, 2), Some((9, 12)));
        assert_eq!(table.find(0, 1), Some((0, 13)));
        assert_eq!(table.find(0, 0), None, "missing pair");
        assert_eq!(table.find(4, 1), None, "left id outside the vocabulary");

        // A wide bucket takes the sorted lookup path; every row must survive.
        entries.clear();
        for i in 0..12u32 {
            entries.push(MergeEntry {
                left: 1,
                right: i,
                merged: 100 + i,
                rank: 11 - i,
            });
        }
        let table = MergeTable::build(2, &[&entries]).expect("wide table builds");
        for i in 0..12u32 {
            assert_eq!(table.find(1, i), Some((11 - i, 100 + i)), "right {i}");
        }
        assert_eq!(table.find(1, 12), None);
        assert_eq!(table.find(0, 0), None, "empty bucket");
    }

    #[test]
    fn from_gguf_eos_falls_back_to_the_special_token_then_the_last_id() {
        let tk = hello_fixture(None).pop().expect("one tokenizer");
        assert_eq!(
            tk.eos_id(),
            tk.token_id("<|content_model_end_sampling|>").expect("special")
        );
        let tokens = byte_tokens();
        let tokens = as_strs(&tokens);
        let tk = load(&gguf_tokenizer(&tokens, &[], None)).expect("tokenizer builds");
        assert_eq!(
            tk.eos_id(),
            255,
            "the 200_006 default is out of range for 256 ids"
        );
    }

    #[test]
    fn from_gguf_eos_out_of_vocab_falls_back_safely() {
        let tokens = byte_tokens();
        let tokens = as_strs(&tokens);
        let last = u32::try_from(tokens.len()).expect("fits u32") - 1;
        // an id past the vocabulary must not reach `spans`
        let tk = load(&gguf_tokenizer(&tokens, &[], Some(1_000_000))).expect("tokenizer builds");
        assert_eq!(tk.eos_id(), last);
        // an in-range id is honoured verbatim
        let tk = load(&gguf_tokenizer(&tokens, &[], Some(7))).expect("tokenizer builds");
        assert_eq!(tk.eos_id(), 7);
    }

    #[test]
    fn from_gguf_rejects_malformed_metadata() {
        let vocab = byte_tokens();
        let tokens = as_strs(&vocab);
        let cases: [(&str, Vec<u8>); 6] = [
            (
                "no tokens key",
                gguf_meta(&[("tokenizer.ggml.merges", TestEntry::Strs(&[]))]),
            ),
            (
                "tokens not a string array",
                gguf_meta(&[(
                    "tokenizer.ggml.tokens",
                    TestEntry::U32s(&[1, 2, 3]),
                )]),
            ),
            (
                "no merges key",
                gguf_meta(&[("tokenizer.ggml.tokens", TestEntry::Strs(&tokens))]),
            ),
            (
                "merge without a separator",
                gguf_tokenizer(&tokens, &["abc"], None),
            ),
            (
                "merge of unknown symbols",
                gguf_tokenizer(&tokens, &["zz zz"], None),
            ),
            (
                "no byte tokens",
                gguf_tokenizer(&["hello"], &[], None),
            ),
        ];
        for (what, bytes) in cases {
            let Err(err) = load(&bytes) else {
                panic!("{what}: must be rejected");
            };
            let ok = match what {
                "no tokens key" | "tokens not a string array" => {
                    matches!(err, TokError::BadKey("tokenizer.ggml.tokens"))
                }
                "no merges key" => matches!(err, TokError::BadKey("tokenizer.ggml.merges")),
                "merge without a separator" | "merge of unknown symbols" => {
                    matches!(err, TokError::BadMerge)
                }
                _ => matches!(err, TokError::MissingByteToken),
            };
            assert!(ok, "{what}: {err:?}");
        }
    }

    #[test]
    fn decode_bytes_into_appends_in_place() {
        let tk = hello_fixture(None).pop().expect("one tokenizer");
        let mut buf = b"pre:".to_vec();
        let id = tk.token_id("hello").expect("hello");
        tk.decode_bytes_into(id, &mut buf).expect("valid id");
        assert_eq!(buf, b"pre:hello");
        let before = buf.clone();
        assert!(matches!(
            tk.decode_bytes_into(u32::MAX, &mut buf),
            Err(TokError::BadId(u32::MAX))
        ));
        assert_eq!(buf, before, "a bad id must not touch the buffer");
    }

    #[test]
    fn decode_bytes_into_handles_ascii_and_byte_level_tokens() {
        let tk = hello_fixture(None).pop().expect("one tokenizer");
        let mut out = Vec::new();
        // ASCII takes the copy fast path
        let hello = tk.token_id("hello").expect("hello");
        tk.decode_bytes_into(hello, &mut out).expect("valid id");
        assert_eq!(out, b"hello");
        // byte-level tokens map their Unicode stand-in back to the raw byte
        let (b2c, _) = byte_maps();
        for b in [0x00u8, 0x0a, 0x20, 0x7f, 0x80, 0xc3, 0xff] {
            let s = b2c[usize::from(b)].to_string();
            let id = tk.token_id(&s).expect("byte token in vocab");
            out.clear();
            tk.decode_bytes_into(id, &mut out).expect("valid id");
            assert_eq!(u32::from(out[0]), u32::from(b), "byte {b:#04x}");
            assert_eq!(out.len(), 1, "byte {b:#04x} is one byte");
        }
        // a multi-byte UTF-8 token survives the non-ASCII path
        let chars = "ünïcode ✓";
        let ids = tk.encode(chars);
        let mut joined = Vec::new();
        for &id in &ids {
            tk.decode_bytes_into(id, &mut joined).expect("valid id");
        }
        assert_eq!(String::from_utf8(joined).expect("valid utf8"), chars);
    }

    #[test]
    fn encode_with_special_tolerates_unmatched_markers() {
        let tk = hello_fixture(Some(1)).pop().expect("one tokenizer");
        let end = tk.token_id("<|end|>").expect("special");
        let long = tk
            .token_id("<|content_model_end_sampling|>")
            .expect("special");
        for text in [
            "<|",
            "<|<|",
            "<|<|<|",
            "<|end",
            "<|end|",
            "<|nope|>",
            "<|end|>",
            "<|end|>x",
            "a<|end|>b<|end|>c",
            "<|content_model_end_sampling|>",
            "<|end|><|content_model_end_sampling|>",
        ] {
            let ids = tk.encode_with_special(text);
            assert_eq!(tk.decode(&ids).expect("valid ids"), text, "round trip {text:?}");
        }
        assert_eq!(tk.encode_with_special("<|end|>"), vec![end]);
        assert_eq!(
            tk.encode_with_special("a<|end|>b<|end|>c"),
            [
                tk.encode("a"),
                vec![end],
                tk.encode("b"),
                vec![end],
                tk.encode("c")
            ]
            .concat()
        );
        assert_eq!(tk.encode_with_special("<|content_model_end_sampling|>"), vec![long]);
        // an unknown `<|...|>` is plain text, not a special
        assert!(!tk.encode_with_special("<|nope|>").contains(&end));
        // encode_into appends without clearing what is already there
        let mut out = vec![7u32];
        tk.encode_into("hi", &mut out);
        assert_eq!(out[0], 7);
        assert_eq!(&out[1..], tk.encode("hi").as_slice());
    }

    #[test]
    fn tokenizer_is_send_sync_static() {
        fn assert_bounds<T: Send + Sync + 'static>() {}
        assert_bounds::<Tokenizer>();
    }

    #[test]
    fn vocab_index_survives_growth_and_duplicates() {
        let mut vocab = Vocab::with_capacity(2);
        for i in 0..10_000 {
            let id = vocab.insert(&format!("t{i}")).expect("fits u32");
            assert_eq!(usize::try_from(id).expect("fits usize"), i);
        }
        for i in 0..10_000 {
            assert_eq!(
                vocab.find(&format!("t{i}")),
                Some(u32::try_from(i).expect("fits u32"))
            );
        }
        assert_eq!(vocab.find("t10000"), None);
        // a repeated token keeps the later id, like `HashMap::insert`
        let dup = vocab.insert("t0").expect("fits u32");
        assert_eq!(vocab.find("t0"), Some(dup));
        assert_eq!(vocab.get(dup as usize), "t0");
    }

    #[test]
    fn vocab_growth_keeps_every_token_findable() {
        // Deliberately start at the smallest table so every insert rehashes.
        let mut vocab = Vocab::with_capacity(1);
        let mut names: Vec<String> = Vec::new();
        for (step, n) in [9usize, 150, 3_000].iter().enumerate() {
            for k in 0..*n {
                let s = format!("s{step}t{k}");
                let id = vocab.insert(&s).expect("fits u32");
                assert_eq!(usize::try_from(id).expect("fits usize"), names.len());
                names.push(s);
            }
            // after each growth step the whole index is still intact
            assert!(vocab.slots.len() >= vocab.len() * 2, "load factor held");
            for (id, name) in names.iter().enumerate() {
                assert_eq!(
                    vocab.find(name),
                    Some(u32::try_from(id).expect("fits u32")),
                    "{name} lost after growing"
                );
            }
            assert_eq!(vocab.find("nope"), None);
        }
    }

    #[test]
    fn vocab_bulk_index_finds_every_token() {
        // Past the 16k threshold, so the hashes are computed by worker threads.
        const N: usize = 20_000;
        let mut vocab = Vocab::with_capacity(N);
        for i in 0..N {
            vocab.push(&format!("b{i}")).expect("fits u32");
        }
        vocab.build_index();
        for i in 0..N {
            assert_eq!(
                vocab.find(&format!("b{i}")),
                Some(u32::try_from(i).expect("fits u32"))
            );
        }
        assert_eq!(vocab.find("b20000"), None);
        assert!(vocab.slots.len() >= N * 2, "index stays under half load");
    }

    /// Append `a + b` to the vocabulary and record the merge. The rank is the
    /// row's position in `entries`, so later rows lose to earlier ones.
    fn add_merge(vocab: &mut Vocab, entries: &mut Vec<MergeEntry>, a: &str, b: &str) {
        let aid = vocab.find(a).expect("left symbol in vocab");
        let bid = vocab.find(b).expect("right symbol in vocab");
        let mut joined = String::with_capacity(a.len() + b.len());
        joined.push_str(a);
        joined.push_str(b);
        let out = match vocab.find(&joined) {
            Some(id) => id,
            None => vocab.insert(&joined).expect("vocab < 4G"),
        };
        let rank = u32::try_from(entries.len()).expect("merges < 4G");
        entries.push(MergeEntry {
            left: aid,
            right: bid,
            merged: out,
            rank,
        });
    }

    /// Build a `Tokenizer` around a vocabulary and its merge rows.
    fn tokenizer_from(
        vocab: Vocab,
        entries: &[MergeEntry],
        byte_token: &[u32; 256],
    ) -> Tokenizer {
        Tokenizer {
            merges: MergeTable::build(vocab.len(), &[entries]).expect("merge table fits u32"),
            vocab,
            byte_token: *byte_token,
            char_to_byte: byte_maps().1,
            eos_id: 0,
            special_tokens: Vec::new(),
            specials: FxHashMap::default(),
        }
    }

    /// Synthetic but realistic tokenizer parts: the full 256 byte alphabet plus
    /// doubling merges for whitespace runs, base64-ish letter runs and common
    /// English words. Construction is cheap, so it serves both benchmarks and
    /// parity tests against the reference BPE.
    fn synth_parts() -> (Vocab, Vec<MergeEntry>, [u32; 256]) {
        let (byte_to_char, _) = byte_maps();
        let mut vocab = Vocab::with_capacity(1024);
        let mut byte_token = [u32::MAX; 256];
        for b in 0usize..256 {
            let mut one = [0u8; 4];
            let s = byte_to_char[b].encode_utf8(&mut one);
            byte_token[b] = vocab.insert(s).expect("vocab < 4G");
        }
        let mut entries = Vec::new();
        // Whitespace runs: 1 -> 2 -> 4 -> ... -> 2048.
        let mut cur = vocab.get(0x20).to_string();
        for _ in 0..11 {
            add_merge(&mut vocab, &mut entries, &cur, &cur);
            cur = format!("{cur}{cur}");
        }
        // Base64-ish "QUJD" runs (printable ASCII maps to itself).
        add_merge(&mut vocab, &mut entries, "Q", "U");
        add_merge(&mut vocab, &mut entries, "J", "D");
        add_merge(&mut vocab, &mut entries, "QU", "JD");
        let mut quad = String::from("QUJD");
        for _ in 0..9 {
            add_merge(&mut vocab, &mut entries, &quad, &quad);
            quad = format!("{quad}{quad}");
        }
        // Prose words merged left to right into whole-word tokens.
        for word in [
            "the", "and", "of", "to", "in", "is", "that", "for", "it", "as", "with", "was",
            "on", "be", "at", "by", "not", "this", "from", "or", "which", "one", "have", "all",
        ] {
            let mut acc = String::new();
            let mut first = true;
            for c in word.chars() {
                let mut one = [0u8; 4];
                let cs = c.encode_utf8(&mut one);
                if first {
                    acc.push_str(cs);
                    first = false;
                } else {
                    add_merge(&mut vocab, &mut entries, &acc, cs);
                    acc.push_str(cs);
                }
            }
        }
        (vocab, entries, byte_token)
    }

    fn synth_tokenizer() -> Tokenizer {
        let (vocab, entries, byte_token) = synth_parts();
        tokenizer_from(vocab, &entries, &byte_token)
    }

    #[expect(clippy::cast_precision_loss, reason = "benchmark reporting only")]
    fn bench_case(tokenizer: &Tokenizer, name: &str, text: &str) {
        let mut sink = 0usize;
        let mut elapsed = Duration::ZERO;
        let mut iters = 0u32;
        let mut total_tokens = 0usize;
        loop {
            let t0 = Instant::now();
            let ids = tokenizer.encode(text);
            elapsed += t0.elapsed();
            iters += 1;
            total_tokens += ids.len();
            sink = sink.wrapping_add(ids.len());
            if (elapsed >= Duration::from_millis(300) && iters >= 3) || iters >= 2000 {
                break;
            }
        }
        let per_op = elapsed / iters;
        let toks_per_sec = total_tokens as f64 / elapsed.as_secs_f64();
        println!(
            "BENCH bpe/{name}: {:?}/op, {:.0} tok/s, {} tokens/op (sink {sink})",
            per_op,
            toks_per_sec,
            total_tokens / iters as usize
        );
    }

    /// Same merge, Vec scratch: the pre-T4 allocation path, kept for the A/B
    /// timing below.
    fn bpe_merge_vec_scratch(tk: &Tokenizer, syms: &[u32]) -> Vec<u32> {
        let mut out = Vec::new();
        if syms.len() < 2 {
            out.extend_from_slice(syms);
            return out;
        }
        let mut nodes = vec![Sym::EMPTY; syms.len()];
        let mut pairs = vec![(0u32, 0usize); 2 * syms.len()];
        tk.bpe_merge(syms, &mut out, &mut nodes, &mut pairs);
        out
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_bpe_stack_vs_vec_scratch() {
        // Alternates the two scratch strategies in one process, so the numbers
        // share a CPU state: this measures the allocation, not the machine.
        let tk = synth_tokenizer();
        for (name, bytes, reps) in [
            ("b64_40", 40usize, 2000u32),
            ("spaces_2048", 2048usize, 200u32),
        ] {
            let unit: &[u8] = if name == "b64_40" { b"QUJD" } else { b" " };
            let text: Vec<u8> = unit.iter().cycle().take(bytes).copied().collect();
            let syms: Vec<u32> = text
                .iter()
                .map(|&b| tk.byte_token[usize::from(b)])
                .collect();
            let mut sink = 0usize;
            let mut stack = Duration::ZERO;
            let mut vecs = Duration::ZERO;
            for _ in 0..reps {
                let t0 = Instant::now();
                sink += bpe_merge_vec_scratch(&tk, &syms).len();
                vecs += t0.elapsed();
                let t0 = Instant::now();
                let mut out = Vec::new();
                tk.bpe_symbols_heap(&syms, &mut out);
                stack += t0.elapsed();
                sink += out.len();
            }
            assert_eq!(bpe_merge_vec_scratch(&tk, &syms), {
                let mut out = Vec::new();
                tk.bpe_symbols_heap(&syms, &mut out);
                out
            });
            println!(
                "BENCH bpe_scratch/{name}: stack {:?}/op, vec {:?}/op (sink {sink})",
                stack / reps,
                vecs / reps
            );
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_bpe_long_pretokens() {
        let tk = synth_tokenizer();
        let spaces = " ".repeat(2048);
        let b64 = "QUJD".repeat(512);
        let prose = "the quick brown fox jumps over the lazy dog and it was not this one \
                     that have all of them in as with or from which to be at by on is that \
                     for the and of to in it as"
            .repeat(20);
        // One pre-token per call in the 17..=64 symbol band, where the stack
        // scan and the heap merge are closest in cost.
        let mid = "QUJD".repeat(10);
        let tiny = "QUJD".repeat(3);
        bench_case(&tk, "spaces_2048", &spaces);
        bench_case(&tk, "b64_2048", &b64);
        bench_case(&tk, "b64_12", &tiny);
        bench_case(&tk, "b64_40", &mid);
        bench_case(&tk, "prose_4k", &prose);
    }

    /// Fallback fixture for machines without the checkpoint: ~424k tokens and
    /// ~422k merges, the same order of magnitude as the real 200k/424k tables.
    fn synthetic_tokenizer_gguf() -> Vec<u8> {
        const P: usize = 650;
        let mut tokens = byte_tokens();
        tokens.push("<|content_model_end_sampling|>".to_owned());
        tokens.extend((0..P).map(|i| format!("p{i}")));
        tokens.extend((0..P).map(|j| format!("q{j}")));
        for i in 0..P {
            tokens.extend((0..P).map(|j| format!("p{i}q{j}")));
        }
        let merges: Vec<String> = (0..P)
            .flat_map(|i| (0..P).map(move |j| format!("p{i} q{j}")))
            .collect();
        let tokens = as_strs(&tokens);
        let merges = as_strs(&merges);
        gguf_tokenizer(&tokens, &merges, None)
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_open_and_tokenizer_startup() {
        const MODEL: &str = "/home/ash/models/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf";
        let from_file = std::path::Path::new(MODEL).is_file();
        let fixture = (!from_file).then(synthetic_tokenizer_gguf);
        println!(
            "BENCH startup: source={}",
            if from_file { MODEL } else { "synthetic 424k" }
        );
        // Best of three: first-touch page faults dominate the first run.
        let mut best = Duration::MAX;
        for _ in 0..3 {
            let bytes = fixture.clone();
            let t0 = Instant::now();
            let g = if from_file {
                GgufFile::open(MODEL).expect("open model")
            } else {
                GgufFile::from_bytes(bytes.expect("synthetic fixture")).expect("parse fixture")
            };
            let t_open = t0.elapsed();
            let n_tokens = g.meta_str_arr("tokenizer.ggml.tokens").unwrap_or_default().len();
            let n_merges = g.meta_str_arr("tokenizer.ggml.merges").unwrap_or_default().len();
            let t1 = Instant::now();
            let tk = Tokenizer::from_gguf(&g).expect("tokenizer");
            let t_tok = t1.elapsed();
            let total = t0.elapsed();
            println!(
                "BENCH startup: open {:?} ({} MiB, {n_tokens} tokens, {n_merges} merges), \
                 tokenizer {:?}, total {:?} (eos {})",
                t_open,
                g.mmap.len() >> 20,
                t_tok,
                total,
                tk.eos_id()
            );
            best = best.min(total);
        }
        println!("BENCH startup: best total {best:?}");
    }

    #[test]
    fn byte_map_round_trips_all_bytes() {
        let (b2c, c2b) = byte_maps();
        for (b, &c) in b2c.iter().enumerate() {
            assert_eq!(c2b[c as usize], u16::try_from(b).expect("0..=255"));
        }
    }

    #[test]
    fn malformed_short_merge_is_error_not_panic() {
        let mut tokens = byte_tokens();
        tokens.push("x".to_owned());
        let tokens = as_strs(&tokens);
        for bad in ["", "x", "x "] {
            let bytes = gguf_tokenizer(&tokens, &[bad], None);
            let err = load(&bytes).expect_err("short merge must be rejected");
            assert!(matches!(err, TokError::BadMerge), "{bad:?}: {err:?}");
        }
    }

    /// The original `O(n²)` merge loop, kept as the behavioural reference.
    fn reference_bpe(tk: &Tokenizer, bytes: &[u8]) -> Vec<u32> {
        let mut syms: Vec<u32> = bytes
            .iter()
            .map(|&b| tk.byte_token[usize::from(b)])
            .collect();
        let mut len = syms.len();
        while len > 1 {
            let mut best: Option<(usize, u32, u32)> = None;
            for i in 0..len - 1 {
                if let Some((rank, merged)) = tk.merges.find(syms[i], syms[i + 1]) {
                    if best.is_none_or(|(_, br, _)| rank < br) {
                        best = Some((i, rank, merged));
                    }
                }
            }
            let Some((i, _, merged)) = best else { break };
            syms[i] = merged;
            syms.copy_within(i + 2..len, i + 1);
            len -= 1;
        }
        syms.truncate(len);
        syms
    }

    fn bpe_once(tk: &Tokenizer, bytes: &[u8]) -> Vec<u32> {
        let mut syms: Vec<u32> = bytes
            .iter()
            .map(|&b| tk.byte_token[usize::from(b)])
            .collect();
        let mut out = Vec::new();
        tk.bpe_symbols(&mut syms, &mut out);
        out
    }

    /// Adds random merges (with duplicate ranks, so ties are common) on top of
    /// the synthetic vocabulary.
    fn stress_tokenizer(seed: u64) -> Tokenizer {
        let (mut vocab, mut entries, byte_token) = synth_parts();
        let mut x = seed | 1;
        let rnd = |x: &mut u64| {
            *x ^= *x << 13;
            *x ^= *x >> 7;
            *x ^= *x << 17;
            *x
        };
        for _ in 0..300 {
            let n = u64::try_from(vocab.len()).expect("vocab < 4G");
            let a = usize::try_from(rnd(&mut x) % n).expect("in range");
            let b = usize::try_from(rnd(&mut x) % n).expect("in range");
            let rank = u32::try_from(rnd(&mut x) % 64).expect("in range");
            let joined = format!("{}{}", vocab.get(a), vocab.get(b));
            let id = vocab.insert(&joined).expect("vocab < 4G");
            entries.push(MergeEntry {
                left: u32::try_from(a).expect("fits u32"),
                right: u32::try_from(b).expect("fits u32"),
                merged: id,
                rank,
            });
        }
        tokenizer_from(vocab, &entries, &byte_token)
    }

    #[test]
    fn bpe_heap_matches_reference_on_stress_inputs() {
        let tk = stress_tokenizer(0x5eed);
        let alphabet = b"  \n\tABabxyQ0J/=";
        let alpha = alphabet.len();
        let mut x = 0x1234_5678_9abc_def0u64;
        let rnd = |x: &mut u64| {
            *x ^= *x << 13;
            *x ^= *x >> 7;
            *x ^= *x << 17;
            *x
        };
        // Lengths straddling the scan/heap threshold, including long runs.
        for len in (0..40).chain([64, 65, 127, 128, 200, 513, 1024]) {
            for _ in 0..8 {
                let bytes: Vec<u8> = (0..len)
                    .map(|_| alphabet[usize::try_from(rnd(&mut x) % alpha as u64).expect("in range")])
                    .collect();
                assert_eq!(
                    bpe_once(&tk, &bytes),
                    reference_bpe(&tk, &bytes),
                    "mismatch for len {len}: {:?}",
                    String::from_utf8_lossy(&bytes)
                );
            }
        }
    }

    #[test]
    fn bpe_heap_matches_reference_on_pathological_repeats() {
        let tk = synth_tokenizer();
        for len in [0usize, 1, 2, 15, 16, 17, 64, 255, 256, 1000, 2048, 4096] {
            for unit in [&b" "[..], b"QUJD", b"\n", "é".as_bytes(), b"ab"] {
                let bytes: Vec<u8> = unit.iter().cycle().take(len).copied().collect();
                assert_eq!(bpe_once(&tk, &bytes), reference_bpe(&tk, &bytes));
            }
        }
    }

    #[test]
    fn empty_and_single_symbol_inputs_do_not_underflow() {
        let tk = synth_tokenizer();
        let mut out = Vec::new();
        tk.bpe_symbols_heap(&[], &mut out);
        assert_eq!(out, [] as [u32; 0]);
        tk.bpe_symbols_heap(&[7], &mut out);
        assert_eq!(out, vec![7]);
        let mut empty = Vec::new();
        tk.bpe_symbols(&mut empty, &mut out);
        assert_eq!(out, vec![7]);
    }

    #[test]
    fn encode_round_trips_and_matches_reference_bpe() {
        let tk = stress_tokenizer(7);
        for text in [
            "",
            " ",
            "    ",
            "hello world",
            "the quick brown fox jumps over the lazy dog",
            "  \n\t\n  ",
            "QUJDQUJDQUJDQUJD",
            "héllo wörld — ünïcode ✨ 日本語 テキスト",
            "a\u{301}\u{302}\u{303}b",
            "\r\n\r\n",
            "<|not_a_special_token|>",
            &" ".repeat(1000),
            &"Ab1 234567890 /\\=+".repeat(100),
        ] {
            let ids = tk.encode(text);
            assert_eq!(
                tk.decode(&ids).expect("valid ids"),
                text,
                "round trip failed for {text:?}"
            );
        }
    }

    #[test]
    fn encode_does_not_panic_on_pathological_input() {
        let tk = synth_tokenizer();
        let cases = [
            "A".repeat(200_000),
            "e\u{301}".repeat(50_000),
            "日本".repeat(30_000),
            "\r".repeat(100_000),
            format!("{}{}", " \r\n".repeat(20_000), "ab".repeat(20_000)),
            "<|".repeat(50_000),
        ];
        for text in cases {
            let ids = tk.encode(&text);
            assert!(!ids.is_empty(), "no tokens produced");
            assert_eq!(tk.decode(&ids).expect("valid ids"), text);
        }
    }

    #[test]
    fn encode_with_special_stays_linear_on_unmatched_markers() {
        // A run of `<|` markers used to rescan the whole remaining text for a
        // closing `|>` at every marker, which is quadratic: 100k markers over
        // 200 KB spent tens of seconds there. The longest-token window makes
        // each marker a constant amount of work.
        let tk = hello_fixture(None).pop().expect("one tokenizer");
        let text = "<|".repeat(100_000);
        let small = "<|".repeat(25_000);
        let time = |s: &str| {
            let mut best = Duration::MAX;
            for _ in 0..3 {
                let t0 = Instant::now();
                let ids = tk.encode_with_special(s);
                best = best.min(t0.elapsed());
                assert_eq!(tk.decode(&ids).expect("valid ids"), s, "round trip");
            }
            best
        };
        let t_small = time(&small);
        let t_big = time(&text);
        // Four times the input for well under sixteen times the time: the
        // quadratic version stepped by 16, and the absolute cap catches a
        // regression while the ratio stays robust to a loaded machine.
        assert!(
            t_big < t_small * 8 + Duration::from_millis(50),
            "4x the markers cost {t_big:?} against {t_small:?}"
        );
        assert!(
            t_big < Duration::from_millis(750),
            "100k unmatched markers took {t_big:?}"
        );
        // No marker is a special token here, so the split equals plain encode.
        assert_eq!(tk.encode_with_special(&text), tk.encode(&text));
    }

    #[test]
    fn encode_handles_a_giant_combining_mark_run() {
        // One letter followed by 200k combining marks is a single word run.
        // The regex engine used to exhaust its backtrack budget on this input
        // and silently tokenize the rest unsplit; the hand-written splitter has
        // no budget to exhaust and finds the same single pre-token.
        let tk = synth_tokenizer();
        let text = format!("a{}", "\u{301}".repeat(200_000));
        let spans = hand_split(&text);
        assert_eq!(spans, vec![(0, text.len())], "expected one pre-token");
        let ids = tk.encode(&text);
        assert!(!ids.is_empty(), "no tokens produced");
        assert_eq!(tk.decode(&ids).expect("valid ids"), text);
    }

    #[test]
    fn decode_bytes_matches_decode_per_token() {
        let tk = synth_tokenizer();
        let text = "mixed ✓ text with\tspaces and ünïcode";
        let ids = tk.encode(text);
        let mut bytes = Vec::new();
        for &id in &ids {
            tk.decode_bytes_into(id, &mut bytes).expect("valid id");
        }
        assert_eq!(tk.decode(&ids).expect("valid ids"), text);
        assert_eq!(String::from_utf8(bytes).expect("valid utf8"), text);
        assert!(matches!(tk.decode_bytes(u32::MAX), Err(TokError::BadId(_))));
    }

    /// Reference pre-token segmentation from `fancy_regex`, the splitter the
    /// production code replaced.
    fn regex_split(re: &Regex, text: &str) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            let Ok(Some(m)) = re.find_from_pos(text, pos) else {
                out.push((pos, text.len()));
                break;
            };
            let (start, end) = (m.start(), m.end());
            if end <= pos {
                pos += text[pos..].chars().next().map_or(1, char::len_utf8);
                continue;
            }
            if start > pos {
                out.push((pos, start));
            }
            out.push((start, end));
            pos = end;
        }
        out
    }

    /// The same segmentation from the hand-written splitter.
    fn hand_split(text: &str) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while let Some(end) = split_end(text, pos) {
            assert!(end > pos, "splitter must advance at {pos} of {text:?}");
            out.push((pos, end));
            pos = end;
        }
        out
    }

    fn assert_splits_match(text: &str) {
        let segments = |spans: Vec<(usize, usize)>| -> Vec<String> {
            spans.iter().map(|&(s, e)| text[s..e].to_owned()).collect()
        };
        assert_eq!(
            segments(hand_split(text)),
            segments(regex_split(split_regex(), text)),
            "pre-token mismatch for {text:?}"
        );
    }

    /// Text that exercises every alternative, every backtracking path and every
    /// class boundary of the GPT-4o pattern.
    fn splitter_corpus() -> Vec<String> {
        [
            // whitespace
            "", " ", "   ", "\t", "\n", "\r", "\r\n", "\r\n\r\n", "\t\t", "\n\n\n",
            "   \n", "   \n   ", " \n  a", "a\n", "a  ", "a   b", "  \r\n\t  ", "\r",
            "a\tb", "a\r\nb", "a\nb", "a  b   c    d", " \r\n", "\n  ", "  \n  ",
            // words, case mixing and the `A*B+` / `A+B*` split
            "a", "A", "AB", "Ab", "aB", "aBcD", "ABC def", "Hello World", "hello world",
            "  hello", "hello  ", "   hello   world   ", "ABCd", "aBC", "AbCdEf",
            "UPPER lower MiXeD", "x", "X1", "1X",
            // contractions, both cases
            "it's", "it's fine", "don't", "they're", "we've", "I'm", "you'll", "he'd",
            "IT'S", "DON'T", "THEY'RE", "WE'VE", "I'M", "YOU'LL", "HE'D",
            "x'S", "x'LL", "x'RE", "x'VE", "x'M", "x'D", "x'T", "'s", "'S", "'ll",
            "'", "''", "a'", "a'b", "a'B", "aQQ'", "e\u{301}'s", "日本's", "x\u{301}Y",
            // numbers
            "1", "12", "123", "1234", "12345", "0", "007", "3.14159", "1,000", "1st",
            "42nd", "1 2 3", "a1", "1a", "1'2", "½ ⅓ Ⅻ", "①②③", "١٢٣",
            // punctuation and symbols
            "!", "!!!", "!?.,", "a!b", "a!", "http://example.com/path", "a/b/c", "/",
            "//", "a//b", "\\", "a\\b", "()[]{}", "-- -> ===", "a = b + c;", "e.g. i.e.",
            "\"quoted\"", "(paren)", "x,y;z:w", "#hash @at $dollar %percent *star",
            "+-*/", "!!\r\n", "<|end|>", "<|content_model_end_sampling|>",
            "a<|end|>b", "  !", " !", "\t!", "!!/", "///", "..", "...", "......",
            // unicode
            "Héllo wörld", "Ünïcödé", "日本語のテキスト", "中文测试", "한국어",
            "Русский текст", "Ελληνικά", "a\u{301}b", "e\u{301}\u{302}\u{303}",
            "\u{0}\u{1}\u{7f}", "😀😁😂", "👍🏽", "a😀b", "✓ ✗", "€100", "𝕬𝖇𝖈",
            "a\u{00a0}b", "a\u{2003}b", "a\u{2028}b", "a\u{3000}b", "\u{200b}z\u{200b}",
            "a\u{fe0f}", "नमस्ते दुनिया", "العربية", "עברית", "  😀  ", "ⅫⅫⅫ",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
    }

    #[test]
    fn splitter_matches_the_regex_on_a_corpus() {
        for text in splitter_corpus() {
            assert_splits_match(&text);
        }
    }

    #[test]
    fn splitter_matches_the_regex_on_every_short_input() {
        // Every string of up to three characters over the characters that the
        // alternatives branch on: all prefix/lookahead/quantifier overlaps.
        let alphabet: Vec<char> = "aA1' \t\r\n/-_.\u{0301}é日Ⅻ😀".chars().collect();
        let base = alphabet.len();
        for len in 1..=3usize {
            for mut n in 0..base.pow(u32::try_from(len).expect("small")) {
                let mut text = String::new();
                for _ in 0..len {
                    text.push(alphabet[n % base]);
                    n /= base;
                }
                assert_splits_match(&text);
            }
        }
    }

    #[test]
    fn splitter_matches_the_regex_on_random_text() {
        let alphabet: Vec<char> =
            "aAzZ09'\" \t\r\n/\\!?.,_-()éü日Ж😀\u{0301}\u{00a0}Ⅻ½¼"
                .chars()
                .collect();
        let base = u64::try_from(alphabet.len()).expect("small alphabet");
        let mut x = 0x5eed_1234_9abc_def0u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..2_000 {
            let len = usize::try_from(rnd() % 48).expect("small");
            let text: String = (0..len)
                .map(|_| alphabet[usize::try_from(rnd() % base).expect("in range")])
                .collect();
            assert_splits_match(&text);
        }
    }

    /// The class tables are the only place where the splitter can drift from
    /// the regex without failing a text case: check every scalar value.
    #[test]
    #[ignore = "exhaustive: three regex matches per Unicode scalar value"]
    fn class_tables_match_the_regex() {
        let letter = Regex::new(r"\A\p{L}\z").expect("valid class");
        let mark = Regex::new(r"\A\p{M}\z").expect("valid class");
        let number = Regex::new(r"\A\p{N}\z").expect("valid class");
        let space = Regex::new(r"\A\s\z").expect("valid class");
        let mut bad: Vec<String> = Vec::new();
        for cp in 0..=0x0010_FFFFu32 {
            let Some(c) = char::from_u32(cp) else { continue };
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf);
            let class = char_class(c);
            for (bit, want) in [
                (CLASS_LETTER, letter.is_match(s).expect("match")),
                (CLASS_MARK, mark.is_match(s).expect("match")),
                (CLASS_NUMBER, number.is_match(s).expect("match")),
                (CLASS_SPACE, space.is_match(s).expect("match")),
            ] {
                if (class & bit != 0) != want {
                    bad.push(format!("U+{cp:04X} class bit {bit} = {}", class & bit));
                }
            }
        }
        assert!(
            bad.is_empty(),
            "{} code points disagree with the regex: {:?}",
            bad.len(),
            &bad[..bad.len().min(16)]
        );
    }

    #[test]
    fn from_gguf_eos_accepts_every_integer_width() {
        let tokens = byte_tokens();
        let tokens = as_strs(&tokens);
        let last = u32::try_from(tokens.len()).expect("fits u32") - 1;
        let build = |entry: TestEntry<'_>| {
            let bytes = gguf_meta(&[
                ("tokenizer.ggml.tokens", TestEntry::Strs(&tokens)),
                ("tokenizer.ggml.merges", TestEntry::Strs(&[])),
                ("tokenizer.ggml.eos_token_id", entry),
            ]);
            load(&bytes).expect("tokenizer builds").eos_id()
        };
        for entry in [
            TestEntry::U32(7),
            TestEntry::U64(7),
            TestEntry::I32(7),
            TestEntry::I64(7),
        ] {
            assert_eq!(build(entry), 7, "eos must be honoured for every integer tag");
        }
        // An unusable id still falls back instead of indexing past the vocab.
        for entry in [
            TestEntry::I32(-1),
            TestEntry::I64(i64::MAX),
            TestEntry::U64(u64::MAX),
            TestEntry::I64(i64::MIN),
        ] {
            assert_eq!(build(entry), last, "an out-of-range id must fall back");
        }
    }
}
