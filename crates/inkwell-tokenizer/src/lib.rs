//! Byte-level BPE tokenizer for `inkling2` (`pre` type: GPT-4o splitter).
//! Ports llama.cpp `llama-vocab.cpp` BPE + `unicode.cpp` GPT-4o regex split.

use fancy_regex::Regex;
use inkwell_gguf::{GgufFile, GgufStr, MetaValue};
use rustc_hash::{FxHashMap, FxHasher};
use std::hash::Hasher;
use std::sync::OnceLock;
use thiserror::Error;

/// Errors from building or running the tokenizer.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum TokError {
    /// required metadata key missing or mistyped
    #[error("missing/bad tokenizer key {0}")]
    BadKey(&'static str),
    /// the pre-tokenizer regex failed to compile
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

/// Merge-table key: the two symbol ids being merged.
type MergeKey = (u32, u32);
/// Merge-table value: `(merge_rank, merged_token)`.
type MergeRank = (u32, u32);
/// One parsed merge-table entry.
type MergeEntry = (MergeKey, MergeRank);

// The active llama.cpp GPT4O branch (llama-vocab.cpp): the o200k case-aware
// pattern, not the HF "gpt-4o" simplification.
const GPT4O_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pre-tokens at or below this length use the direct rescan loop: for a
/// handful of symbols it beats allocating the linked list and heap.
const BPE_SCAN_LIMIT: usize = 16;

/// Compile the pre-tokenizer once per process: `fancy_regex` compilation is
/// ~1 ms and every `Tokenizer` shares the same immutable pattern.
fn split_regex() -> Result<&'static Regex, TokError> {
    static RE: OnceLock<Result<Regex, String>> = OnceLock::new();
    match RE.get_or_init(|| Regex::new(GPT4O_PATTERN).map_err(|e| e.to_string())) {
        Ok(re) => Ok(re),
        Err(msg) => Err(TokError::Regex(msg.clone())),
    }
}

/// `FxHash` of a token's bytes, used to index [`Vocab`].
#[expect(
    clippy::cast_possible_truncation,
    reason = "index seed: any 32-bit prefix of the hash is fine"
)]
fn token_hash(s: &str) -> usize {
    let mut h = FxHasher::default();
    h.write(s.as_bytes());
    h.finish() as usize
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
    /// open-addressed `id + 1` slots (0 = empty), length is a power of two
    slots: Vec<u32>,
    mask: usize,
}

impl Vocab {
    fn with_capacity(n: usize) -> Self {
        let cap = n.saturating_mul(2).next_power_of_two().max(8);
        Self {
            buf: String::new(),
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

    fn find(&self, s: &str) -> Option<u32> {
        if self.spans.is_empty() {
            return None;
        }
        let mut i = token_hash(s) & self.mask;
        loop {
            let slot = self.slots[i];
            if slot == 0 {
                return None;
            }
            if self.get(slot as usize - 1) == s {
                return Some(slot - 1);
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Append a token and index it. A duplicate string keeps the later id,
    /// matching `HashMap::insert` (llama.cpp keeps the last occurrence).
    fn insert(&mut self, s: &str) -> Result<u32, TokError> {
        // `id + 1` is the slot payload, so ids stop one short of the u32 space.
        let id = u32::try_from(self.spans.len())
            .ok()
            .filter(|&i| i < u32::MAX)
            .ok_or(TokError::TooBig("vocabulary"))?;
        // Probe first: the slot found is either empty (new token) or already
        // holds this string (duplicate). Nothing is written until the arena
        // has accepted the string.
        let mut i = token_hash(s) & self.mask;
        while self.slots[i] != 0 {
            if self.get(self.slots[i] as usize - 1) == s {
                break;
            }
            i = (i + 1) & self.mask;
        }
        let start = u32::try_from(self.buf.len()).map_err(|_| TokError::TooBig("vocabulary"))?;
        let len = u32::try_from(s.len()).map_err(|_| TokError::TooBig("vocabulary"))?;
        start.checked_add(len).ok_or(TokError::TooBig("vocabulary"))?;
        self.buf.push_str(s);
        self.spans.push((start, len));
        // New token or duplicate: the newest id wins either way.
        self.slots[i] = id + 1;
        if self.spans.len().saturating_mul(2) > self.slots.len() {
            self.grow();
        }
        Ok(id)
    }

    /// Rebuild the index at twice the size, keeping the highest id per token.
    fn grow(&mut self) {
        let cap = self.slots.len().saturating_mul(2);
        let mask = cap - 1;
        let mut slots = vec![0u32; cap];
        for (id, _) in self.spans.iter().enumerate() {
            let s = self.get(id);
            let mut i = token_hash(s) & mask;
            loop {
                if slots[i] == 0 {
                    slots[i] = u32::try_from(id).expect("id fits u32") + 1;
                    break;
                }
                if self.get(slots[i] as usize - 1) == s {
                    slots[i] = u32::try_from(id).expect("id fits u32") + 1;
                    break;
                }
                i = (i + 1) & mask;
            }
        }
        self.slots = slots;
        self.mask = mask;
    }
}

/// Byte-level BPE tokenizer (GPT-2 byte map, GPT-4o pre-split, rank merges).
#[derive(Debug)]
pub struct Tokenizer {
    /// token strings, contiguous
    vocab: Vocab,
    /// `(left_token, right_token) -> (merge_rank, merged_token)`.
    /// Interning merge strings as token ids avoids nearly a million small
    /// allocations for the 424k-merge inkling vocabulary and makes every hot
    /// BPE lookup two integer hashes instead of two string hashes.
    merge_ranks: FxHashMap<MergeKey, MergeRank>,
    byte_token: [u32; 256],
    char_to_byte: [u16; 512],
    split_re: &'static Regex,
    eos_id: u32,
    /// ids of `<|...|>` tokens, longest token first
    special_tokens: Vec<u32>,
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

/// Resolve one chunk of the merge table: split `"first second"`, map both
/// halves and the concatenation to token ids.
fn parse_merge_chunk(
    vocab: &Vocab,
    g: &GgufFile,
    chunk: &[GgufStr],
    base: usize,
) -> Result<Vec<MergeEntry>, TokError> {
    let mut entries = Vec::with_capacity(chunk.len());
    let mut merged = String::new();
    for (j, span) in chunk.iter().enumerate() {
        let s = g.str_val(*span);
        // "first second" — split on the space after the first byte (byte 1 may
        // sit inside a multi-byte char; search bytes).
        let bytes = s.as_bytes();
        if bytes.len() < 3 {
            return Err(TokError::BadMerge);
        }
        let sep = bytes[1..]
            .iter()
            .position(|&b| b == b' ')
            .map(|p| p + 1)
            .ok_or(TokError::BadMerge)?;
        let (a, b) = (&s[..sep], &s[sep + 1..]);
        if b.is_empty() {
            return Err(TokError::BadMerge);
        }
        let aid = vocab.find(a).ok_or(TokError::BadMerge)?;
        let bid = vocab.find(b).ok_or(TokError::BadMerge)?;
        merged.clear();
        merged.push_str(a);
        merged.push_str(b);
        let out = vocab.find(&merged).ok_or(TokError::BadMerge)?;
        let rank = u32::try_from(base + j).map_err(|_| TokError::TooBig("merge table"))?;
        entries.push(((aid, bid), (rank, out)));
    }
    Ok(entries)
}

/// Insert parsed entries, keeping the first rank for a repeated pair
/// (llama.cpp behaviour).
fn insert_merges(map: &mut FxHashMap<MergeKey, MergeRank>, entries: Vec<MergeEntry>) {
    for (key, rank) in entries {
        map.entry(key).or_insert(rank);
    }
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
    /// inconsistent, `TooBig` when it does not fit the `u32` id space, or
    /// `Regex` when the pre-tokenizer fails to compile.
    ///
    /// # Panics
    /// If a merge-parsing worker thread panics, which only happens on an
    /// internal bug (the parser itself returns `Result`).
    pub fn from_gguf(g: &GgufFile) -> Result<Self, TokError> {
        // Fail fast on the (cached) pre-tokenizer before the expensive tables.
        let split_re = split_regex()?;
        let toks = g
            .meta_str_arr("tokenizer.ggml.tokens")
            .ok_or(TokError::BadKey("tokenizer.ggml.tokens"))?;
        let mut vocab = Vocab::with_capacity(toks.len());
        for span in toks {
            vocab.insert(&g.str_val(*span))?;
        }

        let merges = g
            .meta_str_arr("tokenizer.ggml.merges")
            .ok_or(TokError::BadKey("tokenizer.ggml.merges"))?;
        let mut merge_ranks: FxHashMap<MergeKey, MergeRank> = FxHashMap::default();
        merge_ranks.reserve(merges.len());
        // Resolving merge strings into token ids is read-only against the
        // vocabulary and dominates tokenizer construction (424k merges on
        // inkling). Split it over the cores; insertion of the compact integer
        // entries stays serial and deterministic. Capped at 8 because the
        // parse is memory-bound well before that.
        let nth = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8);
        if nth <= 1 || merges.len() < 16_384 {
            insert_merges(&mut merge_ranks, parse_merge_chunk(&vocab, g, merges, 0)?);
        } else {
            let chunk_len = merges.len().div_ceil(nth);
            let mut parsed = Vec::with_capacity(nth);
            std::thread::scope(|scope| {
                let mut jobs = Vec::with_capacity(nth);
                for (ci, chunk) in merges.chunks(chunk_len).enumerate() {
                    let vocab = &vocab;
                    jobs.push(
                        scope.spawn(move || parse_merge_chunk(vocab, g, chunk, ci * chunk_len)),
                    );
                }
                for job in jobs {
                    parsed.push(job.join().expect("merge parser panicked"));
                }
            });
            for part in parsed {
                insert_merges(&mut merge_ranks, part?);
            }
        }

        let (byte_to_char, char_to_byte) = byte_maps();
        let mut byte_token = [u32::MAX; 256];
        let mut one = [0u8; 4];
        for (b, id) in byte_token.iter_mut().enumerate() {
            let s = byte_to_char[b].encode_utf8(&mut one);
            *id = vocab.find(s).ok_or(TokError::MissingByteToken)?;
        }

        let eos_id = match g.meta.get("tokenizer.ggml.eos_token_id") {
            Some(MetaValue::U32(id)) => *id,
            _ => vocab
                .find("<|content_model_end_sampling|>")
                .unwrap_or(200_006),
        };
        let mut special_tokens: Vec<u32> = (0..vocab.len())
            .filter(|&i| {
                let s = vocab.get(i);
                s.starts_with("<|") && s.ends_with("|>")
            })
            .map(|i| u32::try_from(i).expect("token ids fit u32"))
            .collect();
        // Longest first, so `<|content_text|>` wins over a `<|content|>` prefix.
        special_tokens.sort_by_key(|&id| std::cmp::Reverse(vocab.get(id as usize).len()));

        Ok(Self {
            vocab,
            merge_ranks,
            byte_token,
            char_to_byte,
            split_re,
            eos_id,
            special_tokens,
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
    #[must_use]
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 4 + 8);
        let mut rest = text;
        while !rest.is_empty() {
            // Scan once for the next `<|` instead of running one full-string
            // search per special token (60 tokens on inkling). At each marker,
            // the length-sorted table gives the longest verbatim match.
            let mut next_match: Option<(usize, usize, u32)> = None;
            let mut search = 0usize;
            while let Some(rel) = rest[search..].find("<|") {
                let pos = search + rel;
                if let Some(&id) = self
                    .special_tokens
                    .iter()
                    .find(|&&id| rest[pos..].starts_with(self.token_str(id as usize)))
                {
                    next_match = Some((pos, self.token_str(id as usize).len(), id));
                    break;
                }
                search = pos + 2;
                if search >= rest.len() {
                    break;
                }
            }
            let Some((pos, len, id)) = next_match else {
                out.extend(self.encode(rest));
                break;
            };
            if pos > 0 {
                out.extend(self.encode(&rest[..pos]));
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
    #[expect(
        clippy::single_match_else,
        reason = "the no-match and backtrack-failure fallbacks share one arm"
    )]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        // GPT-4o pre-split runs on the RAW text (llama.cpp order). Initial
        // byte-level token ids are table lookups, so no per-word byte-mapped
        // Unicode string is materialized at all.
        let mut out = Vec::with_capacity(text.len() / 4 + 8);
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        while pos < text.len() {
            match self.split_re.find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    let (start, end) = (m.start(), m.end());
                    if end <= pos {
                        // Empty match: step one character to guarantee
                        // progress, exactly like `find_iter` does.
                        pos += text[pos..].chars().next().map_or(1, char::len_utf8);
                        continue;
                    }
                    if start > pos {
                        // The splitter can leave gaps; never drop input bytes.
                        self.bpe_word_into(&bytes[pos..start], &mut out);
                    }
                    self.bpe_word_into(&bytes[start..end], &mut out);
                    pos = end;
                }
                // A backtracking failure (pathological untrusted input) must
                // not panic a long-running server: encode the rest without
                // splitting. Byte-level BPE needs no character boundaries.
                Ok(None) | Err(_) => {
                    self.bpe_word_into(&bytes[pos..], &mut out);
                    break;
                }
            }
        }
        out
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
                if let Some(&(rank, merged)) = self.merge_ranks.get(&(syms[i], syms[i + 1])) {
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
    fn bpe_symbols_heap(&self, syms: &[u32], out: &mut Vec<u32>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        /// End-of-list sentinel.
        const END: usize = usize::MAX;

        struct Sym {
            tok: u32,
            prev: usize,
            next: usize,
        }

        let n = syms.len();
        // Fewer than two symbols cannot be merged (and `n == 0` would underflow
        // the `n - 1` pair loop below).
        if n < 2 {
            out.extend_from_slice(syms);
            return;
        }
        let mut nodes: Vec<Sym> = Vec::with_capacity(n);
        for (i, &tok) in syms.iter().enumerate() {
            nodes.push(Sym {
                tok,
                prev: i.wrapping_sub(1),
                next: if i + 1 < n { i + 1 } else { END },
            });
        }
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some(&(rank, _)) = self.merge_ranks.get(&(syms[i], syms[i + 1])) {
                heap.push(Reverse((rank, i)));
            }
        }
        while let Some(Reverse((rank, l))) = heap.pop() {
            let r = nodes[l].next;
            if r == END {
                continue;
            }
            // Stale-entry check: the pair must still exist at this rank.
            let Some(&(cur_rank, merged)) = self.merge_ranks.get(&(nodes[l].tok, nodes[r].tok))
            else {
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
                if let Some(&(prank, _)) = self.merge_ranks.get(&(nodes[p].tok, nodes[l].tok)) {
                    heap.push(Reverse((prank, p)));
                }
            }
            if rn != END {
                if let Some(&(nrank, _)) = self.merge_ranks.get(&(nodes[l].tok, nodes[rn].tok)) {
                    heap.push(Reverse((nrank, l)));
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
            tk.merge_ranks[&(id("h"), id("e"))],
            (0, id("he")),
            "first merge has rank 0"
        );
        assert_eq!(tk.merge_ranks[&(id("hell"), id("o"))], (3, id("hello")));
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
        assert_eq!(tk.merge_ranks[&(a, b)].0, 0, "llama.cpp keeps the first");
    }

    #[test]
    fn from_gguf_eos_falls_back_to_the_special_token_then_a_constant() {
        let tk = hello_fixture(None).pop().expect("one tokenizer");
        assert_eq!(
            tk.eos_id(),
            tk.token_id("<|content_model_end_sampling|>").expect("special")
        );
        let tokens = byte_tokens();
        let tokens = as_strs(&tokens);
        let tk = load(&gguf_tokenizer(&tokens, &[], None)).expect("tokenizer builds");
        assert_eq!(tk.eos_id(), 200_006);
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

    fn add_merge(
        vocab: &mut Vocab,
        merges: &mut FxHashMap<MergeKey, MergeRank>,
        a: &str,
        b: &str,
    ) {
        let aid = vocab.find(a).expect("left symbol in vocab");
        let bid = vocab.find(b).expect("right symbol in vocab");
        let mut joined = String::with_capacity(a.len() + b.len());
        joined.push_str(a);
        joined.push_str(b);
        let out = match vocab.find(&joined) {
            Some(id) => id,
            None => vocab.insert(&joined).expect("vocab < 4G"),
        };
        let rank = u32::try_from(merges.len()).expect("merges < 4G");
        merges.insert((aid, bid), (rank, out));
    }

    /// Synthetic but realistic tokenizer: the full 256 byte alphabet plus
    /// doubling merges for whitespace runs, base64-ish letter runs and common
    /// English words. Construction is cheap, so it serves both benchmarks and
    /// parity tests against the reference BPE.
    fn synth_tokenizer() -> Tokenizer {
        let (byte_to_char, char_to_byte) = byte_maps();
        let mut vocab = Vocab::with_capacity(1024);
        let mut byte_token = [u32::MAX; 256];
        for b in 0usize..256 {
            let mut one = [0u8; 4];
            let s = byte_to_char[b].encode_utf8(&mut one);
            byte_token[b] = vocab.insert(s).expect("vocab < 4G");
        }
        let mut merge_ranks: FxHashMap<MergeKey, MergeRank> = FxHashMap::default();
        // Whitespace runs: 1 -> 2 -> 4 -> ... -> 2048.
        let mut cur = vocab.get(0x20).to_string();
        for _ in 0..11 {
            add_merge(&mut vocab, &mut merge_ranks, &cur, &cur);
            cur = format!("{cur}{cur}");
        }
        // Base64-ish "QUJD" runs (printable ASCII maps to itself).
        add_merge(&mut vocab, &mut merge_ranks, "Q", "U");
        add_merge(&mut vocab, &mut merge_ranks, "J", "D");
        add_merge(&mut vocab, &mut merge_ranks, "QU", "JD");
        let mut quad = String::from("QUJD");
        for _ in 0..9 {
            add_merge(&mut vocab, &mut merge_ranks, &quad, &quad);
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
                    add_merge(&mut vocab, &mut merge_ranks, &acc, cs);
                    acc.push_str(cs);
                }
            }
        }
        Tokenizer {
            vocab,
            merge_ranks,
            byte_token,
            char_to_byte,
            split_re: split_regex().expect("GPT4O pattern compiles"),
            eos_id: 0,
            special_tokens: Vec::new(),
        }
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
        bench_case(&tk, "spaces_2048", &spaces);
        bench_case(&tk, "b64_2048", &b64);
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
            let n_tokens = g.meta_str_arr("tokenizer.ggml.tokens").map_or(0, <[GgufStr]>::len);
            let n_merges = g.meta_str_arr("tokenizer.ggml.merges").map_or(0, <[GgufStr]>::len);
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
                if let Some(&(rank, merged)) = tk.merge_ranks.get(&(syms[i], syms[i + 1])) {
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
        let mut tk = synth_tokenizer();
        let mut x = seed | 1;
        let rnd = |x: &mut u64| {
            *x ^= *x << 13;
            *x ^= *x >> 7;
            *x ^= *x << 17;
            *x
        };
        for _ in 0..300 {
            let n = u64::try_from(tk.vocab.len()).expect("vocab < 4G");
            let a = usize::try_from(rnd(&mut x) % n).expect("in range");
            let b = usize::try_from(rnd(&mut x) % n).expect("in range");
            let rank = u32::try_from(rnd(&mut x) % 64).expect("in range");
            let joined = format!("{}{}", tk.vocab.get(a), tk.vocab.get(b));
            let id = tk.vocab.insert(&joined).expect("vocab < 4G");
            tk.merge_ranks.insert(
                (
                    u32::try_from(a).expect("fits u32"),
                    u32::try_from(b).expect("fits u32"),
                ),
                (rank, id),
            );
        }
        tk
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
}
