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

/// `FxHash` of a token's bytes, used as the tag of [`Vocab`]'s index slots.
#[expect(
    clippy::cast_possible_truncation,
    reason = "index tag: any 32-bit prefix of the hash is fine"
)]
fn token_hash(s: &str) -> u32 {
    let mut h = FxHasher::default();
    h.write(s.as_bytes());
    h.finish() as u32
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
        let hash = token_hash(s);
        let mut i = usize::try_from(hash).expect("u32 fits usize") & self.mask;
        loop {
            let slot = self.slots[i];
            if slot == 0 {
                return None;
            }
            if slot_hash(slot) == hash {
                let id = slot_id(slot);
                if self.get(usize::try_from(id).expect("u32 fits usize")) == s {
                    return Some(id);
                }
            }
            i = (i + 1) & self.mask;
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
        let hash = token_hash(s);
        let mut i = usize::try_from(hash).expect("u32 fits usize") & self.mask;
        while self.slots[i] != 0 {
            let slot = self.slots[i];
            if slot_hash(slot) == hash
                && self.get(usize::try_from(slot_id(slot)).expect("u32 fits usize")) == s
            {
                break;
            }
            i = (i + 1) & self.mask;
        }
        // New token or duplicate: the newest id wins either way.
        self.slots[i] = pack_slot(hash, id);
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
                *hash = token_hash(self.get(id));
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
                            *hash = token_hash(&buf[start as usize..(start + len) as usize]);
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
            let mut i = usize::try_from(hash).expect("u32 fits usize") & self.mask;
            while self.slots[i] != 0 {
                let slot = self.slots[i];
                if slot_hash(slot) == hash
                    && self.get(usize::try_from(slot_id(slot)).expect("u32 fits usize")) == s
                {
                    break;
                }
                i = (i + 1) & self.mask;
            }
            self.slots[i] = pack_slot(hash, u32::try_from(id).expect("id fits u32"));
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
            let hash = token_hash(s);
            let mut i = usize::try_from(hash).expect("u32 fits usize") & mask;
            while slots[i] != 0 {
                let slot = slots[i];
                if slot_hash(slot) == hash
                    && self.get(usize::try_from(slot_id(slot)).expect("u32 fits usize")) == s
                {
                    break;
                }
                i = (i + 1) & mask;
            }
            slots[i] = pack_slot(hash, u32::try_from(id).expect("id fits u32"));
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
        let mut has_dup = false;
        for w in offsets.windows(2) {
            let lo = usize::try_from(w[0]).expect("offset fits usize");
            let hi = usize::try_from(w[1]).expect("offset fits usize");
            let len = hi - lo;
            if len <= 1 {
                continue;
            }
            let Some(bucket) = slots.get_mut(lo..hi) else {
                return Err(TokError::BadMerge);
            };
            if len == 2 {
                if bucket[0].right > bucket[1].right
                    || (bucket[0].right == bucket[1].right && bucket[0].rank > bucket[1].rank)
                {
                    bucket.swap(0, 1);
                }
                if bucket[0].right == bucket[1].right {
                    has_dup = true;
                }
                continue;
            }
            bucket.sort_unstable_by_key(|s| (s.right, s.rank));
            if !has_dup && bucket.windows(2).any(|p| p[0].right == p[1].right) {
                has_dup = true;
            }
        }
        if !has_dup {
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
    split_re: &'static Regex,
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
        entries.push(MergeEntry {
            left: aid,
            right: bid,
            merged: out,
            rank,
        });
    }
    Ok(entries)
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
        let parts: Vec<Vec<MergeEntry>> = if nth <= 1 || n_merges < 16_384 {
            vec![parse_merge_chunk(&vocab, g, &spans, 0)?]
        } else {
            let chunk_len = n_merges.div_ceil(nth);
            let results: Vec<Result<Vec<MergeEntry>, TokError>> = std::thread::scope(|scope| {
                let mut jobs = Vec::with_capacity(nth);
                for (ci, chunk) in spans.chunks(chunk_len).enumerate() {
                    let vocab = &vocab;
                    jobs.push(
                        scope.spawn(move || parse_merge_chunk(vocab, g, chunk, ci * chunk_len)),
                    );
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

        let (byte_to_char, char_to_byte) = byte_maps();
        let mut byte_token = [u32::MAX; 256];
        let mut one = [0u8; 4];
        for (b, id) in byte_token.iter_mut().enumerate() {
            let s = byte_to_char[b].encode_utf8(&mut one);
            *id = vocab.find(s).ok_or(TokError::MissingByteToken)?;
        }

        // An out-of-vocab id would index past `spans` on the first sample, so
        // clamp: meta id (if in range) -> named special -> last id.
        let eos_id = match g.meta.get("tokenizer.ggml.eos_token_id") {
            Some(MetaValue::U32(id))
                if usize::try_from(*id).is_ok_and(|i| i < vocab.len()) =>
            {
                *id
            }
            _ => vocab
                .find("<|content_model_end_sampling|>")
                .or_else(|| u32::try_from(vocab.len().saturating_sub(1)).ok())
                .unwrap_or(0),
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
            split_re,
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
    #[must_use]
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 4 + 8);
        let mut rest = text;
        while !rest.is_empty() {
            // Scan once for the next `<|` instead of running one full-string
            // search per special token (60 tokens on inkling).
            let mut next_match: Option<(usize, usize, u32)> = None;
            let mut search = 0usize;
            while let Some(rel) = rest[search..].find("<|") {
                let pos = search + rel;
                let tail = &rest[pos..];
                let mut hit = tail
                    .get(2..)
                    .and_then(|body| body.find("|>"))
                    .and_then(|e| tail.get(..e + 4))
                    .and_then(|cand| self.specials.get(cand))
                    .copied();
                if hit.is_none() {
                    hit = self
                        .special_tokens
                        .iter()
                        .copied()
                        .find(|&id| tail.starts_with(self.token_str(id as usize)));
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
    #[expect(
        clippy::single_match_else,
        reason = "the no-match and backtrack-failure fallbacks share one arm"
    )]
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        // GPT-4o pre-split runs on the RAW text (llama.cpp order). Initial
        // byte-level token ids are table lookups, so no per-word byte-mapped
        // Unicode string is materialized at all.
        out.reserve(text.len() / 4 + 8);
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
                        self.bpe_word_into(&bytes[pos..start], out);
                    }
                    self.bpe_word_into(&bytes[start..end], out);
                    pos = end;
                }
                // A backtracking failure (pathological untrusted input) must
                // not panic a long-running server: encode the rest without
                // splitting. Byte-level BPE needs no character boundaries.
                Ok(None) | Err(_) => {
                    self.bpe_word_into(&bytes[pos..], out);
                    break;
                }
            }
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
            if let Some((rank, _)) = self.merges.find(syms[i], syms[i + 1]) {
                heap.push(Reverse((rank, i)));
            }
        }
        while let Some(Reverse((rank, l))) = heap.pop() {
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
                    heap.push(Reverse((prank, p)));
                }
            }
            if rn != END {
                if let Some((nrank, _)) = self.merges.find(nodes[l].tok, nodes[rn].tok) {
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
            split_re: split_regex().expect("GPT4O pattern compiles"),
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
