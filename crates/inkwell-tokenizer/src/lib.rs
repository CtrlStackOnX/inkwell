//! Byte-level BPE tokenizer for `inkling2` (`pre` type: GPT-4o splitter).
//! Ports llama.cpp `llama-vocab.cpp` BPE + `unicode.cpp` GPT-4o regex split.

use fancy_regex::Regex;
use inkwell_gguf::{GgufFile, MetaValue};
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::path::Path;
use std::sync::Arc;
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
    Regex(Box<fancy_regex::Error>),
    /// a token id outside the vocabulary was decoded
    #[error("token id {0} out of range")]
    BadId(u32),
    /// the merge table refers to symbols absent from the token table
    #[error("inconsistent tokenizer merge table")]
    BadMerge,
    /// a byte-level base token is absent from the token table
    #[error("incomplete byte-level tokenizer vocabulary")]
    MissingByteToken,
    /// I/O error reading a tokenizer file
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parse error reading a Hugging Face tokenizer file
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    /// unsupported or malformed tokenizer file structure
    #[error("invalid tokenizer format: {0}")]
    BadFormat(&'static str),
}

// The active llama.cpp GPT4O branch (llama-vocab.cpp): the o200k case-aware
// pattern, not the HF "gpt-4o" simplification.
const GPT4O_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Byte-level BPE tokenizer (GPT-2 byte map, GPT-4o pre-split, rank merges).
#[derive(Debug)]
pub struct Tokenizer {
    tokens: Vec<Arc<str>>,
    token_to_id: FxHashMap<Arc<str>, u32>,
    /// `(left_token, right_token) -> (merge_rank, merged_token)`.
    /// Interning merge strings as token ids avoids nearly a million small
    /// allocations for the 424k-merge inkling vocabulary and makes every hot
    /// BPE lookup two integer hashes instead of two string hashes.
    merge_ranks: FxHashMap<(u32, u32), (u32, u32)>,
    byte_token: [u32; 256],
    byte_to_char: [char; 256],
    char_to_byte: [u16; 512],
    split_re: Regex,
    eos_id: u32,
    special_tokens: Vec<(Arc<str>, u32)>,
    ignore_merges: bool,
    /// Token IDs that exist only in HF `added_tokens` (not in `model.vocab`),
    /// excluded from `ignore_merges` direct byte-mapped piece lookup.
    added_only_ids: rustc_hash::FxHashSet<u32>,
}

fn meta_arr<'a>(g: &'a GgufFile, key: &'static str) -> Result<&'a [MetaValue], TokError> {
    match g.meta.get(key) {
        Some(MetaValue::Arr(a)) => Ok(a),
        _ => Err(TokError::BadKey(key)),
    }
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

fn split_merge_str(s: &str) -> Result<(&str, &str), TokError> {
    // "first second" — split on the space after the first byte
    // (byte 1 may sit inside a multi-byte char; search bytes).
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
    Ok((a, b))
}

fn resolve_merge_pair(
    token_to_id: &FxHashMap<Arc<str>, u32>,
    a: &str,
    b: &str,
    rank: usize,
    merged: &mut String,
) -> Result<((u32, u32), (u32, u32)), TokError> {
    let aid = *token_to_id.get(a).ok_or(TokError::BadMerge)?;
    let bid = *token_to_id.get(b).ok_or(TokError::BadMerge)?;
    merged.clear();
    merged.push_str(a);
    merged.push_str(b);
    let out = *token_to_id.get(merged.as_str()).ok_or(TokError::BadMerge)?;
    Ok(((aid, bid), (u32::try_from(rank).expect("merges < 4G"), out)))
}

fn parse_merge_chunk(
    token_to_id: &FxHashMap<Arc<str>, u32>,
    chunk: &[MetaValue],
    base: usize,
) -> Result<Vec<((u32, u32), (u32, u32))>, TokError> {
    let mut entries = Vec::with_capacity(chunk.len());
    let mut merged = String::new();
    for (j, m) in chunk.iter().enumerate() {
        match m {
            MetaValue::Str(s) => {
                let (a, b) = split_merge_str(s)?;
                entries.push(resolve_merge_pair(token_to_id, a, b, base + j, &mut merged)?);
            }
            _ => return Err(TokError::BadKey("tokenizer.ggml.merges")),
        }
    }
    Ok(entries)
}

/// Upper bound on Hugging Face `tokenizer.json` vocabulary table size so a
/// single malformed token ID cannot trigger a multi-gigabyte allocation.
const MAX_HF_VOCAB_SIZE: usize = 1_048_576;

#[derive(Deserialize)]
struct HfTokenizerJson {
    model: HfModel,
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    #[serde(default)]
    normalizer: Option<serde_json::Value>,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
    #[serde(default)]
    decoder: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct HfModel {
    #[serde(rename = "type")]
    model_type: Option<String>,
    vocab: FxHashMap<String, u32>,
    merges: Vec<HfMerge>,
    #[serde(default)]
    dropout: Option<serde_json::Value>,
    #[serde(default)]
    continuing_subword_prefix: Option<String>,
    #[serde(default)]
    end_of_word_suffix: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    ignore_merges: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HfMerge {
    Pair(String, String),
    Str(String),
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    normalized: bool,
}

fn validate_hf_pre_tokenizer<'a>(
    val: &'a serde_json::Value,
    split_pattern: &mut Option<&'a str>,
) -> Result<(), TokError> {
    let ty = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match ty {
        "ByteLevel" => {
            if val
                .get("add_prefix_space")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                return Err(TokError::BadFormat(
                    "unsupported ByteLevel pre_tokenizer with add_prefix_space=true",
                ));
            }
            Ok(())
        }
        "Split" => {
            let behavior = val.get("behavior").and_then(|v| v.as_str()).unwrap_or("");
            let invert = val.get("invert").and_then(|v| v.as_bool()).unwrap_or(false);
            let Some(regex) = val
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(|r| r.as_str())
            else {
                return Err(TokError::BadFormat(
                    "unsupported Split pre_tokenizer (expected Regex pattern)",
                ));
            };
            if behavior != "Isolated" || invert || split_pattern.is_some() {
                return Err(TokError::BadFormat(
                    "unsupported Split pre_tokenizer behavior",
                ));
            }
            *split_pattern = Some(regex);
            Ok(())
        }
        "Sequence" => {
            let Some(steps) = val.get("pretokenizers").and_then(|v| v.as_array()) else {
                return Err(TokError::BadFormat("malformed Sequence pre_tokenizer"));
            };
            for step in steps {
                validate_hf_pre_tokenizer(step, split_pattern)?;
            }
            Ok(())
        }
        _ => Err(TokError::BadFormat(
            "unsupported pre_tokenizer type (only ByteLevel / Split+ByteLevel supported)",
        )),
    }
}

fn validate_hf_pipeline(parsed: &HfTokenizerJson) -> Result<Option<&str>, TokError> {
    if parsed.model.dropout.as_ref().is_some_and(|v| !v.is_null()) {
        return Err(TokError::BadFormat("unsupported BPE dropout option"));
    }
    if parsed
        .model
        .continuing_subword_prefix
        .as_deref()
        .is_some_and(|s| !s.is_empty())
    {
        return Err(TokError::BadFormat(
            "unsupported BPE continuing_subword_prefix",
        ));
    }
    if parsed
        .model
        .end_of_word_suffix
        .as_deref()
        .is_some_and(|s| !s.is_empty())
    {
        return Err(TokError::BadFormat("unsupported BPE end_of_word_suffix"));
    }
    if parsed.model.byte_fallback {
        return Err(TokError::BadFormat("unsupported BPE byte_fallback=true"));
    }
    if let Some(ref norm) = parsed.normalizer {
        if !norm.is_null() {
            return Err(TokError::BadFormat(
                "unsupported tokenizer normalizer (expected null)",
            ));
        }
    }
    let mut split_pattern = None;
    if let Some(ref pre) = parsed.pre_tokenizer {
        if !pre.is_null() {
            validate_hf_pre_tokenizer(pre, &mut split_pattern)?;
        }
    }
    if let Some(ref dec) = parsed.decoder {
        if !dec.is_null() {
            let ty = dec.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if ty != "ByteLevel" {
                return Err(TokError::BadFormat(
                    "unsupported tokenizer decoder (expected ByteLevel)",
                ));
            }
        }
    }
    Ok(split_pattern)
}

#[derive(Deserialize)]
struct HfTokenizerConfig {
    eos_token: Option<HfTokenSpec>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HfTokenSpec {
    Str(String),
    Obj { content: String },
}

fn parse_hf_merge_chunk(
    token_to_id: &FxHashMap<Arc<str>, u32>,
    chunk: &[HfMerge],
    base: usize,
) -> Result<Vec<((u32, u32), (u32, u32))>, TokError> {
    let mut entries = Vec::with_capacity(chunk.len());
    let mut merged = String::new();
    for (j, m) in chunk.iter().enumerate() {
        let (a, b) = match m {
            HfMerge::Pair(a, b) => (a.as_str(), b.as_str()),
            HfMerge::Str(s) => split_merge_str(s)?,
        };
        entries.push(resolve_merge_pair(token_to_id, a, b, base + j, &mut merged)?);
    }
    Ok(entries)
}

impl Tokenizer {
    fn finalize(
        tokens: Vec<Arc<str>>,
        token_to_id: FxHashMap<Arc<str>, u32>,
        merge_ranks: FxHashMap<(u32, u32), (u32, u32)>,
        eos_id_opt: Option<u32>,
        extra_special_ids: &[u32],
        split_pattern: &str,
        ignore_merges: bool,
        added_only_ids: rustc_hash::FxHashSet<u32>,
    ) -> Result<Self, TokError> {
        let (byte_to_char, char_to_byte) = byte_maps();
        let mut byte_token = [u32::MAX; 256];
        let mut one = [0u8; 4];
        for (b, id) in byte_token.iter_mut().enumerate() {
            let s = byte_to_char[b].encode_utf8(&mut one);
            let found = *token_to_id.get(&*s).ok_or(TokError::MissingByteToken)?;
            if added_only_ids.contains(&found) {
                return Err(TokError::MissingByteToken);
            }
            *id = found;
        }

        let eos_id = eos_id_opt.unwrap_or_else(|| {
            token_to_id
                .get("<|content_model_end_sampling|>")
                .copied()
                .unwrap_or(200_006)
        });
        let mut special_set = rustc_hash::FxHashSet::default();
        let mut special_tokens: Vec<(Arc<str>, u32)> = Vec::new();
        for (i, s) in tokens.iter().enumerate() {
            let id = u32::try_from(i).expect("vocab < 4G");
            if s.starts_with("<|") && s.ends_with("|>") && special_set.insert(id) {
                special_tokens.push((s.clone(), id));
            }
        }
        for &id in extra_special_ids {
            if let Some(s) = tokens.get(id as usize) {
                if !s.is_empty() && special_set.insert(id) {
                    special_tokens.push((s.clone(), id));
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        Ok(Self {
            tokens,
            token_to_id,
            merge_ranks,
            byte_token,
            byte_to_char,
            char_to_byte,
            split_re: Regex::new(split_pattern).map_err(|e| TokError::Regex(Box::new(e)))?,
            eos_id,
            special_tokens,
            ignore_merges,
            added_only_ids,
        })
    }

    /// Build a bitmask of control/special/EOS token IDs (1 bit per vocab ID,
    /// covering `0..vocab_limit`) for LoopCD-Logits/Adaptive protection.
    #[must_use]
    pub fn control_token_mask(&self, vocab_limit: usize) -> Vec<u32> {
        let mut bits = vec![0u32; vocab_limit.div_ceil(32)];
        for &(_, id) in &self.special_tokens {
            let i = id as usize;
            if i < vocab_limit {
                bits[i >> 5] |= 1u32 << (i & 31);
            }
        }
        let eos = self.eos_id as usize;
        if eos < vocab_limit {
            bits[eos >> 5] |= 1u32 << (eos & 31);
        }
        bits
    }

    /// Build from GGUF metadata (`tokenizer.ggml.{tokens,merges,eos_token_id}`).
    ///
    /// # Errors
    /// `BadKey` when a required array is absent or has the wrong element type,
    /// `BadMerge`/`MissingByteToken` when the vocabulary is internally
    /// inconsistent, or `Regex` when the pre-tokenizer fails to compile.
    ///
    /// # Panics
    /// If the vocabulary exceeds `u32::MAX` tokens (never in practice).
    pub fn from_gguf(g: &GgufFile) -> Result<Self, TokError> {
        let toks = meta_arr(g, "tokenizer.ggml.tokens")?;
        let mut tokens = Vec::with_capacity(toks.len());
        let mut token_to_id = FxHashMap::default();
        token_to_id.reserve(toks.len());
        for (i, t) in toks.iter().enumerate() {
            match t {
                MetaValue::Str(s) => {
                    let id = u32::try_from(i).expect("vocab < 4G");
                    // One shared allocation serves both the id-indexed table
                    // and the reverse lookup key.
                    let tok: Arc<str> = Arc::from(s.as_str());
                    token_to_id.insert(tok.clone(), id);
                    tokens.push(tok);
                }
                _ => return Err(TokError::BadKey("tokenizer.ggml.tokens")),
            }
        }

        let merges = meta_arr(g, "tokenizer.ggml.merges")?;
        let mut merge_ranks = FxHashMap::default();
        merge_ranks.reserve(merges.len());
        let nth = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(4);
        if nth <= 1 || merges.len() < 16_384 {
            for x in parse_merge_chunk(&token_to_id, merges, 0)? {
                merge_ranks.insert(x.0, x.1);
            }
        } else {
            let chunk_len = merges.len().div_ceil(nth);
            let mut parsed = Vec::with_capacity(nth);
            std::thread::scope(|scope| {
                let mut jobs = Vec::with_capacity(nth);
                for (ci, chunk) in merges.chunks(chunk_len).enumerate() {
                    let tid = &token_to_id;
                    jobs.push(scope.spawn(move || parse_merge_chunk(tid, chunk, ci * chunk_len)));
                }
                for job in jobs {
                    parsed.push(job.join().expect("merge parser panicked"));
                }
            });
            for part in parsed {
                for x in part? {
                    merge_ranks.insert(x.0, x.1);
                }
            }
        }

        let eos_id = match g.meta.get("tokenizer.ggml.eos_token_id") {
            Some(MetaValue::U32(id)) => Some(*id),
            _ => None,
        };
        Self::finalize(
            tokens,
            token_to_id,
            merge_ranks,
            eos_id,
            &[],
            GPT4O_PATTERN,
            false,
            rustc_hash::FxHashSet::default(),
        )
    }

    /// Build from a Hugging Face `tokenizer.json` (and optional sibling
    /// `tokenizer_config.json` in the same directory for `eos_token`).
    ///
    /// # Errors
    /// `Io` or `Json` when reading/parsing fails, `BadFormat` when the file is
    /// not a BPE tokenizer, `BadMerge`/`MissingByteToken` when the vocabulary
    /// is inconsistent, or `Regex` when the pre-tokenizer fails to compile.
    ///
    /// # Panics
    /// If the vocabulary exceeds `u32::MAX` tokens (never in practice).
    pub fn from_hf_json(path: &Path) -> Result<Self, TokError> {
        let raw = std::fs::read(path)?;
        let parsed: HfTokenizerJson = serde_json::from_slice(&raw)?;
        if let Some(ref ty) = parsed.model.model_type {
            if ty != "BPE" {
                return Err(TokError::BadFormat("expected BPE tokenizer.json"));
            }
        }
        let split_pattern = validate_hf_pipeline(&parsed)?.unwrap_or(GPT4O_PATTERN).to_owned();
        let ignore_merges = parsed.model.ignore_merges;

        let max_vocab_id = parsed.model.vocab.values().copied().max();
        let max_added_id = parsed.added_tokens.iter().map(|t| t.id).max();
        let max_id = match (max_vocab_id, max_added_id) {
            (Some(a), Some(b)) => a.max(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return Err(TokError::BadFormat("empty tokenizer vocabulary")),
        };
        let n_tokens = usize::try_from(max_id)
            .map_err(|_| TokError::BadFormat("token id overflow"))?
            .checked_add(1)
            .ok_or(TokError::BadFormat("token id overflow"))?;
        if n_tokens > MAX_HF_VOCAB_SIZE {
            return Err(TokError::BadFormat("tokenizer vocabulary exceeds 1M limit"));
        }

        let mut tokens: Vec<Arc<str>> = vec![Arc::from(""); n_tokens];
        let mut seen_id = vec![false; n_tokens];
        let mut token_to_id = FxHashMap::default();
        token_to_id.reserve(n_tokens);

        for (s, id) in parsed.model.vocab {
            let idx = id as usize;
            if seen_id[idx] && tokens[idx].as_ref() != s.as_str() {
                return Err(TokError::BadFormat("duplicate token id in vocab"));
            }
            seen_id[idx] = true;
            let tok: Arc<str> = Arc::from(s);
            tokens[idx] = tok.clone();
            token_to_id.insert(tok, id);
        }
        let mut extra_special_ids = Vec::new();
        let mut added_only_ids = rustc_hash::FxHashSet::default();
        for added in parsed.added_tokens {
            if added.lstrip || added.rstrip || added.single_word || added.normalized {
                return Err(TokError::BadFormat(
                    "unsupported added_token flags (lstrip/rstrip/single_word/normalized)",
                ));
            }
            let idx = added.id as usize;
            if seen_id[idx] && tokens[idx].as_ref() != added.content.as_str() {
                return Err(TokError::BadFormat("duplicate token id in added_tokens"));
            }
            if !seen_id[idx] {
                added_only_ids.insert(added.id);
            }
            seen_id[idx] = true;
            if added.special {
                extra_special_ids.push(added.id);
            }
            let tok: Arc<str> = Arc::from(added.content);
            tokens[idx] = tok.clone();
            token_to_id.insert(tok, added.id);
        }

        let merges = &parsed.model.merges;
        let mut merge_ranks = FxHashMap::default();
        merge_ranks.reserve(merges.len());
        let nth = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(4);
        if nth <= 1 || merges.len() < 16_384 {
            for x in parse_hf_merge_chunk(&token_to_id, merges, 0)? {
                merge_ranks.insert(x.0, x.1);
            }
        } else {
            let chunk_len = merges.len().div_ceil(nth);
            let mut parts = Vec::with_capacity(nth);
            std::thread::scope(|scope| {
                let mut jobs = Vec::with_capacity(nth);
                for (ci, chunk) in merges.chunks(chunk_len).enumerate() {
                    let tid = &token_to_id;
                    jobs.push(scope.spawn(move || parse_hf_merge_chunk(tid, chunk, ci * chunk_len)));
                }
                for job in jobs {
                    parts.push(job.join().expect("merge parser panicked"));
                }
            });
            for part in parts {
                for x in part? {
                    merge_ranks.insert(x.0, x.1);
                }
            }
        }

        let eos_id = path
            .parent()
            .map(|dir| dir.join("tokenizer_config.json"))
            .filter(|p| p.is_file())
            .and_then(|cfg_path| std::fs::read(cfg_path).ok())
            .and_then(|bytes| serde_json::from_slice::<HfTokenizerConfig>(&bytes).ok())
            .and_then(|cfg| cfg.eos_token)
            .and_then(|spec| {
                let tok = match spec {
                    HfTokenSpec::Str(s) | HfTokenSpec::Obj { content: s } => s,
                };
                token_to_id.get(tok.as_str()).copied()
            });

        Self::finalize(
            tokens,
            token_to_id,
            merge_ranks,
            eos_id,
            &extra_special_ids,
            &split_pattern,
            ignore_merges,
            added_only_ids,
        )
    }

    /// End-of-sequence / end-of-turn token id.
    #[must_use]
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }

    /// Look up an exact vocabulary token string (including special tokens).
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Encode text while recognizing special tokens verbatim.
    #[must_use]
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 4 + 8);
        let all_angle = self
            .special_tokens
            .iter()
            .all(|(tok, _)| tok.starts_with("<|"));
        let mut rest = text;
        while !rest.is_empty() {
            let mut next_match: Option<(usize, usize, u32)> = None;
            if all_angle {
                // Fast path: scan once for `<|` instead of searching per special token.
                let mut search = 0usize;
                while let Some(rel) = rest[search..].find("<|") {
                    let pos = search + rel;
                    if let Some((tok, id)) = self
                        .special_tokens
                        .iter()
                        .find(|(tok, _)| rest[pos..].starts_with(tok.as_ref()))
                    {
                        next_match = Some((pos, tok.len(), *id));
                        break;
                    }
                    search = pos + 2;
                    if search >= rest.len() {
                        break;
                    }
                }
            } else {
                // General path: earliest match across all special tokens (longest on tie,
                // since `special_tokens` is sorted by descending byte length).
                for (tok, id) in &self.special_tokens {
                    if let Some(pos) = rest.find(tok.as_ref()) {
                        let better = match next_match {
                            None => true,
                            Some((best_pos, best_len, _)) => {
                                pos < best_pos || (pos == best_pos && tok.len() > best_len)
                            }
                        };
                        if better {
                            next_match = Some((pos, tok.len(), *id));
                        }
                    }
                }
            }
            match next_match {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        out.extend(self.encode(&rest[..pos]));
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    out.extend(self.encode(rest));
                    break;
                }
            }
        }
        out
    }

    /// Decode a single token id into raw UTF-8 bytes (for streaming decoders).
    ///
    /// # Errors
    /// `BadId` when `id` is out of range.
    pub fn decode_bytes(&self, id: u32) -> Result<Vec<u8>, TokError> {
        let tok = self.tokens.get(id as usize).ok_or(TokError::BadId(id))?;
        Ok(tok
            .chars()
            .filter_map(|c| self.decode_byte_char(c))
            .collect())
    }

    /// Vocabulary size.
    ///
    /// # Panics
    /// If the vocabulary exceeds `u32::MAX` tokens (never in practice).
    #[must_use]
    pub fn n_tokens(&self) -> u32 {
        u32::try_from(self.tokens.len()).expect("vocab < 4G")
    }

    /// Encode text to token ids (no BOS — inkling2 has none by default).
    ///
    /// # Panics
    /// If BPE produces a merged symbol missing from the vocabulary — that
    /// would mean the merges list is inconsistent with the tokens list.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        // Split(Isolated, invert=false) emits both matched spans and any
        // unmatched gaps between them so no input text is ever dropped.
        let mut out = Vec::with_capacity(text.len() / 4 + 8);
        let mut last = 0usize;
        for m in self.split_re.find_iter(text) {
            let m = m.expect("regex matches");
            if m.start() > last {
                self.bpe_word_into(text[last..m.start()].as_bytes(), &mut out);
            }
            if !m.as_str().is_empty() {
                self.bpe_word_into(m.as_str().as_bytes(), &mut out);
            }
            last = m.end();
        }
        if last < text.len() {
            self.bpe_word_into(text[last..].as_bytes(), &mut out);
        }
        out
    }

    /// Decode token ids back to text (lossy on invalid UTF-8).
    ///
    /// # Errors
    /// `BadId` when a token id is out of range.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokError> {
        let mut bytes = Vec::new();
        for &id in ids {
            let tok = self.tokens.get(id as usize).ok_or(TokError::BadId(id))?;
            bytes.extend(tok.chars().filter_map(|c| self.decode_byte_char(c)));
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// The string form of one token id (byte-level space).
    #[must_use]
    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_ref())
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

    /// BPE-merge one pre-token word directly into `out`.
    fn bpe_word_into(&self, bytes: &[u8], out: &mut Vec<u32>) {
        const STACK: usize = 64;
        if bytes.is_empty() {
            return;
        }
        if bytes.len() == 1 {
            out.push(self.byte_token[usize::from(bytes[0])]);
            return;
        }
        if self.ignore_merges {
            let mut mapped = String::with_capacity(bytes.len() * 2);
            for &b in bytes {
                mapped.push(self.byte_to_char[usize::from(b)]);
            }
            if let Some(&id) = self.token_to_id.get(mapped.as_str()) {
                if !self.added_only_ids.contains(&id) {
                    out.push(id);
                    return;
                }
            }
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn byte_map_round_trips_all_bytes() {
        let (b2c, c2b) = byte_maps();
        for b in 0usize..256 {
            let c = b2c[b];
            assert_eq!(c2b[c as usize], b as u16);
        }
    }

    #[test]
    fn malformed_short_merge_is_error_not_panic() {
        let map = FxHashMap::default();
        for bad in ["", "x", "x "] {
            let err = parse_merge_chunk(&map, &[MetaValue::Str(bad.to_owned())], 0)
                .expect_err("short merge must be rejected");
            assert!(matches!(err, TokError::BadMerge));
        }
    }

    #[test]
    fn hf_json_matches_gguf_token_for_token_when_present() {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
        let gguf_path = std::env::var("INKWELL_TEST_TOK_GGUF")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(&home).join("models/inkling/Inkling-2-Mini-UD-IQ2_XXS.gguf"));
        let json_path = std::env::var("INKWELL_TEST_TOK_JSON")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(&home).join(".cache/inkwell-test-tok/tokenizer.json"));
        if !gguf_path.is_file() || !json_path.is_file() {
            return;
        }

        let gg = GgufFile::open(&gguf_path).expect("open gguf");
        let t_gg = Tokenizer::from_gguf(&gg).expect("gguf tokenizer");
        let t_hf = Tokenizer::from_hf_json(&json_path).expect("hf tokenizer");

        assert_eq!(t_hf.n_tokens(), t_gg.n_tokens(), "vocab size mismatch");
        assert_eq!(t_hf.eos_id(), t_gg.eos_id(), "eos_id mismatch");
        for id in 0..t_gg.n_tokens() {
            assert_eq!(
                t_hf.token_str(id),
                t_gg.token_str(id),
                "token_str mismatch at id {id}"
            );
        }

        let samples = [
            "The capital of France is",
            "A farmer has 17 sheep; all but 9 die. How many sheep are left?",
            "<|message_system|><|content_text|>You are helpful.<|message_user|><|content_text|>Hi!<|message_model|><|content_thinking|><|content_text|>",
            "<|endoftext|>trailing<|content_model_end_sampling|><|not_a_special|>",
            "Olá, São Paulo! Café résumé naïve — 東京、Москва、العربية 🚀🔥👨‍👩‍👧‍👦",
            "fn main() -> Result<(), Box<dyn std::error::Error>> {\n    let xs: Vec<u32> = (0..1024).map(|x| x * x + 1).collect();\n    println!(\"{xs:?}\");\n}\n",
            "Numbers: 0, 1, 42, 3.1415926535, 0xdeadbeef, 1_000_000, -273.15, 2026-12-02T07:00:00-03:00",
            "   leading spaces\t\ttabs\r\nCRLF\n\n\nmultiple newlines   ",
            "Don't can't won't I'm you're we've they'll she'd IT'S",
            "{\"key\": [true, false, null, 123.45e-6], \"nested\": {\"a\": \"b\"}}",
        ];
        for sample in samples {
            let ids_gg = t_gg.encode_with_special(sample);
            let ids_hf = t_hf.encode_with_special(sample);
            assert_eq!(ids_hf, ids_gg, "encode_with_special mismatch on: {sample:?}");
            assert_eq!(
                t_hf.encode(sample),
                t_gg.encode(sample),
                "encode mismatch on: {sample:?}"
            );
            assert_eq!(
                t_hf.decode(&ids_hf).expect("decode hf"),
                t_gg.decode(&ids_gg).expect("decode gg"),
                "decode mismatch on: {sample:?}"
            );
        }
    }
}
