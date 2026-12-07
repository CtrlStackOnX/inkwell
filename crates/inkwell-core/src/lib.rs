//! Inkwell core: model config, weight map, graph builder (host orchestration).
//! Kernels live in CUDA C++ behind FFI — this crate owns scheduling,
//! expert paging (RAM<->VRAM), KV layout, and the spec-decode loop.

use inkwell_gguf::{GgufFile, MetaValue};
use thiserror::Error;

/// Static config of an `inkling2_loop` checkpoint, read from GGUF metadata.
#[derive(Debug, Clone)]
pub struct InklingConfig {
    /// logical layers (24)
    pub n_layer: u32,
    /// loop passes for middle layers (3)
    pub n_loop: u32,
    /// 6
    pub loop_start: u32,
    /// 18 (exclusive)
    pub loop_end: u32,
    /// 64
    pub loop_gate_rank: u32,
    /// 2304
    pub n_embd: u32,
    /// 24
    pub n_head: u32,
    /// 8
    pub n_head_kv: u32,
    /// 128
    pub head_dim: u32,
    /// 16
    pub n_rel: u32,
    /// 1024
    pub rel_extent: u32,
    /// 1024
    pub swa: u32,
    /// 128
    pub n_expert: u32,
    /// 8
    pub n_expert_used: u32,
    /// 1152
    pub expert_ff: u32,
    /// 201024
    pub vocab: u32,
    /// 1048576
    pub ctx_train: u32,
    /// 22.627
    pub qk_clip: f32,
    /// 8.0
    pub rel_clip: f32,
    /// 30.0
    pub softcap: f32,
    /// layers between block-stack splits (6)
    pub attn_res_block_size: u32,
    /// SITU activation beta (4.0)
    pub situ_beta: f32,
    /// SITU linear beta (25.0)
    pub situ_linear_beta: f32,
    /// expert weight scale (8.0)
    pub expert_weights_scale: f32,
    /// log-position alpha for full-attn layers (0.1)
    pub log_scale_alpha: f32,
    /// log-position floor (8192)
    pub log_scale_floor: u32,
    /// shortconv kernel/state length (4)
    pub sconv_l_cache: u32,
    /// real vocab without padding (200058)
    pub vocab_unpadded: u32,
    /// rms norm epsilon (1e-6)
    pub rms_eps: f32,
}

/// Errors reading malformed `inkling2_loop` config metadata.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum ConfigError {
    /// a required metadata key is absent
    #[error("missing gguf key {0}")]
    MissingKey(String),
    /// a metadata key has an unexpected value type
    #[error("gguf key {0} has wrong type: expected {1}")]
    WrongType(String, &'static str),
    /// a metadata integer cannot be represented as `u32`
    #[error("gguf key {0} integer does not fit u32")]
    IntegerRange(String),
    /// a required metadata array is empty
    #[error("gguf key {0} array is empty")]
    EmptyArray(String),
    /// a required metadata array ends before the required index
    #[error("gguf key {0} array has {1} entries, need index {2}")]
    ArrayTooShort(String, usize, usize),
    /// a config field parsed fine but its value is out of range
    #[error("invalid config: {0}")]
    Invalid(String),
}

type MetaMap = std::collections::HashMap<String, MetaValue>;

fn get<'a>(m: &'a MetaMap, k: &str) -> Result<&'a MetaValue, ConfigError> {
    m.get(k).ok_or_else(|| ConfigError::MissingKey(k.to_owned()))
}

fn u32v(v: &MetaValue, k: &str) -> Result<u32, ConfigError> {
    match v {
        MetaValue::U32(x) => Ok(*x),
        MetaValue::I32(x) => u32::try_from(*x)
            .map_err(|_| ConfigError::IntegerRange(k.to_owned())),
        _ => Err(ConfigError::WrongType(k.to_owned(), "u32")),
    }
}

fn f32v(v: &MetaValue, k: &str) -> Result<f32, ConfigError> {
    match v {
        MetaValue::F32(x) => Ok(*x),
        _ => Err(ConfigError::WrongType(k.to_owned(), "f32")),
    }
}

fn meta_u32(m: &MetaMap, k: &str) -> Result<u32, ConfigError> {
    u32v(get(m, k)?, k)
}

fn meta_f32(m: &MetaMap, k: &str) -> Result<f32, ConfigError> {
    f32v(get(m, k)?, k)
}

/// Element `idx` of an integer metadata array.
///
/// Arrays are read through the GGUF reader's lazy [`inkwell_gguf::NumArr`]
/// span, so a 24-entry per-layer array costs no allocation at open time.
fn arr(file: &GgufFile, key: &str, idx: usize) -> Result<u32, ConfigError> {
    match get(&file.meta, key)? {
        MetaValue::NumArr(span) => {
            let count = file.num_arr_len(*span);
            if count == 0 {
                return Err(ConfigError::EmptyArray(key.to_owned()));
            }
            let elem = file
                .num_arr_scalar(*span, idx)
                .ok_or_else(|| ConfigError::ArrayTooShort(key.to_owned(), count, idx))?;
            u32v(&elem, key)
        }
        _ => Err(ConfigError::WrongType(key.to_owned(), "integer array")),
    }
}

/// `inkling2_loop.attention.sliding_window_pattern`, if the checkpoint has it.
const SLIDING_WINDOW_PATTERN: &str = "inkling2_loop.attention.sliding_window_pattern";

/// Passes the loop region may repeat. `n_loop` multiplies the layer count, so
/// an unbounded value makes [`InklingConfig::n_visits`] saturate and
/// `inkwell_graph::build_schedule` reserve hundreds of gigabytes.
const MAX_LOOP_PASSES: u32 = 64;

/// Layer visits per token the scheduler accepts (a 24-layer model with 3
/// passes needs 48; a 128-layer model with 8 passes needs 1080).
const MAX_VISITS: u32 = 1024;

impl InklingConfig {
    /// Read `inkling2_loop` config from GGUF metadata.
    ///
    /// Every key here is an integer, float, or integer array, so the zero-copy
    /// string spans of a big tokenizer GGUF are never touched or copied.
    ///
    /// # Errors
    /// `ConfigError` when required metadata is missing, mistyped, or malformed.
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ConfigError> {
        let m = &g.meta;
        // Keys are `&'static str` literals so the lookup table costs no
        // per-field allocation; the metadata map owns its `String` keys.
        let cfg = InklingConfig {
            n_layer: meta_u32(m, "inkling2_loop.block_count")?,
            n_loop: meta_u32(m, "inkling2_loop.loop.count")?,
            loop_start: meta_u32(m, "inkling2_loop.loop.start")?,
            loop_end: meta_u32(m, "inkling2_loop.loop.end")?,
            loop_gate_rank: meta_u32(m, "inkling2_loop.loop.gate_rank")?,
            n_embd: meta_u32(m, "inkling2_loop.embedding_length")?,
            n_head: arr(g, "inkling2_loop.attention.head_count", 0)?,
            n_head_kv: arr(g, "inkling2_loop.attention.head_count_kv", 0)?,
            head_dim: meta_u32(m, "inkling2_loop.attention.key_length")?,
            n_rel: meta_u32(m, "inkling2_loop.attention.relative_length")?,
            rel_extent: meta_u32(m, "inkling2_loop.attention.relative_extent")?,
            swa: meta_u32(m, "inkling2_loop.attention.sliding_window")?,
            n_expert: meta_u32(m, "inkling2_loop.expert_count")?,
            n_expert_used: meta_u32(m, "inkling2_loop.expert_used_count")?,
            expert_ff: meta_u32(m, "inkling2_loop.expert_feed_forward_length")?,
            vocab: meta_u32(m, "inkling2_loop.vocab_size")?,
            ctx_train: meta_u32(m, "inkling2_loop.context_length")?,
            qk_clip: meta_f32(m, "inkling2_loop.attention.qk_clip")?,
            rel_clip: meta_f32(m, "inkling2_loop.attention.relative_clip")?,
            softcap: meta_f32(m, "inkling2_loop.final_logit_softcapping")?,
            attn_res_block_size: meta_u32(m, "inkling2_loop.attn_res.block_size")?,
            situ_beta: meta_f32(m, "inkling2_loop.activation.situ_beta")?,
            situ_linear_beta: meta_f32(m, "inkling2_loop.activation.situ_linear_beta")?,
            expert_weights_scale: meta_f32(m, "inkling2_loop.expert_weights_scale")?,
            log_scale_alpha: meta_f32(m, "inkling2_loop.attention.log_scale_alpha")?,
            log_scale_floor: meta_u32(m, "inkling2_loop.attention.log_scale_floor")?,
            sconv_l_cache: meta_u32(m, "inkling2_loop.shortconv.l_cache")?,
            vocab_unpadded: meta_u32(m, "inkling2_loop.vocab_size_unpadded")?,
            rms_eps: meta_f32(m, "inkling2_loop.attention.layer_norm_rms_epsilon")?,
        };
        cfg.validate()?;
        // The per-layer sliding-window pattern must agree with the layer layout
        // `is_conv_layer` derives from `attn_res_block_size`; a mismatch means
        // the checkpoint disagrees with its own config, so refuse it instead of
        // running full attention on layers the weights were not trained for.
        if m.contains_key(SLIDING_WINDOW_PATTERN) {
            check_sliding_window_pattern(g, &cfg)?;
        }
        Ok(cfg)
    }

    /// Check that every field is inside the range the scheduler and kernels
    /// rely on.
    ///
    /// # Errors
    /// `ConfigError::Invalid` naming the first field that fails its check.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (name, v) in [
            ("n_layer", self.n_layer),
            // `n_loop == 0` silently empties the loop region in `visits`,
            // `build_schedule` and `KvPlan`, so the model would run with the
            // middle layers dropped instead of repeated.
            ("n_loop", self.n_loop),
            ("n_head", self.n_head),
            ("n_head_kv", self.n_head_kv),
            ("head_dim", self.head_dim),
            ("n_embd", self.n_embd),
            ("n_expert", self.n_expert),
            ("n_expert_used", self.n_expert_used),
            ("expert_ff", self.expert_ff),
            ("n_rel", self.n_rel),
            ("loop_gate_rank", self.loop_gate_rank),
            ("attn_res_block_size", self.attn_res_block_size),
            // Kernels divide by these or use them as a window/vocab/log bound.
            ("swa", self.swa),
            ("rel_extent", self.rel_extent),
            ("vocab", self.vocab),
            // The head writes `vocab_unpadded` logits; a zero would emit none.
            ("vocab_unpadded", self.vocab_unpadded),
            ("ctx_train", self.ctx_train),
            ("log_scale_floor", self.log_scale_floor),
            ("sconv_l_cache", self.sconv_l_cache),
        ] {
            if v == 0 {
                return Err(ConfigError::Invalid(format!("{name} must be > 0")));
            }
        }
        // `n_loop` repeats the loop region: unbounded it saturates `n_visits`
        // and sizes a multi-hundred-GB visit vector downstream.
        if self.n_loop > MAX_LOOP_PASSES {
            return Err(ConfigError::Invalid(format!(
                "n_loop {} exceeds {MAX_LOOP_PASSES} passes",
                self.n_loop
            )));
        }
        // A NaN/inf scale or clip would propagate into every kernel that
        // multiplies by it.
        for (name, v) in [
            ("qk_clip", self.qk_clip),
            ("rel_clip", self.rel_clip),
            ("softcap", self.softcap),
            ("situ_beta", self.situ_beta),
            ("situ_linear_beta", self.situ_linear_beta),
            ("expert_weights_scale", self.expert_weights_scale),
            ("log_scale_alpha", self.log_scale_alpha),
        ] {
            if !v.is_finite() {
                return Err(ConfigError::Invalid(format!(
                    "{name} must be finite, got {v}"
                )));
            }
        }
        if !(self.rms_eps.is_finite() && self.rms_eps > 0.0) {
            return Err(ConfigError::Invalid(format!(
                "rms_eps must be finite and > 0, got {}",
                self.rms_eps
            )));
        }
        self.check_attention_width()?;
        if self.vocab_unpadded > self.vocab {
            return Err(ConfigError::Invalid(format!(
                "vocab_unpadded {} > vocab {}",
                self.vocab_unpadded, self.vocab
            )));
        }
        if self.loop_start > self.loop_end {
            return Err(ConfigError::Invalid(format!(
                "loop_start {} > loop_end {}",
                self.loop_start, self.loop_end
            )));
        }
        if self.loop_end > self.n_layer {
            return Err(ConfigError::Invalid(format!(
                "loop_end {} > n_layer {}",
                self.loop_end, self.n_layer
            )));
        }
        if self.n_expert_used > self.n_expert {
            return Err(ConfigError::Invalid(format!(
                "n_expert_used {} > n_expert {}",
                self.n_expert_used, self.n_expert
            )));
        }
        // Bounded once the loop bounds are legal, so `n_visits` cannot saturate.
        let visits = self.n_visits();
        if visits > MAX_VISITS {
            return Err(ConfigError::Invalid(format!(
                "n_visits {visits} exceeds {MAX_VISITS} layer visits"
            )));
        }
        Ok(())
    }

    /// Reject attention widths that cannot be represented as `u32`.
    ///
    /// `inkwell-graph` computes `n_head_kv * head_dim` and `2 * kv_dim + n_embd`
    /// to lay the K/V/post-conv blocks out in one buffer, so both products must
    /// fit before the schedule is built.
    ///
    /// # Errors
    /// `ConfigError::Invalid` naming the field whose product overflows.
    fn check_attention_width(&self) -> Result<(), ConfigError> {
        // Attention width is `n_head * head_dim`; reject a product that cannot
        // be represented before it reaches the kernels. (No equality with
        // `n_embd`: `attn_q` is [n_embd, n_head*head_dim] — 3072 vs 2304 on
        // the shipped checkpoint.)
        if self.n_head.checked_mul(self.head_dim).is_none() {
            return Err(ConfigError::Invalid(format!(
                "n_head {} * head_dim {} overflows u32",
                self.n_head, self.head_dim
            )));
        }
        let Some(kv_dim) = self.n_head_kv.checked_mul(self.head_dim) else {
            return Err(ConfigError::Invalid(format!(
                "n_head_kv {} * head_dim {} overflows u32",
                self.n_head_kv, self.head_dim
            )));
        };
        if kv_dim
            .checked_mul(2)
            .and_then(|v| v.checked_add(self.n_embd))
            .is_none()
        {
            return Err(ConfigError::Invalid(format!(
                "2 * n_head_kv * head_dim ({kv_dim}) + n_embd {} overflows u32",
                self.n_embd
            )));
        }
        Ok(())
    }

    /// Every `(layer, pass)` of the execution schedule, in order.
    ///
    /// Pre-loop layers `0..loop_start` run once with pass `0`, the middle
    /// region `loop_start..loop_end` runs `n_loop` times (passes
    /// `1..=n_loop`), then the post-loop layers `loop_end..n_layer` run once
    /// with pass `0`. This is the single source of truth for the visit order:
    /// [`Self::n_visits`], `KvPlan` and `build_schedule` all derive from it.
    pub fn visits(&self) -> impl Iterator<Item = (u32, u32)> {
        let (start, end, loop_passes, layers) =
            (self.loop_start, self.loop_end, self.n_loop, self.n_layer);
        (0..start)
            .map(|layer| (layer, 0))
            .chain(
                (1..=loop_passes).flat_map(move |pass| {
                    (start..end).map(move |layer| (layer, pass))
                }),
            )
            .chain((end..layers).map(|layer| (layer, 0)))
    }

    /// Layer-visits per token: `0..loop_start`, then `loop_start..loop_end`
    /// repeated `n_loop` times, then `loop_end..n_layer`.
    ///
    /// Equal to `self.visits().count()` for every config `validate` accepts;
    /// saturates instead of wrapping at `u32::MAX`.
    #[must_use]
    pub fn n_visits(&self) -> u32 {
        let looped = self
            .loop_end
            .saturating_sub(self.loop_start)
            .saturating_mul(self.n_loop);
        self.loop_start
            .saturating_add(looped)
            .saturating_add(self.n_layer.saturating_sub(self.loop_end))
    }

    /// Whether `layer` is conv-gated and runs full (indexed rel-bias)
    /// attention instead of the sliding window.
    ///
    /// Every `attn_res_block_size`-th layer is the conv layer: `% 6 == 5` for
    /// the shipped checkpoint.
    #[must_use]
    pub fn is_conv_layer(&self, layer: u32) -> bool {
        self.attn_res_block_size != 0
            && layer % self.attn_res_block_size == self.attn_res_block_size - 1
    }

    /// Whether `layer` runs full attention (same layers as
    /// [`Self::is_conv_layer`]).
    #[must_use]
    pub fn is_full_attn(&self, layer: u32) -> bool {
        self.is_conv_layer(layer)
    }

    /// Build config for the REXL3 safetensors checkpoint (`config.json` parsed
    /// by the caller is unnecessary — the checkpoint fixes every field).
    #[must_use]
    pub fn rexl3() -> Self {
        InklingConfig {
            n_layer: 24, n_loop: 3, loop_start: 6, loop_end: 18, loop_gate_rank: 64,
            n_embd: 2304, n_head: 24, n_head_kv: 8, head_dim: 128, n_rel: 16,
            rel_extent: 1024, swa: 1024, n_expert: 128, n_expert_used: 8,
            expert_ff: 1152, vocab: 201_024, ctx_train: 1_048_576,
            qk_clip: 22.627_417, rel_clip: 8.0, softcap: 30.0,
            attn_res_block_size: 6, situ_beta: 4.0, situ_linear_beta: 25.0,
            expert_weights_scale: 8.0, log_scale_alpha: 0.1, log_scale_floor: 8192,
            sconv_l_cache: 4, vocab_unpadded: 200_058, rms_eps: 1e-6,
        }
    }
}

/// Verify `inkling2_loop.attention.sliding_window_pattern` against the layer
/// layout.
///
/// The array holds one `bool` per layer, `true` for a sliding-window layer and
/// `false` for a conv-gated full-attention layer — the shipped checkpoint has
/// `false` at layers `5, 11, 17, 23`, exactly the `l % 6 == 5` conv layers. A
/// length or polarity mismatch means the checkpoint and `attn_res_block_size`
/// disagree about which layers run full attention, so the whole config is
/// untrustworthy.
fn check_sliding_window_pattern(g: &GgufFile, cfg: &InklingConfig) -> Result<(), ConfigError> {
    let key = SLIDING_WINDOW_PATTERN;
    let Some(pattern) = g.meta_num_arr(key) else {
        return Err(ConfigError::WrongType(key.to_owned(), "bool array"));
    };
    let n = g.num_arr_len(pattern);
    if n != cfg.n_layer as usize {
        return Err(ConfigError::Invalid(format!(
            "{key} has {n} entries but n_layer is {}",
            cfg.n_layer
        )));
    }
    for layer in 0..cfg.n_layer {
        let Some(sliding) = g.num_arr_get_bool(pattern, layer as usize) else {
            return Err(ConfigError::WrongType(key.to_owned(), "bool array"));
        };
        let want = !cfg.is_conv_layer(layer);
        if sliding != want {
            return Err(ConfigError::Invalid(format!(
                "{key}[{layer}] is {sliding}, expected {want}: layer {layer} is {}",
                if want { "sliding-window" } else { "conv-gated full attention" }
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    enum TestMeta {
        U32(u32),
        F32(f32),
        U32Arr(Vec<u32>),
        BoolArr(Vec<bool>),
    }

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn push_meta(out: &mut Vec<u8>, key: &str, value: &TestMeta) {
        push_str(out, key);
        match value {
            TestMeta::U32(x) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            TestMeta::F32(x) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            TestMeta::U32Arr(xs) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            TestMeta::BoolArr(xs) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&7u32.to_le_bytes());
                out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for b in xs {
                    out.push(u8::from(*b));
                }
            }
        }
    }

    fn fixture(entries: &[(&str, TestMeta)]) -> GgufFile {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (key, value) in entries {
            push_meta(&mut bytes, key, value);
        }
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        GgufFile::from_bytes(bytes).expect("open config fixture")
    }

    fn valid_entries() -> Vec<(&'static str, TestMeta)> {
        let mut entries: Vec<(&'static str, TestMeta)> = [
            "inkling2_loop.block_count",
            "inkling2_loop.loop.count",
            "inkling2_loop.loop.start",
            "inkling2_loop.loop.end",
            "inkling2_loop.loop.gate_rank",
            "inkling2_loop.embedding_length",
            "inkling2_loop.attention.key_length",
            "inkling2_loop.attention.relative_length",
            "inkling2_loop.attention.relative_extent",
            "inkling2_loop.attention.sliding_window",
            "inkling2_loop.expert_count",
            "inkling2_loop.expert_used_count",
            "inkling2_loop.expert_feed_forward_length",
            "inkling2_loop.vocab_size",
            "inkling2_loop.context_length",
            "inkling2_loop.attn_res.block_size",
            "inkling2_loop.attention.log_scale_floor",
            "inkling2_loop.shortconv.l_cache",
            "inkling2_loop.vocab_size_unpadded",
        ]
        .into_iter()
        .map(|k| (k, TestMeta::U32(1)))
        .collect();
        entries.extend(
            [
                "inkling2_loop.attention.qk_clip",
                "inkling2_loop.attention.relative_clip",
                "inkling2_loop.final_logit_softcapping",
                "inkling2_loop.activation.situ_beta",
                "inkling2_loop.activation.situ_linear_beta",
                "inkling2_loop.expert_weights_scale",
                "inkling2_loop.attention.log_scale_alpha",
                "inkling2_loop.attention.layer_norm_rms_epsilon",
            ]
            .into_iter()
            .map(|k| (k, TestMeta::F32(1.0))),
        );
        entries.push((
            "inkling2_loop.attention.head_count",
            TestMeta::U32Arr(vec![1]),
        ));
        entries.push((
            "inkling2_loop.attention.head_count_kv",
            TestMeta::U32Arr(vec![1]),
        ));
        entries
    }

    fn config_error(entries: &[(&str, TestMeta)]) -> ConfigError {
        let gguf = fixture(entries);
        InklingConfig::from_gguf(&gguf).expect_err("config must be rejected")
    }

    /// Replace one entry of `valid_entries`.
    fn set_entry(entries: &mut [(&'static str, TestMeta)], key: &str, value: TestMeta) {
        for (k, v) in entries.iter_mut() {
            if *k == key {
                *v = value;
                return;
            }
        }
        panic!("fixture key {key} is missing");
    }

    /// Replace one entry of `valid_entries` and expect `ConfigError::Invalid`.
    fn invalid(key: &str, value: TestMeta) -> ConfigError {
        let mut entries = valid_entries();
        set_entry(&mut entries, key, value);
        let err = config_error(&entries);
        assert!(matches!(err, ConfigError::Invalid(_)), "got {err:?}");
        err
    }

    /// `valid_entries` reshaped into a 6-layer model with block size 6 (only
    /// layer 5 is conv-gated), plus the given sliding-window pattern.
    fn pattern_entries(pattern: Vec<bool>) -> Vec<(&'static str, TestMeta)> {
        let mut entries = valid_entries();
        set_entry(&mut entries, "inkling2_loop.block_count", TestMeta::U32(6));
        set_entry(&mut entries, "inkling2_loop.loop.start", TestMeta::U32(1));
        set_entry(&mut entries, "inkling2_loop.loop.end", TestMeta::U32(6));
        set_entry(&mut entries, "inkling2_loop.attn_res.block_size", TestMeta::U32(6));
        entries.push((
            SLIDING_WINDOW_PATTERN,
            TestMeta::BoolArr(pattern),
        ));
        entries
    }

    #[test]
    fn valid_minimal_config_metadata_is_accepted() {
        let gguf = fixture(&valid_entries());
        InklingConfig::from_gguf(&gguf).expect("valid config");
    }

    #[test]
    fn missing_config_key_is_an_error() {
        let err = config_error(&[]);
        assert!(
            matches!(err, ConfigError::MissingKey(k) if k == "inkling2_loop.block_count")
        );
    }

    #[test]
    fn wrong_config_value_type_is_an_error() {
        let mut entries = valid_entries();
        for (key, value) in &mut entries {
            if *key == "inkling2_loop.block_count" {
                *value = TestMeta::F32(1.0);
            }
        }
        let err = config_error(&entries);
        assert!(
            matches!(err, ConfigError::WrongType(k, "u32") if k == "inkling2_loop.block_count")
        );
    }

    #[test]
    fn empty_config_array_is_an_error() {
        let mut entries = valid_entries();
        for (key, value) in &mut entries {
            if *key == "inkling2_loop.attention.head_count" {
                *value = TestMeta::U32Arr(Vec::new());
            }
        }
        let err = config_error(&entries);
        assert!(
            matches!(err, ConfigError::EmptyArray(k) if k == "inkling2_loop.attention.head_count")
        );
    }

    /// Set `INKWELL_TOK_GGUF` to a real Inkling GGUF: its config must parse
    /// with the same values as the built-in REXL3 config.
    #[test]
    fn real_gguf_config_parses() {
        let Some(path) = std::env::var_os("INKWELL_TOK_GGUF") else {
            return;
        };
        let g = GgufFile::open(&path).expect("open INKWELL_TOK_GGUF");
        let cfg = InklingConfig::from_gguf(&g).expect("real config parses");
        assert_eq!(format!("{cfg:?}"), format!("{:?}", InklingConfig::rexl3()));
    }

    #[test]
    fn loop_start_after_loop_end_is_rejected() {
        let err = invalid("inkling2_loop.loop.start", TestMeta::U32(2));
        assert!(err.to_string().contains("loop_start"), "{err}");
    }

    #[test]
    fn loop_end_past_last_layer_is_rejected() {
        let err = invalid("inkling2_loop.loop.end", TestMeta::U32(2));
        assert!(err.to_string().contains("n_layer"), "{err}");
    }

    #[test]
    fn zero_attn_res_block_size_is_rejected() {
        let err = invalid("inkling2_loop.attn_res.block_size", TestMeta::U32(0));
        assert!(err.to_string().contains("attn_res_block_size"), "{err}");
    }

    #[test]
    fn zero_head_count_is_rejected() {
        let mut entries = valid_entries();
        for (k, v) in &mut entries {
            if *k == "inkling2_loop.attention.head_count" {
                *v = TestMeta::U32Arr(vec![0]);
            }
        }
        let err = config_error(&entries);
        assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
    }

    #[test]
    fn experts_used_above_expert_count_is_rejected() {
        let err = invalid("inkling2_loop.expert_used_count", TestMeta::U32(2));
        assert!(err.to_string().contains("n_expert_used"), "{err}");
    }

    #[test]
    fn non_positive_rms_eps_is_rejected() {
        for eps in [0.0f32, -1e-6] {
            let err = invalid(
                "inkling2_loop.attention.layer_norm_rms_epsilon",
                TestMeta::F32(eps),
            );
            assert!(err.to_string().contains("rms_eps"), "{err}");
        }
    }

    #[test]
    fn zero_sliding_window_is_rejected() {
        let err = invalid("inkling2_loop.attention.sliding_window", TestMeta::U32(0));
        assert!(err.to_string().contains("swa must be > 0"), "{err}");
    }

    #[test]
    fn zero_relative_extent_is_rejected() {
        let err = invalid("inkling2_loop.attention.relative_extent", TestMeta::U32(0));
        assert!(err.to_string().contains("rel_extent must be > 0"), "{err}");
    }

    #[test]
    fn zero_vocab_is_rejected() {
        let err = invalid("inkling2_loop.vocab_size", TestMeta::U32(0));
        assert!(err.to_string().contains("vocab must be > 0"), "{err}");
    }

    #[test]
    fn zero_field_checks_name_the_struct_field() {
        // the `swa`/`rel_extent`/`vocab` checks fire one at a time, and every
        // message names the struct field so a bad checkpoint is diagnosable
        let mut cfg = InklingConfig::rexl3();
        cfg.swa = 0;
        assert!(cfg.validate().unwrap_err().to_string().contains("swa"));
        cfg.swa = 1024;
        cfg.rel_extent = 0;
        assert!(cfg.validate().unwrap_err().to_string().contains("rel_extent"));
        cfg.rel_extent = 1024;
        cfg.vocab = 0;
        assert!(cfg.validate().unwrap_err().to_string().contains("vocab"));
        cfg.vocab = 201_024;
        cfg.n_head_kv = 0;
        assert!(cfg.validate().unwrap_err().to_string().contains("n_head_kv"));
        cfg.n_head_kv = 8;
        cfg.validate().expect("restored config is valid");
    }

    #[test]
    fn layer_helpers_match_checkpoint_layout() {
        let cfg = InklingConfig::rexl3();
        let conv: Vec<u32> = (0..cfg.n_layer).filter(|&l| cfg.is_conv_layer(l)).collect();
        assert_eq!(conv, vec![5, 11, 17, 23]);
        assert_eq!(conv.len(), 4);
        for l in 0..cfg.n_layer {
            assert_eq!(cfg.is_conv_layer(l), cfg.is_full_attn(l));
        }
        // a sub-layer-count layer must not report conv/full
        assert!(!cfg.is_conv_layer(cfg.n_layer + 2));
    }

    #[test]
    fn zero_block_size_helpers_do_not_panic() {
        let mut cfg = InklingConfig::rexl3();
        cfg.attn_res_block_size = 0;
        assert!(!cfg.is_conv_layer(5));
        assert!(!cfg.is_full_attn(5));
    }

    #[test]
    fn n_visits_matches_loop_schedule_and_saturates() {
        let cfg = InklingConfig::rexl3();
        assert_eq!(cfg.n_visits(), 6 + 12 * 3 + 6);
        let mut broken = cfg.clone();
        broken.loop_end = 0;
        broken.loop_start = 24;
        // negative loop span contributes nothing; the tail is 24..24 → 24
        assert_eq!(broken.n_visits(), 48);
        let mut huge = cfg.clone();
        huge.n_loop = u32::MAX;
        assert_eq!(huge.n_visits(), u32::MAX);
    }

    #[test]
    fn visits_yields_the_checkpoint_schedule_in_order() {
        let cfg = InklingConfig::rexl3();
        let visits: Vec<(u32, u32)> = cfg.visits().collect();
        assert_eq!(visits.len(), 48);
        assert_eq!(visits.len(), cfg.n_visits() as usize);
        // 0..6 once, 6..18 three times, 18..24 once
        let mut want: Vec<(u32, u32)> = (0..6).map(|l| (l, 0)).collect();
        for pass in 1..=3 {
            want.extend((6..18).map(|l| (l, pass)));
        }
        want.extend((18..24).map(|l| (l, 0)));
        assert_eq!(visits, want);
        // every loop pass covers the loop region exactly once
        for pass in 1..=cfg.n_loop {
            let layers: Vec<u32> =
                visits.iter().filter(|&&(_, p)| p == pass).map(|&(l, _)| l).collect();
            assert_eq!(layers, (cfg.loop_start..cfg.loop_end).collect::<Vec<_>>());
        }
        // pass 0 appears only on the pre/post-loop layers
        for &(layer, pass) in &visits {
            if pass == 0 {
                assert!(
                    layer < cfg.loop_start || layer >= cfg.loop_end,
                    "layer {layer} ran outside the loop region with pass 0"
                );
            }
        }
    }

    #[test]
    fn visits_count_agrees_with_n_visits() {
        let mut cases = vec![InklingConfig::rexl3()];
        // one pass, empty loop region, no loop region at all
        let mut one = InklingConfig::rexl3();
        one.n_loop = 1;
        cases.push(one);
        let mut empty = InklingConfig::rexl3();
        empty.loop_end = empty.loop_start;
        cases.push(empty);
        let mut plain = InklingConfig::rexl3();
        plain.loop_start = 0;
        plain.loop_end = 0;
        cases.push(plain);
        // a short model: fewer layers than the loop region
        let mut small = InklingConfig::rexl3();
        small.n_layer = 4;
        small.loop_start = 1;
        small.loop_end = 3;
        small.n_loop = 2;
        cases.push(small);
        // out-of-range loop bounds still agree (empty ranges both sides)
        let mut broken = InklingConfig::rexl3();
        broken.loop_start = 24;
        broken.loop_end = 0;
        cases.push(broken);
        for cfg in cases {
            assert_eq!(
                cfg.visits().count(),
                cfg.n_visits() as usize,
                "visits/n_visits disagree for {cfg:?}"
            );
        }
    }

    #[test]
    fn zero_loop_passes_is_rejected() {
        let err = invalid("inkling2_loop.loop.count", TestMeta::U32(0));
        assert!(err.to_string().contains("n_loop"), "{err}");
        let mut cfg = InklingConfig::rexl3();
        cfg.n_loop = 0;
        assert!(cfg.validate().unwrap_err().to_string().contains("n_loop"));
    }

    #[test]
    fn zero_counts_that_shape_the_model_are_rejected() {
        for (key, field) in [
            ("inkling2_loop.expert_count", "n_expert"),
            ("inkling2_loop.expert_feed_forward_length", "expert_ff"),
            ("inkling2_loop.attention.relative_length", "n_rel"),
            ("inkling2_loop.loop.gate_rank", "loop_gate_rank"),
            ("inkling2_loop.shortconv.l_cache", "sconv_l_cache"),
            ("inkling2_loop.context_length", "ctx_train"),
            ("inkling2_loop.attention.log_scale_floor", "log_scale_floor"),
        ] {
            let err = invalid(key, TestMeta::U32(0));
            assert!(err.to_string().contains(field), "{key}: {err}");
        }
    }

    #[test]
    fn non_finite_scalars_are_rejected() {
        for key in [
            "inkling2_loop.attention.qk_clip",
            "inkling2_loop.attention.relative_clip",
            "inkling2_loop.final_logit_softcapping",
            "inkling2_loop.activation.situ_beta",
            "inkling2_loop.activation.situ_linear_beta",
            "inkling2_loop.expert_weights_scale",
            "inkling2_loop.attention.log_scale_alpha",
        ] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let err = invalid(key, TestMeta::F32(bad));
                assert!(err.to_string().contains("must be finite"), "{key}: {err}");
            }
        }
    }

    #[test]
    fn attention_width_overflow_is_rejected() {
        let mut cfg = InklingConfig::rexl3();
        cfg.n_head = u32::MAX;
        cfg.head_dim = 128;
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("n_head"), "{err}");
        assert!(err.contains("overflows"), "{err}");
    }

    #[test]
    fn unpadded_vocab_above_vocab_is_rejected() {
        let err = invalid("inkling2_loop.vocab_size_unpadded", TestMeta::U32(2));
        assert!(err.to_string().contains("vocab_unpadded"), "{err}");
        let mut cfg = InklingConfig::rexl3();
        cfg.vocab_unpadded = cfg.vocab + 1;
        assert!(cfg.validate().unwrap_err().to_string().contains("vocab_unpadded"));
        // padding the vocab (unpadded < vocab) stays legal
        cfg.vocab_unpadded = cfg.vocab - 1;
        cfg.validate().expect("padded vocab is valid");
    }

    #[test]
    fn huge_loop_count_is_rejected() {
        let err = invalid("inkling2_loop.loop.count", TestMeta::U32(4_000_000_000));
        assert!(err.to_string().contains("n_loop"), "{err}");
        let mut cfg = InklingConfig::rexl3();
        cfg.n_loop = MAX_LOOP_PASSES + 1;
        assert!(cfg.validate().unwrap_err().to_string().contains("n_loop"));
        // the cap itself is still legal (6 + 12 * 64 + 6 = 780 visits)
        cfg.n_loop = MAX_LOOP_PASSES;
        assert_eq!(cfg.n_visits(), 780);
        cfg.validate().expect("the pass cap is allowed");
    }

    #[test]
    fn visit_count_is_bounded() {
        // A forged header with a million layers would reserve a million visits.
        let mut entries = valid_entries();
        set_entry(&mut entries, "inkling2_loop.block_count", TestMeta::U32(1_000_000));
        let err = config_error(&entries);
        assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
        assert!(err.to_string().contains("n_visits"), "{err}");

        let mut cfg = InklingConfig::rexl3();
        cfg.n_layer = 300;
        cfg.loop_end = 300;
        cfg.n_loop = 4;
        assert!(cfg.n_visits() > MAX_VISITS);
        assert!(cfg.validate().unwrap_err().to_string().contains("n_visits"));
        // under the bound the same shape validates
        cfg.n_loop = 3;
        assert_eq!(cfg.n_visits(), 6 + 294 * 3);
        cfg.validate().expect("888 visits is allowed");
    }

    #[test]
    fn kv_width_overflow_is_rejected() {
        let mut cfg = InklingConfig::rexl3();
        // n_head_kv * head_dim overflows u32
        cfg.n_head_kv = u32::MAX / 64;
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("n_head_kv"), "{err}");
        assert!(err.contains("overflows"), "{err}");
        // kv_dim fits u32 but 2 * kv_dim + n_embd does not (2.56e9 * 2)
        cfg.n_head_kv = 20_000_000;
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("n_head_kv"), "{err}");
        assert!(err.contains("overflows"), "{err}");
        // a legal width still passes
        cfg.n_head_kv = 8;
        cfg.validate().expect("restored config is valid");
    }

    #[test]
    fn zero_expert_used_and_unpadded_vocab_are_rejected() {
        let err = invalid("inkling2_loop.expert_used_count", TestMeta::U32(0));
        assert!(err.to_string().contains("n_expert_used"), "{err}");
        let err = invalid("inkling2_loop.vocab_size_unpadded", TestMeta::U32(0));
        assert!(err.to_string().contains("vocab_unpadded"), "{err}");
    }

    #[test]
    fn sliding_window_pattern_must_match_the_layer_layout() {
        // 6 layers, block size 6: only layer 5 is conv-gated, so only index 5
        // disables the sliding window.
        let good = vec![true, true, true, true, true, false];
        let cfg = InklingConfig::from_gguf(&fixture(&pattern_entries(good.clone())))
            .expect("matching pattern is accepted");
        assert_eq!(cfg.n_layer, 6);
        let conv: Vec<u32> = (0..cfg.n_layer).filter(|&l| cfg.is_conv_layer(l)).collect();
        assert_eq!(conv, vec![5]);

        // wrong polarity on the conv layer
        let mut flipped = good.clone();
        flipped[5] = true;
        let err = config_error(&pattern_entries(flipped));
        assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
        assert!(err.to_string().contains("sliding_window_pattern[5]"), "{err}");

        // wrong polarity on a sliding-window layer
        let mut flipped = good.clone();
        flipped[0] = false;
        let err = config_error(&pattern_entries(flipped));
        assert!(err.to_string().contains("sliding_window_pattern[0]"), "{err}");

        // length mismatch, short and long
        for pattern in [vec![true; 5], vec![true; 7]] {
            let err = config_error(&pattern_entries(pattern));
            assert!(err.to_string().contains("entries but n_layer is 6"), "{err}");
        }

        // an integer array is not a bool pattern
        let mut entries = pattern_entries(good);
        set_entry(
            &mut entries,
            SLIDING_WINDOW_PATTERN,
            TestMeta::U32Arr(vec![1, 1, 1, 1, 1, 0]),
        );
        let err = config_error(&entries);
        assert!(
            matches!(err, ConfigError::WrongType(ref k, _) if k == SLIDING_WINDOW_PATTERN),
            "{err:?}"
        );
    }

    #[test]
    fn shipped_config_validates() {
        InklingConfig::rexl3().validate().expect("rexl3 config is valid");
    }
}
