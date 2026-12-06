//! Per-layer weight map for `inkling2_loop`, resolved from a `GgufFile`'s
//! tensor table. Host-side only: gives each kernel/FFI call typed views into
//! the mmap'd checkpoint, no copies.

use inkwell_core::InklingConfig;
use inkwell_gguf::{GgufFile, TensorInfo};
use thiserror::Error;

/// Errors resolving the model's tensor table.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum ModelError {
    /// a tensor the architecture requires is absent from the file
    #[error("missing tensor {0}")]
    MissingTensor(String),
    /// malformed architecture metadata
    #[error("invalid model config: {0}")]
    Config(#[from] inkwell_core::ConfigError),
}

/// Tensor names that repeat per logical layer (`blk.N.` prefix).
/// Tensors every logical layer has (20).
const LAYER_TENSORS: &[&str] = &[
    "attn_gate.weight",
    "attn_q.weight",
    "attn_q_clip.weight",
    "attn_k.weight",
    "attn_k_conv.weight",
    "attn_v.weight",
    "attn_v_conv.weight",
    "attn_rel.weight",
    "attn_rel_bias.weight",
    "attn_rel_clip.weight",
    "attn_sink_proj.weight",
    "attn_output.weight",
    "attn_post_conv.weight",
    "ffn_norm.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_res_query.weight",
    "ffn_post_conv.weight",
    "exp_probs_b.bias",
];

/// Norm and residual-query tensors on non-conv layers (`blk.0` additionally
/// lacks `attn_res_query`; every other non-conv layer has both).
const STD_ATTN_TENSORS: &[&str] = &["attn_norm.weight", "attn_res_query.weight"];

/// Expert scale tensors, present on whatever layers the checkpoint stores
/// scaled expert weights on (layers `0..20` on the shipped 24-layer
/// checkpoint; 20-23 carry unscaled expert weights). They are optional, so
/// the resolver keys off the file's tensor table, not a layer index.
const EXPERT_SCALE_TENSORS: &[&str] = &["ffn_gate_up_exps.scale", "ffn_down_exps.scale"];

/// Conv-gated attention tensors on the conv layers
/// ([`InklingConfig::is_conv_layer`]: `l % 6 == 5` on the shipped checkpoint).
/// They carry `attn_res_query` and input norms/conv projections instead of
/// `attn_norm`.
const CONV_ATTN_TENSORS: &[&str] = &[
    "attn_res_query.weight",
    "attn_q_inp_norm.weight",
    "attn_k_inp_norm.weight",
    "attn_v_inp_norm.weight",
    "attn_k_conv_proj.weight",
    "attn_v_conv_proj.weight",
];

/// Loop-controller tensors, only on layers in `[loop_start, loop_end)` (13).
const LOOP_TENSORS: &[&str] = &[
    "loop_msg_query.weight",
    "loop_q_ctrl_down.weight",
    "loop_q_ctrl_forget.weight",
    "loop_q_ctrl_gain.weight",
    "loop_k_ctrl_down.weight",
    "loop_k_ctrl_forget.weight",
    "loop_k_ctrl_gain.weight",
    "loop_v_ctrl_down.weight",
    "loop_v_ctrl_forget.weight",
    "loop_v_ctrl_gain.weight",
    "loop_ffn_ctrl_down.weight",
    "loop_ffn_ctrl_forget.weight",
    "loop_ffn_ctrl_gain.weight",
];

/// One logical layer's tensors. Order: `LAYER_TENSORS`, then
/// `attn_res_query` when present, then `LOOP_TENSORS` when present.
#[derive(Debug)]
pub struct LayerWeights<'a> {
    /// resolved tensor views
    pub tensors: Vec<&'a TensorInfo>,
    /// short names aligned with `tensors` (`LAYER_TENSORS` + variants)
    pub names: Vec<&'static str>,
}

/// Non-layered (global) weights.
#[derive(Debug)]
pub struct GlobalWeights<'a> {
    /// `token_embd.weight` — [vocab, embd]
    pub token_embd: &'a TensorInfo,
    /// `token_embd_norm.weight`
    pub token_embd_norm: &'a TensorInfo,
    /// `output_norm.weight`
    pub output_norm: &'a TensorInfo,
    /// `output.weight` — LM head, [vocab, embd]
    pub output: &'a TensorInfo,
    /// `output_res_query.weight`
    pub output_res_query: &'a TensorInfo,
}

/// Full model: global tensors + one `LayerWeights` per logical layer.
#[derive(Debug)]
pub struct ModelWeights<'a> {
    /// static arch config
    pub cfg: InklingConfig,
    /// global tensors
    pub global: GlobalWeights<'a>,
    /// `blk.N.` tensors per logical layer (`cfg.n_layer` entries)
    pub layers: Vec<LayerWeights<'a>>,
    /// precomputed `expert_bytes()` sum, O(1) access
    expert_bytes: u64,
    /// precomputed `total_bytes()` sum, O(1) access
    total_bytes: u64,
}

/// Full GGUF name of a per-layer tensor (`blk.N.short`).
fn tensor_name(layer: u32, short: &str) -> String {
    format!("blk.{layer}.{short}")
}

impl<'a> ModelWeights<'a> {
    /// Resolve all tensors for `inkling2_loop`.
    ///
    /// # Errors
    /// `MissingTensor` if any required tensor is absent, or `Config` if architecture metadata is malformed.
    pub fn from_gguf(g: &'a GgufFile) -> Result<Self, ModelError> {
        let cfg = InklingConfig::from_gguf(g)?;
        let find = |name: &str| -> Result<&'a TensorInfo, ModelError> {
            g.tensors
                .get(name)
                .ok_or_else(|| ModelError::MissingTensor(name.to_owned()))
        };
        let global = GlobalWeights {
            token_embd: find("token_embd.weight")?,
            token_embd_norm: find("token_embd_norm.weight")?,
            output_norm: find("output_norm.weight")?,
            output: find("output.weight")?,
            output_res_query: find("output_res_query.weight")?,
        };
        let mut total_bytes = global
            .token_embd
            .nbytes
            .saturating_add(global.token_embd_norm.nbytes)
            .saturating_add(global.output_norm.nbytes)
            .saturating_add(global.output.nbytes)
            .saturating_add(global.output_res_query.nbytes);
        let mut expert_bytes = 0u64;
        let mut layers = Vec::with_capacity(cfg.n_layer as usize);
        for l in 0..cfg.n_layer {
            let mut names: Vec<&'static str> = LAYER_TENSORS.to_vec();
            // Expert scales are optional per layer: take the ones the file
            // actually carries. A hardcoded range (the shipped checkpoint's
            // `l < 20`) breaks any checkpoint with another layer count.
            for &short in EXPERT_SCALE_TENSORS {
                if g.tensors.contains_key(&tensor_name(l, short)) {
                    names.push(short);
                }
            }
            // layer classes (verified against the checkpoint):
            // - blk.0: attn_norm only
            // - conv layers (`cfg.is_conv_layer`): conv-gated, no attn_norm
            // - the rest: attn_norm + attn_res_query
            // - loop layers [loop_start, loop_end): + 13 loop_* controller
            //   tensors
            if cfg.is_conv_layer(l) {
                names.extend(CONV_ATTN_TENSORS);
            } else {
                names.extend(STD_ATTN_TENSORS.iter().take(if l == 0 { 1 } else { 2 }));
            }
            if l >= cfg.loop_start && l < cfg.loop_end {
                names.extend(LOOP_TENSORS);
            }
            let mut tensors = Vec::with_capacity(names.len());
            for &short in &names {
                tensors.push(find(&tensor_name(l, short))?);
            }
            for t in &tensors {
                total_bytes = total_bytes.saturating_add(t.nbytes);
                if t.name.contains("exps.") {
                    expert_bytes = expert_bytes.saturating_add(t.nbytes);
                }
            }
            layers.push(LayerWeights { tensors, names });
        }
        Ok(Self {
            cfg,
            global,
            layers,
            expert_bytes,
            total_bytes,
        })
    }

    /// Total weight bytes of the resolved tensors (global + all layers).
    ///
    /// Precomputed at load, so this is O(1).
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Bytes of the `MoE` expert tensors (`*_exps.*`, including their scales):
    /// the RAM-resident stream set for paging.
    ///
    /// Precomputed at load, so this is O(1).
    #[must_use]
    pub fn expert_bytes(&self) -> u64 {
        self.expert_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkwell_gguf::GgufFile;

    enum TestMeta {
        U32(u32),
        U32Arr(Vec<u32>),
        F32(f32),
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
        }
    }

    /// Architecture metadata for `cfg`, covering every key `from_gguf` reads.
    fn config_meta(cfg: &InklingConfig) -> Vec<(&'static str, TestMeta)> {
        vec![
            ("inkling2_loop.block_count", TestMeta::U32(cfg.n_layer)),
            ("inkling2_loop.loop.count", TestMeta::U32(cfg.n_loop)),
            ("inkling2_loop.loop.start", TestMeta::U32(cfg.loop_start)),
            ("inkling2_loop.loop.end", TestMeta::U32(cfg.loop_end)),
            ("inkling2_loop.loop.gate_rank", TestMeta::U32(cfg.loop_gate_rank)),
            ("inkling2_loop.embedding_length", TestMeta::U32(cfg.n_embd)),
            (
                "inkling2_loop.attention.head_count",
                TestMeta::U32Arr(vec![cfg.n_head]),
            ),
            (
                "inkling2_loop.attention.head_count_kv",
                TestMeta::U32Arr(vec![cfg.n_head_kv]),
            ),
            ("inkling2_loop.attention.key_length", TestMeta::U32(cfg.head_dim)),
            (
                "inkling2_loop.attention.relative_length",
                TestMeta::U32(cfg.n_rel),
            ),
            (
                "inkling2_loop.attention.relative_extent",
                TestMeta::U32(cfg.rel_extent),
            ),
            (
                "inkling2_loop.attention.sliding_window",
                TestMeta::U32(cfg.swa),
            ),
            ("inkling2_loop.expert_count", TestMeta::U32(cfg.n_expert)),
            (
                "inkling2_loop.expert_used_count",
                TestMeta::U32(cfg.n_expert_used),
            ),
            (
                "inkling2_loop.expert_feed_forward_length",
                TestMeta::U32(cfg.expert_ff),
            ),
            ("inkling2_loop.vocab_size", TestMeta::U32(cfg.vocab)),
            ("inkling2_loop.context_length", TestMeta::U32(cfg.ctx_train)),
            ("inkling2_loop.attention.qk_clip", TestMeta::F32(cfg.qk_clip)),
            (
                "inkling2_loop.attention.relative_clip",
                TestMeta::F32(cfg.rel_clip),
            ),
            (
                "inkling2_loop.final_logit_softcapping",
                TestMeta::F32(cfg.softcap),
            ),
            (
                "inkling2_loop.attn_res.block_size",
                TestMeta::U32(cfg.attn_res_block_size),
            ),
            (
                "inkling2_loop.activation.situ_beta",
                TestMeta::F32(cfg.situ_beta),
            ),
            (
                "inkling2_loop.activation.situ_linear_beta",
                TestMeta::F32(cfg.situ_linear_beta),
            ),
            (
                "inkling2_loop.expert_weights_scale",
                TestMeta::F32(cfg.expert_weights_scale),
            ),
            (
                "inkling2_loop.attention.log_scale_alpha",
                TestMeta::F32(cfg.log_scale_alpha),
            ),
            (
                "inkling2_loop.attention.log_scale_floor",
                TestMeta::U32(cfg.log_scale_floor),
            ),
            (
                "inkling2_loop.shortconv.l_cache",
                TestMeta::U32(cfg.sconv_l_cache),
            ),
            (
                "inkling2_loop.vocab_size_unpadded",
                TestMeta::U32(cfg.vocab_unpadded),
            ),
            (
                "inkling2_loop.attention.layer_norm_rms_epsilon",
                TestMeta::F32(cfg.rms_eps),
            ),
        ]
    }

    const GLOBALS: &[&str] = &[
        "token_embd.weight",
        "token_embd_norm.weight",
        "output_norm.weight",
        "output.weight",
        "output_res_query.weight",
    ];

    fn is_conv(cfg: &InklingConfig, l: u32) -> bool {
        cfg.attn_res_block_size != 0
            && l % cfg.attn_res_block_size == cfg.attn_res_block_size - 1
    }

    /// Independent statement of the checkpoint layout: what the *file* holds
    /// for `cfg`. Deliberately does not call `cfg.is_conv_layer`, so a
    /// hardcoded `% 6` in the resolver fails these tests.
    fn layout(cfg: &InklingConfig) -> Vec<String> {
        let mut names: Vec<String> = GLOBALS.iter().map(|s| (*s).to_owned()).collect();
        for l in 0..cfg.n_layer {
            let mut short: Vec<&str> = LAYER_TENSORS.to_vec();
            if l < 20 {
                short.extend(EXPERT_SCALE_TENSORS);
            }
            if is_conv(cfg, l) {
                short.extend(CONV_ATTN_TENSORS);
            } else {
                short.extend(STD_ATTN_TENSORS.iter().take(if l == 0 { 1 } else { 2 }));
            }
            if l >= cfg.loop_start && l < cfg.loop_end {
                short.extend(LOOP_TENSORS);
            }
            names.extend(short.into_iter().map(|s| format!("blk.{l}.{s}")));
        }
        names
    }

    /// In-memory GGUF holding `cfg`'s config metadata and one 4-byte F32
    /// tensor per name in `names`.
    fn build(cfg: &InklingConfig, names: &[String]) -> Vec<u8> {
        let meta = config_meta(cfg);
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(names.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (key, value) in &meta {
            push_meta(&mut out, key, value);
        }
        for (i, name) in names.iter().enumerate() {
            push_str(&mut out, name);
            out.extend_from_slice(&1u32.to_le_bytes()); // n_dims
            out.extend_from_slice(&1u64.to_le_bytes()); // dims[0]
            out.extend_from_slice(&0u32.to_le_bytes()); // F32
            out.extend_from_slice(&((i as u64) * 4).to_le_bytes()); // offset
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out.resize(out.len() + names.len() * 4, 0);
        out
    }

    fn cfg_with(n_layer: u32, loop_start: u32, loop_end: u32, block: u32) -> InklingConfig {
        let mut cfg = InklingConfig::rexl3();
        cfg.n_layer = n_layer;
        cfg.loop_start = loop_start;
        cfg.loop_end = loop_end;
        cfg.attn_res_block_size = block;
        cfg.n_loop = 2;
        cfg
    }

    fn resolve(cfg: &InklingConfig, names: &[String]) -> ModelWeights<'static> {
        // Leak the fixture: the test needs a `&'static GgufFile` to hand back
        // borrowed tensor views, and process teardown reclaims it anyway.
        let g: &'static GgufFile = Box::leak(Box::new(
            GgufFile::from_bytes(build(cfg, names)).expect("valid fixture"),
        ));
        ModelWeights::from_gguf(g).expect("model resolves")
    }

    fn resolved_names(mw: &ModelWeights) -> Vec<String> {
        mw.layers
            .iter()
            .flat_map(|l| l.tensors.iter())
            .map(|t| t.name.clone())
            .collect()
    }

    #[test]
    fn resolves_every_tensor_of_the_shipped_layout() {
        let cfg = InklingConfig::rexl3();
        let names = layout(&cfg);
        let mw = resolve(&cfg, &names);
        assert_eq!(mw.layers.len(), 24);
        let mut got = resolved_names(&mw);
        let mut want = names[GLOBALS.len()..].to_vec();
        got.sort();
        want.sort();
        assert_eq!(got, want, "resolved set differs from the file layout");
    }

    #[test]
    fn layer_zero_has_no_residual_query() {
        let cfg = InklingConfig::rexl3();
        let mw = resolve(&cfg, &layout(&cfg));
        assert!(mw.layers[0].names.contains(&"attn_norm.weight"));
        assert!(!mw.layers[0].names.contains(&"attn_res_query.weight"));
        assert!(mw.layers[1].names.contains(&"attn_res_query.weight"));
        assert!(!mw.layers[1].names.contains(&"attn_q_inp_norm.weight"));
    }

    #[test]
    fn conv_layers_follow_attn_res_block_size() {
        // block size 4: conv layers are 3 and 7, *not* the `% 6` layers
        let cfg = cfg_with(8, 2, 5, 4);
        let mw = resolve(&cfg, &layout(&cfg));
        let conv: Vec<u32> = (0..cfg.n_layer)
            .filter(|&l| mw.layers[l as usize].names.contains(&"attn_q_inp_norm.weight"))
            .collect();
        assert_eq!(conv, vec![3, 7]);
        assert_eq!(
            conv,
            (0..cfg.n_layer).filter(|&l| cfg.is_conv_layer(l)).collect::<Vec<_>>()
        );
        // conv layers swap attn_norm for the conv projections
        assert!(mw.layers[3].names.contains(&"attn_res_query.weight"));
        assert!(!mw.layers[3].names.contains(&"attn_norm.weight"));
        assert!(mw.layers[3].names.contains(&"attn_k_conv_proj.weight"));
        assert!(!mw.layers[4].names.contains(&"attn_k_conv_proj.weight"));
    }

    #[test]
    fn loop_tensors_only_on_loop_layers() {
        let cfg = cfg_with(8, 2, 5, 4);
        let mw = resolve(&cfg, &layout(&cfg));
        for l in 0..cfg.n_layer {
            let has = mw.layers[l as usize].names.contains(&"loop_msg_query.weight");
            assert_eq!(has, (2..5).contains(&l), "layer {l}");
        }
        // the gate rank tensor is a global, not a loop tensor
        assert!(!mw.layers[3].names.contains(&"loop.gate_rank"));
    }

    #[test]
    fn missing_global_tensor_names_the_tensor() {
        let cfg = InklingConfig::rexl3();
        let names: Vec<String> = layout(&cfg)
            .into_iter()
            .filter(|n| n != "output.weight")
            .collect();
        let g = GgufFile::from_bytes(build(&cfg, &names)).expect("valid fixture");
        let err = ModelWeights::from_gguf(&g).expect_err("missing global tensor");
        assert!(
            matches!(err, ModelError::MissingTensor(ref n) if n == "output.weight"),
            "{err:?}"
        );
    }

    #[test]
    fn missing_layer_tensor_names_the_tensor() {
        let cfg = InklingConfig::rexl3();
        let names: Vec<String> = layout(&cfg)
            .into_iter()
            .filter(|n| n != "blk.3.attn_q.weight")
            .collect();
        let g = GgufFile::from_bytes(build(&cfg, &names)).expect("valid fixture");
        let err = ModelWeights::from_gguf(&g).expect_err("missing layer tensor");
        assert!(
            matches!(err, ModelError::MissingTensor(ref n) if n == "blk.3.attn_q.weight"),
            "{err:?}"
        );
    }

    #[test]
    fn expert_and_total_bytes_match_the_layout() {
        let cfg = cfg_with(8, 2, 5, 4);
        let mut names = layout(&cfg);
        // a tensor the resolver never looks at must not count
        names.push("junk.weight".to_owned());
        let mw = resolve(&cfg, &names);
        assert_eq!(
            mw.total_bytes(),
            4 * (names.len() - 1) as u64,
            "globals + layers, minus the unreferenced tensor"
        );
        let layer_names = &names[GLOBALS.len()..names.len() - 1];
        // 2 expert weights + 2 expert scales on each of 8 layers
        let exps = layer_names.iter().filter(|n| n.contains("exps.")).count();
        assert_eq!(exps, 8 * 4);
        assert_eq!(mw.expert_bytes(), 4 * exps as u64);
        // the router bias is not an expert matrix
        assert!(layer_names.iter().any(|n| n.ends_with("exp_probs_b.bias")));
        assert!(mw.expert_bytes() < mw.total_bytes());
    }

    /// The checkpoint layout for `cfg`, with expert scales placed by `scaled`
    /// instead of the shipped `l < 20` rule.
    fn layout_with_scales(
        cfg: &InklingConfig,
        scaled: impl Fn(u32) -> bool,
    ) -> Vec<String> {
        let mut names: Vec<String> = GLOBALS.iter().map(|s| (*s).to_owned()).collect();
        for l in 0..cfg.n_layer {
            let mut short: Vec<&str> = LAYER_TENSORS.to_vec();
            if scaled(l) {
                short.extend(EXPERT_SCALE_TENSORS);
            }
            if is_conv(cfg, l) {
                short.extend(CONV_ATTN_TENSORS);
            } else {
                short.extend(STD_ATTN_TENSORS.iter().take(if l == 0 { 1 } else { 2 }));
            }
            if l >= cfg.loop_start && l < cfg.loop_end {
                short.extend(LOOP_TENSORS);
            }
            names.extend(short.into_iter().map(|s| format!("blk.{l}.{s}")));
        }
        names
    }

    #[test]
    fn expert_scales_follow_the_file_not_a_layer_index() {
        // An 8-layer model whose file carries expert scales on the even
        // layers only: the resolver must follow the tensor table, not `l < 20`.
        let cfg = cfg_with(8, 2, 5, 4);
        let names = layout_with_scales(&cfg, |l| l % 2 == 0);
        let mw = resolve(&cfg, &names);
        for l in 0..cfg.n_layer {
            let has = mw.layers[l as usize].names.contains(&"ffn_gate_up_exps.scale");
            assert_eq!(has, l % 2 == 0, "layer {l} scale presence");
            let has_down = mw.layers[l as usize].names.contains(&"ffn_down_exps.scale");
            assert_eq!(has_down, l % 2 == 0, "layer {l} down-scale presence");
        }
        let mut got = resolved_names(&mw);
        let mut want = names[GLOBALS.len()..].to_vec();
        got.sort();
        want.sort();
        assert_eq!(got, want);
        assert_eq!(mw.total_bytes(), 4 * names.len() as u64);
        assert_eq!(
            mw.expert_bytes(),
            4 * names.iter().filter(|n| n.contains("exps.")).count() as u64
        );
    }

    #[test]
    fn smaller_model_without_expert_scales_resolves_cleanly() {
        let cfg = cfg_with(6, 1, 4, 3);
        let names = layout_with_scales(&cfg, |_| false);
        let mw = resolve(&cfg, &names);
        assert_eq!(mw.layers.len(), 6);
        for layer in &mw.layers {
            assert!(!layer.names.contains(&"ffn_gate_up_exps.scale"));
            assert!(!layer.names.contains(&"ffn_down_exps.scale"));
        }
        // the unscaled expert matrices still count as expert bytes
        assert_eq!(
            mw.expert_bytes(),
            4 * names.iter().filter(|n| n.contains("exps.")).count() as u64
        );
        assert_eq!(mw.total_bytes(), 4 * names.len() as u64);
    }

    /// Set `INKWELL_TOK_GGUF` to the real checkpoint: every tensor must resolve
    /// and the byte totals must land inside the file.
    #[test]
    fn real_gguf_resolves_every_tensor() {
        let Some(path) = std::env::var_os("INKWELL_TOK_GGUF") else {
            return;
        };
        let g = GgufFile::open(&path).expect("open INKWELL_TOK_GGUF");
        let mw = ModelWeights::from_gguf(&g).expect("resolve model");
        assert_eq!(mw.layers.len(), usize::try_from(mw.cfg.n_layer).expect("fits usize"));
        assert!(mw.expert_bytes() > 0 && mw.expert_bytes() < mw.total_bytes());
        assert!(mw.total_bytes() <= u64::try_from(g.bytes().len()).expect("fits u64"));
        // layer classes on the shipped 24-layer checkpoint
        assert_eq!(mw.layers[0].tensors.len(), 23); // no attn_res_query
        assert_eq!(mw.layers[5].tensors.len(), 28); // conv
        assert_eq!(mw.layers[6].tensors.len(), 37); // conv-free loop layer
        assert_eq!(mw.layers[23].tensors.len(), 26); // conv, unscaled experts
    }
}
