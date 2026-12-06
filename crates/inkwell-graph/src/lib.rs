//! Host-side execution schedule for `inkling2_loop`, ported from
//! `src/models/inkling2.cpp` (llama.cpp). This is the op *sequence*
//! the backend executes per forward step — the tensors themselves
//! live behind the pager/FFI, the graph only names them.
//!
//! Per-layer dataflow (verified against `build_layer`):
//! 1. `DepthMix` — attention over the running block stack, queries
//!    `attn_res_query` (or `ffn_res_query`); absent on blk.0.
//! 2. `LoopControl` × 4 — only inside the loop region: mix previous
//!    pass's message into the Q/K/V and FFN inputs
//!    ``(1 - forget)·cur + gain·message`` through `ctrl_down/gain/forget`
//!    `LoRA` heads, driven by `loop_msg_query`.
//! 3. Attention inputs: SWA layers share one normed input; conv-gated
//!    layers (`InklingConfig::is_conv_layer`, every
//!    `attn_res_block_size`-th layer — `l % 6 == 5` on the shipped
//!    checkpoint) have separate `q/k/v_inp_norm`.
//! 4. `Q = clip(q·q_clip)`; `K,V = shortconv(+ dynamic taps on conv
//!    layers)`; `R = clip(rel)`; full-attention layers scale Q and R
//!    by the log-position `tau`.
//! 5. Rel-bias ``table[head, extent+1, tok] = rel_bias·R − sink``; the
//!    attention gathers it by distance — the upstream OOM bug; our
//!    plan is the indexed-bias kernel (PR #32740 path).
//! 6. ``attn_out = (attn ⊙ σ(gate)) → wo → post_conv``; residual split
//!    every `attn_res_block_size` layers pushes `inpSA` to `blocks`.
//! 7. `DepthMix(ffn_res_query) → ffn_norm → route` (SITU sigmoid +
//!    `exp_probs_b`) → expert GEMV (pager) → `ffn_post_conv` → residual.

use inkwell_core::InklingConfig;

/// Reference to a weight tensor by its GGUF short name.
#[derive(Debug, Clone, Copy)]
pub struct W(pub &'static str);

/// One scheduled operation. Inputs are implicit from the schedule's
/// dataflow position; only weights and parameters are named.
#[derive(Debug)]
pub enum Op {
    /// `token_embd` gather + `token_embd_norm`
    Embed,
    /// `rms_norm(cur) ∥ rms_norm(msg) → ctrl_down → tanh(gain),tanh(forget) → mix`
    LoopControl {
        /// which controller input: 0=q, 1=k, 2=v, 3=ffn
        ctrl: u32,
    },
    /// depth-attention mixing earlier block outputs, per query row
    DepthMix {
        /// `attn_res_query`/`ffn_res_query`/`output_res_query`
        query: W,
        /// query rows: 1 for SWA attention, 3 for conv-gated (q|k|v)
        rows: u32,
    },
    /// rms norm with weight tensor
    Norm {
        /// norm weight
        w: W,
    },
    /// weight-less rms norm over V per head (upstream `ggml_rms_norm` on V)
    VNorm,
    /// matmul / `LoRA` projection producing an activation
    Proj {
        /// weight tensor
        w: W,
        /// semantic tag for the backend kernel picker
        tag: ProjTag,
    },
    /// L2 clip to `threshold` with optional per-channel scale
    Clip {
        /// optional per-channel scale (e.g. `attn_q_clip`)
        scale: Option<W>,
        /// clamp value (`qk_clip`/`rel_clip`)
        threshold: f32,
    },
    /// causal shortconv (`l_cache` taps) + optional dynamic per-head taps
    /// + residual + `1/sqrt(n_conv*(dyn?2:1)+1)` scale
    ShortConv {
        /// conv weight (`attn_k_conv`/`attn_v_conv`/`attn_post_conv`/`ffn_post_conv`)
        w: W,
        /// dynamic tap projection (`attn_*_conv_proj`, conv layers only)
        dynamic: Option<W>,
        /// recurrent-state channel offset
        offset: u32,
    },
    /// multiply by the log-position factor (full-attn layers only)
    TauScale,
    /// `table = rel_bias·R − sink` — feeds the indexed-bias attention
    RelBiasTable,
    /// attention over the visit's arena (SWA ring or full + sinks)
    Attn {
        /// full-attention (indexed rel-bias gather) vs sliding window
        full: bool,
    },
    /// sigmoid gate multiply (`wqkv_gate`)
    GateMul {
        /// gate projection weight
        w: W,
    },
    /// push current `inpSA` to the block stack (every
    /// `attn_res_block_size` layers) — schedule marker, no math
    PushBlock,
    /// residual add `cur += prev`
    Residual,
    /// `MoE` routing: `ffn_gate_inp` scores + `exp_probs_b` + sigmoid,
    /// top-`n_expert_used` selection → pager resolve
    MoeRoute,
    /// expert GEMV `gate_up`/`down` (+scale) through the pager
    MoeExperts,
    /// produce the next pass's cross-pass message via `loop_msg_query`
    LoopMessage,
    /// `output_norm → output` head + `tanh`-softcap + unpad vocab
    Head,
}

/// Projection tags so the backend can pick fused kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjTag {
    /// Q projection
    Q,
    /// K projection
    K,
    /// V projection
    V,
    /// relative-position head
    Rel,
    /// attention sink projection
    Sink,
    /// dynamic conv tap projections
    ConvTap,
    /// attention output
    AttnOut,
    /// the other LoRA/misc projection
    Other,
}

/// One visit of the 48-visit schedule.
#[derive(Debug)]
pub struct Visit {
    /// physical layer
    pub layer: u32,
    /// loop pass (0 outside the loop region)
    pub pass: u32,
    /// ordered ops for this visit
    pub ops: Vec<Op>,
}

/// Build the per-layer op sequence.
fn layer_ops(cfg: &InklingConfig, layer: u32, pass: u32) -> Vec<Op> {
    let conv = cfg.is_conv_layer(layer);
    let in_loop = layer >= cfg.loop_start && layer < cfg.loop_end;
    // channels of one K or V tensor: `n_head_kv * head_dim`
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let mut ops = Vec::with_capacity(40);

    // 1. depth mix for attention inputs (all layers except blk.0)
    if layer > 0 {
        ops.push(Op::DepthMix {
            query: W("attn_res_query"),
            rows: if conv { 3 } else { 1 },
        });
    }

    // 2. loop control mixing the previous pass's message (q,k,v)
    if in_loop && pass > 0 {
        for ctrl in 0..3 {
            ops.push(Op::LoopControl { ctrl });
        }
    }

    // 3. input norms
    if conv {
        for w in ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"] {
            ops.push(Op::Norm { w: W(w) });
        }
    } else {
        // in-loop SWA norms apply per q/k/v input after control;
        // same op, the backend sees one weight
        ops.push(Op::Norm { w: W("attn_norm") });
    }

    // 4. projections
    ops.push(Op::Proj { w: W("attn_q"), tag: ProjTag::Q });
    ops.push(Op::Proj { w: W("attn_k"), tag: ProjTag::K });
    ops.push(Op::Proj { w: W("attn_v"), tag: ProjTag::V });
    ops.push(Op::Proj { w: W("attn_rel"), tag: ProjTag::Rel });
    ops.push(Op::Proj { w: W("attn_sink_proj"), tag: ProjTag::Sink });

    // 5. clips + conv
    ops.push(Op::Clip { scale: Some(W("attn_q_clip")), threshold: cfg.qk_clip });
    ops.push(Op::Clip { scale: None, threshold: cfg.qk_clip });
    ops.push(Op::ShortConv {
        w: W("attn_k_conv"),
        dynamic: conv.then_some(W("attn_k_conv_proj")),
        offset: 0,
    });
    ops.push(Op::ShortConv {
        w: W("attn_v_conv"),
        dynamic: conv.then_some(W("attn_v_conv_proj")),
        offset: kv_dim,
    });
    ops.push(Op::VNorm);
    ops.push(Op::Clip { scale: Some(W("attn_rel_clip")), threshold: cfg.rel_clip });
    if conv {
        ops.push(Op::TauScale);
    }

    // 6. rel-bias table + attention + gate
    ops.push(Op::RelBiasTable);
    ops.push(Op::Attn { full: conv });
    ops.push(Op::GateMul { w: W("attn_gate") });
    ops.push(Op::Proj { w: W("attn_output"), tag: ProjTag::AttnOut });
    ops.push(Op::ShortConv {
        w: W("attn_post_conv"),
        dynamic: None,
        offset: 2 * kv_dim,
    });

    // 7. residual/block-stack split
    // A zero block size disables splitting (and must not reach
    // `is_multiple_of`, which panics on 0).
    if cfg.attn_res_block_size != 0 && layer.is_multiple_of(cfg.attn_res_block_size) {
        ops.push(Op::PushBlock);
    } else {
        ops.push(Op::Residual);
    }

    // 8. MoE
    ops.push(Op::DepthMix { query: W("ffn_res_query"), rows: 1 });
    if in_loop && pass > 0 {
        ops.push(Op::LoopControl { ctrl: 3 });
    }
    ops.push(Op::Norm { w: W("ffn_norm") });
    ops.push(Op::MoeRoute);
    ops.push(Op::MoeExperts);
    ops.push(Op::ShortConv {
        w: W("ffn_post_conv"),
        dynamic: None,
        offset: 2 * kv_dim + cfg.n_embd,
    });
    ops.push(Op::Residual);

    ops
}

/// The full forward schedule: embed → 48 visits → head.
#[derive(Debug)]
pub struct Schedule {
    /// embedding + norm op
    pub embed: Op,
    /// 48 visits in execution order
    pub visits: Vec<Visit>,
    /// cross-pass message op, inserted between loop passes
    pub message: Op,
    /// output head op
    pub head: Op,
}

/// Build the decode/prefill schedule for `cfg`.
#[must_use]
pub fn build_schedule(cfg: &InklingConfig) -> Schedule {
    // `InklingConfig::visits` is the single source of truth for the order:
    // pre-loop pass 0, `n_loop` passes over the loop region, post-loop pass 0.
    let mut visits = Vec::with_capacity(cfg.n_visits() as usize);
    visits.extend(cfg.visits().map(|(layer, pass)| Visit {
        layer,
        pass,
        ops: layer_ops(cfg, layer, pass),
    }));
    Schedule {
        embed: Op::Embed,
        visits,
        message: Op::LoopMessage,
        head: Op::Head,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count_push_block(s: &Schedule) -> usize {
        s.visits
            .iter()
            .flat_map(|v| v.ops.iter())
            .filter(|op| matches!(op, Op::PushBlock))
            .count()
    }

    #[test]
    fn schedule_matches_visit_count_and_order() {
        let cfg = InklingConfig::rexl3();
        let s = build_schedule(&cfg);
        assert_eq!(s.visits.len(), cfg.n_visits() as usize);
        assert_eq!(s.visits.len(), 48);
        let layers: Vec<u32> = s.visits.iter().map(|v| v.layer).collect();
        let mut want: Vec<u32> = (0..cfg.loop_start).collect();
        for _ in 0..cfg.n_loop {
            want.extend(cfg.loop_start..cfg.loop_end);
        }
        want.extend(cfg.loop_end..cfg.n_layer);
        assert_eq!(layers, want);
        assert_eq!(s.visits[0].layer, 0);
        assert_eq!(s.visits[0].pass, 0);
        assert_eq!(s.visits.last().expect("visits").layer, cfg.n_layer - 1);
        assert!(matches!(s.embed, Op::Embed));
        assert!(matches!(s.head, Op::Head));
        assert!(matches!(s.message, Op::LoopMessage));
    }

    #[test]
    fn schedule_agrees_with_config_visits() {
        let shipped = InklingConfig::rexl3();
        let mut one_pass = InklingConfig::rexl3();
        one_pass.n_loop = 1;
        let mut small = InklingConfig::rexl3();
        small.n_layer = 5;
        small.loop_start = 1;
        small.loop_end = 3;
        small.n_loop = 2;
        for cfg in [shipped, one_pass, small] {
            let s = build_schedule(&cfg);
            let want: Vec<(u32, u32)> = cfg.visits().collect();
            let got: Vec<(u32, u32)> =
                s.visits.iter().map(|v| (v.layer, v.pass)).collect();
            assert_eq!(got, want, "schedule order differs from cfg.visits()");
            assert_eq!(s.visits.len(), cfg.n_visits() as usize);
        }
    }

    #[test]
    fn block_size_zero_does_not_panic_and_disables_split() {
        let mut cfg = InklingConfig::rexl3();
        cfg.attn_res_block_size = 0;
        let s = build_schedule(&cfg);
        assert_eq!(s.visits.len(), 48);
        assert_eq!(count_push_block(&s), 0);
        let residuals = s
            .visits
            .iter()
            .flat_map(|v| v.ops.iter())
            .filter(|op| matches!(op, Op::Residual))
            .count();
        assert!(residuals >= s.visits.len());
    }

    #[test]
    fn block_stack_split_every_block_size_layers() {
        let cfg = InklingConfig::rexl3(); // block size 6
        let s = build_schedule(&cfg);
        let mut pushed: Vec<u32> = s
            .visits
            .iter()
            .filter(|v| v.ops.iter().any(|op| matches!(op, Op::PushBlock)))
            .map(|v| v.layer)
            .collect();
        pushed.sort_unstable();
        pushed.dedup();
        assert_eq!(pushed, vec![0, 6, 12, 18]);
    }

    #[test]
    fn layer_zero_skips_attention_depth_mix() {
        let cfg = InklingConfig::rexl3();
        let s = build_schedule(&cfg);
        let l0 = &s.visits[0];
        assert!(!matches!(l0.ops.first(), Some(Op::DepthMix { .. })));
        let l1 = s.visits.iter().find(|v| v.layer == 1).expect("layer 1");
        assert!(matches!(l1.ops.first(), Some(Op::DepthMix { .. })));
    }

    #[test]
    fn loop_control_only_in_loop_layers_after_pass_zero() {
        let cfg = InklingConfig::rexl3();
        let s = build_schedule(&cfg);
        for v in &s.visits {
            let has_ctrl = v.ops.iter().any(|op| matches!(op, Op::LoopControl { .. }));
            let in_loop = v.layer >= cfg.loop_start && v.layer < cfg.loop_end;
            assert_eq!(has_ctrl, in_loop && v.pass > 0, "layer {} pass {}", v.layer, v.pass);
        }
    }

    #[test]
    fn conv_layers_use_three_input_norms_and_full_attention() {
        let cfg = InklingConfig::rexl3();
        let s = build_schedule(&cfg);
        let conv = s.visits.iter().find(|v| v.layer == 5).expect("layer 5");
        let norms = conv.ops.iter().filter(|op| matches!(op, Op::Norm { .. })).count();
        assert_eq!(norms, 4); // q/k/v input norms + ffn_norm
        assert!(conv.ops.iter().any(|op| matches!(op, Op::Attn { full: true })));
        let swa = s.visits.iter().find(|v| v.layer == 4).expect("layer 4");
        assert!(swa.ops.iter().any(|op| matches!(op, Op::Attn { full: false })));
    }

    #[test]
    fn conv_layers_follow_attn_res_block_size() {
        // With a block size that does not divide 6, the conv layers move: the
        // schedule must follow `is_conv_layer`, not `layer % 6 == 5`.
        let mut cfg = InklingConfig::rexl3();
        cfg.attn_res_block_size = 4;
        let s = build_schedule(&cfg);
        let is_conv = |ops: &[Op]| {
            ops.iter().any(|op| matches!(op, Op::Attn { full: true }))
                && ops.iter().filter(|op| matches!(op, Op::Norm { .. })).count() == 4
                && ops.iter().any(|op| matches!(op, Op::TauScale))
        };
        let conv: Vec<u32> = {
            let mut v: Vec<u32> = s
                .visits
                .iter()
                .filter(|v| is_conv(&v.ops))
                .map(|v| v.layer)
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        assert_eq!(conv, vec![3, 7, 11, 15, 19, 23]);
        for v in &s.visits {
            assert_eq!(is_conv(&v.ops), cfg.is_conv_layer(v.layer), "layer {}", v.layer);
            let rows = v.ops.iter().find_map(|op| match op {
                Op::DepthMix { rows, .. } => Some(*rows),
                _ => None,
            });
            // The attention depth-mix asks for q|k|v rows on conv layers.
            if v.layer > 0 {
                assert_eq!(
                    rows,
                    Some(if cfg.is_conv_layer(v.layer) { 3 } else { 1 }),
                    "layer {} pass {}",
                    v.layer,
                    v.pass
                );
            }
        }
        // The residual split still tracks `attn_res_block_size` (0, 4, 8, ...).
        let mut pushed: Vec<u32> = s
            .visits
            .iter()
            .filter(|v| v.ops.iter().any(|op| matches!(op, Op::PushBlock)))
            .map(|v| v.layer)
            .collect();
        pushed.sort_unstable();
        pushed.dedup();
        assert_eq!(pushed, vec![0, 4, 8, 12, 16, 20]);
        // With the block size disabled nothing is conv-gated.
        cfg.attn_res_block_size = 0;
        let s = build_schedule(&cfg);
        assert!(s.visits.iter().all(|v| !is_conv(&v.ops)));
    }
}
