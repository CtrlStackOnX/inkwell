//! KV cache layout for the Inkling-2 architecture.
//!
//! The model has 24 physical layers producing 48 attention visits
//! (layers 0-5 pre-loop, 6-17 × `n_loop` passes, 18-23 post-loop).
//! Four layers (every 6th: 5, 11, 17, 23) are full-attention with a
//! `relative_extent`-sized bias table; the rest are sliding-window
//! (1024) — verified against `attention.sliding_window_pattern` in the
//! checkpoint. Which layers those are comes from
//! `InklingConfig::is_conv_layer`, so a config with another
//! `attn_res_block_size` gets its own pattern.
//!
//! Keys are clamped to `qk_clip` and values RMS-normed, so E4M3 never
//! saturates: the full-attention KV can be stored scale-free in FP8
//! (the trick the ingine engine uses for its 512 MiB/visit full KV).

use inkwell_core::InklingConfig;

/// Element type of a KV arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvType {
    /// scale-free E4M3 — legal because of `qk_clip`/`rel_clip` bounds
    F8E4m3,
    /// brain float 16
    Bf16,
    /// IEEE fp32 (reference/debug)
    F32,
}

impl KvType {
    /// Bytes per stored element.
    #[must_use]
    pub const fn elem_size(self) -> usize {
        match self {
            Self::F8E4m3 => 1,
            Self::Bf16 => 2, // bf16 stored as u16
            Self::F32 => 4,
        }
    }
}

/// Kind of KV arena a visit writes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaKind {
    /// Sliding-window ring of `window` slots (pos % window).
    Sliding {
        /// ring capacity in tokens
        window: usize,
    },
    /// Position-indexed full-attention cache.
    Full {
        /// allocated capacity in tokens
        capacity: usize,
    },
}

/// One physical KV arena (possibly shared by several loop passes).
#[derive(Debug)]
pub struct Arena {
    /// arena id == index into `KvPlan::arenas`
    pub id: usize,
    /// layout
    pub kind: ArenaKind,
    /// element type
    pub ty: KvType,
    /// bytes per token (K+V over all kv heads)
    pub bytes_per_token: usize,
    /// total arena bytes
    pub bytes: usize,
}

impl Arena {
    /// Ring/capacity slot for a given absolute position.
    ///
    /// Sliding arenas wrap modulo the window (0 when the window is empty);
    /// full arenas clamp to the last allocated position so a position past
    /// the context budget cannot index out of bounds.
    #[must_use]
    pub fn slot_for(&self, pos: usize) -> usize {
        match self.kind {
            ArenaKind::Sliding { window } => {
                if window == 0 { 0 } else { pos % window }
            }
            ArenaKind::Full { capacity } => {
                if capacity == 0 { 0 } else { pos.min(capacity - 1) }
            }
        }
    }
}

/// One of the 48 attention visits mapped to its arena.
#[derive(Debug, Clone, Copy)]
pub struct Visit {
    /// visit index in execution order (0..48)
    pub index: usize,
    /// physical layer this visit belongs to
    pub layer: u32,
    /// loop pass (0 for non-loop layers)
    pub pass: u32,
    /// arena this visit reads/writes
    pub arena: usize,
    /// whether this visit is full-attention
    pub full: bool,
}

/// Whether loop passes share a KV arena per layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Share {
    /// one arena per (layer, pass) — upstream behaviour
    PerPass,
    /// one arena per loop layer, passes share
    LoopShared,
}

/// Complete KV layout for a model + context budget.
#[derive(Debug)]
pub struct KvPlan {
    /// physical arenas (deduplicated when `share_loop`)
    pub arenas: Vec<Arena>,
    /// all 48 visits in execution order
    pub visits: Vec<Visit>,
    /// whether loop passes share one arena per layer
    pub share: Share,
    /// sliding window from config
    pub swa_window: usize,
}

impl KvPlan {
    /// Build the layout for `max_ctx` tokens.
    ///
    /// `share_loop`: when true, the `n_loop` passes of each loop layer
    /// write to the same arena (upstream `loop_share_cache` PR); when
    /// false each pass gets its own arena like upstream llama.cpp.
    #[must_use]
    pub fn new(cfg: &InklingConfig, max_ctx: usize, ty: KvType, share: Share) -> Self {
        let n_kv = cfg.n_head_kv as usize;
        let head_dim = cfg.head_dim as usize;
        let bytes_per_token = 2 * n_kv * head_dim * ty.elem_size();
        let swa_window = cfg.swa as usize;

        let mut arenas = Vec::new();
        // arena id per (layer, pass-or-shared)
        let mut map: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::new();
        let mut arena_for = |layer: u32, pass: u32, full: bool| -> usize {
            let key = (layer, if share == Share::LoopShared { 0 } else { pass });
            *map.entry(key).or_insert_with(|| {
                let kind = if full {
                    ArenaKind::Full { capacity: max_ctx }
                } else {
                    ArenaKind::Sliding { window: swa_window }
                };
                let cap = match kind {
                    ArenaKind::Sliding { window } => window,
                    ArenaKind::Full { capacity } => capacity,
                };
                let id = arenas.len();
                arenas.push(Arena { id, kind, ty, bytes_per_token, bytes: cap * bytes_per_token });
                id
            })
        };

        let mut visits = Vec::with_capacity(cfg.n_visits() as usize);
        for pass in 0..=cfg.n_loop {
            // loop passes 1..=n_loop cover layers loop_start..loop_end
            let (a, b) = if pass == 0 {
                (0, cfg.loop_start)
            } else {
                (cfg.loop_start, cfg.loop_end)
            };
            for layer in a..b {
                let full = cfg.is_conv_layer(layer);
                let arena = arena_for(layer, pass, full);
                visits.push(Visit { index: visits.len(), layer, pass, arena, full });
            }
        }
        // post-loop layers loop_end..n_layer with pass 0
        for layer in cfg.loop_end..cfg.n_layer {
            let full = cfg.is_conv_layer(layer);
            let arena = arena_for(layer, 0, full);
            visits.push(Visit { index: visits.len(), layer, pass: 0, arena, full });
        }

        Self { arenas, visits, share, swa_window }
    }

    /// Total KV bytes across all arenas.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.arenas.iter().map(|a| a.bytes).sum()
    }

    /// Bytes held by full-attention arenas (the part that grows with ctx).
    #[must_use]
    pub fn full_bytes(&self) -> usize {
        self.arenas
            .iter()
            .filter(|a| matches!(a.kind, ArenaKind::Full { .. }))
            .map(|a| a.bytes)
            .sum()
    }

    /// Bytes held by sliding rings (context-independent).
    #[must_use]
    pub fn swa_bytes(&self) -> usize {
        self.total_bytes() - self.full_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arena(kind: ArenaKind) -> Arena {
        Arena { id: 0, kind, ty: KvType::F8E4m3, bytes_per_token: 16, bytes: 0 }
    }

    #[test]
    fn f32_is_four_bytes_and_twice_bf16() {
        assert_eq!(KvType::F8E4m3.elem_size(), 1);
        assert_eq!(KvType::Bf16.elem_size(), 2);
        assert_eq!(KvType::F32.elem_size(), 4);
        assert_eq!(KvType::F32.elem_size(), 2 * KvType::Bf16.elem_size());
    }

    #[test]
    fn custom_swa_propagates_to_arenas_and_plan() {
        let mut cfg = InklingConfig::rexl3();
        cfg.swa = 256;
        let plan = KvPlan::new(&cfg, 8192, KvType::F8E4m3, Share::LoopShared);
        assert_eq!(plan.swa_window, 256);
        let sliding: Vec<&Arena> = plan
            .arenas
            .iter()
            .filter(|a| matches!(a.kind, ArenaKind::Sliding { .. }))
            .collect();
        assert!(!sliding.is_empty());
        for a in &sliding {
            assert_eq!(a.kind, ArenaKind::Sliding { window: 256 });
        }
        let bpt = 2 * cfg.n_head_kv as usize * cfg.head_dim as usize * KvType::F8E4m3.elem_size();
        assert_eq!(plan.swa_bytes(), sliding.len() * 256 * bpt);
        let full = plan.arenas.iter().filter(|a| matches!(a.kind, ArenaKind::Full { .. })).count();
        assert_eq!(plan.full_bytes(), full * 8192 * bpt);
        assert_eq!(plan.total_bytes(), plan.swa_bytes() + plan.full_bytes());
    }

    #[test]
    fn share_per_pass_allocates_one_arena_per_visit_pair() {
        let cfg = InklingConfig::rexl3();
        let per_pass = KvPlan::new(&cfg, 4096, KvType::Bf16, Share::PerPass);
        let shared = KvPlan::new(&cfg, 4096, KvType::Bf16, Share::LoopShared);
        assert_eq!(per_pass.visits.len(), 48);
        assert_eq!(shared.visits.len(), 48);
        assert_eq!(per_pass.arenas.len(), 48);
        assert_eq!(shared.arenas.len(), cfg.n_layer as usize);
        assert_eq!(per_pass.share, Share::PerPass);
        assert_eq!(shared.share, Share::LoopShared);
        assert!(shared.total_bytes() < per_pass.total_bytes());
    }

    #[test]
    fn slot_for_wraps_sliding_window() {
        let a = arena(ArenaKind::Sliding { window: 4 });
        assert_eq!(a.slot_for(0), 0);
        assert_eq!(a.slot_for(3), 3);
        assert_eq!(a.slot_for(4), 0);
        assert_eq!(a.slot_for(9), 1);
        assert_eq!(a.slot_for(usize::MAX), usize::MAX % 4);
    }

    #[test]
    fn slot_for_clamps_full_cache() {
        let a = arena(ArenaKind::Full { capacity: 8 });
        assert_eq!(a.slot_for(0), 0);
        assert_eq!(a.slot_for(7), 7);
        assert_eq!(a.slot_for(8), 7);
        assert_eq!(a.slot_for(usize::MAX), 7);
    }

    #[test]
    fn slot_for_handles_zero_capacity() {
        assert_eq!(arena(ArenaKind::Full { capacity: 0 }).slot_for(5), 0);
        assert_eq!(arena(ArenaKind::Sliding { window: 0 }).slot_for(5), 0);
        assert_eq!(arena(ArenaKind::Full { capacity: 0 }).slot_for(usize::MAX), 0);
    }

    #[test]
    fn full_attention_layers_follow_attn_res_block_size() {
        // A non-6 block size moves the conv (full-attention) layers: they are
        // every `attn_res_block_size`-th layer, not every sixth.
        let mut cfg = InklingConfig::rexl3();
        cfg.attn_res_block_size = 4;
        let plan = KvPlan::new(&cfg, 2048, KvType::F8E4m3, Share::LoopShared);
        let mut full: Vec<u32> = plan.visits.iter().filter(|v| v.full).map(|v| v.layer).collect();
        full.sort_unstable();
        full.dedup();
        assert_eq!(full, vec![3, 7, 11, 15, 19, 23]);
        for v in &plan.visits {
            assert_eq!(v.full, cfg.is_conv_layer(v.layer), "layer {}", v.layer);
            assert_eq!(
                plan.arenas[v.arena].kind,
                if v.full {
                    ArenaKind::Full { capacity: 2048 }
                } else {
                    ArenaKind::Sliding { window: cfg.swa as usize }
                }
            );
        }
        // Six conv layers over 24 layers, one arena each when shared.
        assert_eq!(
            plan.arenas
                .iter()
                .filter(|a| matches!(a.kind, ArenaKind::Full { .. }))
                .count(),
            6
        );
        // A zero block size names no conv layer at all.
        cfg.attn_res_block_size = 0;
        let plan = KvPlan::new(&cfg, 2048, KvType::F8E4m3, Share::LoopShared);
        assert!(plan.visits.iter().all(|v| !v.full));
        assert!(!plan.arenas.iter().any(|a| matches!(a.kind, ArenaKind::Full { .. })));
    }

    #[test]
    fn visits_reference_valid_arenas() {
        let cfg = InklingConfig::rexl3();
        let plan = KvPlan::new(&cfg, 512, KvType::F8E4m3, Share::LoopShared);
        for v in &plan.visits {
            assert!(v.arena < plan.arenas.len());
            assert_eq!(plan.arenas[v.arena].kind,
                if v.full { ArenaKind::Full { capacity: 512 } } else { ArenaKind::Sliding { window: 1024 } });
        }
        assert_eq!(plan.visits.iter().filter(|v| v.full).count(), 8);
        assert_eq!(
            plan.arenas.iter().filter(|a| matches!(a.kind, ArenaKind::Full { .. })).count(),
            4
        );
    }
}
