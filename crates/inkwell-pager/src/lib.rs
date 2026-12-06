//! Expert pager: the RAM→VRAM cache for `MoE` expert weights.
//!
//! Port of `llama-moe-cache.cpp` (the dp4a/strata stack): a
//! frequency-class LRU over expert slots. The GPU holds `n_slots`
//! expert-sized banks; `slot_map[layer * n_expert + expert]` gives the
//! bank or `NONE`. Hits are counted in usage classes
//! `class = floor(log2(uses))`, and evictions always take the LRU of
//! the lowest populated class — frequently reused experts survive.
//!
//! Two fill paths, like upstream:
//! - demand fills: experts selected for the current token, batched so
//!   consecutive experts land in consecutive slots (one H2D upload);
//! - speculative prefetch (STRATA-style): during the draft stage, the
//!   `PCIe` link is idle, so the pager fills the *predicted* experts of
//!   upcoming layers (`prev_sel` of the previous token) into free/cold
//!   slots, bounded by a byte budget.

/// Slot value meaning "not cached".
pub const NONE: u32 = u32::MAX;

/// Per-layer expert byte geometry.
#[derive(Debug, Clone)]
pub struct ExpertLayout {
    /// bytes of one expert on a given layer (`gate_up` + `down` + scales) / `n_expert`
    pub bytes_per_expert: Vec<usize>,
    /// experts per layer
    pub n_expert: usize,
    /// experts used per token per layer
    pub n_expert_used: usize,
}

impl ExpertLayout {
    /// Maximum expert size over all layers — the bank/slot size.
    #[must_use]
    pub fn slot_bytes(&self) -> usize {
        self.bytes_per_expert.iter().copied().max().unwrap_or(0)
    }
}

/// One slot's bookkeeping in the class-LRU.
///
/// `layer`/`expert` are stored decoded rather than as a packed
/// `key = layer * n_expert + expert`, so the hot paths never pay for a
/// `u32` division to recover the layer.
#[derive(Debug, Clone, Copy)]
struct Slot {
    layer: u32, // NONE if free
    expert: u32,
    lru_prev: u32, // intrusive linked list within its class
    lru_next: u32,
    free_next: u32, // intrusive singly-linked free list
    uses: u32,      // demand hits — drives the class
}

const N_CLASS: usize = 8;

/// Frequency-class LRU over expert slots.
///
/// Slot/key indices are `u32` — bounded by VRAM bank count and
/// `n_layers * n_expert`, both far under `u32::MAX`.
#[derive(Debug)]
pub struct Pager {
    slots: Vec<Slot>,
    /// per-class head (LRU end) — index into slots, NONE if empty
    head: [u32; N_CLASS],
    /// per-class tail (MRU end)
    tail: [u32; N_CLASS],
    /// head of the singly-linked free list (slot indices), NONE if full
    free_head: u32,
    /// flattened `slot_map[layer * n_expert + expert]` -> slot or NONE,
    /// one contiguous allocation so a lookup is a single indexed load
    slot_map: Vec<u32>,
    layout: ExpertLayout,
    /// `n_expert` cached as `u32` (hot-path index math)
    n_expert: u32,
    /// fill plan for the current batch: (layer, expert, slot)
    fills: Vec<(u32, u32, u32)>,
    /// `pending_fill[slot]` -> index into `fills`, NONE if the slot has no
    /// pending fill. Guarantees at most one fill entry per slot.
    pending_fill: Vec<u32>,
    /// stats
    pub hits: u64,
    /// demand misses
    pub misses: u64,
    /// bytes moved by speculative prefetches
    pub prefetch_bytes: u64,
}

fn class_of(uses: u32) -> usize {
    uses.checked_ilog2().map_or(0, |v| usize::try_from(v).unwrap_or(0)).min(N_CLASS - 1)
}

#[expect(clippy::cast_possible_truncation, reason = "slot/key indices bounded well below u32::MAX")]
impl Pager {
    /// `cache_bytes` of VRAM for banks; `n_layers` covered.
    ///
    /// # Panics
    /// If `cache_bytes` cannot hold one expert slot, or
    /// `bytes_per_expert` does not cover every layer.
    #[must_use]
    pub fn new(layout: ExpertLayout, n_layers: usize, cache_bytes: usize) -> Self {
        let slot_bytes = layout.slot_bytes().max(1);
        let n_slots = cache_bytes / slot_bytes;
        assert!(
            n_slots >= 1,
            "pager needs >= 1 slot: cache_bytes {cache_bytes} < slot_bytes {slot_bytes}"
        );
        assert_eq!(
            layout.bytes_per_expert.len(),
            n_layers,
            "bytes_per_expert must cover every layer"
        );
        let slot_map = vec![NONE; n_layers * layout.n_expert];
        let mut slots = vec![
            Slot { layer: NONE, expert: NONE, lru_prev: NONE, lru_next: NONE, free_next: NONE, uses: 0 };
            n_slots
        ];
        // free list: 0 -> 1 -> ... -> n_slots-1 -> NONE
        for (i, s) in slots.iter_mut().enumerate() {
            s.free_next = if i + 1 < n_slots { (i + 1) as u32 } else { NONE };
        }
        Self {
            slots,
            head: [NONE; N_CLASS],
            tail: [NONE; N_CLASS],
            free_head: 0,
            slot_map,
            n_expert: layout.n_expert as u32,
            layout,
            fills: Vec::new(),
            pending_fill: vec![NONE; n_slots],
            hits: 0,
            misses: 0,
            prefetch_bytes: 0,
        }
    }

    /// Number of VRAM banks.
    #[must_use]
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Pop the head of the free list — O(1).
    fn pop_free(&mut self) -> Option<u32> {
        let s = self.free_head;
        if s == NONE {
            return None;
        }
        self.free_head = self.slots[s as usize].free_next;
        self.slots[s as usize].free_next = NONE;
        Some(s)
    }

    /// Detach `s` from the LRU list of class `c`.
    fn unlink(&mut self, s: u32, c: usize) {
        let (p, n) = (self.slots[s as usize].lru_prev, self.slots[s as usize].lru_next);
        if p == NONE { self.head[c] = n; } else { self.slots[p as usize].lru_next = n; }
        if n == NONE { self.tail[c] = p; } else { self.slots[n as usize].lru_prev = p; }
        self.slots[s as usize].lru_prev = NONE;
        self.slots[s as usize].lru_next = NONE;
    }

    /// Append `s` at the MRU tail of class `c`.
    fn link_mru(&mut self, s: u32, c: usize) {
        self.slots[s as usize].lru_prev = self.tail[c];
        self.slots[s as usize].lru_next = NONE;
        if self.tail[c] == NONE { self.head[c] = s; } else { self.slots[self.tail[c] as usize].lru_next = s; }
        self.tail[c] = s;
    }

    /// Record a demand hit on `s`: bump `uses`, then make the slot the
    /// MRU tail of its (possibly promoted) class.
    ///
    /// The steady state in a decode loop is a hit on a slot that is already
    /// the MRU tail of the class it stays in. Then the list is already in
    /// the right shape and the pointer surgery is skipped entirely.
    fn touch(&mut self, s: u32) {
        let old_c = class_of(self.slots[s as usize].uses);
        let uses = self.slots[s as usize].uses.saturating_add(1);
        let new_c = class_of(uses);
        self.slots[s as usize].uses = uses;
        // `lru_next == NONE` means the slot already is its class tail.
        if new_c == old_c && self.slots[s as usize].lru_next == NONE {
            return;
        }
        self.unlink(s, old_c);
        self.link_mru(s, new_c);
    }

    /// Victim: a free slot (O(1)) or the LRU slot of the lowest populated
    /// class (O(1) for the lowest class). `protected` (a layer id) is
    /// never evicted; the walk below only runs when the class head sits
    /// on that layer, which cannot happen while `n_expert_used < slots`.
    fn victim(&mut self, protected: u32) -> Option<u32> {
        if let Some(s) = self.pop_free() {
            return Some(s);
        }
        for c in 0..N_CLASS {
            let mut s = self.head[c];
            while s != NONE {
                if self.slots[s as usize].layer != protected {
                    return Some(s);
                }
                s = self.slots[s as usize].lru_next;
            }
        }
        None
    }

    /// Cold victim for prefetch: a free slot or the LRU slot of class 0.
    /// `None` once every slot is warm (or protected), so callers can
    /// stop instead of rescanning for each remaining expert.
    fn cold_victim(&mut self, protected: u32) -> Option<u32> {
        if let Some(s) = self.pop_free() {
            return Some(s);
        }
        let mut s = self.head[0];
        while s != NONE {
            if self.slots[s as usize].layer != protected {
                return Some(s);
            }
            s = self.slots[s as usize].lru_next;
        }
        None
    }

    /// Point `slot` at `(layer, expert)` and update the fill plan.
    ///
    /// A slot that already carries a pending fill keeps exactly one entry
    /// in `fills`: it is rewritten in place, so `take_fills` can never hand
    /// the caller weights for an expert that has already been evicted from
    /// that slot.
    fn evict_into(&mut self, slot: u32, layer: u32, expert: u32) {
        let n_e = self.n_expert as usize;
        let old_layer = self.slots[slot as usize].layer;
        let old_expert = self.slots[slot as usize].expert;
        if old_layer != NONE {
            self.slot_map[old_layer as usize * n_e + old_expert as usize] = NONE;
            let c = class_of(self.slots[slot as usize].uses);
            self.unlink(slot, c);
        }
        self.slots[slot as usize].layer = layer;
        self.slots[slot as usize].expert = expert;
        self.slots[slot as usize].uses = 0;
        self.link_mru(slot, 0);
        self.slot_map[layer as usize * n_e + expert as usize] = slot;

        let pending = self.pending_fill[slot as usize];
        if pending == NONE {
            self.pending_fill[slot as usize] = self.fills.len() as u32;
            self.fills.push((layer, expert, slot));
        } else {
            self.fills[pending as usize] = (layer, expert, slot);
        }
    }

    /// Demand-resolve a layer's selected experts. Returns slots
    /// aligned with `ids`; misses are queued in `fills` for the caller
    /// to batch into H2D uploads.
    ///
    /// Out-of-range `layer`/`expert` ids yield `NONE` entries instead of
    /// panicking, so a malformed route cannot abort decode.
    pub fn resolve(&mut self, layer: u32, ids: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(ids.len());
        self.resolve_into(layer, ids, &mut out);
        out
    }

    /// Demand-resolve into a caller-owned buffer.
    ///
    /// `out` is cleared and then filled with one slot per expert, exactly as
    /// [`Self::resolve`] would return them. Once `out` has room for `ids.len()`
    /// entries — the steady state when a decode loop keeps one buffer per
    /// layer — this does no heap allocation at all.
    pub fn resolve_into(&mut self, layer: u32, ids: &[u32], out: &mut Vec<u32>) {
        out.clear();
        let l = layer as usize;
        if l >= self.n_layers() {
            out.resize(ids.len(), NONE);
            return;
        }
        let n_e = self.n_expert;
        let base = l * n_e as usize;
        for &e in ids {
            if e >= n_e {
                out.push(NONE);
                continue;
            }
            let slot = self.slot_map[base + e as usize];
            if slot == NONE {
                self.misses += 1;
                let Some(v) = self.victim(layer) else {
                    out.push(NONE);
                    continue;
                };
                self.evict_into(v, layer, e);
                out.push(v);
            } else {
                self.hits += 1;
                self.touch(slot);
                out.push(slot);
            }
        }
    }

    /// STRATA-style prefetch of predicted experts while the link is
    /// idle. Only touches free slots and cold (class-0, non-protected)
    /// slots; bounded by `budget` bytes. Returns slots filled. Stops as
    /// soon as no cold/free slot remains.
    pub fn prefetch(&mut self, layer: u32, ids: &[u32], budget: &mut usize) -> u32 {
        let l = layer as usize;
        if l >= self.n_layers() {
            return 0;
        }
        let n_e = self.n_expert;
        let base = l * n_e as usize;
        let Some(&need) = self.layout.bytes_per_expert.get(l) else {
            return 0;
        };
        let mut n = 0;
        for &e in ids {
            if e >= n_e {
                continue;
            }
            if self.slot_map[base + e as usize] != NONE {
                continue; // already cached
            }
            if *budget < need {
                break;
            }
            let Some(v) = self.cold_victim(layer) else { break };
            self.evict_into(v, layer, e);
            *budget -= need;
            self.prefetch_bytes += need as u64;
            n += 1;
        }
        n
    }

    /// Number of layers this pager tracks.
    fn n_layers(&self) -> usize {
        self.layout.bytes_per_expert.len()
    }

    /// Pending fill count (for splitting prefetch vs demand fills).
    #[must_use]
    pub fn fills_len(&self) -> usize {
        self.fills.len()
    }

    /// Consume the fill plan: one `(layer, expert, slot)` entry per pending
    /// fill, in the order the pager produced them.
    ///
    /// A slot appears at most once: if a slot was evicted again before this
    /// call, its entry was rewritten in place, so every returned entry is
    /// the expert currently resident in that slot. Demand misses of one
    /// layer land in consecutive slots, so a batch usually shows up as a run
    /// of rising experts into rising slots — the shape a single H2D upload
    /// per run wants. An eviction or a prefetch interleaved with a demand
    /// batch breaks the run, so the caller still has to group them.
    pub fn take_fills(&mut self) -> Vec<(u32, u32, u32)> {
        let fills = std::mem::take(&mut self.fills);
        for &(_, _, slot) in &fills {
            self.pending_fill[slot as usize] = NONE;
        }
        fills
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(n_layers: usize, n_expert: usize) -> ExpertLayout {
        ExpertLayout {
            bytes_per_expert: vec![1024; n_layers],
            n_expert,
            n_expert_used: 2,
        }
    }

    fn pager(n_slots: usize) -> Pager {
        Pager::new(layout(4, 8), 4, n_slots * 1024)
    }

    /// `slot_map[layer][expert]`, over the pager's flattened map.
    fn slot_at(p: &Pager, l: usize, e: usize) -> u32 {
        p.slot_map[l * p.layout.n_expert + e]
    }

    #[test]
    fn free_slots_are_allocated_in_order() {
        let mut p = pager(4);
        assert_eq!(p.free_head, 0);
        assert_eq!(p.resolve(0, &[0, 1]), vec![0, 1]);
        assert_eq!(p.free_head, 2);
        assert_eq!(p.resolve(0, &[2, 3]), vec![2, 3]);
        assert_eq!(p.free_head, NONE);
        assert_eq!(p.n_slots(), 4);
    }

    #[test]
    fn evicts_lru_of_lowest_class() {
        let mut p = pager(2);
        assert_eq!(p.resolve(1, &[0]), vec![0]);
        assert_eq!(p.resolve(1, &[1]), vec![1]);
        // both class 0: slot 0 (layer 1, expert 0) is LRU
        assert_eq!(p.resolve(0, &[2]), vec![0]);
        assert_eq!(slot_at(&p, 1, 0), NONE);
        assert_eq!(slot_at(&p, 0, 2), 0);
        assert_eq!(slot_at(&p, 1, 1), 1);
    }

    #[test]
    fn hits_promote_a_slot_out_of_class_zero() {
        let mut p = pager(2);
        p.resolve(1, &[0]);
        p.resolve(1, &[1]);
        // two hits drive expert 0 into class 1 (uses = 2)
        p.resolve(1, &[0]);
        p.resolve(1, &[0]);
        assert_eq!(class_of(p.slots[0].uses), 1);
        // eviction must now take the class-0 LRU (expert 1), not expert 0
        p.resolve(0, &[2]);
        assert_eq!(slot_at(&p, 1, 0), 0);
        assert_eq!(slot_at(&p, 1, 1), NONE);
        assert_eq!(slot_at(&p, 0, 2), 1);
    }

    #[test]
    fn resolve_never_evicts_its_own_layer() {
        let mut p = pager(1);
        p.resolve(1, &[0]);
        // the only slot belongs to layer 1, which is protected
        assert_eq!(p.resolve(1, &[1]), vec![NONE]);
        assert_eq!(slot_at(&p, 1, 0), 0);
        assert_eq!(slot_at(&p, 1, 1), NONE);
    }

    #[test]
    fn prefetch_fills_free_slots_then_cold_slots() {
        let mut p = pager(2);
        let mut budget = 4096;
        assert_eq!(p.prefetch(1, &[0, 1, 2], &mut budget), 2);
        assert_eq!(budget, 2048);
        assert_eq!(p.prefetch_bytes, 2048);
        assert_eq!(slot_at(&p, 1, 0), 0);
        assert_eq!(slot_at(&p, 1, 1), 1);
        // cache is full of class-0 slots: prefetch may replace the LRU one
        let mut budget = 4096;
        assert_eq!(p.prefetch(0, &[2], &mut budget), 1);
        assert_eq!(slot_at(&p, 1, 0), NONE);
        assert_eq!(slot_at(&p, 0, 2), 0);
    }

    #[test]
    fn prefetch_skips_cached_and_warm_slots() {
        let mut p = pager(1);
        p.resolve(1, &[0]);
        p.resolve(1, &[0]);
        p.resolve(1, &[0]); // uses = 2 -> class 1 (warm)
        let mut budget = 4096;
        // already cached
        assert_eq!(p.prefetch(1, &[0], &mut budget), 0);
        // no cold/free slot left: stop instead of rescanning
        assert_eq!(p.prefetch(0, &[1, 2, 3], &mut budget), 0);
        assert_eq!(budget, 4096);
        assert_eq!(slot_at(&p, 1, 0), 0);
    }

    #[test]
    fn prefetch_respects_byte_budget() {
        let mut p = pager(4);
        let mut budget = 1024;
        assert_eq!(p.prefetch(1, &[0, 1], &mut budget), 1);
        assert_eq!(budget, 0);
    }

    #[test]
    fn uses_saturate_instead_of_overflowing() {
        let mut p = pager(1);
        p.resolve(1, &[0]);
        p.slots[0].uses = u32::MAX;
        p.resolve(1, &[0]);
        assert_eq!(p.slots[0].uses, u32::MAX);
    }

    #[test]
    fn out_of_range_layer_and_expert_are_ignored() {
        let mut p = pager(2);
        assert_eq!(p.resolve(99, &[0, 1]), vec![NONE, NONE]);
        assert_eq!(p.resolve(0, &[0, 200]), vec![0, NONE]);
        assert_eq!(slot_at(&p, 0, 0), 0);
        let mut budget = 4096;
        assert_eq!(p.prefetch(99, &[0], &mut budget), 0);
        assert_eq!(p.prefetch(0, &[200], &mut budget), 0);
        assert_eq!(budget, 4096);
    }

    #[test]
    fn single_slot_cache_thrashes_without_panicking() {
        let mut p = pager(1);
        assert_eq!(p.resolve(1, &[0]), vec![0]);
        assert_eq!(p.resolve(0, &[1]), vec![0]);
        assert_eq!(p.resolve(2, &[2]), vec![0]);
        assert_eq!(p.misses, 3);
        assert_eq!(p.hits, 0);
        // One slot, so the three demand misses collapse into the single
        // live fill for slot 0: layer 2 / expert 2.
        assert_eq!(p.fills_len(), 1);
        assert_eq!(p.take_fills(), vec![(2, 2, 0)]);
        assert_eq!(p.fills_len(), 0);
    }

    /// Regression: a slot evicted twice before `take_fills` must not leave a
    /// stale fill for the expert that was thrown out.
    ///
    /// Prefetch puts expert A into slot S; a demand miss then evicts S for
    /// expert B. Uploading A's weights into S would corrupt the cache.
    #[test]
    fn evicting_a_pending_fill_slot_rewrites_the_fill() {
        let mut p = pager(2);
        let mut budget = 4096;
        assert_eq!(p.prefetch(1, &[0, 1], &mut budget), 2);
        assert_eq!(p.fills_len(), 2);
        // No free slot left: the demand miss takes the class-0 LRU (slot 0).
        assert_eq!(p.resolve(0, &[5]), vec![0]);
        let fills = p.take_fills();
        assert_eq!(fills.len(), 2, "one entry per pending slot: {fills:?}");
        assert_eq!(fills, vec![(0, 5, 0), (1, 1, 1)]);
        // Every entry names the expert actually resident in the slot.
        for &(l, e, s) in &fills {
            assert_eq!(slot_at(&p, l as usize, e as usize), s, "stale fill in {fills:?}");
        }
        assert!(p.pending_fill.iter().all(|&v| v == NONE), "pending_fill not cleared");
    }

    /// Regression: thrashing a single slot through prefetch and demand must
    /// yield exactly one fill per `take_fills`, always the live resident.
    #[test]
    fn take_fills_returns_at_most_one_entry_per_slot() {
        let mut p = pager(1);
        let mut budget = 1 << 20;
        for round in 0..8u32 {
            assert_eq!(p.prefetch(1, &[round], &mut budget), 1);
            assert_eq!(p.fills_len(), 1, "slot 0 already has a pending fill");
            assert_eq!(p.prefetch(2, &[round], &mut budget), 1);
            assert_eq!(p.fills_len(), 1, "re-evicting slot 0 rewrites in place");
            assert_eq!(p.resolve(3, &[round]), vec![0]);
            let fills = p.take_fills();
            assert_eq!(fills, vec![(3, round, 0)], "round {round}");
            assert_eq!(p.fills_len(), 0);
        }
        assert_eq!(p.misses, 8);
        assert_eq!(p.hits, 0);
    }

    /// `touch` skips the list surgery when the slot already is the class
    /// tail; the order of the other slots must survive that fast path.
    #[test]
    fn repeated_hits_keep_lru_order_intact() {
        let mut p = pager(3);
        p.resolve(1, &[0, 1, 2]);
        // class-0 order, LRU -> MRU: 0, 1, 2
        for _ in 0..3 {
            p.resolve(1, &[2]);
        }
        assert_eq!(class_of(p.slots[2].uses), 1);
        assert_eq!((p.head[0], p.tail[0]), (0, 1));
        assert_eq!((p.head[1], p.tail[1]), (2, 2));
        // Still evicts the class-0 LRU, not the promoted slot.
        assert_eq!(p.resolve(0, &[7]), vec![0]);
        assert_eq!(slot_at(&p, 1, 0), NONE);
        assert_eq!(slot_at(&p, 1, 2), 2);
    }

    #[test]
    #[should_panic(expected = "pager needs >= 1 slot")]
    fn zero_slots_panics() {
        let _ = Pager::new(layout(4, 8), 4, 0);
    }

    #[test]
    #[should_panic(expected = "bytes_per_expert must cover every layer")]
    fn layout_length_mismatch_panics() {
        let mut l = layout(4, 8);
        l.bytes_per_expert.pop();
        let _ = Pager::new(l, 4, 4096);
    }

    #[test]
    fn resolve_into_matches_resolve_and_reuses_capacity() {
        let mut a = pager(4);
        let mut b = pager(4);
        let mut out: Vec<u32> = Vec::new();
        for (layer, ids) in [
            (0u32, vec![0u32, 1]),
            (0, vec![2, 3, 4]),
            (1, vec![5]),
            (3, vec![0, 7, 200]),
            (9, vec![1, 2]),
        ] {
            let want = a.resolve(layer, &ids);
            let cap = out.capacity();
            b.resolve_into(layer, &ids, &mut out);
            assert_eq!(out, want, "layer {layer} experts {ids:?}");
            if cap >= ids.len() {
                assert_eq!(out.capacity(), cap, "resolve_into reallocated with spare capacity");
            }
        }
        // The two pagers went through the same sequence of state changes.
        assert_eq!((a.hits, a.misses), (b.hits, b.misses));
        assert_eq!(a.fills_len(), b.fills_len());
        assert_eq!(a.take_fills(), b.take_fills());
        // A shorter call clears the previous, longer result.
        let mut out: Vec<u32> = Vec::with_capacity(8);
        let cap = out.capacity();
        let ptr = out.as_ptr();
        b.resolve_into(1, &[0, 1, 2], &mut out);
        b.resolve_into(1, &[0], &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out.capacity(), cap);
        assert_eq!(out.as_ptr(), ptr, "resolve_into moved the buffer");
    }

    /// BEFORE/AFTER benchmark: 1200 slots, 500 tokens x 48 visits x 8
    /// experts with a hot+cold (zipf-ish) distribution.
    ///
    /// The routing is generated up front so the timed loop measures the pager,
    /// and the two passes differ only in whether `resolve` allocates the slot
    /// vector or `resolve_into` reuses one.
    #[test]
    #[ignore = "benchmark"]
    fn bench_pager_1200_slots() {
        let n_layers = 24usize;
        let n_expert = 128usize;
        let layout = ExpertLayout {
            bytes_per_expert: vec![3 * 1024 * 1024; n_layers],
            n_expert,
            n_expert_used: 8,
        };
        // 48 visits: 6 pre, 18 loop (3 x 6..18 would be 12x3 but keep 48
        // total like the real schedule: 6 + 36 + 6).
        let mut order: Vec<u32> = (0..24).collect();
        order.truncate(48);
        while order.len() < 48 {
            order.extend(6..18u32);
        }
        order.truncate(48);

        let n_tokens = 500u32;
        let mut seed = 0x243f_6a88_85a3_08d3_u64;
        let mut rng = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut routing: Vec<(u32, [u32; 8])> = Vec::with_capacity(n_tokens as usize * 48);
        for _ in 0..n_tokens {
            for &l in &order {
                let mut experts = [0u32; 8];
                for e in &mut experts {
                    // 60% hot set (8 experts), 40% cold (all 128)
                    let hot = rng() % 100 < 60;
                    *e = if hot { (rng() % 8) as u32 } else { (rng() % 128) as u32 };
                }
                routing.push((l, experts));
            }
        }

        let mut totals = [0.0f64; 2];
        for (mode, total) in totals.iter_mut().enumerate() {
            let mut p = Pager::new(layout.clone(), n_layers, 1200 * 3 * 1024 * 1024);
            assert_eq!(p.n_slots(), 1200);
            let mut slots = Vec::with_capacity(8);
            // Best of five: the pager reaches steady state after one sweep,
            // and the minimum is far less noisy than a single pass.
            let mut best = f64::INFINITY;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                for &(layer, experts) in &routing {
                    let mut budget = 4 * 1024 * 1024;
                    p.prefetch(layer, &experts, &mut budget);
                    if mode == 0 {
                        let _ = p.resolve(layer, &experts);
                    } else {
                        p.resolve_into(layer, &experts, &mut slots);
                        std::hint::black_box(&slots);
                    }
                    p.take_fills();
                }
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
            }
            *total = best;
            println!(
                "bench_pager_1200_slots[{}]: total {:.1} ms, {:.2} us/token, hits {} misses {}",
                if mode == 0 { "resolve alloc" } else { "resolve_into reused" },
                *total,
                *total * 1e3 / f64::from(n_tokens),
                p.hits,
                p.misses
            );
        }
        println!(
            "bench_pager_1200_slots: resolve_into is {:.2}x the allocating path",
            totals[0] / totals[1]
        );

        // Isolate the allocation: a warm pager on an all-hit route, 200k
        // calls, so the only difference is the slot vector.
        let ids: Vec<u32> = (0..8).collect();
        let mut per_call = [0.0f64; 2];
        for (mode, cost) in per_call.iter_mut().enumerate() {
            let mut p = Pager::new(layout.clone(), n_layers, 1200 * 3 * 1024 * 1024);
            let mut slots = Vec::with_capacity(8);
            let mut sink = 0u32;
            for _ in 0..1000 {
                sink += p.resolve(0, &ids)[0]; // warm the mapping
            }
            let t = std::time::Instant::now();
            for _ in 0..200_000 {
                if mode == 0 {
                    sink += p.resolve(0, &ids)[0];
                } else {
                    p.resolve_into(0, &ids, &mut slots);
                    sink += slots[0];
                }
            }
            std::hint::black_box(sink);
            *cost = t.elapsed().as_secs_f64() * 1e9 / 200_000.0;
            println!(
                "bench_pager_1200_slots[hit path {}]: {:.1} ns/resolve",
                if mode == 0 { "resolve alloc" } else { "resolve_into reused" },
                *cost
            );
        }
        println!(
            "bench_pager_1200_slots: hit-path resolve_into is {:.2}x the allocating path",
            per_call[0] / per_call[1]
        );
    }
}
