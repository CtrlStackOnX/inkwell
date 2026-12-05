//! Expert pager: the RAM→VRAM cache for `MoE` expert weights.
//!
//! Port of `llama-moe-cache.cpp` (the dp4a/strata stack): a
//! frequency-class LRU over expert slots. The GPU holds `n_slots`
//! expert-sized banks; `slot_map[layer][expert]` gives the bank or
//! `NONE`. Hits are counted in usage classes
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
#[derive(Debug, Clone, Copy)]
struct Slot {
    key: u32,      // layer * n_expert + expert, NONE if free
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
    /// `slot_map[layer][expert]` -> slot or NONE
    slot_map: Vec<Vec<u32>>,
    layout: ExpertLayout,
    /// fill plan for the current batch: (layer, expert, slot)
    fills: Vec<(u32, u32, u32)>,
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
        let slot_map = vec![vec![NONE; layout.n_expert]; n_layers];
        let mut slots =
            vec![Slot { key: NONE, lru_prev: NONE, lru_next: NONE, free_next: NONE, uses: 0 }; n_slots];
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
            layout,
            fills: Vec::new(),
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

    /// Layer a slot key belongs to.
    fn key_layer(&self, key: u32) -> u32 {
        key / self.layout.n_expert as u32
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

    fn unlink(&mut self, s: u32) {
        let (p, n) = (self.slots[s as usize].lru_prev, self.slots[s as usize].lru_next);
        let c = class_of(self.slots[s as usize].uses);
        if p == NONE { self.head[c] = n; } else { self.slots[p as usize].lru_next = n; }
        if n == NONE { self.tail[c] = p; } else { self.slots[n as usize].lru_prev = p; }
    }

    fn link_mru(&mut self, s: u32) {
        let c = class_of(self.slots[s as usize].uses);
        self.slots[s as usize].lru_prev = self.tail[c];
        self.slots[s as usize].lru_next = NONE;
        if self.tail[c] == NONE { self.head[c] = s; } else { self.slots[self.tail[c] as usize].lru_next = s; }
        self.tail[c] = s;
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
                if self.key_layer(self.slots[s as usize].key) != protected {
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
            if self.key_layer(self.slots[s as usize].key) != protected {
                return Some(s);
            }
            s = self.slots[s as usize].lru_next;
        }
        None
    }

    fn evict_into(&mut self, slot: u32, key: u32) {
        let old = self.slots[slot as usize].key;
        let n_e = self.layout.n_expert as u32;
        if old != NONE {
            let l = (old / n_e) as usize;
            let e = (old % n_e) as usize;
            self.slot_map[l][e] = NONE;
            self.unlink(slot);
        }
        self.slots[slot as usize].key = key;
        self.slots[slot as usize].uses = 0;
        self.link_mru(slot);
        let l = (key / n_e) as usize;
        let e = (key % n_e) as usize;
        self.slot_map[l][e] = slot;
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
        if l >= self.slot_map.len() {
            out.resize(ids.len(), NONE);
            return;
        }
        let n_e = self.layout.n_expert as u32;
        for &e in ids {
            if e >= n_e {
                out.push(NONE);
                continue;
            }
            let slot = self.slot_map[l][e as usize];
            if slot == NONE {
                self.misses += 1;
                let Some(v) = self.victim(layer) else {
                    out.push(NONE);
                    continue;
                };
                self.evict_into(v, layer * n_e + e);
                self.fills.push((layer, e, v));
                out.push(v);
            } else {
                self.hits += 1;
                self.unlink(slot);
                self.slots[slot as usize].uses =
                    self.slots[slot as usize].uses.saturating_add(1);
                self.link_mru(slot);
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
        if l >= self.slot_map.len() {
            return 0;
        }
        let n_e = self.layout.n_expert as u32;
        let Some(&need) = self.layout.bytes_per_expert.get(l) else {
            return 0;
        };
        let mut n = 0;
        for &e in ids {
            if e >= n_e {
                continue;
            }
            if self.slot_map[l][e as usize] != NONE {
                continue; // already cached
            }
            if *budget < need {
                break;
            }
            let Some(v) = self.cold_victim(layer) else { break };
            self.evict_into(v, layer * n_e + e);
            *budget -= need;
            self.prefetch_bytes += need as u64;
            self.fills.push((layer, e, v));
            n += 1;
        }
        n
    }

    /// Pending fill count (for splitting prefetch vs demand fills).
    #[must_use]
    pub fn fills_len(&self) -> usize {
        self.fills.len()
    }

    /// Consume the fill plan: one `(layer, expert, slot)` entry per pending
    /// fill, in the order the pager produced them.
    ///
    /// Demand misses of one layer land in consecutive slots, so a batch
    /// usually shows up as a run of rising experts into rising slots — the
    /// shape a single H2D upload per run wants. The pager neither merges nor
    /// reorders entries though: an eviction or a prefetch interleaved with a
    /// demand batch breaks the run, so the caller has to group them.
    pub fn take_fills(&mut self) -> Vec<(u32, u32, u32)> {
        std::mem::take(&mut self.fills)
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
        assert_eq!(p.slot_map[1][0], NONE);
        assert_eq!(p.slot_map[0][2], 0);
        assert_eq!(p.slot_map[1][1], 1);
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
        assert_eq!(p.slot_map[1][0], 0);
        assert_eq!(p.slot_map[1][1], NONE);
        assert_eq!(p.slot_map[0][2], 1);
    }

    #[test]
    fn resolve_never_evicts_its_own_layer() {
        let mut p = pager(1);
        p.resolve(1, &[0]);
        // the only slot belongs to layer 1, which is protected
        assert_eq!(p.resolve(1, &[1]), vec![NONE]);
        assert_eq!(p.slot_map[1][0], 0);
        assert_eq!(p.slot_map[1][1], NONE);
    }

    #[test]
    fn prefetch_fills_free_slots_then_cold_slots() {
        let mut p = pager(2);
        let mut budget = 4096;
        assert_eq!(p.prefetch(1, &[0, 1, 2], &mut budget), 2);
        assert_eq!(budget, 2048);
        assert_eq!(p.prefetch_bytes, 2048);
        assert_eq!(p.slot_map[1][0], 0);
        assert_eq!(p.slot_map[1][1], 1);
        // cache is full of class-0 slots: prefetch may replace the LRU one
        let mut budget = 4096;
        assert_eq!(p.prefetch(0, &[2], &mut budget), 1);
        assert_eq!(p.slot_map[1][0], NONE);
        assert_eq!(p.slot_map[0][2], 0);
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
        assert_eq!(p.slot_map[1][0], 0);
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
        assert_eq!(p.slot_map[0][0], 0);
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
        assert_eq!(p.fills_len(), 3);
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
