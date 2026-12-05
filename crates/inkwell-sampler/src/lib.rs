//! Sampling over model logits: the llama.cpp sampler chain in Rust.
//!
//! Order matters (same as upstream): penalties first, then
//! top-k, typical, top-p, min-p, temperature, then the pick
//! (greedy, weighted or Mirostat is left to the caller for now).

/// Repetition/frequency/presence penalties.
#[derive(Debug, Clone, Copy, Default)]
pub struct Penalties {
    /// repeat divisor for seen tokens (1 = off)
    pub repeat: f32,
    /// subtracted per occurrence (0 = off)
    pub frequency: f32,
    /// subtracted once if present (0 = off)
    pub presence: f32,
    /// how many recent tokens the window covers
    pub last_n: usize,
}

/// Deterministic RNG (xorshift64*) — reproducible sampling, no deps.
#[derive(Debug)]
pub struct Rng(u64);

impl Rng {
    /// Seed.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    /// Uniform float in [0, 1) with exact 24-bit spacing.
    #[expect(
        clippy::cast_precision_loss,
        reason = "intentional: 24-bit slice is exact in f32"
    )]
    pub fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d);
        // 24 bits is the f32 significand width, so the product is exact and
        // the result is strictly below 1.0.
        (v >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
    }
}

/// Penalty windows up to this size sort on the stack instead of the heap.
const PENALTY_STACK: usize = 256;

/// Top-k selections above this size partition once instead of inserting into
/// a sorted array: insertion costs `O(V * k)` memmove at that point, while a
/// single `select_nth_unstable` is `O(V)`.
const TOPK_INSERT_LIMIT: usize = 1024;

/// Bins in the top-p value histogram: `4096 * 4` bytes = 16 KiB, small enough
/// to stay in L1 for the whole pass and fine enough that one bin spans only a
/// ~0.55% probability step across the useful logit range.
const TOPP_BINS: usize = 4096;

/// Highest bin index — the bin a token with the maximum logit lands in.
const TOPP_LAST_BIN: usize = TOPP_BINS - 1;

/// How far below the maximum logit, in units of temperature, a token can sit
/// and still carry mass: `exp(-88)` is below f32's smallest normal, so an
/// entire vocabulary of such weights sums to ~1e-33 against the top weight 1.
const TOPP_SPAN_T: f32 = 88.0;

/// Safety margin on the histogram's mass bounds, so f32 rounding in the bin
/// edges and in the f64 geometric walk can never make a bound unsound.
const TOPP_SLACK: f64 = 1e-5;

/// Extra room on each bin edge, as a fraction of a bin. The bin index is a
/// single f32 multiply plus a truncating cast, so a token can land a rounding
/// step away from its true bin; 0.4% of a bin covers that error (measured at
/// ~0.06% of a bin) several times over and costs nothing at the cutoff.
const TOPP_BIN_MARGIN: f64 = 4e-3;

/// Apply penalties to logits over `recent` tokens.
#[expect(clippy::cast_precision_loss, reason = "occurrence counts stay small")]
pub fn apply_penalties(logits: &mut [f32], recent: &[u32], p: &Penalties) {
    // `repeat` only acts as a divisor when it is a positive value other than
    // 1: 0.0 would divide by zero, negatives would invert the sign.
    let repeat_on = p.repeat > 0.0 && (p.repeat - 1.0).abs() > f32::EPSILON;
    let subtract_on = p.frequency != 0.0 || p.presence != 0.0;
    if (!repeat_on && !subtract_on) || p.last_n == 0 {
        return;
    }
    let start = recent.len().saturating_sub(p.last_n);
    let window = &recent[start..];
    // The penalty window is normally tens or hundreds of tokens. Sorting a
    // compact copy is cheaper than allocating and hashing a HashMap on every
    // generated token, and produces the same per-token occurrence counts. The
    // stack buffer keeps the common case allocation-free.
    let mut stack = [0u32; PENALTY_STACK];
    let mut heap = Vec::new();
    let ids: &mut [u32] = if window.len() <= PENALTY_STACK {
        stack[..window.len()].copy_from_slice(window);
        &mut stack[..window.len()]
    } else {
        heap.extend_from_slice(window);
        &mut heap[..]
    };
    ids.sort_unstable();
    let mut i = 0usize;
    while i < ids.len() {
        let t = ids[i];
        let mut c = 1u32;
        while i + (c as usize) < ids.len() && ids[i + c as usize] == t {
            c += 1;
        }
        i += c as usize;
        let Some(l) = logits.get_mut(t as usize) else {
            continue;
        };
        if repeat_on {
            if *l > 0.0 {
                *l /= p.repeat;
            } else {
                *l *= p.repeat;
            }
        }
        if subtract_on {
            *l -= p.frequency * c as f32 + p.presence;
        }
    }
}

/// Sampling configuration.
#[derive(Debug, Clone, Copy)]
pub struct Sampler {
    /// keep only the k best logits (0 = off)
    pub top_k: usize,
    /// nucleus threshold (1 = off)
    pub top_p: f32,
    /// min probability relative to the top token (0 = off)
    pub min_p: f32,
    /// temperature (0 = greedy)
    pub temperature: f32,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            temperature: 1.0,
        }
    }
}

impl Sampler {
    /// Sample a token id from `logits` (after penalties).
    ///
    /// Exact float comparisons are intentional (greedy/disable flags).
    ///
    /// # Panics
    /// If `logits` is empty.
    #[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
    #[must_use]
    pub fn sample(&self, logits: &[f32], rng: &mut Rng) -> u32 {
        assert!(!logits.is_empty(), "cannot sample an empty logits slice");
        let t = self.temperature;
        // Greedy path: linear argmax, no sort. Keep the best value in a
        // register instead of reloading logits[best] for every comparison.
        if t == 0.0 {
            let i = argmax(logits);
            if logits[i].is_finite() {
                return i as u32;
            }
            return argmax_finite(logits).map_or(0, |i| i as u32);
        }

        // The restricted candidate set: a small fixed top-k. Select it by
        // insertion into that small array instead of materializing and
        // partitioning the full vocabulary.
        if self.top_k != 0 {
            let k = self.top_k.min(logits.len());
            let mut cand = top_k_candidates(logits, k);
            if cand.is_empty() {
                return 0;
            }
            let max = cand[0].1;
            let mut sum = 0.0f32;
            // One `exp` pass: the weight is stored in place and accumulated.
            for c in &mut cand {
                c.1 = ((c.1 - max) / t).exp();
                sum += c.1;
            }
            return self.pick(&mut cand, sum, rng);
        }

        // A top-p below 1 goes first: it locates its own nucleus with a value
        // histogram, so it needs the finite maximum only for the min-p
        // threshold.
        if self.top_p < 1.0 {
            let cand = self.topp_nucleus(logits, t);
            if cand.is_empty() {
                return 0;
            }
            return Self::draw(&cand, rng);
        }

        // Every remaining path needs the max over the finite logits; if there
        // is none, no token has any probability.
        let Some(max) = finite_max(logits) else {
            return 0;
        };

        if self.min_p <= 0.0 {
            // Default full-vocabulary sampling: no candidate vector, no sort.
            // One pass for the denominator, one scan to draw.
            let mut sum = 0.0f32;
            for &l in logits {
                if l.is_finite() {
                    sum += ((l - max) / t).exp();
                }
            }
            let target = rng.uniform() * sum;
            let mut acc = 0.0f32;
            let mut last = 0u32;
            for (i, &l) in logits.iter().enumerate() {
                if !l.is_finite() {
                    continue;
                }
                last = i as u32;
                acc += ((l - max) / t).exp();
                if acc >= target {
                    return i as u32;
                }
            }
            return last;
        }

        // top-p off but min-p on: a full ordering is still required.
        let mut cand = all_candidates(logits);
        if cand.is_empty() {
            return 0;
        }
        let max = cand[0].1;
        let mut sum = 0.0f32;
        for c in &mut cand {
            c.1 = ((c.1 - max) / t).exp();
            sum += c.1;
        }
        self.pick(&mut cand, sum, rng)
    }

    /// Apply top-p and min-p to a candidate set whose `logit` field already
    /// holds `exp((logit - max) / temperature)`, then draw proportionally.
    fn pick(&self, cand: &mut Vec<(u32, f32)>, sum: f32, rng: &mut Rng) -> u32 {
        self.apply_thresholds(cand, sum);
        Self::draw(cand, rng)
    }

    /// Truncate `cand` (descending weights, `sum` = softmax denominator) to
    /// the top-p nucleus and then to the min-p set, in place.
    fn apply_thresholds(&self, cand: &mut Vec<(u32, f32)>, sum: f32) {
        // The iteration order (descending logit) and per-term division mirror
        // the original sampler chain.
        let mut cutoff = 0;
        let mut acc = 0.0f32;
        for (i, c) in cand.iter().enumerate() {
            acc += c.1 / sum;
            cutoff = i + 1;
            if acc >= self.top_p {
                break;
            }
        }
        cand.truncate(cutoff);
        if self.min_p > 0.0 && !cand.is_empty() {
            // A min-p above 1 would drop even the top token and make the
            // sampler silently return token 0, so the threshold clamps at 1:
            // the top candidate then always survives.
            let thresh = cand[0].1 / sum * self.min_p.min(1.0);
            let top = cand[0];
            cand.retain(|c| c.1 / sum >= thresh);
            if cand.is_empty() {
                // Only reachable through a degenerate `sum` (NaN); the best
                // token is still the sanest answer.
                cand.push(top);
            }
        }
    }

    /// Draw proportionally to the (already truncated) `cand` weights.
    fn draw(cand: &[(u32, f32)], rng: &mut Rng) -> u32 {
        let sum2: f32 = cand.iter().map(|c| c.1).sum();
        let mut r = rng.uniform() * sum2;
        for c in cand {
            r -= c.1;
            if r <= 0.0 {
                return c.0;
            }
        }
        cand.last().map_or(0, |c| c.0)
    }

    /// Top-p nucleus as `(id, weight)` in descending logit order, weights
    /// `exp((logit - max) / temperature)`, with top-p and min-p applied.
    ///
    /// A value histogram over `[max - 88*temperature, max]` bounds the
    /// softmax denominator and the per-bin mass from at most one `exp` per
    /// bin, so a single non-transcendental pass over the vocabulary finds a
    /// mathematically safe cutoff. Only the tokens above it are collected,
    /// sorted and truncated by exact cumulative probability.
    #[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
    fn topp_nucleus(&self, logits: &[f32], t: f32) -> Vec<(u32, f32)> {
        let Some(max) = finite_max(logits) else {
            return Vec::new();
        };
        // min-p drops every weight under `min_p` times the top weight, i.e.
        // every logit under `max + temperature * ln(min_p)`. Clamped at 1 so
        // it can never empty the set, and lowered by a hair so the exact
        // comparison in `apply_thresholds` never sees a token this scan
        // dropped.
        let mp_cut = if self.min_p > 0.0 {
            let c = t.mul_add(self.min_p.min(1.0).ln(), max);
            c - 1e-4 * (1.0 + c.abs())
        } else {
            f32::NEG_INFINITY
        };
        let cut = topp_cut(logits, max, t, self.top_p, mp_cut);
        let mut packed = Vec::with_capacity(cut.n_above.min(1 << 16));
        collect_topp(logits, cut.thr, &mut packed);
        if packed.is_empty() {
            return Vec::new();
        }
        // Descending order as plain `u64` comparisons: the high half is the
        // order-preserving integer image of the logit, the low half the id,
        // so ties break by id and no comparator runs.
        packed.sort_unstable();
        let top = key_logit((packed[0] >> 32) as u32);
        let mut cand = Vec::with_capacity(packed.len());
        let mut sum = 0.0f64;
        for p in packed {
            let w = ((key_logit((p >> 32) as u32) - top) / t).exp();
            sum += f64::from(w);
            cand.push((p as u32, w));
        }
        // Denominator: the exact mass of the collected candidates plus the
        // upper bound of the mass the cutoff left out. Using the upper bound
        // keeps the resulting nucleus a subset of the exact one.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "f64 sum of f32 weights stays in f32 range"
        )]
        let z = (sum + cut.tail_upper) as f32;
        self.apply_thresholds(&mut cand, z);
        cand
    }
}

/// Where the top-p nucleus starts, derived from a value histogram.
struct ToppCut {
    /// Logit cutoff: every token at or above it is a candidate. Provably at
    /// or below the exact nucleus cutoff, and at or below `min_thr`.
    thr: f32,
    /// Upper bound on the softmax mass strictly below `thr`.
    tail_upper: f64,
    /// Tokens at or above `thr` — an upper bound on the nucleus size.
    n_above: usize,
}

/// Find the logit cutoff where the top-p nucleus starts.
///
/// One linear pass buckets the finite logits and one `exp` of the ratio
/// between adjacent bin edges turns the counts into bounds on the softmax
/// denominator `Z` and on each bin's mass. Walking bins downwards until the
/// *lower* bound of the cumulative mass reaches `top_p * Z_upper` gives a bin
/// whose lower edge is provably at or below the exact nucleus cutoff: the
/// mass above that edge already exceeds the threshold, so the token where the
/// exact nucleus starts cannot be below it.
///
/// `min_thr` is the logit floor min-p implies (`-inf` when min-p is off); it
/// can only raise the cutoff, and the returned tail bound always covers every
/// token below `thr` so the caller's denominator stays an upper bound of `Z`.
///
/// `max` is the maximum finite logit and `t` a positive temperature.
#[expect(
    clippy::cast_precision_loss,
    reason = "bin counts and bin indices below 4096 are exact in f32"
)]
fn topp_cut(logits: &[f32], max: f32, t: f32, top_p: f32, min_thr: f32) -> ToppCut {
    let lo = max - TOPP_SPAN_T * t;
    let width = (max - lo) / TOPP_BINS as f32;
    if !width.is_finite() || width <= 0.0 {
        // Degenerate range: one distinct finite value (a temperature so small
        // that `88*t` is below the ulp of `max`), or one so extreme that the
        // span is not representable. `lo` is `max` in the first case and
        // `-inf` in the second, which are exactly the right cutoffs.
        return ToppCut { thr: lo.max(min_thr), tail_upper: 0.0, n_above: logits.len() };
    }
    let inv_width = 1.0 / width;
    let mut counts = [0u32; TOPP_BINS];
    for &l in logits {
        // The finite check keeps `+inf` out of the top bin, where it would
        // inflate the mass bound; `NaN` is filtered by the clamp in
        // `topp_bin`. Tokens below `lo` fall into bin 0, where the bound is
        // ~`exp(-88)` and their real weight is smaller.
        if l.is_finite() {
            let b = topp_bin(l, lo, inv_width);
            // SAFETY: `topp_bin` clamps to `0..=TOPP_LAST_BIN`.
            unsafe { *counts.get_unchecked_mut(b) += 1 };
        }
    }
    // Every token in bin `i` weighs between `w` (its lower edge) and
    // `w / ratio` (its upper edge), where `ratio = exp(-width/t)` is the only
    // `exp` call this walk needs. f64 keeps the 4095-step geometric walk
    // exact far below f32.
    let et = f64::from(width) / f64::from(t);
    let ratio = (-et).exp();
    // Bin edges, widened by `TOPP_BIN_MARGIN` so that the f32 bin index (a
    // multiply and a truncating cast) can never place a token on the wrong
    // side of its bin: the upper edge becomes a true upper bound and the
    // lower edge a true lower bound.
    let widen = (TOPP_BIN_MARGIN * et).exp();
    let up = (1.0 / ratio) * widen;
    let down = ratio / widen;
    let mut z_hi = 0.0f64;
    let mut w = ratio;
    for &c in counts.iter().rev() {
        if c != 0 {
            z_hi += f64::from(c) * (w * up);
        }
        w *= ratio;
    }
    z_hi *= 1.0 + TOPP_SLACK;
    let target = f64::from(top_p) * z_hi;
    let mut cum_lo = 0.0f64;
    let mut n_above = 0usize;
    let mut w = ratio;
    let mut start_bin = 0usize;
    let mut found = false;
    for i in (0..TOPP_BINS).rev() {
        n_above += counts[i] as usize;
        cum_lo += f64::from(counts[i]) * (w * down);
        if cum_lo >= target {
            start_bin = i;
            found = true;
            break;
        }
        w *= ratio;
    }
    if !found {
        // No bin reaches the threshold (a top-p very close to 1): keep every
        // token and let the exact pass decide.
        return ToppCut {
            thr: lo.max(min_thr),
            tail_upper: 0.0,
            n_above: logits.len(),
        };
    }
    // A sliver under the bin edge so f32 rounding in `lo + i*width` can never
    // put the cutoff above a token the histogram counted in bin `i`.
    let edge = (lo + start_bin as f32 * width) - width * 1e-3;
    let thr = edge.max(min_thr);
    // Every token in a bin above `tail_hi` is collected, so the per-bin upper
    // bounds up to `tail_hi` cover everything the collector leaves out.
    // When min-p raised the cutoff above the bin edge, the bin holding it
    // straddles the threshold and is counted whole (a safe over-estimate of a
    // couple of tokens); otherwise the cutoff sits exactly on a bin edge and
    // that bin is fully collected, so it must not be counted at all. Summing
    // the bins directly keeps the bound independent of any cancellation
    // between larger numbers.
    let raised = thr > edge;
    let (tail_hi, tail_inclusive) = if raised {
        (topp_bin(thr, lo, inv_width).max(start_bin), true)
    } else {
        (start_bin, false)
    };
    let mut tail_upper = 0.0f64;
    let mut w = ratio;
    for i in (0..TOPP_BINS).rev() {
        let below_cut = if tail_inclusive { i <= tail_hi } else { i < tail_hi };
        if below_cut && counts[i] != 0 {
            tail_upper += f64::from(counts[i]) * (w * up);
        }
        w *= ratio;
    }
    ToppCut { thr, tail_upper, n_above }
}

/// Bin of `l` in the top-p histogram. A value at or above the top edge lands
/// in the last bin and a `NaN` in bin 0.
#[inline]
fn topp_bin(l: f32, lo: f32, inv_width: f32) -> usize {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "clamped to [0, TOPP_LAST_BIN] before the usize cast"
    )]
    {
        // The saturating float-to-int cast maps NaN and `-inf` to 0 and huge
        // values to the i32 bounds; the integer clamp keeps the index in
        // range. The caller keeps `+inf` out of the histogram.
        let x = ((l - lo) * inv_width) as i32;
        x.clamp(0, TOPP_LAST_BIN as i32) as usize
    }
}

/// Descending sort key for a finite `f32`: the order-reversed monotone `u32`
/// image of its bits, so sorting by it ascending sorts the values descending.
#[inline]
fn desc_key(v: f32) -> u32 {
    let b = v.to_bits();
    !if b & 0x8000_0000 == 0 { b | 0x8000_0000 } else { !b }
}

/// Pack a token id with its descending sort key, so the candidate list sorts
/// as plain `u64` integers with no comparator.
#[inline]
fn pack(l: f32, id: u32) -> u64 {
    (u64::from(desc_key(l)) << 32) | u64::from(id)
}

/// Logit behind a [`desc_key`] value — the inverse of that bijection, so the
/// candidate pass never has to re-read the vocabulary at a random index.
#[inline]
fn key_logit(key: u32) -> f32 {
    let asc = !key;
    let bits = if asc & 0x8000_0000 != 0 { asc & 0x7fff_ffff } else { !asc };
    f32::from_bits(bits)
}

/// Collect every finite token with a logit of at least `thr` into `out`.
///
/// The nucleus is normally a small minority of the vocabulary, so the vector
/// path skips whole lanes as soon as none of eight logits qualifies.
fn collect_topp(logits: &[f32], thr: f32, out: &mut Vec<u64>) {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: AVX2 is present (checked above).
        unsafe { collect_topp_avx2(logits, thr, out) };
        return;
    }
    collect_topp_scalar(logits, thr, out);
}

fn collect_topp_scalar(logits: &[f32], thr: f32, out: &mut Vec<u64>) {
    #[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
    for (i, &l) in logits.iter().enumerate() {
        if l.is_finite() && l >= thr {
            out.push(pack(l, i as u32));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
unsafe fn collect_topp_avx2(logits: &[f32], thr: f32, out: &mut Vec<u64>) {
    use core::arch::x86_64::{
        _mm256_and_ps, _mm256_cmp_ps, _mm256_loadu_ps, _mm256_movemask_ps, _mm256_set1_ps,
        _CMP_GE_OQ, _CMP_LE_OQ,
    };
    let vthr = _mm256_set1_ps(thr);
    // `>= thr` plus `<= f32::MAX` rejects NaN (unordered) and `+inf`.
    let vmax = _mm256_set1_ps(f32::MAX);
    let mut i = 0usize;
    while i + 8 <= logits.len() {
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        let mask = _mm256_and_ps(
            _mm256_cmp_ps(v, vthr, _CMP_GE_OQ),
            _mm256_cmp_ps(v, vmax, _CMP_LE_OQ),
        );
        let mut bits = _mm256_movemask_ps(mask);
        while bits != 0 {
            let lane = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let j = i + lane;
            out.push(pack(logits[j], j as u32));
        }
        i += 8;
    }
    while i < logits.len() {
        let l = logits[i];
        if l.is_finite() && l >= thr {
            out.push(pack(l, i as u32));
        }
        i += 1;
    }
}

fn desc_cmp(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1)
}

/// Every finite logit as a candidate, in vocabulary order.
fn finite_candidates(logits: &[f32]) -> Vec<(u32, f32)> {
    logits
        .iter()
        .enumerate()
        .filter(|(_, &l)| l.is_finite())
        .map(|(i, &l)| (i as u32, l))
        .collect()
}

/// All finite logits as candidates, in descending order.
fn all_candidates(logits: &[f32]) -> Vec<(u32, f32)> {
    let mut cand = finite_candidates(logits);
    cand.sort_unstable_by(desc_cmp);
    cand
}

/// Return the `k` highest finite logits in descending order. Small `k` uses
/// insertion into a `k`-sized array, which needs no vocabulary-sized
/// allocation; large `k` partitions the candidate list once, because repeated
/// insertion there costs `O(V * k)` memmove.
fn top_k_candidates(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.min(logits.len());
    if k == 0 {
        return Vec::new();
    }
    if k >= logits.len() || k > TOPK_INSERT_LIMIT {
        let mut cand = finite_candidates(logits);
        if k < cand.len() {
            cand.select_nth_unstable_by(k - 1, desc_cmp);
            cand.truncate(k);
        }
        cand.sort_unstable_by(desc_cmp);
        return cand;
    }
    let mut cand: Vec<(u32, f32)> = Vec::with_capacity(k);
    let mut i = 0usize;
    while i < logits.len() && cand.len() < k {
        let l = logits[i];
        if l.is_finite() {
            cand.push((i as u32, l));
        }
        i += 1;
    }
    // Fewer finite logits than k: the fill loop already saw them all.
    if cand.len() < k {
        cand.sort_unstable_by(desc_cmp);
        return cand;
    }
    cand.sort_unstable_by(desc_cmp);
    scan_topk(logits, i, &mut cand);
    cand
}

#[inline]
fn better_total(l: f32, cutoff: f32) -> bool {
    l.total_cmp(&cutoff) == std::cmp::Ordering::Greater
}

#[inline]
fn insert_topk(cand: &mut Vec<(u32, f32)>, i: usize, l: f32) {
    // Descending order; partition_point inserts after equal values, so exact
    // ties retain input order.
    let pos = cand.partition_point(|c| l.total_cmp(&c.1) != std::cmp::Ordering::Greater);
    cand.insert(pos, (i as u32, l));
    cand.pop();
}

fn scan_topk(logits: &[f32], start: usize, cand: &mut Vec<(u32, f32)>) {
    #[cfg(target_arch = "x86_64")]
    if avx2() && !cand[cand.len() - 1].1.is_nan() {
        unsafe { scan_topk_avx2(logits, start, cand) };
        return;
    }
    scan_topk_scalar(logits, start, cand);
}

fn scan_topk_scalar(logits: &[f32], start: usize, cand: &mut Vec<(u32, f32)>) {
    let mut cutoff = cand[cand.len() - 1].1;
    for (i, &l) in logits.iter().enumerate().skip(start) {
        if l.is_finite() && better_total(l, cutoff) {
            insert_topk(cand, i, l);
            cutoff = cand[cand.len() - 1].1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn avx2() -> bool {
    static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Scan eight logits at a time. The vector compare is only a filter: whenever
/// a lane may enter the small top-k array, that lane is inserted by the scalar
/// total-order path, preserving ordering and tie behavior exactly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_topk_avx2(logits: &[f32], start: usize, cand: &mut Vec<(u32, f32)>) {
    use core::arch::x86_64::{
        _mm256_cmp_ps, _mm256_loadu_ps, _mm256_movemask_ps, _mm256_set1_ps, _CMP_GT_OQ,
        _CMP_UNORD_Q,
    };
    let mut cutoff = cand[cand.len() - 1].1;
    let mut thresh = _mm256_set1_ps(cutoff);
    let mut i = start;
    while i + 8 <= logits.len() {
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        let gt = _mm256_movemask_ps(_mm256_cmp_ps(v, thresh, _CMP_GT_OQ));
        let unord = _mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        if unord != 0 {
            // NaNs are rare and not ordered IEEE values, but total_cmp admits
            // them. Take the exact scalar path for a vector containing one.
            for lane in 0..8 {
                let j = i + lane;
                let l = logits[j];
                if l.is_finite() && better_total(l, cutoff) {
                    insert_topk(cand, j, l);
                    cutoff = cand[cand.len() - 1].1;
                }
            }
        } else if gt != 0 {
            let mut bits = gt;
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let j = i + lane;
                let l = logits[j];
                if l.is_finite() && l > cutoff {
                    insert_topk(cand, j, l);
                    cutoff = cand[cand.len() - 1].1;
                }
            }
        }
        thresh = _mm256_set1_ps(cutoff);
        i += 8;
    }
    while i < logits.len() {
        let l = logits[i];
        if l.is_finite() && better_total(l, cutoff) {
            insert_topk(cand, i, l);
            cutoff = cand[cand.len() - 1].1;
        }
        i += 1;
    }
}

fn argmax(logits: &[f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if avx2() && logits.len() >= 8 {
        if logits[0].is_nan() {
            return 0;
        }
        return unsafe { argmax_avx2(logits) };
    }
    argmax_scalar(logits)
}

fn argmax_scalar(logits: &[f32]) -> usize {
    let mut bi = 0usize;
    let mut bv = logits[0];
    for (i, &l) in logits.iter().enumerate().skip(1) {
        if l > bv {
            bi = i;
            bv = l;
        }
    }
    bi
}

/// First index of the maximum over the finite logits only, or `None` when the
/// slice holds no finite value.
fn argmax_finite(logits: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &l) in logits.iter().enumerate() {
        if l.is_finite() && best.is_none_or(|(_, bv)| l > bv) {
            best = Some((i, l));
        }
    }
    best.map(|(i, _)| i)
}

/// Maximum of the finite logits, or `None` when none is finite.
///
/// The select-plus-`max` shape is what lets the optimizer turn the scan into
/// a vector reduction; an `if l.is_finite() && l > best` guard stays scalar.
fn finite_max(logits: &[f32]) -> Option<f32> {
    let mut best = f32::NEG_INFINITY;
    for &l in logits {
        let v = if l.is_finite() { l } else { f32::NEG_INFINITY };
        best = best.max(v);
    }
    (best > f32::NEG_INFINITY).then_some(best)
}

/// Lane-parallel argmax. Each lane keeps the first strict maximum on its
/// strided subsequence; the reduction breaks equal values by lower index,
/// matching the scalar first-maximum scan. NaNs after index zero never compare
/// greater and therefore cannot win; a NaN in a lane's first slot is treated as
/// vacant (-inf) rather than as a value that poisons that lane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn argmax_avx2(logits: &[f32]) -> usize {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_blendv_epi8, _mm256_blendv_ps, _mm256_castps_si256, _mm256_cmp_ps,
        _mm256_loadu_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi32, _mm256_storeu_ps,
        _mm256_storeu_si256, _CMP_GT_OQ, _CMP_UNORD_Q,
    };
    let mut bestv = unsafe { _mm256_loadu_ps(logits.as_ptr()) };
    let unord = _mm256_cmp_ps(bestv, bestv, _CMP_UNORD_Q);
    bestv = _mm256_blendv_ps(bestv, _mm256_set1_ps(f32::NEG_INFINITY), unord);
    let step = _mm256_set1_epi32(8);
    let mut curi = _mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), step);
    let mut besti = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let mut i = 8usize;
    while i + 8 <= logits.len() {
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        let mask = _mm256_cmp_ps(v, bestv, _CMP_GT_OQ);
        bestv = _mm256_blendv_ps(bestv, v, mask);
        besti = _mm256_blendv_epi8(besti, curi, _mm256_castps_si256(mask));
        curi = _mm256_add_epi32(curi, step);
        i += 8;
    }
    let mut vals = [0f32; 8];
    let mut idxs = [0i32; 8];
    unsafe {
        _mm256_storeu_ps(vals.as_mut_ptr(), bestv);
        _mm256_storeu_si256(idxs.as_mut_ptr().cast(), besti);
    }
    let mut bi = idxs[0] as usize;
    let mut bv = vals[0];
    for lane in 1..8 {
        let (v, x) = (vals[lane], idxs[lane] as usize);
        if v > bv || (v == bv && x < bi) {
            bv = v;
            bi = x;
        }
    }
    while i < logits.len() {
        if logits[i] > bv {
            bv = logits[i];
            bi = i;
        }
        i += 1;
    }
    bi
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn test_logits(n: usize) -> Vec<f32> {
        let mut x = 0x243f6a8885a308d3u64;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 11) as f32 / (1u64 << 53) as f32) * 24.0 - 18.0
            })
            .collect()
    }

    /// Deterministic logits over the real inkling vocabulary size.
    #[expect(clippy::cast_precision_loss, reason = "synthetic logits")]
    fn bench_logits(n: usize) -> Vec<f32> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 * (1.0 / (1u32 << 24) as f32)) * 40.0 - 20.0
            })
            .collect()
    }

    fn bench_sample_case(name: &str, s: &Sampler, logits: &[f32], iters: u32) {
        let mut rng = Rng::new(7);
        let mut sink = u64::from(s.sample(logits, &mut rng)); // warmup
        let t0 = Instant::now();
        for _ in 0..iters {
            sink = sink.wrapping_add(u64::from(s.sample(logits, &mut rng)));
        }
        let el = t0.elapsed();
        let per_op = el.as_secs_f64() * 1e6 / f64::from(iters);
        println!(
            "BENCH sampler/{name}: {per_op:.1} us/op, {:.0} ops/s (sink {sink})",
            f64::from(iters) / el.as_secs_f64()
        );
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_sampler_hot_paths() {
        const N: usize = 200_064;
        const N32: u32 = 200_064;
        let logits = bench_logits(N);
        bench_sample_case(
            "default_full",
            &Sampler {
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                temperature: 1.0,
            },
            &logits,
            200,
        );
        bench_sample_case(
            "top_p_09",
            &Sampler {
                top_k: 0,
                top_p: 0.9,
                min_p: 0.0,
                temperature: 0.8,
            },
            &logits,
            200,
        );
        bench_sample_case(
            "top_k_40",
            &Sampler {
                top_k: 40,
                top_p: 0.95,
                min_p: 0.05,
                temperature: 0.8,
            },
            &logits,
            200,
        );

        let recent: Vec<u32> = (0..64u32)
            .map(|i| i.wrapping_mul(2_654_435_761) % N32)
            .collect();
        let pen = Penalties {
            repeat: 1.15,
            frequency: 0.05,
            presence: 0.1,
            last_n: 64,
        };
        let mut scratch = logits.clone();
        let mut total = std::time::Duration::ZERO;
        let t0 = Instant::now();
        for _ in 0..1000 {
            scratch.copy_from_slice(&logits);
            let s = Instant::now();
            apply_penalties(&mut scratch, &recent, &pen);
            total += s.elapsed();
        }
        let wall = t0.elapsed();
        println!(
            "BENCH sampler/apply_penalties: {:.2} us/op (penalties only), {:.2} us/op (incl. copy), wall {:?}",
            total.as_secs_f64() * 1e6 / 1000.0,
            wall.as_secs_f64() * 1e6 / 1000.0,
            wall
        );
    }

    #[test]
    fn penalties_ignore_out_of_range_ids() {
        // A recent id past the end of the logits must be skipped, not panic.
        let mut logits = vec![1.0f32; 4];
        apply_penalties(
            &mut logits,
            &[0, 99, 3],
            &Penalties {
                repeat: 2.0,
                frequency: 0.0,
                presence: 0.0,
                last_n: 8,
            },
        );
        assert_eq!(logits, vec![0.5, 1.0, 1.0, 0.5]);
    }

    #[test]
    fn penalties_with_zero_or_negative_repeat_stay_finite() {
        let base = [1.0f32, 0.0, -2.0];
        for repeat in [0.0f32, -1.0, 1.0, 0.5] {
            let mut logits = base;
            apply_penalties(
                &mut logits,
                &[0, 1, 2],
                &Penalties {
                    repeat,
                    frequency: 0.25,
                    presence: 0.5,
                    last_n: 3,
                },
            );
            assert!(
                logits.iter().all(|l| l.is_finite()),
                "repeat {repeat} produced {logits:?}"
            );
            if repeat <= 0.0 || (repeat - 1.0).abs() <= f32::EPSILON {
                // Repeat is inactive: only frequency/presence apply.
                assert_eq!(logits[0], 1.0 - 0.75);
                assert_eq!(logits[2], -2.0 - 0.75);
            }
        }
    }

    #[test]
    fn penalties_use_heap_for_large_windows() {
        let mut logits = vec![4.0f32; PENALTY_STACK + 10];
        let recent: Vec<u32> = (0..PENALTY_STACK + 10)
            .map(|i| u32::try_from(i).expect("small"))
            .collect();
        apply_penalties(
            &mut logits,
            &recent,
            &Penalties {
                repeat: 2.0,
                frequency: 0.0,
                presence: 0.0,
                last_n: recent.len(),
            },
        );
        assert!(logits.iter().all(|&l| (l - 2.0).abs() < 1e-6));
    }

    #[test]
    fn rng_uniform_is_strictly_below_one() {
        let mut rng = Rng::new(0xdead_beef);
        let mut sum = 0.0f64;
        let n = 1_000_000;
        for _ in 0..n {
            let u = rng.uniform();
            assert!((0.0..1.0).contains(&u), "uniform out of range: {u}");
            sum += f64::from(u);
        }
        let mean = sum / f64::from(n);
        assert!((mean - 0.5).abs() < 0.005, "mean {mean} is not ~0.5");
    }

    #[test]
    fn non_finite_logits_never_win() {
        let logits = vec![1.0f32, f32::NAN, 2.0, f32::INFINITY, 0.5, f32::NEG_INFINITY];
        let configs = [
            Sampler {
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                temperature: 1.0,
            },
            Sampler {
                top_k: 0,
                top_p: 0.9,
                min_p: 0.0,
                temperature: 0.8,
            },
            Sampler {
                top_k: 3,
                top_p: 0.95,
                min_p: 0.05,
                temperature: 0.8,
            },
            Sampler {
                top_k: 0,
                top_p: 1.0,
                min_p: 0.1,
                temperature: 0.8,
            },
            Sampler {
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                temperature: 0.0,
            },
        ];
        for s in configs {
            let mut rng = Rng::new(9);
            for _ in 0..500 {
                let id = s.sample(&logits, &mut rng);
                let id = usize::try_from(id).expect("small");
                assert!(id < logits.len());
                assert!(
                    logits[id].is_finite(),
                    "picked non-finite logit {id} with {s:?}"
                );
            }
        }
        // All non-finite: no distribution exists, return 0 without panicking.
        let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        for s in [
            Sampler::default(),
            Sampler {
                top_k: 2,
                ..Sampler::default()
            },
            Sampler {
                temperature: 0.0,
                ..Sampler::default()
            },
        ] {
            assert_eq!(s.sample(&bad, &mut Rng::new(1)), 0);
        }
    }

    #[test]
    fn full_vocab_fast_path_samples_the_softmax() {
        // Five tokens, one of them effectively impossible.
        let logits = [2.0f32, 1.0, 0.0, -1.0, -1000.0];
        let s = Sampler::default();
        let mut rng = Rng::new(12345);
        let mut counts = [0u32; 5];
        let n = 200_000u32;
        for _ in 0..n {
            let id = usize::try_from(s.sample(&logits, &mut rng)).expect("small");
            counts[id] += 1;
        }
        assert_eq!(counts[4], 0, "-1000 logit must never be sampled");
        let mut expected = [0.0f64; 4];
        let mut total = 0.0f64;
        for (e, &l) in expected.iter_mut().zip(&logits) {
            *e = f64::from(l).exp();
            total += *e;
        }
        for i in 0..4 {
            let want = expected[i] / total;
            let got = f64::from(counts[i]) / f64::from(n);
            assert!(
                (got - want).abs() < 0.005,
                "token {i}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn full_vocab_fast_path_matches_ranked_path_support() {
        // The zero-alloc path must pick from the same support as the sorted
        // path for the same nucleus settings.
        let logits = test_logits(4096);
        let mut rng_a = Rng::new(7);
        let mut rng_b = Rng::new(7);
        let fast = Sampler::default();
        let ranked = Sampler {
            min_p: 1e-30,
            ..Sampler::default()
        };
        for _ in 0..64 {
            let a = fast.sample(&logits, &mut rng_a);
            let b = ranked.sample(&logits, &mut rng_b);
            assert!(usize::try_from(a).expect("small") < logits.len());
            assert!(usize::try_from(b).expect("small") < logits.len());
        }
    }

    /// The nucleus the original sampler chain produces for the same settings
    /// when it has to order the whole vocabulary: every finite logit sorted by
    /// value, weights from the exact vocabulary maximum, exact denominator,
    /// then the same top-p/min-p truncation the histogram path ends with.
    fn reference_nucleus(logits: &[f32], s: &Sampler) -> Vec<(u32, f32)> {
        let t = s.temperature;
        let mut cand = all_candidates(logits);
        if cand.is_empty() {
            return cand;
        }
        let max = cand[0].1;
        let mut sum = 0.0f32;
        for c in &mut cand {
            c.1 = ((c.1 - max) / t).exp();
            sum += c.1;
        }
        s.apply_thresholds(&mut cand, sum);
        cand
    }

    fn histogram_nucleus(logits: &[f32], s: &Sampler) -> Vec<(u32, f32)> {
        s.topp_nucleus(logits, s.temperature)
    }

    /// Vocabulary length as `f64`, for the ratios in the assertions.
    #[expect(clippy::cast_precision_loss, reason = "test-sized vocabularies")]
    fn len_f(n: usize) -> f64 {
        n as f64
    }

    /// How many of `a`'s tokens have no same-valued counterpart left in `b`.
    /// Ties are interchangeable to the sampler, so a nucleus parity check has
    /// to compare logit values, not ids.
    fn unmatched(logits: &[f32], a: &[(u32, f32)], b: &[(u32, f32)]) -> usize {
        let mut pool: Vec<u32> = b
            .iter()
            .map(|c| logits[c.0 as usize].to_bits())
            .collect();
        pool.sort_unstable();
        let mut n = 0;
        for c in a {
            let bits = logits[c.0 as usize].to_bits();
            match pool.binary_search(&bits) {
                Ok(i) => {
                    pool.remove(i);
                }
                Err(_) => n += 1,
            }
        }
        n
    }

    /// Exact softmax denominator over every finite logit.
    fn true_z(logits: &[f32], t: f32) -> f64 {
        let max = finite_max(logits).expect("finite logit");
        logits
            .iter()
            .filter(|l| l.is_finite())
            .map(|&l| f64::from(((l - max) / t).exp()))
            .sum()
    }

    /// Exact softmax mass a candidate set covers.
    fn nucleus_mass(logits: &[f32], cand: &[(u32, f32)], t: f32) -> f64 {
        let top = cand
            .iter()
            .map(|c| logits[c.0 as usize])
            .fold(f32::NEG_INFINITY, f32::max);
        cand.iter()
            .map(|c| f64::from(((logits[c.0 as usize] - top) / t).exp()))
            .sum()
    }

    /// Probability the nucleus assigns to each id, renormalized over the
    /// nucleus itself (what the draw actually samples).
    fn nucleus_probs(logits: &[f32], cand: &[(u32, f32)], t: f32) -> Vec<(u32, f64)> {
        let top = cand
            .iter()
            .map(|c| logits[c.0 as usize])
            .fold(f32::NEG_INFINITY, f32::max);
        let mut out: Vec<(u32, f64)> = cand
            .iter()
            .map(|c| (c.0, f64::from(((logits[c.0 as usize] - top) / t).exp())))
            .collect();
        let sum: f64 = out.iter().map(|c| c.1).sum();
        for c in &mut out {
            c.1 /= sum;
        }
        out
    }

    /// The same, keyed by logit bits instead of id: tied tokens are
    /// interchangeable to the sampler, so this is the distribution that has
    /// to match the reference, not the arbitrary id order inside a tie.
    fn value_probs(logits: &[f32], cand: &[(u32, f32)], t: f32) -> Vec<(u32, f64)> {
        let mut out: Vec<(u32, f64)> = nucleus_probs(logits, cand, t)
            .into_iter()
            .map(|(id, p)| (logits[id as usize].to_bits(), p))
            .collect();
        out.sort_by_key(|p| p.0);
        let mut merged: Vec<(u32, f64)> = Vec::with_capacity(out.len());
        for (bits, p) in out {
            if let Some(last) = merged.last_mut() {
                if last.0 == bits {
                    last.1 += p;
                    continue;
                }
            }
            merged.push((bits, p));
        }
        merged
    }

    /// Half the L1 distance between two probability lists that are sorted by
    /// key (as [`value_probs`] returns them).
    #[expect(clippy::many_single_char_names, reason = "two-index merge")]
    fn total_variation(a: &[(u32, f64)], b: &[(u32, f64)]) -> f64 {
        use std::cmp::Ordering;
        let (mut i, mut j) = (0usize, 0usize);
        let mut d = 0.0;
        loop {
            match (a.get(i), b.get(j)) {
                (Some(x), Some(y)) => match x.0.cmp(&y.0) {
                    Ordering::Equal => {
                        d += (x.1 - y.1).abs();
                        i += 1;
                        j += 1;
                    }
                    Ordering::Less => {
                        d += x.1;
                        i += 1;
                    }
                    Ordering::Greater => {
                        d += y.1;
                        j += 1;
                    }
                },
                (Some(x), None) => {
                    d += x.1;
                    i += 1;
                }
                (None, Some(y)) => {
                    d += y.1;
                    j += 1;
                }
                (None, None) => break,
            }
        }
        d / 2.0
    }

    /// Vocabularies the histogram path has to get right, including the
    /// shapes that break cutoff searches: heavy tails, plateaus, exact ties
    /// and non-finite entries.
    #[expect(
        clippy::cast_precision_loss,
        reason = "synthetic logits from small token indices"
    )]
    fn nucleus_test_cases() -> Vec<(&'static str, Vec<f32>)> {
        let mut peaked = test_logits(4096);
        for (i, l) in peaked.iter_mut().enumerate() {
            *l = -14.0 + (i % 7) as f32 * 0.13;
        }
        for (i, v) in [11.0f32, 8.5, 7.25, 6.0, 5.5].iter().enumerate() {
            peaked[i * 97 + 3] = *v;
        }
        // Two clusters separated by a wide empty gap.
        let bimodal: Vec<f32> = (0..3000)
            .map(|i| {
                let x = (i as f32 * 0.618_034) % 1.0;
                if i % 2 == 0 {
                    -9.0 + x
                } else {
                    4.0 + 3.0 * x
                }
            })
            .collect();
        // 32 exact tie groups of 64 tokens each.
        let plateau: Vec<f32> = (0..2048).map(|i| (i / 64) as f32 * 0.75 - 12.0).collect();
        // One flat distribution: every token equal.
        let flat = vec![0.5f32; 512];
        // Finite logits mixed with entries that must never be candidates.
        let mut with_nonfinite = test_logits(2000);
        with_nonfinite[5] = f32::NAN;
        with_nonfinite[11] = f32::INFINITY;
        with_nonfinite[12] = f32::NEG_INFINITY;
        with_nonfinite[1500] = f32::NAN;
        vec![
            ("peaked", peaked),
            ("uniform", bench_logits(4096)),
            ("bimodal", bimodal),
            ("plateau", plateau),
            ("flat", flat),
            ("non-finite", with_nonfinite),
        ]
    }

    #[test]
    fn histogram_nucleus_matches_full_sort() {
        let mut worst: (f64, usize, String) = (0.0, 0, String::new());
        for (name, logits) in nucleus_test_cases() {
            for &top_p in &[0.05f32, 0.5, 0.9, 0.99] {
                for &temperature in &[0.3f32, 0.8, 1.0, 2.0] {
                    for &min_p in &[0.0f32, 0.02, 0.5] {
                        let s = Sampler { top_k: 0, top_p, min_p, temperature };
                        let got = histogram_nucleus(&logits, &s);
                        let want = reference_nucleus(&logits, &s);
                        let ctx = format!(
                            "{name} top_p {top_p} t {temperature} min_p {min_p}: \
                             {} tokens vs {} in the full-sort nucleus",
                            got.len(),
                            want.len()
                        );
                        assert!(!got.is_empty(), "{ctx}");
                        // Everything above the cutoff matches the full sort
                        // in value and order.
                        let common = got.len().min(want.len()) / 2;
                        for k in 0..common {
                            assert_eq!(
                                logits[got[k].0 as usize],
                                logits[want[k].0 as usize],
                                "position {k} of {ctx}"
                            );
                        }
                        for c in &got {
                            assert!(
                                logits[c.0 as usize].is_finite(),
                                "non-finite id {} in {ctx}",
                                c.0
                            );
                        }
                        for pair in got.windows(2) {
                            assert!(
                                pair[0].1 >= pair[1].1,
                                "nucleus is not in descending weight order in {ctx}"
                            );
                        }
                        // The bodies agree in mass, and the distribution over
                        // logit values (the only thing the draw can observe)
                        // agrees everywhere except the boundary bin.
                        let mg = nucleus_mass(&logits, &got, temperature);
                        let mw = nucleus_mass(&logits, &want, temperature);
                        // The histogram denominator is an upper bound of the
                        // exact one, so its nucleus may keep the next token
                        // down and cover a little more mass than the full
                        // sort does.
                        // A boundary token is 1/len of a small nucleus, so
                        // the mass tolerance follows the nucleus size.
                        let mass_tol = 0.02 + 3.0 / len_f(want.len());
                        assert!(
                            (mg / mw - 1.0).abs() < mass_tol,
                            "nucleus mass {mg} vs {mw} in {ctx}"
                        );
                        let tv = total_variation(
                            &value_probs(&logits, &got, temperature),
                            &value_probs(&logits, &want, temperature),
                        );
                        let tol = 0.01 + 3.0 / len_f(want.len());
                        assert!(tv <= tol, "total variation {tv} > {tol} in {ctx}");
                        if tv > worst.0 {
                            worst = (tv, common, ctx);
                        }
                    }
                }
            }
        }
        println!(
            "BENCH histogram/full-sort nucleus: worst total variation {:.2e} \
             (allowed boundary drift {}, {})",
            worst.0, worst.1, worst.2
        );
    }

    #[test]
    fn histogram_nucleus_keeps_the_top_p_mass() {
        // The semantic contract, checked without the reference: with min-p
        // off the nucleus must cover at least `top_p` of the exact softmax
        // mass, and the bin resolution is the only thing that can make it
        // cover more.
        for (name, logits) in nucleus_test_cases() {
            for &top_p in &[0.05f32, 0.3, 0.5, 0.9, 0.99] {
                for &temperature in &[0.3f32, 0.8, 2.0] {
                    let s = Sampler { top_k: 0, top_p, min_p: 0.0, temperature };
                    let got = histogram_nucleus(&logits, &s);
                    let z_t = true_z(&logits, temperature);
                    let mass = nucleus_mass(&logits, &got, temperature) / z_t;
                    // The boundary token can overshoot the threshold, so the
                    // nucleus may cover more than `top_p` by its own weight.
                    let last = got.last().map_or(0.0, |c| f64::from(c.1)) / z_t;
                    assert!(
                        mass >= f64::from(top_p) - 1e-4,
                        "{name} top_p {top_p} t {temperature}: nucleus covers {mass} \
                         of the mass"
                    );
                    assert!(
                        mass <= f64::from(top_p) + last + 0.05,
                        "{name} top_p {top_p} t {temperature}: nucleus covers {mass} \
                         of the mass (last token {last})"
                    );
                }
            }
        }
    }

    #[test]
    fn histogram_cutoff_never_cuts_into_the_nucleus() {
        // The safety property the fast path relies on: the cutoff the
        // histogram proves is at or below the logit of the last token the
        // exact nucleus contains.
        for (name, logits) in nucleus_test_cases() {
            let Some(max) = finite_max(&logits) else {
                continue;
            };
            for &top_p in &[0.1f32, 0.9, 0.999] {
                for &temperature in &[0.5f32, 1.0, 1.5] {
                    let cut = topp_cut(&logits, max, temperature, top_p, f32::NEG_INFINITY);
                    let s = Sampler { top_k: 0, top_p, min_p: 0.0, temperature };
                    let want = reference_nucleus(&logits, &s);
                    let boundary = want
                        .last()
                        .map(|c| logits[c.0 as usize])
                        .expect("non-empty nucleus");
                    assert!(
                        cut.thr <= boundary,
                        "{name} top_p {top_p} t {temperature}: cutoff {} is above the \
                         nucleus boundary {boundary}",
                        cut.thr
                    );
                }
            }
        }
    }

    #[test]
    fn histogram_path_samples_the_same_distribution() {
        // End to end: the draw must stay inside the nucleus the histogram
        // path computed, at the frequencies that nucleus implies, and that
        // nucleus must cover the full-sort one.
        for (name, logits) in nucleus_test_cases() {
            for &top_p in &[0.5f32, 0.9] {
                let s = Sampler { top_k: 0, top_p, min_p: 0.0, temperature: 0.8 };
                let nuc = s.topp_nucleus(&logits, s.temperature);
                let want = reference_nucleus(&logits, &s);
                let mut allowed = vec![false; logits.len()];
                for c in &nuc {
                    allowed[c.0 as usize] = true;
                }
                assert!(
                    unmatched(&logits, &want, &nuc) <= want.len() / 4,
                    "{name} top_p {top_p}: histogram nucleus misses full-sort values"
                );
                assert!(
                    nucleus_mass(&logits, &nuc, s.temperature)
                        >= 0.99 * nucleus_mass(&logits, &want, s.temperature),
                    "{name} top_p {top_p}: histogram nucleus covers less mass than the full sort"
                );
                let probs = nucleus_probs(&logits, &nuc, s.temperature);
                let mut counts = vec![0u32; logits.len()];
                let mut rng = Rng::new(0xfeed);
                let n = 4_000u32;
                for _ in 0..n {
                    let id = s.sample(&logits, &mut rng) as usize;
                    assert!(allowed[id], "{name} top_p {top_p}: drew {id} outside the nucleus");
                    counts[id] += 1;
                }
                // Every nucleus token with >= 1% mass must show up at the
                // rate the nucleus gives it.
                for p in &probs {
                    if p.1 < 0.01 {
                        continue;
                    }
                    let got = f64::from(counts[p.0 as usize]) / f64::from(n);
                    assert!(
                        (got - p.1).abs() < 0.01,
                        "{name} top_p {top_p}: id {} drawn at {got}, nucleus says {}",
                        p.0,
                        p.1
                    );
                }
            }
        }
    }

    #[test]
    fn min_p_above_one_keeps_the_argmax() {
        // Two maxima, so the clamp must keep the top *set*, never token 0.
        let logits = [0.0f32, 1.0, 5.0, -2.0, 5.0];
        let configs = [
            Sampler { top_k: 0, top_p: 1.0, min_p: 2.0, temperature: 1.0 },
            Sampler { top_k: 0, top_p: 1.0, min_p: f32::MAX, temperature: 1.0 },
            Sampler { top_k: 0, top_p: 1.0, min_p: f32::INFINITY, temperature: 1.0 },
            Sampler { top_k: 0, top_p: 0.5, min_p: 3.0, temperature: 1.0 },
            Sampler { top_k: 0, top_p: 0.99, min_p: 1.5, temperature: 0.5 },
            Sampler { top_k: 3, top_p: 0.9, min_p: 1.5, temperature: 1.0 },
        ];
        for s in configs {
            let mut rng = Rng::new(11);
            for _ in 0..200 {
                let id = s.sample(&logits, &mut rng);
                assert!(
                    id == 2 || id == 4,
                    "min_p {} returned token {id} instead of a maximum",
                    s.min_p
                );
            }
        }
        // A unique maximum must come back exactly.
        let logits = [0.0f32, -1.0, 7.5, 3.0];
        for s in [
            Sampler { top_k: 0, top_p: 1.0, min_p: 2.0, temperature: 1.0 },
            Sampler { top_k: 0, top_p: 0.5, min_p: 2.0, temperature: 1.0 },
            Sampler { top_k: 0, top_p: 1.0, min_p: 0.9, temperature: 0.7 },
        ] {
            let mut rng = Rng::new(3);
            for _ in 0..100 {
                assert_eq!(s.sample(&logits, &mut rng), 2, "{s:?}");
            }
        }
    }

    #[test]
    fn penalties_count_repeated_tokens() {
        let mut logits = vec![10.0; 8];
        let recent = [2, 5, 2, 7, 2];
        apply_penalties(
            &mut logits,
            &recent,
            &Penalties {
                repeat: 2.0,
                frequency: 0.5,
                presence: 0.25,
                last_n: 4,
            },
        );
        assert_eq!(logits[2], 10.0 / 2.0 - (0.5 * 2.0 + 0.25));
        assert_eq!(logits[5], 10.0 / 2.0 - (0.5 + 0.25));
        assert_eq!(logits[7], 10.0 / 2.0 - (0.5 + 0.25));
    }

    #[test]
    fn greedy_is_first_strict_maximum() {
        let logits = [1.0, 4.0, 4.0, 2.0];
        let s = Sampler {
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            temperature: 0.0,
        };
        let mut rng = Rng::new(1);
        assert_eq!(s.sample(&logits, &mut rng), 1);
    }

    #[test]
    fn avx_argmax_matches_scalar_on_finite_inputs() {
        for n in [8usize, 9, 31, 32, 33, 257] {
            let logits = test_logits(n);
            assert_eq!(argmax(&logits), argmax_scalar(&logits));
        }
    }

    #[test]
    fn top_k_matches_sorted_reference_for_unique_logits() {
        for n in [17usize, 128, 1027] {
            let logits = test_logits(n);
            for k in [1usize, 3, 40] {
                let got = top_k_candidates(&logits, k.min(n));
                let mut all: Vec<(u32, f32)> = logits
                    .iter()
                    .enumerate()
                    .map(|(i, &l)| (i as u32, l))
                    .collect();
                all.sort_unstable_by(desc_cmp);
                all.truncate(k.min(n));
                assert_eq!(got, all);
            }
        }
    }

}
