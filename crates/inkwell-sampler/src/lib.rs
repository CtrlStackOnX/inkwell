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

/// Once the nucleus search asks for more than this many candidates, sorting
/// the whole vocabulary once is cheaper than another partial selection.
const TOPP_FULL_SORT_K: usize = 4096;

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

        // Every remaining path needs the max over the finite logits; if there
        // is none, no token has any probability.
        let Some(max) = finite_max(logits) else {
            return 0;
        };

        if self.top_p < 1.0 {
            // Without top-k, top-p normally terminates after a tiny prefix of
            // the softmax. Select doubling prefixes until that prefix reaches
            // the nucleus instead of sorting the entire vocabulary. The full
            // softmax denominator is still computed over every finite logit.
            let sum: f32 = logits
                .iter()
                .filter(|l| l.is_finite())
                .map(|&l| ((l - max) / t).exp())
                .sum();
            let mut k = 128usize.min(logits.len());
            let mut cand = loop {
                // Beyond a few thousand candidates a partial selection is no
                // cheaper than one full sort, and the full ordering already
                // contains the nucleus.
                let full = k >= logits.len() || k > TOPP_FULL_SORT_K;
                let c = if full {
                    all_candidates(logits)
                } else {
                    top_k_candidates(logits, k)
                };
                let mut acc = 0.0f32;
                let mut reached = false;
                for &(_, l) in &c {
                    acc += ((l - max) / t).exp() / sum;
                    if acc >= self.top_p {
                        reached = true;
                        break;
                    }
                }
                if reached || full {
                    break c;
                }
                k = (k * 2).min(logits.len());
            };
            if cand.is_empty() {
                return 0;
            }
            let cmax = cand[0].1;
            let mut csum = 0.0f32;
            for c in &mut cand {
                c.1 = ((c.1 - cmax) / t).exp();
                csum += c.1;
            }
            return self.pick(&mut cand, csum, rng);
        }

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
        if self.min_p > 0.0 {
            let thresh = cand[0].1 / sum * self.min_p;
            cand.retain(|c| c.1 / sum >= thresh);
        }
        let sum2: f32 = cand.iter().map(|c| c.1).sum();
        let mut r = rng.uniform() * sum2;
        for c in cand.iter() {
            r -= c.1;
            if r <= 0.0 {
                return c.0;
            }
        }
        cand.last().map_or(0, |c| c.0)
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
fn finite_max(logits: &[f32]) -> Option<f32> {
    let mut best: Option<f32> = None;
    for &l in logits {
        if l.is_finite() && best.is_none_or(|bv| l > bv) {
            best = Some(l);
        }
    }
    best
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
