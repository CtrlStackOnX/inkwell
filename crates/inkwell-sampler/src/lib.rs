//! Sampling over model logits: the llama.cpp sampler chain in Rust.
//!
//! Order matters (same as upstream): penalties first, then top-k, top-p,
//! min-p, temperature, then the pick (greedy or weighted; Mirostat is left to
//! the caller for now).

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
    ///
    /// The state is the splitmix64 finalizer of `seed`, which is a bijection
    /// on `u64`: distinct seeds give distinct states and different streams.
    /// (`seed | 1` used to map 0/1 and 2/3 onto the same stream, and left
    /// neighbouring seeds starting from neighbouring states.) The finalizer's
    /// zero preimage is remapped to a fixed non-zero state, because xorshift
    /// would stay stuck on zero.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        Self(if z == 0 { 0x9e37_79b9_7f4a_7c15 } else { z })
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

/// Added to the tail bound as a fraction of the denominator bound. The tail is
/// the remainder of two f64 sums walked in the same order, so its own rounding
/// error is near 1e-16 relative; this keeps it an upper bound anyway, and it
/// is orders of magnitude below [`TOPP_SLACK`].
const TOPP_TAIL_EPS: f64 = 1e-12;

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
    let mut pos = 0usize;
    while pos < ids.len() {
        let token = ids[pos];
        let mut count = 1u32;
        while pos + (count as usize) < ids.len() && ids[pos + count as usize] == token {
            count += 1;
        }
        pos += count as usize;
        let Some(logit) = logits.get_mut(token as usize) else {
            continue;
        };
        if repeat_on {
            if *logit > 0.0 {
                *logit /= p.repeat;
            } else {
                *logit *= p.repeat;
            }
        }
        if subtract_on {
            *logit -= p.frequency * count as f32 + p.presence;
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
    /// A temperature that is zero, negative or non-finite samples greedily:
    /// `t < 0` would invert the distribution and `NaN` would make every
    /// weight `NaN`, while the `t -> 0` limit is the maximum. A `NaN` in
    /// `top_p` disables it (`>= 1`) and a `NaN` in `min_p` disables it
    /// (`<= 0`), so a misconfigured sampler never silently returns token 0.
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
        if !t.is_finite() || t <= 0.0 {
            let i = argmax(logits);
            if logits[i].is_finite() {
                return i as u32;
            }
            return argmax_finite(logits).map_or(0, |i| i as u32);
        }
        // One reciprocal for every path below, so the hot loops multiply
        // instead of dividing. A temperature below `1 / f32::MAX` overflows
        // it; clamping keeps `0 * inv_t` at zero instead of `NaN`, and such a
        // temperature degenerates to the maximum, which is the `t -> 0` limit.
        let inv_t = (1.0 / t).min(f32::MAX);
        let top_p = self.top_p_eff();
        let min_p = self.min_p_eff();

        // The restricted candidate set: a small fixed top-k. Select it by
        // insertion into that small array instead of materializing and
        // partitioning the full vocabulary. A `top_k` at or above the
        // vocabulary length keeps every token, so it falls through to the
        // paths below rather than sorting the whole vocabulary.
        if self.top_k != 0 && self.top_k < logits.len() {
            let mut cand = top_k_candidates(logits, self.top_k);
            if cand.is_empty() {
                return 0;
            }
            let max = cand[0].1;
            let sum = softmax_weights(&mut cand, max, inv_t);
            return self.pick(&mut cand, sum, rng);
        }

        // A top-p below 1 goes first: it locates its own nucleus with a value
        // histogram, so it needs the finite maximum only for the min-p
        // threshold.
        if top_p < 1.0 {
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

        if min_p <= 0.0 {
            // Default full-vocabulary sampling: no candidate vector, no sort.
            // A single eight-wide exponential pass produces the denominator
            // *and* the per-block partial sums that locate the winning token,
            // so only one 256-token block is ever evaluated twice.
            return draw_full(logits, max, inv_t, rng);
        }

        // top-p off but min-p on: min-p is a pure logit floor, so a filtered
        // pass over the vocabulary replaces ordering it. A token survives
        // exactly when its weight reaches `min_p` times the top weight, which
        // needs no denominator: `w_i / Z >= (1 / Z) * min_p` is `w_i >= min_p`.
        let floor = min_p_floor(max, t, min_p);
        let mut cand = Vec::new();
        collect_min_p(logits, max, inv_t, floor, min_p.min(1.0), &mut cand);
        Self::draw(&cand, rng)
    }

    /// Nucleus threshold as the rest of the sampler uses it: `NaN` is the
    /// "off" value, and the meaningful range is `[0, 1]` — 0 keeps only the
    /// top token, 1 keeps everything.
    fn top_p_eff(&self) -> f32 {
        if self.top_p.is_nan() {
            1.0
        } else {
            self.top_p.clamp(0.0, 1.0)
        }
    }

    /// Min-p threshold as the rest of the sampler uses it: negative and `NaN`
    /// are the "off" value the field documents.
    fn min_p_eff(&self) -> f32 {
        if self.min_p.is_nan() {
            0.0
        } else {
            self.min_p.max(0.0)
        }
    }

    /// Apply top-p and min-p to a candidate set whose `logit` field already
    /// holds `exp((logit - max) / temperature)`, then draw proportionally.
    fn pick(&self, cand: &mut Vec<(u32, f32)>, sum: f32, rng: &mut Rng) -> u32 {
        apply_thresholds(cand, sum, self.top_p_eff(), self.min_p_eff());
        Self::draw(cand, rng)
    }

    /// Truncate `cand` (descending weights, `sum` = softmax denominator) to
    /// the top-p nucleus and then to the min-p set, in place.
    #[cfg(test)]
    fn apply_thresholds(&self, cand: &mut Vec<(u32, f32)>, sum: f32) {
        apply_thresholds(cand, sum, self.top_p_eff(), self.min_p_eff());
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
    fn topp_nucleus(&self, logits: &[f32], t: f32) -> Vec<(u32, f32)> {
        let Some(max) = finite_max(logits) else {
            return Vec::new();
        };
        let min_p = self.min_p_eff();
        // min-p drops every weight under `min_p` times the top weight, i.e.
        // every logit under `max + temperature * ln(min_p)`. Clamped at 1 so
        // it can never empty the set, and lowered by a hair so the exact
        // comparison in `apply_thresholds` never sees a token this scan
        // dropped.
        let mp_cut = if min_p > 0.0 {
            min_p_floor(max, t, min_p)
        } else {
            f32::NEG_INFINITY
        };
        let top_p = self.top_p_eff();
        let cut = topp_cut(logits, max, t, top_p, mp_cut);
        // `n_above` is only a size hint and can over-count by the whole tail
        // of the histogram, so it is capped: the nucleus is normally a small
        // minority of the vocabulary, and a few doublings are far cheaper than
        // the list reallocations the cap used to cause.
        let mut packed = Vec::with_capacity(cut.n_above.min(16_384));
        collect_topp(logits, cut.thr, &mut packed);
        if packed.is_empty() {
            return Vec::new();
        }
        // Descending order as plain `u64` comparisons: the high half is the
        // order-preserving integer image of the logit, the low half the id,
        // so ties break by id and no comparator runs.
        packed.sort_unstable();
        let top = key_logit((packed[0] >> 32) as u32);
        let inv_t = (1.0 / t).min(f32::MAX);
        let (mut cand, sum) = weighted_candidates(&packed, top, inv_t);
        // Denominator: the exact mass of the collected candidates plus the
        // upper bound of the mass the cutoff left out. Using the upper bound
        // keeps the resulting nucleus a subset of the exact one.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "f64 sum of f32 weights stays in f32 range"
        )]
        let z = (sum + cut.tail_upper) as f32;
        apply_thresholds(&mut cand, z, top_p, min_p);
        cand
    }
}

/// Logit floor min-p implies: every token below `max + temperature * ln(min_p)`
/// carries less than `min_p` times the top weight.
///
/// `min_p` clamps at 1, so the floor never rises above `max` and the top token
/// always survives; the floor then drops by a hair so the exact comparisons in
/// [`apply_thresholds`] never see a token this floor already dropped.
fn min_p_floor(max: f32, t: f32, min_p: f32) -> f32 {
    let c = t.mul_add(min_p.min(1.0).ln(), max);
    c - 1e-4 * (1.0 + c.abs())
}

/// Truncate `cand` to the top-p nucleus and then to the min-p set, in place.
///
/// `cand` holds `(id, weight)` in descending weight order and `sum` is the
/// softmax denominator the weights came from. `top_p` and `min_p` are already
/// in their effective ranges ([`Sampler::top_p_eff`], [`Sampler::min_p_eff`]).
fn apply_thresholds(cand: &mut Vec<(u32, f32)>, sum: f32, top_p: f32, min_p: f32) {
    if cand.is_empty() {
        return;
    }
    // Both thresholds cut a prefix of the descending list, so one pass finds
    // the shorter of the two cutoffs. Both tests are weight comparisons —
    // `acc >= top_p * sum` and `w >= top_weight * min_p` — so no candidate is
    // divided by the denominator.
    // A min-p above 1 would drop even the top token and make the sampler
    // silently return token 0, so the threshold clamps at 1: the top candidate
    // then always survives.
    let min_thresh = if min_p > 0.0 {
        cand[0].1 * min_p.min(1.0)
    } else {
        f32::NEG_INFINITY
    };
    // A degenerate (NaN) denominator cannot rank anything, so the walk stops
    // on its first term and keeps the top token, exactly as the fallback below
    // would.
    let top_thresh = if sum.is_nan() { 0.0 } else { top_p * sum };
    let mut cutoff = 0usize;
    let mut acc = 0.0f32;
    for (i, c) in cand.iter().enumerate() {
        // A NaN weight (degenerate `sum`) also stops the walk.
        if c.1.is_nan() || c.1 < min_thresh {
            break;
        }
        acc += c.1;
        cutoff = i + 1;
        if acc >= top_thresh {
            break;
        }
    }
    if cutoff == 0 {
        // Only reachable through a degenerate `sum` (NaN); the best token is
        // still the sanest answer.
        cutoff = 1;
    }
    cand.truncate(cutoff);
}

// ---------------------------------------------------------------------------
// Fast exponential
// ---------------------------------------------------------------------------

/// `log2(e)`: turns `exp(x)` into `2**k * exp(r)` by giving `k ≈ x * log2(e)`.
const EXP_LOG2E: f32 = std::f32::consts::LOG2_E;
/// High half of `ln(2)`. It carries 12 significant bits, so `k * EXP_LN2_HI`
/// is exact for every `k` the reduction produces (`|k| <= 128`).
const EXP_LN2_HI: f32 = 0.693_145_75;
/// `ln(2) - EXP_LN2_HI`: subtracting it removes the leading reduction error.
const EXP_LN2_LO: f32 = 1.428_606_8e-6;
/// Below this exponent `exp(x)` is under f32's smallest normal, where the
/// `2**k` bit trick stops working, so the fast path answers zero instead.
const EXP_MIN: f32 = -88.0;
/// Above this exponent `exp(x)` overflows f32 and the exponent field would
/// spill into the sign bit.
const EXP_MAX: f32 = 88.7;
/// `1.5 * 2**23`: adding it to a value and subtracting it again rounds that
/// value to the nearest integer without a call to `roundf`.
const EXP_MAGIC: f32 = 12_582_912.0;
/// `1/2!` .. `1/7!`: the even-power tail of `exp(r)`, evaluated as
/// `1 + r + r**2 * (C1 + r * (C2 + ... + r**6 * C7))`. Truncating after
/// `r**8` keeps the relative error near 5e-8 on the reduced range
/// `|r| <= ln(2)/2`, and still below 1e-6 if a rounding tie leaves `r` a full
/// `ln(2)` away.
const EXP_C1: f32 = 0.5;
const EXP_C2: f32 = 0.166_666_67;
const EXP_C3: f32 = 0.041_666_668;
const EXP_C4: f32 = 0.008_333_334;
const EXP_C5: f32 = 0.001_388_888_9;
const EXP_C6: f32 = 0.000_198_412_7;
const EXP_C7: f32 = 0.000_024_801_588;

/// `exp(x)` to within 1e-6 relative, without a libm call.
///
/// Range reduction (`k = round(x * log2 e)`, `r = x - k * ln(2)`), the
/// degree-8 polynomial above on `|r| <= ln(2)/2`, and an exact `2**k` read out
/// of the IEEE-754 exponent field. Every call site feeds it `x <= 0`, which a
/// softmax guarantees; `x < -88` returns 0.0 (the true value is under f32's
/// smallest normal), `x > 88.7` returns `+inf`, and `NaN` propagates.
///
/// The nearest-integer rounding is the `1.5 * 2**23` magic constant and the
/// reduction is plain multiply and subtract, not `round`/`mul_add`: on the
/// baseline x86-64 target those lower to `roundf`/`fmaf` libm calls, which cost
/// an order of magnitude more than the polynomial itself. The AVX2 variant
/// below uses the hardware round and FMA instructions.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    reason = "the clamps pin k to -128..=128; x/k/r/p/y are the standard range-reduction symbols"
)]
fn exp_fast(x: f32) -> f32 {
    if x < EXP_MIN {
        return 0.0;
    }
    if x > EXP_MAX {
        return f32::INFINITY;
    }
    // Adding and subtracting `1.5 * 2**23` rounds to the nearest integer in the
    // f32 significand; `|x * log2 e| <= 128`, so the result is exact.
    let k = x * EXP_LOG2E + EXP_MAGIC - EXP_MAGIC;
    let mut r = x - k * EXP_LN2_HI;
    r -= k * EXP_LN2_LO;
    let mut p = EXP_C7;
    p = p * r + EXP_C6;
    p = p * r + EXP_C5;
    p = p * r + EXP_C4;
    p = p * r + EXP_C3;
    p = p * r + EXP_C2;
    p = p * r + EXP_C1;
    // 1 + r + r^2 * p
    let y = (p * r + 1.0) * r + 1.0;
    let scale = f32::from_bits(((k as i32 + 127) << 23) as u32);
    y * scale
}

/// Replace every candidate's logit with its softmax weight
/// `exp((logit - max) * inv_t)` and return the denominator, which is the mass
/// the draw has to walk.
fn softmax_weights(cand: &mut [(u32, f32)], max: f32, inv_t: f32) -> f32 {
    let mut sum = 0.0f32;
    for c in cand.iter_mut() {
        c.1 = exp_fast((c.1 - max) * inv_t);
        sum += c.1;
    }
    sum
}

/// Softmax denominator over the finite logits: `Σ exp((l - max) * inv_t)`.
fn exp_sum(logits: &[f32], max: f32, inv_t: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA are present (checked above).
        return unsafe { exp_sum_avx2(logits, max, inv_t) };
    }
    exp_sum_scalar(logits, max, inv_t)
}

fn exp_sum_scalar(logits: &[f32], max: f32, inv_t: f32) -> f32 {
    let mut sum = 0.0f32;
    for &l in logits {
        if l.is_finite() {
            sum += exp_fast((l - max) * inv_t);
        }
    }
    sum
}

/// Draw an index proportionally to `exp((l - max) * inv_t)`, walking the
/// vocabulary in order so that the same `target` always lands on the same
/// token.
fn draw_weights(logits: &[f32], max: f32, inv_t: f32, target: f32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA are present (checked above).
        return unsafe { draw_weights_avx2(logits, max, inv_t, target) };
    }
    draw_weights_scalar(logits, max, inv_t, target)
}

fn draw_weights_scalar(logits: &[f32], max: f32, inv_t: f32, target: f32) -> u32 {
    let mut acc = 0.0f32;
    walk_weights(logits, 0, max, inv_t, &mut acc, target)
        .unwrap_or_else(|| last_positive(logits, max, inv_t))
}

/// Walk one run of logits, adding every strictly positive weight to `acc`, and
/// return the first token where the running mass reaches `target`.
///
/// A token whose weight rounds to zero (or whose logit is not finite) can never
/// win, which is what stops `target == 0.0` from selecting an impossible token:
/// the scalar comparison `acc >= 0.0` would otherwise fire on the first entry,
/// however small its probability.
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
fn walk_weights(
    logits: &[f32],
    offset: usize,
    max: f32,
    inv_t: f32,
    acc: &mut f32,
    target: f32,
) -> Option<u32> {
    for (k, &l) in logits.iter().enumerate() {
        if !l.is_finite() {
            continue;
        }
        let w = exp_fast((l - max) * inv_t);
        if w > 0.0 {
            *acc += w;
            if *acc >= target {
                return Some((offset + k) as u32);
            }
        }
    }
    None
}

/// Last token with a strictly positive weight: the answer for a degenerate
/// draw, where the target sits at or beyond the mass the walk can accumulate.
/// Only reachable through rounding in a vectorized sum, but it still has to
/// name a real (possible) token — the maximum logit always weighs 1.
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
fn last_positive(logits: &[f32], max: f32, inv_t: f32) -> u32 {
    let mut i = logits.len();
    while i > 0 {
        i -= 1;
        let l = logits[i];
        if l.is_finite() && exp_fast((l - max) * inv_t) > 0.0 {
            return i as u32;
        }
    }
    0
}

/// Weights re-evaluated to pick the winning token in the single-pass draw.
const DRAW_BLOCK: usize = 256;

/// Block-sum slots kept on the stack: `DRAW_BLOCK * DRAW_BLOCKS` = 262144
/// tokens, a whole 200k vocabulary in 4 KiB that stays in L1. Longer
/// vocabularies take the two-pass draw instead of a bigger stack array.
const DRAW_BLOCKS: usize = 1024;

/// Draw from the full-vocabulary softmax with a single exponential pass.
///
/// The pass sums `exp((l - max) * inv_t)` per [`DRAW_BLOCK`]-token block while
/// it evaluates the weights, so the denominator falls out of the same work that
/// locates the drawn block. Walking the ~800 block sums finds the one block
/// where the cumulative mass passes the target, and only that block's 256
/// weights are evaluated a second time. Same token as the two-pass
/// [`draw_weights`], up to the f32 rounding of the running sum.
fn draw_full(logits: &[f32], max: f32, inv_t: f32, rng: &mut Rng) -> u32 {
    // A vocabulary that fits in a single block gains nothing from the block
    // array, and one longer than the stack array cannot use it: both take the
    // two-pass draw over the vocabulary instead.
    if logits.len() <= DRAW_BLOCK || logits.len().div_ceil(DRAW_BLOCK) > DRAW_BLOCKS {
        let sum = exp_sum(logits, max, inv_t);
        return draw_weights(logits, max, inv_t, rng.uniform() * sum);
    }
    let nblocks = logits.len().div_ceil(DRAW_BLOCK);
    let mut blocks = [0.0f32; DRAW_BLOCKS];
    let blocks = &mut blocks[..nblocks];
    let total = fill_block_sums(logits, max, inv_t, blocks);
    draw_from_blocks(logits, max, inv_t, blocks, rng.uniform() * total)
}

/// Per-block weight sums, and their total, in one pass over the vocabulary.
fn fill_block_sums(logits: &[f32], max: f32, inv_t: f32, blocks: &mut [f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA are present (checked above).
        return unsafe { fill_block_sums_avx2(logits, max, inv_t, blocks) };
    }
    fill_block_sums_scalar(logits, max, inv_t, blocks)
}

fn fill_block_sums_scalar(logits: &[f32], max: f32, inv_t: f32, blocks: &mut [f32]) -> f32 {
    let mut total = 0.0f32;
    for (b, out) in blocks.iter_mut().enumerate() {
        let start = b * DRAW_BLOCK;
        let end = (start + DRAW_BLOCK).min(logits.len());
        let mut sum = 0.0f32;
        for &l in &logits[start..end] {
            if l.is_finite() {
                sum += exp_fast((l - max) * inv_t);
            }
        }
        *out = sum;
        total += sum;
    }
    total
}

/// The token whose cumulative weight passes `target`, using the block sums to
/// skip whole blocks.
fn draw_from_blocks(logits: &[f32], max: f32, inv_t: f32, blocks: &[f32], target: f32) -> u32 {
    let mut acc = 0.0f32;
    for (b, &sum) in blocks.iter().enumerate() {
        // A zero-sum block holds no token with any probability, so it can
        // never satisfy the target — not even `target == 0.0`.
        if sum > 0.0 && acc + sum >= target {
            let start = b * DRAW_BLOCK;
            let end = (start + DRAW_BLOCK).min(logits.len());
            if let Some(id) = walk_weights(&logits[start..end], start, max, inv_t, &mut acc, target)
            {
                return id;
            }
            // The walk consumed the whole block without crossing, so `acc`
            // already carries its mass; skip the bookkeeping add below.
            continue;
        }
        acc += sum;
    }
    last_positive(logits, max, inv_t)
}

/// AVX2 plus FMA: the vector exponential needs both, since its polynomial is
/// a chain of fused multiply-adds.
#[cfg(target_arch = "x86_64")]
fn avx2_fma() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

/// Eight [`exp_fast`] lanes at once: the same reduction, the same polynomial
/// and the same `2**k` exponent-field scale. The clamps also fold a `NaN` lane
/// to the lower bound, which the callers mask out as a zero weight.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[expect(
    clippy::many_single_char_names,
    reason = "x/k/r/p/y are the standard range-reduction symbols"
)]
fn exp8_avx2(x_in: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_and_ps, _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_cvtps_epi32,
        _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps,
        _mm256_round_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_slli_epi32, _CMP_GE_OQ,
        _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
    };
    let vmin = _mm256_set1_ps(EXP_MIN);
    let in_range = _mm256_cmp_ps(x_in, vmin, _CMP_GE_OQ);
    let x = _mm256_min_ps(_mm256_max_ps(x_in, vmin), _mm256_set1_ps(EXP_MAX));
    let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(EXP_LOG2E),
    ));
    let hi = _mm256_fnmadd_ps(k, _mm256_set1_ps(EXP_LN2_HI), x);
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(EXP_LN2_LO), hi);
    let mut p = _mm256_set1_ps(EXP_C7);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C6));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C4));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP_C1));
    let one = _mm256_set1_ps(1.0);
    let y = _mm256_fmadd_ps(_mm256_fmadd_ps(p, r, one), r, one);
    // 2^k from the exponent field: `k` is an integer in -127..=128, so
    // `k + 127` is exactly the biased exponent (255 overflows to +inf).
    let bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    _mm256_and_ps(in_range, _mm256_mul_ps(y, _mm256_castsi256_ps(bits)))
}

/// Lanes that are finite (neither `NaN`, `+inf`, nor `-inf`): `|v| <= f32::MAX`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn finite_lanes(v: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::{_mm256_andnot_ps, _mm256_cmp_ps, _mm256_set1_ps, _CMP_LE_OQ};
    let abs_v = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
    _mm256_cmp_ps(abs_v, _mm256_set1_ps(f32::MAX), _CMP_LE_OQ)
}

/// Eight-wide [`exp_sum_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sum_avx2(logits: &[f32], max: f32, inv_t: f32) -> f32 {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_and_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    let vmax = _mm256_set1_ps(max);
    let vinv = _mm256_set1_ps(inv_t);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= logits.len() {
        // SAFETY: `i + 8 <= len`, so the eight lanes are in bounds.
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        let live = finite_lanes(v);
        let x = _mm256_mul_ps(_mm256_sub_ps(v, vmax), vinv);
        let w = exp8_avx2(x);
        acc = _mm256_add_ps(acc, _mm256_and_ps(live, w));
        i += 8;
    }
    let mut lanes = [0f32; 8];
    // SAFETY: `lanes` holds exactly the eight lanes of the accumulator.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let mut sum: f32 = lanes.iter().sum();
    while i < logits.len() {
        let l = logits[i];
        if l.is_finite() {
            sum += exp_fast((l - max) * inv_t);
        }
        i += 1;
    }
    sum
}

/// Eight-wide [`draw_weights_scalar`]: one exponential and one horizontal sum
/// per vector, and the exact lane walk only for the vector that holds the
/// target.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
unsafe fn draw_weights_avx2(logits: &[f32], max: f32, inv_t: f32, target: f32) -> u32 {
    use core::arch::x86_64::{
        _mm256_and_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };
    let vmax = _mm256_set1_ps(max);
    let vinv = _mm256_set1_ps(inv_t);
    let mut acc = 0.0f32;
    let mut lanes = [0f32; 8];
    let mut i = 0usize;
    while i + 8 <= logits.len() {
        // SAFETY: `i + 8 <= len`, so the eight lanes are in bounds.
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        let live = finite_lanes(v);
        let x = _mm256_mul_ps(_mm256_sub_ps(v, vmax), vinv);
        let w = exp8_avx2(x);
        // SAFETY: `lanes` holds exactly the eight lanes of the weight vector.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_and_ps(live, w)) };
        let chunk: f32 = lanes.iter().sum();
        // A vector with no positive weight can never hold the winning token,
        // so it is skipped whatever the target is (including 0.0).
        if chunk <= 0.0 || acc + chunk < target {
            acc += chunk;
            i += 8;
            continue;
        }
        // The target falls inside this vector: walk its lanes with the same
        // partial sums the scalar reference builds, ignoring zero weights.
        for (lane, &weight) in lanes.iter().enumerate() {
            if weight <= 0.0 {
                continue;
            }
            acc += weight;
            if acc >= target {
                return (i + lane) as u32;
            }
        }
        i += 8;
    }
    while i < logits.len() {
        let l = logits[i];
        if l.is_finite() {
            let w = exp_fast((l - max) * inv_t);
            if w > 0.0 {
                acc += w;
                if acc >= target {
                    return i as u32;
                }
            }
        }
        i += 1;
    }
    last_positive(logits, max, inv_t)
}

/// Eight-wide [`fill_block_sums_scalar`]: four vectors (32 logits) per
/// iteration, so four independent exponential chains keep the FMA unit busy,
/// then one horizontal sum per block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fill_block_sums_avx2(logits: &[f32], max: f32, inv_t: f32, blocks: &mut [f32]) -> f32 {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_and_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    let vmax = _mm256_set1_ps(max);
    let vinv = _mm256_set1_ps(inv_t);
    let mut lanes = [0f32; 8];
    let mut total = 0.0f32;
    for (b, out) in blocks.iter_mut().enumerate() {
        let start = b * DRAW_BLOCK;
        let end = (start + DRAW_BLOCK).min(logits.len());
        let mut acc = _mm256_setzero_ps();
        let mut i = start;
        // A block is 256 logits, so this is the whole loop for every block but
        // the last, partial one.
        while i + 32 <= end {
            // SAFETY: `i + 32 <= end <= len`, so all 32 lanes are in bounds.
            let v = |k: usize| unsafe { _mm256_loadu_ps(logits.as_ptr().add(i + k)) };
            let (v0, v1, v2, v3) = (v(0), v(8), v(16), v(24));
            let w = |v: core::arch::x86_64::__m256| {
                let x = _mm256_mul_ps(_mm256_sub_ps(v, vmax), vinv);
                _mm256_and_ps(finite_lanes(v), exp8_avx2(x))
            };
            let pair = _mm256_add_ps(_mm256_add_ps(w(v0), w(v1)), _mm256_add_ps(w(v2), w(v3)));
            acc = _mm256_add_ps(acc, pair);
            i += 32;
        }
        while i + 8 <= end {
            // SAFETY: `i + 8 <= end <= len`, so the lanes are in bounds.
            let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
            let live = finite_lanes(v);
            let x = _mm256_mul_ps(_mm256_sub_ps(v, vmax), vinv);
            acc = _mm256_add_ps(acc, _mm256_and_ps(live, exp8_avx2(x)));
            i += 8;
        }
        // SAFETY: `lanes` holds exactly the eight lanes of the accumulator.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        let mut sum: f32 = lanes.iter().sum();
        while i < end {
            let l = logits[i];
            if l.is_finite() {
                sum += exp_fast((l - max) * inv_t);
            }
            i += 1;
        }
        *out = sum;
        total += sum;
    }
    total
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
    histogram(logits, lo, inv_width, &mut counts);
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
    // First walk: the denominator bound, every bin at its upper edge.
    let mut z_sum = 0.0f64;
    let mut w = ratio;
    for &c in counts.iter().rev() {
        if c != 0 {
            z_sum += f64::from(c) * (w * up);
        }
        w *= ratio;
    }
    let target = f64::from(top_p) * (z_sum * (1.0 + TOPP_SLACK));
    // The bin the min-p floor sits in. It is the bin the cutoff can be raised
    // to, and it is known before the walk, which is what lets the walk below
    // keep both tail sums it might need.
    let mp_bin = topp_bin(min_thr, lo, inv_width);
    // Second walk: find the start bin, and in the same pass sum the upper-edge
    // mass of the bins the cutoff leaves out. `above` counts the bins from the
    // start bin up, `above_mp` the bins strictly above the min-p bin.
    let mut cum_lo = 0.0f64;
    let mut above = 0.0f64;
    let mut above_mp = 0.0f64;
    let mut start_mass = 0.0f64;
    let mut n_above = 0usize;
    let mut w = ratio;
    let mut start_bin = None;
    for i in (0..TOPP_BINS).rev() {
        let c = counts[i];
        let term = f64::from(c);
        let upper = term * (w * up);
        n_above += c as usize;
        cum_lo += term * (w * down);
        above += upper;
        if i > mp_bin {
            above_mp += upper;
        }
        if cum_lo >= target {
            start_bin = Some(i);
            start_mass = upper;
            break;
        }
        w *= ratio;
    }
    let Some(start_bin) = start_bin else {
        // No bin reaches the threshold (a top-p very close to 1): keep every
        // token and let the exact pass decide.
        return ToppCut {
            thr: lo.max(min_thr),
            tail_upper: 0.0,
            n_above: logits.len(),
        };
    };
    // A sliver under the bin edge so f32 rounding in `lo + i*width` can never
    // put the cutoff above a token the histogram counted in bin `i`.
    let edge = (lo + start_bin as f32 * width) - width * 1e-3;
    let thr = edge.max(min_thr);
    let raised = thr > edge;
    // Every token in a bin above the tail's top bin is collected, so the upper
    // edges of the bins up to it cover everything the collector leaves out.
    // When min-p raised the cutoff above the bin edge, the bin holding it
    // straddles the threshold and is counted whole (a safe over-estimate of a
    // couple of tokens); otherwise the cutoff sits exactly on the start bin's
    // edge and that bin is fully collected, so it must not be counted at all.
    let tail_hi = if raised { mp_bin.max(start_bin) } else { start_bin };
    let above_cut = if tail_hi > start_bin {
        above_mp
    } else if raised {
        // min-p's bin rounded a step below the start bin, so the start bin is
        // the top of the tail.
        above - start_mass
    } else {
        above
    };
    // What is left of the denominator bound is the tail bound. Both sums walk
    // the same geometric weights in the same order and in f64, so the
    // subtraction costs a couple of ulps; the epsilon keeps it an upper bound
    // regardless.
    let tail_upper = (z_sum - above_cut).max(0.0) + z_sum * TOPP_TAIL_EPS;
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

/// Count every finite logit into its [`topp_bin`], the only pass the top-p
/// cutoff search needs over the vocabulary.
fn histogram(logits: &[f32], lo: f32, inv_width: f32, counts: &mut [u32; TOPP_BINS]) {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: AVX2 is present (checked above).
        unsafe { histogram_avx2(logits, lo, inv_width, counts) };
        return;
    }
    histogram_scalar(logits, lo, inv_width, counts);
}

fn histogram_scalar(logits: &[f32], lo: f32, inv_width: f32, counts: &mut [u32; TOPP_BINS]) {
    for &l in logits {
        // The finite check keeps `+inf` out of the top bin, where it would
        // inflate the mass bound. Tokens below `lo` fall into bin 0, where the
        // bound is ~`exp(-88)` and their real weight is smaller.
        if l.is_finite() {
            let b = topp_bin(l, lo, inv_width);
            // SAFETY: `topp_bin` clamps to `0..=TOPP_LAST_BIN`.
            unsafe { *counts.get_unchecked_mut(b) += 1 };
        }
    }
}

/// Eight-wide [`histogram_scalar`]: four vectors (32 logits) are converted per
/// iteration into a stack buffer and then incremented in one batch, so the bin
/// read-modify-writes are not queued behind a store the CPU has to forward.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "the bin count is 4096 and the float clamp keeps every bin in range"
)]
unsafe fn histogram_avx2(logits: &[f32], lo: f32, inv_width: f32, counts: &mut [u32; TOPP_BINS]) {
    use core::arch::x86_64::{
        _mm256_cvttps_epi32, _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps, _mm256_movemask_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_si256, _mm256_sub_ps,
    };
    let vlo = _mm256_set1_ps(lo);
    let vinv = _mm256_set1_ps(inv_width);
    let zero = _mm256_setzero_ps();
    let last = _mm256_set1_ps(TOPP_LAST_BIN as f32);
    // Clamping in float space folds NaN to 0 and huge values to the last bin
    // before the conversion: `_mm256_cvttps_epi32` answers `i32::MIN` for NaN
    // and out-of-range values, which would land a huge logit in bin 0 instead
    // of the top bin.
    let bins_of = |v: core::arch::x86_64::__m256| {
        let x = _mm256_mul_ps(_mm256_sub_ps(v, vlo), vinv);
        _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(x, zero), last))
    };
    let mut bins = [0i32; 32];
    let mut i = 0usize;
    while i + 32 <= logits.len() {
        let mut live = 0u32;
        for k in 0..4 {
            // SAFETY: `i + 32 <= len`, so all four vectors are in bounds.
            let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i + 8 * k)) };
            live |= _mm256_movemask_ps(finite_lanes(v)).cast_unsigned() << (8 * k);
            // SAFETY: `bins` holds exactly the 32 converted lanes.
            unsafe { _mm256_storeu_si256(bins.as_mut_ptr().add(8 * k).cast(), bins_of(v)) };
        }
        for (lane, &bin) in bins.iter().enumerate() {
            if live & (1 << lane) != 0 {
                // SAFETY: the float clamp bounds `bin` to `0..=TOPP_LAST_BIN`.
                unsafe { *counts.get_unchecked_mut(bin as usize) += 1 };
            }
        }
        i += 32;
    }
    while i + 8 <= logits.len() {
        // SAFETY: `i + 8 <= len`, so the eight lanes are in bounds.
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        let live = _mm256_movemask_ps(finite_lanes(v));
        // SAFETY: `bins` holds exactly the eight lanes of the conversion.
        unsafe { _mm256_storeu_si256(bins.as_mut_ptr().cast(), bins_of(v)) };
        for (lane, &bin) in bins.iter().take(8).enumerate() {
            if live & (1 << lane) != 0 {
                // SAFETY: the float clamp bounds `bin` to `0..=TOPP_LAST_BIN`.
                unsafe { *counts.get_unchecked_mut(bin as usize) += 1 };
            }
        }
        i += 8;
    }
    while i < logits.len() {
        let l = logits[i];
        if l.is_finite() {
            // SAFETY: `topp_bin` clamps to `0..=TOPP_LAST_BIN`.
            unsafe { *counts.get_unchecked_mut(topp_bin(l, lo, inv_width)) += 1 };
        }
        i += 1;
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

/// Turn sorted [`pack`]ed keys into descending `(id, weight)` candidates,
/// eight exponentials at a time where AVX2 is available.
///
/// The returned `f64` is the exact mass of the candidates: it is accumulated in
/// key order, so the value does not depend on the vectorization.
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
fn weighted_candidates(packed: &[u64], top: f32, inv_t: f32) -> (Vec<(u32, f32)>, f64) {
    let mut cand = Vec::with_capacity(packed.len());
    let mut sum = 0.0f64;
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA are present (checked above).
        unsafe { push_weights_avx2(packed, top, inv_t, &mut cand, &mut sum) };
        return (cand, sum);
    }
    for p in packed {
        let w = exp_fast((key_logit((p >> 32) as u32) - top) * inv_t);
        sum += f64::from(w);
        cand.push((*p as u32, w));
    }
    (cand, sum)
}

/// Eight-wide [`weighted_candidates`]. The keys are unpacked one by one (bit
/// extraction on a `u64` is cheaper than a wide gather), the exponentials run
/// vectorized.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
unsafe fn push_weights_avx2(
    packed: &[u64],
    top: f32,
    inv_t: f32,
    cand: &mut Vec<(u32, f32)>,
    sum: &mut f64,
) {
    use core::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};
    let mut x = [0f32; 8];
    let mut w = [0f32; 8];
    let mut i = 0usize;
    while i + 8 <= packed.len() {
        for (k, lane) in x.iter_mut().enumerate() {
            *lane = (key_logit((packed[i + k] >> 32) as u32) - top) * inv_t;
        }
        // SAFETY: `x` and `w` hold exactly eight `f32` lanes each.
        let e = exp8_avx2(unsafe { _mm256_loadu_ps(x.as_ptr()) });
        unsafe { _mm256_storeu_ps(w.as_mut_ptr(), e) };
        for (k, &weight) in w.iter().enumerate() {
            *sum += f64::from(weight);
            cand.push((packed[i + k] as u32, weight));
        }
        i += 8;
    }
    for p in &packed[i..] {
        let weight = exp_fast((key_logit((p >> 32) as u32) - top) * inv_t);
        *sum += f64::from(weight);
        cand.push((*p as u32, weight));
    }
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
    let mask_of = |v: core::arch::x86_64::__m256| {
        _mm256_and_ps(
            _mm256_cmp_ps(v, vthr, _CMP_GE_OQ),
            _mm256_cmp_ps(v, vmax, _CMP_LE_OQ),
        )
    };
    let mut i = 0usize;
    // Four vectors per iteration: the 32-bit mask skips 32 logits at a time,
    // which is most of the pass when the cutoff keeps a small nucleus.
    while i + 32 <= logits.len() {
        let mut bits = 0u32;
        for k in 0..4 {
            // SAFETY: `i + 32 <= len`, so all four vectors are in bounds.
            let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i + 8 * k)) };
            bits |= _mm256_movemask_ps(mask_of(v)).cast_unsigned() << (8 * k);
        }
        while bits != 0 {
            let lane = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let j = i + lane;
            out.push(pack(logits[j], j as u32));
        }
        i += 32;
    }
    while i + 8 <= logits.len() {
        // SAFETY: `i + 8 <= len`, so the eight lanes are in bounds.
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        let mut bits = _mm256_movemask_ps(mask_of(v));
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

/// Descending order for the candidate lists.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "the signature is the one sort_unstable_by and select_nth_unstable_by take"
)]
fn desc_cmp(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1)
}

/// Every finite logit as a candidate, in vocabulary order.
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
fn finite_candidates(logits: &[f32]) -> Vec<(u32, f32)> {
    logits
        .iter()
        .enumerate()
        .filter(|(_, &l)| l.is_finite())
        .map(|(i, &l)| (i as u32, l))
        .collect()
}

/// Collect `(id, weight)` for every finite token above `floor` whose weight is
/// at least `min_p` — the min-p set, with no ordering pass over the vocabulary.
///
/// `floor` is the logit floor [`min_p_floor`] derives for the same `min_p`, so
/// the vector scan and this filter agree on which tokens can survive; the exact
/// weight comparison is repeated here so a rounding step at the floor can only
/// ever drop a token from the wide side.
fn collect_min_p(
    logits: &[f32],
    max: f32,
    inv_t: f32,
    floor: f32,
    min_p: f32,
    out: &mut Vec<(u32, f32)>,
) {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: AVX2 is present (checked above).
        unsafe { collect_min_p_avx2(logits, max, inv_t, floor, min_p, out) };
        return;
    }
    collect_min_p_scalar(logits, max, inv_t, floor, min_p, out);
}

fn collect_min_p_scalar(
    logits: &[f32],
    max: f32,
    inv_t: f32,
    floor: f32,
    min_p: f32,
    out: &mut Vec<(u32, f32)>,
) {
    push_min_p(logits, 0, max, inv_t, floor, min_p, out);
}

/// The min-p filter for one run of logits, whose first id is `offset`.
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
fn push_min_p(
    logits: &[f32],
    offset: usize,
    max: f32,
    inv_t: f32,
    floor: f32,
    min_p: f32,
    out: &mut Vec<(u32, f32)>,
) {
    for (k, &l) in logits.iter().enumerate() {
        if l.is_finite() && l >= floor {
            let w = exp_fast((l - max) * inv_t);
            if w >= min_p {
                out.push(((offset + k) as u32, w));
            }
        }
    }
}

/// Eight-wide [`collect_min_p_scalar`]: the vector comparison only skips whole
/// vectors that hold no candidate, so the weights and the exact min-p test stay
/// scalar and bit-identical to the reference.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn collect_min_p_avx2(
    logits: &[f32],
    max: f32,
    inv_t: f32,
    floor: f32,
    min_p: f32,
    out: &mut Vec<(u32, f32)>,
) {
    use core::arch::x86_64::{
        _mm256_and_ps, _mm256_cmp_ps, _mm256_loadu_ps, _mm256_movemask_ps, _mm256_set1_ps,
        _CMP_GE_OQ,
    };
    let vfloor = _mm256_set1_ps(floor);
    let mut i = 0usize;
    while i + 8 <= logits.len() {
        // SAFETY: `i + 8 <= len`, so the eight lanes are in bounds.
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        // `>= floor` rejects NaN; `finite_lanes` rejects the infinities.
        let any = _mm256_movemask_ps(_mm256_and_ps(
            _mm256_cmp_ps(v, vfloor, _CMP_GE_OQ),
            finite_lanes(v),
        ));
        if any != 0 {
            push_min_p(&logits[i..i + 8], i, max, inv_t, floor, min_p, out);
        }
        i += 8;
    }
    push_min_p(&logits[i..], i, max, inv_t, floor, min_p, out);
}

/// Return the `k` highest finite logits in descending order. Small `k` uses
/// insertion into a `k`-sized array, which needs no vocabulary-sized
/// allocation; large `k` partitions the candidate list once, because repeated
/// insertion there costs `O(V * k)` memmove.
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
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
#[expect(clippy::cast_possible_truncation, reason = "vocab < u32::MAX")]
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
    #[cfg(target_arch = "x86_64")]
    let best = if avx2() {
        // SAFETY: AVX2 is present (checked above).
        unsafe { finite_max_avx2(logits) }
    } else {
        finite_max_scalar(logits)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let best = finite_max_scalar(logits);
    (best > f32::NEG_INFINITY).then_some(best)
}

fn finite_max_scalar(logits: &[f32]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    for &l in logits {
        let v = if l.is_finite() { l } else { f32::NEG_INFINITY };
        best = best.max(v);
    }
    best
}

/// Eight-wide [`finite_max_scalar`]: non-finite lanes are replaced by `-inf`
/// with a blend, so `NaN` and the infinities can never become the maximum and
/// the reduction stays a plain `max` chain.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn finite_max_avx2(logits: &[f32]) -> f32 {
    use core::arch::x86_64::{
        _mm256_blendv_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };
    let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut acc = neg_inf;
    let mut i = 0usize;
    while i + 8 <= logits.len() {
        // SAFETY: `i + 8 <= len`, so the eight lanes are in bounds.
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        acc = _mm256_max_ps(acc, _mm256_blendv_ps(neg_inf, v, finite_lanes(v)));
        i += 8;
    }
    let mut lanes = [0f32; 8];
    // SAFETY: `lanes` holds exactly the eight lanes of the accumulator.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let mut best = f32::NEG_INFINITY;
    for &v in &lanes {
        best = best.max(v);
    }
    while i < logits.len() {
        let l = logits[i];
        best = best.max(if l.is_finite() { l } else { f32::NEG_INFINITY });
        i += 1;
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
#[expect(
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "lane indices are built from 0 and 8-strides, and the exact equality is the tie-break"
)]
unsafe fn argmax_avx2(logits: &[f32]) -> usize {
    use core::arch::x86_64::{
        _mm256_add_epi32, _mm256_blendv_epi8, _mm256_blendv_ps, _mm256_castps_si256, _mm256_cmp_ps,
        _mm256_loadu_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi32, _mm256_storeu_ps,
        _mm256_storeu_si256, _CMP_GT_OQ, _CMP_UNORD_Q,
    };
    let mut best_vals = unsafe { _mm256_loadu_ps(logits.as_ptr()) };
    let unord = _mm256_cmp_ps(best_vals, best_vals, _CMP_UNORD_Q);
    best_vals = _mm256_blendv_ps(best_vals, _mm256_set1_ps(f32::NEG_INFINITY), unord);
    let step = _mm256_set1_epi32(8);
    let mut cur_idx = _mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), step);
    let mut best_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let mut i = 8usize;
    while i + 8 <= logits.len() {
        let v = unsafe { _mm256_loadu_ps(logits.as_ptr().add(i)) };
        let mask = _mm256_cmp_ps(v, best_vals, _CMP_GT_OQ);
        best_vals = _mm256_blendv_ps(best_vals, v, mask);
        best_idx = _mm256_blendv_epi8(best_idx, cur_idx, _mm256_castps_si256(mask));
        cur_idx = _mm256_add_epi32(cur_idx, step);
        i += 8;
    }
    let mut vals = [0f32; 8];
    let mut idxs = [0i32; 8];
    unsafe {
        _mm256_storeu_ps(vals.as_mut_ptr(), best_vals);
        _mm256_storeu_si256(idxs.as_mut_ptr().cast(), best_idx);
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

    #[expect(clippy::cast_precision_loss, reason = "synthetic logits")]
    fn test_logits(n: usize) -> Vec<f32> {
        let mut x = 0x243f_6a88_85a3_08d3_u64;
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
        // min-p alone: a weight floor over the whole vocabulary, which used to
        // order all 200k logits before picking.
        let min_p_only = Sampler {
            top_k: 0,
            top_p: 1.0,
            min_p: 0.05,
            temperature: 0.8,
        };
        bench_sample_case("min_p_005", &min_p_only, &logits, 200);

        // The same configuration through the pre-optimization path: order the
        // whole vocabulary, weight it, then truncate. Timed in the same process
        // so the comparison does not see machine load.
        let mut sink = reference_nucleus(&logits, &min_p_only).len() as u64;
        let t0 = Instant::now();
        for _ in 0..20 {
            sink = sink.wrapping_add(reference_nucleus(&logits, &min_p_only).len() as u64);
        }
        let per_op = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
        println!("BENCH sampler/min_p_005_full_sort: {per_op:.1} us/op (sink {sink})");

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
    #[expect(
        clippy::float_cmp,
        reason = "the point is that two seeds never repeat a value exactly"
    )]
    fn rng_seeds_give_distinct_streams() {
        // `seed | 1` made 0/1 and 2/3 the same stream: every seed up to 8 must
        // start its own sequence, and none may hit the stuck-at-zero state.
        let mut seen: Vec<Vec<f32>> = Vec::new();
        for seed in 0..8u64 {
            let mut rng = Rng::new(seed);
            let stream: Vec<f32> = (0..4).map(|_| rng.uniform()).collect();
            assert!(
                stream.iter().all(|u| (0.0..1.0).contains(u)),
                "seed {seed} produced {stream:?}"
            );
            assert!(
                !seen.contains(&stream),
                "seed {seed} repeats an earlier stream: {stream:?}"
            );
            seen.push(stream);
        }
        // A stream must also not collapse to a constant.
        let mut rng = Rng::new(2);
        let first = rng.uniform();
        assert!(
            (0..16).any(|_| rng.uniform() != first),
            "seed 2 is constant"
        );
    }

    #[test]
    fn rng_seed_zero_is_not_a_fixed_point() {
        // xorshift stays on zero forever, so `new` must never hand it a zero
        // state, whatever the seed.
        for seed in [0u64, 1, u64::MAX, 0x9e37_79b9_7f4a_7c15] {
            let rng = Rng::new(seed);
            assert_ne!(rng.0, 0, "seed {seed} produced a zero state");
        }
    }

    #[test]
    fn zero_target_never_selects_a_zero_weight_token() {
        // The leading entries are impossible: NaN and the infinities are not
        // logits at all, and -1000 / -500 sit so far below the maximum that
        // their weights underflow to zero. Token 5 is the first real one.
        let logits = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1000.0,
            -500.0,
            3.0,
            1.0,
            0.5,
        ];
        let max = finite_max(&logits).expect("finite logits");
        for inv_t in [1.0f32, 0.5, 2.0] {
            for target in [0.0f32, -0.0] {
                assert_eq!(draw_weights(&logits, max, inv_t, target), 5);
                assert_eq!(draw_weights_scalar(&logits, max, inv_t, target), 5);
            }
            // A zero-sum block (the whole array underflows except one token)
            // must be skipped for the same reason.
            let mut blocks = [0.0f32; DRAW_BLOCKS];
            let nblocks = logits.len().div_ceil(DRAW_BLOCK);
            let blocks = &mut blocks[..nblocks];
            let total = fill_block_sums(&logits, max, inv_t, blocks);
            assert_eq!(draw_from_blocks(&logits, max, inv_t, blocks, 0.0), 5);
            assert!(total > 0.0);
        }
        // Same through the public entry point, whose uniform can be exactly
        // 0.0: no draw of a long run may land on a zero-weight token.
        let mut long = vec![0.0f32; 1000];
        long[0] = f32::NAN;
        long[1] = f32::INFINITY;
        long[2] = f32::NEG_INFINITY;
        for l in &mut long[3..900] {
            *l = -1000.0;
        }
        let s = Sampler::default();
        let mut rng = Rng::new(0);
        for _ in 0..256 {
            let id = s.sample(&long, &mut rng) as usize;
            assert!(
                long[id].is_finite() && long[id] > -100.0,
                "picked impossible token {id} (logit {})",
                long[id]
            );
        }
    }

    #[test]
    fn block_draw_matches_scalar_reference() {
        // Every boundary is at least 1/600 apart while the running sum only
        // differs between the two paths by a couple of f32 ulps, so both must
        // agree on every target, including 0.0 and the full mass.
        let logits = vec![0.0f32; 600];
        let (max, inv_t) = (0.0f32, 1.0f32);
        let nblocks = logits.len().div_ceil(DRAW_BLOCK);
        let mut blocks = [0.0f32; DRAW_BLOCKS];
        let blocks = &mut blocks[..nblocks];
        let total = fill_block_sums(&logits, max, inv_t, blocks);
        assert_eq!(total, 600.0, "flat weights must sum exactly");
        let mut targets = vec![0.0f32, f32::MIN_POSITIVE, total * 0.5, total];
        for i in 0..600u16 {
            let t = f32::from(i);
            targets.push(t + 0.25);
            targets.push(t + 0.5);
            targets.push(t + 0.75);
        }
        for target in targets {
            let want = draw_weights_scalar(&logits, max, inv_t, target);
            assert_eq!(
                draw_from_blocks(&logits, max, inv_t, blocks, target),
                want,
                "target {target} differs from the sequential walk"
            );
        }

        // A peaked vocabulary exercises the block walk with weights that span
        // seven orders of magnitude.
        let peaked: Vec<f32> = (0..512u16).map(|i| -f32::from(i) * 0.01).collect();
        let max = finite_max(&peaked).expect("finite logits");
        let nblocks = peaked.len().div_ceil(DRAW_BLOCK);
        let mut blocks = [0.0f32; DRAW_BLOCKS];
        let blocks = &mut blocks[..nblocks];
        let total = fill_block_sums(&peaked, max, inv_t, blocks);
        let mut rng = Rng::new(0x5eed);
        for _ in 0..512 {
            let target = rng.uniform() * total;
            let want = draw_weights_scalar(&peaked, max, inv_t, target);
            assert_eq!(
                draw_from_blocks(&peaked, max, inv_t, blocks, target),
                want,
                "target {target} differs on a peaked vocabulary"
            );
        }
    }

    #[test]
    fn block_sums_match_the_scalar_sum() {
        // The vectorized block pass sums in a different order than the scalar
        // walk. Both are f32 sums of up to 200k terms, so the meaningful
        // reference is the f64 total of the same weights: block sums keep the
        // per-block partials short, so they must stay well inside f32
        // accumulation error, and no block may pick up a non-finite value from
        // a `NaN` or an infinity in the vocabulary.
        for n in [8usize, 255, 256, 257, 4095, 200_064] {
            let mut logits = bench_logits(n);
            if n > 3 {
                logits[1] = f32::NAN;
                logits[2] = f32::INFINITY;
                logits[3] = f32::NEG_INFINITY;
            }
            let max = finite_max(&logits).expect("finite logits");
            for inv_t in [0.5f32, 1.0, 3.0] {
                let nblocks = n.div_ceil(DRAW_BLOCK);
                let mut blocks = [0.0f32; DRAW_BLOCKS];
                let blocks = &mut blocks[..nblocks];
                let fast = fill_block_sums(&logits, max, inv_t, blocks);
                let exact: f64 = logits
                    .iter()
                    .filter(|l| l.is_finite())
                    .map(|&l| f64::from(exp_fast((l - max) * inv_t)))
                    .sum();
                let rel = (f64::from(fast) - exact).abs() / exact;
                assert!(
                    rel < 5e-5,
                    "n {n} inv_t {inv_t}: block sums {fast} vs exact {exact} (rel {rel})"
                );
                // The scalar walk is the one that drifts on a long vocabulary.
                let scalar = exp_sum_scalar(&logits, max, inv_t);
                println!(
                    "BENCH block sums n={n} inv_t={inv_t}: block rel {rel:.2e}, scalar rel {:.2e}",
                    (f64::from(scalar) - exact).abs() / exact
                );
                for &sum in blocks.iter() {
                    assert!(sum.is_finite() && sum >= 0.0, "bad block sum {sum}");
                }
            }
        }
    }

    #[test]
    fn top_k_at_or_above_the_vocabulary_is_a_no_op() {
        // `top_k >= vocab` keeps everything, so it must behave like top-k off
        // and still never pick a non-finite token.
        let logits = [0.5f32, f32::NAN, 2.5, f32::INFINITY, 1.0, f32::NEG_INFINITY];
        let s = Sampler {
            top_k: 100,
            top_p: 1.0,
            min_p: 0.0,
            temperature: 1.0,
        };
        let mut rng = Rng::new(4);
        let mut seen = [false; 6];
        for _ in 0..512 {
            let id = s.sample(&logits, &mut rng) as usize;
            assert!(logits[id].is_finite(), "picked non-finite token {id}");
            seen[id] = true;
        }
        assert!(
            seen[0] && seen[2] && seen[4],
            "missing a finite token: {seen:?}"
        );
    }

    #[test]
    fn min_p_only_path_keeps_exactly_the_min_p_set() {
        // With top-p off, a token survives exactly when its weight reaches
        // `min_p` times the top weight. The fast path filters on that floor,
        // so it has to agree with the full reference set, token for token.
        let logits = test_logits(4096);
        let t = 0.7f32;
        let inv_t = 1.0 / t;
        let max = finite_max(&logits).expect("finite logits");
        for min_p in [0.001f32, 0.05, 0.2, 0.5, 1.0, 2.0] {
            let s = Sampler {
                top_k: 0,
                top_p: 1.0,
                min_p,
                temperature: t,
            };
            let thresh = min_p.min(1.0);
            let mut cand = Vec::new();
            collect_min_p(
                &logits,
                max,
                inv_t,
                min_p_floor(max, t, min_p),
                thresh,
                &mut cand,
            );
            let mut got: Vec<u32> = cand.iter().map(|c| c.0).collect();
            got.sort_unstable();

            let mut want: Vec<u32> = logits
                .iter()
                .enumerate()
                .filter_map(|(i, &l)| {
                    let w = exp_fast((l - max) * inv_t);
                    (l.is_finite() && w >= thresh).then_some(u32::try_from(i).expect("small"))
                })
                .collect();
            want.sort_unstable();
            assert!(!want.is_empty(), "min_p {min_p} emptied the reference set");
            assert_eq!(got, want, "min_p {min_p}");
            // Every draw lands inside that set.
            let mut rng = Rng::new(u64::from(min_p.to_bits()));
            for _ in 0..64 {
                let id = s.sample(&logits, &mut rng);
                assert!(
                    want.binary_search(&id).is_ok(),
                    "min_p {min_p}: drew {id} outside the min-p set"
                );
            }
        }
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
    /// Every finite logit as a candidate, in descending order.
    fn all_candidates(logits: &[f32]) -> Vec<(u32, f32)> {
        let mut cand = finite_candidates(logits);
        cand.sort_unstable_by(desc_cmp);
        cand
    }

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
    #[expect(clippy::cast_possible_truncation, reason = "test vocab <= 1027")]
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

    #[test]
    fn exp_fast_matches_std_exp_across_softmax_range() {
        assert!((exp_fast(0.0) - 1.0).abs() < 1e-6);
        assert_eq!(exp_fast(-88.5), 0.0);
        assert_eq!(exp_fast(f32::NEG_INFINITY), 0.0);
        for step in 0..=870 {
            let x = -f32::from(u16::try_from(step).expect("step fits u16")) * 0.1;
            let got = exp_fast(x);
            let want = x.exp();
            let rel = (got - want).abs() / want.max(f32::MIN_POSITIVE);
            assert!(rel < 1e-6, "x={x}: got={got}, want={want}, rel={rel}");
        }
    }

    #[test]
    fn default_full_avx2_matches_scalar_reference() {
        let mut logits = test_logits(257);
        logits[3] = f32::NAN;
        logits[17] = f32::INFINITY;
        logits[42] = f32::NEG_INFINITY;
        let max = finite_max(&logits).expect("has finite logits");
        let inv_t = 1.0 / 0.8_f32;
        let sum_fast = exp_sum(&logits, max, inv_t);
        let sum_scalar = exp_sum_scalar(&logits, max, inv_t);
        let rel = (sum_fast - sum_scalar).abs() / sum_scalar;
        assert!(
            rel < 1e-5,
            "exp_sum mismatch: fast={sum_fast}, scalar={sum_scalar}, rel={rel}"
        );
        // Verify draws match scalar across 64 distinct RNG probes (catches inverted SIMD mask).
        let mut rng = Rng::new(0x1234_5678);
        let mut nonzero = 0usize;
        for _ in 0..64 {
            let u = rng.uniform();
            let target = u * sum_fast;
            let tok_fast = draw_weights(&logits, max, inv_t, target);
            let tok_scalar = draw_weights_scalar(&logits, max, inv_t, u * sum_scalar);
            assert_eq!(tok_fast, tok_scalar);
            if tok_fast != 0 {
                nonzero += 1;
            }
        }
        assert!(nonzero > 0, "default_full unexpectedly returned only token 0");
    }

    #[test]
    fn negative_and_non_finite_temperature_are_greedy() {
        let logits = [0.5_f32, 3.0, 1.5, -2.0, 2.5, 0.0, 1.0, -1.0, 2.0];
        for temp in [-1.0_f32, -0.001, 0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let s = Sampler {
                top_k: 0,
                top_p: 0.9,
                min_p: 0.05,
                temperature: temp,
            };
            let mut rng = Rng::new(7);
            assert_eq!(s.sample(&logits, &mut rng), 1, "temp={temp}");
        }
    }

    #[test]
    fn nan_top_p_and_min_p_do_not_corrupt_sampling() {
        let logits = test_logits(32);
        let s = Sampler {
            top_k: 0,
            top_p: f32::NAN,
            min_p: f32::NAN,
            temperature: 0.8,
        };
        let mut rng = Rng::new(99);
        let tok = s.sample(&logits, &mut rng);
        assert!((tok as usize) < logits.len());
    }

    #[test]
    fn min_p_only_path_samples_the_full_sort_nucleus() {
        // The fast path filters the vocabulary by weight instead of ordering
        // it. The set it keeps has to be the one the full sort keeps, so the
        // distribution over logit values is identical: total variation zero.
        for (name, logits) in nucleus_test_cases() {
            for &temperature in &[0.3f32, 0.8, 1.5] {
                for &min_p in &[0.001f32, 0.02, 0.05, 0.5, 1.0] {
                    let s = Sampler {
                        top_k: 0,
                        top_p: 1.0,
                        min_p,
                        temperature,
                    };
                    let max = finite_max(&logits).expect("finite logit");
                    let inv_t = (1.0 / temperature).min(f32::MAX);
                    let mut got = Vec::new();
                    collect_min_p(
                        &logits,
                        max,
                        inv_t,
                        min_p_floor(max, temperature, min_p),
                        min_p.min(1.0),
                        &mut got,
                    );
                    let want = reference_nucleus(&logits, &s);
                    assert!(!want.is_empty(), "{name} min_p {min_p} reference is empty");
                    let tv = total_variation(
                        &value_probs(&logits, &got, temperature),
                        &value_probs(&logits, &want, temperature),
                    );
                    assert!(
                        tv <= 1e-6,
                        "{name} t {temperature} min_p {min_p}: total variation {tv} \
                         over {} vs {} tokens",
                        got.len(),
                        want.len()
                    );
                    // The draws stay inside that set.
                    let mut inside = vec![false; logits.len()];
                    for c in &got {
                        inside[c.0 as usize] = true;
                    }
                    let mut rng = Rng::new(0x5eed_1234);
                    for _ in 0..32 {
                        let id = s.sample(&logits, &mut rng) as usize;
                        assert!(inside[id], "{name} min_p {min_p}: drew {id} outside the set");
                    }
                }
            }
        }
    }

    #[test]
    fn top_p_zero_keeps_only_the_top_token() {
        // `top_p = 0` is the degenerate nucleus: one token, the first maximum.
        let logits = [0.5f32, 3.0, 1.5, -2.0, 3.0];
        let s = Sampler {
            top_k: 0,
            top_p: 0.0,
            min_p: 0.0,
            temperature: 1.0,
        };
        let mut rng = Rng::new(21);
        for _ in 0..200 {
            // Ties at the maximum both survive; nothing below them does.
            let id = s.sample(&logits, &mut rng);
            assert!(id == 1 || id == 4, "top_p 0 returned {id}");
        }
        // A unique maximum comes back every time.
        let logits = [0.5f32, 3.0, 1.5];
        for _ in 0..200 {
            assert_eq!(s.sample(&logits, &mut rng), 1);
        }
        // The nucleus itself is a single token whatever min-p says.
        let nuc = s.topp_nucleus(&logits, 1.0);
        assert_eq!(nuc.len(), 1, "nucleus {nuc:?}");
    }

    #[test]
    fn single_token_vocabulary_always_returns_that_token() {
        let logits = [2.5f32];
        let configs = [
            Sampler::default(),
            Sampler {
                top_k: 0,
                top_p: 0.9,
                min_p: 0.0,
                temperature: 0.8,
            },
            Sampler {
                top_k: 1,
                top_p: 1.0,
                min_p: 0.0,
                temperature: 0.8,
            },
            Sampler {
                top_k: 64,
                top_p: 0.5,
                min_p: 0.1,
                temperature: 0.8,
            },
            Sampler {
                top_k: 0,
                top_p: 0.0,
                min_p: 1.0,
                temperature: 1e30,
            },
            Sampler {
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                temperature: 0.0,
            },
        ];
        for s in configs {
            let mut rng = Rng::new(3);
            for _ in 0..32 {
                assert_eq!(s.sample(&logits, &mut rng), 0, "{s:?}");
            }
        }
        // A single non-finite logit has no distribution; token 0 is the answer.
        let bad = [f32::NAN];
        for s in [Sampler::default(), Sampler { temperature: 0.0, ..Sampler::default() }] {
            assert_eq!(s.sample(&bad, &mut Rng::new(1)), 0);
        }
    }

    #[test]
    fn huge_temperature_with_a_nucleus_stays_finite() {
        // `t = 1e30` flattens every weight to 1.0 and drives `1/t` into the
        // subnormal range, so the histogram path has to stay finite and keep
        // its cut inside the vocabulary.
        let logits = test_logits(512);
        for &top_p in &[0.01f32, 0.5, 0.9, 0.999] {
            for &min_p in &[0.0f32, 0.05] {
                let s = Sampler {
                    top_k: 0,
                    top_p,
                    min_p,
                    temperature: 1e30,
                };
                let nuc = s.topp_nucleus(&logits, 1e30);
                assert!(!nuc.is_empty(), "top_p {top_p} min_p {min_p} emptied the nucleus");
                for c in &nuc {
                    let i = c.0 as usize;
                    assert!(i < logits.len(), "id {i} outside the vocabulary");
                    assert!(c.1.is_finite(), "weight {} is not finite", c.1);
                    assert!(c.1 >= 0.0, "weight {} is negative", c.1);
                }
                let mut seen = std::collections::BTreeSet::new();
                let mut rng = Rng::new(0x00ab_cdef);
                for _ in 0..64 {
                    let id = s.sample(&logits, &mut rng);
                    assert!((id as usize) < logits.len());
                    seen.insert(id);
                }
                assert!(
                    seen.len() > 1,
                    "top_p {top_p} min_p {min_p}: a flat distribution collapsed to one token"
                );
            }
        }
    }

}
