//! Speculative-decode drafter: prompt look-up over the committed context.
//!
//! Per round, the drafter proposes up to `k` tokens from the nearest
//! earlier occurrence of the context's last `n - 1` tokens. The target
//! model then verifies them in one pass and the longest agreeing
//! prefix is committed. This crate is host-side and allocation-light:
//! the draft never copies the context.

/// Anything that can propose `<= k` draft tokens given the committed
/// tail of context.
pub trait Draft {
    /// Propose draft tokens (already sampled).
    fn propose(&mut self, tail: &[u32], k: usize) -> Vec<u32>;
}

/// A trivial ngram/lookup drafter: repeats the last `n` - 1 tokens'
/// continuation if the pattern occurred before.
#[derive(Debug)]
pub struct NgramDraft {
    /// pattern length used for lookup
    pub n: usize,
}

impl NgramDraft {
    /// `n` = pattern length (e.g. 3).
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self { n }
    }
}

/// Token at `idx` in the virtual concatenation `context ++ drafted`.
#[inline]
fn tok_at(context: &[u32], drafted: &[u32], idx: usize) -> u32 {
    if idx < context.len() { context[idx] } else { drafted[idx - context.len()] }
}

/// Nearest (highest) index of `target` in `s`, scanning from the end.
///
/// Sixteen lanes are compared per step and collapsed into a bitmask; only a
/// nonzero mask pays for a `leading_zeros` to pick the winner. A plain
/// `rposition` walks one element at a time and is ~3.5x slower on a multi-KB
/// context, which is the dominant cost of a failing lookup.
#[inline]
fn rfind(s: &[u32], target: u32) -> Option<usize> {
    const LANES: usize = 16;
    let mut end = s.len();
    // Short head (the newest tokens) first, so nearest-first order still holds.
    let head = end % LANES;
    if head != 0 {
        if let Some(j) = s[end - head..end].iter().rposition(|&t| t == target) {
            return Some(end - head + j);
        }
        end -= head;
    }
    while end > 0 {
        end -= LANES;
        let mut mask = 0u64;
        for (j, &t) in s[end..end + LANES].iter().enumerate() {
            mask |= u64::from(t == target) << j;
        }
        if mask != 0 {
            return Some(end + (u64::BITS - 1 - mask.leading_zeros()) as usize);
        }
    }
    None
}

/// Nearest index `i < end` in the virtual token stream `context ++ drafted`
/// whose token equals `target`.
///
/// The `<= k` drafted tokens are checked first (they are the newest, hence
/// nearest), then the context. Keeping the two halves apart means the hot
/// context scan has no per-element `idx < context.len()` branch.
#[inline]
fn find_last(context: &[u32], drafted: &[u32], end: usize, target: u32) -> Option<usize> {
    let boundary = context.len();
    let drafted_end = end.saturating_sub(boundary).min(drafted.len());
    if drafted_end > 0 {
        if let Some(d) = drafted[..drafted_end].iter().rposition(|&t| t == target) {
            return Some(boundary + d);
        }
    }
    rfind(&context[..end.min(boundary)], target)
}

/// Whether the `plen`-token gram starting at `a` equals the one at `b`.
#[inline]
fn gram_matches(context: &[u32], drafted: &[u32], a: usize, b: usize, plen: usize) -> bool {
    // Fast path: both grams live fully in `context`, so the compiler can
    // lower the comparison to a vectorized bulk compare.
    if a + plen <= context.len() && b + plen <= context.len() {
        return context[a..a + plen] == context[b..b + plen];
    }
    (0..plen).all(|j| tok_at(context, drafted, a + j) == tok_at(context, drafted, b + j))
}

impl Draft for NgramDraft {
    /// Prompt-lookup: find the nearest earlier occurrence of the tail's
    /// (`n`-1)-gram and continue from there, feeding each proposed token
    /// back so the window slides over the draft too. No context copy:
    /// the search reads `context` and only the `<= k` drafted tokens.
    fn propose(&mut self, context: &[u32], k: usize) -> Vec<u32> {
        let n = self.n;
        if n < 2 || k == 0 {
            return Vec::new();
        }
        let plen = n - 1;
        let mut out: Vec<u32> = Vec::with_capacity(k.min(context.len().saturating_sub(plen)));
        while out.len() < k {
            let total = context.len() + out.len();
            if total < plen + 1 {
                break;
            }
            let tail_start = total - plen;
            // Search backwards: the first hit is the most recent
            // (nearest-match) occurrence, which is what prompt lookup wants.
            // Filter on the gram's first token first (a cheap scalar
            // compare) so the `plen`-wide compare only runs on candidates.
            // The draft needs no separate path: it is just the newest slice
            // of `context ++ out`.
            let first = tok_at(context, &out, tail_start);
            let mut end = tail_start;
            let mut next = None;
            while end > 0 {
                let Some(i) = find_last(context, &out, end, first) else {
                    break;
                };
                if gram_matches(context, &out, i, tail_start, plen) {
                    next = Some(tok_at(context, &out, i + plen));
                    break;
                }
                end = i;
            }
            match next {
                Some(t) => out.push(t),
                None => break,
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx_4096_with_match_near_end() -> Vec<u32> {
        let mut ctx: Vec<u32> = (0..4096u32).map(|i| 1000 + (i * 7) % 500).collect();
        // tail is [7, 8, 9] at the very end.
        ctx[4093] = 7;
        ctx[4094] = 8;
        ctx[4095] = 9;
        // remove every other [7,8,9] occurrence ...
        for i in 0..4090 {
            if ctx[i] == 7 && ctx[i + 1] == 8 && ctx[i + 2] == 9 {
                ctx[i] = 1234;
            }
        }
        // ... then plant the nearest earlier occurrence near the end,
        // continuing with 42, so nearest-match lookup hits after ~20 steps.
        ctx[4070] = 7;
        ctx[4071] = 8;
        ctx[4072] = 9;
        ctx[4073] = 42;
        ctx
    }

    /// Reference spec, deliberately naive: at every step the nearest earlier
    /// occurrence of the current `plen`-gram in `context ++ out` wins, whoever
    /// it belongs to. Linear per step, no bitmask, no boundary handling.
    fn naive_propose(context: &[u32], n: usize, k: usize) -> Vec<u32> {
        if n < 2 || k == 0 {
            return Vec::new();
        }
        let plen = n - 1;
        let mut out: Vec<u32> = Vec::new();
        while out.len() < k {
            let virt: Vec<u32> = context.iter().chain(out.iter()).copied().collect();
            let total = virt.len();
            if total < plen + 1 {
                break;
            }
            let tail_start = total - plen;
            let mut next = None;
            for i in (0..tail_start).rev() {
                if virt[i..i + plen] == virt[tail_start..] {
                    next = Some(virt[i + plen]);
                    break;
                }
            }
            match next {
                Some(t) => out.push(t),
                None => break,
            }
        }
        out
    }

    #[test]
    fn rfind_agrees_with_rposition() {
        for len in 0..40usize {
            let mut s = vec![100u32; len];
            // every planted position, so the chunked head and the aligned
            // blocks are both exercised at every alignment
            for at in 0..len {
                s.fill(100);
                s[at] = 7;
                assert_eq!(rfind(&s, 7), Some(at), "len={len} at={at}");
                assert_eq!(rfind(&s, 7), s.iter().rposition(|&t| t == 7));
            }
            s.fill(100);
            assert_eq!(rfind(&s, 7), None, "len={len} miss");
        }
    }

    #[test]
    fn find_last_prefers_the_nearest_draft_hit() {
        // context ends at index 5; the draft holds 0 at 6 and 7.
        let context = [1, 0, 0, 0, 0];
        let drafted = [9, 0, 0];
        assert_eq!(find_last(&context, &drafted, 8, 0), Some(7));
        // `end` cuts the newest draft token off: the previous hit wins.
        assert_eq!(find_last(&context, &drafted, 7, 0), Some(6));
        // `end` at the boundary leaves only context candidates.
        assert_eq!(find_last(&context, &drafted, 5, 0), Some(4));
        assert_eq!(find_last(&context, &drafted, 8, 9), Some(5));
        assert_eq!(find_last(&context, &drafted, 8, 42), None);
    }

    #[test]
    fn gram_straddling_context_and_draft_boundary() {
        // n = 4, plen = 3: from step 2 on, the pattern starts inside the
        // context and ends inside the draft, and so do its candidates.
        let ctx = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3];
        let mut d = NgramDraft::new(4);
        assert_eq!(d.propose(&ctx, 8), vec![4, 5, 6, 7, 1, 2, 3, 4]);
        assert_eq!(d.propose(&ctx, 4), vec![4, 5, 6, 7]);
    }

    #[test]
    fn nearest_draft_internal_match_beats_earlier_context_match() {
        // From step 2 the winner starts at index 6, i.e. inside the draft;
        // earlier context candidates are further away.
        let ctx = [1, 0, 0, 0, 0, 0];
        let mut d = NgramDraft::new(2);
        assert_eq!(d.propose(&ctx, 6), vec![0; 6]);
        // A 3-token pattern seen once keeps drafting from the draft itself.
        let mut d = NgramDraft::new(3);
        let expected: Vec<u32> = (0..32).map(|i| [9, 7, 8][i % 3]).collect();
        assert_eq!(d.propose(&[7, 8, 9, 7, 8], 32), expected);
    }

    #[test]
    fn single_token_pattern_tracks_repeats_for_large_k() {
        // n = 2: the whole draft comes from a 1-token pattern, cycling.
        let mut d = NgramDraft::new(2);
        assert_eq!(
            d.propose(&[1, 2, 3, 1, 2, 3], 9),
            vec![1, 2, 3, 1, 2, 3, 1, 2, 3]
        );
        // A degenerate context still fills all of `k` from the draft itself.
        assert_eq!(d.propose(&[5, 5], 64), vec![5u32; 64]);
    }

    #[test]
    fn matches_naive_reference_on_random_contexts() {
        let mut state = 0x1234_5678u32;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for case in 0..2000 {
            let len = (rnd() % 48) as usize;
            let alphabet = 1 + rnd() % 6;
            let ctx: Vec<u32> = (0..len).map(|_| rnd() % alphabet).collect();
            let n = (rnd() % 6) as usize;
            let k = (rnd() % 10) as usize;
            let got = NgramDraft::new(n).propose(&ctx, k);
            assert_eq!(
                got,
                naive_propose(&ctx, n, k),
                "case {case}: ctx={ctx:?} n={n} k={k}"
            );
        }
    }

    #[test]
    fn n_zero_returns_empty() {
        let mut d = NgramDraft::new(0);
        assert_eq!(d.propose(&[1, 2, 3], 4), Vec::<u32>::new());
    }

    #[test]
    fn n_one_returns_empty() {
        let mut d = NgramDraft::new(1);
        assert_eq!(d.propose(&[1, 2, 3], 4), Vec::<u32>::new());
    }

    #[test]
    fn empty_context_returns_empty() {
        let mut d = NgramDraft::new(4);
        assert_eq!(d.propose(&[], 8), Vec::<u32>::new());
    }

    #[test]
    fn k_zero_returns_empty() {
        let mut d = NgramDraft::new(3);
        assert_eq!(d.propose(&[1, 2, 3, 1, 2], 0), Vec::<u32>::new());
    }

    #[test]
    fn nearest_match_wins_over_earlier_match() {
        // [1,2] at index 0 continues with 10; at index 4 continues with 20.
        let ctx = [1, 2, 10, 50, 1, 2, 20, 60, 1, 2];
        let mut d = NgramDraft::new(3);
        assert_eq!(d.propose(&ctx, 1), vec![20]);
    }

    #[test]
    fn multi_token_continuation_slides_the_window() {
        let ctx = [1, 2, 3, 4, 5, 1, 2];
        let mut d = NgramDraft::new(3);
        assert_eq!(d.propose(&ctx, 3), vec![3, 4, 5]);
    }

    #[test]
    fn no_match_returns_empty() {
        let ctx = [1, 2, 3];
        let mut d = NgramDraft::new(3);
        assert_eq!(d.propose(&ctx, 4), Vec::<u32>::new());
    }

    #[test]
    fn draft_is_capped_at_k() {
        let ctx: Vec<u32> = (0..64u32).collect();
        let mut d = NgramDraft::new(2);
        // [0..63] repeated once so every bigram has a follower
        let mut ctx2 = ctx.clone();
        ctx2.extend(ctx.iter().copied());
        assert_eq!(d.propose(&ctx2, 5).len(), 5);
    }

    #[test]
    fn repeated_calls_are_stateless() {
        let ctx = [1, 2, 3, 4, 5, 1, 2];
        let mut d = NgramDraft::new(3);
        let a = d.propose(&ctx, 3);
        let b = d.propose(&ctx, 3);
        assert_eq!(a, vec![3, 4, 5]);
        assert_eq!(a, b);
    }

    #[test]
    fn exact_wire_format_via_trait_object() {
        let mut d: Box<dyn Draft> = Box::new(NgramDraft::new(2));
        assert_eq!(d.propose(&[9, 7, 9, 7], 1), vec![9]);
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_ngram_propose_4k() {
        let ctx = ctx_4096_with_match_near_end();
        let mut d = NgramDraft::new(4);
        let n = 1000u32;
        let t = std::time::Instant::now();
        let mut sink = 0usize;
        for _ in 0..n {
            sink += d.propose(&ctx, 8).len();
        }
        let elapsed = t.elapsed().as_secs_f64() * 1e6;
        println!(
            "bench_ngram_propose_4k match: {:.2} us/call ({sink} tokens)",
            elapsed / f64::from(n)
        );

        // no-match case: last 3 tokens never appear earlier
        let mut ctx2 = ctx.clone();
        ctx2[4093] = 60_001;
        ctx2[4094] = 60_002;
        ctx2[4095] = 60_003;
        let t = std::time::Instant::now();
        let mut sink = 0usize;
        for _ in 0..n {
            sink += d.propose(&ctx2, 8).len();
        }
        let elapsed = t.elapsed().as_secs_f64() * 1e6;
        println!(
            "bench_ngram_propose_4k no-match: {:.2} us/call ({sink} tokens)",
            elapsed / f64::from(n)
        );
    }
}
