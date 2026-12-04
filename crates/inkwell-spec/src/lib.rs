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
            let mut next = None;
            if out.is_empty() {
                let pat = &context[tail_start..];
                let first = pat[0];
                let mut end = tail_start;
                while end > 0 {
                    let Some(i) = context[..end].iter().rposition(|&t| t == first) else {
                        break;
                    };
                    if context[i..i + plen] == *pat {
                        next = Some(context[i + plen]);
                        break;
                    }
                    end = i;
                }
            } else {
                let first = tok_at(context, &out, tail_start);
                let mut end = tail_start;
                while end > 0 {
                    let Some(i) = (0..end).rev().find(|&i| tok_at(context, &out, i) == first)
                    else {
                        break;
                    };
                    if gram_matches(context, &out, i, tail_start, plen) {
                        next = Some(tok_at(context, &out, i + plen));
                        break;
                    }
                    end = i;
                }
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
