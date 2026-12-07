//! DSpark MTP drafter — the checkpoint's own draft head (`mtp.safetensors`).
//!
//! Mirrors `draft.py` (TorchDraft): per verify cycle,
//!   ctx_append: feats[8][4][2304] -> per-layer mix(alpha[l]) -> dflare_norm
//!               -> k/v_proj_ctx -> k_norm_ctx -> rope -> kc/vc[pos]
//!   propose:    x = [embd(anchor)*embed_norm, mask_embed x7] through 3 layers
//!               (attn over ctx cache + the block's own 8 rows), then the
//!               Markov recurrence for 7 steps:
//!               raw = rnn_proj([state|w1[prev]|hid_i|f]) + bias; GRU update;
//!               z_i = unembed(hid_i + ho_b + hidden_out(latent_i));
//!               tok_i = argmax(cap*tanh(z/cap))
//! All weights are EXL3 (same as the target) except bf16 norm vectors and the
//! bf16 `markov_w1` table. No ggml graph — direct kernel launches on stream 0.
//!
//! `feats` layout: `[4 taps][NT rows][2304]` f32 device (runner `block_feats`).

use std::ffi::c_void;

const NB: usize = 8;
const H: usize = 2304;
const NH: usize = 24;
const NKV: usize = 8;
const HD: usize = 128;
const FF: usize = 9216;
const RANK: usize = 256;
const EPS: f32 = 1e-6;
const THETA: f32 = 1e6;
const WINDOW: i64 = 1024;
const VOCAB: usize = 200_058;
const CAP: f32 = 30.0;

/// One EXL3 weight, device-resident (trellis + suh + svh + scratch).
#[derive(Debug)]
struct Exl {
    trel: inkwell_cuda::DevBuf,
    suh: inkwell_cuda::DevBuf,
    svh: inkwell_cuda::DevBuf,
    k: usize,
    n: usize,
    ka: usize,
    halfk: bool,
    scratch: inkwell_cuda::DevBuf,
}

impl Exl {
    fn load(repo: &inkwell_st::StRepo, base: &str) -> Self {
        let tr = repo.tensor(&format!("{base}.trellis")).unwrap_or_else(|| panic!("{base}.trellis"));
        let (k, n) = ((tr.shape[0] * 16) as usize, (tr.shape[1] * 16) as usize);
        let k16 = tr.shape[2] as usize;
        let (ka, halfk) = (k16 / 16, k16 % 16 != 0);
        let mut trel = inkwell_cuda::DevBuf::new_bytes(tr.nbytes() as usize);
        trel.write_bytes(repo.data(&format!("{base}.trellis")).unwrap());
        let su = repo.tensor(&format!("{base}.suh")).unwrap();
        let mut suh = inkwell_cuda::DevBuf::new_bytes(su.nbytes() as usize);
        suh.write_bytes(repo.data(&format!("{base}.suh")).unwrap());
        let sv = repo.tensor(&format!("{base}.svh")).unwrap();
        let mut svh = inkwell_cuda::DevBuf::new_bytes(sv.nbytes() as usize);
        svh.write_bytes(repo.data(&format!("{base}.svh")).unwrap());
        // scratch must hold 8*k + 64*n f32 for the ntok path (and k + 8n for gemv)
        let scratch = inkwell_cuda::DevBuf::new(8 * k + 64 * n + 64);
        // fused gemv uses a strip of this scratch as atomic counters: it must
        // start zeroed (cudaMalloc does not zero).
        scratch.zero();
        Self { trel, suh, svh, k, n, ka, halfk, scratch }
    }
    /// y [n] = self @ x [k]  (single token)
    unsafe fn gemv(&self, x: *const f32, y: *mut f32) {
        unsafe {
            inkwell_cuda::exl3_gemv_async(self.trel.dev_ptr(), self.suh.dev_ptr(), self.svh.dev_ptr(),
                x, y, self.k, self.n, self.ka, self.halfk, self.scratch.dev_ptr().cast());
        }
    }
    /// y [n, 8] = self @ x [k, 8]  (block of 8)
    unsafe fn gemv8(&self, x: *const f32, y: *mut f32) {
        unsafe {
            inkwell_cuda::exl3_gemv_ntok_async(self.trel.dev_ptr(), self.suh.dev_ptr(), self.svh.dev_ptr(),
                x, y, self.k, self.n, self.ka, self.halfk, self.scratch.dev_ptr().cast());
        }
    }
}

/// Oracle: dequantize an Exl matrix by feeding unit vectors through gemv8.
/// Writes column-major [k][n] f32: W[:,i] at byte offset i*n*4.
unsafe fn dequant_dump(e: &Exl, path: &str) {
    let mut xh = inkwell_cuda::DevBuf::new(NB * e.k);
    let y = inkwell_cuda::DevBuf::new(NB * e.n);
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut buf = vec![0f32; NB * e.n];
    let mut c0 = 0usize;
    while c0 < e.k {
        let rows = (e.k - c0).min(NB);
        let mut x = vec![0f32; NB * e.k];
        for t in 0..rows { x[t * e.k + c0 + t] = 1.0; }
        xh.write(&x);
        unsafe { e.gemv8(xh.dev_ptr().cast_const().cast::<f32>(), y.dev_ptr().cast::<f32>()) };
        inkwell_cuda::DevBuf::sync();
        y.read_bytes(&mut vec_to_bytes_mut(&mut buf));
        for t in 0..rows {
            std::io::Write::write_all(&mut f, f32_as_bytes(&buf[t * e.n..(t + 1) * e.n])).unwrap();
        }
        c0 += rows;
    }
}

/// dump a DevBuf<f32> to a file (n floats)
unsafe fn dev_dump(b: &inkwell_cuda::DevBuf, n: usize, path: &str) {
    let mut v = vec![0f32; n];
    inkwell_cuda::DevBuf::sync();
    b.read_bytes(vec_to_bytes_mut(&mut v));
    std::fs::write(path, f32_as_bytes(&v)).unwrap();
}

/// dump raw bytes from a device ptr
unsafe fn dev_dump_ptr(p: *const f32, n: usize, path: &str) {
    let mut v = vec![0f32; n];
    unsafe { inkwell_cuda::memcpy_d2h_sync(v.as_mut_ptr().cast(), p.cast(), n * 4) };
    std::fs::write(path, f32_as_bytes(&v)).unwrap();
}

/// bf16 bytes -> f32 host vector, using the one shared (AVX2-dispatched)
/// widening in [`crate::runner`] so the drafter and the target agree bit for bit.
fn bf16_to_f32(src: &[u8], dst: &mut [f32]) {
    // SAFETY: every f32 bit pattern is a valid f32, `dst` is writable for
    // `dst.len() * 4` bytes, and the widening writes exactly that many.
    let out = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len() * std::mem::size_of::<f32>())
    };
    crate::runner::bf16_to_f32_into(src, out);
}

/// load a bf16 weight vector, upconvert to f32, upload.
fn norm_w(repo: &inkwell_st::StRepo, name: &str, n: usize) -> inkwell_cuda::DevBuf {
    let data = repo.data(name).unwrap_or_else(|| panic!("{name}"));
    let mut v = vec![0f32; n];
    bf16_to_f32(data, &mut v);
    let mut b = inkwell_cuda::DevBuf::new(n);
    b.write(&v);
    b
}

#[derive(Debug)]
struct Lw {
    q: Exl, k: Exl, v: Exl, o: Exl,
    kctx: Exl, vctx: Exl,
    gate: Exl, up: Exl, down: Exl,
    in_ln: inkwell_cuda::DevBuf, post_ln: inkwell_cuda::DevBuf, dflare: inkwell_cuda::DevBuf,
    qn: inkwell_cuda::DevBuf, kn: inkwell_cuda::DevBuf, knctx: inkwell_cuda::DevBuf,
}

/// DSpark draft head. One [`Self::propose`] per verify pass after
/// [`Self::ctx_append`].
#[derive(Debug)]
pub struct Mtp {
    w: Vec<Lw>,
    rnn: Exl, hout: Exl,
    /// unembed EXL3 desc (shared with the target runner — not owned)
    un: (*const c_void, *const c_void, *const c_void, usize, usize, usize, bool, *mut f32),
    rnn_b: inkwell_cuda::DevBuf,
    ho_b: inkwell_cuda::DevBuf,
    alpha: inkwell_cuda::DevBuf,          // [4][4] f32 = softmax(fuse_weight)
    m_norm: inkwell_cuda::DevBuf,
    norm: inkwell_cuda::DevBuf,
    mask_embed: inkwell_cuda::DevBuf,
    w1: inkwell_cuda::DevBuf,             // bf16 [V_pad, RANK]
    kc: [inkwell_cuda::DevBuf; 3],
    vc: [inkwell_cuda::DevBuf; 3],
    // block work buffers
    x: inkwell_cuda::DevBuf, h: inkwell_cuda::DevBuf, res: inkwell_cuda::DevBuf,
    qb: inkwell_cuda::DevBuf, kb: inkwell_cuda::DevBuf, vb: inkwell_cuda::DevBuf,
    att: inkwell_cuda::DevBuf, ob: inkwell_cuda::DevBuf,
    gb: inkwell_cuda::DevBuf, ub: inkwell_cuda::DevBuf, act: inkwell_cuda::DevBuf,
    um: inkwell_cuda::DevBuf, kcb: inkwell_cuda::DevBuf, vcb: inkwell_cuda::DevBuf,
    // markov work buffers
    f: inkwell_cuda::DevBuf, state: inkwell_cuda::DevBuf, w1row: inkwell_cuda::DevBuf,
    rnn_in: inkwell_cuda::DevBuf, raw: inkwell_cuda::DevBuf, latent: inkwell_cuda::DevBuf,
    ho: inkwell_cuda::DevBuf, u2: inkwell_cuda::DevBuf, z: inkwell_cuda::DevBuf,
    amax: inkwell_cuda::DevBuf,
    /// host copy of draft logits per block row (probabilistic acceptance)
    pub dz: Vec<Vec<f32>>,
    posd: inkwell_cuda::DevBuf,
    x0: inkwell_cuda::DevBuf,
    // host-side target embedding table + norm (mmap'd repo, owned by `_mrepo`)
    embd: *const u8,
    embd_stride: usize,
    /// rows of the `model.llm.embed.weight` table `embd` points into.
    embd_rows: usize,
    embed_norm: Vec<f32>,
    /// owners of the mmaps `embd`/the EXL3 payloads point at. Declared after
    /// the pointers but before nothing else uses them: a raw pointer has no
    /// drop glue, so `embd` stays valid for the whole `Mtp` lifetime.
    _repo: inkwell_st::StRepo,
    _mrepo: inkwell_st::StRepo,
    feats: *const f32,
    /// first ctx position ever written (rows below are zeros — mask them out).
    lo: i64,
    /// row capacity of `kc`/`vc` (ctx_append writes `NB` rows past `c`).
    maxctx: i64,
}

pub fn dev_sync() { inkwell_cuda::DevBuf::sync() }

/// Byte offset of `anchor`'s row in the mmap'd embedding table, or `None` when
/// reading it would run past the table.
///
/// Rejects both an out-of-range token id and a row stride shorter than the
/// `row_bytes` the caller reads (the last row would otherwise run into the next
/// mapping).
fn anchor_row_offset(embd_rows: usize, row_bytes: usize, stride: usize, anchor: u32) -> Option<usize> {
    let a = anchor as usize;
    (a < embd_rows && stride >= row_bytes).then(|| a * stride)
}

/// The drafter reinterprets `model.llm.embed.weight` rows as BF16 straight out
/// of the mmap ([`Mtp::propose`]); any other dtype would be silently decoded as
/// garbage, so reject it up front.
fn bf16_embed_ok(et: &inkwell_st::StTensor) -> Result<(), String> {
    if et.dtype == "BF16" {
        Ok(())
    } else {
        Err(format!("model.llm.embed.weight has dtype {}, not BF16", et.dtype))
    }
}

/// `INKWELL_MTP_ORACLE`: dump every drafter stage for the reference
/// cross-check. Read once — the dump checks run inside the per-layer loop.
fn mtp_oracle() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| mtp_oracle())
}

/// `MK_CUM_TH` — confidence below which the adaptive draft length stops.
fn cum_threshold() -> f64 {
    static THETA: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *THETA.get_or_init(|| {
        std::env::var("MK_CUM_TH").ok().and_then(|v| v.parse().ok()).unwrap_or(0.4)
    })
}

/// First draft-KV slot the layer-`l` attention window reads at base position
/// `c`: the whole appended draft context for the mid loop layer (`l == 1`), the
/// last [`WINDOW`] slots otherwise.
///
/// `lo` is `Mtp::lo`, which is `-1` until the first `ctx_append`. Clamping it to
/// 0 keeps `propose`-before-`ctx_append` from casting `-1` to `usize::MAX` and
/// handing the kernel a window that starts below the draft cache.
fn win_lo(l: usize, c: i64, lo: i64) -> usize {
    let lo = lo.max(0);
    let first = if l == 1 { lo } else { (c - WINDOW).max(lo) };
    usize::try_from(first).expect("draft attention window start is non-negative")
}

impl Mtp {
    /// `un_desc`: `(trel, suh, svh, k, n, ka, halfk, scratch)` of the target's
    /// `model.llm.unembed` (device ptrs, borrowed — runner must outlive Mtp).
    /// `feats`: device ptr to the runner's `[4][NT][2304]` tap slab.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn new(model_dir: &str, un_desc: (*const c_void, *const c_void, *const c_void, usize, usize, usize, bool, *mut f32),
               feats: *const f32, maxctx: usize) -> Self {
        let repo_owned = inkwell_st::StRepo::open(std::path::Path::new(model_dir).join("mtp.safetensors"))
            .expect("mtp.safetensors");
        // target model repo: embed table + embed_norm for the anchor row
        let mrepo_owned = inkwell_st::StRepo::open(model_dir).expect("model repo");
        let (repo, mrepo) = (&repo_owned, &mrepo_owned);
        let et = mrepo.tensor("model.llm.embed.weight").expect("embed.weight");
        if let Err(why) = bf16_embed_ok(et) {
            panic!("DSpark drafter: {why}");
        }
        let embd = mrepo.data("model.llm.embed.weight").unwrap().as_ptr();
        let embd_row_bytes = et.nbytes() as usize / et.shape[0] as usize;
        let embd_rows = et.shape[0] as usize;
        let en = mrepo.data("model.llm.embed_norm.weight").unwrap();
        let mut embed_norm = vec![0f32; 2304];
        bf16_to_f32(en, &mut embed_norm);
        let mut w = Vec::new();
        for l in 0..3 {
            let p = format!("layers.{l}");
            w.push(Lw {
                q: Exl::load(repo, &format!("{p}.self_attn.q_proj")),
                k: Exl::load(repo, &format!("{p}.self_attn.k_proj")),
                v: Exl::load(repo, &format!("{p}.self_attn.v_proj")),
                o: Exl::load(repo, &format!("{p}.self_attn.o_proj")),
                kctx: Exl::load(repo, &format!("{p}.self_attn.k_proj_ctx")),
                vctx: Exl::load(repo, &format!("{p}.self_attn.v_proj_ctx")),
                gate: Exl::load(repo, &format!("{p}.mlp.gate_proj")),
                up: Exl::load(repo, &format!("{p}.mlp.up_proj")),
                down: Exl::load(repo, &format!("{p}.mlp.down_proj")),
                in_ln: norm_w(repo, &format!("{p}.input_layernorm.weight"), H),
                post_ln: norm_w(repo, &format!("{p}.post_attention_layernorm.weight"), H),
                dflare: norm_w(repo, &format!("{p}.dflare_norm.weight"), H),
                qn: norm_w(repo, &format!("{p}.self_attn.q_norm.weight"), HD),
                kn: norm_w(repo, &format!("{p}.self_attn.k_norm.weight"), HD),
                knctx: norm_w(repo, &format!("{p}.self_attn.k_norm_ctx.weight"), HD),
            });
        }
        // alpha = softmax(fuse_weight, dim=-1) [4][4] on host
        let fw = repo.data("fuse_weight").unwrap();
        let mut fwh = [0f32; 16];
        bf16_to_f32(fw, &mut fwh);
        for r in 0..4 {
            let mx = (0..4).map(|j| fwh[r * 4 + j]).fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = (0..4).map(|j| (fwh[r * 4 + j] - mx).exp()).collect();
            let s: f32 = ex.iter().sum();
            for j in 0..4 { fwh[r * 4 + j] = ex[j] / s; }
        }
        let mut alpha = inkwell_cuda::DevBuf::new(16);
        alpha.write(&fwh);
        let w1t = repo.tensor("markov_head.markov_w1.weight").unwrap();
        let mut w1 = inkwell_cuda::DevBuf::new_bytes(w1t.nbytes() as usize);
        w1.write_bytes(repo.data("markov_head.markov_w1.weight").unwrap());
        let t = (maxctx + NB + 8) * NKV * HD;
        let slf = Self {
            w,
            rnn: Exl::load(repo, "markov_head.rnn_proj"),
            hout: Exl::load(repo, "markov_head.hidden_out"),
            un: un_desc,
            rnn_b: norm_w(repo, "markov_head.rnn_proj.bias", 3 * RANK),
            ho_b: norm_w(repo, "markov_head.hidden_out.bias", H),
            alpha,
            m_norm: norm_w(repo, "markov_head.dflare_norm.weight", H),
            norm: norm_w(repo, "norm.weight", H),
            mask_embed: norm_w(repo, "mask_embed", H),
            w1,
            kc: [inkwell_cuda::DevBuf::new(t), inkwell_cuda::DevBuf::new(t), inkwell_cuda::DevBuf::new(t)],
            vc: [inkwell_cuda::DevBuf::new(t), inkwell_cuda::DevBuf::new(t), inkwell_cuda::DevBuf::new(t)],
            x: inkwell_cuda::DevBuf::new(NB * H),
            h: inkwell_cuda::DevBuf::new(NB * H),
            res: inkwell_cuda::DevBuf::new(NB * H),
            qb: inkwell_cuda::DevBuf::new(NB * NH * HD),
            kb: inkwell_cuda::DevBuf::new(NB * NKV * HD),
            vb: inkwell_cuda::DevBuf::new(NB * NKV * HD),
            att: inkwell_cuda::DevBuf::new(NB * NH * HD),
            ob: inkwell_cuda::DevBuf::new(NB * H),
            gb: inkwell_cuda::DevBuf::new(NB * FF),
            ub: inkwell_cuda::DevBuf::new(NB * FF),
            act: inkwell_cuda::DevBuf::new(NB * FF),
            um: inkwell_cuda::DevBuf::new(NB * H),
            kcb: inkwell_cuda::DevBuf::new(NB * NKV * HD),
            vcb: inkwell_cuda::DevBuf::new(NB * NKV * HD),
            f: inkwell_cuda::DevBuf::new(H),
            state: inkwell_cuda::DevBuf::new(RANK),
            w1row: inkwell_cuda::DevBuf::new(RANK),
            rnn_in: inkwell_cuda::DevBuf::new(5120),
            raw: inkwell_cuda::DevBuf::new(3 * RANK),
            latent: inkwell_cuda::DevBuf::new(RANK),
            ho: inkwell_cuda::DevBuf::new(H),
            u2: inkwell_cuda::DevBuf::new(H),
            z: inkwell_cuda::DevBuf::new(VOCAB),
            amax: inkwell_cuda::DevBuf::new(1),
            dz: Vec::new(),
            posd: inkwell_cuda::DevBuf::new(NB),
            x0: inkwell_cuda::DevBuf::new(H),
            embd,
            embd_stride: embd_row_bytes,
            embd_rows,
            embed_norm,
            _repo: repo_owned,
            _mrepo: mrepo_owned,
            feats,
            lo: -1,
            maxctx: maxctx as i64,
        };
        if mtp_oracle() {
            unsafe {
                std::fs::create_dir_all("/tmp/mtp_dense").unwrap();
                for (l, w) in slf.w.iter().enumerate() {
                    for (nm, e) in [("q", &w.q), ("k", &w.k), ("v", &w.v), ("o", &w.o),
                                    ("kctx", &w.kctx), ("vctx", &w.vctx),
                                    ("gate", &w.gate), ("up", &w.up), ("down", &w.down)] {
                        dequant_dump(e, &format!("/tmp/mtp_dense/l{l}_{nm}.bin"));
                        eprintln!("deq l{l}_{nm} [{}x{}]", e.k, e.n);
                    }
                }
                dequant_dump(&slf.rnn, "/tmp/mtp_dense/rnn.bin");
                dequant_dump(&slf.hout, "/tmp/mtp_dense/hout.bin");
            }
        }
        slf
    }

    fn d(&self, b: &inkwell_cuda::DevBuf) -> *mut f32 { b.dev_ptr().cast() }

    /// ctx_append: write draft-ctx K/V of `feats` rows at `pos[c..c+7]` for all layers.
    /// `feats` = the runner's tap slab from the block at base position `c`.
    ///
    /// # Panics
    /// When `c` would write past the `kc`/`vc` row capacity.
    pub fn ctx_append(&mut self, c: i64) {
        if std::env::var_os("INKWELL_MTP_NOCTX").is_some() { if self.lo < 0 { self.lo = c; } return; }
        if self.lo < 0 { self.lo = c; }
        assert!(c + NB as i64 <= self.maxctx + NB as i64 + 8,
            "draft ctx_append at {c} would write past the {}-row draft KV cache", self.maxctx + NB as i64 + 8);
        if std::env::var_os("INKWELL_MTP_DUMP").is_some() {
            unsafe {
                inkwell_cuda::DevBuf::sync();
                let mut h = [0f32; 8];
                let mut b = vec![0u8; 4 * NB * H * 4];
                inkwell_cuda::memcpy_d2h_sync(b.as_mut_ptr().cast(), self.feats.cast(), b.len());
                for tap in 0..4 {
                    let base = tap * NB * H * 4;
                    for (i, v) in h.iter_mut().enumerate() {
                        *v = f32::from_le_bytes(b[base + i * 4..base + i * 4 + 4].try_into().unwrap());
                    }
                    eprintln!("feats tap{tap} row0[0..4]={:?} row7[0..4]={:?}", &h[..4],
                        (0..4).map(|i| f32::from_le_bytes(b[base + 7 * H * 4 + i * 4..base + 7 * H * 4 + i * 4 + 4].try_into().unwrap())).collect::<Vec<_>>());
                }
            }
        }
        unsafe {
            let posh: Vec<i32> = (0..NB).map(|i| (c + i as i64) as i32).collect();
            self.posd.write_bytes(bytemuck_cast_i32(&posh));
            for (l, w) in self.w.iter().enumerate() {
                // u = mix(feats, alpha[l]) -> dflare_norm ; [8][2304]
                inkwell_cuda::draft_mix_async(self.feats, self.d(&self.alpha).add(l * 4),
                    self.d(&w.dflare).cast_const(), self.d(&self.um), NB, NB, H, EPS);
                w.kctx.gemv8(self.d(&self.um), self.d(&self.kcb));
                w.vctx.gemv8(self.d(&self.um), self.d(&self.vcb));
                // k_norm_ctx per head then rope at absolute positions
                inkwell_cuda::draft_rms_async(self.d(&self.kcb), std::ptr::null(),
                    self.d(&w.knctx).cast_const(), self.d(&self.kcb), std::ptr::null_mut(),
                    NB * NKV, HD, EPS);
                inkwell_cuda::draft_rope_async(self.d(&self.kcb), self.d(&self.posd).cast_const().cast::<i32>(),
                    NB, NKV, HD, THETA);
                inkwell_cuda::draft_kvwrite_async(self.d(&self.kc[l]), self.d(&self.vc[l]),
                    self.d(&self.kcb), self.d(&self.vcb),
                    self.d(&self.posd).cast_const().cast::<i32>(), NB, NKV * HD);
            }
        }
    }

    /// propose: returns `[anchor, d1..d7]` at base position `c` (c_new).
    /// `frow` = feats row of the anchor (its index in the last verify block).
    /// `kp` receives the adaptive verify length (1 + kd drafts that clear the
    /// confidence cumprod threshold, reference draft.py semantics).
    ///
    /// # Panics
    /// When `anchor` is outside the embedding table.
    pub fn propose(&mut self, c: i64, anchor: u32, frow: usize, kp: &mut usize) -> [u32; NB] {
        unsafe {
            // x[0] = rms(embd[anchor]) * embed_norm (host) ; rows 1..7 = mask_embed
            let mut e = vec![0f32; H];
            // A bogus anchor (corrupt token id, sampler bug) must not read past
            // the mmap'd embedding table.
            let aoff = anchor_row_offset(self.embd_rows, H * 2, self.embd_stride, anchor)
                .unwrap_or_else(|| panic!("draft anchor {anchor} outside the {}-row embedding table",
                    self.embd_rows));
            let row = std::slice::from_raw_parts(self.embd.add(aoff), H * 2);
            bf16_to_f32(row, &mut e);
            let ss: f32 = e.iter().map(|v| v * v).sum::<f32>() / H as f32;
            let inv = (ss + EPS).sqrt().recip();
            for i in 0..H { e[i] = e[i] * inv * self.embed_norm[i]; }
            self.x0.write(&e);
            inkwell_cuda::memcpy_d2d_async(self.d(&self.x).cast(), self.d(&self.x0).cast(), H * 4);
            // rows 1..7: broadcast mask_embed
            for r in 1..NB {
                inkwell_cuda::memcpy_d2d_async(self.d(&self.x).add(r * H).cast(),
                    self.d(&self.mask_embed).cast(), H * 4);
            }
            let posh: Vec<i32> = (0..NB).map(|i| (c + i as i64) as i32).collect();
            self.posd.write_bytes(bytemuck_cast_i32(&posh));
            if mtp_oracle()
                && !std::path::Path::new("/tmp/mtp_in/feats.bin").exists() {
                std::fs::create_dir_all("/tmp/mtp_in").unwrap();
                dev_dump_ptr(self.feats, 4 * NB * H, "/tmp/mtp_in/feats.bin");
                let t = (1024 + NB + 8) * NKV * HD;
                for l in 0..3 {
                    dev_dump(&self.kc[l], t, &format!("/tmp/mtp_in/kc{l}.bin"));
                    dev_dump(&self.vc[l], t, &format!("/tmp/mtp_in/vc{l}.bin"));
                }
                dev_dump(&self.x, NB * H, "/tmp/mtp_in/x.bin");
                std::fs::write("/tmp/mtp_in/meta.json",
                    format!("{{\"c\":{c},\"lo\":{},\"anchor\":{anchor},\"frow\":{frow}}}", self.lo)).unwrap();
                std::fs::write("/tmp/mtp_in/x0.bin", f32_as_bytes(&e)).unwrap();
                dev_dump(&self.f, H, "/tmp/mtp_in/f.bin");
            }
            for (l, w) in self.w.iter().enumerate() {
                if l == 0 {
                    inkwell_cuda::memcpy_d2d_async(self.d(&self.res).cast(), self.d(&self.x).cast(), NB * H * 4);
                    inkwell_cuda::draft_rms_async(self.d(&self.x), std::ptr::null(),
                        self.d(&w.in_ln).cast_const(), self.d(&self.h), std::ptr::null_mut(), NB, H, EPS);
                } else {
                    inkwell_cuda::draft_rms_async(self.d(&self.x), self.d(&self.res),
                        self.d(&w.in_ln).cast_const(), self.d(&self.h), self.d(&self.res), NB, H, EPS);
                }
                if mtp_oracle()
                    && !std::path::Path::new(&format!("/tmp/mtp_in/lhin{l}.bin")).exists() {
                    dev_dump(&self.h, NB * H, &format!("/tmp/mtp_in/lhin{l}.bin"));
                }
                w.q.gemv8(self.d(&self.h), self.d(&self.qb));
                w.k.gemv8(self.d(&self.h), self.d(&self.kb));
                w.v.gemv8(self.d(&self.h), self.d(&self.vb));
                if mtp_oracle()
                    && !std::path::Path::new(&format!("/tmp/mtp_in/lqraw{l}.bin")).exists() {
                    dev_dump(&self.qb, NB * NH * HD, &format!("/tmp/mtp_in/lqraw{l}.bin"));
                    dev_dump(&self.kb, NB * NKV * HD, &format!("/tmp/mtp_in/lkraw{l}.bin"));
                    dev_dump(&self.vb, NB * NKV * HD, &format!("/tmp/mtp_in/lv{l}.bin"));
                }
                inkwell_cuda::draft_rms_async(self.d(&self.qb), std::ptr::null(),
                    self.d(&w.qn).cast_const(), self.d(&self.qb), std::ptr::null_mut(), NB * NH, HD, EPS);
                inkwell_cuda::draft_rms_async(self.d(&self.kb), std::ptr::null(),
                    self.d(&w.kn).cast_const(), self.d(&self.kb), std::ptr::null_mut(), NB * NKV, HD, EPS);
                inkwell_cuda::draft_rope_async(self.d(&self.qb), self.d(&self.posd).cast_const().cast::<i32>(),
                    NB, NH, HD, THETA);
                inkwell_cuda::draft_rope_async(self.d(&self.kb), self.d(&self.posd).cast_const().cast::<i32>(),
                    NB, NKV, HD, THETA);
                let wlo = win_lo(l, c, self.lo);
                inkwell_cuda::draft_attn_async(self.d(&self.qb), self.d(&self.kc[l]), self.d(&self.vc[l]),
                    self.d(&self.kb), self.d(&self.vb), self.d(&self.att),
                    c as usize, wlo, NB, NKV, NH / NKV, HD);
                w.o.gemv8(self.d(&self.att), self.d(&self.ob));
                if mtp_oracle()
                    && !std::path::Path::new(&format!("/tmp/mtp_in/lob{l}.bin")).exists() {
                    dev_dump(&self.ob, NB * H, &format!("/tmp/mtp_in/lob{l}.bin"));
                }
                inkwell_cuda::draft_rms_async(self.d(&self.ob), self.d(&self.res),
                    self.d(&w.post_ln).cast_const(), self.d(&self.h), self.d(&self.res), NB, H, EPS);
                w.gate.gemv8(self.d(&self.h), self.d(&self.gb));
                w.up.gemv8(self.d(&self.h), self.d(&self.ub));
                inkwell_cuda::draft_silu_async(self.d(&self.gb), self.d(&self.ub), self.d(&self.act), NB, FF);
                w.down.gemv8(self.d(&self.act), self.d(&self.x));
                if mtp_oracle()
                    && std::path::Path::new("/tmp/mtp_in/meta.json").exists()
                    && !std::path::Path::new(&format!("/tmp/mtp_in/lx{l}.bin")).exists() {
                    dev_dump(&self.h, NB * H, &format!("/tmp/mtp_in/lh{l}.bin"));
                    dev_dump(&self.qb, NB * NH * HD, &format!("/tmp/mtp_in/lq{l}.bin"));
                    dev_dump(&self.kb, NB * NKV * HD, &format!("/tmp/mtp_in/lk{l}.bin"));
                    dev_dump(&self.att, NB * NH * HD, &format!("/tmp/mtp_in/latt{l}.bin"));
                    dev_dump(&self.act, NB * FF, &format!("/tmp/mtp_in/lact{l}.bin"));
                    dev_dump(&self.gb, NB * FF, &format!("/tmp/mtp_in/lgb{l}.bin"));
                    dev_dump(&self.ub, NB * FF, &format!("/tmp/mtp_in/lub{l}.bin"));
                    dev_dump(&self.res, NB * H, &format!("/tmp/mtp_in/lres{l}.bin"));
                    dev_dump(&self.x, NB * H, &format!("/tmp/mtp_in/lx{l}.bin"));
                }
            }
            // hid = addrms(x, res, norm); markov uses rows 1..7
            inkwell_cuda::draft_rms_async(self.d(&self.x), self.d(&self.res),
                self.d(&self.norm).cast_const(), self.d(&self.h), std::ptr::null_mut(), NB, H, EPS);
            if mtp_oracle()
                && !std::path::Path::new("/tmp/mtp_in/hid.bin").exists() {
                dev_dump(&self.h, NB * H, "/tmp/mtp_in/hid.bin");
            }
            // f = mix(feats[frow], alpha[3], m_norm) -> [2304]
            inkwell_cuda::draft_mix_async(self.feats.add(frow * H), self.d(&self.alpha).add(3 * 4),
                self.d(&self.m_norm).cast_const(), self.d(&self.f), 1, NB, H, EPS);
            if mtp_oracle()
                && !std::path::Path::new("/tmp/mtp_in/f2.bin").exists() {
                dev_dump(&self.f, H, "/tmp/mtp_in/f2.bin");
            }
            self.state.zero();
            let mut prev = anchor;
            let mut out = [0u32; NB];
            out[0] = anchor;
            for i in 1..NB {
                // rnn_in = [state | w1[prev] | hid_i | f]
                inkwell_cuda::draft_bf16row_async(self.w1.dev_ptr(), prev as i32, RANK, self.d(&self.w1row));
                let r0 = self.d(&self.rnn_in);
                inkwell_cuda::memcpy_d2d_async(r0.cast(), self.d(&self.state).cast(), RANK * 4);
                inkwell_cuda::memcpy_d2d_async(r0.add(RANK).cast(), self.d(&self.w1row).cast(), RANK * 4);
                inkwell_cuda::memcpy_d2d_async(r0.add(2 * RANK).cast(), self.d(&self.h).add(i * H).cast(), H * 4);
                inkwell_cuda::memcpy_d2d_async(r0.add(2 * RANK + H).cast(), self.d(&self.f).cast(), H * 4);
                self.rnn.gemv(r0.cast_const(), self.d(&self.raw));
                inkwell_cuda::draft_gru_async(self.d(&self.raw), self.d(&self.rnn_b),
                    self.d(&self.state), self.d(&self.latent), RANK);
                self.hout.gemv(self.d(&self.latent), self.d(&self.ho));
                // u = hid_i + ho_b + ho(latent)
                inkwell_cuda::draft_add3_async(self.d(&self.ho), self.d(&self.ho_b),
                    self.d(&self.h).add(i * H), self.d(&self.u2), H);
                let (t_, s_, v_, k_, n_, ka_, hk_, scr_) = self.un;
                inkwell_cuda::exl3_gemv_async(t_, s_, v_, self.d(&self.u2), self.d(&self.z),
                    k_, n_, ka_, hk_, scr_);
                inkwell_cuda::draft_argmax_async(self.d(&self.z), VOCAB, CAP, self.d(&self.amax).cast::<i32>());
                if mtp_oracle() {
                    dev_dump(&self.u2, H, &format!("/tmp/mtp_in/u2_{i}.bin"));
                    dev_dump(&self.raw, 3 * RANK, &format!("/tmp/mtp_in/raw_{i}.bin"));
                    dev_dump(&self.state, RANK, &format!("/tmp/mtp_in/state_{i}.bin"));
                }
                inkwell_cuda::DevBuf::sync();
                let mut tok = [0u8; 4];
                self.amax.read_bytes(&mut tok);
                prev = u32::from_ne_bytes(tok);
                out[i] = prev;
                if self.dz.len() < NB { self.dz.resize(NB, Vec::new()); }
                self.dz[i].resize(VOCAB, 0.0);
                inkwell_cuda::memcpy_d2h_async(self.dz[i].as_mut_ptr().cast(),
                    self.d(&self.z).cast(), VOCAB * 4);
                if i == 1 && std::env::var_os("INKWELL_MTP_BASE").is_some() {
                    // diagnostic: argmax of unembed(hid_1) alone (no markov/ho)
                    let (t_, s_, v_, k_, n_, ka_, hk_, scr_) = self.un;
                    inkwell_cuda::memcpy_d2d_async(self.d(&self.u2).cast(), self.d(&self.h).add(i * H).cast(), H * 4);
                    inkwell_cuda::exl3_gemv_async(t_, s_, v_, self.d(&self.u2), self.d(&self.z), k_, n_, ka_, hk_, scr_);
                    inkwell_cuda::draft_argmax_async(self.d(&self.z), VOCAB, CAP, self.d(&self.amax).cast::<i32>());
                    inkwell_cuda::DevBuf::sync();
                    let mut t2 = [0u8; 4];
                    self.amax.read_bytes(&mut t2);
                    eprintln!("dbg i=1: markov={} base={}", prev, u32::from_ne_bytes(t2));
                }
            }
            inkwell_cuda::DevBuf::sync();
            // adaptive draft length (reference): kd = leading drafts whose
            // confidence cumprod stays >= theta; verify gets kp = kd+1 rows.
            let theta = cum_threshold();
            let mut cum = 1.0f64;
            let mut kd = 0usize;
            for i in 1..NB {
                let mx = self.dz[i].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + self.dz[i].iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
                let p = (mx - lse).exp() as f64;
                if cum * p < theta { break; }
                cum *= p;
                kd += 1;
            }
            *kp = (kd + 1).min(NB);
            out
        }
    }
}

fn f32_as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
}
fn vec_to_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), v.len() * 4) }
}
fn bytemuck_cast_i32(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
}

#[cfg(test)]
mod tests {
    use super::{anchor_row_offset, bf16_embed_ok, win_lo, WINDOW};

    fn tensor(dtype: &str) -> inkwell_st::StTensor {
        inkwell_st::StTensor {
            name: "model.llm.embed.weight".into(),
            dtype: dtype.into(),
            shape: vec![200_058, 2304],
            begin: 0,
            end: 0,
        }
    }

    #[test]
    fn bf16_embed_accepts_only_bf16() {
        assert!(bf16_embed_ok(&tensor("BF16")).is_ok());
        let err = bf16_embed_ok(&tensor("F16")).expect_err("F16 has a different exponent width");
        assert!(err.contains("F16"), "error names the offending dtype: {err}");
    }

    const STRIDE: usize = 2304 * 2; // bf16 row of the 2304-wide embedding table

    #[test]
    fn anchor_row_offset_accepts_ids_inside_the_table() {
        assert_eq!(anchor_row_offset(200_058, STRIDE, STRIDE, 0), Some(0));
        assert_eq!(anchor_row_offset(200_058, STRIDE, STRIDE, 1), Some(STRIDE));
        assert_eq!(anchor_row_offset(200_058, STRIDE, STRIDE, 200_057), Some(200_057 * STRIDE));
    }

    #[test]
    fn anchor_row_offset_rejects_ids_past_the_table() {
        assert_eq!(anchor_row_offset(200_058, STRIDE, STRIDE, 200_058), None);
        assert_eq!(anchor_row_offset(200_058, STRIDE, STRIDE, u32::MAX), None);
        assert_eq!(anchor_row_offset(0, STRIDE, STRIDE, 0), None, "empty table");
    }

    /// A stride shorter than the row the caller reads would let the last row
    /// read past the mmap even with an in-range id.
    #[test]
    fn anchor_row_offset_rejects_short_rows() {
        assert_eq!(anchor_row_offset(8, STRIDE, STRIDE - 2, 7), None);
        assert_eq!(anchor_row_offset(8, STRIDE, STRIDE, 7), Some(7 * STRIDE));
    }

    /// `propose` before `ctx_append` leaves `lo = -1`; the window must clamp to
    /// the start of the draft cache instead of wrapping to `usize::MAX`.
    #[test]
    fn win_lo_clamps_the_unset_context_start() {
        for l in 0..3 {
            assert_eq!(win_lo(l, 7, -1), 0, "layer {l} before ctx_append");
        }
        assert_eq!(win_lo(1, 5000, -1), 0, "layer 1 reads the whole context");
    }

    #[test]
    fn win_lo_windows_older_layers_from_the_base_position() {
        assert_eq!(win_lo(0, 5000, -1), 5000 - WINDOW as usize);
        assert_eq!(win_lo(2, 5000, -1), 5000 - WINDOW as usize);
        assert_eq!(win_lo(0, 100, -1), 0, "younger than one window: start at 0");
        assert_eq!(win_lo(0, 5000, 4200), 4200, "never before the appended context");
        assert_eq!(win_lo(1, 5000, 4200), 4200);
    }
}
