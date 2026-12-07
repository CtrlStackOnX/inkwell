//! `ggml_custom_op_t` callbacks and their userdata arguments.
//!
//! Every callback here runs inside a graph compute: it resolves tensor device
//! pointers and launches one CUDA kernel on the current stream. The argument
//! structs are boxed by the runner's `UserDataArena` or its conv-arg pool and
//! must outlive the graph that points at them.
use crate::runner::BF16;

/// One EXL3 weight: device-resident trellis + suh + svh + scratch.
#[derive(Debug)]
pub struct Exl3W {
    /// trellis i16 payload on device
    pub trel: inkwell_cuda::DevBuf,
    /// suh fp16 on device
    pub suh: inkwell_cuda::DevBuf,
    /// svh fp16 on device
    pub svh: inkwell_cuda::DevBuf,
    /// integer K part
    pub ka: usize,
    /// half-K flag
    pub halfk: bool,
    /// input dim k / output dim n
    pub k: usize,
    pub n: usize,
    /// device scratch: xh[k] + t[n] f32
    pub scratch: inkwell_cuda::DevBuf,
}

/// `ggml_custom_op_t`: EXL3 trellis GEMV `y = svh . H (Wt^T H (suh . x))`.
///
/// # Safety
/// `userdata` = `&Exl3W`; `dst->src[0]` = x (f32 device).
pub(crate) unsafe extern "C" fn exl3_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let w = unsafe { &*ud.cast::<Exl3W>() };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let x = unsafe { inkwell_ggml::ink_tensor_src(dst, 0) };
    let x_dev = unsafe { inkwell_ggml::ink_tensor_data(x) } as *const f32;
    let y = unsafe { inkwell_ggml::ink_tensor_data(dst) } as *mut f32;
    unsafe {
        inkwell_cuda::exl3_gemv_async(w.trel.dev_ptr(), w.suh.dev_ptr(), w.svh.dev_ptr(),
            x_dev, y, w.k, w.n, w.ka, w.halfk, w.scratch.dev_ptr().cast());
    }
}

/// Callback address for the EXL3 GEMV custom op.
#[must_use]
pub fn exl3_cb_addr() -> usize {
    exl3_cb as *const () as usize
}

/// `ggml_custom_op_t`: EXL3 GEMV fed by `src0 * sigmoid(src1)` without a
/// materialized gated intermediate.
///
/// # Safety
/// `userdata` = `&Exl3W`; `dst->src[0..2]` are f32 device vectors.
pub(crate) unsafe extern "C" fn exl3_gated_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let w = unsafe { &*ud.cast::<Exl3W>() };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let a = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, 0)) } as *const f32;
    let gate = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, 1)) } as *const f32;
    let y = unsafe { inkwell_ggml::ink_tensor_data(dst) } as *mut f32;
    unsafe {
        inkwell_cuda::exl3_gemv_gated_async(w.trel.dev_ptr(), w.suh.dev_ptr(), w.svh.dev_ptr(),
            a, gate, y, w.k, w.n, w.ka, w.halfk, w.scratch.dev_ptr().cast());
    }
}

/// Callback address for the gated-input EXL3 GEMV custom op.
#[must_use]
pub fn exl3_gated_cb_addr() -> usize {
    exl3_gated_cb as *const () as usize
}

/// 8-token EXL3 weight: shares `Exl3W` device buffers, owns a wider scratch.
#[derive(Debug)]
pub struct Exl3Blk {
    pub(crate) trel: *const std::ffi::c_void,
    pub(crate) suh: *const std::ffi::c_void,
    pub(crate) svh: *const std::ffi::c_void,
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) ka: usize,
    pub(crate) halfk: bool,
    pub(crate) scratch_len: usize,
    pub(crate) scratch: std::sync::OnceLock<inkwell_cuda::DevBuf>,
}

impl Exl3Blk {
    /// Allocate the 8-row scratch. Called eagerly by `load_st`; idempotent, so
    /// the graph-build call sites may keep calling it.
    pub(crate) fn ensure_scratch(&self) {
        self.scratch.get_or_init(|| inkwell_cuda::DevBuf::new(self.scratch_len));
    }
}

/// `ggml_custom_op_t`: batched EXL3 GEMV — `dst->src[0]` = x `[k, 8]` f32 device.
pub(crate) unsafe extern "C" fn exl3_ntok_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let w = unsafe { &*ud.cast::<Exl3Blk>() };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let x = unsafe { inkwell_ggml::ink_tensor_src(dst, 0) };
    let x_dev = unsafe { inkwell_ggml::ink_tensor_data(x) } as *const f32;
    let y = unsafe { inkwell_ggml::ink_tensor_data(dst) } as *mut f32;
    // Never lazily allocate here: this callback runs inside graph capture.
    let scratch = w.scratch.get().expect("Exl3Blk scratch is allocated eagerly by load_st");
    unsafe {
        inkwell_cuda::exl3_gemv_ntok_async(w.trel, w.suh, w.svh,
            x_dev, y, w.k, w.n, w.ka, w.halfk, scratch.dev_ptr().cast());
    }
}

/// Callback address for the batched EXL3 GEMV custom op.
#[must_use]
pub fn exl3_ntok_cb_addr() -> usize {
    exl3_ntok_cb as *const () as usize
}

/// `ggml_custom_op_t`: device→device copy of src[0] into `*(ud as *mut *mut c_void)`.
/// Captures a graph tensor's data into `block_feats` at compute time.
pub(crate) unsafe extern "C" fn feat_copy_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let s = unsafe { inkwell_ggml::ink_tensor_src(dst, 0) };
    let sp = unsafe { inkwell_ggml::ink_tensor_data(s) };
    let n = (unsafe { inkwell_ggml::ink_tensor_ne(s, 0) } * unsafe { inkwell_ggml::ink_tensor_ne(s, 1) }) as usize * 4;
    let d = unsafe { *ud.cast::<*mut std::ffi::c_void>() };
    unsafe { inkwell_cuda::memcpy_d2d_async(d, sp, n) };
}

/// userdata for the fused conv-step custom op.
#[derive(Debug)]
pub(crate) struct ConvStepArgs {
    pub(crate) state: *mut f32,      // device ptr, conv_state[slot] base
    pub(crate) region_off: i32,      // channel offset inside [3, n_sconv]
    pub(crate) ch: i32,
    pub(crate) n_heads: i32,         // 0 = no dynamic taps
    pub(crate) scale: f32,
    pub(crate) snap: *mut f32,       // nullable per-position state save [3, n_sconv]
}

/// `ggml_custom_op_t`: fused conv shift + ssm_conv + taps + residual + scale.
/// src[0]=x_in [ch], src[1]=w [4,ch], src[2]=dyn [4,nh] (optional).
/// userdata for the fused per-column L2 clip (`clip()`).
pub(crate) struct ClipL2Args { pub(crate) thr: f32, pub(crate) has_w: i32 }

/// `ggml_custom_op_t`: `y = (x*w) * min(1, thr/(||x*w||_2 + eps))` per column.
/// src[0] = x `[d, h]`; src[1] = scale (only when `has_w`). dst = x-shaped.
pub(crate) struct RouterArgs { pub(crate) wscale: f32, pub(crate) wfloor: f32 }

pub(crate) unsafe extern "C" fn router_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*(ud as *const RouterArgs) };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let logits = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, 0)) as *const f32 };
    let bias = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, 1)) as *const f32 };
    let _ = unsafe { inkwell_cuda::router_async(logits.cast(), bias.cast(),
        inkwell_ggml::ink_tensor_data(dst).cast(), 8, 128, a.wscale, a.wfloor) };
}

/// `ggml_custom_op_t`: fused BF16 mlp.gate GEMV + router top-k.
/// srcs = [gate weight, input, bias]; dst[0..8]=weights, dst[8..16]=ids.
pub(crate) unsafe extern "C" fn gate_router_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*(ud as *const RouterArgs) };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let w = unsafe { inkwell_ggml::ink_tensor_src(dst, 0) };
    let x = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, 1)) as *const f32 };
    let bias = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, 2)) as *const f32 };
    let nrows = unsafe { inkwell_ggml::ink_tensor_ne(w, 1) } as i32;
    let ncols2 = (unsafe { inkwell_ggml::ink_tensor_ne(w, 0) } / 2) as i32;
    unsafe { inkwell_cuda::gate_router_async(inkwell_ggml::ink_tensor_data(w), x, bias.cast(),
        inkwell_ggml::ink_tensor_data(dst).cast(), nrows, ncols2, 8, a.wscale, a.wfloor) };
}

pub(crate) struct MixArgs { pub(crate) embd: i32, pub(crate) rows: i32, pub(crate) qcols: i32, pub(crate) scale: f32 }

pub(crate) unsafe extern "C" fn mix_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*(ud as *const MixArgs) };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let st = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, 0)) as *const f32 };
    let q = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, 1)) as *const f32 };
    let _ = unsafe { inkwell_cuda::mix_async(st.cast(), q.cast(),
        inkwell_ggml::ink_tensor_data(dst).cast(), a.embd, a.rows, a.qcols, a.scale) };
}

pub(crate) struct MixPtrsArgs { pub(crate) embd: i32, pub(crate) rows: i32, pub(crate) qcols: i32, pub(crate) scale: f32 }

pub(crate) unsafe extern "C" fn mix_ptrs_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*(ud as *const MixPtrsArgs) };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let nrows = a.rows as usize;
    let mut rows = [std::ptr::null::<f32>(); 9];
    for (j, rp) in rows.iter_mut().enumerate().take(nrows) {
        *rp = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, j as i32)) as *const f32 };
    }
    let q = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, a.rows)) as *const f32 };
    unsafe { inkwell_cuda::mix_ptrs_async(rows.as_ptr(), q,
        inkwell_ggml::ink_tensor_data(dst).cast(), a.embd, a.rows, a.qcols, a.scale) };
}

pub(crate) unsafe extern "C" fn rmsnorm3_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, _ud: *mut std::ffi::c_void) {
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let mut xs = [std::ptr::null::<f32>(); 3];
    let mut ws = [std::ptr::null::<f32>(); 3];
    for i in 0..3 {
        xs[i] = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i as i32)) as *const f32 };
        ws[i] = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, (i + 3) as i32)) as *const f32 };
    }
    unsafe {
        inkwell_cuda::rmsnorm_mul3_async(xs.as_ptr(), ws.as_ptr(),
            inkwell_ggml::ink_tensor_data(dst).cast(), 2304, 1e-6)
    };
}

pub(crate) struct QkvrPrepArgs {
    pub(crate) state: *mut f32,
    pub(crate) kvpos: *const i32,
    pub(crate) kdst: *mut std::ffi::c_void,
    pub(crate) vdst: *mut std::ffi::c_void,
    pub(crate) kvcap: i32,
    pub(crate) k_region_off: i32,
    pub(crate) v_region_off: i32,
    pub(crate) nmax: i32,
    pub(crate) hd: i32,
    pub(crate) nh: i32,
    pub(crate) hkv: i32,
    pub(crate) nrel: i32,
    pub(crate) conv_scale: f32,
    pub(crate) qk_thr: f32,
    pub(crate) rel_thr: f32,
    pub(crate) dyn_src: i32,
    pub(crate) tau_src: i32,
    pub(crate) sink_inp_src: i32,
    pub(crate) kw: *const f32,
    pub(crate) vw: *const f32,
    pub(crate) qw: *const f32,
    pub(crate) rw: *const f32,
    pub(crate) sink_w: *const std::ffi::c_void,
    pub(crate) sink_rel: *const std::ffi::c_void,
    pub(crate) sink_pos: *const std::ffi::c_void,
    pub(crate) sink_nkv: *const i32,
    pub(crate) sink_bias_off: i32,
    pub(crate) sink_ystride: i32,
    pub(crate) sink_nkv_static: i32,
    pub(crate) sink_ncols2: i32,
    pub(crate) sink_mode: i32,
    pub(crate) sink_swa: i32,
    pub(crate) sink_rel_extent: i32,
}

pub(crate) unsafe extern "C" fn qkvr_prep_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*(ud as *const QkvrPrepArgs) };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let src = |i: i32| unsafe {
        inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i)) as *const f32
    };
    let opt_src = |i: i32| if i >= 0 { src(i) } else { std::ptr::null() };
    let sink_inp = opt_src(a.sink_inp_src);
    unsafe {
        inkwell_cuda::attn_qkvr_prep_async(src(0), a.nmax, opt_src(a.dyn_src),
            a.kw, a.vw, a.qw, a.rw, opt_src(a.tau_src),
            a.state, a.k_region_off, a.v_region_off,
            inkwell_ggml::ink_tensor_data(dst).cast(), a.kvpos, a.kdst, a.vdst, a.kvcap,
            a.hd, a.nh, a.hkv, a.nrel, a.conv_scale, a.qk_thr, a.rel_thr,
            a.sink_w, sink_inp, a.sink_rel, a.sink_pos, a.sink_nkv,
            a.sink_bias_off, a.sink_ystride, a.sink_nkv_static, a.sink_ncols2,
            a.sink_mode, a.sink_swa, a.sink_rel_extent)
    };
}

/// `ggml_custom_op_t`: loop-controller tail —
/// y = (cur - tanh(g3[ng+i])*cur) + tanh(g3[i])*msg. srcs = [g3, cur, msg];
/// userdata = forget offset ng, carried as the pointer value.
pub(crate) unsafe extern "C" fn ctrl_apply_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let ng = ud as usize as i32;
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let s = |i: i32| unsafe {
        inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i)) as *const f32
    };
    let n = unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) } as i32;
    unsafe {
        inkwell_cuda::ctrl_apply_async(s(0), s(1), s(2),
            inkwell_ggml::ink_tensor_data(dst).cast(), n, ng)
    };
}

/// `ggml_custom_op_t`: fused ctrl gain/forget GEMV + apply.
/// srcs = [gf_cat weight, gate, cur, msg]; dst [n]; userdata = forget offset fo.
pub(crate) unsafe extern "C" fn gf_apply_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let fo = ud as usize as i32;
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let w = unsafe { inkwell_ggml::ink_tensor_src(dst, 0) };
    let s = |i: i32| unsafe {
        inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i)) as *const f32
    };
    let n = unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) } as i32;
    let is_bf16 = i32::from(unsafe { inkwell_ggml::ink_tensor_type(w) } == BF16);
    unsafe {
        inkwell_cuda::gf_apply_async(inkwell_ggml::ink_tensor_data(w), is_bf16,
            s(1), s(2), s(3), inkwell_ggml::ink_tensor_data(dst).cast(), n, fo)
    };
}

/// `ggml_custom_op_t`: batched k/v_sconv projection GEMV.
/// srcs = [wk, xk, wv, xv]; dst is [32,2].
pub(crate) unsafe extern "C" fn kv_sconv_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, _ud: *mut std::ffi::c_void) {
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let t = |i: i32| unsafe { inkwell_ggml::ink_tensor_src(dst, i) };
    let d = |i: i32| unsafe { inkwell_ggml::ink_tensor_data(t(i)) };
    let wk = t(0);
    let nrows = unsafe { inkwell_ggml::ink_tensor_ne(wk, 1) } as i32;
    let ncols2 = (unsafe { inkwell_ggml::ink_tensor_ne(wk, 0) } / 2) as i32;
    let out = unsafe { inkwell_ggml::ink_tensor_data(dst) as *mut f32 };
    unsafe { inkwell_cuda::kv_sconv_batched_async(d(0), d(2), d(1) as *const f32, d(3) as *const f32,
        out, out.add(nrows as usize), nrows, ncols2) };
}

#[repr(C)]
struct CtrlTriadIo {
    pub(crate) cur: [*const f32; 3],
    pub(crate) msg: [*const f32; 3],
    pub(crate) down: [*const std::ffi::c_void; 3],
    pub(crate) gf: [*const std::ffi::c_void; 3],
    pub(crate) dst: *mut f32,
}

pub(crate) struct CtrlTriadArgs {
    pub(crate) down: [*const std::ffi::c_void; 3],
    pub(crate) gf: [*const std::ffi::c_void; 3],
    pub(crate) fo: i32,
}

/// `ggml_custom_op_t`: batched q/k/v controller triad.
/// srcs = [cur0,msg0,cur1,msg1,cur2,msg2]; dst is [n,3].
pub(crate) unsafe extern "C" fn ctrl_triad_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*(ud as *const CtrlTriadArgs) };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let s = |i: i32| unsafe {
        inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i)) as *const f32
    };
    let io = CtrlTriadIo {
        cur: [s(0), s(2), s(4)],
        msg: [s(1), s(3), s(5)],
        down: a.down,
        gf: a.gf,
        dst: unsafe { inkwell_ggml::ink_tensor_data(dst) as *mut f32 },
    };
    let n = unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) } as i32;
    unsafe { inkwell_cuda::ctrl_triad_async((&io as *const CtrlTriadIo).cast(), n, 1e-6, a.fo) };
}

/// `ggml_custom_op_t`: fused rms2cat + ctrl_down GEMV.
/// srcs = [x0, x1, weight]; dst [nrows] where nrows = weight->ne[1].
pub(crate) unsafe extern "C" fn rms2down_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, _ud: *mut std::ffi::c_void) {
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let s = |i: i32| unsafe {
        inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i)) as *const f32
    };
    let w = unsafe { inkwell_ggml::ink_tensor_src(dst, 2) };
    let n = (unsafe { inkwell_ggml::ink_tensor_ne(w, 0) } / 2) as i32;
    let nrows = unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) } as i32;
    let is_bf16 = i32::from(unsafe { inkwell_ggml::ink_tensor_type(w) } == BF16);
    unsafe {
        inkwell_cuda::rms2down_async(s(0), s(1), inkwell_ggml::ink_tensor_data(w),
            is_bf16, inkwell_ggml::ink_tensor_data(dst).cast(), n, nrows, 1e-6)
    };
}

/// `ggml_custom_op_t`: concat(rms_norm(x0), rms_norm(x1)) in one launch.
/// srcs = [x0, x1]; dst [2n] with x0 in [0..n).
pub(crate) unsafe extern "C" fn rms2cat_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, _ud: *mut std::ffi::c_void) {
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let s = |i: i32| unsafe {
        inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i)) as *const f32
    };
    let n = (unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) } / 2) as i32;
    unsafe {
        inkwell_cuda::rms2cat_async(s(0), s(1),
            inkwell_ggml::ink_tensor_data(dst).cast(), n, 1e-6)
    };
}

/// `ggml_custom_op_t`: kq_b[j + h*nkv] = table[rel_pos[j] + h*ext] - sinks[h].
/// srcs = [table mm [ext, nh], sinks [nh], rel_pos i32 [nkv]].
pub(crate) unsafe extern "C" fn relbias_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, _ud: *mut std::ffi::c_void) {
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let mm = unsafe { inkwell_ggml::ink_tensor_src(dst, 0) };
    let s = |i: i32| unsafe {
        inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i))
    };
    let nkv = unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) } as i32;
    let nh = unsafe { inkwell_ggml::ink_tensor_ne(mm, 1) } as i32;
    let ext = unsafe { inkwell_ggml::ink_tensor_ne(mm, 0) } as i32;
    unsafe {
        inkwell_cuda::relbias_gather_async(inkwell_ggml::ink_tensor_data(mm).cast(),
            s(1).cast(), s(2).cast(), inkwell_ggml::ink_tensor_data(dst).cast(),
            nkv, nh, ext)
    };
}

/// `ggml_custom_op_t`: fixed-capacity rel-bias gather; exact length is src[3].
pub(crate) unsafe extern "C" fn relbias_dyn_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, _ud: *mut std::ffi::c_void) {
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let mm = unsafe { inkwell_ggml::ink_tensor_src(dst, 0) };
    let s = |i: i32| unsafe {
        inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i))
    };
    let cap = unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) } as i32;
    let nh = unsafe { inkwell_ggml::ink_tensor_ne(mm, 1) } as i32;
    let ext = unsafe { inkwell_ggml::ink_tensor_ne(mm, 0) } as i32;
    unsafe {
        inkwell_cuda::relbias_gather_dyn_async(inkwell_ggml::ink_tensor_data(mm).cast(),
            s(1).cast(), s(2).cast(), s(3).cast(), inkwell_ggml::ink_tensor_data(dst).cast(),
            cap, nh, ext)
    };
}

pub(crate) struct RelbiasDynPosArgs {
    pub(crate) mode: i32,
    pub(crate) swa: i32,
    pub(crate) rel_extent: i32,
}

pub(crate) struct SinkRelbiasArgs {
    pub(crate) mode: i32,
    pub(crate) swa: i32,
    pub(crate) rel_extent: i32,
    pub(crate) dynamic: i32,
}

/// `ggml_custom_op_t`: fixed-capacity rel-bias gather whose integer relative
/// positions are computed on device. srcs = [table, sinks, pos, n_kv].
pub(crate) unsafe extern "C" fn relbias_dynpos_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*ud.cast::<RelbiasDynPosArgs>() };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let mm = unsafe { inkwell_ggml::ink_tensor_src(dst, 0) };
    let s = |i: i32| unsafe {
        inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i))
    };
    let cap = unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) } as i32;
    let nh = unsafe { inkwell_ggml::ink_tensor_ne(mm, 1) } as i32;
    let ext = unsafe { inkwell_ggml::ink_tensor_ne(mm, 0) } as i32;
    unsafe {
        inkwell_cuda::relbias_gather_dynpos_async(inkwell_ggml::ink_tensor_data(mm).cast(),
            s(1).cast(), s(2).cast(), s(3).cast(), inkwell_ggml::ink_tensor_data(dst).cast(),
            cap, nh, ext, a.mode, a.swa, a.rel_extent)
    };
}

/// `ggml_custom_op_t`: fused BF16 sink projection + rel-bias dot/gather.
/// srcs = [sink weight, input, BF16 padded rel-bias, r, pos/rel_pos, optional n_kv].
pub(crate) unsafe extern "C" fn sink_relbias_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*ud.cast::<SinkRelbiasArgs>() };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let t = |i: i32| unsafe { inkwell_ggml::ink_tensor_src(dst, i) };
    let d = |i: i32| unsafe { inkwell_ggml::ink_tensor_data(t(i)) };
    let ws = t(0);
    let nh = unsafe { inkwell_ggml::ink_tensor_ne(ws, 1) } as i32;
    let ncols2 = (unsafe { inkwell_ggml::ink_tensor_ne(ws, 0) } / 2) as i32;
    let y_stride = unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) } as i32;
    let d_nkv = if a.dynamic != 0 { d(5).cast() } else { std::ptr::null() };
    unsafe {
        inkwell_cuda::sink_relbias_fused_async(d(0), d(1).cast(), d(2), d(3).cast(),
            d(4), d_nkv, inkwell_ggml::ink_tensor_data(dst).cast(), y_stride, nh,
            y_stride, ncols2, a.mode, a.swa, a.rel_extent)
    };
}

/// `ggml_custom_op_t`: fused BF16 sink projection + compact rel-bias table.
/// srcs = [sink weight, input, BF16 padded rel-bias, r].
pub(crate) unsafe extern "C" fn sink_relbias_table_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, _ud: *mut std::ffi::c_void) {
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let t = |i: i32| unsafe { inkwell_ggml::ink_tensor_src(dst, i) };
    let d = |i: i32| unsafe { inkwell_ggml::ink_tensor_data(t(i)) };
    let ws = t(0);
    let nh = unsafe { inkwell_ggml::ink_tensor_ne(ws, 1) } as i32;
    let ncols2 = (unsafe { inkwell_ggml::ink_tensor_ne(ws, 0) } / 2) as i32;
    let rel_extent = unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) } as i32 - 1;
    unsafe {
        inkwell_cuda::sink_relbias_table_async(d(0), d(1).cast(), d(2), d(3).cast(),
            inkwell_ggml::ink_tensor_data(dst).cast(), nh, ncols2, rel_extent)
    };
}

pub(crate) unsafe extern "C" fn clip_l2_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*ud.cast::<ClipL2Args>() };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let x = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, 0)) as *const f32 };
    let w = if a.has_w != 0 {
        unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, 1)) as *const f32 }
    } else { std::ptr::null() };
    let y = unsafe { inkwell_ggml::ink_tensor_data(dst) } as *mut f32;
    let d = unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) } as i32;
    let h = (unsafe { inkwell_ggml::ink_tensor_ne(dst, 1) } * unsafe { inkwell_ggml::ink_tensor_ne(dst, 2) }) as i32;
    unsafe { inkwell_cuda::clip_l2_async(x, w, y, d, h, a.thr) };
}

/// userdata for the multi-projection EXL3 gemv (wq/gate/rel/wk/wv on parallel streams).
pub(crate) struct Exl3MzArgs { pub(crate) ws: [*const Exl3W; 6], pub(crate) xidx: [i32; 6], pub(crate) nz: i32 }

/// `ggml_custom_op_t`: `nz` EXL3 projections on parallel side streams.
/// src[i] = the i-th distinct input tensor; per-proj input picked via `xidx`.
/// dst `[n_max, nz]` — proj z's output lives in column z (`dst + z*n_max`).
pub(crate) unsafe extern "C" fn exl3_mz_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*ud.cast::<Exl3MzArgs>() };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let y = unsafe { inkwell_ggml::ink_tensor_data(dst) } as *mut f32;
    let nz = a.nz as usize;
    let mut trel = [std::ptr::null::<std::ffi::c_void>(); 8];
    let mut suh = [std::ptr::null::<std::ffi::c_void>(); 8];
    let mut svh = [std::ptr::null::<std::ffi::c_void>(); 8];
    let mut x = [std::ptr::null::<f32>(); 8];
    let mut scr = [std::ptr::null_mut::<f32>(); 8];
    let mut kk = [0i64; 8];
    let mut nn = [0i64; 8];
    let mut ka = [0i64; 8];
    let mut hk = [0i64; 8];
    for z in 0..nz {
        let w = unsafe { &*a.ws[z] };
        trel[z] = w.trel.dev_ptr();
        suh[z] = w.suh.dev_ptr();
        svh[z] = w.svh.dev_ptr();
        x[z] = unsafe { inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, a.xidx[z])) as *const f32 };
        scr[z] = w.scratch.dev_ptr().cast();
        kk[z] = w.k as i64;
        nn[z] = w.n as i64;
        ka[z] = w.ka as i64;
        hk[z] = w.halfk as i64;
    }
    let n_max = unsafe { inkwell_ggml::ink_tensor_ne(dst, 0) };
    unsafe {
        inkwell_cuda::exl3_gemv_mz_async(&trel[..nz], &suh[..nz], &svh[..nz], &x[..nz],
            y, n_max, &scr[..nz], &kk[..nz], &nn[..nz], &ka[..nz], &hk[..nz])
    };
}

pub(crate) unsafe extern "C" fn conv_step_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*ud.cast::<ConvStepArgs>() };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let src = |i: i32| unsafe {
        inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i)) as *const f32
    };
    let dyn_p = if a.n_heads > 0 { src(2) } else { std::ptr::null() };
    unsafe {
        inkwell_cuda::conv_step_async(src(0), a.state, a.region_off, src(1), dyn_p,
            a.ch, a.n_heads, a.scale,
            inkwell_ggml::ink_tensor_data(dst).cast(), a.snap);
    }
}

pub(crate) unsafe extern "C" fn conv_step_add_cb(dst: *mut std::ffi::c_void, _ith: i32, _nth: i32, ud: *mut std::ffi::c_void) {
    let a = unsafe { &*ud.cast::<ConvStepArgs>() };
    unsafe { inkwell_cuda::set_stream(inkwell_ggml::cuda_stream()) };
    let src = |i: i32| unsafe {
        inkwell_ggml::ink_tensor_data(inkwell_ggml::ink_tensor_src(dst, i)) as *const f32
    };
    let dyn_p = if a.n_heads > 0 { src(2) } else { std::ptr::null() };
    let residual = src(if a.n_heads > 0 { 3 } else { 2 });
    unsafe {
        inkwell_cuda::conv_step_add_async(src(0), a.state, a.region_off, src(1), dyn_p, residual,
            a.ch, a.n_heads, a.scale,
            inkwell_ggml::ink_tensor_data(dst).cast(), a.snap);
    }
}
