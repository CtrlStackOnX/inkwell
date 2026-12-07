//! Safe-ish wrappers over the raw `inkwell-ggml` FFI: owned context,
//! tensors, buffers, backend and graph compute.
use std::ffi::c_void;

/// Opaque ggml object pointer.
#[derive(Debug, Copy, Clone)]
pub struct Ptr(pub *mut c_void);

impl Ptr {
    /// Null check.
    #[must_use]
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }
}

/// Cache a boolean env switch so hot paths never call `getenv` again.
///
/// Shared by every module of this crate: one process-lifetime [`OnceLock`]
/// per call site, keyed by the `&'static` cell the caller owns.
pub(crate) fn env_flag(cell: &'static std::sync::OnceLock<bool>, name: &'static str) -> bool {
    *cell.get_or_init(|| std::env::var_os(name).is_some())
}

/// Custom op with an `F32` output, `ne = [ne0, ne1, ne2, ne3]`, over `args`.
///
/// A custom op takes at most [`MAX_CUSTOM_ARGS`] source tensors (`GGML_MAX_SRC`)
/// and every host call site is a graph-build-time op, so the argument array
/// stays on the stack: a `Vec` per op was one heap allocation per rebuild.
///
/// # Panics
/// If `args.len() > MAX_CUSTOM_ARGS`.
#[must_use]
#[expect(clippy::not_unsafe_ptr_arg_deref, reason = "`ud` is handed to ggml verbatim; the callback owns its validity")]
pub fn custom(c: Ptr, ne: [i64; 4], args: &[Ptr], cb: usize, ud: *mut c_void) -> Ptr {
    assert!(args.len() <= MAX_CUSTOM_ARGS,
        "custom op passed {} source tensors; ggml allows {MAX_CUSTOM_ARGS}", args.len());
    let mut argv = [std::ptr::null_mut(); MAX_CUSTOM_ARGS];
    for (dst, src) in argv.iter_mut().zip(args) {
        *dst = src.0;
    }
    let n_args = i32::try_from(args.len()).expect("custom op arg count fits i32");
    Ptr(unsafe { inkwell_ggml::ink_custom_4d(c.0, 0 /* F32 */, ne[0], ne[1], ne[2], ne[3],
        argv.as_mut_ptr(), n_args, cb, ud) })
}

/// Source-tensor limit of one custom op (`GGML_MAX_SRC` in ggml).
pub const MAX_CUSTOM_ARGS: usize = 10;


/// The whole compute context: ggml context + cuda backend.
#[derive(Debug)]
pub struct Rt {
    ctx: Ptr,
    backend: Ptr,
    buft: Ptr,
}

impl Rt {
    /// Init on CUDA device 0.
    ///
    /// # Panics
    /// If backend init fails.
    #[must_use]
    pub fn cuda() -> Self {
        unsafe {
            let ctx = Ptr(inkwell_ggml::ink_ctx_new());
            let backend = Ptr(inkwell_ggml::ink_backend_cuda(0));
            assert!(!backend.is_null(), "cuda backend init");
            let buft = Ptr(inkwell_ggml::ink_cuda_buft(0));
            Self { ctx, backend, buft }
        }
    }

    /// Device buffer type.
    #[must_use]
    pub fn device_buft(&self) -> Ptr {
        self.buft
    }

    /// The CUDA backend instance owned (and freed on drop) by this `Rt`.
    ///
    /// Every consumer must reuse this pointer instead of calling
    /// `ink_backend_cuda(0)` again: a second handle is never freed by
    /// [`Rt::drop`], so it leaks the context/stream/cublas state it holds.
    #[must_use]
    pub fn backend(&self) -> Ptr {
        self.backend
    }

    /// Allocate a ggml buffer of `bytes` on `buft`.
    ///
    /// # Panics
    /// On allocation failure.
    #[must_use]
    pub fn buf(&self, buft: Ptr, bytes: usize) -> Buf {
        let b = unsafe { inkwell_ggml::ink_buf_alloc(buft.0, bytes) };
        assert!(!b.is_null(), "buf alloc {bytes}");
        Buf { ptr: Ptr(b), len: bytes }
    }

    /// The ggml context.
    #[must_use]
    pub fn ctx(&self) -> Ptr {
        self.ctx
    }
}

impl Drop for Rt {
    fn drop(&mut self) {
        unsafe {
            inkwell_ggml::ink_backend_free(self.backend.0);
            inkwell_ggml::ink_ctx_free(self.ctx.0);
        }
    }
}

/// A ggml buffer (device or host-pinned) together with the byte length the
/// allocator handed out, so [`Buf::assign`] can reject an out-of-bounds view.
#[derive(Debug, Clone, Copy)]
pub struct Buf {
    ptr: Ptr,
    len: usize,
}

impl Buf {
    /// The underlying ggml buffer pointer.
    #[must_use]
    pub fn ptr(&self) -> Ptr {
        self.ptr
    }

    /// Point `t`'s data at `self[offset..]`.
    ///
    /// # Panics
    /// If `t` does not fit in the buffer at `offset`. Assigning past the end
    /// used to place the tensor's bytes in whatever memory followed the
    /// allocation, which silently corrupted the neighbouring buffers.
    pub fn assign(&self, t: Ptr, offset: usize) {
        assert!(span_fits(self.len, offset, t::nbytes(t)),
            "tensor at offset {offset} with {} B does not fit in the {}-byte buf",
            t::nbytes(t), self.len);
        unsafe { inkwell_ggml::ink_tensor_assign(t.0, self.ptr.0, offset) };
    }
}

/// Whether a `nbytes`-sized tensor at `offset` fits in a `len`-byte buffer.
///
/// Split out so the bounds arithmetic (including the `offset + nbytes` wrap
/// that a `usize::MAX` offset would cause) is testable without a device.
fn span_fits(len: usize, offset: usize, nbytes: usize) -> bool {
    offset.checked_add(nbytes).is_some_and(|end| end <= len)
}

/// Tensor creation + ops, all taking `rt`.
///
/// `c` = the ggml context pointer.
#[expect(clippy::too_many_arguments)]
pub mod t {
    use super::{custom, Ptr};

    /// Create tensor `ne[..]` of ggml `ty` (use ggml type ids).
    ///
    /// # Panics
    /// If `ne.len() > i32::MAX`.
    #[must_use]
    pub fn new(c: Ptr, ty: i32, ne: &[i64]) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_tensor(c.0, ty, i32::try_from(ne.len()).expect("nd"), ne.as_ptr()) })
    }

    macro_rules! op2 {
        ($name:ident, $ffi:ident) => {
            #[must_use]
            pub fn $name(c: Ptr, a: Ptr, b: Ptr) -> Ptr {
                Ptr(unsafe { inkwell_ggml::$ffi(c.0, a.0, b.0) })
            }
        };
    }
    op2!(mul_mat, ink_mul_mat);
    /// `mul_mat` fast-path: Q8_0 weights route to the dp4a i8 GEMV custom op;
    /// everything else falls back to the ggml kernel.
    #[must_use]
    pub fn mmq(c: Ptr, w: Ptr, x: Ptr) -> Ptr {
        let wt = unsafe { inkwell_ggml::ink_tensor_type(w.0) };
        if wt == 8 || wt == 14 || wt == 13 {
            let nrows = unsafe { inkwell_ggml::ink_tensor_ne(w.0, 1) };
            custom(c, [nrows, 1, 1, 1], &[w, x], crate::runner::dense_cb_addr(), std::ptr::null_mut())
        } else {
            mul_mat(c, w, x)
        }
    }
    /// Fused decode attention custom op: returns [hd*nh, 1].
    #[must_use]
    pub fn attn_fused(c: Ptr, k_view: Ptr, v_view: Ptr, q3: Ptr, kq_b: Ptr, mask: Ptr, hd: i64, nh: i64) -> Ptr {
        custom(c, [hd * nh, 1, 1, 1], &[k_view, v_view, q3, kq_b, mask],
            crate::runner::attn_cb_addr(), std::ptr::null_mut())
    }
    /// Shape-invariant decode attention custom op; src[5] is the device n_kv scalar.
    #[must_use]
    pub fn attn_fused_dyn(c: Ptr, k_view: Ptr, v_view: Ptr, q3: Ptr, kq_b: Ptr, mask: Ptr, n_kv_dev: Ptr, hd: i64, nh: i64, userdata: *mut std::ffi::c_void) -> Ptr {
        custom(c, [hd * nh, 1, 1, 1], &[k_view, v_view, q3, kq_b, mask, n_kv_dev],
            crate::runner::attn_dyn_cb_addr(), userdata)
    }
    op2!(mul, ink_mul);
    op2!(add, ink_add);
    op2!(sub, ink_sub);
    op2!(div, ink_div);
    op2!(get_rows, ink_get_rows);
    op2!(repeat, ink_repeat);
    /// concat on `dim`.
    #[must_use]
    pub fn concat(c: Ptr, a: Ptr, b: Ptr, dim: i32) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_concat(c.0, a.0, b.0, dim) })
    }
    /// `set_rows` (dst, src, idx).
    #[must_use]
    pub fn set_rows(c: Ptr, a: Ptr, b: Ptr, idx: Ptr) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_set_rows(c.0, a.0, b.0, idx.0) })
    }
    /// `argsort_top_k`.
    #[must_use]
    pub fn argsort_top_k(c: Ptr, a: Ptr, k: i32) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_argsort_top_k(c.0, a.0, k) })
    }

    macro_rules! op1 {
        ($name:ident, $ffi:ident) => {
            #[must_use]
            pub fn $name(c: Ptr, a: Ptr) -> Ptr {
                Ptr(unsafe { inkwell_ggml::$ffi(c.0, a.0) })
            }
        };
    }
    op1!(sigmoid, ink_sigmoid);
    op1!(tanh, ink_tanh);
    op1!(sqr, ink_sqr);
    op1!(sqrt, ink_sqrt);
    op1!(log, ink_log);
    /// `sum_rows`.
    #[must_use]
    pub fn sum_rows(c: Ptr, a: Ptr) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_sum_rows(c.0, a.0) })
    }
    op1!(cont, ink_cont);
    op1!(transpose, ink_transpose);

    /// `rms_norm`.
    #[must_use]
    pub fn rms_norm(c: Ptr, a: Ptr, eps: f32) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_rms_norm(c.0, a.0, eps) })
    }
    /// `scale`.
    #[must_use]
    pub fn scale(c: Ptr, a: Ptr, s: f32) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_scale(c.0, a.0, s) })
    }
    /// `scale_bias`.
    #[must_use]
    pub fn scale_bias(c: Ptr, a: Ptr, s: f32, b: f32) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_scale_bias(c.0, a.0, s, b) })
    }
    /// `clamp`.
    #[must_use]
    pub fn clamp(c: Ptr, a: Ptr, lo: f32, hi: f32) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_clamp(c.0, a.0, lo, hi) })
    }
    /// fill a (dest-shaped) tensor with `v`.
    #[must_use]
    pub fn fill(c: Ptr, a: Ptr, v: f32) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_fill(c.0, a.0, v) })
    }
    /// permute axes.
    #[must_use]
    pub fn permute(c: Ptr, a: Ptr, a0: i32, a1: i32, a2: i32, a3: i32) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_permute(c.0, a.0, a0, a1, a2, a3) })
    }
    /// reshape 2d.
    #[must_use]
    pub fn reshape2(c: Ptr, a: Ptr, n0: i64, n1: i64) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_reshape_2d(c.0, a.0, n0, n1) })
    }
    /// reshape 3d.
    #[must_use]
    pub fn reshape3(c: Ptr, a: Ptr, n0: i64, n1: i64, n2: i64) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_reshape_3d(c.0, a.0, n0, n1, n2) })
    }
    /// reshape 4d.
    #[must_use]
    pub fn reshape4(c: Ptr, a: Ptr, n0: i64, n1: i64, n2: i64, n3: i64) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_reshape_4d(c.0, a.0, n0, n1, n2, n3) })
    }
    /// view 1d. `n` is a length in elements; `off` is a byte offset into `a`
    /// (ggml `ggml_view_1d` semantics), so an f32 row index must be `* 4`.
    #[must_use]
    pub fn view1(c: Ptr, a: Ptr, n: i64, off: i64) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_view_1d(c.0, a.0, n, off) })
    }
    /// view 2d.
    #[must_use]
    pub fn view2(c: Ptr, a: Ptr, n0: i64, n1: i64, row_stride: i64, off: i64) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_view_2d(c.0, a.0, n0, n1, row_stride, off) })
    }
    /// view 3d.
    #[must_use]
    pub fn view3(c: Ptr, a: Ptr, n0: i64, n1: i64, n2: i64, s1: i64, s2: i64, off: i64) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_view_3d(c.0, a.0, n0, n1, n2, s1, s2, off) })
    }
    /// `cast`.
    #[must_use]
    pub fn cast(c: Ptr, a: Ptr, ty: i32) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_cast(c.0, a.0, ty) })
    }
    /// `soft_max_ext`.
    #[must_use]
    pub fn soft_max(c: Ptr, a: Ptr, mask: Ptr, scale: f32, mb: f32) -> Ptr {
        Ptr(unsafe { inkwell_ggml::ink_soft_max_ext(c.0, a.0, mask.0, scale, mb) })
    }
    /// mark output.
    pub fn output(t: Ptr) {
        unsafe { inkwell_ggml::ink_set_output(t.0) };
    }
    /// `nbytes`.
    #[must_use]
    pub fn nbytes(t: Ptr) -> usize {
        unsafe { inkwell_ggml::ink_tensor_nbytes(t.0) }
    }
    /// host → tensor.
    ///
    /// # Safety
    /// `src` must be `n` readable bytes.
    pub unsafe fn set(t: Ptr, src: *const u8, off: usize, n: usize) {
        unsafe { inkwell_ggml::ink_tensor_set(t.0, src.cast(), off, n) };
    }
    /// tensor → host.
    ///
    /// # Safety
    /// `dst` must be `n` writable bytes.
    pub unsafe fn get(t: Ptr, dst: *mut u8, off: usize, n: usize) {
        unsafe { inkwell_ggml::ink_tensor_get(t.0, dst.cast(), off, n) };
    }
    /// `build_forward_expand`.
    pub fn build_forward(g: Ptr, out: Ptr) {
        unsafe { inkwell_ggml::ink_build_forward(g.0, out.0) };
    }
    /// ne[i].
    #[must_use]
    pub fn ne(t: Ptr, i: i32) -> i64 {
        unsafe { inkwell_ggml::ink_ne(t.0, i) }
    }
    /// nb[i].
    #[must_use]
    pub fn nb(t: Ptr, i: i32) -> i64 {
        unsafe { inkwell_ggml::ink_nb(t.0, i) }
    }
}

#[cfg(test)]
mod tests {
    use super::{span_fits, MAX_CUSTOM_ARGS};

    #[test]
    fn span_fits_accepts_a_tensor_that_ends_exactly_at_the_limit() {
        assert!(span_fits(1024, 0, 1024));
        assert!(span_fits(1024, 512, 512));
        assert!(span_fits(1024, 1024, 0), "an empty tensor fits at the end");
    }

    #[test]
    fn span_fits_rejects_an_overrun() {
        assert!(!span_fits(1024, 512, 513));
        assert!(!span_fits(1024, 1025, 0));
        // the 8 MiB `in_buf` at 128k ctx: 8 inputs of ~2.1 MiB each ran 16 MiB past it
        assert!(!span_fits(8 << 20, 8 << 20, 4));
    }

    #[test]
    fn span_fits_rejects_a_wrapping_offset() {
        assert!(!span_fits(8 << 20, usize::MAX, 4), "offset + nbytes must not wrap");
    }

    /// `custom` keeps its argument array on the stack, so the limit is ggml's.
    #[test]
    fn custom_op_arg_limit_matches_ggml_max_src() {
        assert_eq!(MAX_CUSTOM_ARGS, 10);
    }
}
