//! FFI bindings for the inkwell CUDA kernels + a minimal device
//! buffer wrapper over `libcudart`.
//!
//! GPU kernels stay CUDA (`sm_61`); only host orchestration is Rust.

use std::ffi::c_void;



#[link(name = "cudart")]
extern "C" {
    pub fn ink_launch_mix(st: *const std::ffi::c_void, q: *const std::ffi::c_void, out: *mut std::ffi::c_void,
        embd: i32, rows: i32, qcols: i32, scale: f32, stream: *mut std::ffi::c_void);
    fn ink_launch_mix_ptrs(rows: *const *const f32, q: *const f32, out: *mut f32,
        embd: i32, nrows: i32, qcols: i32, scale: f32, stream: *mut std::ffi::c_void);
    fn ink_launch_rmsnorm_mul3(xs: *const *const f32, ws: *const *const f32, out: *mut f32,
        n: i32, eps: f32, stream: *mut std::ffi::c_void);
    pub fn ink_launch_router(logits: *const std::ffi::c_void, bias: *const std::ffi::c_void,
        out: *mut std::ffi::c_void, k: i32, n_exp: i32, wscale: f32, wfloor: f32, stream: *mut std::ffi::c_void);
    fn ink_launch_gate_router(w: *const std::ffi::c_void, x: *const f32, bias: *const std::ffi::c_void,
        out: *mut std::ffi::c_void, nrows: i32, ncols2: i32, k: i32, wscale: f32, wfloor: f32, stream: *mut std::ffi::c_void);

    fn cudaMalloc(p: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaGetDeviceCount(c: *mut i32) -> i32;
    fn cudaDriverGetVersion(driver_version: *mut i32) -> i32;
    fn cudaRuntimeGetVersion(runtime_version: *mut i32) -> i32;
    fn cudaGetErrorString(error: i32) -> *const std::ffi::c_char;
    fn cudaFree(p: *mut c_void) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
    fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32, stream: *mut c_void) -> i32;
    fn cudaStreamCreateWithFlags(s: *mut *mut c_void, flags: u32) -> i32;
    fn cudaStreamSynchronize(s: *mut c_void) -> i32;
    fn cudaEventCreateWithFlags(e: *mut *mut c_void, flags: u32) -> i32;
    fn cudaEventDestroy(e: *mut c_void) -> i32;
    fn cudaEventSynchronize(e: *mut c_void) -> i32;
    fn cudaEventRecord(e: *mut c_void, s: *mut c_void) -> i32;
    fn cudaStreamWaitEvent(s: *mut c_void, e: *mut c_void, flags: u32) -> i32;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn cudaHostAlloc(pp: *mut *mut c_void, size: usize, flags: u32) -> i32;
    fn cudaFreeHost(p: *mut c_void) -> i32;
    fn cudaHostRegister(p: *mut c_void, bytes: usize, flags: u32) -> i32;
    fn cudaHostGetDevicePointer(dst: *mut *mut c_void, src: *mut c_void, flags: u32) -> i32;
    fn cudaDeviceSynchronize() -> i32;
}

#[link(name = "nvidia-ml")]
extern "C" {
    fn nvmlInit_v2() -> i32;
    fn nvmlDeviceGetHandleByIndex_v2(index: u32, device: *mut *mut c_void) -> i32;
    fn nvmlDeviceGetComputeRunningProcesses_v2(device: *mut c_void, count: *mut u32, infos: *mut NvmlProcessInfo) -> i32;
}

/// Device layout for one quantized KV cache pass. Must match `InkKvQSlot` in kernels.cu.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct KvQSlot {
    pub kq: *mut u8,
    pub vq: *mut u8,
    pub meta: *mut u8,
    pub khp: *mut u8,
    pub vhp: *mut u8,
    pub cap: i32,
    pub hp_cap: i32,
    pub swa: i32,
    pub sinks: i32,
    pub local: i32,
    pub is_swa: i32,
    pub fmt: i32,
    pub krow: i32,
    pub vrow: i32,
    pub mrow: i32,
    pub hv_rot: i32,
    pub hk_rot: i32,
    pub mf_k: *mut u8,
    pub mf_v: *mut u8,
    pub mf_m: *mut u8,
    pub mf_pages: i32,
    pub pkv_pat: *mut f32,
    pub pkv_idx: *mut u8,
    pub pkv_npat: *mut i32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct NvmlProcessInfo {
    pid: u32,
    used_gpu_memory: u64,
    gpu_instance_id: u32,
    compute_instance_id: u32,
}

extern "C" {
    fn ink_launch_dequant_iq2_xxs(vx: *const c_void, y: *mut f32, nblocks: i64, stream: *mut c_void);
    fn ink_launch_pipe_resolve(am: *const u32, embd: *const c_void, row_stride: i64, idout: *mut i32, row: *mut f32, nblocks: i64, stream: *mut c_void);
    fn ink_launch_dequant_iq1_s(vx: *const c_void, y: *mut f32, nblocks: i64, stream: *mut c_void);
    fn ink_launch_mmvq_nvfp4(w: *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, stream: *mut c_void);
    fn ink_launch_mmvq_iq1_s(w: *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, stream: *mut c_void);
    fn ink_launch_mmvq_iq2_xxs(w: *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, stream: *mut c_void);
    fn ink_launch_mmvq_iq2_xxs_moe(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_mmvq_iq2_xxs_moe_i8(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_mmvq_q2_0_moe(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_mmvq_q2_0_moe_i8(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_mmvq_q8_0_moe_i8(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_mmvq_q8_0_i8(w: *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, stream: *mut c_void);
    fn ink_launch_mmvq_q6_k_i8(w: *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, stream: *mut c_void);
    fn ink_launch_attn_decode(K: *const c_void, V: *const c_void, Q: *const f32, bias: *const f32, mask: *const f32, out: *mut f32, nh: i64, hkv: i64, n_kv: i64, hd: i64, k_s1: i64, k_s2: i64, v_s1: i64, v_s2: i64, q_s2: i64, b_s2: i64, scale: f32, kv16: i32, stream: *mut c_void);
    fn ink_launch_attn_decode_dyn(K: *const c_void, V: *const c_void, Q: *const f32, bias: *const f32, mask: *const f32, out: *mut f32, nh: i64, hkv: i64, d_nkv: *const i32, hd: i64, cap: i64, k_s1: i64, k_s2: i64, v_s1: i64, v_s2: i64, q_s2: i64, b_s2: i64, scale: f32, kv16: i32, use_split: i32, allow_gqa: i32, chunk_len: i32, split_min: i64, stream: *mut c_void);
    fn ink_launch_kvq_append(kcur: *const f32, vcur: *const f32, pos: *const i32, slot: *const KvQSlot, dep: *mut f32, stream: *mut c_void);
    fn ink_launch_kvq_write_batch(k: *const f32, v: *const f32, slot: *const KvQSlot, c: i32, pos0: i32, stream: *mut c_void);
    fn ink_launch_kvq_build_mf_summary(slot: *const KvQSlot, page0: i32, n_pages: i32, stream: *mut c_void);
    fn ink_launch_attn_kvq_dyn(slot: *const KvQSlot, pos: *const i32, d_nkv: *const i32, q: *const c_void, bias: *const c_void, mask: *const c_void, out: *mut c_void, nh: i64, cap: i64, q_s2: i64, b_s2: i64, scale: f32, chunk_len: i32, mask_zero: i32, bias_mode: i32, swa: i32, rel_extent: i32, stream: *mut c_void) -> i32;
    fn ink_launch_mmvq_iq2_s_moe_i8(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_mmvq_iq2_xs_moe_i8(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_mmvq_q5_k_i8(w: *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, stream: *mut c_void);
    fn ink_launch_mmvq_iq1_s_moe(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_mmvq_nvfp4_moe(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_mmvq_nvfp4_moe_i8(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_situ_pair(gu: *const f32, sgu: *const f32, hid: *mut f32, beta: f32, lin_beta: f32, ncols: i64, nslots: i64, stream: *mut c_void);
    fn ink_launch_exl3_gemv(trel: *const c_void, suh: *const c_void, svh: *const c_void, x: *const f32, y: *mut f32, k: i64, n: i64, ka: i64, halfk: i64, scratch: *mut f32, stream: *mut c_void);
    fn ink_launch_exl3_gemv_x2(trel: *const c_void, suh: *const c_void, svh: *const c_void, x0: *const f32, x1: *const f32, y0: *mut f32, y1: *mut f32, k: i64, n: i64, ka: i64, halfk: i64, scratch: *mut f32, stream: *mut c_void);
    fn ink_launch_exl3_gemv_gated(trel: *const c_void, suh: *const c_void, svh: *const c_void, a: *const f32, gate: *const f32, y: *mut f32, k: i64, n: i64, ka: i64, halfk: i64, scratch: *mut f32, stream: *mut c_void);
    fn ink_launch_exl3_gemv_ntok(trel: *const c_void, suh: *const c_void, svh: *const c_void, x: *const f32, y: *mut f32, k: i64, n: i64, ka: i64, halfk: i64, scratch: *mut f32, stream: *mut c_void);
    fn ink_launch_exl3_moe(dg: *const c_void, du: *const c_void, dd: *const c_void, ids: *const i32, x: *const f32, xh: *mut f32, gu: *mut f32, hid: *mut f32, dn: *mut f32, w: *const f32, out: *mut f32, nslots: i32, stream: *mut c_void, staging: *mut c_void, sdescs_g: *mut c_void, sdescs_u: *mut c_void, sdescs_d: *mut c_void, on_dev: i32, v2_descs_ok: i32, conv_w: *const f32, conv_res: *const f32, conv_state: *mut f32, conv_region_off: i32, conv_scale: f32);
    fn ink_launch_exl3_moe_cached(dg: *const c_void, du: *const c_void, dd: *const c_void, ids: *const i32, x: *const f32, xh: *mut f32, gu: *mut f32, hid: *mut f32, dn: *mut f32, w: *const f32, out: *mut f32, nslots: i32, stream: *mut c_void, cache: *mut c_void, tag: *mut i32, map: *mut i32, miss: *mut i32, cnt: *mut i32, k: i32, slot_proj: i64, sdescs_g: *mut c_void, sdescs_u: *mut c_void, sdescs_d: *mut c_void, v2_descs_ok: i32, ptag: *const i32, pready: *const i32, bank: *mut c_void, pf_hit: *mut i32, hm: *mut i32, gexp: *const i32, soff: *mut u64, fl: *mut i32, conv_w: *const f32, conv_res: *const f32, conv_state: *mut f32, conv_region_off: i32, conv_scale: f32);
    fn ink_launch_exl3_moe_ntok(dg: *const c_void, du: *const c_void, dd: *const c_void, x8: *const f32, ids8: *const i32, w8: *const f32, out8: *mut f32, xh_e: *mut f32, gu_e: *mut f32, hid_e: *mut f32, dn_e: *mut f32, uids: *mut i32, eids: *mut i32, euni: *mut i32, etok: *mut i32, estart: *mut i32, epos: *mut i32, unexp: *mut i32, cache: *mut c_void, tag: *mut i32, map: *mut i32, miss: *mut i32, cnt: *mut i32, k: i32, slot_proj: i64, sdescs_g: *mut c_void, sdescs_u: *mut c_void, sdescs_d: *mut c_void, on_dev: i32, v2_descs_ok: i32, stream: *mut c_void, key_base: i32, nslots: i32, hm: *mut i32, gexp: *const i32, soff: *mut u64, fl: *mut i32);
    fn ink_launch_exl3_pf_clear(pready: *mut i32, side: *mut c_void);
    fn ink_launch_exl3_prefetch2(dg: *const c_void, du: *const c_void, dd: *const c_void,
        hist: *const i32, tag: *const i32, bank: *mut c_void, ptag: *mut i32, pready: *mut i32,
        pf_map: *mut i32, pf_miss: *mut i32, nslots: i32, k: i32, slot_proj: i64, side: *mut c_void,
        reuse_event: *mut c_void);
    fn ink_launch_exl3_copy8(src: *const c_void, dst: *mut c_void, stream: *mut c_void);
    fn ink_device_info(major: *mut i32, minor: *mut i32, name: *mut std::ffi::c_char, name_cap: i32) -> i32;
    fn ink_ch2nopless_startup() -> i32;
    fn ink_ch2dense_startup() -> i32;
    fn ink_launch_exl3_stage(dg: *const c_void, du: *const c_void, dd: *const c_void, ids: *const i32, staging: *mut c_void, sg: *mut c_void, su: *mut c_void, sd: *mut c_void, stream: *mut c_void);
    fn ink_launch_draft_mix(f: *const f32, a: *const f32, w: *const f32, o: *mut f32, rows: i32, tstride: i32, ch: i32, eps: f32, s: *mut c_void);
    fn ink_launch_draft_rms(x: *const f32, res: *const f32, w: *const f32, o: *mut f32, ro: *mut f32, n: i32, ch: i32, eps: f32, s: *mut c_void);
    fn ink_launch_draft_rope(x: *mut f32, pos: *const i32, n: i32, nh: i32, hd: i32, theta: f32, s: *mut c_void);
    fn ink_launch_draft_kvwrite(kc: *mut f32, vc: *mut f32, k: *const f32, v: *const f32, pos: *const i32, n: i32, kvch: i32, s: *mut c_void);
    fn ink_launch_draft_attn(q: *const f32, kc: *const f32, vc: *const f32, kb: *const f32, vb: *const f32, o: *mut f32, c: i32, win_lo: i32, nb: i32, nkv: i32, g: i32, hd: i32, s: *mut c_void);
    fn ink_launch_draft_silu(g: *const f32, u: *const f32, x: *mut f32, n: i32, ff: i32, s: *mut c_void);
    fn ink_launch_draft_gru(raw: *const f32, bias: *const f32, st: *mut f32, lat: *mut f32, r: i32, s: *mut c_void);
    fn ink_launch_draft_add3(a: *const f32, b: *const f32, c: *const f32, o: *mut f32, n: i32, s: *mut c_void);
    fn ink_launch_draft_bf16row(w: *const c_void, idx: i32, ldw: i32, o: *mut f32, s: *mut c_void);
    fn ink_launch_draft_argmax(z: *const f32, n: i32, cap: f32, o: *mut i32, s: *mut c_void);
    fn ink_launch_conv_step(x_in: *const f32, state: *mut f32, region_off: i32, w: *const f32, dyn_p: *const f32, ch: i32, n_heads: i32, scale: f32, out: *mut f32, snap: *mut f32, stream: *mut c_void);
    fn ink_launch_conv_step_add(x_in: *const f32, state: *mut f32, region_off: i32, w: *const f32, dyn_p: *const f32, residual: *const f32, ch: i32, n_heads: i32, scale: f32, out: *mut f32, snap: *mut f32, stream: *mut c_void);
    fn ink_launch_ctrl_apply(g3: *const f32, cur: *const f32, msg: *const f32, y: *mut f32, n: i32, ng: i32, stream: *mut c_void);
    fn ink_launch_loopcd_logits(z_r: *const f32, z_ref: *const f32, out: *mut f32, n: i32, omega: f32, adaptive: i32, softcap: f32, ctrl_mask: *const u32, stream: *mut c_void);
    fn ink_launch_rms2cat(x0: *const f32, x1: *const f32, y: *mut f32, n: i32, eps: f32, stream: *mut c_void);
    fn ink_launch_gf_apply(x: *const c_void, x_is_bf16: i32, y: *const f32, cur: *const f32, msg: *const f32, dst: *mut f32, n: i32, fo: i32, stream: *mut c_void);
    fn ink_launch_rms2down(x0: *const f32, x1: *const f32, w: *const c_void, w_is_bf16: i32, dst: *mut f32, n: i32, nrows: i32, eps: f32, stream: *mut c_void);
    fn ink_launch_ctrl_triad(io: *const c_void, n: i32, eps: f32, fo: i32, stream: *mut c_void);
    fn ink_launch_kv_sconv_batched(wk: *const c_void, wv: *const c_void, xk: *const f32, xv: *const f32,
        dk: *mut f32, dv: *mut f32, nrows: i32, ncols2: i32, stream: *mut c_void);
    fn ink_launch_relbias_gather(mm: *const f32, sinks: *const f32, rel_pos: *const c_void, y: *mut f32, nkv: i32, nh: i32, ext: i32, stream: *mut c_void);
    fn ink_launch_relbias_gather_dyn(mm: *const f32, sinks: *const f32, rel_pos: *const c_void, d_nkv: *const i32, y: *mut f32, y_stride: i32, nh: i32, ext: i32, stream: *mut c_void);
    fn ink_launch_relbias_gather_dynpos(mm: *const f32, sinks: *const f32, d_pos: *const i32, d_nkv: *const i32, y: *mut f32, y_stride: i32, nh: i32, ext: i32, mode: i32, swa: i32, rel_extent: i32, stream: *mut c_void);
    fn ink_launch_sink_relbias_fused(w_sink: *const c_void, inp0: *const f32, rel_bias: *const c_void, r: *const f32, pos_data: *const c_void, d_nkv: *const i32, y: *mut f32, y_stride: i32, nh: i32, nkv_static: i32, ncols2: i32, mode: i32, swa: i32, rel_extent: i32, stream: *mut c_void);
    fn ink_launch_sink_relbias_table(w_sink: *const c_void, inp0: *const f32, rel_bias: *const c_void, r: *const f32, table: *mut f32, nh: i32, ncols2: i32, rel_extent: i32, stream: *mut c_void);
    fn ink_launch_clip_l2(x: *const f32, w: *const f32, y: *mut f32, d: i32, h: i32, thr: f32, stream: *mut c_void);
    fn ink_launch_attn_qkvr_prep(proj: *const f32, nmax: i32, dynkv: *const f32,
        kw: *const f32, vw: *const f32, qw: *const f32, rw: *const f32,
        tau: *const f32, state: *mut f32, k_region_off: i32, v_region_off: i32,
        out: *mut f32, kvpos: *const i32, kdst: *mut c_void, vdst: *mut c_void,
        kvq_kq: *mut u8, kvq_vq: *mut u8, kvq_meta: *mut u8,
        kvq_pkv_pat: *mut f32, kvq_pkv_idx: *mut u8, kvq_pkv_npat: *mut i32, kvq_cap: i32, kvq_is_swa: i32, kvq_hv_rot: i32, kvq_hk_rot: i32,
        kvcap: i32, hd: i32, nh: i32, hkv: i32, nrel: i32,
        conv_scale: f32, qk_thr: f32, rel_thr: f32,
        sink_w: *const c_void, sink_inp: *const f32, sink_rel_bias: *const c_void,
        sink_pos: *const c_void, sink_dnkv: *const i32,
        sink_bias_off: i32, sink_ystride: i32, sink_nkv_static: i32, sink_ncols2: i32,
        sink_mode: i32, sink_swa: i32, sink_rel_extent: i32, stream: *mut c_void);
    fn ink_launch_exl3_gemv_mz(trel: *const *const c_void, suh: *const *const c_void, svh: *const *const c_void, x: *const *const f32, y: *mut f32, ystride: i64, scr: *const *mut f32, k: *const i64, n: *const i64, ka: *const i64, halfk: *const i64, nz: i32, stream: *mut c_void);
    fn ink_launch_expert_wsum(dn: *const f32, w: *const f32, sd: *const f32, out: *mut f32, ncols: i64, nslots: i64, stream: *mut c_void);
    fn ink_launch_mmvq_iq2_xs_moe(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_mmvq_iq2_s_moe(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_mmvq_iq4_xs_moe(wp: *const *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, x_stride: i64, nslots: i32, stream: *mut c_void);
    fn ink_launch_swiglu_pair(y: *mut f32, gu: *const f32, nslots: i64, ncols: i64, stream: *mut c_void);
    fn ink_launch_mmvq_q2_0(w: *const c_void, x: *const f32, y: *mut f32, nrows: i64, ncols: i64, stream: *mut c_void);
    fn inkwell_rmsnorm_launch(x: *const f32, w: *const f32, y: *mut f32, n: i32, eps: f32);
    fn inkwell_clip_launch(x: *mut f32, scale: *const f32, dim: i32, rows: i32, thr: f32);
    fn inkwell_gate_mul_launch(y: *mut f32, a: *const f32, b: *const f32, n: i32);
    fn inkwell_softcap_launch(x: *mut f32, n: i32, cap: f32);
    fn inkwell_silu_launch(x: *mut f32, n: i32, beta: f32);
    fn inkwell_add_launch(y: *mut f32, a: *const f32, b: *const f32, n: i32);
}

/// Returns the CUDA device count (probe for the runtime).
#[must_use]
pub fn device_count() -> i32 {
    let mut c = 0;
    unsafe { cudaGetDeviceCount(&raw mut c) };
    c
}

fn fmt_cuda_ver(v: i32) -> String {
    format!("{}.{}", v / 1000, (v % 1000) / 10)
}

fn cuda_err_str(code: i32) -> String {
    let p = unsafe { cudaGetErrorString(code) };
    if p.is_null() {
        return format!("CUDA error {code}");
    }
    unsafe { std::ffi::CStr::from_ptr(p) }
        .to_string_lossy()
        .into_owned()
}

/// Validate that a compatible NVIDIA CUDA driver, CUDA runtime, and `sm_60+`
/// GPU are available before loading model weights.
///
/// # Errors
/// Returns a user-facing diagnostic naming the driver/runtime version mismatch,
/// missing GPU, or unsupported GPU compute capability.
pub fn check_cuda_compat() -> Result<(), String> {
    let mut drv = 0i32;
    let mut rt = 0i32;
    let drv_rc = unsafe { cudaDriverGetVersion(&raw mut drv) };
    let rt_rc = unsafe { cudaRuntimeGetVersion(&raw mut rt) };
    if drv_rc != 0 || drv == 0 {
        return Err(
            "no NVIDIA CUDA driver detected (libcuda / nvidia kernel module not loaded). \
             Install an NVIDIA Linux driver supporting CUDA 12 (R525+)."
                .to_owned(),
        );
    }
    // CUDA 12+ supports minor-version compatibility (e.g. driver 12.2 running a
    // 12.9 runtime), so only fail early on a major-version mismatch and let
    // CUDA runtime initialization decide minor-version compatibility.
    if rt_rc == 0 && rt > 0 && (drv / 1000) < (rt / 1000) {
        return Err(format!(
            "NVIDIA driver supports CUDA {}, but inkwell requires a CUDA {} driver. \
             Update your NVIDIA driver (R525+ for CUDA 12).",
            fmt_cuda_ver(drv),
            fmt_cuda_ver(rt),
        ));
    }

    let mut count = 0i32;
    let rc = unsafe { cudaGetDeviceCount(&raw mut count) };
    if rc != 0 {
        return Err(format!(
            "CUDA initialization failed: {} (code {rc}; driver CUDA {}, runtime CUDA {}).",
            cuda_err_str(rc),
            fmt_cuda_ver(drv),
            fmt_cuda_ver(rt),
        ));
    }
    if count <= 0 {
        return Err("no CUDA-capable NVIDIA GPU detected.".to_owned());
    }

    if let Some((major, minor, name)) = device_info() {
        let sm = (major as u32) * 10 + (minor as u32);
        let compiled = option_env!("INKWELL_COMPILED_ARCHS").unwrap_or("60,61,75,80,86,89,90");
        let archs: Vec<u32> = compiled
            .split(',')
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .collect();
        let max_ptx: u32 = option_env!("INKWELL_COMPILED_PTX")
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| archs.iter().copied().max().unwrap_or(61).max(61));
        // CUDA CUBINs are binary-compatible with same-major GPUs of equal or
        // higher minor compute capability (e.g. sm_86 runs on sm_87), and the
        // emitted PTX target (`max_ptx`) JITs forward to any GPU with sm >= max_ptx.
        let has_compat_cubin = archs.iter().any(|&a| a / 10 == sm / 10 && a <= sm);
        let supported = has_compat_cubin || sm >= max_ptx;
        if !supported {
            return Err(format!(
                "unsupported GPU {name} (sm_{major}{minor}): this inkwell build targets sm_{{{compiled}}} and sm_{max_ptx}+ PTX."
            ));
        }
    }
    Ok(())
}

/// `rms_norm(x)*w` (w optional); x and y may alias.
#[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "dim < i32::MAX")]
pub fn rmsnorm(x: &DevBuf, w: Option<&DevBuf>, y: &mut DevBuf, n: usize, eps: f32) {
    let wp = w.map_or(std::ptr::null(), |b| b.ptr.cast_const());
    unsafe { inkwell_rmsnorm_launch(x.ptr, wp, y.ptr, n as i32, eps) };
    DevBuf::sync();
}

/// L2-clip rows of `dim` to `thr`, optional per-channel scale.
#[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "dims < i32::MAX")]
pub fn clip(x: &mut DevBuf, scale: Option<&DevBuf>, dim: usize, rows: usize, thr: f32) {
    let sp = scale.map_or(std::ptr::null(), |b| b.ptr.cast_const());
    unsafe { inkwell_clip_launch(x.ptr, sp, dim as i32, rows as i32, thr) };
    DevBuf::sync();
}

/// y = a * sigmoid(b).
#[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "n < i32::MAX")]
pub fn gate_mul(y: &mut DevBuf, a: &DevBuf, b: &DevBuf, n: usize) {
    unsafe { inkwell_gate_mul_launch(y.ptr, a.ptr, b.ptr, n as i32) };
    DevBuf::sync();
}

/// logits softcap in place.
#[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "n < i32::MAX")]
pub fn softcap(x: &mut DevBuf, cap: f32) {
    unsafe { inkwell_softcap_launch(x.ptr, x.len as i32, cap) };
    DevBuf::sync();
}

/// `x *= sigmoid(beta*x)` in place (SITU silu family).
#[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "n < i32::MAX")]
pub fn silu(x: &mut DevBuf, beta: f32) {
    unsafe { inkwell_silu_launch(x.ptr, x.len as i32, beta) };
    DevBuf::sync();
}

/// y = a + b.
#[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "n < i32::MAX")]
pub fn add(y: &mut DevBuf, a: &DevBuf, b: &DevBuf) {
    unsafe { inkwell_add_launch(y.ptr, a.ptr, b.ptr, a.len as i32) };
    DevBuf::sync();
}


/// GEMV `y[r] = dequant(W[r,:]) . x` for IQ2_XXS weights.
/// `w` = raw quant rows, `x` = f32 activations, `y` = `nrows` out.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub fn mmvq_iq2_xxs(w: &DevBuf, x: &DevBuf, y: &mut DevBuf, nrows: usize, ncols: usize) {
    unsafe { ink_launch_mmvq_iq2_xxs(w.ptr.cast_const().cast(), x.ptr, y.ptr, nrows as i64, ncols as i64, stream()) };
    DevBuf::sync();
}

/// GEMV `y[r] = dequant(W[r,:]) . x` for Q2_0 weights.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub fn mmvq_q2_0(w: &DevBuf, x: &DevBuf, y: &mut DevBuf, nrows: usize, ncols: usize) {
    unsafe { ink_launch_mmvq_q2_0(w.ptr.cast_const().cast(), x.ptr, y.ptr, nrows as i64, ncols as i64, stream()) };
    DevBuf::sync();
}

/// Register host memory for zero-copy device access; returns a
/// device-visible pointer. `flags` = `cudaHostRegisterMapped` (2).
///
/// # Panics
/// On registration failure.
#[must_use]
pub fn host_register_mapped(host: &mut [u8]) -> *mut c_void {
    assert_eq!(unsafe { cudaHostRegister(host.as_mut_ptr().cast(), host.len(), 2) }, 0, "cudaHostRegister");
    let mut dptr = std::ptr::null_mut();
    assert_eq!(unsafe { cudaHostGetDevicePointer(&raw mut dptr, host.as_mut_ptr().cast(), 0) }, 0);
    dptr
}

/// Zero-copy mapping of read-only host memory (e.g. an mmap'd GGUF).
///
/// # Panics
/// On registration failure.
#[must_use]
pub fn host_register_mapped_ro(host: &[u8]) -> *mut c_void {
    let p = host.as_ptr() as *mut c_void; // const-cast: CUDA only reads
    assert_eq!(unsafe { cudaHostRegister(p, host.len(), 2) }, 0, "cudaHostRegister");
    let mut dptr = std::ptr::null_mut();
    assert_eq!(unsafe { cudaHostGetDevicePointer(&raw mut dptr, p, 0) }, 0);
    dptr
}

/// GEMV with weights read zero-copy from registered host memory.
///
/// # Safety
/// `w` must be a device pointer from [`host_register_mapped`] covering
/// `nrows` full rows of quant data.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq2_xxs_host(w: *mut c_void, x: &DevBuf, y: &mut DevBuf, nrows: usize, ncols: usize) {
    unsafe { ink_launch_mmvq_iq2_xxs(w, x.ptr, y.ptr, nrows as i64, ncols as i64, stream()) };
    DevBuf::sync();
}

/// Batched expert GEMV: `y[slot][r] = dequant(W[ids[slot]][r,:]) . x`.
/// `w` may be a device ptr or a `host_register_mapped*` host pointer.
///
/// # Safety
/// `w` and `ids` must be device-accessible pointers.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq2_xxs_moe(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq2_xxs_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
    DevBuf::sync();
}

/// Batched expert GEMV for Q2_0 weights.
///
/// # Safety
/// See [`mmvq_iq2_xxs_moe`].
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_q2_0_moe(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_q2_0_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
    DevBuf::sync();
}

/// Fused `silu(gate)*up` for gate_up pairs; `gu` = `[nslots][2*ncols]`.
///
/// # Panics
/// On launch failure.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub fn swiglu_pair(y: &mut DevBuf, gu: &DevBuf, nslots: usize, ncols: usize) {
    unsafe { ink_launch_swiglu_pair(y.ptr, gu.ptr, nslots as i64, ncols as i64, stream()) };
    DevBuf::sync();
}

/// GEMV for NVFP4 weights (36 bytes per 64 values).
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub fn mmvq_nvfp4(w: &DevBuf, x: &DevBuf, y: &mut DevBuf, nrows: usize, ncols: usize) {
    unsafe { ink_launch_mmvq_nvfp4(w.ptr.cast_const().cast(), x.ptr, y.ptr, nrows as i64, ncols as i64, stream()) };
    DevBuf::sync();
}

/// Dequantize IQ1_S blocks (50 bytes per 256 values) on GPU.
#[expect(clippy::cast_possible_wrap, reason = "nblocks < i64::MAX")]
pub fn dequant_iq1_s(src: &DevBuf, dst: &mut DevBuf) {
    let nblocks = (dst.len / 256) as i64;
    unsafe { ink_launch_dequant_iq1_s(src.ptr.cast_const().cast(), dst.ptr, nblocks, stream()) };
    DevBuf::sync();
}

/// GEMV for IQ1_S weights.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub fn mmvq_iq1_s(w: &DevBuf, x: &DevBuf, y: &mut DevBuf, nrows: usize, ncols: usize) {
    unsafe { ink_launch_mmvq_iq1_s(w.ptr.cast_const().cast(), x.ptr, y.ptr, nrows as i64, ncols as i64, stream()) };
    DevBuf::sync();
}

/// Dequantize IQ2_XXS blocks (66 bytes per 256 values) on GPU.
/// `src` = raw quant bytes, `dst` = `nblocks*256` floats.
#[expect(clippy::cast_possible_wrap, reason = "nblocks < i64::MAX")]
pub fn dequant_iq2_xxs(src: &DevBuf, dst: &mut DevBuf) {
    let nblocks = (dst.len / 256) as i64;
    unsafe { ink_launch_dequant_iq2_xxs(src.ptr.cast_const().cast(), dst.ptr, nblocks, stream()) };
    DevBuf::sync();
}

/// Kernels are launched through `extern "C"` wrappers in
/// `kernels.cu` (`__global__` isn't callable across FFI).
#[derive(Debug)]
pub struct DevBuf {
    ptr: *mut f32,

    /// element count
    pub len: usize,
}

unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    /// Allocate `len` floats on device.
    ///
    /// # Panics
    /// On `cudaMalloc` failure.
    #[must_use]
    pub fn new(len: usize) -> Self {
        let mut ptr = std::ptr::null_mut();
        assert_eq!(unsafe { cudaMalloc(&raw mut ptr, len * 4) }, 0, "cudaMalloc");
        Self { ptr: ptr.cast(), len }
    }

    /// Allocate `bytes` raw bytes on device (quant payloads).
    ///
    /// # Panics
    /// On `cudaMalloc` failure.
    #[must_use]
    pub fn new_bytes(bytes: usize) -> Self {
        Self::try_new_bytes(bytes).expect("cudaMalloc")
    }

    /// Fallible variant of `new_bytes` (returns `None` on OOM).
    pub fn try_new_bytes(bytes: usize) -> Option<Self> {
        let mut ptr = std::ptr::null_mut();
        if unsafe { cudaMalloc(&raw mut ptr, bytes) } != 0 {
            return None;
        }
        Some(Self { ptr: ptr.cast(), len: bytes / 4 })
    }

    /// Zero-fill the buffer.
    ///
    /// # Panics
    /// On memset error.
    pub fn zero(&self) {
        assert_eq!(unsafe { cudaMemset(self.ptr.cast(), 0, self.len * 4) }, 0);
    }

    /// Copy raw bytes → device.
    ///
    /// # Panics
    /// On copy error.
    /// Copy `self` (device) → `dst` (host), then sync.
    ///
    /// # Panics
    /// On `cudaMemcpy` failure.
    /// Raw device pointer for kernels that take `*mut c_void`.
    #[must_use]
    pub fn dev_ptr(&self) -> *mut c_void {
        self.ptr.cast()
    }

    /// Blocking D2H read of one u64 (debug only).
    pub fn read_u64(&self) -> u64 {
        let mut b = [0u8; 8];
        self.read_bytes(&mut b);
        u64::from_le_bytes(b)
    }

    pub fn read_bytes(&self, dst: &mut [u8]) {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if std::env::var("INKWELL_MEMCPY_DEBUG").is_ok() {
            eprintln!("MC read_bytes len={} n={}", dst.len(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        }
        let rc = unsafe { cudaMemcpy(dst.as_mut_ptr().cast(), self.ptr.cast::<std::ffi::c_void>(), dst.len(), 2) }; // DtoH
        assert_eq!(rc, 0, "cudaMemcpy DtoH");
    }

    pub fn write_bytes(&mut self, src: &[u8]) {
        if std::env::var("INKWELL_MEMCPY_DEBUG").is_ok() {
            eprintln!("MC write_bytes len={}", src.len());
        }
        assert_eq!(unsafe { cudaMemcpy(self.ptr.cast(), src.as_ptr().cast(), src.len(), 1) }, 0);
    }

    /// Copy host slice → device.
    ///
    /// # Panics
    /// On length mismatch or copy error.
    pub fn write(&mut self, src: &[f32]) {
        if std::env::var("INKWELL_MEMCPY_DEBUG").is_ok() {
            eprintln!("MC write len={}", src.len() * 4);
        }
        assert_eq!(src.len(), self.len);
        assert_eq!(unsafe { cudaMemcpy(self.ptr.cast(), src.as_ptr().cast(), src.len() * 4, 1) }, 0);
    }

    /// Async HtoD byte upload on stream 0 (caller syncs).
    /// Same as [`Self::write_bytes_async`] on the side stream.
    pub fn write_bytes_async_side(&self, src: &[u8]) {
        let rc = unsafe { cudaMemcpyAsync(self.ptr.cast(), src.as_ptr().cast(), src.len(), 1, side_stream()) };
        assert_eq!(rc, 0, "cudaMemcpyAsync HtoD side");
    }
    pub fn write_bytes_async(&self, src: &[u8]) {
        let rc = unsafe { cudaMemcpyAsync(self.ptr.cast(), src.as_ptr().cast(), src.len(), 1, stream()) };
        assert_eq!(rc, 0, "cudaMemcpyAsync HtoD");
    }

    /// Copy device → host vec.
    ///
    /// # Panics
    /// On copy error.
    #[must_use]
    pub fn read(&self) -> Vec<f32> {
        if std::env::var("INKWELL_MEMCPY_DEBUG").is_ok() {
            eprintln!("MC read len={}", self.len * 4);
        }
        let mut v = vec![0.0f32; self.len];
        assert_eq!(unsafe { cudaMemcpy(v.as_mut_ptr().cast(), self.ptr.cast(), self.len * 4, 2) }, 0);
        v
    }

    /// Sync device, panic on kernel error.
    ///
    /// # Panics
    /// On pending CUDA error.
    pub fn sync() {
        let e = unsafe { cudaDeviceSynchronize() };
        assert_eq!(e, 0, "cuda sync {e}");
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe { cudaFree(self.ptr.cast()) };
    }
}

/// Batched IQ1_S expert GEMV.
///
/// # Safety
/// See [`mmvq_iq2_xxs_moe`].
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq1_s_moe(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq1_s_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
    DevBuf::sync();
}

/// Batched NVFP4 expert GEMV.
///
/// # Safety
/// See [`mmvq_iq2_xxs_moe`].
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_nvfp4_moe(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_nvfp4_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
    DevBuf::sync();
}

/// SITU gate·up activation with optional per-expert scales.
///
/// # Panics
/// On launch failure.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
/// Fused BF16 mlp.gate GEMV + parallel router.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gate_router_async(w: *const c_void, x: *const f32, bias: *const c_void,
    out: *mut c_void, nrows: i32, ncols2: i32, k: i32, wscale: f32, wfloor: f32) {
    unsafe { ink_launch_gate_router(w, x, bias, out, nrows, ncols2, k, wscale, wfloor, stream()) };
}

pub fn situ_pair(hid: &mut DevBuf, gu: &DevBuf, sgu: Option<&DevBuf>, beta: f32, lin_beta: f32, ncols: usize, nslots: usize) {
    let s = sgu.map_or(std::ptr::null(), |b| b.ptr);
    unsafe { ink_launch_situ_pair(gu.ptr, s, hid.ptr, beta, lin_beta, ncols as i64, nslots as i64, stream()) };
    DevBuf::sync();
}

/// Weighted sum across expert slots: `out[c] = Σ w[s]·sd[s]·dn[s][c]`.
///
/// # Panics
/// On launch failure.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub fn expert_wsum(out: &mut DevBuf, dn: &DevBuf, w: &DevBuf, sd: Option<&DevBuf>, ncols: usize, nslots: usize) {
    let s = sd.map_or(std::ptr::null(), |b| b.ptr);
    unsafe { ink_launch_expert_wsum(dn.ptr, w.ptr, s, out.ptr, ncols as i64, nslots as i64, stream()) };
    DevBuf::sync();
}

/// Batched IQ2_XS expert GEMV.
///
/// # Safety
/// See [`mmvq_iq2_xxs_moe`].
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq2_xs_moe(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq2_xs_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
    DevBuf::sync();
}

/// Batched IQ2_S expert GEMV.
///
/// # Safety
/// See [`mmvq_iq2_xxs_moe`].
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq2_s_moe(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq2_s_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
    DevBuf::sync();
}

/// Batched IQ4_XS expert GEMV.
///
/// # Safety
/// See [`mmvq_iq2_xxs_moe`].
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq4_xs_moe(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq4_xs_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
    DevBuf::sync();
}

/// `cudaHostAlloc` pinned+mapped buffer (UVA → same ptr on device on Pascal).
///
/// # Panics
/// On allocation failure.
#[must_use]
pub fn host_alloc_mapped(bytes: usize) -> PinnedBuf {
    let mut p: *mut c_void = std::ptr::null_mut();
    // cudaHostAllocDefault — UVA makes it device-addressable.
    let rc = unsafe { cudaHostAlloc(&mut p, bytes, 0) };
    assert_eq!(rc, 0, "cudaHostAlloc({bytes}) = {rc}");
    let mut dp: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { cudaHostGetDevicePointer(&mut dp, p, 0) };
    assert_eq!(rc, 0, "cudaHostGetDevicePointer = {rc}");
    PinnedBuf { host: p.cast(), dev: dp }
}

/// Pinned host buffer usable as a device pointer (zero-copy over PCIe).
#[derive(Debug)]
pub struct PinnedBuf {
    /// Host-accessible pointer.
    pub host: *mut u8,
    /// Device-accessible pointer to the same memory.
    pub dev: *mut c_void,
}
unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.host.is_null() {
            unsafe {
                let _ = cudaFreeHost(self.host.cast());
            }
            self.host = std::ptr::null_mut();
            self.dev = std::ptr::null_mut();
        }
    }
}


// ---- async variants: no device sync, for chained launches ----

/// Same as [`mmvq_iq2_xxs_moe`] but does not synchronize; caller must sync.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq2_xxs_moe_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq2_xxs_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}

/// int8-dp4a variant of [`mmvq_iq2_xxs_moe_async`]; async.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq2_xxs_moe_i8_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq2_xxs_moe_i8(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}

/// Same as [`mmvq_q2_0_moe`] but does not synchronize; caller must sync.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_q2_0_moe_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_q2_0_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}

/// Same as [`mmvq_iq1_s_moe`] but does not synchronize; caller must sync.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq1_s_moe_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq1_s_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}

/// DP4A variant of q2_0 (~0.05% error).
/// # Safety
/// See [`mmvq_nvfp4_moe`].
pub unsafe fn mmvq_q2_0_moe_i8_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_q2_0_moe_i8(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}
/// Single-tensor dense q8_0 GEMV (dp4a). Zeroes `y` internally.
/// # Safety
/// `w`/`x`/`y` are device pointers.
pub unsafe fn mmvq_q8_0_i8_async(w: *const c_void, x: *const c_void, y: *mut f32, nrows: usize, ncols: usize) {
    unsafe { ink_launch_mmvq_q8_0_i8(w, x.cast(), y, nrows as i64, ncols as i64, stream()) };
}
/// Single-tensor dense Q6_K GEMV (dp4a). Zeroes `y` internally.
/// # Safety
/// `w`/`x`/`y` are device pointers.
pub unsafe fn mmvq_q6_k_i8_async(w: *const c_void, x: *const c_void, y: *mut f32, nrows: usize, ncols: usize) {
    unsafe { ink_launch_mmvq_q6_k_i8(w, x.cast(), y, nrows as i64, ncols as i64, stream()) };
}

/// MoE IQ2_XS GEMV (dp4a, opt-in).
/// # Safety
/// `wp`/`x`/`y` are device pointers.
pub unsafe fn mmvq_iq2_xs_moe_i8_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq2_xs_moe_i8(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}

/// MoE IQ2_S GEMV (dp4a).
/// # Safety
/// `wp`/`x`/`y` are device pointers.
pub unsafe fn mmvq_iq2_s_moe_i8_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq2_s_moe_i8(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}

/// Fused decode attention (Pascal): scores+softmax+V-mul in one launch per head.
/// # Safety
/// All pointers are device pointers; strides are in elements.
#[expect(clippy::too_many_arguments)]
pub unsafe fn attn_decode_async(k: *const c_void, v: *const c_void, q: *const c_void, bias: *const c_void, mask: *const c_void, out: *mut f32, nh: i64, hkv: i64, n_kv: i64, hd: i64, k_s1: i64, k_s2: i64, v_s1: i64, v_s2: i64, q_s2: i64, b_s2: i64, scale: f32, kv16: bool) {
    unsafe { ink_launch_attn_decode(k.cast(), v.cast(), q.cast(), bias.cast(), mask.cast(), out, nh, hkv, n_kv, hd, k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, i32::from(kv16), stream()) };
}

/// Append one token to a quantized KV cache pass.
///
/// # Safety
/// Device pointers must belong to the cache layout in `slot`.
pub unsafe fn kvq_append_async(kcur: *const f32, vcur: *const f32, pos: *const i32, slot: *const KvQSlot, dep: *mut f32) {
    unsafe { ink_launch_kvq_append(kcur, vcur, pos, slot, dep, stream()) };
}

/// Batch-write prefill rows to a quantized KV cache pass.
///
/// # Safety
/// Device pointers must remain live for the stream operation.
pub unsafe fn kvq_write_batch_async(k: *const f32, v: *const f32, slot: *const KvQSlot, c: i32, pos0: i32) {
    unsafe { ink_launch_kvq_write_batch(k, v, slot, c, pos0, stream()) };
}

/// Build mean-field page summaries for a quantized KV cache pass.
///
/// # Safety
/// Device pointers must remain live for the stream operation.
pub unsafe fn kvq_build_mf_summary_async(slot: *const KvQSlot, page0: i32, n_pages: i32) {
    unsafe { ink_launch_kvq_build_mf_summary(slot, page0, n_pages, stream()) };
}

/// Dynamic-n_kv split-K decode attention over quantized KV.
///
/// # Safety
/// Device pointers must remain live for the stream operation.
#[expect(clippy::too_many_arguments)]
pub unsafe fn attn_kvq_dyn_async(slot: *const KvQSlot, pos: *const i32, d_nkv: *const i32, q: *const c_void, bias: *const c_void, mask: *const c_void, out: *mut f32, nh: i64, cap: i64, q_s2: i64, b_s2: i64, scale: f32, chunk_len: i32, mask_zero: i32, bias_mode: i32, swa: i32, rel_extent: i32) -> i32 {
    unsafe { ink_launch_attn_kvq_dyn(slot, pos, d_nkv, q, bias, mask, out.cast(), nh, cap, q_s2, b_s2, scale, chunk_len, mask_zero, bias_mode, swa, rel_extent, stream()) }
}

/// Dynamic-n_kv fused decode attention. The topology flags are fixed at graph
/// build time; only the exact KV length is read from `d_nkv` on device.
///
/// # Safety
/// All pointers are device pointers; strides are in elements.
#[expect(clippy::too_many_arguments)]
pub unsafe fn attn_decode_dyn_async(k: *const c_void, v: *const c_void, q: *const c_void, bias: *const c_void, mask: *const c_void, out: *mut f32, nh: i64, hkv: i64, d_nkv: *const i32, hd: i64, cap: i64, k_s1: i64, k_s2: i64, v_s1: i64, v_s2: i64, q_s2: i64, b_s2: i64, scale: f32, kv16: bool, use_split: bool, allow_gqa: bool, chunk_len: i32, split_min: i64) {
    unsafe { ink_launch_attn_decode_dyn(k.cast(), v.cast(), q.cast(), bias.cast(), mask.cast(), out, nh, hkv, d_nkv, hd, cap, k_s1, k_s2, v_s1, v_s2, q_s2, b_s2, scale, i32::from(kv16), i32::from(use_split), i32::from(allow_gqa), chunk_len, split_min, stream()) };
}
/// Single-tensor dense Q5_K GEMV (dp4a). Zeroes `y` internally.
/// # Safety
/// `w`/`x`/`y` are device pointers.
pub unsafe fn mmvq_q5_k_i8_async(w: *const c_void, x: *const c_void, y: *mut f32, nrows: usize, ncols: usize) {
    unsafe { ink_launch_mmvq_q5_k_i8(w, x.cast(), y, nrows as i64, ncols as i64, stream()) };
}
/// DP4A dense GEMV for q8_0: x quantized to int8 per 32-val block (same
/// precision class as ggml's q8_1 x-quant path).
/// # Safety
/// `wp` is a device array of weight pointers; `y` gets `nslots*nrows` floats.
pub unsafe fn mmvq_q8_0_moe_i8_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_q8_0_moe_i8(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}
/// DP4A variant: x quantized to int8 per 64-val block (~0.1% error).
/// # Safety
/// See [`mmvq_nvfp4_moe`].
pub unsafe fn mmvq_nvfp4_moe_i8_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_nvfp4_moe_i8(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}
/// Same as [`mmvq_nvfp4_moe`] but does not synchronize; caller must sync.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_nvfp4_moe_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_nvfp4_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}

/// Same as [`mmvq_iq2_xs_moe`] but does not synchronize; caller must sync.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq2_xs_moe_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq2_xs_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}

/// Same as [`mmvq_iq2_s_moe`] but does not synchronize; caller must sync.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq2_s_moe_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq2_s_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}

/// Same as [`mmvq_iq4_xs_moe`] but does not synchronize; caller must sync.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn mmvq_iq4_xs_moe_async(wp: *const c_void, x: *const c_void, y: &mut DevBuf, nrows: usize, ncols: usize, x_stride: usize, nslots: usize) {
    unsafe { ink_launch_mmvq_iq4_xs_moe(wp.cast(), x.cast(), y.ptr, nrows as i64, ncols as i64, x_stride as i64, nslots as i32, stream()) };
}

/// Async `situ_pair` — no sync.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
/// # Safety
/// `sgu` may be null; pointers valid for `ncols*nslots` elements.
pub unsafe fn situ_pair_async(hid: &mut DevBuf, gu: &DevBuf, sgu: *const c_void, beta: f32, lin_beta: f32, ncols: usize, nslots: usize) {
    unsafe { ink_launch_situ_pair(gu.ptr, sgu.cast(), hid.ptr, beta, lin_beta, ncols as i64, nslots as i64, stream()) };
}

/// Async `expert_wsum` — no sync.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
/// # Safety
/// `sd` may be null; `w` valid for `nslots`, `out` for `ncols`.
pub unsafe fn expert_wsum_async(out: *mut c_void, dn: &DevBuf, w: *const c_void, sd: *const c_void, ncols: usize, nslots: usize) {
    unsafe { ink_launch_expert_wsum(dn.ptr, w.cast(), sd.cast(), out.cast(), ncols as i64, nslots as i64, stream()) };
}

/// Free/total VRAM in bytes.
#[must_use]
pub fn mem_info() -> (usize, usize) {
    let mut f = 0usize;
    let mut t = 0usize;
    assert_eq!(unsafe { cudaMemGetInfo(&raw mut f, &raw mut t) }, 0, "cudaMemGetInfo");
    (f, t)
}

/// This process's device memory according to NVML, or `None` when the driver
/// query is unavailable. Unlike `cudaMemGetInfo`, this excludes the desktop
/// and every other compute process.
#[must_use]
pub fn process_memory_bytes() -> Option<usize> {
    static DEV: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let dev = *DEV.get_or_init(|| {
        if unsafe { nvmlInit_v2() } != 0 { return 0; }
        let mut d = std::ptr::null_mut();
        if unsafe { nvmlDeviceGetHandleByIndex_v2(0, &raw mut d) } != 0 { 0 } else { d as usize }
    });
    if dev == 0 { return None; }
    let mut infos = [NvmlProcessInfo::default(); 64];
    let mut count = infos.len() as u32;
    if unsafe { nvmlDeviceGetComputeRunningProcesses_v2(dev as *mut c_void, &raw mut count, infos.as_mut_ptr()) } != 0 {
        return None;
    }
    let pid = std::process::id();
    infos.iter().take(count.min(infos.len() as u32) as usize)
        .find(|p| p.pid == pid)
        .map(|p| p.used_gpu_memory as usize)
}

/// Async HtoD copy on stream 0 (ordered with kernels).
///
/// # Safety
/// `dst`/`src` valid for `bytes`.
pub unsafe fn memcpy_d2h_sync(dst: *mut c_void, src: *const c_void, bytes: usize) {
    assert_eq!(cudaMemcpy(dst, src, bytes, 2), 0, "memcpy_d2h_sync");
}
/// Async device→host copy on the current stream; caller must sync before reading.
pub unsafe fn memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize) {
    assert_eq!(cudaMemcpyAsync(dst, src, bytes, 2, stream()), 0, "memcpy_d2h_async");
}

pub unsafe fn memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) {
    let rc = unsafe { cudaMemcpyAsync(dst, src, bytes, 1, stream()) };
    assert_eq!(rc, 0, "cudaMemcpyAsync HtoD");
}

/// Resolve token id + BF16 embedding row on device, ordered in the stream.
///
/// # Safety
/// Raw device/zero-copy pointers must stay valid until the stream work runs.
#[expect(clippy::cast_possible_wrap, reason = "dims < i64::MAX")]
pub unsafe fn pipe_resolve_async(am: *const u32, embd: *const c_void, row_stride: usize,
    idout: *mut i32, row: *mut f32, nblocks: usize) {
    unsafe { ink_launch_pipe_resolve(am, embd, row_stride as i64, idout, row, nblocks as i64, stream()) };
}

/// # Safety
/// `dst`/`src` device memory valid for `bytes`.
pub unsafe fn memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) {
    let rc = unsafe { cudaMemcpyAsync(dst, src, bytes, 4, stream()) };
    assert_eq!(rc, 0, "cudaMemcpyAsync DtoD");
}
/// Secondary stream + event for overlapping MoE expert promotion with compute.
fn side_stream() -> *mut c_void {
    use std::sync::OnceLock;
    static S: OnceLock<usize> = OnceLock::new();
    *S.get_or_init(|| {
        let mut s = std::ptr::null_mut();
        assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut s, 1) }, 0);
        s as usize
    }) as *mut c_void
}
fn side_event() -> *mut c_void {
    use std::sync::OnceLock;
    static E: OnceLock<usize> = OnceLock::new();
    *E.get_or_init(|| {
        let mut e = std::ptr::null_mut();
        assert_eq!(unsafe { cudaEventCreateWithFlags(&mut e, 2) }, 0);
        e as usize
    }) as *mut c_void
}
/// Async HtoD copy on the side stream.
///
/// # Safety
/// `dst`/`src` valid for `bytes`.
pub unsafe fn memcpy_h2d_async_side(dst: *mut c_void, src: *const c_void, bytes: usize) {
    let rc = unsafe { cudaMemcpyAsync(dst, src, bytes, 1, side_stream()) };
    assert_eq!(rc, 0, "cudaMemcpyAsync HtoD side");
}
/// Record the side stream's event and make stream 0 wait on it.
///
/// # Safety
/// Stream/event plumbing only.
pub unsafe fn side_sync_to_main() {
    let s = side_stream();
    let e = side_event();
    assert_eq!(unsafe { cudaEventRecord(e, s) }, 0);
    assert_eq!(unsafe { cudaStreamWaitEvent(std::ptr::null_mut(), e, 0) }, 0);
}

/// Record `e` on the current inkwell compute stream.
///
/// # Safety
/// Stream/event plumbing only.
pub unsafe fn event_record_current(e: *mut c_void) {
    assert_eq!(unsafe { cudaEventRecord(e, stream()) }, 0, "event record current");
}

/// Make the current inkwell compute stream wait on `e`.
///
/// # Safety
/// Stream/event plumbing only.
pub unsafe fn stream_wait_current(e: *mut c_void) {
    assert_eq!(unsafe { cudaStreamWaitEvent(stream(), e, 0) }, 0, "stream wait current");
}

/// Make the side stream wait on `e`.
///
/// # Safety
/// Stream/event plumbing only.
pub unsafe fn side_wait_event(e: *mut c_void) {
    assert_eq!(unsafe { cudaStreamWaitEvent(side_stream(), e, 0) }, 0, "side wait event");
}

extern "C" {
    fn ink_launch_moe_resolve(ids: *const i32, map: *const i32,
        lru: *mut u64, stamp: *const u64,
        arena: u64, host: u64, esz: i64,
        ptrs: *mut u64, missq: *mut i32, nslots: i32, stream: *mut c_void);
    fn ink_launch_moe_alloc(missq: *const i32, map: *mut i32,
        lru: *mut u64, stamp: *mut u64, rev: *mut i32,
        arena: u64, host: u64, esz: i64,
        ptrs: *mut u64, work: *mut u64, k: i32, stream: *mut c_void);
    fn ink_launch_moe_gather(missq: *const i32, work: *const u64, esz: i64,
        stats: *mut u64, stream: *mut c_void);
    fn cudaMemsetAsync(dst: *mut c_void, v: i32, bytes: usize, stream: *mut c_void) -> i32;
    fn cudaMemset(dst: *mut c_void, v: i32, bytes: usize) -> i32;
}

/// Set the stream all `*_async` helpers below launch on.
///
/// # Safety
/// `s` must outlive all launches (use the ggml CUDA stream).
static INK_STREAM: std::sync::atomic::AtomicPtr<c_void> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
pub unsafe fn set_stream(s: *mut c_void) {
    INK_STREAM.store(s, std::sync::atomic::Ordering::Relaxed);
}
/// EXL3 trellis GEMV: y = svh . H (What^T . H (suh . x)) for one weight.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
pub unsafe fn exl3_gemv_async(trel: *const c_void, suh: *const c_void, svh: *const c_void,
    x: *const f32, y: *mut f32, k: usize, n: usize, ka: usize, halfk: bool, scratch: *mut f32) {
    unsafe { ink_launch_exl3_gemv(trel, suh, svh, x, y, k as i64, n as i64, ka as i64, halfk as i64, scratch, stream()) };
}

/// Two-input EXL3 trellis GEMV sharing one weight stream: row 0 is `x0`'s
/// output and row 1 is `x1`'s output.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
pub unsafe fn exl3_gemv_x2_async(trel: *const c_void, suh: *const c_void, svh: *const c_void,
    x0: *const f32, x1: *const f32, y0: *mut f32, y1: *mut f32,
    k: usize, n: usize, ka: usize, halfk: bool, scratch: *mut f32) {
    unsafe { ink_launch_exl3_gemv_x2(trel, suh, svh, x0, x1, y0, y1, k as i64, n as i64, ka as i64, halfk as i64, scratch, stream()) };
}

/// EXL3 GEMV whose input is the elementwise product `a * sigmoid(gate)`,
/// evaluated exactly before the input Hadamard.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
pub unsafe fn exl3_gemv_gated_async(trel: *const c_void, suh: *const c_void, svh: *const c_void,
    a: *const f32, gate: *const f32, y: *mut f32, k: usize, n: usize, ka: usize, halfk: bool, scratch: *mut f32) {
    unsafe { ink_launch_exl3_gemv_gated(trel, suh, svh, a, gate, y, k as i64, n as i64, ka as i64, halfk as i64, scratch, stream()) };
}
/// Same gemv launched on the shared side stream (for pair-overlap cbs).
///
/// # Safety
/// Caller must event-gate the side stream on the inputs and re-join it
/// to the main stream after (see `event_record`/`stream_wait`).
pub unsafe fn exl3_gemv_async_side(trel: *const c_void, suh: *const c_void, svh: *const c_void,
    x: *const f32, y: *mut f32, k: usize, n: usize, ka: usize, halfk: bool, scratch: *mut f32) {
    unsafe { ink_launch_exl3_gemv(trel, suh, svh, x, y, k as i64, n as i64, ka as i64, halfk as i64, scratch, side_stream()) };
}
/// Create a timing-disabled event.
///
/// # Panics
/// On creation failure.
#[must_use]
pub fn event_new() -> *mut c_void {
    let mut e = std::ptr::null_mut();
    assert_eq!(unsafe { cudaEventCreateWithFlags(&raw mut e, 2) }, 0, "event create");
    e
}
/// Block until `e` fires.
///
/// # Safety
/// CUDA event plumbing.
pub unsafe fn event_sync(e: *mut c_void) {
    assert_eq!(unsafe { cudaEventSynchronize(e) }, 0, "event sync");
}
extern "C" {
    fn ink_launch_argmax(x: *const f32, n: i32, out: *mut u32, ctr: *mut u32, stream: *mut c_void);
}
/// Device argmax over `n` f32 (total_cmp order, last-max tiebreak).
/// `out` = device u32 buf >= 8+2*128 elems ([0]=idx [1]=key), `ctr` = zeroed u32.
///
/// # Safety
/// Raw device pointers; launched on the current stream.
pub unsafe fn argmax_async(x: *const c_void, n: usize, out: *mut u32, ctr: *mut u32) {
    unsafe { ink_launch_argmax(x.cast(), n as i32, out, ctr, stream()) };
}
#[expect(missing_docs, reason = "stream-ordered raw-device-pointer FFI wrapper")]
#[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "vocab < i32::MAX")]
pub unsafe fn loopcd_logits_async(z_r: *const f32, z_ref: *const f32, out: *mut f32,
    n: usize, omega: f32, adaptive: i32, softcap: f32, ctrl_mask: *const u32) {
    unsafe { ink_launch_loopcd_logits(z_r, z_ref, out, n as i32, omega, adaptive, softcap, ctrl_mask, stream()) };
}
/// Record `e` on stream `s`.
///
/// # Safety
/// CUDA event plumbing.
pub unsafe fn event_record(e: *mut c_void, s: *mut c_void) {
    assert_eq!(unsafe { cudaEventRecord(e, s) }, 0, "cudaEventRecord");
}
/// Make `s` wait on `e`.
///
/// # Safety
/// CUDA event plumbing.
pub unsafe fn stream_wait(s: *mut c_void, e: *mut c_void) {
    assert_eq!(unsafe { cudaStreamWaitEvent(s, e, 0) }, 0, "cudaStreamWaitEvent");
}
/// The shared side stream's raw handle.
#[must_use]
pub fn side_stream_raw() -> *mut c_void { side_stream() }
/// 8-token batched variant: x `[8][k]`, y `[8][n]` — one weight read feeds all 8.
///
/// # Safety
/// `scratch` must hold `8*k + 8*8*n` f32.
pub unsafe fn exl3_gemv_ntok_async(trel: *const c_void, suh: *const c_void, svh: *const c_void,
    x: *const f32, y: *mut f32, k: usize, n: usize, ka: usize, halfk: bool, scratch: *mut f32) {
    unsafe { ink_launch_exl3_gemv_ntok(trel, suh, svh, x, y, k as i64, n as i64, ka as i64, halfk as i64, scratch, stream()) };
}
/// Depthwise four-tap convolution state update.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
pub unsafe fn conv_step_async(x_in: *const f32, state: *mut f32, region_off: i32,
    w: *const f32, dyn_p: *const f32, ch: i32, n_heads: i32, scale: f32, out: *mut f32, snap: *mut f32) {
    unsafe { ink_launch_conv_step(x_in, state, region_off, w, dyn_p, ch, n_heads, scale, out, snap, stream()) };
}
/// Fused convolve step plus residual add.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
pub unsafe fn conv_step_add_async(x_in: *const f32, state: *mut f32, region_off: i32,
    w: *const f32, dyn_p: *const f32, residual: *const f32, ch: i32, n_heads: i32, scale: f32, out: *mut f32, snap: *mut f32) {
    unsafe { ink_launch_conv_step_add(x_in, state, region_off, w, dyn_p, residual, ch, n_heads, scale, out, snap, stream()) };
}
/// Fused attention q/k/v/r preparation.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
#[expect(clippy::too_many_arguments)]
pub unsafe fn attn_qkvr_prep_async(proj: *const f32, nmax: i32, dynkv: *const f32,
    kw: *const f32, vw: *const f32, qw: *const f32, rw: *const f32,
    tau: *const f32, state: *mut f32, k_region_off: i32, v_region_off: i32,
    out: *mut f32, kvpos: *const i32, kdst: *mut c_void, vdst: *mut c_void,
    kvq_kq: *mut u8, kvq_vq: *mut u8, kvq_meta: *mut u8,
        kvq_pkv_pat: *mut f32, kvq_pkv_idx: *mut u8, kvq_pkv_npat: *mut i32, kvq_cap: i32, kvq_is_swa: i32, kvq_hv_rot: i32, kvq_hk_rot: i32,
    kvcap: i32, hd: i32, nh: i32, hkv: i32, nrel: i32,
    conv_scale: f32, qk_thr: f32, rel_thr: f32,
    sink_w: *const c_void, sink_inp: *const f32, sink_rel_bias: *const c_void,
    sink_pos: *const c_void, sink_dnkv: *const i32,
    sink_bias_off: i32, sink_ystride: i32, sink_nkv_static: i32, sink_ncols2: i32,
    sink_mode: i32, sink_swa: i32, sink_rel_extent: i32) {
    unsafe { ink_launch_attn_qkvr_prep(proj, nmax, dynkv, kw, vw, qw, rw, tau, state,
        k_region_off, v_region_off, out, kvpos, kdst, vdst, kvq_kq, kvq_vq, kvq_meta,
        kvq_pkv_pat, kvq_pkv_idx, kvq_pkv_npat, kvq_cap, kvq_is_swa, kvq_hv_rot, kvq_hk_rot, kvcap, hd, nh, hkv, nrel,
        conv_scale, qk_thr, rel_thr, sink_w, sink_inp, sink_rel_bias, sink_pos, sink_dnkv,
        sink_bias_off, sink_ystride, sink_nkv_static, sink_ncols2,
        sink_mode, sink_swa, sink_rel_extent, stream()) };
}
/// Fused L2 clip: y = (x*w) * min(1, thr/(||(x*w)|| + eps)) per column of x `[d, h]`.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
pub unsafe fn clip_l2_async(x: *const f32, w: *const f32, y: *mut f32, d: i32, h: i32, thr: f32) {
    unsafe { ink_launch_clip_l2(x, w, y, d, h, thr, stream()) };
}
/// Loop-controller tail: y = (cur - tanh(g3[ng+i])*cur) + tanh(g3[i])*msg.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
pub unsafe fn ctrl_apply_async(g3: *const f32, cur: *const f32, msg: *const f32,
    y: *mut f32, n: i32, ng: i32) {
    unsafe { ink_launch_ctrl_apply(g3, cur, msg, y, n, ng, stream()) };
}
/// concat(rms_norm(x0), rms_norm(x1)) — ggml-order-identical reduction.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
pub unsafe fn rms2cat_async(x0: *const f32, x1: *const f32, y: *mut f32, n: i32, eps: f32) {
    unsafe { ink_launch_rms2cat(x0, x1, y, n, eps, stream()) };
}
/// Fused ctrl gain/forget GEMV + apply: y[i] = (cur - tanh(dot(row fo+i))*cur)
/// + tanh(dot(row i))*msg over the concatenated gain|forget weight.
///
/// # Safety
/// `x` is the `[64, n+fo]` weight tensor (f32 or bf16 per `x_is_bf16`).
pub unsafe fn gf_apply_async(x: *const c_void, x_is_bf16: i32, gate: *const f32,
    cur: *const f32, msg: *const f32, y: *mut f32, n: i32, fo: i32) {
    unsafe { ink_launch_gf_apply(x, x_is_bf16, gate, cur, msg, y, n, fo, stream()) };
}
/// Fused rms2cat + ctrl_down GEMV: dst[r] = dot(row r, [rms(x0);rms(x1)]).
/// Bit-identical to rms2cat + mmvf (same emulated reduce and dot order).
///
/// # Safety
/// `w` is the `[2n, nrows]` weight tensor (f32 or bf16 per `w_is_bf16`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn rms2down_async(x0: *const f32, x1: *const f32, w: *const c_void,
    w_is_bf16: i32, dst: *mut f32, n: i32, nrows: i32, eps: f32) {
    unsafe { ink_launch_rms2down(x0, x1, w, w_is_bf16, dst, n, nrows, eps, stream()) };
}
/// Batched k/v short-conv projection GEMV.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kv_sconv_batched_async(wk: *const c_void, wv: *const c_void,
    xk: *const f32, xv: *const f32, dk: *mut f32, dv: *mut f32, nrows: i32, ncols2: i32) {
    unsafe { ink_launch_kv_sconv_batched(wk, wv, xk, xv, dk, dv, nrows, ncols2, stream()) };
}

/// Batched q/k/v controller triad. `io` is the C-compatible pointer table
/// consumed by `ink_launch_ctrl_triad` and copied into by-value kernel args.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
pub unsafe fn ctrl_triad_async(io: *const c_void, n: i32, eps: f32, fo: i32) {
    unsafe { ink_launch_ctrl_triad(io, n, eps, fo, stream()) };
}

/// rel-bias gather + sink subtract: y[j + h*nkv] = mm[rp[j] + h*ext] - sinks[h].
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
pub unsafe fn relbias_gather_async(mm: *const f32, sinks: *const f32, rel_pos: *const c_void,
    y: *mut f32, nkv: i32, nh: i32, ext: i32) {
    unsafe { ink_launch_relbias_gather(mm, sinks, rel_pos, y, nkv, nh, ext, stream()) };
}

/// Dynamic-n_kv rel-bias gather with fixed one-block-per-head grid.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
pub unsafe fn relbias_gather_dyn_async(mm: *const f32, sinks: *const f32, rel_pos: *const c_void,
    d_nkv: *const i32, y: *mut f32, y_stride: i32, nh: i32, ext: i32) {
    unsafe { ink_launch_relbias_gather_dyn(mm, sinks, rel_pos, d_nkv, y, y_stride, nh, ext, stream()) };
}

/// Dynamic rel-bias gather with integer positions computed on device.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn relbias_gather_dynpos_async(mm: *const f32, sinks: *const f32, d_pos: *const i32,
    d_nkv: *const i32, y: *mut f32, y_stride: i32, nh: i32, ext: i32, mode: i32, swa: i32, rel_extent: i32) {
    unsafe { ink_launch_relbias_gather_dynpos(mm, sinks, d_pos, d_nkv, y, y_stride, nh, ext, mode, swa, rel_extent, stream()) };
}

/// Fused BF16 sink projection, per-row rel-bias dot, gather, and sink subtract.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sink_relbias_fused_async(w_sink: *const c_void, inp0: *const f32,
    rel_bias: *const c_void, r: *const f32, pos_data: *const c_void, d_nkv: *const i32,
    y: *mut f32, y_stride: i32, nh: i32, nkv_static: i32, ncols2: i32,
    mode: i32, swa: i32, rel_extent: i32) {
    unsafe { ink_launch_sink_relbias_fused(w_sink, inp0, rel_bias, r, pos_data, d_nkv,
        y, y_stride, nh, nkv_static, ncols2, mode, swa, rel_extent, stream()) };
}

/// Compact per-relative-position fused BF16 sink projection and rel-bias table.
///
/// # Safety
/// Device pointers must remain live for the stream operation.
#[expect(clippy::too_many_arguments)]
pub unsafe fn sink_relbias_table_async(w_sink: *const c_void, inp0: *const f32,
    rel_bias: *const c_void, r: *const f32, table: *mut f32, nh: i32, ncols2: i32, rel_extent: i32) {
    unsafe { ink_launch_sink_relbias_table(w_sink, inp0, rel_bias, r, table, nh, ncols2, rel_extent, stream()) };
}
/// Multi-projection EXL3 gemv: `nz` independent projections on parallel side streams.
///
/// # Safety
/// Raw device pointers; launched on the ggml cuda stream.
#[allow(clippy::too_many_arguments)]
pub unsafe fn exl3_gemv_mz_async(trel: &[*const c_void], suh: &[*const c_void], svh: &[*const c_void],
    x: &[*const f32], y: *mut f32, ystride: i64, scr: &[*mut f32],
    k: &[i64], n: &[i64], ka: &[i64], halfk: &[i64]) {
    unsafe { ink_launch_exl3_gemv_mz(trel.as_ptr(), suh.as_ptr(), svh.as_ptr(), x.as_ptr(),
        y, ystride, scr.as_ptr().cast(), k.as_ptr(), n.as_ptr(), ka.as_ptr(), halfk.as_ptr(), trel.len() as i32, stream()) };
}

/// Query active CUDA device `(sm_major, sm_minor, name)`.
pub fn device_info() -> Option<(i32, i32, String)> {
    let mut major = 0i32;
    let mut minor = 0i32;
    let mut buf = [0u8; 256];
    let ok = unsafe {
        ink_device_info(&raw mut major, &raw mut minor, buf.as_mut_ptr().cast(), buf.len() as i32)
    };
    if ok == 0 {
        return None;
    }
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let name = String::from_utf8_lossy(&buf[..len]).into_owned();
    Some((major, minor, name))
}

/// Emit a one-time warning when running on non-Pascal GPUs (experimental in v0.1).
pub fn warn_if_non_pascal() {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        if let Some((major, minor, name)) = device_info() {
            if major != 6 {
                eprintln!(
                    "inkwell: warning: {name} (sm_{major}{minor}) — non-Pascal GPUs are experimental in v0.1 (tuned for Pascal sm_61)"
                );
            }
        }
    });
}

/// Run the one-time CH2 NOP-less module load and bitwise self-test.
#[must_use]
pub fn ch2nopless_startup() -> i32 {
    unsafe { ink_ch2nopless_startup() }
}

/// Initialize and bitwise-test the optional dense CH2 module.
pub fn ch2dense_startup() -> i32 {
    unsafe { ink_ch2dense_startup() }
}

/// EXL3 MoE per-slot expert chain (gate+up -> situ -> down -> wsum), with optional post-convolution fusion.
///
/// # Safety
/// desc tables are pinned host-mapped u64[128][4] arrays.
pub unsafe fn exl3_moe_async(dg: *const c_void, du: *const c_void, dd: *const c_void,
    ids: *const i32, x: *const f32, xh: *mut f32, gu: *mut f32, hid: *mut f32, dn: *mut f32,
    w: *const f32, out: *mut f32, nslots: i32,
    staging: *mut c_void, sdescs_g: *mut c_void, sdescs_u: *mut c_void, sdescs_d: *mut c_void,
    on_dev: bool, v2_descs_ok: bool, conv_w: *const f32, conv_res: *const f32, conv_state: *mut f32, conv_region_off: i32, conv_scale: f32) {
    unsafe { ink_launch_exl3_moe(dg, du, dd, ids, x, xh, gu, hid, dn, w, out, nslots, stream(), staging, sdescs_g, sdescs_u, sdescs_d, i32::from(on_dev), i32::from(v2_descs_ok), conv_w, conv_res, conv_state, conv_region_off, conv_scale) };
}

/// Cached variant: per-layer VRAM cache of expert blobs; copies only misses.
///
/// # Safety
/// `cache` holds `k` slots × 3 projs × EXL3_STAGE_PROJ bytes; `tag` has `k` i32
/// (init to 0xFF); `map`/`miss` have `nslots` i32; `rr` is one i32.
pub unsafe fn exl3_moe_cached_async(dg: *const c_void, du: *const c_void, dd: *const c_void,
    ids: *const i32, x: *const f32, xh: *mut f32, gu: *mut f32, hid: *mut f32, dn: *mut f32,
    w: *const f32, out: *mut f32, nslots: i32,
    cache: *mut c_void, tag: *mut i32, map: *mut i32, miss: *mut i32, cnt: *mut i32, k: i32,
    slot_proj: i64, sdescs_g: *mut c_void, sdescs_u: *mut c_void, sdescs_d: *mut c_void,
    v2_descs_ok: bool, ptag: *const i32, pready: *const i32, bank: *mut c_void, pf_hit: *mut i32, hm: *mut i32,
    gexp: *const i32, soff: *mut u64, fl: *mut i32, conv_w: *const f32, conv_res: *const f32, conv_state: *mut f32, conv_region_off: i32, conv_scale: f32) {
    unsafe { ink_launch_exl3_moe_cached(dg, du, dd, ids, x, xh, gu, hid, dn, w, out, nslots, stream(), cache, tag, map, miss, cnt, k, slot_proj, sdescs_g, sdescs_u, sdescs_d, i32::from(v2_descs_ok), ptag, pready, bank, pf_hit, hm, gexp, soff, fl, conv_w, conv_res, conv_state, conv_region_off, conv_scale) };
}
/// Union-batched MoE for the 8-token verify path: expands (expert,consumer)
/// pairs, reads each unique expert once, groups outputs back per token.
///
/// # Safety
/// `xh_e`/`gu_e`/`dn_e` hold 64*2304 f32, `hid_e` 64*1152; `uids`/`eids`/`euni`/
/// `etok`/`epos` hold 64 i32, `estart` 65, `unexp` 1; `map`/`miss` hold ≥64 i32
/// when `cache` is set. `x8` is [8][n_embd], `out8` [8][n_embd].
pub unsafe fn exl3_moe_ntok_async(dg: *const c_void, du: *const c_void, dd: *const c_void,
    x8: *const f32, ids8: *const i32, w8: *const f32, out8: *mut f32,
    xh_e: *mut f32, gu_e: *mut f32, hid_e: *mut f32, dn_e: *mut f32,
    uids: *mut i32, eids: *mut i32, euni: *mut i32, etok: *mut i32,
    estart: *mut i32, epos: *mut i32, unexp: *mut i32,
    cache: *mut c_void, tag: *mut i32, map: *mut i32, miss: *mut i32, cnt: *mut i32,
    k: i32, slot_proj: i64,
    sdescs_g: *mut c_void, sdescs_u: *mut c_void, sdescs_d: *mut c_void, on_dev: bool,
    v2_descs_ok: bool, key_base: i32, nslots: i32, hm: *mut i32,
    gexp: *const i32, soff: *mut u64, fl: *mut i32) {
    unsafe { ink_launch_exl3_moe_ntok(dg, du, dd, x8, ids8, w8, out8,
        xh_e, gu_e, hid_e, dn_e, uids, eids, euni, etok, estart, epos, unexp,
        cache, tag, map, miss, cnt, k, slot_proj,
        sdescs_g, sdescs_u, sdescs_d, i32::from(on_dev), i32::from(v2_descs_ok), stream(), key_base, nslots, hm, gexp, soff, fl) };
}
/// D2D copy of the 8 router ids via a 1-block kernel (capture-safe).
///
/// # Safety
/// `dst`/`src` hold at least 8 i32.
pub unsafe fn memcpy_ids8_async(dst: *mut c_void, src: *const c_void) {
    unsafe { ink_launch_exl3_copy8(src, dst, stream()) };
}

/// A fresh disable-timing event for prefetch join.
#[must_use]
pub fn new_event() -> *mut c_void {
    let mut e = std::ptr::null_mut();
    assert_eq!(unsafe { cudaEventCreateWithFlags(&raw mut e, 2) }, 0, "cudaEventCreate");
    e
}

/// Destroy an event created by [`new_event`].
pub fn destroy_event(e: *mut c_void) {
    assert_eq!(unsafe { cudaEventDestroy(e) }, 0, "cudaEventDestroy");
}

/// Clear a prefetch bank's ready flag on the side stream.
///
/// # Safety
/// `pready` is one device i32.
pub unsafe fn exl3_prefetch_clear_async(pready: *mut i32) {
    unsafe { ink_launch_exl3_pf_clear(pready, side_stream()) };
}

/// Host-issued prefetch of predicted experts into a layer's bank, side stream.
/// The copy waits for `reuse_event` so no already-resolved reader of the bank
/// is still in flight.
///
/// # Safety
/// Buffers sized as documented; `reuse_event` is a CUDA event.
#[expect(clippy::too_many_arguments)]
pub unsafe fn exl3_prefetch2_async(dg: *const c_void, du: *const c_void, dd: *const c_void,
    hist: *const i32, tag: *const i32, bank: *mut c_void, ptag: *mut i32, pready: *mut i32,
    pf_map: *mut i32, pf_miss: *mut i32, nslots: i32, k: i32, slot_proj: i64,
    reuse_event: *mut c_void) {
    unsafe { ink_launch_exl3_prefetch2(dg, du, dd, hist, tag, bank, ptag, pready, pf_map, pf_miss, nslots, k, slot_proj, side_stream(), reuse_event) };
}

fn stream() -> *mut c_void { INK_STREAM.load(std::sync::atomic::Ordering::Relaxed) }

/// ids[s] -> ptrs[s] via device map (misses pushed to missq).
///
/// # Safety
/// `ids`/`map`/`ptrs`/`missq` are device pointers; `host` may be a host-mapped pointer.
pub unsafe fn moe_resolve_async(ids: *const i32, map: *const i32,
    lru: *mut u64, stamp: *const u64,
    arena: u64, host: u64, esz: i64,
    ptrs: *mut u64, missq: *mut i32, nslots: usize) {
    unsafe {
        ink_launch_moe_resolve(ids, map, lru, stamp, arena, host, esz, ptrs, missq,
            nslots as i32, stream());
    }
}

/// Pick LRU victims for queued misses on device; writes ptrs + copy work items.
///
/// # Safety
/// All pointer args are device pointers.
pub unsafe fn moe_alloc_async(missq: *const i32, map: *mut i32,
    lru: *mut u64, stamp: *mut u64, rev: *mut i32,
    arena: u64, host: u64, esz: i64,
    ptrs: *mut u64, work: *mut u64, k: usize) {
    unsafe {
        ink_launch_moe_alloc(missq, map, lru, stamp, rev, arena, host, esz,
            ptrs, work, k as i32, stream());
    }
}

/// Copy queued misses host->VRAM slot (zero-copy read), one block each.
///
/// # Safety
/// `missq`/`work` are device pointers; work srcs may be host-mapped.
/// Gather enqueued on the side stream (overlaps next GEMVs on the main stream).
///
/// # Safety
/// `missq`/`work` device-valid; call [`mark_dispatch_ready`] first.
pub unsafe fn moe_gather_async(missq: *const i32, work: *const u64, esz: i64, stats: *mut u64) {
    unsafe { ink_launch_moe_gather(missq, work, esz, stats, stream()) }
}

/// Gather on the side stream (caller joins with [`wait_gather_done`]).
///
/// # Safety
/// Same contract as [`moe_gather_async`].
pub unsafe fn moe_gather_side_async(missq: *const i32, work: *const u64, esz: i64, stats: *mut u64) {
    unsafe { ink_launch_moe_gather(missq, work, esz, stats, side_stream()) }
}

/// Async device memset on the default stream.
///
/// # Safety
/// `dst` is a device pointer.
pub unsafe fn memset_dev_async(dst: *mut c_void, v: i32, bytes: usize) {
    unsafe { cudaMemsetAsync(dst, v, bytes, stream()) };
}

/// cudaDeviceSynchronize + report last error (debug only).
///
/// # Safety
/// Synchronizes the device.
pub unsafe fn sync_check(tag: &str) {
    extern "C" { fn cudaDeviceSynchronize() -> i32; fn cudaGetLastError() -> i32; }
    unsafe {
        cudaDeviceSynchronize();
        let e = cudaGetLastError();
        if e != 0 { eprintln!("CUDAERR@{tag}: {e}"); }
    }
}


fn gather_ready_event() -> *mut c_void {
    use std::sync::OnceLock;
    static E: OnceLock<usize> = OnceLock::new();
    *E.get_or_init(|| { let mut e = std::ptr::null_mut(); assert_eq!(unsafe { cudaEventCreateWithFlags(&mut e, 2) }, 0); e as usize }) as *mut c_void
}
fn gather_done_event() -> *mut c_void {
    use std::sync::OnceLock;
    static E: OnceLock<usize> = OnceLock::new();
    *E.get_or_init(|| { let mut e = std::ptr::null_mut(); assert_eq!(unsafe { cudaEventCreateWithFlags(&mut e, 2) }, 0); e as usize }) as *mut c_void
}
/// Stream0 → side: the gather inputs (missq/work) are ready.
///
/// # Safety
/// Event plumbing only.
pub unsafe fn mark_dispatch_ready() {
    let e = gather_ready_event();
    assert_eq!(unsafe { cudaEventRecord(e, stream()) }, 0);
    assert_eq!(unsafe { cudaStreamWaitEvent(side_stream(), e, 0) }, 0);
}
/// Side → stream0 (next visit): all gather writes are visible.
///
/// # Safety
/// Event plumbing only.
pub unsafe fn mark_gather_done() {
    assert_eq!(unsafe { cudaEventRecord(gather_done_event(), side_stream()) }, 0);
}
/// Make the main stream wait for the previous visit's gathers.
///
/// # Safety
/// Event plumbing only.
pub unsafe fn wait_gather_done() {
    assert_eq!(unsafe { cudaStreamWaitEvent(stream(), gather_done_event(), 0) }, 0);
}

/// Launch only the expert staging kernel (pinned→VRAM DMA), for benching.
///
/// # Safety
/// Pointers must be valid device/mapped buffers.
pub unsafe fn launch_stage_only(descs_dev: *const c_void, ids: *const i32,
    staging: *mut c_void, sdescs: *mut c_void) {
    unsafe { ink_launch_exl3_stage(descs_dev, descs_dev, descs_dev, ids, staging, sdescs, sdescs, sdescs, stream()) };
}

/// DSpark draft helper launches (all stream-ordered, f32).
/// # Safety
/// device pointers valid for the documented shapes.
pub unsafe fn draft_mix_async(f: *const f32, a: *const f32, w: *const f32, o: *mut f32, rows: usize, tstride: usize, ch: usize, eps: f32) {
    unsafe { ink_launch_draft_mix(f, a, w, o, rows as i32, tstride as i32, ch as i32, eps, stream()) };
}
/// # Safety
/// device pointers valid for the documented shapes.
pub unsafe fn draft_rms_async(x: *const f32, res: *const f32, w: *const f32, o: *mut f32, ro: *mut f32, n: usize, ch: usize, eps: f32) {
    unsafe { ink_launch_draft_rms(x, res, w, o, ro, n as i32, ch as i32, eps, stream()) };
}
/// # Safety
/// device pointers valid for the documented shapes.
pub unsafe fn draft_rope_async(x: *mut f32, pos: *const i32, n: usize, nh: usize, hd: usize, theta: f32) {
    unsafe { ink_launch_draft_rope(x, pos, n as i32, nh as i32, hd as i32, theta, stream()) };
}
/// # Safety
/// device pointers valid for the documented shapes.
pub unsafe fn draft_kvwrite_async(kc: *mut f32, vc: *mut f32, k: *const f32, v: *const f32, pos: *const i32, n: usize, kvch: usize) {
    unsafe { ink_launch_draft_kvwrite(kc, vc, k, v, pos, n as i32, kvch as i32, stream()) };
}
/// # Safety
/// device pointers valid for the documented shapes.
pub unsafe fn draft_attn_async(q: *const f32, kc: *const f32, vc: *const f32, kb: *const f32, vb: *const f32, o: *mut f32, c: usize, win_lo: usize, nb: usize, nkv: usize, g: usize, hd: usize) {
    unsafe { ink_launch_draft_attn(q, kc, vc, kb, vb, o, c as i32, win_lo as i32, nb as i32, nkv as i32, g as i32, hd as i32, stream()) };
}
/// # Safety
/// device pointers valid for the documented shapes.
pub unsafe fn draft_silu_async(g: *const f32, u: *const f32, x: *mut f32, n: usize, ff: usize) {
    unsafe { ink_launch_draft_silu(g, u, x, n as i32, ff as i32, stream()) };
}
/// # Safety
/// device pointers valid for the documented shapes.
pub unsafe fn draft_gru_async(raw: *const f32, bias: *const f32, st: *mut f32, lat: *mut f32, r: usize) {
    unsafe { ink_launch_draft_gru(raw, bias, st, lat, r as i32, stream()) };
}
/// # Safety
/// device pointers valid for the documented shapes.
pub unsafe fn draft_add3_async(a: *const f32, b: *const f32, c: *const f32, o: *mut f32, n: usize) {
    unsafe { ink_launch_draft_add3(a, b, c, o, n as i32, stream()) };
}
/// # Safety
/// device pointers valid for the documented shapes.
pub unsafe fn draft_bf16row_async(w: *const c_void, idx: i32, ldw: usize, o: *mut f32) {
    unsafe { ink_launch_draft_bf16row(w, idx, ldw as i32, o, stream()) };
}
/// # Safety
/// device pointers valid for the documented shapes.
pub unsafe fn draft_argmax_async(z: *const f32, n: usize, cap: f32, o: *mut i32) {
    unsafe { ink_launch_draft_argmax(z, n as i32, cap, o, stream()) };
}


/// Fused router: sigmoid+bias+top-k+normalize in one launch.
/// out[0..k) weights, out[k..2k) ids (i32 bit patterns).
#[must_use]
pub unsafe fn router_async(logits: *const std::ffi::c_void, bias: *const std::ffi::c_void,
    out: *mut std::ffi::c_void, k: i32, n_exp: i32, wscale: f32, wfloor: f32) -> bool {
    unsafe { ink_launch_router(logits, bias, out, k, n_exp, wscale, wfloor, stream()) };
    true
}

/// Fused depth-stack mix (norm+scores+softmax+sum, 1 launch).
#[must_use]
pub unsafe fn mix_async(st: *const std::ffi::c_void, q: *const std::ffi::c_void,
    out: *mut std::ffi::c_void, embd: i32, rows: i32, qcols: i32, scale: f32) -> bool {
    unsafe { ink_launch_mix(st, q, out, embd, rows, qcols, scale, stream()) };
    true
}

/// Fused depth-stack mix over independent row pointers.
///
/// # Safety
/// `rows` is a host array of device row pointers copied into kernel parameters.
pub unsafe fn mix_ptrs_async(rows: *const *const f32, q: *const f32,
    out: *mut f32, embd: i32, nrows: i32, qcols: i32, scale: f32) {
    unsafe { ink_launch_mix_ptrs(rows, q, out, embd, nrows, qcols, scale, stream()) };
}

/// Three independent RMS-norm+multiply rows in one launch (n=2304 Inkling path).
///
/// # Safety
/// `xs` and `ws` are host arrays of three aligned, contiguous device pointers.
pub unsafe fn rmsnorm_mul3_async(xs: *const *const f32, ws: *const *const f32,
    out: *mut f32, n: i32, eps: f32) {
    unsafe { ink_launch_rmsnorm_mul3(xs, ws, out, n, eps, stream()) };
}

extern "C" {
    fn ink_launch_exl3_gemm_smem(trel: *const c_void, suh: *const c_void, svh: *const c_void,
        x: *const f32, y: *mut f32, m: i32, k: i64, n: i64, ka: i64, halfk: i64,
        scratch: *mut f32, stream: *mut c_void);
    fn ink_launch_exl3_moe_group_sort(ids: *const i32, weights: *const f32, c: i32,
        expert_offsets: *mut i32, sorted_token: *mut i32, sorted_slot: *mut i32,
        sorted_weight: *mut f32, inverse_row: *mut i32, tile_expert: *mut i32,
        tile_start: *mut i32, tile_count: *mut i32, tile_n: *mut i32, stream: *mut c_void);
    fn ink_launch_exl3_moe_grouped_gemm(dg: *const c_void, du: *const c_void, dd: *const c_void,
        x: *const f32, c: i32, sorted_token: *const i32, tile_expert: *const i32,
        tile_start: *const i32, tile_count: *const i32, tile_n: *const i32,
        sorted_weight: *const f32, inverse_row: *const i32,
        workspace: *mut f32, out: *mut f32, stream: *mut c_void);
    fn ink_launch_exl3_moe_grouped_gemm_batch(dg: *const c_void, du: *const c_void, dd: *const c_void,
        x: *const f32, c: i32, row_base: i32, batch_rows: i32, tile_base: i32, tile_batches: i32,
        do_scatter: i32, separate_dn: i32, sorted_token: *const i32, tile_expert: *const i32,
        tile_start: *const i32, tile_count: *const i32, tile_n: *const i32,
        sorted_weight: *const f32, inverse_row: *const i32,
        workspace: *mut f32, out: *mut f32, stream: *mut c_void);
    fn ink_launch_conv_prefill(x: *const f32, state: *mut f32, region_off: i32,
        w: *const f32, dyn_p: *const f32, c: i32, ch: i32, n_heads: i32,
        scale: f32, out: *mut f32, stream: *mut c_void);
    fn ink_launch_flash_prefill_gqa3(k: *const c_void, v: *const c_void, q: *const f32,
        r: *const f32, rel_w: *const f32, sinks: *const f32, out: *mut f32,
        c: i32, pos0: i32, kv_cap: i32, swa_win: i32, scale: f32, stream: *mut c_void);
}

/// Batched EXL3 prefill GEMM with Hadamard input and output.
///
/// # Safety
/// All pointers are device pointers. `scratch` must contain at least
/// `m*k + m*n` f32 elements. `x`/`y` are row-major `[m,k]`/`[m,n]`.
pub unsafe fn exl3_gemm_smem_async(trel: *const c_void, suh: *const c_void, svh: *const c_void,
    x: *const f32, y: *mut f32, m: i32, k: usize, n: usize, ka: usize, halfk: bool,
    scratch: *mut f32) {
    unsafe { ink_launch_exl3_gemm_smem(trel, suh, svh, x, y, m, k as i64, n as i64,
        ka as i64, halfk as i64, scratch, stream()) };
}

/// Sort the token-major `[c,8]` router selections into expert-grouped rows.
///
/// # Safety
/// Output arrays must have room for `8*c` rows, 129 offsets, and
/// `8*c/64+128` tile records.
pub unsafe fn exl3_moe_group_sort_async(ids: *const i32, weights: *const f32, c: i32,
    expert_offsets: *mut i32, sorted_token: *mut i32, sorted_slot: *mut i32,
    sorted_weight: *mut f32, inverse_row: *mut i32, tile_expert: *mut i32,
    tile_start: *mut i32, tile_count: *mut i32, tile_n: *mut i32) {
    unsafe { ink_launch_exl3_moe_group_sort(ids, weights, c, expert_offsets, sorted_token,
        sorted_slot, sorted_weight, inverse_row, tile_expert, tile_start, tile_count, tile_n, stream()) };
}

/// Run the deterministic grouped EXL3 MoE pipeline for sorted selections.
///
/// # Safety
/// Device pointers must match the layout documented in `prefill.cu`.
pub unsafe fn exl3_moe_grouped_gemm_async(dg: *const c_void, du: *const c_void, dd: *const c_void,
    x: *const f32, c: i32, sorted_token: *const i32, tile_expert: *const i32,
    tile_start: *const i32, tile_count: *const i32, tile_n: *const i32,
    sorted_weight: *const f32, inverse_row: *const i32, workspace: *mut f32, out: *mut f32) {
    unsafe { ink_launch_exl3_moe_grouped_gemm(dg, du, dd, x, c, sorted_token, tile_expert,
        tile_start, tile_count, tile_n, sorted_weight, inverse_row, workspace, out, stream()) };
}

/// Run one expert-contiguous batch of the deterministic grouped MoE pipeline.
/// Rows and tile indices are absolute positions in the sorted expansion; the
/// final weighted scatter runs only when `do_scatter` is nonzero.
///
/// # Safety
/// Device pointers must match the full-layout documented in `prefill.cu`.
pub unsafe fn exl3_moe_grouped_gemm_batch_async(dg: *const c_void, du: *const c_void, dd: *const c_void,
    x: *const f32, c: i32, row_base: i32, batch_rows: i32, tile_base: i32, tile_batches: i32,
    do_scatter: i32, separate_dn: i32, sorted_token: *const i32, tile_expert: *const i32,
    tile_start: *const i32, tile_count: *const i32, tile_n: *const i32,
    sorted_weight: *const f32, inverse_row: *const i32, workspace: *mut f32, out: *mut f32) {
    unsafe { ink_launch_exl3_moe_grouped_gemm_batch(dg, du, dd, x, c, row_base, batch_rows,
        tile_base, tile_batches, do_scatter, separate_dn, sorted_token, tile_expert, tile_start, tile_count,
        tile_n, sorted_weight, inverse_row, workspace, out, stream()) };
}

/// Parallel causal FIR convolution over a prompt chunk.
///
/// # Safety
/// Device pointers valid for `[c,ch]` and the persistent conv-state layout.
pub unsafe fn conv_prefill_async(x: *const f32, state: *mut f32, region_off: i32,
    w: *const f32, dyn_p: *const f32, c: i32, ch: i32, n_heads: i32, scale: f32, out: *mut f32) {
    unsafe { ink_launch_conv_prefill(x, state, region_off, w, dyn_p, c, ch, n_heads, scale, out, stream()) };
}

/// GQA-3 flash attention over a prompt chunk.
///
/// # Safety
/// Device pointers valid for the layouts documented in `prefill.cu`.
pub unsafe fn flash_prefill_gqa3_async(k: *const c_void, v: *const c_void, q: *const f32,
    r: *const f32, rel_w: *const f32, sinks: *const f32, out: *mut f32,
    c: i32, pos0: i32, kv_cap: i32, swa_win: i32, scale: f32) {
    unsafe { ink_launch_flash_prefill_gqa3(k, v, q, r, rel_w, sinks, out, c, pos0, kv_cap,
        swa_win, scale, stream()) };
}

extern "C" {
    fn ink_launch_pf_embed_bf16(embd: *const c_void, ids: *const i32, out: *mut f32,
        c: i32, n: i32, stride_bytes: i64, stream: *mut c_void);
    fn ink_launch_pf_rmsnorm(x: *mut f32, w: *const f32, rows: i32, n: i32, eps: f32, stream: *mut c_void);
    fn ink_launch_pf_rmsnorm_oob(src: *const f32, dst: *mut f32, w: *const f32, rows: i32, n: i32, eps: f32, stream: *mut c_void);
    fn ink_launch_pf_zero_f32(dst: *mut f32, n: i64, stream: *mut c_void);
    fn ink_launch_pf_zero_i32(dst: *mut i32, n: i64, stream: *mut c_void);
    fn ink_launch_pf_copy_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void);
    fn ink_launch_pf_clip_heads(x: *mut f32, scale: *const f32, c: i32, heads: i32, d: i32, thr: f32, stream: *mut c_void);
    fn ink_launch_pf_add(x: *mut f32, y: *const f32, n: i64, stream: *mut c_void);
    fn ink_launch_pf_mul_sigmoid(x: *mut f32, gate: *const f32, n: i64, stream: *mut c_void);
    fn ink_launch_pf_softcap(x: *mut f32, n: i32, cap: f32, stream: *mut c_void);
    fn ink_launch_pf_tau_qr(q: *mut f32, r: *mut f32, c: i32, log_alpha: f32, log_floor: f32, pos0: i32, stream: *mut c_void);
    fn ink_launch_pf_dense_gemm(x: *const f32, w: *const c_void, y: *mut f32,
        m: i32, n: i32, k: i32, w_is_bf16: i32, stream: *mut c_void);
    fn ink_launch_pf_dense_gemm_exact(x: *const f32, w: *const c_void, y: *mut f32,
        m: i32, n: i32, k: i32, w_is_bf16: i32, stream: *mut c_void);
    fn ink_launch_pf_dense_gemm_tiled(x: *const f32, w: *const c_void, y: *mut f32,
        m: i32, n: i32, k: i32, w_is_bf16: i32, stream: *mut c_void);
    fn ink_launch_pf_ctrl_exact(cur: *const f32, msg: *const f32, down: *const c_void,
        gf: *const c_void, gate: *mut f32, dst: *mut f32, c: i32, n: i32, rows: i32,
        eps: f32, fo: i32, stream: *mut c_void);
    fn ink_launch_pf_ctrl_apply(gain: *const f32, forget: *const f32, cur: *mut f32, msg: *const f32, n: i64, stream: *mut c_void);
    fn ink_launch_pf_ctrl_apply_cat(gf: *const f32, cur: *mut f32, msg: *const f32, c: i32, n: i32, stream: *mut c_void);
    fn ink_launch_pf_router8(logits: *const f32, bias: *const f32, c: i32,
        wscale: f32, wfloor: f32, ids: *mut i32, weights: *mut f32, stream: *mut c_void);
    fn ink_launch_pf_write_kv(k: *const f32, v: *const f32, kd: *mut c_void, vd: *mut c_void,
        c: i32, pos0: i32, cap: i32, swa: i32, stream: *mut c_void);
    fn ink_launch_pf_expand_rel(src: *const f32, dst: *mut f32, stream: *mut c_void);
    fn ink_launch_pf_expand_rel_bf16(src: *const c_void, dst: *mut f32, stream: *mut c_void);
    fn ink_launch_pf_mix(states: *const *const c_void, rows: i32, query: *const f32,
        out: *mut f32, c: i32, n: i32, qcols: i32, scale: f32, eps: f32, stream: *mut c_void);
}

/// Prefill dense EXL3 GEMM on the current stream.
///
/// # Safety
/// Raw device pointers must be valid and correctly shaped.
pub unsafe fn pf_exl3_gemm_async(trel: *const c_void, suh: *const c_void, svh: *const c_void,
    x: *const f32, y: *mut f32, m: usize, k: usize, n: usize, ka: usize, halfk: bool,
    scratch: *mut f32) {
    unsafe { ink_launch_exl3_gemm_smem(trel, suh, svh, x, y, m as i32, k as i64, n as i64,
        ka as i64, i64::from(halfk), scratch, stream()) };
}

/// Prefill MoE counting sort.
///
/// # Safety
/// Raw device pointers must be valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pf_moe_sort_async(ids: *const i32, weights: *const f32, c: usize,
    expert_offsets: *mut i32, sorted_token: *mut i32, sorted_slot: *mut i32,
    sorted_weight: *mut f32, inverse_row: *mut i32, tile_expert: *mut i32,
    tile_start: *mut i32, tile_count: *mut i32, tile_n: *mut i32) {
    unsafe { ink_launch_exl3_moe_group_sort(ids, weights, c as i32, expert_offsets, sorted_token,
        sorted_slot, sorted_weight, inverse_row, tile_expert, tile_start, tile_count, tile_n, stream()) };
}

/// Grouped prefill MoE pipeline.
///
/// # Safety
/// Raw device pointers must be valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pf_moe_grouped_async(descs_g: *const c_void, descs_u: *const c_void,
    descs_d: *const c_void, x: *const f32, c: usize, sorted_token: *const i32,
    tile_expert: *const i32, tile_start: *const i32, tile_count: *const i32,
    tile_n: *const i32, sorted_weight: *const f32, inverse_row: *const i32,
    workspace: *mut f32, out: *mut f32) {
    unsafe { ink_launch_exl3_moe_grouped_gemm(descs_g, descs_u, descs_d, x, c as i32,
        sorted_token, tile_expert, tile_start, tile_count, tile_n, sorted_weight,
        inverse_row, workspace, out, stream()) };
}

/// Parallel causal convolution.
///
/// # Safety
/// Raw device pointers must be valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pf_conv_async(x: *const f32, state: *mut f32, region_off: i32,
    w: *const f32, dyn_: *const f32, c: usize, ch: usize, n_heads: usize, scale: f32,
    out: *mut f32) {
    unsafe { ink_launch_conv_prefill(x, state, region_off, w, dyn_, c as i32, ch as i32,
        n_heads as i32, scale, out, stream()) };
}

/// GQA-3 flash prefill attention.
///
/// # Safety
/// Raw device pointers must be valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pf_flash_async(k: *const c_void, v: *const c_void, q: *const f32,
    r: *const f32, rel_w: *const f32, sinks: *const f32, out: *mut f32,
    c: usize, pos0: i64, kv_cap: i64, swa_win: i64, scale: f32) {
    unsafe { ink_launch_flash_prefill_gqa3(k, v, q, r, rel_w, sinks, out, c as i32,
        pos0 as i32, kv_cap as i32, swa_win as i32, scale, stream()) };
}

macro_rules! pfwrap {
    ($name:ident, $launch:ident, $($arg:ident : $ty:ty),*) => {
        /// Prefill driver glue kernel.
        ///
        /// # Safety
        /// Raw device pointers must be valid.
        pub unsafe fn $name($($arg: $ty),*) {
            unsafe { $launch($($arg),*, stream()) };
        }
    };
}
pfwrap!(pf_embed_async, ink_launch_pf_embed_bf16, embd: *const c_void, ids: *const i32, out: *mut f32, c: i32, n: i32, stride_bytes: i64);
pfwrap!(pf_rmsnorm_async, ink_launch_pf_rmsnorm, x: *mut f32, w: *const f32, rows: i32, n: i32, eps: f32);
pfwrap!(pf_rmsnorm_oob_async, ink_launch_pf_rmsnorm_oob, src: *const f32, dst: *mut f32, w: *const f32, rows: i32, n: i32, eps: f32);
pfwrap!(pf_zero_f32_async, ink_launch_pf_zero_f32, dst: *mut f32, n: i64);
pfwrap!(pf_zero_i32_async, ink_launch_pf_zero_i32, dst: *mut i32, n: i64);
pfwrap!(pf_copy_f32_async, ink_launch_pf_copy_f32, dst: *mut f32, src: *const f32, n: i64);
pfwrap!(pf_clip_async, ink_launch_pf_clip_heads, x: *mut f32, scale: *const f32, c: i32, heads: i32, d: i32, thr: f32);
pfwrap!(pf_add_async, ink_launch_pf_add, x: *mut f32, y: *const f32, n: i64);
pfwrap!(pf_mul_sigmoid_async, ink_launch_pf_mul_sigmoid, x: *mut f32, gate: *const f32, n: i64);
pfwrap!(pf_softcap_async, ink_launch_pf_softcap, x: *mut f32, n: i32, cap: f32);
pfwrap!(pf_tau_qr_async, ink_launch_pf_tau_qr, q: *mut f32, r: *mut f32, c: i32, log_alpha: f32, log_floor: f32, pos0: i32);
pfwrap!(pf_dense_gemm_async, ink_launch_pf_dense_gemm, x: *const f32, w: *const c_void, y: *mut f32, m: i32, n: i32, k: i32, w_is_bf16: i32);
pfwrap!(pf_dense_gemm_exact_async, ink_launch_pf_dense_gemm_exact, x: *const f32, w: *const c_void, y: *mut f32, m: i32, n: i32, k: i32, w_is_bf16: i32);
pfwrap!(pf_dense_gemm_tiled_async, ink_launch_pf_dense_gemm_tiled, x: *const f32, w: *const c_void, y: *mut f32, m: i32, n: i32, k: i32, w_is_bf16: i32);
pfwrap!(pf_ctrl_exact_async, ink_launch_pf_ctrl_exact, cur: *const f32, msg: *const f32, down: *const c_void, gf: *const c_void, gate: *mut f32, dst: *mut f32, c: i32, n: i32, rows: i32, eps: f32, fo: i32);
pfwrap!(pf_ctrl_apply_async, ink_launch_pf_ctrl_apply, gain: *const f32, forget: *const f32, cur: *mut f32, msg: *const f32, n: i64);
pfwrap!(pf_ctrl_apply_cat_async, ink_launch_pf_ctrl_apply_cat, gf: *const f32, cur: *mut f32, msg: *const f32, c: i32, n: i32);
pfwrap!(pf_router8_async, ink_launch_pf_router8, logits: *const f32, bias: *const f32, c: i32, wscale: f32, wfloor: f32, ids: *mut i32, weights: *mut f32);
pfwrap!(pf_write_kv_async, ink_launch_pf_write_kv, k: *const f32, v: *const f32, kd: *mut c_void, vd: *mut c_void, c: i32, pos0: i32, cap: i32, swa: i32);
pfwrap!(pf_expand_rel_async, ink_launch_pf_expand_rel, src: *const f32, dst: *mut f32);
pfwrap!(pf_expand_rel_bf16_async, ink_launch_pf_expand_rel_bf16, src: *const c_void, dst: *mut f32);
pfwrap!(pf_mix_async, ink_launch_pf_mix, states: *const *const c_void, rows: i32, query: *const f32, out: *mut f32, c: i32, n: i32, qcols: i32, scale: f32, eps: f32);

extern "C" {
    fn ink_launch_flash_prefill_gqa3_snap(k: *const c_void, v: *const c_void, q: *const f32,
        r: *const f32, rel_w: *const f32, sinks: *const f32, out: *mut f32,
        c: i32, pos0: i32, kv_cap: i32, swa_win: i32, scale: f32,
        ks: *const c_void, vs: *const c_void, snap_start: i32, snap_len: i32, stream: *mut c_void);
    fn ink_launch_pf_exact_attn_gqa3_snap(k: *const c_void, v: *const c_void, q: *const f32,
        r: *const f32, rel_w: *const f32, sinks: *const f32, out: *mut f32,
        work: *mut f32, work_stride: i32, c: i32, pos0: i32, kv_cap: i32, swa_win: i32, scale: f32,
        ks: *const c_void, vs: *const c_void, snap_start: i32, snap_len: i32, stream: *mut c_void);
    fn ink_launch_pf_snapshot_kv(kd: *const c_void, vd: *const c_void, ks: *mut c_void, vs: *mut c_void,
        snap_start: i32, snap_len: i32, cap: i32, swa: i32, stream: *mut c_void);
    fn ink_launch_flash_prefill_gqa3_snap_kvq(qslot: *const KvQSlot, q: *const f32,
        r: *const f32, rel_w: *const f32, sinks: *const f32, out: *mut f32,
        c: i32, pos0: i32, kv_cap: i32, swa_win: i32, scale: f32,
        ks: *const c_void, vs: *const c_void, snap_start: i32, snap_len: i32, stream: *mut c_void);
    fn ink_launch_pf_snapshot_kvq(qslot: *const KvQSlot, ks: *mut c_void, vs: *mut c_void,
        snap_start: i32, snap_len: i32, cap: i32, swa: i32, posref: i32, stream: *mut c_void);
}

/// Flash prefill attention with a snapshot of ring rows overwritten by this chunk.
///
/// # Safety
/// Raw device pointers must be valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_prefill_gqa3_snap_async(k: *const c_void, v: *const c_void, q: *const f32,
    r: *const f32, rel_w: *const f32, sinks: *const f32, out: *mut f32,
    c: i32, pos0: i32, kv_cap: i32, swa_win: i32, scale: f32,
    ks: *const c_void, vs: *const c_void, snap_start: i32, snap_len: i32) {
    unsafe {
        ink_launch_flash_prefill_gqa3_snap(k, v, q, r, rel_w, sinks, out, c, pos0, kv_cap,
            swa_win, scale, ks, vs, snap_start, snap_len, stream());
    }
}

/// Exact-reference prefill attention with a snapshot of overwritten ring rows.
///
/// `work` must contain at least `24 * work_stride` floats.
///
/// # Safety
/// Raw device pointers must be valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pf_exact_attn_gqa3_snap_async(k: *const c_void, v: *const c_void, q: *const f32,
    r: *const f32, rel_w: *const f32, sinks: *const f32, out: *mut f32,
    work: *mut f32, work_stride: i32, c: i32, pos0: i32, kv_cap: i32, swa_win: i32, scale: f32,
    ks: *const c_void, vs: *const c_void, snap_start: i32, snap_len: i32) {
    unsafe {
        ink_launch_pf_exact_attn_gqa3_snap(k, v, q, r, rel_w, sinks, out, work, work_stride,
            c, pos0, kv_cap, swa_win, scale, ks, vs, snap_start, snap_len, stream());
    }
}

/// Flash prefill attention over a quantized KV cache.
///
/// # Safety
/// Raw device pointers must be valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_prefill_gqa3_snap_kvq_async(qslot: *const KvQSlot, q: *const f32,
    r: *const f32, rel_w: *const f32, sinks: *const f32, out: *mut f32,
    c: i32, pos0: i32, kv_cap: i32, swa_win: i32, scale: f32,
    ks: *const c_void, vs: *const c_void, snap_start: i32, snap_len: i32) {
    unsafe {
        ink_launch_flash_prefill_gqa3_snap_kvq(qslot, q, r, rel_w, sinks, out, c, pos0, kv_cap,
            swa_win, scale, ks, vs, snap_start, snap_len, stream());
    }
}

/// Snapshot quantized SWA ring rows before a chunk overwrite.
///
/// # Safety
/// Raw device pointers must be valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pf_snapshot_kvq_async(qslot: *const KvQSlot, ks: *mut c_void, vs: *mut c_void,
    snap_start: i32, snap_len: i32, cap: i32, swa: i32, posref: i32) {
    unsafe { ink_launch_pf_snapshot_kvq(qslot, ks, vs, snap_start, snap_len, cap, swa, posref, stream()) };
}

/// Snapshot SWA ring rows before a chunk overwrite.
///
/// # Safety
/// Raw device pointers must be valid.
pub unsafe fn pf_snapshot_kv_async(kd: *const c_void, vd: *const c_void, ks: *mut c_void, vs: *mut c_void,
    snap_start: i32, snap_len: i32, cap: i32, swa: i32) {
    unsafe { ink_launch_pf_snapshot_kv(kd, vd, ks, vs, snap_start, snap_len, cap, swa, stream()) };
}

extern "C" {
    fn inkwell_cuda_has_dp4a() -> i32;
}

/// Returns `true` when the active CUDA device has hardware `dp4a` / INT8
/// dot-product support (`sm_61` or `sm_70+`).
#[must_use]
pub fn cuda_has_dp4a() -> bool {
    unsafe { inkwell_cuda_has_dp4a() != 0 }
}
