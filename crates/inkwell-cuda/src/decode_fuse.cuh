#ifndef INKWELL_DECODE_FUSE_CUH
#define INKWELL_DECODE_FUSE_CUH

#define DF_MIX_NPL 72
#define DF_MIX_MAX_ROWS 9

struct InkMixPtrs {
    const float* p[DF_MIX_MAX_ROWS + 1];
};

__global__ void __launch_bounds__(256) inkwell_mix_fused_ptrs(InkMixPtrs rows,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, int nrows, float scale) {
    __shared__ float s_rms[64];
    __shared__ float s_p[64];
    const int qc = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    float qq[DF_MIX_NPL];
#pragma unroll
    for (int t = 0; t < DF_MIX_NPL; ++t) qq[t] = q[(size_t)qc * embd + lane + 32 * t];
    for (int j = w; j < nrows; j += nw) {
        const float* col = rows.p[j];
        float c[DF_MIX_NPL];
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) c[t] = col[lane + 32 * t];
        float ss = 0.f;
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) ss += c[t] * c[t];
        for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(~0u, ss, m);
        const float rms = sqrtf(ss / (float)embd + 1e-6f);
        float dp = 0.f;
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) dp += c[t] / rms * qq[t];
        for (int m = 16; m; m >>= 1) dp += __shfl_xor_sync(~0u, dp, m);
        if (lane == 0) { s_rms[j] = rms; s_p[j] = dp; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < nrows; ++j) { s_p[j] *= scale; mx = fmaxf(mx, s_p[j]); }
        float d = 0.f;
        for (int j = 0; j < nrows; ++j) { s_p[j] = __expf(s_p[j] - mx); d += s_p[j]; }
        for (int j = 0; j < nrows; ++j) s_p[j] /= d;
    }
    __syncthreads();
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= embd) return;
    float a = 0.f;
    for (int j0 = 0; j0 < nrows; j0 += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = (j0 + u < nrows) ? rows.p[j0 + u][e] : 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) if (j0 + u < nrows) a += v[u] / s_rms[j0 + u] * s_p[j0 + u];
    }
    out[(size_t)qc * embd + e] = a;
}

// Inkling-2-Mini H=2304 variant. The generic kernel above keeps the whole
// row and query strips in per-thread arrays (144 floats), which spills to
// local memory on sm_61. Keep the query strip in shared memory and stream the
// row strip twice instead; the t=0..71 accumulation order and xor-shuffle
// trees are unchanged, so the result is bit-identical without the spill.
__global__ void __launch_bounds__(256) inkwell_mix_fused_ptrs_h2304(InkMixPtrs rows,
        const float* __restrict__ q, float* __restrict__ out,
        int embd, int nrows, float scale) {
    __shared__ float s_q[2304];
    __shared__ float s_rms[64];
    __shared__ float s_p[64];
    const int qc = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int i = threadIdx.x; i < embd; i += (int)blockDim.x)
        s_q[i] = q[(size_t)qc * embd + i];
    __syncthreads();
    for (int j = w; j < nrows; j += nw) {
        const float* col = rows.p[j];
        float c[DF_MIX_NPL];
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) c[t] = col[lane + 32 * t];
        float ss = 0.f;
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) ss += c[t] * c[t];
        for (int m = 16; m; m >>= 1) ss += __shfl_xor_sync(~0u, ss, m);
        const float rms = sqrtf(ss / (float)embd + 1e-6f);
        float dp = 0.f;
#pragma unroll
        for (int t = 0; t < DF_MIX_NPL; ++t) dp += c[t] / rms * s_q[lane + 32 * t];
        for (int m = 16; m; m >>= 1) dp += __shfl_xor_sync(~0u, dp, m);
        if (lane == 0) { s_rms[j] = rms; s_p[j] = dp; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < nrows; ++j) { s_p[j] *= scale; mx = fmaxf(mx, s_p[j]); }
        float d = 0.f;
        for (int j = 0; j < nrows; ++j) { s_p[j] = __expf(s_p[j] - mx); d += s_p[j]; }
        for (int j = 0; j < nrows; ++j) s_p[j] /= d;
    }
    __syncthreads();
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < embd; e += (int)gridDim.x * (int)blockDim.x) {
        float a = 0.f;
        for (int j0 = 0; j0 < nrows; j0 += 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = (j0 + u < nrows) ? rows.p[j0 + u][e] : 0.f;
#pragma unroll
            for (int u = 0; u < 8; ++u) if (j0 + u < nrows) a += v[u] / s_rms[j0 + u] * s_p[j0 + u];
        }
        out[(size_t)qc * embd + e] = a;
    }
}


struct InkRms3Ptrs {
    const float* x[3];
    const float* w[3];
};

// Three independent ggml RMS-norm+multiply rows in one launch. This mirrors
// the float4/1024-thread rms_norm_f32 reduction exactly for n=2304.
__global__ void __launch_bounds__(1024) inkwell_rmsnorm_mul3_h2304(InkRms3Ptrs p,
        float* __restrict__ out, int n, float eps) {
    __shared__ float s_sum[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int n4 = n >> 2;
    const float4* x4 = (const float4*)p.x[row];
    const float4* w4 = (const float4*)p.w[row];
    float4 xs = make_float4(0.f, 0.f, 0.f, 0.f);
    float tmp = 0.f;
    if (tid < n4) {
        xs = x4[tid];
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmp += __shfl_xor_sync(~0u, tmp, off);
    if (lane == 0) s_sum[wid] = tmp;
    __syncthreads();
    tmp = 0.f;
    if (lane < 32) tmp = s_sum[lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tmp += __shfl_xor_sync(~0u, tmp, off);
    const float scale = rsqrtf(tmp / (float)n + eps);
    if (tid < n4) {
        float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = w4[tid];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        ((float4*)(out + (size_t)row * n))[tid] = r;
    }
}

extern "C" void ink_launch_rmsnorm_mul3(const float* const* xs, const float* const* ws,
        float* out, int n, float eps, void* stream) {
    InkRms3Ptrs p;
    for (int i = 0; i < 3; ++i) { p.x[i] = xs[i]; p.w[i] = ws[i]; }
    inkwell_rmsnorm_mul3_h2304<<<3, 1024, 0, (cudaStream_t)stream>>>(p, out, n, eps);
}

extern "C" void ink_launch_mix_ptrs(const float* const* rowptr, const float* q, float* out,
        int embd, int rows, int qcols, float scale, void* stream) {
    InkMixPtrs p;
    for (int i = 0; i < DF_MIX_MAX_ROWS + 1; ++i) p.p[i] = nullptr;
    for (int i = 0; i < rows && i < DF_MIX_MAX_ROWS; ++i) p.p[i] = rowptr[i];
    if (embd == 2304) {
        static int xb_env = -2;
        if (xb_env == -2) {
            const char* e = getenv("INKWELL_MIX_XB");
            xb_env = e ? atoi(e) : -1;
        }
        int xb = xb_env > 0 ? xb_env : (qcols == 1 ? 9 : 3);
        if (xb < 1) xb = 1;
        if (xb > 9) xb = 9;
        inkwell_mix_fused_ptrs_h2304<<<dim3((unsigned)xb, qcols), 256, 0, (cudaStream_t)stream>>>(
            p, q, out, embd, rows, scale);
    } else {
        inkwell_mix_fused_ptrs<<<dim3((embd + 255) / 256, qcols), 256, 0, (cudaStream_t)stream>>>(
            p, q, out, embd, rows, scale);
    }
}

__global__ void inkwell_conv_step_add(
    const float* __restrict__ x_in,
    float* __restrict__ state,
    int region_off,
    const float* __restrict__ w,
    const float* __restrict__ dyn,
    const float* __restrict__ residual,
    int ch, int n_heads, float scale,
    float* __restrict__ out,
    float* __restrict__ snap)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float* st = state + 3 * (size_t)region_off;
    const float x0 = st[3 * c], x1 = st[3 * c + 1], x2 = st[3 * c + 2];
    const float x3 = x_in[c];
    st[3 * c] = x1; st[3 * c + 1] = x2; st[3 * c + 2] = x3;
    if (snap) { float* sp = snap + 3 * (size_t)region_off; sp[3 * c] = x1; sp[3 * c + 1] = x2; sp[3 * c + 2] = x3; }
    float acc = w[4 * c] * x0 + w[4 * c + 1] * x1 + w[4 * c + 2] * x2 + w[4 * c + 3] * x3;
    if (dyn) {
        const int h = c / (ch / n_heads);
        acc += dyn[4 * h] * x3 + dyn[4 * h + 1] * x2
             + dyn[4 * h + 2] * x1 + dyn[4 * h + 3] * x0;
    }
    const float conv = (x3 + acc) * scale;
    out[c] = __fadd_rn(residual[c], conv);
}

extern "C" void ink_launch_conv_step_add(const float* x_in, float* state, int region_off,
        const float* w, const float* dyn, const float* residual, int ch, int n_heads, float scale,
        float* out, float* snap, void* stream) {
    const int thr = ch < 256 ? ch : 256;
    inkwell_conv_step_add<<<(ch + thr - 1) / thr, thr, 0, (cudaStream_t)stream>>>(
        x_in, state, region_off, w, dyn, residual, ch, n_heads, scale, out, snap);
}

__device__ __forceinline__ float df_clip_factor(float c, float thr) {
    __shared__ float red[8];
    __shared__ float fshr;
    float v = c * c;
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float n = red[0];
        for (int j = 1; j < 8; ++j) n += red[j];
        fshr = fminf(1.f, thr / (sqrtf(n) + 1e-6f));
    }
    __syncthreads();
    return fshr;
}

__device__ __forceinline__ float df_conv_channel(
        const float* __restrict__ x_in, float* __restrict__ state, int region_off,
        const float* __restrict__ w, const float* __restrict__ dyn,
        int ch, int n_heads, float scale, int c) {
    float* st = state + 3 * (size_t)region_off;
    const float x0 = st[3 * c], x1 = st[3 * c + 1], x2 = st[3 * c + 2];
    const float x3 = x_in[c];
    st[3 * c] = x1; st[3 * c + 1] = x2; st[3 * c + 2] = x3;
    float acc = w[4 * c] * x0 + w[4 * c + 1] * x1 + w[4 * c + 2] * x2 + w[4 * c + 3] * x3;
    if (dyn) {
        const int h = c / (ch / n_heads);
        acc += dyn[4 * h] * x3 + dyn[4 * h + 1] * x2
             + dyn[4 * h + 2] * x1 + dyn[4 * h + 3] * x0;
    }
    return (x3 + acc) * scale;
}

__device__ __forceinline__ float df_bf16_lo(unsigned int u) {
    return __uint_as_float(u << 16);
}
__device__ __forceinline__ float df_bf16_hi(unsigned int u) {
    return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ int df_k8v4_tile_rem(int cap, int tile) {
    return max(0, min(16, cap - tile * 16));
}
__device__ __forceinline__ int df_k8v4_row_units(int rem, int s) {
    return s < rem ? (s + 8 < rem ? 2 : 1) : 0;
}
__device__ __forceinline__ int df_k8v4_units_before(int rem, int s) {
    int u = 0;
    #pragma unroll
    for (int z = 0; z < 8; ++z) if (z < s) u += df_k8v4_row_units(rem, z);
    return u;
}
__device__ __forceinline__ int df_k8v4_dim_unit(int cap, int qrow, int sl) {
    const int tile = qrow >> 4;
    const int t = qrow & 15;
    const int rem = df_k8v4_tile_rem(cap, tile);
    const int s = t & 7;
    const int half = t >> 3;
    const int cnt = df_k8v4_row_units(rem, s);
    return df_k8v4_units_before(rem, s) * 16 + sl * cnt + half;
}
__device__ __forceinline__ int df_k8v4_row_unit(int cap, int qrow) {
    const int tile = qrow >> 4;
    const int t = qrow & 15;
    const int rem = df_k8v4_tile_rem(cap, tile);
    return df_k8v4_units_before(rem, t & 7) + (t >> 3);
}
__device__ __forceinline__ unsigned char* df_k8v4_kptr_mut(unsigned char* kq, int cap, int qrow, int hk, int d) {
    const int tile = qrow >> 4;
    const int unit = df_k8v4_dim_unit(cap, qrow, d >> 3);
    return kq + (size_t)hk * cap * 128 + (size_t)tile * 2048 + unit * 8 + (d & 7);
}
__device__ __forceinline__ unsigned char* df_k8v4_vptr_mut(unsigned char* vq, int cap, int qrow, int hk, int d) {
    const int tile = qrow >> 4;
    const int unit = df_k8v4_dim_unit(cap, qrow, d >> 2);
    return vq + (size_t)hk * cap * 64 + (size_t)tile * 1024 + unit * 4 + (d & 3);
}
__device__ __forceinline__ unsigned char* df_k8v4_mptr_mut(unsigned char* meta, int cap, int qrow, int hk) {
    const int tile = qrow >> 4;
    return meta + (size_t)hk * cap * 12 + (size_t)tile * 192 + df_k8v4_row_unit(cap, qrow) * 12;
}
__device__ __forceinline__ float df_kvq_half_as_float(unsigned int x) {
    return __half2float(__ushort_as_half((unsigned short)x));
}

__global__ void __launch_bounds__(256) inkwell_attn_qkvr_prep(
        const float* __restrict__ proj, int nmax,
        const float* __restrict__ dynkv,
        const float* __restrict__ kw, const float* __restrict__ vw,
        const float* __restrict__ qw, const float* __restrict__ rw,
        const float* __restrict__ tau,
        float* __restrict__ state, int k_region_off, int v_region_off,
        float* __restrict__ out,
        const int* __restrict__ kvpos, __half* __restrict__ kdst, __half* __restrict__ vdst,
        unsigned char* kvq_kq, unsigned char* kvq_vq, unsigned char* kvq_meta,
        float* kvq_pkv_pat, uint8_t* kvq_pkv_idx, int* kvq_pkv_npat,
        int kvq_cap, int kvq_is_swa, int kvq_hv_rot, int kvq_hk_rot,
        int kvcap, int hd, int nh, int hkv, int nrel,
        float conv_scale, float qk_thr, float rel_thr,
        const __nv_bfloat16* __restrict__ sink_w,
        const float* __restrict__ sink_inp,
        const __nv_bfloat16* __restrict__ sink_rel_bias,
        const int* __restrict__ sink_pos,
        const int* __restrict__ sink_dnkv,
        int sink_bias_off, int sink_ystride, int sink_nkv_static, int sink_ncols2,
        int sink_mode, int sink_swa, int sink_rel_extent) {
    __shared__ __align__(16) float s_conv[128];
    __shared__ float s_sr[16];
    __shared__ float s_sinkbuf[32];
    __shared__ float s_sink;
    __shared__ float s_kmx[128];
    __shared__ float s_ksc[2];
    __shared__ float s_vmin[128];
    __shared__ float s_vmax[128];
    __shared__ float s_vsc[2];
    __shared__ float s_vmn[2];
    __shared__ unsigned char s_qv[128];
    const int b = blockIdx.x;
    const int i = threadIdx.x;
    if (b < nh) {
        const int h = b;
        float c = 0.f;
        if (i < hd) {
            c = proj[(size_t)h * hd + i];
            if (qw) c *= qw[(size_t)h * hd + i];
        }
        const float f = df_clip_factor(c, qk_thr);
        if (i < hd) {
            float y = c * f;
            if (tau) y *= tau[0];
            out[(size_t)h * hd + i] = y;
        }
        return;
    }
    if (b < nh + hkv) {
        const int h = b - nh;
        const int ch = hd * hkv;
        if (i < hd) {
            const int c = h * hd + i;
            s_conv[i] = df_conv_channel(proj + 3 * (size_t)nmax, state, k_region_off,
                kw, dynkv, ch, hkv, conv_scale, c);
        }
        __syncthreads();
        const float c = i < hd ? s_conv[i] : 0.f;
        const float f = df_clip_factor(c, qk_thr);
        float y = 0.f;
        if (i < hd) {
            y = c * f;
            out[(size_t)nh * hd + (size_t)h * hd + i] = y;
            if (kdst) {
                const int pos = kvpos[0];
                kdst[((size_t)h * kvcap + pos) * hd + i] = __float2half(y);
            }
        }
        if (kvq_kq) {
            const int pos = kvpos[0];
            const int qrow = kvq_is_swa ? pos % kvq_cap : pos;
            if (kvq_hk_rot) {
                if (i < 128) s_conv[i] = y;
                __syncthreads();
                ink_had128_smem(s_conv, i, i < 128);
                if (i < 128) y = s_conv[i];
            }
            if (i < 128) s_kmx[i] = fabsf(y);
            __syncthreads();
            for (int s = 32; s > 0; s >>= 1) {
                if (i < 128) {
                    const int r = i & 63;
                    if (r < s) s_kmx[i] = fmaxf(s_kmx[i], s_kmx[i + s]);
                }
                __syncthreads();
            }
            if (i == 0 || i == 64) {
                const float den = __fdiv_rn(s_kmx[i], 127.f);
                s_ksc[i >> 6] = df_kvq_half_as_float((unsigned int)__half_as_ushort(__float2half_rn(den)));
            }
            __syncthreads();
            if (i < 128) {
                const int kg = i >> 6;
                const float den = s_ksc[kg] == 0.f ? 1.f : s_ksc[kg];
                int q = (int)nearbyintf(__fdiv_rn(y, den));
                q = min(127, max(-127, q));
                df_k8v4_kptr_mut(kvq_kq, kvq_cap, qrow, h, i)[0] = (unsigned char)(q & 0xff);
            }
            if (i == 127) {
                __half* mh = (__half*)df_k8v4_mptr_mut(kvq_meta, kvq_cap, qrow, h);
                mh[0] = __float2half_rn(s_ksc[0]);
                mh[1] = __float2half_rn(s_ksc[1]);
            }
        }
        return;
    }
    if (b < nh + 2 * hkv) {
        const int h = b - nh - hkv;
        const int ch = hd * hkv;
        if (i < hd) {
            const int c = h * hd + i;
            s_conv[i] = df_conv_channel(proj + 4 * (size_t)nmax, state, v_region_off,
                vw, dynkv ? dynkv + 32 : nullptr, ch, hkv, conv_scale, c);
        }
        __syncthreads();
        if (i < 32) {
            const float4 xs = *(const float4*)(s_conv + 4 * i);
            float tmp = xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
            for (int o = 16; o; o >>= 1) tmp += __shfl_xor_sync(0xffffffffu, tmp, o);
            const float scale = rsqrtf(tmp / (float)hd + 1e-6f);
            const float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
            *(float4*)(out + (size_t)(nh + hkv) * hd + (size_t)h * hd + 4 * i) = r;
            if (vdst) {
                const int pos = kvpos[0];
                __half* d = vdst + ((size_t)h * kvcap + pos) * hd + 4 * i;
                d[0] = __float2half(r.x); d[1] = __float2half(r.y);
                d[2] = __float2half(r.z); d[3] = __float2half(r.w);
            }
            if (kvq_vq) *(float4*)(s_conv + 4 * i) = r;
        }
        if (kvq_vq) {
            __syncthreads();
            if (kvq_hv_rot) ink_had128_smem(s_conv, i, i < 128);
            const int pos = kvpos[0];
            const int qrow = kvq_is_swa ? pos % kvq_cap : pos;
            if (kvq_pkv_pat != nullptr && kvq_pkv_idx != nullptr &&
                    kvq_pkv_npat != nullptr && kvq_pkv_npat[h] > 0) {
                if (i < 128) {
                    s_vmin[i] = s_conv[i];
                    s_vmax[i] = s_conv[i];
                }
                __syncthreads();
                for (int st = 64; st > 0; st >>= 1) {
                    if (i < st) {
                        s_vmin[i] = fminf(s_vmin[i], s_vmin[i + st]);
                        s_vmax[i] = fmaxf(s_vmax[i], s_vmax[i + st]);
                    }
                    __syncthreads();
                }
                const float raw_range = s_vmax[0] - s_vmin[0];
                __syncthreads();
                const float* pbase = kvq_pkv_pat + (size_t)h * 16 * 128;
                int best_p = 0;
                float best_range = 1e30f;
                for (int p = 0; p < 16; ++p) {
                    if (i < 128) {
                        const float diff = s_conv[i] - pbase[p * 128 + i];
                        s_vmin[i] = diff;
                        s_vmax[i] = diff;
                    }
                    __syncthreads();
                    for (int st = 64; st > 0; st >>= 1) {
                        if (i < st) {
                            s_vmin[i] = fminf(s_vmin[i], s_vmin[i + st]);
                            s_vmax[i] = fmaxf(s_vmax[i], s_vmax[i + st]);
                        }
                        __syncthreads();
                    }
                    const float d_mm = s_vmax[0] - s_vmin[0];
                    if (d_mm < best_range) {
                        best_range = d_mm;
                        best_p = p;
                    }
                    __syncthreads();
                }
                if (best_range <= 0.90f * raw_range) {
                    if (i < 128) s_conv[i] -= pbase[best_p * 128 + i];
                    if (i == 0) kvq_pkv_idx[(size_t)qrow * 8 + h] = (uint8_t)best_p;
                } else {
                    if (i == 0) kvq_pkv_idx[(size_t)qrow * 8 + h] = 255u;
                }
                __syncthreads();
            }
            if (i < 128) {
                const float v = s_conv[i];
                s_vmin[i] = v;
                s_vmax[i] = v;
            }
            __syncthreads();
            for (int st = 32; st > 0; st >>= 1) {
                if (i < 128) {
                    const int r = i & 63;
                    if (r < st) {
                        s_vmin[i] = fminf(s_vmin[i], s_vmin[i + st]);
                        s_vmax[i] = fmaxf(s_vmax[i], s_vmax[i + st]);
                    }
                }
                __syncthreads();
            }
            if (i < 128 && (i & 63) == 0) {
                const int vg = i >> 6;
                s_vsc[vg] = df_kvq_half_as_float((unsigned int)__half_as_ushort(__float2half_rn(__fdiv_rn(s_vmax[i] - s_vmin[i], 15.f))));
                s_vmn[vg] = df_kvq_half_as_float((unsigned int)__half_as_ushort(__float2half_rn(s_vmin[i])));
            }
            __syncthreads();
            if (i < 128) {
                const int vg = i >> 6;
                const float den = s_vsc[vg] == 0.f ? 1.f : s_vsc[vg];
                int q = (int)nearbyintf(__fdiv_rn(s_conv[i] - s_vmn[vg], den));
                q = min(15, max(0, q));
                s_qv[i] = (unsigned char)q;
            }
            __syncthreads();
            if (i < 64) {
                df_k8v4_vptr_mut(kvq_vq, kvq_cap, qrow, h, i)[0] =
                    (unsigned char)(s_qv[2 * i] | (s_qv[2 * i + 1] << 4));
            }
            if (i == 127) {
                __half* mh = (__half*)df_k8v4_mptr_mut(kvq_meta, kvq_cap, qrow, h);
                mh[2] = __float2half_rn(s_vsc[0]);
                mh[3] = __float2half_rn(s_vmn[0]);
                mh[4] = __float2half_rn(s_vsc[1]);
                mh[5] = __float2half_rn(s_vmn[1]);
            }
        }
        return;
    }
    const int h = b - nh - 2 * hkv;
    if (h < nh) {
        const float* rp = proj + 2 * (size_t)nmax;
        float c = 0.f;
        if (i < nrel) {
            c = rp[(size_t)h * nrel + i];
            if (rw) c *= rw[(size_t)h * nrel + i];
        }
        const float f = df_clip_factor(c, rel_thr);
        float y = 0.f;
        if (i < nrel) {
            y = c * f;
            if (tau) y *= tau[0];
            out[(size_t)(nh + 2 * hkv) * hd + (size_t)h * nrel + i] = y;
        }
        if (!sink_w) return;

        // Optional fused attn_sink_proj + relative-bias gather. The rel block
        // for each head already owns exactly the 16 clipped r values consumed
        // by inkwell_sink_relbias_fused; the reduction and fmaf chains below
        // deliberately replicate that kernel operation-for-operation.
        if (i < 32) s_sinkbuf[i] = 0.0f;
        if (i < 16) s_sr[i] = y;
        __syncthreads();

        const __nv_bfloat162* x2 = (const __nv_bfloat162*)(sink_w + (size_t)h * (sink_ncols2 * 2));
        const float2* y2 = (const float2*)sink_inp;
        float sumf = 0.0f;
        for (int col2 = i; col2 < sink_ncols2; col2 += 256) {
            const __nv_bfloat162 tmpx = x2[col2];
            const float2 tmpy = __ldg(&y2[col2]);
            sumf += __bfloat162float(tmpx.x) * tmpy.x;
            sumf += __bfloat162float(tmpx.y) * tmpy.y;
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) sumf += __shfl_xor_sync(0xffffffffu, sumf, m);
        s_sinkbuf[i >> 5] = sumf;
        __syncthreads();
        if (i < 32) {
            sumf = s_sinkbuf[i];
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) sumf += __shfl_xor_sync(0xffffffffu, sumf, m);
            if (i == 0) s_sink = sumf;
        }
        __syncthreads();

        const float sk = s_sink;
        const float4 r0 = ((const float4*)s_sr)[0];
        const float4 r1 = ((const float4*)s_sr)[1];
        const float4 r2 = ((const float4*)s_sr)[2];
        const float4 r3 = ((const float4*)s_sr)[3];
        const int nkv = sink_dnkv ? *sink_dnkv : sink_nkv_static;
        const int pos = (sink_mode >= 0 && sink_mode != 3) ? *sink_pos : 0;
        float* kq_b = out + sink_bias_off;
        for (int j = i; j < nkv; j += 256) {
            int rp2;
            if (sink_mode < 0) {
                rp2 = __ldg(&sink_pos[j]);
            } else if (sink_mode == 1) {
                const int dpos = pos - j;
                if (pos < sink_swa) {
                    rp2 = dpos;
                } else if ((sink_swa & (sink_swa - 1)) == 0) {
                    rp2 = dpos & (sink_swa - 1);
                } else {
                    rp2 = dpos % sink_swa;
                    if (rp2 < 0) rp2 += sink_swa;
                }
            } else if (sink_mode == 2) {
                rp2 = nkv - 1 - j;
            } else if (sink_mode == 3) {
                rp2 = j;
            } else {
                rp2 = pos - j;
            }
            if (sink_mode >= 0 && sink_mode != 3) rp2 = min(rp2, sink_rel_extent);
            const uint4* rb = (const uint4*)(sink_rel_bias + (size_t)rp2 * 16);
            const uint4 q0 = __ldg(&rb[0]);
            const uint4 q1 = __ldg(&rb[1]);
            float acc = 0.0f;
            acc = fmaf(df_bf16_lo(q0.x), r0.x, acc);
            acc = fmaf(df_bf16_hi(q0.x), r0.y, acc);
            acc = fmaf(df_bf16_lo(q0.y), r0.z, acc);
            acc = fmaf(df_bf16_hi(q0.y), r0.w, acc);
            acc = fmaf(df_bf16_lo(q0.z), r1.x, acc);
            acc = fmaf(df_bf16_hi(q0.z), r1.y, acc);
            acc = fmaf(df_bf16_lo(q0.w), r1.z, acc);
            acc = fmaf(df_bf16_hi(q0.w), r1.w, acc);
            acc = fmaf(df_bf16_lo(q1.x), r2.x, acc);
            acc = fmaf(df_bf16_hi(q1.x), r2.y, acc);
            acc = fmaf(df_bf16_lo(q1.y), r2.z, acc);
            acc = fmaf(df_bf16_hi(q1.y), r2.w, acc);
            acc = fmaf(df_bf16_lo(q1.z), r3.x, acc);
            acc = fmaf(df_bf16_hi(q1.z), r3.y, acc);
            acc = fmaf(df_bf16_lo(q1.w), r3.z, acc);
            acc = fmaf(df_bf16_hi(q1.w), r3.w, acc);
            kq_b[(size_t)h * sink_ystride + j] = __fsub_rn(acc, sk);
        }
    }
}

extern "C" void ink_launch_attn_qkvr_prep(
        const float* proj, int nmax, const float* dynkv,
        const float* kw, const float* vw, const float* qw, const float* rw,
        const float* tau, float* state, int k_region_off, int v_region_off,
        float* out, const int* kvpos, void* kdst, void* vdst,
        unsigned char* kvq_kq, unsigned char* kvq_vq, unsigned char* kvq_meta,
        float* kvq_pkv_pat, uint8_t* kvq_pkv_idx, int* kvq_pkv_npat,
        int kvq_cap, int kvq_is_swa, int kvq_hv_rot, int kvq_hk_rot, int kvcap,
        int hd, int nh, int hkv, int nrel,
        float conv_scale, float qk_thr, float rel_thr,
        const void* sink_w, const float* sink_inp, const void* sink_rel_bias,
        const void* sink_pos, const int* sink_dnkv,
        int sink_bias_off, int sink_ystride, int sink_nkv_static, int sink_ncols2,
        int sink_mode, int sink_swa, int sink_rel_extent, void* stream) {
    inkwell_attn_qkvr_prep<<<2 * nh + 2 * hkv, 256, 0, (cudaStream_t)stream>>>(
        proj, nmax, dynkv, kw, vw, qw, rw, tau, state, k_region_off, v_region_off,
        out, kvpos, (__half*)kdst, (__half*)vdst, kvq_kq, kvq_vq, kvq_meta,
        kvq_pkv_pat, kvq_pkv_idx, kvq_pkv_npat,
        kvq_cap, kvq_is_swa, kvq_hv_rot, kvq_hk_rot, kvcap, hd, nh, hkv, nrel,
        conv_scale, qk_thr, rel_thr,
        (const __nv_bfloat16*)sink_w, sink_inp, (const __nv_bfloat16*)sink_rel_bias,
        (const int*)sink_pos, sink_dnkv,
        sink_bias_off, sink_ystride, sink_nkv_static, sink_ncols2,
        sink_mode, sink_swa, sink_rel_extent);
}

#endif
