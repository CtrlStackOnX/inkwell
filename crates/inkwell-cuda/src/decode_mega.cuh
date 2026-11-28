#ifndef INKWELL_DECODE_MEGA_CUH
#define INKWELL_DECODE_MEGA_CUH

// Inkling-2-Mini decode glue super-fusions. These kernels are launched only
// from the fixed-shape EXL3 MoE decode path in kernels.cu.

// Fused GU output-Hadamard + SITU + Down input-Hadamard. Each warp owns the
// same 128-channel tile in both kernels it replaces. The two intermediate
// gate/up vectors never leave registers, but every multiplication, addition
// and butterfly uses the same order as inkwell_exl3_had_out_moe_vec followed
// by inkwell_situ_had_in_moe, so the result is bit-identical.
__global__ void inkwell_moe_out_situ_had_vec(const uint64_t* __restrict__ descs,
        const uint64_t* __restrict__ descs2, const uint64_t* __restrict__ descs_d,
        const int* __restrict__ ids, const float* __restrict__ t, float* __restrict__ xh,
        int n, int tslot, float situ_beta, float situ_lin_beta) {
    const int slot = blockIdx.y;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = (blockIdx.x * 3 + wid) * 128;
    const int e0 = base + lane * 4;
    const int eid = ids[slot];
    const uint16_t* svh_g = (const uint16_t*)(uintptr_t)descs[eid * 4 + 2];
    const uint16_t* svh_u = (const uint16_t*)(uintptr_t)descs2[eid * 4 + 2];
    const uint16_t* suh_d = (const uint16_t*)(uintptr_t)descs_d[eid * 4 + 1];

    const float4 tg = *(const float4*)(t + (size_t)slot * tslot + e0);
    const float4 tu = *(const float4*)(t + (size_t)slot * tslot + n + e0);
    float g[4] = {tg.x, tg.y, tg.z, tg.w};
    float u[4] = {tu.x, tu.y, tu.z, tu.w};
    had128_warp(g, lane * 4);
    had128_warp(u, lane * 4);

    const uint2 sg = *(const uint2*)(svh_g + e0);
    const uint2 su = *(const uint2*)(svh_u + e0);
    const uint2 sd = *(const uint2*)(suh_d + e0);
    const uint16_t shg[4] = {
        (uint16_t)(sg.x & 0xffffu), (uint16_t)(sg.x >> 16),
        (uint16_t)(sg.y & 0xffffu), (uint16_t)(sg.y >> 16)
    };
    const uint16_t shu[4] = {
        (uint16_t)(su.x & 0xffffu), (uint16_t)(su.x >> 16),
        (uint16_t)(su.y & 0xffffu), (uint16_t)(su.y >> 16)
    };
    const uint16_t shd[4] = {
        (uint16_t)(sd.x & 0xffffu), (uint16_t)(sd.x >> 16),
        (uint16_t)(sd.y & 0xffffu), (uint16_t)(sd.y >> 16)
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        g[i] = g[i] * 0.08838834764831845f * __half2float(__ushort_as_half(shg[i]));
        u[i] = u[i] * 0.08838834764831845f * __half2float(__ushort_as_half(shu[i]));
    }

    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = (situ_beta * tanhf(g[i] / situ_beta)) / (1.0f + expf(-g[i]));
        const float b = situ_lin_beta * tanhf(u[i] / situ_lin_beta);
        const float h = a * b;
        v[i] = h * __half2float(__ushort_as_half(shd[i]));
    }
    had128_warp(v, lane * 4);
    *(float4*)(xh + (size_t)slot * n + e0) = make_float4(
        v[0] * 0.08838834764831845f,
        v[1] * 0.08838834764831845f,
        v[2] * 0.08838834764831845f,
        v[3] * 0.08838834764831845f);
}

// Fused had_out(Down) + expert weighted sum + post-MoE conv/residual.
// The MoE output x3 is the weighted sum value before it is written to DRAM;
// the conv/residual arithmetic is identical to inkwell_conv_step_add with
// dyn=nullptr and snap=nullptr.
__global__ void inkwell_had_out_wsum_conv_moe(const uint64_t* __restrict__ descs_d,
        const int* __restrict__ ids, const float* __restrict__ dn,
        const float* __restrict__ w, const float* __restrict__ conv_w,
        const float* __restrict__ residual, float* __restrict__ state,
        int region_off, float conv_scale, float* __restrict__ out, int n) {
    __shared__ float sm[8][128];
    const int slot = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128;
    const int e0 = lane * 4;
    const uint16_t* svh = (const uint16_t*)(uintptr_t)descs_d[ids[slot] * 4 + 2];
    const float4 dv = *(const float4*)(dn + (size_t)slot * n + base + e0);
    float v[4] = {dv.x, dv.y, dv.z, dv.w};
    had128_warp(v, e0);
    const uint2 sv = *(const uint2*)(svh + base + e0);
    sm[slot][e0 + 0] = v[0] * 0.08838834764831845f * __half2float(__ushort_as_half((uint16_t)(sv.x & 0xffffu)));
    sm[slot][e0 + 1] = v[1] * 0.08838834764831845f * __half2float(__ushort_as_half((uint16_t)(sv.x >> 16)));
    sm[slot][e0 + 2] = v[2] * 0.08838834764831845f * __half2float(__ushort_as_half((uint16_t)(sv.y & 0xffffu)));
    sm[slot][e0 + 3] = v[3] * 0.08838834764831845f * __half2float(__ushort_as_half((uint16_t)(sv.y >> 16)));
    __syncthreads();
    if (threadIdx.x < 128) {
        const int c = threadIdx.x;
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) acc += w[s] * sm[s][c];
        const int e = base + c;
        float* st = state + 3 * (size_t)region_off;
        const float x0 = st[3 * e], x1 = st[3 * e + 1], x2 = st[3 * e + 2];
        const float x3 = acc;
        st[3 * e] = x1; st[3 * e + 1] = x2; st[3 * e + 2] = x3;
        const float cacc = conv_w[4 * e] * x0 + conv_w[4 * e + 1] * x1 +
            conv_w[4 * e + 2] * x2 + conv_w[4 * e + 3] * x3;
        const float conv = (x3 + cacc) * conv_scale;
        out[e] = __fadd_rn(residual[e], conv);
    }
}


#endif
