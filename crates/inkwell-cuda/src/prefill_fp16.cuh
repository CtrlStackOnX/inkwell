#pragma once

// FP16 EXL3 prefill cores.  The scaled codebook value is exact in FP16:
// bs - 512 is an integer in [-512,508], so division by 2^9 lands exactly on
// an FP16 lattice point throughout [-1,127/128].
__device__ __forceinline__ __half pf_bs_f16_scaled(uint32_t w16) {
    const int bs = (int)ink_bytesum_u32(w16 * 0x83DCD12Du, 0u);
    return __float2half_rn((float)(bs - 512) * (1.0f / 512.0f));
}

__device__ __forceinline__ void pf_decode4_words_f16(uint32_t r0, uint32_t r1, PfDecodePlan p,
        __half& h0, __half& h1, __half& h2, __half& h3) {
    const uint32_t x = __funnelshift_l(r1, r0, p.shd);
    h0 = pf_bs_f16_scaled(x >> 16);
    h1 = pf_bs_f16_scaled((x >> (16 - p.s1)) & 0xffffu);
    h2 = pf_bs_f16_scaled((x >> (16 - p.s2)) & 0xffffu);
    h3 = pf_bs_f16_scaled((x >> (16 - p.s3)) & 0xffffu);
}

__device__ __forceinline__ __half2 pf_h2_from_u32(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

// BM=64/BN=64 dense FP16 core: 128 threads, a 4x8 register tile, and one
// FP32 flush of every HFMA2 accumulator after each 16-position K tile.
__global__ void __launch_bounds__(128) inkwell_exl3_gemm_fp16_wide_core(
        const uint32_t* __restrict__ trel,
        const float* __restrict__ x, float* __restrict__ y,
        int M, int tk, int tn, int ka, int hk) {
    constexpr int BM = 64, BN = 64, RM = 4, RN = 8;
    constexpr int NTILE = BN / 16;
    constexpr int RNH = RN / 2;
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM;
    const int tn0 = blockIdx.x * NTILE;
    const int w = pf_rbits_words(ka, hk);
    const int r_bits = hk ? 256 * ka + 128 : 256 * ka;
    const int nw = r_bits >> 5;
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF_C = 1024.f * KINV + __half2float(__ushort_as_half(0xc931)) + 512.f * KINV;

    __shared__ __align__(16) __half Ws[2][16][BN + 8];
    __shared__ __align__(16) __half Xs[2][16][BM + 8];

    const int dtile = tid >> 5;
    const int du = tid & 31;
    const int dc = du >> 1;
    const int dm = du & 1;
    PfDecodePlan plan[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        const int dmz = dm + 2 * z;
        const int i0 = 32 * (dc & 7) + 8 * dmz + 4 * (dc >> 3);
        plan[z] = pf_decode_plan(i0, ka, hk, r_bits, nw);
    }

    const int ty = tid >> 3;
    const int tx = tid & 7;
    float acc[RM][RN];
    float sx[RM];
    __half2 hacc[RM][RNH];
    const __half2 hzero = __float2half2_rn(0.f);
#pragma unroll
    for (int im = 0; im < RM; ++im) {
        sx[im] = 0.f;
#pragma unroll
        for (int in = 0; in < RN; ++in) acc[im][in] = 0.f;
#pragma unroll
        for (int ih = 0; ih < RNH; ++ih) hacc[im][ih] = hzero;
    }

    float4 xreg[2];
    uint32_t rw[2][2] = {};
    auto load_tile = [&](int tk_i) {
        const int tn_i = tn0 + dtile;
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int idx = tid + ii * 128;
            const int mm = idx >> 2;
            const int rq = idx & 3;
            const int gm = m0 + mm;
            xreg[ii] = (gm < M)
                ? *(const float4*)(x + (size_t)gm * tk * 16 + tk_i * 16 + rq * 4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (tn_i < tn) {
            const uint32_t* tile_ring = trel + ((size_t)tk_i * tn + tn_i) * (size_t)w;
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                rw[z][0] = __ldg(tile_ring + plan[z].m0w);
                rw[z][1] = __ldg(tile_ring + plan[z].m1w);
            }
        }
    };
    auto store_tile = [&](int buf) {
        const int tn_i = tn0 + dtile;
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int idx = tid + ii * 128;
            const int mm = idx >> 2;
            const int rq = idx & 3;
            Xs[buf][rq * 4][mm] = __float2half_rn(xreg[ii].x);
            Xs[buf][rq * 4 + 1][mm] = __float2half_rn(xreg[ii].y);
            Xs[buf][rq * 4 + 2][mm] = __float2half_rn(xreg[ii].z);
            Xs[buf][rq * 4 + 3][mm] = __float2half_rn(xreg[ii].w);
        }
        if (tn_i < tn) {
            const int col = dtile * 16 + dc;
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                const int dmz = dm + 2 * z;
                __half h0, h1, h2, h3;
                pf_decode4_words_f16(rw[z][0], rw[z][1], plan[z], h0, h1, h2, h3);
                Ws[buf][2 * dmz][col] = h0;
                Ws[buf][2 * dmz + 1][col] = h1;
                Ws[buf][2 * dmz + 8][col] = h2;
                Ws[buf][2 * dmz + 9][col] = h3;
            }
        }
    };

    load_tile(0);
    store_tile(0);
    __syncthreads();
    for (int tk_i = 0; tk_i < tk; ++tk_i) {
        const int cur = tk_i & 1;
        const bool have_next = tk_i + 1 < tk;
        if (have_next) load_tile(tk_i + 1);
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const uint2 xu = *(const uint2*)&Xs[cur][r][ty * RM];
            const __half2 x01 = pf_h2_from_u32(xu.x);
            const __half2 x23 = pf_h2_from_u32(xu.y);
            const float2 xf01 = __half22float2(x01);
            const float2 xf23 = __half22float2(x23);
            sx[0] += xf01.x;
            sx[1] += xf01.y;
            sx[2] += xf23.x;
            sx[3] += xf23.y;
            const __half2 xv[RM] = {
                __low2half2(x01), __high2half2(x01),
                __low2half2(x23), __high2half2(x23)
            };
            const uint4 wu = *(const uint4*)&Ws[cur][r][tx * 8];
            const __half2 wv[RNH] = {
                pf_h2_from_u32(wu.x), pf_h2_from_u32(wu.y),
                pf_h2_from_u32(wu.z), pf_h2_from_u32(wu.w)
            };
#pragma unroll
            for (int im = 0; im < RM; ++im)
#pragma unroll
                for (int ih = 0; ih < RNH; ++ih)
                    hacc[im][ih] = __hfma2(xv[im], wv[ih], hacc[im][ih]);
        }
#pragma unroll
        for (int im = 0; im < RM; ++im) {
#pragma unroll
            for (int ih = 0; ih < RNH; ++ih) {
                const float2 hf = __half22float2(hacc[im][ih]);
                acc[im][2 * ih] += hf.x;
                acc[im][2 * ih + 1] += hf.y;
                hacc[im][ih] = hzero;
            }
        }
        if (have_next) store_tile(cur ^ 1);
        __syncthreads();
    }

    const int N = tn * 16;
#pragma unroll
    for (int im = 0; im < RM; ++im) {
        const int gm = m0 + ty * RM + im;
        if (gm < M) {
#pragma unroll
            for (int in = 0; in < RN; ++in) {
                const int gn = tn0 * 16 + tx * 8 + in;
                if (gn < N) y[(size_t)gm * N + gn] = fmaf(512.0f * KINV, acc[im][in], KOFF_C * sx[im]);
            }
        }
    }
}

// BM=32/BN=64 dense FP16 core: 128 threads and a 4x4 register tile.
__global__ void __launch_bounds__(128) inkwell_exl3_gemm_fp16_narrow_core(
        const uint32_t* __restrict__ trel,
        const float* __restrict__ x, float* __restrict__ y,
        int M, int tk, int tn, int ka, int hk) {
    constexpr int BM = 32, BN = 64, RM = 4, RN = 4;
    constexpr int NTILE = BN / 16;
    constexpr int RNH = RN / 2;
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM;
    const int tn0 = blockIdx.x * NTILE;
    const int w = pf_rbits_words(ka, hk);
    const int r_bits = hk ? 256 * ka + 128 : 256 * ka;
    const int nw = r_bits >> 5;
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF_C = 1024.f * KINV + __half2float(__ushort_as_half(0xc931)) + 512.f * KINV;

    __shared__ __align__(16) __half Ws[2][16][BN + 8];
    __shared__ __align__(16) __half Xs[2][16][BM + 8];

    const int dtile = tid >> 5;
    const int du = tid & 31;
    const int dc = du >> 1;
    const int dm = du & 1;
    PfDecodePlan plan[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        const int dmz = dm + 2 * z;
        const int i0 = 32 * (dc & 7) + 8 * dmz + 4 * (dc >> 3);
        plan[z] = pf_decode_plan(i0, ka, hk, r_bits, nw);
    }

    const int ty = tid >> 4;
    const int tx = tid & 15;
    float acc[RM][RN];
    float sx[RM];
    __half2 hacc[RM][RNH];
    const __half2 hzero = __float2half2_rn(0.f);
#pragma unroll
    for (int im = 0; im < RM; ++im) {
        sx[im] = 0.f;
#pragma unroll
        for (int in = 0; in < RN; ++in) acc[im][in] = 0.f;
#pragma unroll
        for (int ih = 0; ih < RNH; ++ih) hacc[im][ih] = hzero;
    }

    float4 xreg;
    uint32_t rw[2][2] = {};
    auto load_tile = [&](int tk_i) {
        const int tn_i = tn0 + dtile;
        const int mm = tid >> 2;
        const int rq = tid & 3;
        const int gm = m0 + mm;
        xreg = (gm < M)
            ? *(const float4*)(x + (size_t)gm * tk * 16 + tk_i * 16 + rq * 4)
            : make_float4(0.f, 0.f, 0.f, 0.f);
        if (tn_i < tn) {
            const uint32_t* tile_ring = trel + ((size_t)tk_i * tn + tn_i) * (size_t)w;
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                rw[z][0] = __ldg(tile_ring + plan[z].m0w);
                rw[z][1] = __ldg(tile_ring + plan[z].m1w);
            }
        }
    };
    auto store_tile = [&](int buf) {
        const int tn_i = tn0 + dtile;
        const int mm = tid >> 2;
        const int rq = tid & 3;
        Xs[buf][rq * 4][mm] = __float2half_rn(xreg.x);
        Xs[buf][rq * 4 + 1][mm] = __float2half_rn(xreg.y);
        Xs[buf][rq * 4 + 2][mm] = __float2half_rn(xreg.z);
        Xs[buf][rq * 4 + 3][mm] = __float2half_rn(xreg.w);
        if (tn_i < tn) {
            const int col = dtile * 16 + dc;
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                const int dmz = dm + 2 * z;
                __half h0, h1, h2, h3;
                pf_decode4_words_f16(rw[z][0], rw[z][1], plan[z], h0, h1, h2, h3);
                Ws[buf][2 * dmz][col] = h0;
                Ws[buf][2 * dmz + 1][col] = h1;
                Ws[buf][2 * dmz + 8][col] = h2;
                Ws[buf][2 * dmz + 9][col] = h3;
            }
        }
    };

    load_tile(0);
    store_tile(0);
    __syncthreads();
    for (int tk_i = 0; tk_i < tk; ++tk_i) {
        const int cur = tk_i & 1;
        const bool have_next = tk_i + 1 < tk;
        if (have_next) load_tile(tk_i + 1);
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const uint2 xu = *(const uint2*)&Xs[cur][r][ty * RM];
            const __half2 x01 = pf_h2_from_u32(xu.x);
            const __half2 x23 = pf_h2_from_u32(xu.y);
            const float2 xf01 = __half22float2(x01);
            const float2 xf23 = __half22float2(x23);
            sx[0] += xf01.x;
            sx[1] += xf01.y;
            sx[2] += xf23.x;
            sx[3] += xf23.y;
            const __half2 xv[RM] = {
                __low2half2(x01), __high2half2(x01),
                __low2half2(x23), __high2half2(x23)
            };
            const uint2 wu = *(const uint2*)&Ws[cur][r][tx * 4];
            const __half2 wv[RNH] = {pf_h2_from_u32(wu.x), pf_h2_from_u32(wu.y)};
#pragma unroll
            for (int im = 0; im < RM; ++im)
#pragma unroll
                for (int ih = 0; ih < RNH; ++ih)
                    hacc[im][ih] = __hfma2(xv[im], wv[ih], hacc[im][ih]);
        }
#pragma unroll
        for (int im = 0; im < RM; ++im) {
#pragma unroll
            for (int ih = 0; ih < RNH; ++ih) {
                const float2 hf = __half22float2(hacc[im][ih]);
                acc[im][2 * ih] += hf.x;
                acc[im][2 * ih + 1] += hf.y;
                hacc[im][ih] = hzero;
            }
        }
        if (have_next) store_tile(cur ^ 1);
        __syncthreads();
    }

    const int N = tn * 16;
#pragma unroll
    for (int im = 0; im < RM; ++im) {
        const int gm = m0 + ty * RM + im;
        if (gm < M) {
#pragma unroll
            for (int in = 0; in < RN; ++in) {
                const int gn = tn0 * 16 + tx * 4 + in;
                if (gn < N) y[(size_t)gm * N + gn] = fmaf(512.0f * KINV, acc[im][in], KOFF_C * sx[im]);
            }
        }
    }
}

// Grouped 32-row MoE FP16 core.  One warp owns one 16-column trellis tile;
// each thread then owns four contiguous output columns.
__global__ void __launch_bounds__(256) inkwell_exl3_moe_grouped_gemm_fp16_kernel(
        const uint64_t* __restrict__ descs,
        const int* __restrict__ tile_expert, const int* __restrict__ tile_start,
        const int* __restrict__ tile_count, const int* __restrict__ tile_n,
        const float* __restrict__ xh, const float* __restrict__ rowsum, float* __restrict__ y,
        int tk, int tn, int tile_base_index, int tile_mode) {
    constexpr int BM = 32, BN = 128, RM = 4, RN = 4;
    constexpr int RNH = RN / 2;
    const int mt = tile_base_index + blockIdx.y;
    if (mt >= *tile_n) return;
    const int ex = tile_expert[mt];
    const int row0 = tile_start[mt];
    const int rows = tile_count[mt];
    if (tile_mode == 1 && rows > 32) return;
    if (tile_mode == 2 && rows <= 32) return;
    const uint64_t* d = descs + ex * 4;
    const uint32_t* trel = (const uint32_t*)(uintptr_t)d[0];
    const int ka = (int)(d[3] & 0xff);
    const int hk = (int)((d[3] >> 8) & 1);
    const int tid = threadIdx.x;
    const int tn0 = blockIdx.x * 8;
    const int w = pf_rbits_words(ka, hk);
    const int r_bits = hk ? 256 * ka + 128 : 256 * ka;
    const int nw = r_bits >> 5;
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF_C = 1024.f * KINV + __half2float(__ushort_as_half(0xc931)) + 512.f * KINV;
    __shared__ __align__(16) __half Ws[2][16][BN + 8];
    __shared__ __align__(16) __half Xs[2][16][BM + 8];

    const int dtile = tid >> 5;
    const int du = tid & 31;
    const int dc = du >> 1;
    const int dm = du & 1;
    PfDecodePlan plan[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        const int dmz = dm + 2 * z;
        const int i0 = 32 * (dc & 7) + 8 * dmz + 4 * (dc >> 3);
        plan[z] = pf_decode_plan(i0, ka, hk, r_bits, nw);
    }

    const int ty = tid >> 5;
    const int tx = tid & 31;
    const int K = tk * 16;
    const int N = tn * 16;
    const __half2 hzero = __float2half2_rn(0.f);
    for (int rbase = 0; rbase < rows; rbase += BM) {
        const int rcnt = min(BM, rows - rbase);
        float4 xreg = make_float4(0.f, 0.f, 0.f, 0.f);
        uint32_t ringv = 0;
        auto load_tile = [&](int tk_i) {
            const int tn_i = tn0 + dtile;
            ringv = 0;
            if (tn_i < tn && du < w) {
                ringv = __ldg(trel + ((size_t)tk_i * tn + tn_i) * (size_t)w + du);
            }
            if (tid < 4 * BM) {
                const int mm = tid >> 2;
                const int rq = tid & 3;
                xreg = (mm < rcnt)
                    ? *(const float4*)(xh + (size_t)(row0 + rbase + mm) * K + tk_i * 16 + rq * 4)
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        };
        auto store_tile = [&](int buf) {
            const int tn_i = tn0 + dtile;
            if (tid < 4 * BM) {
                const int mm = tid >> 2;
                const int rq = tid & 3;
                Xs[buf][rq * 4][mm] = __float2half_rn(xreg.x);
                Xs[buf][rq * 4 + 1][mm] = __float2half_rn(xreg.y);
                Xs[buf][rq * 4 + 2][mm] = __float2half_rn(xreg.z);
                Xs[buf][rq * 4 + 3][mm] = __float2half_rn(xreg.w);
            }
            if (tn_i < tn) {
                const int col = dtile * 16 + dc;
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    const int dmz = dm + 2 * z;
                    __half h0, h1, h2, h3;
                    const uint32_t r0 = __shfl_sync(0xffffffffu, ringv, plan[z].m0w);
                    const uint32_t r1 = __shfl_sync(0xffffffffu, ringv, plan[z].m1w);
                    pf_decode4_words_f16(r0, r1, plan[z], h0, h1, h2, h3);
                    Ws[buf][2 * dmz][col] = h0;
                    Ws[buf][2 * dmz + 1][col] = h1;
                    Ws[buf][2 * dmz + 8][col] = h2;
                    Ws[buf][2 * dmz + 9][col] = h3;
                }
            }
        };
        float acc[RM][RN];
        __half2 hacc[RM][RNH];
#pragma unroll
        for (int im = 0; im < RM; ++im) {
#pragma unroll
            for (int in = 0; in < RN; ++in) acc[im][in] = 0.f;
#pragma unroll
            for (int ih = 0; ih < RNH; ++ih) hacc[im][ih] = hzero;
        }
        load_tile(0);
        store_tile(0);
        __syncthreads();
        for (int tk_i = 0; tk_i < tk; ++tk_i) {
            const int cur = tk_i & 1;
            const bool have_next = tk_i + 1 < tk;
            if (have_next) load_tile(tk_i + 1);

            if (ty * RM < rcnt) {
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const uint2 xu = *(const uint2*)&Xs[cur][r][ty * RM];
                    const __half2 x01 = pf_h2_from_u32(xu.x);
                    const __half2 x23 = pf_h2_from_u32(xu.y);
                    const __half2 xv[RM] = {
                        __low2half2(x01), __high2half2(x01),
                        __low2half2(x23), __high2half2(x23)
                    };
                    const uint2 wu = *(const uint2*)&Ws[cur][r][tx * 4];
                    const __half2 wv[RNH] = {pf_h2_from_u32(wu.x), pf_h2_from_u32(wu.y)};
#pragma unroll
                    for (int im = 0; im < RM; ++im)
#pragma unroll
                        for (int ih = 0; ih < RNH; ++ih)
                            hacc[im][ih] = __hfma2(xv[im], wv[ih], hacc[im][ih]);
                }
            }
#pragma unroll
            for (int im = 0; im < RM; ++im) {
#pragma unroll
                for (int ih = 0; ih < RNH; ++ih) {
                    const float2 hf = __half22float2(hacc[im][ih]);
                    acc[im][2 * ih] += hf.x;
                    acc[im][2 * ih + 1] += hf.y;
                    hacc[im][ih] = hzero;
                }
            }
            if (have_next) store_tile(cur ^ 1);
            __syncthreads();
        }
#pragma unroll
        for (int im = 0; im < RM; ++im) {
            const int lr = rbase + ty * RM + im;
            if (lr < rows) {
                const float off = KOFF_C * rowsum[row0 + lr];
#pragma unroll
                for (int in = 0; in < RN; ++in) {
                    const int gn = tn0 * 16 + tx * RN + in;
                    if (gn < N) y[(size_t)(row0 + lr) * N + gn] = fmaf(512.0f * KINV, acc[im][in], off);
                }
            }
        }
    }
}

// Grouped 64-row MoE FP16 core.  Both 32-row halves consume the same decoded
// weight tile, halving weight decode and shared-memory traffic per row.
__global__ void __launch_bounds__(256) inkwell_exl3_moe_grouped_gemm64_fp16_kernel(
        const uint64_t* __restrict__ descs,
        const int* __restrict__ tile_expert, const int* __restrict__ tile_start,
        const int* __restrict__ tile_count, const int* __restrict__ tile_n,
        const float* __restrict__ xh, const float* __restrict__ rowsum, float* __restrict__ y,
        int tk, int tn, int tile_base_index, int tile_mode) {
    constexpr int BM = 64, BN = 128, RM = 4, RN = 4;
    constexpr int RNH = RN / 2;
    const int mt = tile_base_index + blockIdx.y;
    if (mt >= *tile_n) return;
    const int ex = tile_expert[mt];
    const int row0 = tile_start[mt];
    const int rows = tile_count[mt];
    if (tile_mode == 1 && rows > 32) return;
    if (tile_mode == 2 && rows <= 32) return;
    const uint64_t* d = descs + ex * 4;
    const uint32_t* trel = (const uint32_t*)(uintptr_t)d[0];
    const int ka = (int)(d[3] & 0xff);
    const int hk = (int)((d[3] >> 8) & 1);
    const int tid = threadIdx.x;
    const int tn0 = blockIdx.x * 8;
    const int w = pf_rbits_words(ka, hk);
    const int r_bits = hk ? 256 * ka + 128 : 256 * ka;
    const int nw = r_bits >> 5;
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF_C = 1024.f * KINV + __half2float(__ushort_as_half(0xc931)) + 512.f * KINV;
    __shared__ __align__(16) __half Ws[2][16][BN + 8];
    __shared__ __align__(16) __half Xs[2][16][BM + 8];

    const int dtile = tid >> 5;
    const int du = tid & 31;
    const int dc = du >> 1;
    const int dm = du & 1;
    PfDecodePlan plan[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        const int dmz = dm + 2 * z;
        const int i0 = 32 * (dc & 7) + 8 * dmz + 4 * (dc >> 3);
        plan[z] = pf_decode_plan(i0, ka, hk, r_bits, nw);
    }

    const int ty = tid >> 5;
    const int tx = tid & 31;
    const int K = tk * 16;
    const int N = tn * 16;
    const __half2 hzero = __float2half2_rn(0.f);
    for (int rbase = 0; rbase < rows; rbase += BM) {
        const int rcnt = min(BM, rows - rbase);
        float4 xreg = make_float4(0.f, 0.f, 0.f, 0.f);
        uint32_t ringv = 0;
        auto load_tile = [&](int tk_i) {
            const int tn_i = tn0 + dtile;
            ringv = 0;
            if (tn_i < tn && du < w) {
                ringv = __ldg(trel + ((size_t)tk_i * tn + tn_i) * (size_t)w + du);
            }
            if (tid < 4 * BM) {
                const int mm = tid >> 2;
                const int rq = tid & 3;
                xreg = (mm < rcnt)
                    ? *(const float4*)(xh + (size_t)(row0 + rbase + mm) * K + tk_i * 16 + rq * 4)
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        };
        auto store_tile = [&](int buf) {
            const int tn_i = tn0 + dtile;
            if (tid < 4 * BM) {
                const int mm = tid >> 2;
                const int rq = tid & 3;
                Xs[buf][rq * 4][mm] = __float2half_rn(xreg.x);
                Xs[buf][rq * 4 + 1][mm] = __float2half_rn(xreg.y);
                Xs[buf][rq * 4 + 2][mm] = __float2half_rn(xreg.z);
                Xs[buf][rq * 4 + 3][mm] = __float2half_rn(xreg.w);
            }
            if (tn_i < tn) {
                const int col = dtile * 16 + dc;
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    const int dmz = dm + 2 * z;
                    __half h0, h1, h2, h3;
                    const uint32_t r0 = __shfl_sync(0xffffffffu, ringv, plan[z].m0w);
                    const uint32_t r1 = __shfl_sync(0xffffffffu, ringv, plan[z].m1w);
                    pf_decode4_words_f16(r0, r1, plan[z], h0, h1, h2, h3);
                    Ws[buf][2 * dmz][col] = h0;
                    Ws[buf][2 * dmz + 1][col] = h1;
                    Ws[buf][2 * dmz + 8][col] = h2;
                    Ws[buf][2 * dmz + 9][col] = h3;
                }
            }
        };
        float acc[2][RM][RN];
        __half2 hacc[2][RM][RNH];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int im = 0; im < RM; ++im) {
#pragma unroll
                for (int in = 0; in < RN; ++in) acc[h][im][in] = 0.f;
#pragma unroll
                for (int ih = 0; ih < RNH; ++ih) hacc[h][im][ih] = hzero;
            }
        load_tile(0);
        store_tile(0);
        __syncthreads();
        for (int tk_i = 0; tk_i < tk; ++tk_i) {
            const int cur = tk_i & 1;
            const bool have_next = tk_i + 1 < tk;
            if (have_next) load_tile(tk_i + 1);

            if (rcnt > 32) {
                const bool valid1 = 32 + ty * RM < rcnt;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const uint2 xu0 = *(const uint2*)&Xs[cur][r][ty * RM];
                    const uint2 xu1 = *(const uint2*)&Xs[cur][r][32 + ty * RM];
                    const uint2 wu = *(const uint2*)&Ws[cur][r][tx * 4];
                    const __half2 x01 = pf_h2_from_u32(xu0.x);
                    const __half2 x23 = pf_h2_from_u32(xu0.y);
                    const __half2 y01 = pf_h2_from_u32(xu1.x);
                    const __half2 y23 = pf_h2_from_u32(xu1.y);
                    const __half2 xv0[RM] = {
                        __low2half2(x01), __high2half2(x01),
                        __low2half2(x23), __high2half2(x23)
                    };
                    const __half2 xv1[RM] = {
                        __low2half2(y01), __high2half2(y01),
                        __low2half2(y23), __high2half2(y23)
                    };
                    const __half2 wv[RNH] = {pf_h2_from_u32(wu.x), pf_h2_from_u32(wu.y)};
#pragma unroll
                    for (int im = 0; im < RM; ++im)
#pragma unroll
                        for (int ih = 0; ih < RNH; ++ih)
                            hacc[0][im][ih] = __hfma2(xv0[im], wv[ih], hacc[0][im][ih]);
                    if (valid1) {
#pragma unroll
                        for (int im = 0; im < RM; ++im)
#pragma unroll
                            for (int ih = 0; ih < RNH; ++ih)
                                hacc[1][im][ih] = __hfma2(xv1[im], wv[ih], hacc[1][im][ih]);
                    }
                }
            } else {
                if (ty * RM < rcnt) {
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const uint2 xu0 = *(const uint2*)&Xs[cur][r][ty * RM];
                        const uint2 wu = *(const uint2*)&Ws[cur][r][tx * 4];
                        const __half2 x01 = pf_h2_from_u32(xu0.x);
                        const __half2 x23 = pf_h2_from_u32(xu0.y);
                        const __half2 xv0[RM] = {
                            __low2half2(x01), __high2half2(x01),
                            __low2half2(x23), __high2half2(x23)
                        };
                        const __half2 wv[RNH] = {pf_h2_from_u32(wu.x), pf_h2_from_u32(wu.y)};
#pragma unroll
                        for (int im = 0; im < RM; ++im)
#pragma unroll
                            for (int ih = 0; ih < RNH; ++ih)
                                hacc[0][im][ih] = __hfma2(xv0[im], wv[ih], hacc[0][im][ih]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int im = 0; im < RM; ++im) {
#pragma unroll
                    for (int ih = 0; ih < RNH; ++ih) {
                        const float2 hf = __half22float2(hacc[h][im][ih]);
                        acc[h][im][2 * ih] += hf.x;
                        acc[h][im][2 * ih + 1] += hf.y;
                        hacc[h][im][ih] = hzero;
                    }
                }
            }
            if (have_next) store_tile(cur ^ 1);
            __syncthreads();
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int im = 0; im < RM; ++im) {
                const int lr = rbase + h * 32 + ty * RM + im;
                if (lr < rows) {
                    const float off = KOFF_C * rowsum[row0 + lr];
#pragma unroll
                    for (int in = 0; in < RN; ++in) {
                        const int gn = tn0 * 16 + tx * RN + in;
                        if (gn < N) y[(size_t)(row0 + lr) * N + gn] = fmaf(512.0f * KINV, acc[h][im][in], off);
                    }
                }
            }
        }
    }
}

static inline void pf_launch_gemm_fp16(const uint32_t* trel, const float* xh, float* t,
        int M, int tk, int tn, int ka, int hk, cudaStream_t st) {
    if (tn <= 72 || M <= 32) {
        dim3 g((tn + 3) / 4, (M + 31) / 32);
        inkwell_exl3_gemm_fp16_narrow_core<<<g, 128, 0, st>>>(trel, xh, t, M, tk, tn, ka, hk);
    } else {
        dim3 g((tn + 3) / 4, (M + 63) / 64);
        inkwell_exl3_gemm_fp16_wide_core<<<g, 128, 0, st>>>(trel, xh, t, M, tk, tn, ka, hk);
    }
}

static inline void pf_launch_grouped_gemm_fp16(bool bm64, dim3 g, const void* descs,
        const int* tile_expert, const int* tile_start, const int* tile_count, const int* tile_n,
        const float* xh, const float* rowsum, float* y, int tk, int tn, int tile_base, cudaStream_t st) {
    if (bm64) {
        inkwell_exl3_moe_grouped_gemm_fp16_kernel<<<g, 256, 0, st>>>((const uint64_t*)descs,
            tile_expert, tile_start, tile_count, tile_n, xh, rowsum, y, tk, tn, tile_base, 1);
        inkwell_exl3_moe_grouped_gemm64_fp16_kernel<<<g, 256, 0, st>>>((const uint64_t*)descs,
            tile_expert, tile_start, tile_count, tile_n, xh, rowsum, y, tk, tn, tile_base, 2);
    } else {
        inkwell_exl3_moe_grouped_gemm_fp16_kernel<<<g, 256, 0, st>>>((const uint64_t*)descs,
            tile_expert, tile_start, tile_count, tile_n, xh, rowsum, y, tk, tn, tile_base, 0);
    }
}
