#pragma once

// INT8 tensor-core EXL3 prefill GEMM kernels.  The q8 activation and trellis
// decode paths both pack one 16-position K tile as four words in the same EXL3
// ring order, so two adjacent tiles form one m16n8k32 IMMA K step without any
// byte re-permutation.

__device__ __forceinline__ void pf_mma_m16n8k32_s8(
        int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1]) : "r"(a2), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[2]), "+r"(d[3]) : "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d[2]), "+r"(d[3]) : "r"(a3), "r"(b1));
#else
    // Exact PTX-ISA lane-mapping emulation so the full TC kernels can be
    // verified bit-exact against DP4A on sm_61 hardware via INKWELL_PF_TC=1.
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        const uint32_t a0s = __shfl_sync(0xffffffffu, a0, (g << 2) | s);
        const uint32_t a1s = __shfl_sync(0xffffffffu, a1, (g << 2) | s);
        const uint32_t a2s = __shfl_sync(0xffffffffu, a2, (g << 2) | s);
        const uint32_t a3s = __shfl_sync(0xffffffffu, a3, (g << 2) | s);
        const uint32_t b0_c0 = __shfl_sync(0xffffffffu, b0, ((2 * t) << 2) | s);
        const uint32_t b1_c0 = __shfl_sync(0xffffffffu, b1, ((2 * t) << 2) | s);
        const uint32_t b0_c1 = __shfl_sync(0xffffffffu, b0, ((2 * t + 1) << 2) | s);
        const uint32_t b1_c1 = __shfl_sync(0xffffffffu, b1, ((2 * t + 1) << 2) | s);
        d[0] = pf_dp4a_s32_s32((int)a0s, b0_c0, pf_dp4a_s32_s32((int)a2s, b1_c0, d[0]));
        d[1] = pf_dp4a_s32_s32((int)a0s, b0_c1, pf_dp4a_s32_s32((int)a2s, b1_c1, d[1]));
        d[2] = pf_dp4a_s32_s32((int)a1s, b0_c0, pf_dp4a_s32_s32((int)a3s, b1_c0, d[2]));
        d[3] = pf_dp4a_s32_s32((int)a1s, b0_c1, pf_dp4a_s32_s32((int)a3s, b1_c1, d[3]));
    }
#endif
}

template<int MS, int NS>
__device__ __forceinline__ void pf_tc_i8_zero_acc(
        float (&acc)[MS][NS][4], int (&iacc)[MS][NS][4]) {
#pragma unroll
    for (int mi = 0; mi < MS; ++mi)
#pragma unroll
        for (int ni = 0; ni < NS; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc[mi][ni][q] = 0.f;
                iacc[mi][ni][q] = 0;
            }
}

// Fragment rows are (g, g, g+8, g+8) for q=(0,1,2,3), so q0/q1 use the
// lower row scale and q2/q3 use the upper row scale.
template<int MS, int NS>
__device__ __forceinline__ void pf_tc_i8_flush_acc(
        float (&acc)[MS][NS][4], int (&iacc)[MS][NS][4],
        const float (&sc0)[MS], const float (&sc1)[MS]) {
#pragma unroll
    for (int mi = 0; mi < MS; ++mi)
#pragma unroll
        for (int ni = 0; ni < NS; ++ni) {
            acc[mi][ni][0] = fmaf((float)iacc[mi][ni][0], sc0[mi], acc[mi][ni][0]);
            acc[mi][ni][1] = fmaf((float)iacc[mi][ni][1], sc0[mi], acc[mi][ni][1]);
            acc[mi][ni][2] = fmaf((float)iacc[mi][ni][2], sc1[mi], acc[mi][ni][2]);
            acc[mi][ni][3] = fmaf((float)iacc[mi][ni][3], sc1[mi], acc[mi][ni][3]);
            iacc[mi][ni][0] = 0;
            iacc[mi][ni][1] = 0;
            iacc[mi][ni][2] = 0;
            iacc[mi][ni][3] = 0;
        }
}

__device__ __forceinline__ uint32_t pf_tc_decode4_words_q8_shfl(
        uint32_t ringv, PfDecodePlan p) {
    const uint32_t r0 = __shfl_sync(0xffffffffu, ringv, p.m0w);
    const uint32_t r1 = __shfl_sync(0xffffffffu, ringv, p.m1w);
    return pf_decode4_words_q8(r0, r1, p);
}

// Dense BM=128/BN=64 tensor-core core.  Eight warps decode four 16-column
// tiles for two K tiles per shared-memory buffer.  In the compute phase they
// form a 4x2 warp grid; each warp owns two m16 subtiles and four n8 subtiles.
__global__ void __launch_bounds__(256) inkwell_exl3_gemm_tc_i8_wide128_core(
        const uint32_t* __restrict__ trel,
        const int32_t* __restrict__ xq, const float* __restrict__ xscale,
        const float* __restrict__ rowsum, float* __restrict__ y,
        int M, int tk, int tn, int ka, int hk) {
    constexpr int BM = 128, BN = 64;
    constexpr int NTILE = BN / 16;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int qt = lane & 3;
    const int wid = tid >> 5;
    const int m0 = blockIdx.y * BM;
    const int tn0 = blockIdx.x * NTILE;
    const int w = pf_rbits_words(ka, hk);
    const int r_bits = hk ? 256 * ka + 128 : 256 * ka;
    const int nw = r_bits >> 5;
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF_C = 1024.f * KINV + __half2float(__ushort_as_half(0xc931)) + 512.f * KINV;
    const int kb = tk >> 3;

    __shared__ __align__(16) uint32_t Ws[2][BN][12];
    __shared__ __align__(16) int32_t Xs[2][BM][12];

    const int dtile = wid & 3;
    const int dh = wid >> 2;
    const int dc = lane >> 1;
    const int dm = lane & 1;
    PfDecodePlan plan[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        const int dmz = dm + 2 * z;
        const int i0 = 32 * (dc & 7) + 8 * dmz + 4 * (dc >> 3);
        plan[z] = pf_decode_plan(i0, ka, hk, r_bits, nw);
    }

    const int wm = wid >> 1;
    const int wn = wid & 1;
    float acc[2][4][4];
    int iacc[2][4][4];
    pf_tc_i8_zero_acc(acc, iacc);

    uint4 xreg[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    uint32_t rw[2][2] = {{0u, 0u}, {0u, 0u}};
    auto load_tile = [&](int tk0) {
        const int tn_i = tn0 + dtile;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk_i = tk0 + h;
            if (tid < BM) {
                const int gm = m0 + tid;
                xreg[h] = (tk_i < tk && gm < M)
                    ? *(const uint4*)(xq + (size_t)gm * (tk * 4) + tk_i * 4)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int tk_w = tk0 + dh;
        if (tk_w < tk && tn_i < tn) {
            const uint32_t* tile_ring = trel + ((size_t)tk_w * tn + tn_i) * (size_t)w;
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                rw[z][0] = __ldg(tile_ring + plan[z].m0w);
                rw[z][1] = __ldg(tile_ring + plan[z].m1w);
            }
        }
    };
    auto store_tile = [&](int buf) {
        const int tn_i = tn0 + dtile;
        if (tid < BM) {
            const int mm = tid;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                Xs[buf][mm][4 * h] = (int32_t)xreg[h].x;
                Xs[buf][mm][4 * h + 1] = (int32_t)xreg[h].y;
                Xs[buf][mm][4 * h + 2] = (int32_t)xreg[h].z;
                Xs[buf][mm][4 * h + 3] = (int32_t)xreg[h].w;
            }
        }
        const bool wvalid = tn_i < tn;
        const int col = dtile * 16 + dc;
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const int dmz = dm + 2 * z;
            const uint32_t qw = wvalid ? pf_decode4_words_q8(rw[z][0], rw[z][1], plan[z]) : 0u;
            Ws[buf][col][4 * dh + dmz] = qw;
        }
    };

    load_tile(0);
    store_tile(0);
    __syncthreads();
    for (int tk_i = 0; tk_i < tk; tk_i += 2) {
        const int cur = (tk_i >> 1) & 1;
        const bool have_next = tk_i + 2 < tk;
        if (have_next) load_tile(tk_i + 2);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int mr = wm * 32 + mi * 16 + g;
            const uint32_t a0 = (uint32_t)Xs[cur][mr][qt];
            const uint32_t a1 = (uint32_t)Xs[cur][mr + 8][qt];
            const uint32_t a2 = (uint32_t)Xs[cur][mr][4 + qt];
            const uint32_t a3 = (uint32_t)Xs[cur][mr + 8][4 + qt];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nc = wn * 32 + ni * 8 + g;
                const uint32_t b0 = Ws[cur][nc][qt];
                const uint32_t b1 = Ws[cur][nc][4 + qt];
                pf_mma_m16n8k32_s8(iacc[mi][ni], a0, a1, a2, a3, b0, b1);
            }
        }
        if (((tk_i + 1) & 7) == 7) {
            const int b128 = (tk_i + 1) >> 3;
            float sc0[2], sc1[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int gm0 = m0 + wm * 32 + mi * 16 + g;
                const int gm1 = gm0 + 8;
                sc0[mi] = (gm0 < M) ? xscale[(size_t)gm0 * kb + b128] : 0.f;
                sc1[mi] = (gm1 < M) ? xscale[(size_t)gm1 * kb + b128] : 0.f;
            }
            pf_tc_i8_flush_acc(acc, iacc, sc0, sc1);
        }
        if (have_next) store_tile(cur ^ 1);
        __syncthreads();
    }

    const int N = tn * 16;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = m0 + wm * 32 + mi * 16 + g;
        const int gm1 = gm0 + 8;
        const float off0 = (gm0 < M) ? KOFF_C * rowsum[gm0] : 0.f;
        const float off1 = (gm1 < M) ? KOFF_C * rowsum[gm1] : 0.f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn = tn0 * 16 + wn * 32 + ni * 8 + 2 * qt;
            if (gm0 < M) {
                if (gn < N) y[(size_t)gm0 * N + gn] = fmaf(4.0f * KINV, acc[mi][ni][0], off0);
                if (gn + 1 < N) y[(size_t)gm0 * N + gn + 1] = fmaf(4.0f * KINV, acc[mi][ni][1], off0);
            }
            if (gm1 < M) {
                if (gn < N) y[(size_t)gm1 * N + gn] = fmaf(4.0f * KINV, acc[mi][ni][2], off1);
                if (gn + 1 < N) y[(size_t)gm1 * N + gn + 1] = fmaf(4.0f * KINV, acc[mi][ni][3], off1);
            }
        }
    }
}

// Dense BM=64/BN=64 tensor-core core.  Four warps decode both K tiles in a
// pair, then form a 2x2 warp grid with the same 32x32 per-warp fragment tile
// shape as the 128-row kernel.
__global__ void __launch_bounds__(128) inkwell_exl3_gemm_tc_i8_wide64_core(
        const uint32_t* __restrict__ trel,
        const int32_t* __restrict__ xq, const float* __restrict__ xscale,
        const float* __restrict__ rowsum, float* __restrict__ y,
        int M, int tk, int tn, int ka, int hk) {
    constexpr int BM = 64, BN = 64;
    constexpr int NTILE = BN / 16;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int qt = lane & 3;
    const int wid = tid >> 5;
    const int m0 = blockIdx.y * BM;
    const int tn0 = blockIdx.x * NTILE;
    const int w = pf_rbits_words(ka, hk);
    const int r_bits = hk ? 256 * ka + 128 : 256 * ka;
    const int nw = r_bits >> 5;
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF_C = 1024.f * KINV + __half2float(__ushort_as_half(0xc931)) + 512.f * KINV;
    const int kb = tk >> 3;

    __shared__ __align__(16) uint32_t Ws[2][BN][12];
    __shared__ __align__(16) int32_t Xs[2][BM][12];

    const int dtile = wid;
    const int dc = lane >> 1;
    const int dm = lane & 1;
    PfDecodePlan plan[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        const int dmz = dm + 2 * z;
        const int i0 = 32 * (dc & 7) + 8 * dmz + 4 * (dc >> 3);
        plan[z] = pf_decode_plan(i0, ka, hk, r_bits, nw);
    }

    const int wm = wid >> 1;
    const int wn = wid & 1;
    float acc[2][4][4];
    int iacc[2][4][4];
    pf_tc_i8_zero_acc(acc, iacc);

    uint4 xreg[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    uint32_t rw[2][2][2] = {};
    auto load_tile = [&](int tk0) {
        const int tn_i = tn0 + dtile;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk_i = tk0 + h;
            if (tid < BM) {
                const int gm = m0 + tid;
                xreg[h] = (tk_i < tk && gm < M)
                    ? *(const uint4*)(xq + (size_t)gm * (tk * 4) + tk_i * 4)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if (tk_i < tk && tn_i < tn) {
                const uint32_t* tile_ring = trel + ((size_t)tk_i * tn + tn_i) * (size_t)w;
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    rw[h][z][0] = __ldg(tile_ring + plan[z].m0w);
                    rw[h][z][1] = __ldg(tile_ring + plan[z].m1w);
                }
            }
        }
    };
    auto store_tile = [&](int buf) {
        const int tn_i = tn0 + dtile;
        if (tid < BM) {
            const int mm = tid;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                Xs[buf][mm][4 * h] = (int32_t)xreg[h].x;
                Xs[buf][mm][4 * h + 1] = (int32_t)xreg[h].y;
                Xs[buf][mm][4 * h + 2] = (int32_t)xreg[h].z;
                Xs[buf][mm][4 * h + 3] = (int32_t)xreg[h].w;
            }
        }
        const bool wvalid = tn_i < tn;
        const int col = dtile * 16 + dc;
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                const int dmz = dm + 2 * z;
                const uint32_t qw = wvalid ? pf_decode4_words_q8(rw[h][z][0], rw[h][z][1], plan[z]) : 0u;
                Ws[buf][col][4 * h + dmz] = qw;
            }
    };

    load_tile(0);
    store_tile(0);
    __syncthreads();
    for (int tk_i = 0; tk_i < tk; tk_i += 2) {
        const int cur = (tk_i >> 1) & 1;
        const bool have_next = tk_i + 2 < tk;
        if (have_next) load_tile(tk_i + 2);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int mr = wm * 32 + mi * 16 + g;
            const uint32_t a0 = (uint32_t)Xs[cur][mr][qt];
            const uint32_t a1 = (uint32_t)Xs[cur][mr + 8][qt];
            const uint32_t a2 = (uint32_t)Xs[cur][mr][4 + qt];
            const uint32_t a3 = (uint32_t)Xs[cur][mr + 8][4 + qt];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nc = wn * 32 + ni * 8 + g;
                const uint32_t b0 = Ws[cur][nc][qt];
                const uint32_t b1 = Ws[cur][nc][4 + qt];
                pf_mma_m16n8k32_s8(iacc[mi][ni], a0, a1, a2, a3, b0, b1);
            }
        }
        if (((tk_i + 1) & 7) == 7) {
            const int b128 = (tk_i + 1) >> 3;
            float sc0[2], sc1[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int gm0 = m0 + wm * 32 + mi * 16 + g;
                const int gm1 = gm0 + 8;
                sc0[mi] = (gm0 < M) ? xscale[(size_t)gm0 * kb + b128] : 0.f;
                sc1[mi] = (gm1 < M) ? xscale[(size_t)gm1 * kb + b128] : 0.f;
            }
            pf_tc_i8_flush_acc(acc, iacc, sc0, sc1);
        }
        if (have_next) store_tile(cur ^ 1);
        __syncthreads();
    }

    const int N = tn * 16;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = m0 + wm * 32 + mi * 16 + g;
        const int gm1 = gm0 + 8;
        const float off0 = (gm0 < M) ? KOFF_C * rowsum[gm0] : 0.f;
        const float off1 = (gm1 < M) ? KOFF_C * rowsum[gm1] : 0.f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn = tn0 * 16 + wn * 32 + ni * 8 + 2 * qt;
            if (gm0 < M) {
                if (gn < N) y[(size_t)gm0 * N + gn] = fmaf(4.0f * KINV, acc[mi][ni][0], off0);
                if (gn + 1 < N) y[(size_t)gm0 * N + gn + 1] = fmaf(4.0f * KINV, acc[mi][ni][1], off0);
            }
            if (gm1 < M) {
                if (gn < N) y[(size_t)gm1 * N + gn] = fmaf(4.0f * KINV, acc[mi][ni][2], off1);
                if (gn + 1 < N) y[(size_t)gm1 * N + gn + 1] = fmaf(4.0f * KINV, acc[mi][ni][3], off1);
            }
        }
    }
}

// 32-row grouped MoE tensor-core core.  The eight warps decode eight 16-column
// tiles and then each warp owns one of those 16-column strips across both m16
// subtiles of the 32-row block.
__global__ void __launch_bounds__(256) inkwell_exl3_moe_grouped_gemm_tc_i8_32_kernel(
        const uint64_t* __restrict__ descs,
        const int* __restrict__ tile_expert, const int* __restrict__ tile_start,
        const int* __restrict__ tile_count, const int* __restrict__ tile_n,
        const int32_t* __restrict__ xq, const float* __restrict__ xscale,
        const float* __restrict__ rowsum, float* __restrict__ y,
        int tk, int tn, int tile_base_index, int tile_mode) {
    constexpr int BM = 32, BN = 128;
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
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int qt = lane & 3;
    const int wid = tid >> 5;
    const int tn0 = blockIdx.x * 8;
    const int w = pf_rbits_words(ka, hk);
    const int r_bits = hk ? 256 * ka + 128 : 256 * ka;
    const int nw = r_bits >> 5;
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF_C = 1024.f * KINV + __half2float(__ushort_as_half(0xc931)) + 512.f * KINV;
    const int N = tn * 16;
    const int kb = tk >> 3;

    __shared__ __align__(16) uint32_t Ws[2][BN][12];
    __shared__ __align__(16) int32_t Xs[2][BM][12];

    const int dtile = wid;
    const int dc = lane >> 1;
    const int dm = lane & 1;
    PfDecodePlan plan[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        const int dmz = dm + 2 * z;
        const int i0 = 32 * (dc & 7) + 8 * dmz + 4 * (dc >> 3);
        plan[z] = pf_decode_plan(i0, ka, hk, r_bits, nw);
    }

    const int wn = wid;
    for (int rbase = 0; rbase < rows; rbase += BM) {
        const int rcnt = min(BM, rows - rbase);
        uint4 xreg[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        uint32_t ringv[2] = {0u, 0u};
        float acc[2][2][4];
        int iacc[2][2][4];
        pf_tc_i8_zero_acc(acc, iacc);
        auto load_tile = [&](int tk0) {
            const int tn_i = tn0 + dtile;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk_i = tk0 + h;
                ringv[h] = 0u;
                if (tk_i < tk && tn_i < tn && lane < w)
                    ringv[h] = __ldg(trel + ((size_t)tk_i * tn + tn_i) * (size_t)w + lane);
                if (tid < BM) {
                    const int mm = tid;
                    xreg[h] = (tk_i < tk && mm < rcnt)
                        ? *(const uint4*)(xq + (size_t)(row0 + rbase + mm) * (tk * 4) + tk_i * 4)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto store_tile = [&](int buf) {
            const int tn_i = tn0 + dtile;
            if (tid < BM) {
                const int mm = tid;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    Xs[buf][mm][4 * h] = (int32_t)xreg[h].x;
                    Xs[buf][mm][4 * h + 1] = (int32_t)xreg[h].y;
                    Xs[buf][mm][4 * h + 2] = (int32_t)xreg[h].z;
                    Xs[buf][mm][4 * h + 3] = (int32_t)xreg[h].w;
                }
            }
            const bool wvalid = tn_i < tn;
            const int col = dtile * 16 + dc;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    const int dmz = dm + 2 * z;
                    const uint32_t qw = pf_tc_decode4_words_q8_shfl(ringv[h], plan[z]);
                    Ws[buf][col][4 * h + dmz] = wvalid ? qw : 0u;
                }
        };

        load_tile(0);
        store_tile(0);
        __syncthreads();
        for (int tk_i = 0; tk_i < tk; tk_i += 2) {
            const int cur = (tk_i >> 1) & 1;
            const bool have_next = tk_i + 2 < tk;
            if (have_next) load_tile(tk_i + 2);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int mr = mi * 16 + g;
                const uint32_t a0 = (uint32_t)Xs[cur][mr][qt];
                const uint32_t a1 = (uint32_t)Xs[cur][mr + 8][qt];
                const uint32_t a2 = (uint32_t)Xs[cur][mr][4 + qt];
                const uint32_t a3 = (uint32_t)Xs[cur][mr + 8][4 + qt];
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int nc = wn * 16 + ni * 8 + g;
                    const uint32_t b0 = Ws[cur][nc][qt];
                    const uint32_t b1 = Ws[cur][nc][4 + qt];
                    pf_mma_m16n8k32_s8(iacc[mi][ni], a0, a1, a2, a3, b0, b1);
                }
            }
            if (((tk_i + 1) & 7) == 7) {
                const int b128 = (tk_i + 1) >> 3;
                float sc0[2], sc1[2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int lr0 = rbase + mi * 16 + g;
                    const int lr1 = lr0 + 8;
                    sc0[mi] = (lr0 < rows)
                        ? xscale[(size_t)(row0 + lr0) * kb + b128] : 0.f;
                    sc1[mi] = (lr1 < rows)
                        ? xscale[(size_t)(row0 + lr1) * kb + b128] : 0.f;
                }
                pf_tc_i8_flush_acc(acc, iacc, sc0, sc1);
            }
            if (have_next) store_tile(cur ^ 1);
            __syncthreads();
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int lr0 = rbase + mi * 16 + g;
            const int lr1 = lr0 + 8;
            const float off0 = (lr0 < rows) ? KOFF_C * rowsum[row0 + lr0] : 0.f;
            const float off1 = (lr1 < rows) ? KOFF_C * rowsum[row0 + lr1] : 0.f;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int gn = tn0 * 16 + wn * 16 + ni * 8 + 2 * qt;
                if (lr0 < rows) {
                    if (gn < N) y[(size_t)(row0 + lr0) * N + gn] = fmaf(4.0f * KINV, acc[mi][ni][0], off0);
                    if (gn + 1 < N) y[(size_t)(row0 + lr0) * N + gn + 1] = fmaf(4.0f * KINV, acc[mi][ni][1], off0);
                }
                if (lr1 < rows) {
                    if (gn < N) y[(size_t)(row0 + lr1) * N + gn] = fmaf(4.0f * KINV, acc[mi][ni][2], off1);
                    if (gn + 1 < N) y[(size_t)(row0 + lr1) * N + gn + 1] = fmaf(4.0f * KINV, acc[mi][ni][3], off1);
                }
            }
        }
    }
}

// 64-row grouped MoE tensor-core core.  Warps form a 2x4 grid: each half-warp
// group owns one 32-row half and four column groups cover the full 128-column
// tile.
__global__ void __launch_bounds__(256) inkwell_exl3_moe_grouped_gemm_tc_i8_64_kernel(
        const uint64_t* __restrict__ descs,
        const int* __restrict__ tile_expert, const int* __restrict__ tile_start,
        const int* __restrict__ tile_count, const int* __restrict__ tile_n,
        const int32_t* __restrict__ xq, const float* __restrict__ xscale,
        const float* __restrict__ rowsum, float* __restrict__ y,
        int tk, int tn, int tile_base_index, int tile_mode) {
    constexpr int BM = 64, BN = 128;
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
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int qt = lane & 3;
    const int wid = tid >> 5;
    const int tn0 = blockIdx.x * 8;
    const int w = pf_rbits_words(ka, hk);
    const int r_bits = hk ? 256 * ka + 128 : 256 * ka;
    const int nw = r_bits >> 5;
    const float KINV = __half2float(__ushort_as_half(0x1eee));
    const float KOFF_C = 1024.f * KINV + __half2float(__ushort_as_half(0xc931)) + 512.f * KINV;
    const int N = tn * 16;
    const int kb = tk >> 3;

    __shared__ __align__(16) uint32_t Ws[2][BN][12];
    __shared__ __align__(16) int32_t Xs[2][BM][12];

    const int dtile = wid;
    const int dc = lane >> 1;
    const int dm = lane & 1;
    PfDecodePlan plan[2];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        const int dmz = dm + 2 * z;
        const int i0 = 32 * (dc & 7) + 8 * dmz + 4 * (dc >> 3);
        plan[z] = pf_decode_plan(i0, ka, hk, r_bits, nw);
    }

    const int wm = wid >> 2;
    const int wn = wid & 3;
    for (int rbase = 0; rbase < rows; rbase += BM) {
        const int rcnt = min(BM, rows - rbase);
        uint4 xreg[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        uint32_t ringv[2] = {0u, 0u};
        float acc[2][4][4];
        int iacc[2][4][4];
        pf_tc_i8_zero_acc(acc, iacc);
        auto load_tile = [&](int tk0) {
            const int tn_i = tn0 + dtile;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk_i = tk0 + h;
                ringv[h] = 0u;
                if (tk_i < tk && tn_i < tn && lane < w)
                    ringv[h] = __ldg(trel + ((size_t)tk_i * tn + tn_i) * (size_t)w + lane);
                if (tid < BM) {
                    const int mm = tid;
                    xreg[h] = (tk_i < tk && mm < rcnt)
                        ? *(const uint4*)(xq + (size_t)(row0 + rbase + mm) * (tk * 4) + tk_i * 4)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto store_tile = [&](int buf) {
            const int tn_i = tn0 + dtile;
            if (tid < BM) {
                const int mm = tid;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    Xs[buf][mm][4 * h] = (int32_t)xreg[h].x;
                    Xs[buf][mm][4 * h + 1] = (int32_t)xreg[h].y;
                    Xs[buf][mm][4 * h + 2] = (int32_t)xreg[h].z;
                    Xs[buf][mm][4 * h + 3] = (int32_t)xreg[h].w;
                }
            }
            const bool wvalid = tn_i < tn;
            const int col = dtile * 16 + dc;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    const int dmz = dm + 2 * z;
                    const uint32_t qw = pf_tc_decode4_words_q8_shfl(ringv[h], plan[z]);
                    Ws[buf][col][4 * h + dmz] = wvalid ? qw : 0u;
                }
        };

        load_tile(0);
        store_tile(0);
        __syncthreads();
        for (int tk_i = 0; tk_i < tk; tk_i += 2) {
            const int cur = (tk_i >> 1) & 1;
            const bool have_next = tk_i + 2 < tk;
            if (have_next) load_tile(tk_i + 2);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int mr = wm * 32 + mi * 16 + g;
                const uint32_t a0 = (uint32_t)Xs[cur][mr][qt];
                const uint32_t a1 = (uint32_t)Xs[cur][mr + 8][qt];
                const uint32_t a2 = (uint32_t)Xs[cur][mr][4 + qt];
                const uint32_t a3 = (uint32_t)Xs[cur][mr + 8][4 + qt];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nc = wn * 32 + ni * 8 + g;
                    const uint32_t b0 = Ws[cur][nc][qt];
                    const uint32_t b1 = Ws[cur][nc][4 + qt];
                    pf_mma_m16n8k32_s8(iacc[mi][ni], a0, a1, a2, a3, b0, b1);
                }
            }
            if (((tk_i + 1) & 7) == 7) {
                const int b128 = (tk_i + 1) >> 3;
                float sc0[2], sc1[2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int lr0 = rbase + wm * 32 + mi * 16 + g;
                    const int lr1 = lr0 + 8;
                    sc0[mi] = (lr0 < rows)
                        ? xscale[(size_t)(row0 + lr0) * kb + b128] : 0.f;
                    sc1[mi] = (lr1 < rows)
                        ? xscale[(size_t)(row0 + lr1) * kb + b128] : 0.f;
                }
                pf_tc_i8_flush_acc(acc, iacc, sc0, sc1);
            }
            if (have_next) store_tile(cur ^ 1);
            __syncthreads();
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int lr0 = rbase + wm * 32 + mi * 16 + g;
            const int lr1 = lr0 + 8;
            const float off0 = (lr0 < rows) ? KOFF_C * rowsum[row0 + lr0] : 0.f;
            const float off1 = (lr1 < rows) ? KOFF_C * rowsum[row0 + lr1] : 0.f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int gn = tn0 * 16 + wn * 32 + ni * 8 + 2 * qt;
                if (lr0 < rows) {
                    if (gn < N) y[(size_t)(row0 + lr0) * N + gn] = fmaf(4.0f * KINV, acc[mi][ni][0], off0);
                    if (gn + 1 < N) y[(size_t)(row0 + lr0) * N + gn + 1] = fmaf(4.0f * KINV, acc[mi][ni][1], off0);
                }
                if (lr1 < rows) {
                    if (gn < N) y[(size_t)(row0 + lr1) * N + gn] = fmaf(4.0f * KINV, acc[mi][ni][2], off1);
                    if (gn + 1 < N) y[(size_t)(row0 + lr1) * N + gn + 1] = fmaf(4.0f * KINV, acc[mi][ni][3], off1);
                }
            }
        }
    }
}

static inline void pf_launch_gemm_tc_i8(
        const uint32_t* trel, const int32_t* xq, const float* xscale,
        const float* rowsum, float* t, int M, int tk, int tn, int ka, int hk,
        cudaStream_t st) {
    if (tn > 72 && M > 64) {
        dim3 g((tn + 3) / 4, (M + 127) / 128);
        inkwell_exl3_gemm_tc_i8_wide128_core<<<g, 256, 0, st>>>(
            trel, xq, xscale, rowsum, t, M, tk, tn, ka, hk);
    } else {
        dim3 g((tn + 3) / 4, (M + 63) / 64);
        inkwell_exl3_gemm_tc_i8_wide64_core<<<g, 128, 0, st>>>(
            trel, xq, xscale, rowsum, t, M, tk, tn, ka, hk);
    }
}

static inline void pf_launch_grouped_gemm_tc_i8(
        bool bm64, dim3 g, const void* descs,
        const int* tile_expert, const int* tile_start, const int* tile_count,
        const int* tile_n, const int32_t* xq, const float* xscale,
        const float* rowsum, float* y, int tk, int tn, int tile_base,
        cudaStream_t st) {
    if (bm64) {
        inkwell_exl3_moe_grouped_gemm_tc_i8_32_kernel<<<g, 256, 0, st>>>((const uint64_t*)descs,
            tile_expert, tile_start, tile_count, tile_n, xq, xscale, rowsum, y, tk, tn, tile_base, 1);
        inkwell_exl3_moe_grouped_gemm_tc_i8_64_kernel<<<g, 256, 0, st>>>((const uint64_t*)descs,
            tile_expert, tile_start, tile_count, tile_n, xq, xscale, rowsum, y, tk, tn, tile_base, 2);
    } else {
        inkwell_exl3_moe_grouped_gemm_tc_i8_32_kernel<<<g, 256, 0, st>>>((const uint64_t*)descs,
            tile_expert, tile_start, tile_count, tile_n, xq, xscale, rowsum, y, tk, tn, tile_base, 0);
    }
}
