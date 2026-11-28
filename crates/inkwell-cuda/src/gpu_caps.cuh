#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

static inline int ink_gpu_sm() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0, maj = 0, min = 0;
        if (cudaGetDevice(&dev) == cudaSuccess
            && cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess
            && cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cached = maj * 10 + min;
        } else {
            cached = 0;
        }
    }
    return cached;
}

// Hardware __dp4a (IDP4A) is present on Pascal GP102/104/106/107 (sm_61)
// and Volta+ (sm_70+; sm_75+ also carry INT8 Tensor Cores).
// Maxwell (sm_5x), GP100 (sm_60), and Tegra X2 (sm_62) lack native dp4a.
static inline bool ink_gpu_has_dp4a() {
    const int sm = ink_gpu_sm();
    return sm == 61 || sm >= 70;
}

static inline bool ink_gpu_has_fast_fp16() {
    const int sm = ink_gpu_sm();
    return sm == 60 || sm >= 70;
}

static inline bool ink_gpu_has_int8_tc() {
    static int cached = -1;
    if (cached < 0) {
        const int sm = ink_gpu_sm();
        if (sm >= 80) {
            cached = 1;
        } else if (sm == 75) {
            int dev = 0;
            cudaDeviceProp prop;
            if (cudaGetDevice(&dev) == cudaSuccess
                && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                static const char* const non_tc_turing[] = {
                    "GTX 16", "T400", "T500", "T550", "T600",
                    "T1000", "T1200", "T2000", "MX",
                };
                bool blocked = false;
                for (const char* needle : non_tc_turing) {
                    if (strstr(prop.name, needle) != nullptr) {
                        blocked = true;
                        break;
                    }
                }
                cached = blocked ? 0 : 1;
            } else {
                cached = 0;
            }
        } else {
            cached = 0;
        }
    }
    return cached != 0;
}

enum InkPfMode {
    INK_PF_FP32 = 0,
    INK_PF_FP16 = 1,
    INK_PF_DP4A = 2,
    INK_PF_TC_I8 = 3,
};

static inline InkPfMode ink_pf_mode() {
    const char* tc_env = getenv("INKWELL_PF_TC");
    const char* fp16_env = getenv("INKWELL_PF_FP16");
    const char* q8e = getenv("INKWELL_PF_INT8");

    if (tc_env != nullptr && strcmp(tc_env, "1") == 0) {
        return INK_PF_TC_I8;
    }
    if (fp16_env != nullptr && strcmp(fp16_env, "1") == 0) {
        return INK_PF_FP16;
    }

    const bool allow_tc = !(tc_env != nullptr && tc_env[0] == '0') && ink_gpu_has_int8_tc();
    const bool allow_fp16 = !(fp16_env != nullptr && fp16_env[0] == '0') && ink_gpu_has_fast_fp16();

    if (q8e != nullptr && q8e[0] == '0') {
        return allow_fp16 ? INK_PF_FP16 : INK_PF_FP32;
    }
    if (q8e != nullptr && q8e[0] == '1') {
        if (!ink_gpu_has_dp4a()) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                fprintf(stderr,
                        "inkwell: INKWELL_PF_INT8=%s requested on GPU without hardware dp4a; falling back to %s\n",
                        q8e, allow_fp16 ? "FP16" : "FP32");
            }
            return allow_fp16 ? INK_PF_FP16 : INK_PF_FP32;
        }
        return allow_tc ? INK_PF_TC_I8 : INK_PF_DP4A;
    }

    if (allow_tc) {
        return INK_PF_TC_I8;
    }
    if (ink_gpu_has_dp4a()) {
        return INK_PF_DP4A;
    }
    if (allow_fp16) {
        return INK_PF_FP16;
    }
    return INK_PF_FP32;
}

static inline bool ink_pf_int8_enabled() {
    const InkPfMode mode = ink_pf_mode();
    return mode == INK_PF_DP4A || mode == INK_PF_TC_I8;
}

static inline int ink_kvq_dp4a_mode(bool fmt_supports_dp4a) {
    if (!fmt_supports_dp4a) return 0;
    const char* dp4a_env = getenv("INKWELL_KVQ_DP4A");
    const bool has_dp4a = ink_gpu_has_dp4a();
    if (dp4a_env == nullptr || dp4a_env[0] == '\0') {
        return has_dp4a ? 2 : 0;
    }
    const int req = atoi(dp4a_env);
    if (req <= 0) return 0;
    if (!has_dp4a) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr, "inkwell: INKWELL_KVQ_DP4A=%s requested on GPU without hardware dp4a; falling back to FP32\n", dp4a_env);
        }
        return 0;
    }
    return req > 4 ? 4 : req;
}

#ifdef __CUDACC__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
static __device__ __forceinline__ int __dp4a(int srcA, int srcB, int c) {
    const uint32_t a = (uint32_t)srcA, b = (uint32_t)srcB;
    uint32_t r = (uint32_t)c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int av = (int)(int8_t)((a >> (8 * i)) & 0xFFu);
        const int bv = (int)(int8_t)((b >> (8 * i)) & 0xFFu);
        r += (uint32_t)(av * bv);
    }
    return (int)r;
}

static __device__ __forceinline__ unsigned int __dp4a(unsigned int srcA, unsigned int srcB, unsigned int c) {
    unsigned int r = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r += ((srcA >> (8 * i)) & 0xFFu) * ((srcB >> (8 * i)) & 0xFFu);
    }
    return r;
}
#endif

__device__ __forceinline__ uint32_t ink_bytesum_u32(uint32_t p, uint32_t add = 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(p, 0x01010101u, add);
#else
    const uint32_t s = (p & 0x00FF00FFu) + ((p >> 8) & 0x00FF00FFu);
    return ((s + (s >> 16)) & 0xFFFFu) + add;
#endif
}
#endif
