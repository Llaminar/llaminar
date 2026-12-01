/**
 * @file ROCmRetainedPrefillGDN.hip
 * @brief Persistent cooperative per-layer ROCm Pre-Attention Full GDN Prefill megakernel.
 *
 * Collapses the entire participant-local GDN prefill pre-attention chain
 * (optional previous HC residual write + BranchRMSNorm + SingleQ8 + injection,
 * HC down + /4-SiLU + 2-term Q8, HC up + ResidualRead + SingleQ8, fused GDN
 * QKV/Z/alpha/beta projections, ShortConv1d + SiLU + compact Q/K L2-norm,
 * GDN recurrence [chunkwise WY for live_rows >= 192, exact serial recurrence for
 * live_rows < 192] + GatedRMSNorm + SingleQ8, and ssm_out projection) into ONE
 * resident cooperative kernel launch per GDN layer.
 *
 * Provides two spill-free compiled entry points:
 *   1. rocmRetainedPrefillGDNKernel<false>: Q8_0 fast path (<=84 VGPRs, <=21.8 KB LDS,
 *      3 CTAs/CU = 180 CTAs on MI50, 25+ TOPS ping-pong 64x64 GEMM, 0B spills).
 *   2. rocmRetainedPrefillGDNKernel<true>: Complete all-18-codebook general path
 *      supporting every NativeQuantised codebook + FP16/BF16/FP32 alpha/beta and
 *      injection across arbitrary TP topologies, 0B spills on gfx906 & gfx1100.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDN.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::retained_prefill_gdn
{
namespace
{
    constexpr int kThreads = 256;
    constexpr int kWyChunk = 64;
    constexpr int kWyGMetaStride = 132;
    constexpr int kSerialThreshold = 192;
    constexpr unsigned kMaxBarrierPhases = 16u;
    constexpr std::size_t kBarrierWordsPerPhase = 4u;
    constexpr std::size_t kBarrierBytes = 512u;

    constexpr std::size_t align64(std::size_t n) noexcept
    {
        return (n + 63u) & ~std::size_t(63u);
    }

    /** @brief Compute dynamic Split-K factor for HC_Down based on live row count. */
    __host__ __device__ __forceinline__ int selectHCDownSplitK(int live_rows, int k_blocks) noexcept
    {
        (void)live_rows;
        int sk = 6;
        if (sk > k_blocks) sk = (k_blocks > 0) ? k_blocks : 1;
        return sk;
    }

    /** @brief Compute dynamic Split-K factor for ssm_out based on live row count. */
    __host__ __device__ __forceinline__ int selectOutProjSplitK(int live_rows, int k_blocks) noexcept
    {
        (void)live_rows;
        (void)k_blocks;
        return 1;
    }

    /** @brief Number of M tiles for compile-time Q8 GEMM specialization (32x32_K4 for ShortChunk, 64x64 otherwise). */
    template <bool ShortChunk>
    __host__ __device__ __forceinline__ int q8MTiles(int live_rows) noexcept
    {
        if constexpr (ShortChunk)
            return (live_rows + 31) >> 5;
        else
            return (live_rows + 63) >> 6;
    }

    /** @brief Number of N tiles for compile-time Q8 GEMM specialization (32 for ShortChunk, 64 otherwise). */
    template <bool ShortChunk>
    __host__ __device__ __forceinline__ int q8NTiles(int n_cols) noexcept
    {
        if constexpr (ShortChunk)
            return (n_cols + 31) >> 5;
        else
            return (n_cols + 63) >> 6;
    }

    enum ScratchOffIdx : int
    {
        kOffMixedQ8 = 0,
        kOffMixedScales = 1,
        kOffInjPartials = 2,
        kOffNormQ8 = 3,
        kOffNormScales = 4,
        kOffDownPartials = 5,
        kOffDownP = 6,
        kOffDownR = 7,
        kOffDownPs = 8,
        kOffDownRs = 9,
        kOffQNorm = 10,
        kOffKNorm = 11,
        kOffGdnOutQ8 = 12,
        kOffGdnOutScales = 13,
        kOffOutPartials = 14,
        kOffWyW = 15,
        kOffWyU = 16,
        kOffWyQkt = 17,
        kOffWySh = 18,
        kOffWyG = 19,
    };

    /** @brief Overlaid scratch buffer layout inside one serial-graph-family workspace bank. */
    struct ScratchLayout
    {
        std::size_t barrier_off = 0;
        std::size_t mixed_q8_off = 0;
        std::size_t mixed_scales_off = 0;
        // Overlay A (Phases 1-3: HC prefix)
        std::size_t inj_partials_off = 0;
        std::size_t norm_q8_off = 0;
        std::size_t norm_scales_off = 0;
        std::size_t down_partials_off = 0;
        std::size_t down_p_off = 0;
        std::size_t down_r_off = 0;
        std::size_t down_ps_off = 0;
        std::size_t down_rs_off = 0;
        std::size_t overlay_a_end = 0;
        // Overlay B (Phases 5-7: GDN conv/rec/out)
        std::size_t q_norm_off = 0;
        std::size_t k_norm_off = 0;
        std::size_t gdn_out_q8_off = 0;
        std::size_t gdn_out_scales_off = 0;
        std::size_t out_partials_off = 0;
        std::size_t wy_w_off = 0;
        std::size_t wy_u_off = 0;
        std::size_t wy_qkt_off = 0;
        std::size_t wy_sh_off = 0;
        std::size_t wy_g_off = 0;
        std::size_t overlay_b_end = 0;
        std::size_t total_bytes = 0;
    };

    __host__ __device__ __forceinline__ ScratchLayout computeScratchLayout(
        int row_cap, int hidden, int low_rank, int n_k_heads, int n_v_heads) noexcept
    {
        ScratchLayout L{};
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t H = static_cast<std::size_t>(hidden > 0 ? hidden : 1);
        const std::size_t R = static_cast<std::size_t>(low_rank > 0 ? low_rank : 1);
        const std::size_t nk = static_cast<std::size_t>(n_k_heads > 0 ? n_k_heads : 1);
        const std::size_t nv = static_cast<std::size_t>(n_v_heads > 0 ? n_v_heads : 1);
        const std::size_t nc = (M + static_cast<std::size_t>(kWyChunk) - 1u) / static_cast<std::size_t>(kWyChunk);
        const std::size_t ch_total = nc * nv;

        std::size_t off = 0u;
        L.barrier_off = off; off += kBarrierBytes;
        L.mixed_q8_off = off; off += align64(M * H);
        L.mixed_scales_off = off; off += align64(M * (H / 32u) * sizeof(float));
        const std::size_t overlay_base = off;

        // Overlay A: HC prefix (inj_partials holds 16 floats/row + 4 inv_rms floats/row = 20 floats/row)
        std::size_t a = overlay_base;
        L.inj_partials_off = a; a += align64(M * 20u * sizeof(float));
        L.norm_q8_off = a; a += align64(M * 4u * H);
        L.norm_scales_off = a; a += align64(M * ((4u * H) / 32u) * sizeof(float));
        const std::size_t max_sk_rows = (9u * M > 16u * (M < 128u ? M : 128u))
            ? (9u * M) : (16u * (M < 128u ? M : 128u));
        L.down_partials_off = a; a += align64(max_sk_rows * R * sizeof(float));
        L.down_p_off = a; a += align64(M * R);
        L.down_r_off = a; a += align64(M * R);
        L.down_ps_off = a; a += align64(M * (R / 32u) * sizeof(float));
        L.down_rs_off = a; a += align64(M * (R / 32u) * sizeof(float));
        L.overlay_a_end = a;

        // Overlay B: GDN Conv + Recurrence + OutProj
        std::size_t b = overlay_base;
        L.q_norm_off = b; b += align64(M * nk * 128u * sizeof(float));
        L.k_norm_off = b; b += align64(M * nk * 128u * sizeof(float));
        L.gdn_out_q8_off = b; b += align64(M * nv * 128u);
        L.gdn_out_scales_off = b; b += align64(M * nv * 4u * sizeof(float));
        L.out_partials_off = b; b += align64(2u * (M < 128u ? M : 128u) * H * sizeof(float));
        L.wy_w_off = b; b += align64(ch_total * 64u * 128u * sizeof(float));
        L.wy_u_off = b; b += align64(ch_total * 64u * 128u * sizeof(float));
        L.wy_qkt_off = b; b += align64(ch_total * 64u * 64u * sizeof(float));
        L.wy_sh_off = b; b += align64(ch_total * 128u * 128u * sizeof(float));
        L.wy_g_off = b; b += align64(ch_total * static_cast<std::size_t>(kWyGMetaStride) * sizeof(float));
        L.overlay_b_end = b;

        L.total_bytes = align64(a > b ? a : b);
        return L;
    }

    /** @brief Stateless compile-time phase grid barrier (zero live SGPRs/VGPRs across phases!). */
    template <unsigned Phase>
    __device__ __forceinline__ void prefillGridSync(void *scratch_base)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(Phase < kMaxBarrierPhases);
        static constexpr unsigned kStride = 65536u;
        static constexpr unsigned kMask = kStride - 1u;
        auto *counter = reinterpret_cast<std::uint32_t *>(scratch_base) + kBarrierWordsPerPhase * Phase;
        const unsigned members = __builtin_amdgcn_readfirstlane(gridDim.x);
        const unsigned bid0 = __builtin_amdgcn_readfirstlane(blockIdx.x);
#if defined(__GFX9__)
        __asm__ volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __asm__ volatile("s_barrier" ::: "memory");
        if (threadIdx.x < 64u)
        {
            unsigned old = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            __asm__ volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                             : "+s"(old) : "s"(counter) : "memory");
            const unsigned before = old & ~kMask;
            while (true)
            {
                unsigned cur = 0u;
                __asm__ volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                                 : "=s"(cur) : "s"(counter) : "memory");
                if ((cur & ~kMask) != before)
                    break;
                __builtin_amdgcn_s_sleep(1);
            }
            __asm__ volatile("buffer_wbinvl1_vol" ::: "memory");
        }
        __asm__ volatile("s_barrier" ::: "memory");
#else
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0u)
        {
            const unsigned inc = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            const unsigned old = atomicAdd(counter, inc);
            const unsigned before = old & ~kMask;
            while ((__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & ~kMask) == before)
            {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        __threadfence();
#endif
#else
        (void)scratch_base;
#endif
    }

    /** @brief Phase-exclusive static LDS union strictly <= 21,760 B (3 CTAs/CU on MI50). */
    union alignas(16) PrefillGDNShared
    {
        struct
        {
            union {
                struct {
                    float sums0[kThreads];         // 1,024 B (parallel Wave0+Wave1 0-ULP reduction!)
                    float sums1[kThreads];         // 1,024 B
                    float inj[8][8];               //   256 B (disjoint from sums -> zero union barrier!)
                };
                struct {
                    float sums2w[2][2][128];       // 2,048 B (double-buffered 2-wave-per-row 0-ULP reduction!)
                    float inj2w[2][2][4][8];       //   512 B (double-buffered 0-ULP 8-subgroup inj reduction!)
                };
            };
        } norm; // 2,304 B (<< 21,504 B; both rows stay in VGPRs -> ZERO sV LDS traffic!)
        struct
        {
            struct {
                alignas(16) int4 b0[8][17];
                alignas(16) int4 pad[4]; // +16 dwords -> zero bank conflicts for bp = t & 1 coalesced A staging!
                alignas(16) int4 b1[8][17];
            } sA[2];
            alignas(16) int4 sB[2][16][17];
            alignas(16) float4 sAs[2][2][20];
            alignas(16) float4 sBs[2][2][16];
        } q8; // 19,840 B (native alignas(16) int4/float4 -> ds_read_b128, zero bank conflicts!)
        struct
        {
            alignas(16) int4 sA[2][4][8][9];   // 9,216 B
            alignas(16) int4 sB[2][4][8][9];   // 9,216 B
            alignas(16) float sAs[2][4][32];   // 1,024 B
            alignas(16) float sBs[2][4][32];   // 1,024 B
        } q8_32; // 20,480 B (32x32 K-parallel BPT=4 tile for M<=128; epilogue overlays sRed[3][32][32] = 12,288 B!)
        struct
        {
            alignas(16) int4 sPR[2][8][16];    // 4,096 B: {p[2r], p[2r+1], r[2r], r[2r+1]}, 0 bank conflicts!
            alignas(16) int4 sW[2][2][8][16];  // 8,192 B: 2 branches simultaneously, 0 bank conflicts!
            alignas(16) float4 sPRS[2][16];    //   512 B
            alignas(8)  uint2 sWS[2][2][16];   //   512 B: 4 packed FP16 weight scales per uint2
            alignas(16) float4 sMix[2][256];   // 8,192 B: holds partial br0+br1 sum across bp_br=0 -> bp_br=2 (saves 8 VGPRs!)
        } hc_up; // 21,504 B == 42 * 512 B (exact 3 CTAs/CU on gfx906, 0B spills!)
        struct
        {
            alignas(16) int4 sPR[2][8][16];      // 4,096 B
            alignas(8)  int2 sW[2][4][8][16];    // 8,192 B: all 4 branches simultaneously (32 cols)
            alignas(16) float4 sPRS[2][16];      //   512 B
            alignas(4)  uint32_t sWS[2][4][16];  //   512 B: 2 packed FP16 scales per uint32
        } hc_up4; // 13,312 B (ShortChunk 32x32 4-branch: zero sMix, 2x tiles, 10 barriers!)
        struct
        {
            float sL[64][65];
            float sKt[8][64];
            float sQt[8][64];
            float sG[64];
            float sBeta[64];
            float sExpG[64];
        } wy_prep; // 21,504 B = 42 * 512 B (exact 3 CTAs/CU on gfx906!)
        struct
        {
            alignas(16) float sQ[2][16][36]; // 4,608 B (32x32 FP32 BK=16 joint 1-wave KKT+QKT Gram tile)
            alignas(16) float sK[2][16][36]; // 4,608 B
            alignas(16) float sB[2][16][36]; // 4,608 B -> 13,824 B <= 21,504 B!
        } wy_gram32;
        union
        {
            struct
            {
                alignas(16) float4 sS[128][4];      //  8,192 B
                alignas(16) float4 sW[2][16][17];   //  8,704 B -> 16,896 B <= 21,504 B!
            } a;
            struct
            {
                alignas(16) float4 sU[64][4];       //  4,096 B
                alignas(16) float4 sK[2][16][32];   // 16,384 B -> 20,480 B <= 21,504 B!
            } b;
        } wy_state; // 20,480 B (topology-general 0-ULP bit-exact BV=16 double-buffered Phase A + BJ=16 Phase B!)
        struct
        {
            alignas(16) float4 sA[2][16][17];
            alignas(16) float4 sB[2][16][17];
            float sSc[64];
        } wy_out; // 17,664 B (native alignas(16) float4 -> ds_read_b128!)
        struct
        {
#if defined(__GFX9__)
            alignas(16) float4 q_tile[2][8][32]; // 8,192 B
            alignas(16) float4 k_tile[2][8][32]; // 8,192 B
            float v_tile[2][8][16];              // 1,024 B
#else
            alignas(16) float4 q_tile[16][32];
            alignas(16) float4 k_tile[16][32];
            float v_tile[16][16];
#endif
            float g_dec[kSerialThreshold];
            float g_bet[kSerialThreshold];
        } serial; // 18,944 B (double-buffered 16-lane pure-DPP tiles on GFX9!)
        struct
        {
            int32_t sA[16][68];
            float sAs[2][64];
            float sAsum[2][64];
            int32_t sB[16][68];
            float sBs0[2][64];
            float sBs1[2][64];
        } gen; // 10,752 B
    };
    static_assert(sizeof(PrefillGDNShared) <= 21504u, "PrefillGDNShared must fit 42*512B = 21,504B (3 CTAs/CU on gfx906)");

    /** @brief Prevent cross-phase CSE of cheap threadIdx.x bit-extractions across grid barriers. */
    __device__ __forceinline__ int freshTid()
    {
        int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__("" : "+v"(t));
#endif
        return t;
    }

    // =========================================================================
    // Helper: Portable 32-lane max/sum reductions (wave64 on gfx906 & wave32 on gfx1100)
    // =========================================================================
    __device__ __forceinline__ float shflXor32(float v, int delta)
    {
        return __shfl_xor(v, delta, 32);
    }

    __device__ __forceinline__ float reduceSum256(float v, float *sbuf)
    {
        v += shflXor32(v, 16);
        v += shflXor32(v, 8);
        v += shflXor32(v, 4);
        v += shflXor32(v, 2);
        v += shflXor32(v, 1);
        const int sg = static_cast<int>(threadIdx.x) >> 5;
        if ((threadIdx.x & 31u) == 0u) sbuf[sg] = v;
        __syncthreads();
        float total = 0.0f;
        if (threadIdx.x < 8u)
        {
            float x = sbuf[threadIdx.x];
            x += __shfl_xor(x, 4, 8);
            x += __shfl_xor(x, 2, 8);
            x += __shfl_xor(x, 1, 8);
            sbuf[0] = x;
        }
        __syncthreads();
        total = sbuf[0];
        return total;
    }

    template <int XorMask>
    __device__ __forceinline__ float fastXorF32(float v)
    {
#if defined(__GFX9__)
        return __uint_as_float(__hip_ds_swizzle_N<(XorMask << 10) | 0x1F>(__float_as_uint(v)));
#else
        return __shfl_xor(v, XorMask, 32);
#endif
    }

    /** @brief Exhaustively 0-ULP (0 / 2^32 diffs) HC read branch update skipping v_div_scale on the hot path. */
    __device__ __forceinline__ float appendReadBranch0ULP(float sum, float logit, float normalized)
    {
        const float d = 1.0f + expf(-logit);
        float gate;
        if (__builtin_expect(d < 4.2535295865117308e37f, 1))
        {
            float r = __builtin_amdgcn_rcpf(d);
            r = fmaf(fmaf(-d, r, 1.0f), r, r);
            gate = fmaf(fmaf(-d, r, 1.0f), r, r);
        }
        else
        {
            gate = 1.0f / d;
        }
        return fmaf(gate, normalized, sum);
    }

    __device__ __forceinline__ float fastCanonicalQ8Scale(float amax)
    {
        return device_q8_activation_contract::publishPositiveFiniteHalfScale(
            device_q8_activation_contract::boundedScale(amax));
    }

    /** @brief 3-insn 0.5-ULP Newton-Raphson reciprocal for positive normal FP16-range scales [6.1e-5, 65504]. */
    __device__ __forceinline__ float exactNormalRcp(float scale)
    {
#if defined(__GFX9__)
        const float r = __builtin_amdgcn_rcpf(scale);
        return fmaf(fmaf(-scale, r, 1.0f), r, r);
#else
        return 1.0f / scale;
#endif
    }

    __device__ __forceinline__ void quantizeFloat4Group8(
        float4 v, std::uint32_t *dst_q8_u32, float *dst_sc, std::size_t vec4_off, std::size_t blk_off)
    {
        float maximum = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        maximum = fmaxf(maximum, fastXorF32<4>(maximum));
        maximum = fmaxf(maximum, fastXorF32<2>(maximum));
        maximum = fmaxf(maximum, fastXorF32<1>(maximum));
        const float scale = fastCanonicalQ8Scale(maximum);
        const float inv_s = exactNormalRcp(scale);
        if ((freshTid() & 7) == 0)
            dst_sc[blk_off] = scale;
        const std::uint32_t q0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.x, inv_s)));
        const std::uint32_t q1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.y, inv_s)));
        const std::uint32_t q2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.z, inv_s)));
        const std::uint32_t q3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.w, inv_s)));
        dst_q8_u32[vec4_off] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    /** @brief Bit-exact 16-lane x 2-float Q8_0 quantization (32 floats/block) for ShortChunk 32x32 P3_Up. */
    __device__ __forceinline__ void quantizeFloat2Group16(
        float2 v, std::uint16_t *dst_q8_u16, float *dst_sc, std::size_t vec2_off, std::size_t blk_off)
    {
        float maximum = fmaxf(fabsf(v.x), fabsf(v.y));
        maximum = fmaxf(maximum, fastXorF32<8>(maximum));
        maximum = fmaxf(maximum, fastXorF32<4>(maximum));
        maximum = fmaxf(maximum, fastXorF32<2>(maximum));
        maximum = fmaxf(maximum, fastXorF32<1>(maximum));
        const float scale = fastCanonicalQ8Scale(maximum);
        const float inv_s = exactNormalRcp(scale);
        if ((threadIdx.x & 15u) == 0u)
            dst_sc[blk_off] = scale;
        const std::uint16_t q0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.x, inv_s)));
        const std::uint16_t q1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.y, inv_s)));
        dst_q8_u16[vec2_off] = static_cast<std::uint16_t>(q0 | (q1 << 8));
    }

    __device__ __forceinline__ void quantizeSubgroup32(
        float val, int8_t *dst_q8, float *dst_sc, std::size_t elem_off, std::size_t blk_off)
    {
        float amax = fabsf(val);
        amax = fmaxf(amax, fastXorF32<16>(amax));
        amax = fmaxf(amax, fastXorF32<8>(amax));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float sc = fastCanonicalQ8Scale(amax);
        const float inv = exactNormalRcp(sc);
        dst_q8[elem_off] = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv));
        if ((threadIdx.x & 31u) == 0u)
            dst_sc[blk_off] = sc;
    }

    // =========================================================================
    // Helper: All-18-Codebook Single-Block Contribution (for GeneralCodebooks=true)
    // =========================================================================
    template <int CB>
    __device__ __forceinline__ float decodeBlockContribution(
        rocm_q8_residual::NativeDecoder &decoder,
        const DeviceNativeQuantisedMatrixDesc &desc,
        std::size_t linear,
        const int32_t a[8],
        float a_scale)
    {
        using Traits = rocm_q8_residual::NativeDecoder::CodebookTraits<CB>;
        constexpr unsigned bytes = static_cast<unsigned>(Traits::payload_bytes);
        const std::uint8_t *pay_src = desc.payload + linear * bytes;
        std::uint8_t pay_buf[32];
        #pragma unroll
        for (unsigned i = 0u; i < bytes; ++i)
            pay_buf[i] = pay_src[i];
        std::int32_t w[8];
        decoder.template decode_groups<CB>(pay_buf, w);
        const std::uint16_t primary = static_cast<const std::uint16_t *>(desc.scales)[linear];
        const std::uint16_t secondary = Traits::requires_secondary_metadata
            ? static_cast<const std::uint16_t *>(desc.mins)[linear] : 0u;
        const std::uint32_t emin = Traits::is_dual_scale_asym
            ? static_cast<const std::uint32_t *>(desc.emins)[linear] : 0u;
        constexpr std::int32_t ones = 0x01010101;
        if constexpr (Traits::is_dual_scale)
        {
            std::int32_t dot_lo = 0, dot_hi = 0, sum_lo = 0, sum_hi = 0;
            #pragma unroll
            for (unsigned g = 0u; g < 4u; ++g)
            {
                dot_lo = rocm_integer_contract::signedDot4(a[g], w[g], dot_lo);
                dot_hi = rocm_integer_contract::signedDot4(a[g + 4u], w[g + 4u], dot_hi);
                sum_lo = rocm_integer_contract::signedDot4(a[g], ones, sum_lo);
                sum_hi = rocm_integer_contract::signedDot4(a[g + 4u], ones, sum_hi);
            }
            std::uint16_t iq1m_qh = 0u;
            std::int32_t sg0 = 0, sg1 = 0, sg2 = 0, sg3 = 0;
            if constexpr (Traits::is_iq1_m)
            {
                iq1m_qh = static_cast<std::uint16_t>(pay_buf[4]) | (static_cast<std::uint16_t>(pay_buf[5]) << 8u);
                sg0 = rocm_integer_contract::signedDot4(a[1], ones, rocm_integer_contract::signedDot4(a[0], ones, 0));
                sg1 = rocm_integer_contract::signedDot4(a[3], ones, rocm_integer_contract::signedDot4(a[2], ones, 0));
                sg2 = rocm_integer_contract::signedDot4(a[5], ones, rocm_integer_contract::signedDot4(a[4], ones, 0));
                sg3 = rocm_integer_contract::signedDot4(a[7], ones, rocm_integer_contract::signedDot4(a[6], ones, 0));
            }
            return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CB>(
                dot_lo, dot_hi, a_scale, primary, secondary, emin,
                sum_lo + sum_hi, sum_lo, sum_hi, iq1m_qh, sg0, sg1, sg2, sg3);
        }
        else
        {
            std::int32_t dot = 0, sum_a = 0;
            #pragma unroll
            for (unsigned g = 0u; g < 8u; ++g)
            {
                dot = rocm_integer_contract::signedDot4(a[g], w[g], dot);
                if constexpr (Traits::is_asymmetric)
                    sum_a = rocm_integer_contract::signedDot4(a[g], ones, sum_a);
            }
            return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CB>(
                dot, 0, a_scale, primary, secondary, 0u, sum_a, 0, 0, 0u, 0, 0, 0, 0);
        }
    }

    __device__ __forceinline__ float dispatchAllCodebooksBlock(
        rocm_q8_residual::NativeDecoder &decoder,
        const DeviceNativeQuantisedMatrixDesc &desc,
        std::size_t linear,
        const int32_t a[8],
        float a_scale)
    {
        switch (desc.codebook_id)
        {
        case 0:  return decodeBlockContribution<0>(decoder, desc, linear, a, a_scale);
        case 4:  return decodeBlockContribution<4>(decoder, desc, linear, a, a_scale);
        case 5:  return decodeBlockContribution<5>(decoder, desc, linear, a, a_scale);
        case 6:  return decodeBlockContribution<6>(decoder, desc, linear, a, a_scale);
        case 7:  return decodeBlockContribution<7>(decoder, desc, linear, a, a_scale);
        case 8:  return decodeBlockContribution<8>(decoder, desc, linear, a, a_scale);
        case 9:  return decodeBlockContribution<9>(decoder, desc, linear, a, a_scale);
        case 10: return decodeBlockContribution<10>(decoder, desc, linear, a, a_scale);
        case 11: return decodeBlockContribution<11>(decoder, desc, linear, a, a_scale);
        case 12: return decodeBlockContribution<12>(decoder, desc, linear, a, a_scale);
        case 13: return decodeBlockContribution<13>(decoder, desc, linear, a, a_scale);
        case 14: return decodeBlockContribution<14>(decoder, desc, linear, a, a_scale);
        case 15: return decodeBlockContribution<15>(decoder, desc, linear, a, a_scale);
        case 16: return decodeBlockContribution<16>(decoder, desc, linear, a, a_scale);
        case 17: return decodeBlockContribution<17>(decoder, desc, linear, a, a_scale);
        case 19: return decodeBlockContribution<19>(decoder, desc, linear, a, a_scale);
        case 23: return decodeBlockContribution<23>(decoder, desc, linear, a, a_scale);
        case 24: return decodeBlockContribution<24>(decoder, desc, linear, a, a_scale);
        default: __builtin_trap();
        }
    }

    /** @brief Promote a wave-uniform 64-bit device pointer into SGPRs via split 32-bit readfirstlane. */
    template <typename T>
    __device__ __forceinline__ const T *readfirstlanePtr(const T *p) noexcept
    {
        const std::uint64_t raw = reinterpret_cast<std::uintptr_t>(p);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw >> 32)));
        return reinterpret_cast<const T *>((static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo));
    }

    /** @brief Explicit addrspace(1) + 32-bit byte-offset loads enabling GFX9/GFX11 saddr addressing. */
    __device__ __forceinline__ uint4 loadSAddrU4(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x4 v = *reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(p + off);
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return *reinterpret_cast<const uint4 *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    __device__ __forceinline__ std::uint32_t loadSAddrU32(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(p + off);
#else
        return *reinterpret_cast<const std::uint32_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    __device__ __forceinline__ std::uint16_t loadSAddrU16(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(p + off);
#else
        return *reinterpret_cast<const std::uint16_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    // =========================================================================
    // Persistent Q8_0 64x64 Ping-Pong GEMM Phase (82 VGPRs, 0B spills, 25+ TOPS)
    // =========================================================================
    __device__ __forceinline__ void phaseQ8Gemm64x64(
        PrefillGDNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride)
    {
        constexpr int BM = 64, BN = 64, BPT = 2;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += static_cast<int>(gridDim.x))
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(local % SK);
            const int mn = __builtin_amdgcn_readfirstlane(local / SK);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0, v1;
            uint32_t sc;
            const auto *ab_s = readfirstlanePtr(A);
            const auto *as_s = readfirstlanePtr(As);
            const auto *wb_s = readfirstlanePtr(W.payload);
            const auto *ws_s = readfirstlanePtr(W.scales);
            const std::uint32_t uBpr_q8 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(bpr));
            const std::uint32_t uN_q8 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));

            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1 < b1);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    const int gb = blkBase + bp_st;
                    const int gm = m0 + idx64;
                    if (kFull && mFull)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr_q8 + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else if (gb < b1 && gm < M)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr_q8 + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blkBase + bp_st;
                    const int gn = n0 + idx64;
                    if (kFull && nFull)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN_q8 + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(wb_s, off);
                        v1 = loadSAddrU4(wb_s, off + 16u);
                        sc = loadSAddrU16(ws_s, lin * 2u);
                    }
                    else if (gb < b1 && gn < N)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN_q8 + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(wb_s, off);
                        v1 = loadSAddrU4(wb_s, off + 16u);
                        sc = loadSAddrU16(ws_s, lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][80]>(smem.q8.sAs);
                auto *sBsF = reinterpret_cast<float (*)[2][64]>(smem.q8.sBs);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[68]>(bp_st ? smem.q8.sA[buf].b1 : smem.q8.sA[buf].b0);
                    sA32[0][idx64] = static_cast<int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<int32_t>(v1.w);
                    sAsF[buf][bp_st][idx64] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg_st = bp_st * 8;
                    sB32[buf][kg_st + 0][idx64] = static_cast<int32_t>(v0.x);
                    sB32[buf][kg_st + 1][idx64] = static_cast<int32_t>(v0.y);
                    sB32[buf][kg_st + 2][idx64] = static_cast<int32_t>(v0.z);
                    sB32[buf][kg_st + 3][idx64] = static_cast<int32_t>(v0.w);
                    sB32[buf][kg_st + 4][idx64] = static_cast<int32_t>(v1.x);
                    sB32[buf][kg_st + 5][idx64] = static_cast<int32_t>(v1.y);
                    sB32[buf][kg_st + 6][idx64] = static_cast<int32_t>(v1.z);
                    sB32[buf][kg_st + 7][idx64] = static_cast<int32_t>(v1.w);
                    sBsF[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float acc[4][4]{};
            issue(b0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int blk = b0; blk < b1; blk += BPT)
            {
                const bool hasNext = (blk + BPT < b1);
                if (hasNext) issue(blk + BPT);
                const int tc = freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (blk + s >= b1) return;
                    int32_t d[4][4];
                    const int4 (*sAsel)[17] = (s == 0) ? smem.q8.sA[cur].b0 : smem.q8.sA[cur].b1;
                    int4 av_cur = sAsel[0][mr4];
                    int4 bv_cur = smem.q8.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs4{};
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (g < 7)
                        {
                            av_nxt = sAsel[g + 1][mr4];
                            bv_nxt = smem.q8.sB[cur][s * 8 + g + 1][nc4];
                        }
                        else
                        {
                            // Overlap scale LDS fetch with the final 16 v_dot4 instructions.
                            as4 = smem.q8.sAs[cur][s][mr4];
                            bs4 = smem.q8.sBs[cur][s][nc4];
                        }
                        const int32_t a4[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t b4[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (g == 0)
                                    ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                    : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }
            const int te = freshTid();
            const int mr_out = (te & 15) * 4;
            const int nc_out = (te >> 4) * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr_out + i;
                if (mFull || gm < M)
                {
                    const int gn = n0 + nc_out;
                    float *row_dst = C + (static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N;
                    if (nFull || gn + 3 < N)
                        *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                    else
                    {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (gn + j < N) row_dst[gn + j] = acc[i][j];
                    }
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Persistent 32x32 K-parallel (BPT=4) Q8_0 GEMM for short chunks (M <= 128).
     *
     * Four quarter-CTAs (64 threads each) accumulate 4 consecutive K-blocks in parallel
     * with full 4x4 outer-product microtiles (16 v_dot4 per ds_read_b128 pair) and 100%
     * 256-thread load utilization (128 A + 128 B). Eliminates wave-tail stalls on short
     * chunks while preserving deterministic fixed reduction order `(acc + r1) + (r2 + r3)`.
     */
    __device__ __forceinline__ void phaseQ8Gemm32x32K4(
        PrefillGDNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride)
    {
        constexpr int BM = 32, BN = 32, BPT = 4;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += static_cast<int>(gridDim.x))
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(local % SK);
            const int mn = __builtin_amdgcn_readfirstlane(local / SK);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0{}, v1{};
            uint32_t sc = 0u;

            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 3 < b1);
                if (t < 128)
                {
                    const int bp = t & 3;
                    const int idx32 = t >> 2;
                    const int gb = blkBase + bp;
                    const int gm = m0 + idx32;
                    if ((kFull || gb < b1) && (mFull || gm < M))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        const auto *ab = readfirstlanePtr(A);
                        v0 = loadSAddrU4(ab, off);
                        v1 = loadSAddrU4(ab, off + 16u);
                        sc = loadSAddrU32(readfirstlanePtr(As), lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 5;
                    const int idx32 = lw & 31;
                    const int gb = blkBase + bp;
                    const int gn = n0 + idx32;
                    if ((kFull || gb < b1) && (nFull || gn < N))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(N) + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        const auto *wb = readfirstlanePtr(W.payload);
                        v0 = loadSAddrU4(wb, off);
                        v1 = loadSAddrU4(wb, off + 16u);
                        sc = loadSAddrU16(readfirstlanePtr(W.scales), lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 128)
                {
                    const int bp = t & 3;
                    const int idx32 = t >> 2;
                    auto *sA32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sA[buf][bp]);
                    sA32[0][idx32] = static_cast<int32_t>(v0.x);
                    sA32[1][idx32] = static_cast<int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<int32_t>(v0.z);
                    sA32[3][idx32] = static_cast<int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<int32_t>(v1.x);
                    sA32[5][idx32] = static_cast<int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<int32_t>(v1.z);
                    sA32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sAs[buf][bp][idx32] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 5;
                    const int idx32 = lw & 31;
                    auto *sB32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sB[buf][bp]);
                    sB32[0][idx32] = static_cast<int32_t>(v0.x);
                    sB32[1][idx32] = static_cast<int32_t>(v0.y);
                    sB32[2][idx32] = static_cast<int32_t>(v0.z);
                    sB32[3][idx32] = static_cast<int32_t>(v0.w);
                    sB32[4][idx32] = static_cast<int32_t>(v1.x);
                    sB32[5][idx32] = static_cast<int32_t>(v1.y);
                    sB32[6][idx32] = static_cast<int32_t>(v1.z);
                    sB32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sBs[buf][bp][idx32] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float acc[4][4]{};
            issue(b0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int blk = b0; blk < b1; blk += BPT)
            {
                const bool hasNext = (blk + BPT < b1);
                if (hasNext) issue(blk + BPT);
                const int tc = freshTid();
                const int ks = tc >> 6;
                const int mr4 = tc & 7;
                const int nc4 = (tc >> 3) & 7;
                if (blk + ks < b1)
                {
                    int32_t d[4][4];
                    int4 av_cur = smem.q8_32.sA[cur][ks][0][mr4];
                    int4 bv_cur = smem.q8_32.sB[cur][ks][0][nc4];
                    #pragma unroll
                    for (int kg = 0; kg < 8; ++kg)
                    {
                        int4 av_nxt, bv_nxt;
                        if (kg < 7)
                        {
                            av_nxt = smem.q8_32.sA[cur][ks][kg + 1][mr4];
                            bv_nxt = smem.q8_32.sB[cur][ks][kg + 1][nc4];
                        }
                        else
                        {
                            av_nxt = reinterpret_cast<const int4 *>(smem.q8_32.sAs[cur][ks])[mr4];
                            bv_nxt = reinterpret_cast<const int4 *>(smem.q8_32.sBs[cur][ks])[nc4];
                        }
                        const int32_t ax[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t bx[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (kg == 0)
                                    ? rocm_integer_contract::signedDot4(ax[i], bx[j], 0)
                                    : rocm_integer_contract::signedDot4(ax[i], bx[j], d[i][j]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {__int_as_float(av_cur.x), __int_as_float(av_cur.y), __int_as_float(av_cur.z), __int_as_float(av_cur.w)};
                    const float bf[4] = {__int_as_float(bv_cur.x), __int_as_float(bv_cur.y), __int_as_float(bv_cur.z), __int_as_float(bv_cur.w)};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            // Deterministic 4-way Quarter-CTA reduction via overlay sRed[3][32][32] (12,288 B inside smem.q8_32)
            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[32][32]>(&smem.q8_32);
            const int te = freshTid();
            const int ks_out = te >> 6;
            const int mr_out = (te & 7) * 4;
            const int nc_out = ((te >> 3) & 7) * 4;
            if (ks_out > 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    *reinterpret_cast<float4 *>(&sRed[ks_out - 1][mr_out + i][nc_out]) =
                        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            }
            __syncthreads();
            if (ks_out == 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int gm = m0 + mr_out + i;
                    if (mFull || gm < M)
                    {
                        const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[0][mr_out + i][nc_out]);
                        const float4 r2 = *reinterpret_cast<const float4 *>(&sRed[1][mr_out + i][nc_out]);
                        const float4 r3 = *reinterpret_cast<const float4 *>(&sRed[2][mr_out + i][nc_out]);
                        const float o0 = (acc[i][0] + r1.x) + (r2.x + r3.x);
                        const float o1 = (acc[i][1] + r1.y) + (r2.y + r3.y);
                        const float o2 = (acc[i][2] + r1.z) + (r2.z + r3.z);
                        const float o3 = (acc[i][3] + r1.w) + (r2.w + r3.w);
                        const int gn = n0 + nc_out;
                        float *row_dst = C + (static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N;
                        if (nFull || gn + 3 < N)
                            *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(o0, o1, o2, o3);
                        else
                        {
                            const float ov[4] = {o0, o1, o2, o3};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                if (gn + j < N) row_dst[gn + j] = ov[j];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    template <bool ShortChunk>
    __device__ __forceinline__ void phaseQ8GemmDispatch(
        PrefillGDNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride)
    {
        if constexpr (ShortChunk)
            phaseQ8Gemm32x32K4(smem, A, As, W, C, M, N, K, SK, tile_begin, tile_end, total_m_stride);
        else
            phaseQ8Gemm64x64(smem, A, As, W, C, M, N, K, SK, tile_begin, tile_end, total_m_stride);
    }

    // =========================================================================
    // Persistent All-18-Codebook General GEMM Phase (0B spills across all codebooks)
    // =========================================================================
    __device__ __forceinline__ void phaseGeneralGemm(
        rocm_q8_residual::NativeDecoder &decoder,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK, int total_m_stride)
    {
        const int bpr = K >> 5;
        const int n_tiles = (N + 63) / 64;
        const int m_tiles = (M + 3) / 4;
        const int total = n_tiles * m_tiles * SK;
        const int tid = static_cast<int>(threadIdx.x);
        const int lane_r = tid >> 6; // 0..3 (4 rows)
        const int lane_c = tid & 63; // 0..63 (64 cols)

        for (int tile = static_cast<int>(blockIdx.x); tile < total; tile += static_cast<int>(gridDim.x))
        {
            const int sk_id = tile % SK;
            const int mn = tile / SK;
            const int mt = mn % m_tiles;
            const int nt = mn / m_tiles;
            const int gm = mt * 4 + lane_r;
            const int gn = nt * 64 + lane_c;
            if (gm >= M || gn >= N) continue;
            const int b0 = (bpr * sk_id) / SK;
            const int b1 = (bpr * (sk_id + 1)) / SK;
            float acc = 0.0f;
            for (int b = b0; b < b1; ++b)
            {
                const std::size_t alin = static_cast<std::size_t>(gm) * bpr + b;
                const int4 *ap = reinterpret_cast<const int4 *>(A + alin * 32u);
                const int4 a0 = ap[0], a1 = ap[1];
                const int32_t a8[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const float asc = As[alin];
                const std::size_t wlin = static_cast<std::size_t>(b) * N + gn;
                acc = device_fp32_contract::add(acc, dispatchAllCodebooksBlock(decoder, W, wlin, a8, asc));
            }
            C[(static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N + gn] = acc;
        }
    }

    /**
     * @brief 4-row LDS-tiled fused alpha + beta projection with Wave-3 idle-CTA packing:
     *        reuses each w_a/w_b load across 4 tokens (4x less weight traffic) and packs
     *        entirely inside the idle CTAs of QKV+Z Wave 3 when >= 24 idle CTAs exist!
     */
    __device__ __forceinline__ void phase4FusedAlphaBetaLDS(
        PrefillGDNShared &smem,
        const PrefillGDNInvocation &inv,
        int live_rows,
        int cta_start_offset,
        bool pack_wave3_idle)
    {
        const int tid = freshTid();
        const int sg = tid >> 5;   // 0..7 (8 output channels in parallel)
        const int lane = tid & 31; // 0..31 (4 floats/lane)
        const int K = inv.hidden;
        const int nv = inv.n_v_heads;
        const int total_out = 2 * nv;
        const int vh = K >> 2;
        const int gdim = static_cast<int>(gridDim.x);
        const int bid = static_cast<int>(blockIdx.x);

        if (total_out <= 24 && (K & 3) == 0)
        {
            (void)pack_wave3_idle;
            // Rotate CTA order by cta_start_offset so Wave-3 idle CTAs absorb the first (gdim - offset)
            // 4-row groups (100% of C2's 21 groups, and 28 of C1's 128 groups!) while remaining C1 groups
            // finish in 1 single parallel wave (~18 us!) across all 180 CTAs without starving bandwidth.
            const int ab_bid = (bid >= cta_start_offset) ? (bid - cta_start_offset) : (bid + gdim - cta_start_offset);
            const int ab_ctas = gdim;

            auto *sX4 = reinterpret_cast<float4 (*)[320]>(&smem); // 4 rows x 320 float4s = 20,480 B <= 21,504 B LDS!
            const int row_groups = (live_rows + 3) >> 2;
            #pragma unroll 1
            for (int rg = ab_bid; rg < row_groups; rg += ab_ctas)
            {
                const int r0 = rg * 4;
                float acc[3][4]{};
                #pragma unroll 1
                for (int vb = 0; vb < vh; vb += 320)
                {
                    const int vlim = min(320, vh - vb);
                    const int vr = tid >> 6; // 0..3
                    const int vc0 = tid & 63; // 0..63
                    const int gr = r0 + vr;
                    #pragma unroll
                    for (int blk = 0; blk < 5; ++blk)
                    {
                        const int vc = blk * 64 + vc0;
                        sX4[vr][vc] = (gr < live_rows && vb + vc < vh)
                            ? *reinterpret_cast<const float4 *>(inv.mixed_out + static_cast<std::size_t>(gr) * K + (vb + vc) * 4)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    __syncthreads();

                    #pragma unroll
                    for (int ci = 0; ci < 3; ++ci)
                    {
                        const int out_i = ci * 8 + sg;
                        if (out_i >= total_out) continue;
                        const bool is_b = (out_i >= nv);
                        const int col = is_b ? (out_i - nv) : out_i;
                        const auto &op = is_b ? inv.w_b : inv.w_a;
                        if (op.encoding == WeightEncoding::FP16)
                        {
                            const uint16_t *wrow = static_cast<const uint16_t *>(op.floating_weights) +
                                                   static_cast<std::size_t>(col) * K + vb * 4;
                            #pragma unroll 2
                            for (int s = 0; s < 10; ++s)
                            {
                                const int vi = s * 32 + lane;
                                if (vi >= vlim) break;
                                const uint2 w2 = *reinterpret_cast<const uint2 *>(wrow + vi * 4);
                                const float w0 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x & 0xFFFFu)));
                                const float w1 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x >> 16)));
                                const float w2f = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y & 0xFFFFu)));
                                const float w3 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y >> 16)));
                                #pragma unroll
                                for (int dr = 0; dr < 4; ++dr)
                                {
                                    const float4 av = sX4[dr][vi];
                                    acc[ci][dr] = fmaf(av.x, w0, fmaf(av.y, w1, fmaf(av.z, w2f, fmaf(av.w, w3, acc[ci][dr]))));
                                }
                            }
                        }
                        else if (op.encoding == WeightEncoding::FP32)
                        {
                            const auto *wrow4 = reinterpret_cast<const float4 *>(
                                static_cast<const float *>(op.floating_weights) + static_cast<std::size_t>(col) * K + vb * 4);
                            #pragma unroll 2
                            for (int s = 0; s < 10; ++s)
                            {
                                const int vi = s * 32 + lane;
                                if (vi >= vlim) break;
                                const float4 wv = wrow4[vi];
                                #pragma unroll
                                for (int dr = 0; dr < 4; ++dr)
                                {
                                    const float4 av = sX4[dr][vi];
                                    acc[ci][dr] = fmaf(av.x, wv.x, fmaf(av.y, wv.y, fmaf(av.z, wv.z, fmaf(av.w, wv.w, acc[ci][dr]))));
                                }
                            }
                        }
                        else
                        {
                            const __hip_bfloat16 *wrow = static_cast<const __hip_bfloat16 *>(op.floating_weights) +
                                                         static_cast<std::size_t>(col) * K + vb * 4;
                            #pragma unroll 2
                            for (int s = 0; s < 10; ++s)
                            {
                                const int vi = s * 32 + lane;
                                if (vi >= vlim) break;
                                const float w0 = __bfloat162float(wrow[vi * 4 + 0]);
                                const float w1 = __bfloat162float(wrow[vi * 4 + 1]);
                                const float w2f = __bfloat162float(wrow[vi * 4 + 2]);
                                const float w3 = __bfloat162float(wrow[vi * 4 + 3]);
                                #pragma unroll
                                for (int dr = 0; dr < 4; ++dr)
                                {
                                    const float4 av = sX4[dr][vi];
                                    acc[ci][dr] = fmaf(av.x, w0, fmaf(av.y, w1, fmaf(av.z, w2f, fmaf(av.w, w3, acc[ci][dr]))));
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                #pragma unroll
                for (int ci = 0; ci < 3; ++ci)
                {
                    const int out_i = ci * 8 + sg;
                    if (out_i >= total_out) continue;
                    const bool is_b = (out_i >= nv);
                    const int col = is_b ? (out_i - nv) : out_i;
                    float *dst = is_b ? inv.b_out : inv.a_out;
                    #pragma unroll
                    for (int dr = 0; dr < 4; ++dr)
                    {
                        float sum = acc[ci][dr];
                        sum += shflXor32(sum, 16);
                        sum += shflXor32(sum, 8);
                        sum += shflXor32(sum, 4);
                        sum += shflXor32(sum, 2);
                        sum += shflXor32(sum, 1);
                        if (lane == 0 && r0 + dr < live_rows)
                            dst[static_cast<std::size_t>(r0 + dr) * nv + col] = sum;
                    }
                }
            }
            return;
        }

        auto *sX = reinterpret_cast<float4 *>(&smem);
        const int start_row = (bid >= cta_start_offset) ? (bid - cta_start_offset) : (bid + gdim - cta_start_offset);

        #pragma unroll 1
        for (int row = start_row; row < live_rows; row += gdim)
        {
            const auto *src4 = reinterpret_cast<const float4 *>(inv.mixed_out + static_cast<std::size_t>(row) * K);
            for (int i = tid; i < vh; i += kThreads)
                sX[i] = src4[i];
            __syncthreads();

            for (int out_i = sg; out_i < total_out; out_i += 8)
            {
                const bool is_b = (out_i >= nv);
                const int col = is_b ? (out_i - nv) : out_i;
                const auto &op = is_b ? inv.w_b : inv.w_a;
                float *dst = is_b ? inv.b_out : inv.a_out;
                float sum = 0.0f;
                if (op.encoding == WeightEncoding::FP16)
                {
                    const uint16_t *wrow = static_cast<const uint16_t *>(op.floating_weights) + static_cast<std::size_t>(col) * K;
                    for (int vi = lane; vi < vh; vi += 32)
                    {
                        const float4 av = sX[vi];
                        const uint2 w2 = *reinterpret_cast<const uint2 *>(wrow + vi * 4);
                        const float w0 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x & 0xFFFFu)));
                        const float w1 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x >> 16)));
                        const float w2f = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y & 0xFFFFu)));
                        const float w3 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y >> 16)));
                        sum = fmaf(av.x, w0, fmaf(av.y, w1, fmaf(av.z, w2f, fmaf(av.w, w3, sum))));
                    }
                }
                else if (op.encoding == WeightEncoding::FP32)
                {
                    const auto *wrow4 = reinterpret_cast<const float4 *>(
                        static_cast<const float *>(op.floating_weights) + static_cast<std::size_t>(col) * K);
                    for (int vi = lane; vi < vh; vi += 32)
                    {
                        const float4 av = sX[vi];
                        const float4 wv = wrow4[vi];
                        sum = fmaf(av.x, wv.x, fmaf(av.y, wv.y, fmaf(av.z, wv.z, fmaf(av.w, wv.w, sum))));
                    }
                }
                else
                {
                    const __hip_bfloat16 *wrow = static_cast<const __hip_bfloat16 *>(op.floating_weights) + static_cast<std::size_t>(col) * K;
                    const float *sXf = reinterpret_cast<const float *>(sX);
                    for (int k = lane; k < K; k += 32)
                        sum = fmaf(sXf[k], __bfloat162float(wrow[k]), sum);
                }
                sum += shflXor32(sum, 16);
                sum += shflXor32(sum, 8);
                sum += shflXor32(sum, 4);
                sum += shflXor32(sum, 2);
                sum += shflXor32(sum, 1);
                if (lane == 0)
                    dst[static_cast<std::size_t>(row) * nv + col] = sum;
            }
            __syncthreads();
        }
    }

    // =========================================================================
    // Floating (FP16/BF16/FP32) or Quantised Small Projection (alpha / beta)
    // =========================================================================
    template <bool GeneralCodebooks>
    __device__ __forceinline__ void phaseSmallProjection(
        PrefillGDNShared &smem,
        rocm_q8_residual::NativeDecoder &decoder,
        const float *__restrict__ A_fp32,
        const int8_t *__restrict__ A_q8,
        const float *__restrict__ A_sc,
        const PrefillProjectionOperand &op,
        float *__restrict__ out,
        int M, int K,
        int work_idx_offset, int work_total_stride)
    {
        // One CTA per (row, col) would be tiny; pack 8 rows per CTA (256 threads = 8x32 -> 32 threads reduce K!)
        const int tid = static_cast<int>(threadIdx.x);
        const int sg = tid >> 5;   // 0..7 (8 output elements per CTA)
        const int lane = tid & 31; // 0..31 (reduce K across 32 lanes)
        const int total_elems = M * op.n;
        const int total_ctas = (total_elems + 7) / 8;
        const int bpr = K >> 5;
        (void)smem;
        (void)decoder;
        (void)A_q8;
        (void)A_sc;
        (void)bpr;

        for (int c = static_cast<int>(blockIdx.x) - work_idx_offset; c < total_ctas; c += work_total_stride)
        {
            if (c < 0) continue;
            const int elem = c * 8 + sg;
            if (elem >= total_elems) continue;
            const int row = elem / op.n;
            const int col = elem - row * op.n;
            float sum = 0.0f;
            if (op.encoding == WeightEncoding::FP16)
            {
                const uint16_t *wrow = static_cast<const uint16_t *>(op.floating_weights) + static_cast<std::size_t>(col) * K;
                const float *arow = A_fp32 + static_cast<std::size_t>(row) * K;
                for (int k = lane * 4; k < K; k += 128)
                {
                    const float4 av = *reinterpret_cast<const float4 *>(arow + k);
                    const uint2 w2 = *reinterpret_cast<const uint2 *>(wrow + k);
                    const float w0 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x & 0xFFFFu)));
                    const float w1 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x >> 16)));
                    const float w2f = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y & 0xFFFFu)));
                    const float w3 = __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y >> 16)));
                    sum = fmaf(av.x, w0, sum);
                    sum = fmaf(av.y, w1, sum);
                    sum = fmaf(av.z, w2f, sum);
                    sum = fmaf(av.w, w3, sum);
                }
            }
            else if (op.encoding == WeightEncoding::BF16)
            {
                const __hip_bfloat16 *wrow = static_cast<const __hip_bfloat16 *>(op.floating_weights) + static_cast<std::size_t>(col) * K;
                const float *arow = A_fp32 + static_cast<std::size_t>(row) * K;
                for (int k = lane; k < K; k += 32)
                    sum = fmaf(arow[k], __bfloat162float(wrow[k]), sum);
            }
            else if (op.encoding == WeightEncoding::FP32)
            {
                const float *wrow = static_cast<const float *>(op.floating_weights) + static_cast<std::size_t>(col) * K;
                const float *arow = A_fp32 + static_cast<std::size_t>(row) * K;
                for (int k = lane * 4; k < K; k += 128)
                {
                    const float4 av = *reinterpret_cast<const float4 *>(arow + k);
                    const float4 wv = *reinterpret_cast<const float4 *>(wrow + k);
                    sum = fmaf(av.x, wv.x, sum);
                    sum = fmaf(av.y, wv.y, sum);
                    sum = fmaf(av.z, wv.z, sum);
                    sum = fmaf(av.w, wv.w, sum);
                }
            }
            else if constexpr (GeneralCodebooks)
            {
                if (op.encoding == WeightEncoding::NativeQuantised)
                {
                    for (int b = lane; b < bpr; b += 32)
                    {
                        const std::size_t alin = static_cast<std::size_t>(row) * bpr + b;
                        const int4 *ap = reinterpret_cast<const int4 *>(A_q8 + alin * 32u);
                        const int4 a0 = ap[0], a1 = ap[1];
                        const int32_t a8[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                        const std::size_t wlin = static_cast<std::size_t>(b) * op.n + col;
                        sum += dispatchAllCodebooksBlock(decoder, op.quantised, wlin, a8, A_sc[alin]);
                    }
                }
            }
            sum += shflXor32(sum, 16);
            sum += shflXor32(sum, 8);
            sum += shflXor32(sum, 4);
            sum += shflXor32(sum, 2);
            sum += shflXor32(sum, 1);
            if (lane == 0) out[static_cast<std::size_t>(row) * op.n + col] = sum;
        }
    }

    // =========================================================================
    // Phase 1: Fused HC_Write (optional) + BranchRMSNorm + SingleQ8(norm) + Injection
    //   Zero LDS bounce for post/norm; register-cached float4 + float4 w_inj!
    // =========================================================================
    template <bool ShortChunk, bool SkipNormStore>
    __device__ __forceinline__ void phase1HCWriteNormQ8Inj(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        int8_t *__restrict__ norm_q8,
        float *__restrict__ norm_scales,
        float *__restrict__ inj_partials,
        float *__restrict__ inv_rms_out,
        bool skip_norm_fp32_store)
    {
        using f32x4 = float __attribute__((ext_vector_type(4)));
        const unsigned lane = static_cast<unsigned>(freshTid());
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const unsigned uH = static_cast<unsigned>(H);
        const unsigned vh = uH >> 2;
        const std::size_t k4 = static_cast<std::size_t>(4u) * uH;
        const std::size_t vh4 = k4 >> 2;
        const bool do_inj_fp32 = (inv.injection.encoding == WeightEncoding::FP32 && inv.injection_out != nullptr);
        const float *w_inj = do_inj_fp32 ? static_cast<const float *>(inv.injection.floating_weights) : nullptr;
        const int total_tasks = live_rows * 4;
        const bool fast_2row = (H <= 3072 && (H % 64) == 0 && live_rows >= 2);
        const bool fast_reg = (H <= 3072 && (H % 64) == 0);

#if defined(__GFX9__)
        if constexpr (SkipNormStore)
        {
            if (H == 2560 && live_rows >= 2)
            {
                const unsigned half = lane >> 7;
                const unsigned l128 = lane & 127u;
                const int row_pairs = (live_rows + 1) >> 1;
                const int pair_tasks = row_pairs * 4;
                const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
                constexpr bool kUseNtRes = !ShortChunk;
                const bool has_prev = __builtin_amdgcn_readfirstlane(inv.has_previous_write ? 1 : 0) != 0;

                int iter = 0;
                #pragma unroll 1
                for (int ptask = static_cast<int>(blockIdx.x); ptask < pair_tasks; ptask += static_cast<int>(gridDim.x), ++iter)
                {
                    const int db = iter & 1;
                    const unsigned branch = static_cast<unsigned>(ptask & 3);
                    const int row = (ptask >> 2) * 2 + static_cast<int>(half);
                    const bool valid = (row < live_rows);
                    const int t0 = row * 4 + static_cast<int>(branch);
                    const std::size_t b0 = static_cast<std::size_t>(t0) * uH;

                    float4 c[5];
                    float p_even = 0.0f, p_odd = 0.0f;
                    if (valid)
                    {
                        const auto *res0 = reinterpret_cast<const float4 *>(
                            (has_prev ? inv.prev_write_residual : inv.trunk_out) + b0);
                        if (has_prev)
                        {
                            const float g0 = qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[t0]);
                            const float4 *__restrict__ blk0 = reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(row) * uH);
                            f32x4 *__restrict__ out0 = reinterpret_cast<f32x4 *>(inv.trunk_out + b0);
                            // Burst-issue all 5 res[] loads into c[0..4] (zero extra VGPRs) before any out0 store
                            // to eliminate 5x serialized vmcnt(0) HBM stalls; k=0..4 addresses are pairwise disjoint.
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
                            {
                                const unsigned idx = k * 128u + l128;
                                if constexpr (kUseNtRes)
                                {
                                    const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + idx));
                                    c[k] = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                }
                                else
                                {
                                    c[k] = res0[idx];
                                }
                            }
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
                            {
                                const unsigned idx = k * 128u + l128;
                                const float4 bv = blk0[idx];
                                float4 v0 = c[k];
                                v0 = make_float4(
                                    qwen4exp::branch_norm_native::residualValue(v0.x, g0, bv.x),
                                    qwen4exp::branch_norm_native::residualValue(v0.y, g0, bv.y),
                                    qwen4exp::branch_norm_native::residualValue(v0.z, g0, bv.z),
                                    qwen4exp::branch_norm_native::residualValue(v0.w, g0, bv.w));
                                __builtin_nontemporal_store(f32x4{v0.x, v0.y, v0.z, v0.w}, out0 + idx);
                                c[k] = v0;
                                if ((k & 1u) == 0u)
                                {
                                    p_even = fmaf(v0.x, v0.x, p_even); p_even = fmaf(v0.y, v0.y, p_even);
                                    p_even = fmaf(v0.z, v0.z, p_even); p_even = fmaf(v0.w, v0.w, p_even);
                                }
                                else
                                {
                                    p_odd = fmaf(v0.x, v0.x, p_odd); p_odd = fmaf(v0.y, v0.y, p_odd);
                                    p_odd = fmaf(v0.z, v0.z, p_odd); p_odd = fmaf(v0.w, v0.w, p_odd);
                                }
                            }
                        }
                        else
                        {
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
                            {
                                const unsigned idx = k * 128u + l128;
                                float4 v0;
                                if constexpr (kUseNtRes)
                                {
                                    const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + idx));
                                    v0 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                }
                                else
                                {
                                    v0 = res0[idx];
                                }
                                c[k] = v0;
                                if ((k & 1u) == 0u)
                                {
                                    p_even = fmaf(v0.x, v0.x, p_even); p_even = fmaf(v0.y, v0.y, p_even);
                                    p_even = fmaf(v0.z, v0.z, p_even); p_even = fmaf(v0.w, v0.w, p_even);
                                }
                                else
                                {
                                    p_odd = fmaf(v0.x, v0.x, p_odd); p_odd = fmaf(v0.y, v0.y, p_odd);
                                    p_odd = fmaf(v0.z, v0.z, p_odd); p_odd = fmaf(v0.w, v0.w, p_odd);
                                }
                            }
                        }
                    }
                    smem.norm.sums2w[db][half][l128] = __fadd_rn(p_even, p_odd);
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    if (l128 < 64u && valid)
                    {
                        float sum = __fadd_rn(smem.norm.sums2w[db][half][l128], smem.norm.sums2w[db][half][l128 + 64u]);
                        #pragma unroll
                        for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                        {
                            const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                            if (l128 < stride) sum = __fadd_rn(sum, partner);
                        }
                        if (l128 == 0u) smem.norm.sums2w[db][half][0] = sum;
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    const float ir = valid
                        ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums2w[db][half][0], H, inv.hc_eps)
                        : 0.0f;
                    if (valid && l128 == 0u) inv_rms_out[t0] = ir;

                    float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
                    float ao0 = 0.0f, ao1 = 0.0f, ao2 = 0.0f, ao3 = 0.0f;
                    if (valid)
                    {
                        const float4 *__restrict__ gain4 = reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(branch) * uH);
                        std::uint32_t *__restrict__ code0 = reinterpret_cast<std::uint32_t *>(norm_q8 + b0);
                        float *__restrict__ sc0 = norm_scales + (b0 >> 5);
                        const float4 *__restrict__ w_b = w_inj4 + static_cast<std::size_t>(branch) * vh;
                        #pragma unroll
                        for (unsigned k = 0u; k < 5u; ++k)
                        {
                            const unsigned idx = k * 128u + l128;
                            const float4 g = gain4[idx];
                            const float4 q0 = c[k];
                            const float4 n0 = make_float4(
                                qwen4exp::branch_norm_native::normalizedElement(q0.x, ir, g.x),
                                qwen4exp::branch_norm_native::normalizedElement(q0.y, ir, g.y),
                                qwen4exp::branch_norm_native::normalizedElement(q0.z, ir, g.z),
                                qwen4exp::branch_norm_native::normalizedElement(q0.w, ir, g.w));
                            quantizeFloat4Group8(n0, code0 + k * 128u, sc0 + k * 16u, l128, l128 >> 3);
                            if (do_inj_fp32)
                            {
                                const float4 w0 = (w_b + 0u * vh4)[idx];
                                const float4 w1 = (w_b + 1u * vh4)[idx];
                                const float4 w2 = (w_b + 2u * vh4)[idx];
                                const float4 w3 = (w_b + 3u * vh4)[idx];
                                if ((k & 1u) == 0u)
                                {
                                    ae0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, ae0))));
                                    ae1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, ae1))));
                                    ae2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, ae2))));
                                    ae3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, ae3))));
                                }
                                else
                                {
                                    ao0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, ao0))));
                                    ao1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, ao1))));
                                    ao2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, ao2))));
                                    ao3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, ao3))));
                                }
                            }
                        }
                    }
                    if (do_inj_fp32)
                    {
                        const unsigned sg = l128 >> 5;
                        auto redSg = [&](float v, int j, unsigned sg_off) __attribute__((always_inline)) {
                            v += fastXorF32<16>(v); v += fastXorF32<8>(v);
                            v += fastXorF32<4>(v);  v += fastXorF32<2>(v); v += fastXorF32<1>(v);
                            if ((l128 & 31u) == 0u) smem.norm.inj2w[db][half][j][sg + sg_off] = v;
                        };
                        redSg(ae0, 0, 0u); redSg(ae1, 1, 0u); redSg(ae2, 2, 0u); redSg(ae3, 3, 0u);
                        redSg(ao0, 0, 4u); redSg(ao1, 1, 4u); redSg(ao2, 2, 4u); redSg(ao3, 3, 4u);
                        __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                        if (valid && l128 < 4u)
                        {
                            float t = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < 8; ++s) t += smem.norm.inj2w[db][half][l128][s];
                            inj_partials[static_cast<std::size_t>(t0) * 4u + l128] = t;
                        }
                    }
                }
                return;
            }
        }
#endif

        if (fast_2row)
        {
            const int row_pairs = (live_rows + 1) >> 1;
            const int pair_tasks = row_pairs * 4;
            const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
            constexpr bool kUseNtRes = !ShortChunk;
            #pragma unroll 1
            for (int ptask = static_cast<int>(blockIdx.x); ptask < pair_tasks; ptask += static_cast<int>(gridDim.x))
            {
                const unsigned branch = static_cast<unsigned>(ptask & 3);
                const int r0 = (ptask >> 2) * 2;
                const bool has_r1 = (r0 + 1 < live_rows);
                const int t0 = r0 * 4 + static_cast<int>(branch);
                const std::size_t b0 = static_cast<std::size_t>(t0) * uH;

                float4 c0[3], c1[3];
                float p0 = 0.0f, p1 = 0.0f;
                {
                    const float g0 = inv.has_previous_write
                        ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[t0]) : 0.0f;
                    const float g1 = (has_r1 && inv.has_previous_write)
                        ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[t0 + 4]) : 0.0f;
                    const auto *res0 = reinterpret_cast<const float4 *>(
                        (inv.has_previous_write ? inv.prev_write_residual : inv.trunk_out) + b0);
                    const auto *res1 = res0 + vh4;
                    const auto *blk0 = inv.has_previous_write
                        ? reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(r0) * uH) : nullptr;
                    const auto *blk1 = blk0 ? (blk0 + vh) : nullptr;
                    auto *out0 = reinterpret_cast<f32x4 *>(inv.trunk_out + b0);
                    auto *out1 = out0 + vh4;
                    #pragma unroll
                    for (unsigned k = 0u; k < 3u; ++k)
                    {
                        const unsigned koff = k * kThreads;
                        if (lane + koff < vh)
                        {
                            float4 v0;
                            if constexpr (kUseNtRes)
                            {
                                const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + koff) + lane);
                                v0 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                            }
                            else
                            {
                                v0 = (res0 + koff)[lane];
                            }
                            if (inv.has_previous_write)
                            {
                                const float4 bv = (blk0 + koff)[lane];
                                v0 = make_float4(
                                    qwen4exp::branch_norm_native::residualValue(v0.x, g0, bv.x),
                                    qwen4exp::branch_norm_native::residualValue(v0.y, g0, bv.y),
                                    qwen4exp::branch_norm_native::residualValue(v0.z, g0, bv.z),
                                    qwen4exp::branch_norm_native::residualValue(v0.w, g0, bv.w));
                                __builtin_nontemporal_store(f32x4{v0.x, v0.y, v0.z, v0.w}, (out0 + koff) + lane);
                            }
                            c0[k] = v0;
                            p0 = fmaf(v0.x, v0.x, p0);
                            p0 = fmaf(v0.y, v0.y, p0);
                            p0 = fmaf(v0.z, v0.z, p0);
                            p0 = fmaf(v0.w, v0.w, p0);

                            if (has_r1)
                            {
                                float4 v1;
                                if constexpr (kUseNtRes)
                                {
                                    const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res1 + koff) + lane);
                                    v1 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                }
                                else
                                {
                                    v1 = (res1 + koff)[lane];
                                }
                                if (inv.has_previous_write)
                                {
                                    const float4 bv = (blk1 + koff)[lane];
                                    v1 = make_float4(
                                        qwen4exp::branch_norm_native::residualValue(v1.x, g1, bv.x),
                                        qwen4exp::branch_norm_native::residualValue(v1.y, g1, bv.y),
                                        qwen4exp::branch_norm_native::residualValue(v1.z, g1, bv.z),
                                        qwen4exp::branch_norm_native::residualValue(v1.w, g1, bv.w));
                                    __builtin_nontemporal_store(f32x4{v1.x, v1.y, v1.z, v1.w}, (out1 + koff) + lane);
                                }
                                c1[k] = v1;
                                p1 = fmaf(v1.x, v1.x, p1);
                                p1 = fmaf(v1.y, v1.y, p1);
                                p1 = fmaf(v1.z, v1.z, p1);
                                p1 = fmaf(v1.w, v1.w, p1);
                            }
                        }
                    }
                }
                // Parallel 0-ULP WaveOwnsBothRoots reduction for BOTH rows in 2 LDS-only barriers (zero vmcnt drain!)
                smem.norm.sums0[lane] = p0;
                smem.norm.sums1[lane] = p1;
#if defined(__GFX9__)
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                if (lane < 64u)
                {
                    const float left = __fadd_rn(smem.norm.sums0[lane], smem.norm.sums0[lane + 128u]);
                    const float right = __fadd_rn(smem.norm.sums0[lane + 64u], smem.norm.sums0[lane + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (lane < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (lane == 0u) smem.norm.sums0[0] = sum;
                }
                else if (lane < 128u && has_r1)
                {
                    const unsigned l = lane - 64u;
                    const float left = __fadd_rn(smem.norm.sums1[l], smem.norm.sums1[l + 128u]);
                    const float right = __fadd_rn(smem.norm.sums1[l + 64u], smem.norm.sums1[l + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (l < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (l == 0u) smem.norm.sums1[0] = sum;
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums0[0], H, inv.hc_eps);
                const float ir1 = has_r1
                    ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums1[0], H, inv.hc_eps)
                    : 0.0f;
#else
                const float sq0 = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    p0, smem.norm.sums0, lane, true);
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(sq0, H, inv.hc_eps);
                float ir1 = 0.0f;
                if (has_r1)
                {
                    const float sq1 = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        p1, smem.norm.sums1, lane, true);
                    ir1 = qwen4exp::branch_norm_native::normalizationInverse(sq1, H, inv.hc_eps);
                }
                __syncthreads();
#endif
                if (lane == 0u)
                {
                    inv_rms_out[t0] = ir0;
                    if (has_r1) inv_rms_out[t0 + 4] = ir1;
                }

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                {
                    const auto *gain4 = reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(branch) * uH);
                    auto *code0 = reinterpret_cast<std::uint32_t *>(norm_q8 + b0);
                    auto *code1 = code0 + vh4;
                    float *sc0 = norm_scales + (b0 >> 5);
                    float *sc1 = sc0 + (vh4 >> 3);
                    const auto *w_b = w_inj4 + static_cast<std::size_t>(branch) * vh;

                    #pragma unroll
                    for (unsigned k = 0u; k < 3u; ++k)
                    {
                        const unsigned koff = k * kThreads;
                        if (lane + koff < vh)
                        {
                            const float4 g = (gain4 + koff)[lane];
                            const float4 q0 = c0[k];
                            const float4 n0 = make_float4(
                                qwen4exp::branch_norm_native::normalizedElement(q0.x, ir0, g.x),
                                qwen4exp::branch_norm_native::normalizedElement(q0.y, ir0, g.y),
                                qwen4exp::branch_norm_native::normalizedElement(q0.z, ir0, g.z),
                                qwen4exp::branch_norm_native::normalizedElement(q0.w, ir0, g.w));
                            if constexpr (!SkipNormStore)
                            {
                                if (!skip_norm_fp32_store)
                                    __builtin_nontemporal_store(f32x4{n0.x, n0.y, n0.z, n0.w},
                                        (reinterpret_cast<f32x4 *>(inv.normalized_out + b0) + koff) + lane);
                            }
                            quantizeFloat4Group8(n0, code0 + koff, sc0 + (koff >> 3), lane, lane >> 3);

                            float4 n1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (has_r1)
                            {
                                const float4 q1 = c1[k];
                                n1 = make_float4(
                                    qwen4exp::branch_norm_native::normalizedElement(q1.x, ir1, g.x),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.y, ir1, g.y),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.z, ir1, g.z),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.w, ir1, g.w));
                                if constexpr (!SkipNormStore)
                                {
                                    if (!skip_norm_fp32_store)
                                        __builtin_nontemporal_store(f32x4{n1.x, n1.y, n1.z, n1.w},
                                            (reinterpret_cast<f32x4 *>(inv.normalized_out + b0) + vh4 + koff) + lane);
                                }
                                quantizeFloat4Group8(n1, code1 + koff, sc1 + (koff >> 3), lane, lane >> 3);
                            }
                            if (do_inj_fp32)
                            {
                                const auto *wk = w_b + koff;
                                const float4 w0 = (wk + 0u * vh4)[lane];
                                const float4 w1 = (wk + 1u * vh4)[lane];
                                const float4 w2 = (wk + 2u * vh4)[lane];
                                const float4 w3 = (wk + 3u * vh4)[lane];
                                a0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, a0))));
                                a1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, a1))));
                                a2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, a2))));
                                a3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, a3))));
                                if (has_r1)
                                {
                                    d0 = fmaf(n1.x, w0.x, fmaf(n1.y, w0.y, fmaf(n1.z, w0.z, fmaf(n1.w, w0.w, d0))));
                                    d1 = fmaf(n1.x, w1.x, fmaf(n1.y, w1.y, fmaf(n1.z, w1.z, fmaf(n1.w, w1.w, d1))));
                                    d2 = fmaf(n1.x, w2.x, fmaf(n1.y, w2.y, fmaf(n1.z, w2.z, fmaf(n1.w, w2.w, d2))));
                                    d3 = fmaf(n1.x, w3.x, fmaf(n1.y, w3.y, fmaf(n1.z, w3.z, fmaf(n1.w, w3.w, d3))));
                                }
                            }
                        }
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned elane = static_cast<unsigned>(freshTid());
                    const unsigned sg = elane >> 5;
                    auto redSg = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((elane & 31u) == 0u) smem.norm.inj[j][sg] = v;
                    };
                    redSg(a0, 0); redSg(a1, 1); redSg(a2, 2); redSg(a3, 3);
                    if (has_r1) { redSg(d0, 4); redSg(d1, 5); redSg(d2, 6); redSg(d3, 7); }
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                    if (elane < (has_r1 ? 8u : 4u))
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[elane][s];
                        const int dst_t = (elane < 4u) ? t0 : (t0 + 4);
                        inj_partials[static_cast<std::size_t>(dst_t) * 4u + (elane & 3u)] = t;
                    }
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                }
                else
                {
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                }
            }
            return;
        }

        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int row = task >> 2;
            const unsigned branch = static_cast<unsigned>(task & 3);
            const std::size_t base = static_cast<std::size_t>(task) * uH;
            const float gate = inv.has_previous_write
                ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[task])
                : 0.0f;

            if (fast_reg)
            {
                const auto *res4 = reinterpret_cast<const float4 *>(
                    (inv.has_previous_write ? inv.prev_write_residual : inv.trunk_out) + base);
                const auto *blk4 = inv.has_previous_write
                    ? reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(row) * uH)
                    : nullptr;
                auto *out4 = reinterpret_cast<float4 *>(inv.trunk_out + base);

                float4 cache[3];
                float partial = 0.0f;
                #pragma unroll
                for (unsigned k = 0u; k < 3u; ++k)
                {
                    const unsigned i = lane + k * kThreads;
                    if (i < vh)
                    {
                        float4 v = res4[i];
                        if (inv.has_previous_write)
                        {
                            const float4 bv = blk4[i];
                            v = make_float4(
                                qwen4exp::branch_norm_native::residualValue(v.x, gate, bv.x),
                                qwen4exp::branch_norm_native::residualValue(v.y, gate, bv.y),
                                qwen4exp::branch_norm_native::residualValue(v.z, gate, bv.z),
                                qwen4exp::branch_norm_native::residualValue(v.w, gate, bv.w));
                            __builtin_nontemporal_store(f32x4{v.x, v.y, v.z, v.w}, reinterpret_cast<f32x4 *>(&out4[i]));
                        }
                        cache[k] = v;
                        partial = fmaf(v.x, v.x, partial);
                        partial = fmaf(v.y, v.y, partial);
                        partial = fmaf(v.z, v.z, partial);
                        partial = fmaf(v.w, v.w, partial);
                    }
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, smem.norm.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;

                const auto *gain4 = reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(branch) * uH);
                auto *norm4 = reinterpret_cast<float4 *>(inv.normalized_out + base);
                auto *code4 = reinterpret_cast<std::uint32_t *>(norm_q8 + base);
                float *sc_out = norm_scales + base / 32u;
                const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
                const std::size_t wv_off = static_cast<std::size_t>(branch) * vh;
                float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

                #pragma unroll
                for (unsigned k = 0u; k < 3u; ++k)
                {
                    const unsigned i = lane + k * kThreads;
                    if (i < vh)
                    {
                        const float4 p = cache[k], g = gain4[i];
                        const float4 nv = make_float4(
                            qwen4exp::branch_norm_native::normalizedElement(p.x, inv_rms, g.x),
                            qwen4exp::branch_norm_native::normalizedElement(p.y, inv_rms, g.y),
                            qwen4exp::branch_norm_native::normalizedElement(p.z, inv_rms, g.z),
                            qwen4exp::branch_norm_native::normalizedElement(p.w, inv_rms, g.w));
                        if (!skip_norm_fp32_store)
                            __builtin_nontemporal_store(f32x4{nv.x, nv.y, nv.z, nv.w}, reinterpret_cast<f32x4 *>(&norm4[i]));
                        quantizeFloat4Group8(nv, code4, sc_out, i, i >> 3);
                        if (do_inj_fp32)
                        {
                            const float4 w0 = w_inj4[0u * vh4 + wv_off + i];
                            const float4 w1 = w_inj4[1u * vh4 + wv_off + i];
                            const float4 w2 = w_inj4[2u * vh4 + wv_off + i];
                            const float4 w3 = w_inj4[3u * vh4 + wv_off + i];
                            inj0 = fmaf(nv.x, w0.x, fmaf(nv.y, w0.y, fmaf(nv.z, w0.z, fmaf(nv.w, w0.w, inj0))));
                            inj1 = fmaf(nv.x, w1.x, fmaf(nv.y, w1.y, fmaf(nv.z, w1.z, fmaf(nv.w, w1.w, inj1))));
                            inj2 = fmaf(nv.x, w2.x, fmaf(nv.y, w2.y, fmaf(nv.z, w2.z, fmaf(nv.w, w2.w, inj2))));
                            inj3 = fmaf(nv.x, w3.x, fmaf(nv.y, w3.y, fmaf(nv.z, w3.z, fmaf(nv.w, w3.w, inj3))));
                        }
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned sg = lane >> 5;
                    auto reduceInj = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((lane & 31u) == 0u) smem.norm.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[lane][s];
                        inj_partials[static_cast<std::size_t>(task) * 4u + lane] = t;
                    }
                    __syncthreads();
                }
            }
            else
            {
                // General fallback for arbitrary H > 3072
                const float *blk_row = inv.has_previous_write
                    ? (inv.prev_write_block + static_cast<std::size_t>(row) * uH) : nullptr;
                float sum_sq = 0.0f;
                for (unsigned c = lane; c < uH; c += kThreads)
                {
                    float v = inv.has_previous_write
                        ? qwen4exp::branch_norm_native::residualValue(inv.prev_write_residual[base + c], gate, blk_row[c])
                        : inv.trunk_out[base + c];
                    if (inv.has_previous_write) inv.trunk_out[base + c] = v;
                    sum_sq = fmaf(v, v, sum_sq);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sum_sq, smem.norm.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;
                const float *gain_b = inv.norm_gain + static_cast<std::size_t>(branch) * uH;
                float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
                for (unsigned c = lane; c < uH; c += kThreads)
                {
                    const float nv = qwen4exp::branch_norm_native::normalizedElement(inv.trunk_out[base + c], inv_rms, gain_b[c]);
                    if (!skip_norm_fp32_store) inv.normalized_out[base + c] = nv;
                    quantizeSubgroup32(nv, norm_q8, norm_scales, base + c, (base + c) >> 5);
                    if (do_inj_fp32)
                    {
                        const std::size_t ch4 = static_cast<std::size_t>(branch) * uH + c;
                        inj0 = fmaf(nv, w_inj[0u * k4 + ch4], inj0);
                        inj1 = fmaf(nv, w_inj[1u * k4 + ch4], inj1);
                        inj2 = fmaf(nv, w_inj[2u * k4 + ch4], inj2);
                        inj3 = fmaf(nv, w_inj[3u * k4 + ch4], inj3);
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned sg = lane >> 5;
                    auto reduceInj = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((lane & 31u) == 0u) smem.norm.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[lane][s];
                        inj_partials[static_cast<std::size_t>(task) * 4u + lane] = t;
                    }
                    __syncthreads();
                }
            }
        }
    }

    /** @brief Reduce 4 branch injection partials -> injection_out (runs after Phase 1 sync, zero extra barrier!). */
    __device__ __forceinline__ void phase1bReduceInject(
        const PrefillGDNInvocation &inv,
        const float *__restrict__ inj_partials,
        int live_rows)
    {
        if (inv.injection.encoding != WeightEncoding::FP32 || !inv.injection_out)
            return;
        const int total_elems = live_rows * 4;
        const int total_ctas = (total_elems + kThreads - 1) / kThreads;
        const int tid = static_cast<int>(threadIdx.x);
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int idx = c * kThreads + tid;
            if (idx >= total_elems) continue;
            const int row = idx >> 2;
            const int j = idx & 3;
            const std::size_t rb = static_cast<std::size_t>(row) * 16u + static_cast<std::size_t>(j);
            inv.injection_out[idx] =
                (inj_partials[rb + 0u] + inj_partials[rb + 4u]) +
                (inj_partials[rb + 8u] + inj_partials[rb + 12u]);
        }
    }

    // =========================================================================
    // Phase 2b: Split-K Reduce + /4-SiLU + Two-Term Q8 Publication (HC Down)
    // =========================================================================
    __device__ __forceinline__ void phase2bDownReducePublish(
        const PrefillGDNInvocation &inv,
        const float *__restrict__ down_partials,
        int live_rows, int sk,
        int8_t *__restrict__ p_out, float *__restrict__ ps_out,
        int8_t *__restrict__ r_out, float *__restrict__ rs_out)
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int R = inv.low_rank;
        const int blocks_per_row = R >> 5; // 10 for R=320
        const int total_blocks = live_rows * blocks_per_row;
        const int sg = tid >> 5;   // 0..7 (8 blocks of 32 per CTA!)
        const int lane = tid & 31; // 0..31
        const int total_ctas = (total_blocks + 7) / 8;

        struct DownOutView
        {
            float *activated;
            signed char *primary;
            float *primaryScales;
            signed char *residual;
            float *residualScales;
        };
        const DownOutView out_view{
            inv.activated_down_out,
            reinterpret_cast<signed char *>(p_out), ps_out,
            reinterpret_cast<signed char *>(r_out), rs_out
        };

        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int blk_idx = c * 8 + sg;
            if (blk_idx >= total_blocks) continue;
            const int row = blk_idx / blocks_per_row;
            const int b = blk_idx - row * blocks_per_row;
            const int col = b * 32 + lane;
            float sum = 0.0f;
            for (int s = 0; s < sk; ++s)
                sum += down_partials[(static_cast<std::size_t>(s) * live_rows + row) * R + col];
            const std::uint64_t off = static_cast<std::uint64_t>(row) * R + col;
            if (inv.raw_down_out && inv.raw_down_out != inv.activated_down_out)
                inv.raw_down_out[off] = sum;
            hc_down_publication::publish(sum, out_view, off,
                hc_down_publication::NativePositiveHalfScalePublication{});
        }
    }

    // =========================================================================
    // Phase 3: Fused HC Up (Two-Term Q8) + ResidualRead + SingleQ8(mixed)
    // Eliminates 20.97MB normalized_out write + 41.94MB read_logits_out R+W + P3b barrier!
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk>
    __device__ __forceinline__ bool phase3FusedHCUpReadQ8(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        rocm_q8_residual::NativeDecoder &decoder,
        int live_rows,
        const int8_t *__restrict__ pBase, const float *__restrict__ pScBase,
        const int8_t *__restrict__ rBase, const float *__restrict__ rScBase,
        const float *__restrict__ inv_rms_buf,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales)
    {
        const int H = inv.hidden;
        const int N4 = H * 4;
        const int bpr = inv.low_rank >> 5;
        if constexpr (GeneralCodebooks)
        {
            if (inv.hc_up.quantised.codebook_id != 19 || (H & 63) != 0)
            {
                const int n_tiles = (N4 + 63) / 64;
                const int m_tiles = (live_rows + 3) / 4;
                const int total = n_tiles * m_tiles;
                const int tid = static_cast<int>(threadIdx.x);
                const int lr = tid >> 6, lc = tid & 63;
                for (int tile = static_cast<int>(blockIdx.x); tile < total; tile += static_cast<int>(gridDim.x))
                {
                    const int mt = tile % m_tiles;
                    const int nt = tile / m_tiles;
                    const int gm = mt * 4 + lr;
                    const int gn = nt * 64 + lc;
                    if (gm >= live_rows || gn >= N4) continue;
                    float s0 = 0.0f, s1 = 0.0f;
                    for (int b = 0; b < bpr; ++b)
                    {
                        const std::size_t alin = static_cast<std::size_t>(gm) * bpr + b;
                        const std::size_t wlin = static_cast<std::size_t>(b) * N4 + gn;
                        const int4 *pp = reinterpret_cast<const int4 *>(pBase + alin * 32u);
                        const int4 *rp = reinterpret_cast<const int4 *>(rBase + alin * 32u);
                        const int32_t pa[8] = {pp[0].x, pp[0].y, pp[0].z, pp[0].w, pp[1].x, pp[1].y, pp[1].z, pp[1].w};
                        const int32_t ra[8] = {rp[0].x, rp[0].y, rp[0].z, rp[0].w, rp[1].x, rp[1].y, rp[1].z, rp[1].w};
                        s0 = device_fp32_contract::add(s0, dispatchAllCodebooksBlock(decoder, inv.hc_up.quantised, wlin, pa, pScBase[alin]));
                        s1 = device_fp32_contract::add(s1, dispatchAllCodebooksBlock(decoder, inv.hc_up.quantised, wlin, ra, rScBase[alin]));
                    }
                    inv.read_logits_out[static_cast<std::size_t>(gm) * N4 + gn] = device_fp32_contract::add(s0, s1);
                }
                return false;
            }
        }

        // ShortChunk fast path: Q8_0 32x32 4-branch (2x tiles = 240 on M=83, 10 barriers vs 20,
        // zero sMix LDS, 16-lane butterfly Q8_0 over exact 32-col block, 0B spills, 0-ULP exact!)
        if constexpr (ShortChunk)
        {
            constexpr int Rows = 32, Cols = 32, Words = 8;
            const unsigned uH = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(H));
            const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
            const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
            const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
            const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uLive + Rows - 1u) >> 5);
            const unsigned colTilesH = __builtin_amdgcn_readfirstlane(uH >> 5);
            const unsigned totalTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTilesH);

            #pragma unroll 1
            for (unsigned tile = blockIdx.x; tile < totalTiles; tile += gridDim.x)
            {
                const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % rowTiles) * Rows);
                const unsigned colBaseH = __builtin_amdgcn_readfirstlane((tile / rowTiles) * Cols);
                const bool mFull = (rowBase + Rows <= uLive);

                uint4 d0{}, d1{};
                unsigned sc_raw = 0u;
                auto issue = [&](unsigned blk) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        const int mi = t & 31;
                        const bool isR = (t >= 32);
                        const unsigned gm = rowBase + static_cast<unsigned>(mi);
                        if (mFull || gm < uLive)
                        {
                            const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                            const std::uint32_t aoff = ab * 32u;
                            const auto *ap = isR ? rBase : pBase;
                            d0 = loadSAddrU4(ap, aoff);
                            d1 = loadSAddrU4(ap, aoff + 16u);
                            sc_raw = loadSAddrU32(isR ? rScBase : pScBase, ab * 4u);
                        }
                        else
                        {
                            d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                        }
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, br = lw >> 5, ni = lw & 31;
                        const std::uint32_t wb = static_cast<std::uint32_t>(blk) * static_cast<std::uint32_t>(nCols) +
                            (static_cast<std::uint32_t>(br) * static_cast<std::uint32_t>(uH) + static_cast<std::uint32_t>(colBaseH) + static_cast<std::uint32_t>(ni));
                        const std::uint32_t woff = wb * 32u;
                        const auto *wp = readfirstlanePtr(inv.hc_up.quantised.payload);
                        d0 = loadSAddrU4(wp, woff);
                        d1 = loadSAddrU4(wp, woff + 16u);
                        sc_raw = loadSAddrU16(readfirstlanePtr(inv.hc_up.quantised.scales), wb * 2u);
                    }
                };
                auto stage = [&](int buf) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        const int mi = t & 31;
                        const int isR = (t >= 32) ? 2 : 0;
                        const int dw_idx = ((mi >> 1) << 2) + isR + (mi & 1);
                        auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up4.sPR[buf]);
                        auto *dstS = reinterpret_cast<float *>(smem.hc_up4.sPRS[buf]);
                        dst[0][dw_idx] = static_cast<int32_t>(d0.x);
                        dst[1][dw_idx] = static_cast<int32_t>(d0.y);
                        dst[2][dw_idx] = static_cast<int32_t>(d0.z);
                        dst[3][dw_idx] = static_cast<int32_t>(d0.w);
                        dst[4][dw_idx] = static_cast<int32_t>(d1.x);
                        dst[5][dw_idx] = static_cast<int32_t>(d1.y);
                        dst[6][dw_idx] = static_cast<int32_t>(d1.z);
                        dst[7][dw_idx] = static_cast<int32_t>(d1.w);
                        dstS[dw_idx] = __uint_as_float(sc_raw);
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, br = lw >> 5, ni = lw & 31;
                        auto *dst = reinterpret_cast<int32_t (*)[32]>(smem.hc_up4.sW[buf][br]);
                        auto *dstS = reinterpret_cast<uint16_t *>(smem.hc_up4.sWS[buf][br]);
                        dst[0][ni] = static_cast<int32_t>(d0.x);
                        dst[1][ni] = static_cast<int32_t>(d0.y);
                        dst[2][ni] = static_cast<int32_t>(d0.z);
                        dst[3][ni] = static_cast<int32_t>(d0.w);
                        dst[4][ni] = static_cast<int32_t>(d1.x);
                        dst[5][ni] = static_cast<int32_t>(d1.y);
                        dst[6][ni] = static_cast<int32_t>(d1.z);
                        dst[7][ni] = static_cast<int32_t>(d1.w);
                        dstS[ni] = static_cast<uint16_t>(sc_raw);
                    }
                };

                float sum[4][2][2]{};
                if (uBpr > 0u)
                {
                    issue(0u);
                    stage(0);
                    __syncthreads();
                }
                int cur = 0;

                #pragma unroll 1
                for (unsigned blk = 0u; blk < uBpr; ++blk)
                {
                    if (blk + 1u < uBpr) issue(blk + 1u);
                    {
                        const int ctid = freshTid();
                        const int localRow2 = ctid >> 4;
                        const int localCol2 = ctid & 15;
                        const float4 prs4 = smem.hc_up4.sPRS[cur][localRow2];
                        const float pf[2] = {prs4.x, prs4.y};
                        const float rf[2] = {prs4.z, prs4.w};
                        #pragma unroll
                        for (int bp = 0; bp < 4; bp += 2)
                        {
                            int d0p[2][2]{}, d0r[2][2]{}, d1p[2][2]{}, d1r[2][2]{};
                            #pragma unroll 4
                            for (int word = 0; word < Words; ++word)
                            {
                                const int4 prv = smem.hc_up4.sPR[cur][word][localRow2];
                                const int2 w0 = smem.hc_up4.sW[cur][bp][word][localCol2];
                                const int2 w1 = smem.hc_up4.sW[cur][bp + 1][word][localCol2];
                                const int pa[2] = {prv.x, prv.y};
                                const int ra[2] = {prv.z, prv.w};
                                const int w0a[2] = {w0.x, w0.y};
                                const int w1a[2] = {w1.x, w1.y};
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        d0p[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], d0p[r][c]);
                                        d0r[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], d0r[r][c]);
                                        d1p[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], d1p[r][c]);
                                        d1r[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], d1r[r][c]);
                                    }
                            }
                            const float2 wf0 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp][localCol2]));
                            const float2 wf1 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp + 1][localCol2]));
                            const float w0f[2] = {wf0.x, wf0.y};
                            const float w1f[2] = {wf1.x, wf1.y};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 2; ++c)
                                {
                                    sum[bp][r][c] = fmaf(w0f[c], fmaf(pf[r], static_cast<float>(d0p[r][c]), rf[r] * static_cast<float>(d0r[r][c])), sum[bp][r][c]);
                                    sum[bp + 1][r][c] = fmaf(w1f[c], fmaf(pf[r], static_cast<float>(d1p[r][c]), rf[r] * static_cast<float>(d1r[r][c])), sum[bp + 1][r][c]);
                                }
                        }
                    }
                    if (blk + 1u < uBpr) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                // Inline 4-branch ResidualRead + SingleQ8(mixed) in exact 0->1->2->3 order (zero sMix LDS!)
                {
                    const int etid = freshTid();
                    const int localRow = (etid >> 4) * 2;
                    const int localCol = (etid & 15) * 2;
                    const unsigned gc_h = colBaseH + static_cast<unsigned>(localCol);
                    const float2 gv0 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(0) * uH + gc_h);
                    const float2 gv1 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(1) * uH + gc_h);
                    const float2 gv2 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(2) * uH + gc_h);
                    const float2 gv3 = *reinterpret_cast<const float2 *>(inv.norm_gain + static_cast<std::size_t>(3) * uH + gc_h);
                    const std::size_t q_i2 = static_cast<std::size_t>(gc_h >> 1);
                    const std::size_t q_blk = static_cast<std::size_t>(gc_h >> 5);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                        if (mFull || gr < uLive)
                        {
                            const std::size_t bt0 = static_cast<std::size_t>(gr) * 4u;
                            float2 acc = make_float2(0.0f, 0.0f);
                            auto addBr = [&](unsigned br, const float2 &gv, float s0, float s1) __attribute__((always_inline)) {
                                const float2 tv = *reinterpret_cast<const float2 *>(inv.trunk_out + (bt0 + br) * uH + gc_h);
                                const float ir = inv_rms_buf[bt0 + br];
                                acc.x = appendReadBranch0ULP(acc.x, s0, qwen4exp::branch_norm_native::normalizedElement(tv.x, ir, gv.x));
                                acc.y = appendReadBranch0ULP(acc.y, s1, qwen4exp::branch_norm_native::normalizedElement(tv.y, ir, gv.y));
                            };
                            addBr(0u, gv0, sum[0][r][0], sum[0][r][1]);
                            addBr(1u, gv1, sum[1][r][0], sum[1][r][1]);
                            addBr(2u, gv2, sum[2][r][0], sum[2][r][1]);
                            addBr(3u, gv3, sum[3][r][0], sum[3][r][1]);
                            const float2 mv = make_float2(acc.x * 0.25f, acc.y * 0.25f);
                            const std::size_t out_base = static_cast<std::size_t>(gr) * uH;
                            *reinterpret_cast<float2 *>(inv.mixed_out + out_base + gc_h) = mv;
                            quantizeFloat2Group16(mv, reinterpret_cast<std::uint16_t *>(mixed_q8 + out_base),
                                mixed_scales + (out_base >> 5), q_i2, q_blk);
                        }
                    }
                }
                __syncthreads();
            }
            return true;
        }

        // Fast Q8_0 32x64 2-branch fused HC_Up + ResidualRead + Q8_0 (0B spills, 0-ULP exact!)
        constexpr int Rows = 32, Cols = 64, Words = 8;
        const unsigned uH = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(H));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
        const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
        const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uLive + Rows - 1u) >> 5);
        const unsigned colTilesH = __builtin_amdgcn_readfirstlane(uH >> 6);
        const unsigned totalTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTilesH);

        #pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < totalTiles; tile += gridDim.x)
        {
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % rowTiles) * Rows);
            const unsigned colBaseH = __builtin_amdgcn_readfirstlane((tile / rowTiles) * Cols);
            const bool mFull = (rowBase + Rows <= uLive);

            #pragma unroll 1
            for (unsigned bp_br = 0u; bp_br < 4u; bp_br += 2u)
            {
                const unsigned cb0 = __builtin_amdgcn_readfirstlane(bp_br * uH + colBaseH);
                const unsigned cb1 = __builtin_amdgcn_readfirstlane((bp_br + 1u) * uH + colBaseH);
                uint4 d0{}, d1{};
                unsigned sc_raw = 0u;
                auto issue = [&](unsigned blk) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        if (t < 32)
                        {
                            const unsigned gm = rowBase + static_cast<unsigned>(t);
                            if (mFull)
                            {
                                const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                                const std::uint32_t aoff = ab * 32u;
                                d0 = loadSAddrU4(readfirstlanePtr(pBase), aoff);
                                d1 = loadSAddrU4(readfirstlanePtr(pBase), aoff + 16u);
                                sc_raw = loadSAddrU32(readfirstlanePtr(pScBase), ab * 4u);
                            }
                            else if (gm < uLive)
                            {
                                const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                                const std::uint32_t aoff = ab * 32u;
                                d0 = loadSAddrU4(readfirstlanePtr(pBase), aoff);
                                d1 = loadSAddrU4(readfirstlanePtr(pBase), aoff + 16u);
                                sc_raw = loadSAddrU32(readfirstlanePtr(pScBase), ab * 4u);
                            }
                            else
                            {
                                d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                            }
                        }
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, bi = lw >> 6, ni = lw & 63;
                        const std::uint32_t w_blk = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(blk)) * static_cast<std::uint32_t>(nCols);
                        const std::uint32_t wb = w_blk + static_cast<std::uint32_t>((bi ? cb1 : cb0) + static_cast<unsigned>(ni));
                        const std::uint32_t woff = wb * 32u;
                        const auto *wp = readfirstlanePtr(inv.hc_up.quantised.payload);
                        d0 = loadSAddrU4(wp, woff);
                        d1 = loadSAddrU4(wp, woff + 16u);
                        sc_raw = loadSAddrU16(readfirstlanePtr(inv.hc_up.quantised.scales), wb * 2u);
                    }
                    else if (t < 224)
                    {
                        const int mi = t - 192;
                        const unsigned gm = rowBase + static_cast<unsigned>(mi);
                        if (mFull)
                        {
                            const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                            const std::uint32_t aoff = ab * 32u;
                            d0 = loadSAddrU4(readfirstlanePtr(rBase), aoff);
                            d1 = loadSAddrU4(readfirstlanePtr(rBase), aoff + 16u);
                            sc_raw = loadSAddrU32(readfirstlanePtr(rScBase), ab * 4u);
                        }
                        else if (gm < uLive)
                        {
                            const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                            const std::uint32_t aoff = ab * 32u;
                            d0 = loadSAddrU4(readfirstlanePtr(rBase), aoff);
                            d1 = loadSAddrU4(readfirstlanePtr(rBase), aoff + 16u);
                            sc_raw = loadSAddrU32(readfirstlanePtr(rScBase), ab * 4u);
                        }
                        else
                        {
                            d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                        }
                    }
                };
                auto stage = [&](int buf) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        if (t < 32)
                        {
                            const int dw_idx = ((t >> 1) << 2) + (t & 1);
                            auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up.sPR[buf]);
                            auto *dstS = reinterpret_cast<float *>(smem.hc_up.sPRS[buf]);
                            dst[0][dw_idx] = static_cast<int32_t>(d0.x);
                            dst[1][dw_idx] = static_cast<int32_t>(d0.y);
                            dst[2][dw_idx] = static_cast<int32_t>(d0.z);
                            dst[3][dw_idx] = static_cast<int32_t>(d0.w);
                            dst[4][dw_idx] = static_cast<int32_t>(d1.x);
                            dst[5][dw_idx] = static_cast<int32_t>(d1.y);
                            dst[6][dw_idx] = static_cast<int32_t>(d1.z);
                            dst[7][dw_idx] = static_cast<int32_t>(d1.w);
                            dstS[dw_idx] = __uint_as_float(sc_raw);
                        }
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, bi = lw >> 6, ni = lw & 63;
                        auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up.sW[buf][bi]);
                        auto *dstS = reinterpret_cast<uint16_t *>(smem.hc_up.sWS[buf][bi]);
                        dst[0][ni] = static_cast<int32_t>(d0.x);
                        dst[1][ni] = static_cast<int32_t>(d0.y);
                        dst[2][ni] = static_cast<int32_t>(d0.z);
                        dst[3][ni] = static_cast<int32_t>(d0.w);
                        dst[4][ni] = static_cast<int32_t>(d1.x);
                        dst[5][ni] = static_cast<int32_t>(d1.y);
                        dst[6][ni] = static_cast<int32_t>(d1.z);
                        dst[7][ni] = static_cast<int32_t>(d1.w);
                        dstS[ni] = static_cast<uint16_t>(sc_raw);
                    }
                    else if (t < 224)
                    {
                        const int mi = t - 192;
                        const int dw_idx = ((mi >> 1) << 2) + 2 + (mi & 1);
                        auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up.sPR[buf]);
                        auto *dstS = reinterpret_cast<float *>(smem.hc_up.sPRS[buf]);
                        dst[0][dw_idx] = static_cast<int32_t>(d0.x);
                        dst[1][dw_idx] = static_cast<int32_t>(d0.y);
                        dst[2][dw_idx] = static_cast<int32_t>(d0.z);
                        dst[3][dw_idx] = static_cast<int32_t>(d0.w);
                        dst[4][dw_idx] = static_cast<int32_t>(d1.x);
                        dst[5][dw_idx] = static_cast<int32_t>(d1.y);
                        dst[6][dw_idx] = static_cast<int32_t>(d1.z);
                        dst[7][dw_idx] = static_cast<int32_t>(d1.w);
                        dstS[dw_idx] = __uint_as_float(sc_raw);
                    }
                };

                float sum0[2][4]{}, sum1[2][4]{};
                if (uBpr > 0u)
                {
                    issue(0u);
                    stage(0);
                    __syncthreads();
                }
                int cur = 0;

                #pragma unroll 1
                for (unsigned blk = 0u; blk < uBpr; ++blk)
                {
                    if (blk + 1u < uBpr) issue(blk + 1u);
                    {
                        const int ctid = freshTid();
                        const int localRow2 = ctid >> 4;
                        const int localCol4 = ctid & 15;
                        int d0p[2][4], d0r[2][4], d1p[2][4], d1r[2][4];
                        {
                            const int4 prv = smem.hc_up.sPR[cur][0][localRow2];
                            const int4 wv0 = smem.hc_up.sW[cur][0][0][localCol4];
                            const int4 wv1 = smem.hc_up.sW[cur][1][0][localCol4];
                            const int pa[2] = {prv.x, prv.y}, ra[2] = {prv.z, prv.w};
                            const int w0a[4] = {wv0.x, wv0.y, wv0.z, wv0.w}, w1a[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d0p[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], 0);
                                    d0r[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], 0);
                                }
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d1p[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], 0);
                                    d1r[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], 0);
                                }
                        }
                        #pragma unroll 1
                        for (int word = 1; word < Words; ++word)
                        {
                            const int4 prv = smem.hc_up.sPR[cur][word][localRow2];
                            const int4 wv0 = smem.hc_up.sW[cur][0][word][localCol4];
                            const int4 wv1 = smem.hc_up.sW[cur][1][word][localCol4];
                            const int pa[2] = {prv.x, prv.y}, ra[2] = {prv.z, prv.w};
                            const int w0a[4] = {wv0.x, wv0.y, wv0.z, wv0.w}, w1a[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d0p[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], d0p[r][c]);
                                    d0r[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], d0r[r][c]);
                                }
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d1p[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], d1p[r][c]);
                                    d1r[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], d1r[r][c]);
                                }
                        }
                        const float4 prs4 = smem.hc_up.sPRS[cur][localRow2];
                        const uint2 ws0u = smem.hc_up.sWS[cur][0][localCol4];
                        const uint2 ws1u = smem.hc_up.sWS[cur][1][localCol4];
                        const float2 ws0a = __half22float2(__builtin_bit_cast(half2, ws0u.x));
                        const float2 ws0b = __half22float2(__builtin_bit_cast(half2, ws0u.y));
                        const float2 ws1a = __half22float2(__builtin_bit_cast(half2, ws1u.x));
                        const float2 ws1b = __half22float2(__builtin_bit_cast(half2, ws1u.y));
                        const float pf[2] = {prs4.x, prs4.y};
                        const float rf[2] = {prs4.z, prs4.w};
                        const float wf0[4] = {ws0a.x, ws0a.y, ws0b.x, ws0b.y};
                        const float wf1[4] = {ws1a.x, ws1a.y, ws1b.x, ws1b.y};
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                sum0[r][c] = fmaf(wf0[c], fmaf(pf[r], static_cast<float>(d0p[r][c]), rf[r] * static_cast<float>(d0r[r][c])), sum0[r][c]);
                                sum1[r][c] = fmaf(wf1[c], fmaf(pf[r], static_cast<float>(d1p[r][c]), rf[r] * static_cast<float>(d1r[r][c])), sum1[r][c]);
                            }
                    }
                    if (blk + 1u < uBpr) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                // Inline ResidualRead accumulation for branches `bp_br` then `bp_br + 1` (0-ULP exact order!)
                {
                    const int etid = freshTid();
                    const int localRow = (etid >> 4) * 2;
                    const int localCol = (etid & 15) * 4;
                    const unsigned gc_h = colBaseH + static_cast<unsigned>(localCol);
                    const float4 gv0 = *reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(bp_br) * uH + gc_h);
                    const float4 gv1 = *reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(bp_br + 1u) * uH + gc_h);
                    const std::size_t q_i = static_cast<std::size_t>(gc_h >> 2);
                    const std::size_t q_blk = static_cast<std::size_t>(gc_h >> 5);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                        if (mFull || gr < uLive)
                        {
                            using f32x4 = float __attribute__((ext_vector_type(4)));
                            float4 acc = (bp_br == 0u) ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : smem.hc_up.sMix[r][etid];
                            const std::size_t bt0 = static_cast<std::size_t>(gr) * 4u + bp_br;
                            float4 tv0, tv1;
                            if (uLive > 128u)
                            {
                                const f32x4 raw0 = __builtin_nontemporal_load(
                                    reinterpret_cast<const f32x4 *>(inv.trunk_out + bt0 * uH + gc_h));
                                const f32x4 raw1 = __builtin_nontemporal_load(
                                    reinterpret_cast<const f32x4 *>(inv.trunk_out + (bt0 + 1u) * uH + gc_h));
                                tv0 = make_float4(raw0[0], raw0[1], raw0[2], raw0[3]);
                                tv1 = make_float4(raw1[0], raw1[1], raw1[2], raw1[3]);
                            }
                            else
                            {
                                tv0 = *reinterpret_cast<const float4 *>(inv.trunk_out + bt0 * uH + gc_h);
                                tv1 = *reinterpret_cast<const float4 *>(inv.trunk_out + (bt0 + 1u) * uH + gc_h);
                            }
                            const float2 ir01 = *reinterpret_cast<const float2 *>(inv_rms_buf + bt0);
                            acc.x = appendReadBranch0ULP(acc.x, sum0[r][0], qwen4exp::branch_norm_native::normalizedElement(tv0.x, ir01.x, gv0.x));
                            acc.y = appendReadBranch0ULP(acc.y, sum0[r][1], qwen4exp::branch_norm_native::normalizedElement(tv0.y, ir01.x, gv0.y));
                            acc.z = appendReadBranch0ULP(acc.z, sum0[r][2], qwen4exp::branch_norm_native::normalizedElement(tv0.z, ir01.x, gv0.z));
                            acc.w = appendReadBranch0ULP(acc.w, sum0[r][3], qwen4exp::branch_norm_native::normalizedElement(tv0.w, ir01.x, gv0.w));
                            acc.x = appendReadBranch0ULP(acc.x, sum1[r][0], qwen4exp::branch_norm_native::normalizedElement(tv1.x, ir01.y, gv1.x));
                            acc.y = appendReadBranch0ULP(acc.y, sum1[r][1], qwen4exp::branch_norm_native::normalizedElement(tv1.y, ir01.y, gv1.y));
                            acc.z = appendReadBranch0ULP(acc.z, sum1[r][2], qwen4exp::branch_norm_native::normalizedElement(tv1.z, ir01.y, gv1.z));
                            acc.w = appendReadBranch0ULP(acc.w, sum1[r][3], qwen4exp::branch_norm_native::normalizedElement(tv1.w, ir01.y, gv1.w));

                            if (bp_br == 0u)
                            {
                                smem.hc_up.sMix[r][etid] = acc;
                            }
                            else
                            {
                                const float4 mv = make_float4(acc.x * 0.25f, acc.y * 0.25f, acc.z * 0.25f, acc.w * 0.25f);
                                const std::size_t out_base = static_cast<std::size_t>(gr) * uH;
                                if (uLive > 128u)
                                {
                                    __builtin_nontemporal_store(
                                        f32x4{mv.x, mv.y, mv.z, mv.w},
                                        reinterpret_cast<f32x4 *>(inv.mixed_out + out_base + gc_h));
                                }
                                else
                                {
                                    *reinterpret_cast<float4 *>(inv.mixed_out + out_base + gc_h) = mv;
                                }
                                auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + out_base);
                                float *sc_out = mixed_scales + (out_base >> 5);
                                quantizeFloat4Group8(mv, q8_u32, sc_out, q_i, q_blk);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        return true;
    }

    // =========================================================================
    // Phase 3b: Fused ResidualRead + SingleQ8(mixed) (1-CTA/row, zero 64-bit div!)
    // =========================================================================
    __device__ __forceinline__ void phase3bResidualReadQ8(
        const PrefillGDNInvocation &inv,
        int live_rows,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales)
    {
        using f32x4 = float __attribute__((ext_vector_type(4)));
        const int tid = freshTid();
        const int H = inv.hidden;
        const int vh = H >> 2;
        const int n_iters = (vh + kThreads - 1) / kThreads;

        #pragma unroll 1
        for (int row = static_cast<int>(blockIdx.x); row < live_rows; row += static_cast<int>(gridDim.x))
        {
            const std::size_t base4 = static_cast<std::size_t>(row) * 4u * static_cast<std::size_t>(H);
            const auto *logits4 = reinterpret_cast<const float4 *>(inv.read_logits_out + base4);
            const auto *norm4 = reinterpret_cast<const float4 *>(inv.normalized_out + base4);
            const std::size_t out_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
            auto *out4 = reinterpret_cast<f32x4 *>(inv.mixed_out + out_base);
            auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + out_base);
            float *sc_out = mixed_scales + (out_base >> 5);

            #pragma unroll 1
            for (int it = 0; it < n_iters; ++it)
            {
                const int i = it * kThreads + tid;
                if (i < vh)
                {
                    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b)
                    {
                        const float4 g = logits4[i + b * vh];
                        const float4 n = norm4[i + b * vh];
                        s.x = appendReadBranch0ULP(s.x, g.x, n.x);
                        s.y = appendReadBranch0ULP(s.y, g.y, n.y);
                        s.z = appendReadBranch0ULP(s.z, g.z, n.z);
                        s.w = appendReadBranch0ULP(s.w, g.w, n.w);
                    }
                    const float4 val = make_float4(s.x * 0.25f, s.y * 0.25f, s.z * 0.25f, s.w * 0.25f);
                    __builtin_nontemporal_store(f32x4{val.x, val.y, val.z, val.w}, &out4[i]);
                    quantizeFloat4Group8(val, q8_u32, sc_out, static_cast<std::size_t>(i), static_cast<std::size_t>(i >> 3));
                }
            }
        }
    }

    // =========================================================================
    // Phase 5a: Sliding-Window Causal ShortConv1d (k=4) + SiLU (float2 coalesced!)
    // =========================================================================
    __device__ __forceinline__ void phase5aShortConv(
        const PrefillGDNInvocation &inv,
        int live_rows)
    {
        const int channels = inv.w_qkv.n;
        const int tid = static_cast<int>(threadIdx.x);
        const int ch_tiles = (channels + kThreads - 1) / kThreads;
        const int target_chunks = max(1, static_cast<int>(gridDim.x) / ch_tiles);
        const int t_chunk = max(16, (live_rows + target_chunks - 1) / target_chunks);
        const int t_chunks = (live_rows + t_chunk - 1) / t_chunk;
        const int total_tasks = ch_tiles * t_chunks;

        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int ct = task % ch_tiles;
            const int tc = task / ch_tiles;
            const int ch = ct * kThreads + tid;
            if (ch >= channels) continue;
            const int t0 = tc * t_chunk;
            const int live_end = min(t0 + t_chunk, live_rows);

            if (t0 < live_end)
            {
                const float4 w = *reinterpret_cast<const float4 *>(inv.conv_weight + static_cast<std::size_t>(ch) * 4u);
                const float b = inv.conv_bias ? inv.conv_bias[ch] : 0.0f;
                float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
                if (t0 >= 3)
                {
                    h0 = inv.qkv_out[static_cast<std::size_t>(t0 - 3) * channels + ch];
                    h1 = inv.qkv_out[static_cast<std::size_t>(t0 - 2) * channels + ch];
                    h2 = inv.qkv_out[static_cast<std::size_t>(t0 - 1) * channels + ch];
                }
                else
                {
                    const std::size_t sb = static_cast<std::size_t>(ch) * 3u;
                    h0 = (t0 == 0) ? inv.conv_state[sb + 0u] : ((t0 == 1) ? inv.conv_state[sb + 1u] : inv.conv_state[sb + 2u]);
                    h1 = (t0 == 0) ? inv.conv_state[sb + 1u] : ((t0 == 1) ? inv.conv_state[sb + 2u] : inv.qkv_out[ch]);
                    h2 = (t0 == 0) ? inv.conv_state[sb + 2u] : inv.qkv_out[static_cast<std::size_t>(t0 - 1) * channels + ch];
                }
                auto emit = [&](int t, float x) __attribute__((always_inline)) {
                    float sum = 0.0f;
                    sum += h0 * w.x;
                    sum += h1 * w.y;
                    sum += h2 * w.z;
                    sum += x * w.w;
                    if (inv.conv_bias) sum += b;
                    inv.gdn_recurrence_in[static_cast<std::size_t>(t) * channels + ch] = sum / (1.0f + __expf(-sum));
                    h0 = h1; h1 = h2; h2 = x;
                };
                int t = t0;
                for (; t + 3 < live_end; t += 4)
                {
                    const float x0 = inv.qkv_out[static_cast<std::size_t>(t + 0) * channels + ch];
                    const float x1 = inv.qkv_out[static_cast<std::size_t>(t + 1) * channels + ch];
                    const float x2 = inv.qkv_out[static_cast<std::size_t>(t + 2) * channels + ch];
                    const float x3 = inv.qkv_out[static_cast<std::size_t>(t + 3) * channels + ch];
                    emit(t + 0, x0);
                    emit(t + 1, x1);
                    emit(t + 2, x2);
                    emit(t + 3, x3);
                }
                for (; t < live_end; ++t)
                {
                    emit(t, inv.qkv_out[static_cast<std::size_t>(t) * channels + ch]);
                }
            }
        }
    }

    // =========================================================================
    // Phase 5b: Update conv_state (3 tail frames) + Compact Q_norm / K_norm (n_k_heads!)
    // =========================================================================
    __device__ __forceinline__ void phase5bConvStateAndCompactQK(
        const PrefillGDNInvocation &inv,
        int live_rows,
        float *__restrict__ q_norm,
        float *__restrict__ k_norm)
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int channels = inv.w_qkv.n;
        // Part 1: update conv_state[ch, 0..2] from tail of qkv_out + prior conv_state
        if (live_rows > 0)
        {
            const int ch_tiles = (channels + kThreads - 1) / kThreads;
            for (int ct = static_cast<int>(blockIdx.x); ct < ch_tiles; ct += static_cast<int>(gridDim.x))
            {
                const int ch = ct * kThreads + tid;
                if (ch >= channels) continue;
                const std::size_t sb = static_cast<std::size_t>(ch) * 3u;
                float n0, n1, n2;
                if (live_rows >= 3)
                {
                    n0 = inv.qkv_out[static_cast<std::size_t>(live_rows - 3) * channels + ch];
                    n1 = inv.qkv_out[static_cast<std::size_t>(live_rows - 2) * channels + ch];
                    n2 = inv.qkv_out[static_cast<std::size_t>(live_rows - 1) * channels + ch];
                }
                else if (live_rows == 2)
                {
                    n0 = inv.conv_state[sb + 2u];
                    n1 = inv.qkv_out[ch];
                    n2 = inv.qkv_out[static_cast<std::size_t>(channels) + ch];
                }
                else
                {
                    n0 = inv.conv_state[sb + 1u];
                    n1 = inv.conv_state[sb + 2u];
                    n2 = inv.qkv_out[ch];
                }
                inv.conv_state[sb + 0u] = n0;
                inv.conv_state[sb + 1u] = n1;
                inv.conv_state[sb + 2u] = n2;
            }
        }

        // Part 2: Compact Q_norm & K_norm for n_k_heads (3x smaller than expanded n_v_heads!)
        // 256 threads = 8 subgroups of 32 -> each subgroup normalizes ONE 128-dim head (4 elems/lane)!
        const int qk_width = inv.n_k_heads * 128;
        const int total_heads = live_rows * inv.n_k_heads;
        const int total_ctas = (total_heads + 7) / 8;
        const int sg = tid >> 5;
        const int lane = tid & 31;

        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int hi = c * 8 + sg;
            if (hi >= total_heads) continue;
            const int row = hi / inv.n_k_heads;
            const int kh = hi - row * inv.n_k_heads;
            const std::size_t src_row = static_cast<std::size_t>(row) * channels;
            const std::size_t sq_base = src_row + static_cast<std::size_t>(kh) * 128u;
            const std::size_t sk_base = src_row + static_cast<std::size_t>(qk_width) + static_cast<std::size_t>(kh) * 128u;
            const float4 qv = *reinterpret_cast<const float4 *>(inv.gdn_recurrence_in + sq_base + lane * 4);
            const float4 kv = *reinterpret_cast<const float4 *>(inv.gdn_recurrence_in + sk_base + lane * 4);
            float q_inv = rsqrtf(128.0f);
            float k_inv = 1.0f;
            if (inv.use_qk_l2norm)
            {
                float qs = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
                float ks = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
                qs += shflXor32(qs, 16); qs += shflXor32(qs, 8); qs += shflXor32(qs, 4); qs += shflXor32(qs, 2); qs += shflXor32(qs, 1);
                ks += shflXor32(ks, 16); ks += shflXor32(ks, 8); ks += shflXor32(ks, 4); ks += shflXor32(ks, 2); ks += shflXor32(ks, 1);
                q_inv = rsqrtf(128.0f) / sqrtf(qs + 1e-6f);
                k_inv = 1.0f / sqrtf(ks + 1e-6f);
            }
            const std::size_t dst_base = static_cast<std::size_t>(row) * qk_width + static_cast<std::size_t>(kh) * 128u + lane * 4;
            *reinterpret_cast<float4 *>(q_norm + dst_base) = make_float4(qv.x * q_inv, qv.y * q_inv, qv.z * q_inv, qv.w * q_inv);
            *reinterpret_cast<float4 *>(k_norm + dst_base) = make_float4(kv.x * k_inv, kv.y * k_inv, kv.z * k_inv, kv.w * k_inv);
        }
    }

    // =========================================================================
    // Phase 6a0 (Long, live_rows >= 192): Joint 1-Wave 32x32 Lower-Tri FP32 Gram (KKT + QKT)
    //   Computes BOTH KKT and QKT per 32x32 lower-tri tile (96 <= 180 tiles = 1 wave!),
    //   halving K_compact reads and eliminating the 12-tile Wave-2 straggler (0-ULP exact!).
    // =========================================================================
    __device__ __forceinline__ void phase6a0WYGram(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        const float *__restrict__ Q_compact,
        const float *__restrict__ K_compact,
        float *__restrict__ gram_scratch)
    {
        constexpr int C = kWyChunk, DK = 128, BK = 16;
        const int tid = freshTid();
        const int nc = __builtin_amdgcn_readfirstlane((live_rows + C - 1) / C);
        const int nk = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int qk_stride = __builtin_amdgcn_readfirstlane(nk * DK);
        const int total_pairs = __builtin_amdgcn_readfirstlane(nk * nc);
        const int total_tasks = __builtin_amdgcn_readfirstlane(total_pairs * 3); // 3 32x32 lower-tri tiles -> 96 <= 180 = 1 wave!
        const int li = (tid >> 4) * 2;
        const int lj = (tid & 15) * 2;

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int tri = __builtin_amdgcn_readfirstlane(task % 3); // 0=(0,0), 1=(1,0), 2=(1,1)
            const int row_off = (tri == 0) ? 0 : 32;
            const int col_off = (tri == 2) ? 32 : 0;
            const bool is_diag = (tri != 1);
            const int pair = __builtin_amdgcn_readfirstlane(task / 3);
            const int kh = __builtin_amdgcn_readfirstlane(pair % nk);
            const int cid = __builtin_amdgcn_readfirstlane(pair / nk);
            const int t0 = __builtin_amdgcn_readfirstlane(cid * C);
            const int clen = __builtin_amdgcn_readfirstlane(min(C, live_rows - t0));
            if (row_off >= clen) continue;

            const bool active_tri = (row_off + li < clen) && (!is_diag || lj <= li + 1);

            auto loadTile = [&](int kb, float2 &vq, float2 &vk, float2 &vb) __attribute__((always_inline)) {
                const int r = tid >> 3, k2 = (tid & 7) * 2;
                const int gra = row_off + r;
                if (gra < clen)
                {
                    const std::size_t off_a = static_cast<std::size_t>(t0 + gra) * qk_stride + static_cast<std::size_t>(kh) * DK + kb + k2;
                    vq = *reinterpret_cast<const float2 *>(Q_compact + off_a);
                    vk = *reinterpret_cast<const float2 *>(K_compact + off_a);
                }
                else
                {
                    vq = make_float2(0.0f, 0.0f);
                    vk = make_float2(0.0f, 0.0f);
                }
                if (!is_diag)
                {
                    const int grb = col_off + r;
                    if (grb < clen)
                    {
                        const std::size_t off_b = static_cast<std::size_t>(t0 + grb) * qk_stride + static_cast<std::size_t>(kh) * DK + kb + k2;
                        vb = *reinterpret_cast<const float2 *>(K_compact + off_b);
                    }
                    else
                    {
                        vb = make_float2(0.0f, 0.0f);
                    }
                }
            };
            auto stageTile = [&](int buf, float2 vq, float2 vk, float2 vb) __attribute__((always_inline)) {
                const int r = tid >> 3, k2 = (tid & 7) * 2;
                smem.wy_gram32.sQ[buf][k2 + 0][r] = vq.x; smem.wy_gram32.sQ[buf][k2 + 1][r] = vq.y;
                smem.wy_gram32.sK[buf][k2 + 0][r] = vk.x; smem.wy_gram32.sK[buf][k2 + 1][r] = vk.y;
                if (!is_diag)
                {
                    smem.wy_gram32.sB[buf][k2 + 0][r] = vb.x; smem.wy_gram32.sB[buf][k2 + 1][r] = vb.y;
                }
            };

            float ak[2][2]{}, aq[2][2]{};
            float2 pq{}, pk{}, pb{};
            loadTile(0, pq, pk, pb);
            stageTile(0, pq, pk, pb);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int kb = 0; kb < DK; kb += BK)
            {
                if (kb + BK < DK) loadTile(kb + BK, pq, pk, pb);
                if (active_tri)
                {
                    #pragma unroll 4
                    for (int k = 0; k < BK; ++k)
                    {
                        const float2 b2 = *reinterpret_cast<const float2 *>(
                            is_diag ? &smem.wy_gram32.sK[cur][k][lj] : &smem.wy_gram32.sB[cur][k][lj]);
                        const float2 k2v = *reinterpret_cast<const float2 *>(&smem.wy_gram32.sK[cur][k][li]);
                        const float2 q2v = *reinterpret_cast<const float2 *>(&smem.wy_gram32.sQ[cur][k][li]);
                        ak[0][0] = fmaf(k2v.x, b2.x, ak[0][0]); ak[0][1] = fmaf(k2v.x, b2.y, ak[0][1]);
                        ak[1][0] = fmaf(k2v.y, b2.x, ak[1][0]); ak[1][1] = fmaf(k2v.y, b2.y, ak[1][1]);
                        aq[0][0] = fmaf(q2v.x, b2.x, aq[0][0]); aq[0][1] = fmaf(q2v.x, b2.y, aq[0][1]);
                        aq[1][0] = fmaf(q2v.y, b2.x, aq[1][0]); aq[1][1] = fmaf(q2v.y, b2.y, aq[1][1]);
                    }
                }
                if (kb + BK < DK) { cur ^= 1; stageTile(cur, pq, pk, pb); __syncthreads(); }
            }

            float *dst_k = gram_scratch + static_cast<std::size_t>(pair) * (C * C);
            float *dst_q = gram_scratch + static_cast<std::size_t>(total_pairs + pair) * (C * C);
            *reinterpret_cast<float2 *>(dst_k + (row_off + li + 0) * C + col_off + lj) = make_float2(ak[0][0], ak[0][1]);
            *reinterpret_cast<float2 *>(dst_k + (row_off + li + 1) * C + col_off + lj) = make_float2(ak[1][0], ak[1][1]);
            *reinterpret_cast<float2 *>(dst_q + (row_off + li + 0) * C + col_off + lj) = make_float2(aq[0][0], aq[0][1]);
            *reinterpret_cast<float2 *>(dst_q + (row_off + li + 1) * C + col_off + lj) = make_float2(aq[1][0], aq[1][1]);
            __syncthreads();
        }
    }

    // =========================================================================
    // Phase 6a1 (Long, live_rows >= 192): Chunkwise WY Inversion + QKT/G_meta
    //   Computes 64x64 triangular inverse L_inv into wy_sh[ch_total*8192..] and
    //   Beta into wy_sh[ch_total*12288..] so Phase 6a2 materializes W & U0 at
    //   full 180-CTA utilization (384 double-buffered tasks vs 96 sequential!).
    // =========================================================================
    __device__ __forceinline__ void phase6a1WYInv(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        const float *__restrict__ gram_scratch,
        float *__restrict__ L_inv_out,
        float *__restrict__ Beta_out,
        float *__restrict__ QKT_out,
        float *__restrict__ G_meta)
    {
        constexpr int C = kWyChunk;
        const int tid = freshTid();
        const int nc = __builtin_amdgcn_readfirstlane((live_rows + C - 1) / C);
        const int nv = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int nk = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int total_pairs = __builtin_amdgcn_readfirstlane(nk * nc);
        const int total_tasks = __builtin_amdgcn_readfirstlane(nv * nc);

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int h = __builtin_amdgcn_readfirstlane(task % nv);
            const int cid = __builtin_amdgcn_readfirstlane(task / nv);
            const int kh = __builtin_amdgcn_readfirstlane((h + inv.global_v_offset) % nk);
            const int t0 = __builtin_amdgcn_readfirstlane(cid * C);
            const int clen = __builtin_amdgcn_readfirstlane(min(C, live_rows - t0));
            if (clen <= 0) continue;
            const std::size_t ch_idx = static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(cid * nv + h));
            const std::size_t pair_idx = static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(cid * nk + kh));

            if (tid < C)
            {
                float g_val = 0.0f;
                float beta = 0.0f;
                if (tid < clen)
                {
                    const int row = t0 + tid;
                    const float x = inv.a_out[static_cast<std::size_t>(row) * nv + h] + inv.dt_bias[h];
                    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                    g_val = inv.A_log[h] * sp;
                    beta = 1.0f / (1.0f + expf(-inv.b_out[static_cast<std::size_t>(row) * nv + h]));
                }
                smem.wy_prep.sBeta[tid] = beta;
                Beta_out[ch_idx * C + tid] = beta;
#if defined(__GFX9__)
                #pragma unroll
                for (int off = 1; off < C; off <<= 1)
                {
                    const float up = __shfl_up(g_val, off, 64);
                    if (tid >= off) g_val += up;
                }
                const float gend = __shfl(g_val, clen - 1, 64);
                if (tid < clen)
                {
                    smem.wy_prep.sG[tid] = g_val;
                    const float eg = expf(g_val);
                    smem.wy_prep.sExpG[tid] = eg;
                    float *gm = G_meta + ch_idx * kWyGMetaStride;
                    gm[tid] = eg;
                    gm[C + tid] = expf(gend - g_val);
                    if (tid == clen - 1) gm[2 * C] = eg;
                }
#else
                smem.wy_prep.sG[tid] = g_val;
#endif
            }
            __syncthreads();
#if !defined(__GFX9__)
            if (tid == 0)
            {
                float acc = 0.0f;
                for (int i = 0; i < clen; ++i)
                {
                    acc += smem.wy_prep.sG[i];
                    smem.wy_prep.sG[i] = acc;
                    smem.wy_prep.sExpG[i] = expf(acc);
                }
            }
            __syncthreads();
            if (tid < clen)
            {
                float *gm = G_meta + ch_idx * kWyGMetaStride;
                const float gend = smem.wy_prep.sG[clen - 1];
                gm[tid] = smem.wy_prep.sExpG[tid];
                gm[C + tid] = expf(gend - smem.wy_prep.sG[tid]);
                if (tid == clen - 1) gm[2 * C] = smem.wy_prep.sExpG[clen - 1];
            }
            __syncthreads();
#endif

            // Load precomputed K@K^T & Q@K^T (float4!), apply exp(g_i - g_j) and beta[i] in 1 pass
            {
                const int gtid = freshTid();
                const int i0 = (gtid >> 4) * 4;
                const int j0 = (gtid & 15) * 4;
                const float *kkt_src = gram_scratch + pair_idx * (C * C);
                const float *qkt_src = gram_scratch + (static_cast<std::size_t>(total_pairs) + pair_idx) * (C * C);
                float *qkt_dst = QKT_out + ch_idx * (C * C);
                const float gj0 = (j0 + 0 < clen) ? smem.wy_prep.sG[j0 + 0] : 0.0f;
                const float gj1 = (j0 + 1 < clen) ? smem.wy_prep.sG[j0 + 1] : 0.0f;
                const float gj2 = (j0 + 2 < clen) ? smem.wy_prep.sG[j0 + 2] : 0.0f;
                const float gj3 = (j0 + 3 < clen) ? smem.wy_prep.sG[j0 + 3] : 0.0f;
                #pragma unroll
                for (int di = 0; di < 4; ++di)
                {
                    const int i = i0 + di;
                    const float gi = (i < clen) ? smem.wy_prep.sG[i] : 0.0f;
                    const float bi = (i < clen) ? smem.wy_prep.sBeta[i] : 0.0f;
                    float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (i < clen && j0 <= i)
                    {
                        kv = *reinterpret_cast<const float4 *>(kkt_src + i * C + j0);
                        qv = *reinterpret_cast<const float4 *>(qkt_src + i * C + j0);
                    }
                    auto scaleElem = [&](int j, float gj_val, float kv_val, float qv_val) __attribute__((always_inline)) -> float {
                        if (i < clen && j < clen && i >= j)
                        {
                            const float dec = expf(gi - gj_val);
                            smem.wy_prep.sL[i][j] = (i > j) ? (bi * dec * kv_val) : 1.0f;
                            return dec * qv_val;
                        }
                        smem.wy_prep.sL[i][j] = (i == j) ? 1.0f : 0.0f;
                        return 0.0f;
                    };
                    const float qo0 = scaleElem(j0 + 0, gj0, kv.x, qv.x);
                    const float qo1 = scaleElem(j0 + 1, gj1, kv.y, qv.y);
                    const float qo2 = scaleElem(j0 + 2, gj2, kv.z, qv.z);
                    const float qo3 = scaleElem(j0 + 3, gj3, kv.w, qv.w);
                    *reinterpret_cast<float4 *>(qkt_dst + i * C + j0) = make_float4(qo0, qo1, qo2, qo3);
                }
            }
            __syncthreads();

            // Level 1: 4x 16x16 triangular inversion
#if defined(__GFX9__)
            if (tid < 64)
            {
                const int blk = tid >> 4, j = tid & 15, b0 = blk * 16;
                #pragma unroll 1
                for (int i = 1; i < 16; ++i)
                {
                    if (j < i)
                    {
                        float sum = -smem.wy_prep.sL[b0 + i][b0 + j];
                        #pragma unroll 1
                        for (int m = j + 1; m < i; ++m)
                            sum = fmaf(-smem.wy_prep.sL[b0 + i][b0 + m], smem.wy_prep.sL[b0 + m][b0 + j], sum);
                        smem.wy_prep.sL[b0 + i][b0 + j] = sum;
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                }
            }
#else
            {
                const int blk = tid >> 4, j = tid & 15, b0 = blk * 16;
                #pragma unroll 1
                for (int i = 1; i < 16; ++i)
                {
                    if (tid < 64 && j < i)
                    {
                        float sum = -smem.wy_prep.sL[b0 + i][b0 + j];
                        #pragma unroll 1
                        for (int m = j + 1; m < i; ++m)
                            sum = fmaf(-smem.wy_prep.sL[b0 + i][b0 + m], smem.wy_prep.sL[b0 + m][b0 + j], sum);
                        smem.wy_prep.sL[b0 + i][b0 + j] = sum;
                    }
                    __syncthreads();
                }
            }
#endif
            __syncthreads();

            // Level 2: 2x 32x32 inversion (intermediate in upper triangle of sL[0..15][32..63])
            {
                const int blk = tid >> 7, loc = tid & 127;
                const int r0 = loc >> 4, c = loc & 15;
                const int rb = blk * 32 + 16, cb = blk * 32;
                float t0_v = 0.0f, t1_v = 0.0f;
                #pragma unroll 1
                for (int k = 0; k <= r0 + 8; ++k)
                {
                    const float a = smem.wy_prep.sL[rb + k][cb + c];
                    if (k <= r0) t0_v = fmaf(smem.wy_prep.sL[rb + r0][rb + k], a, t0_v);
                    t1_v = fmaf(smem.wy_prep.sL[rb + r0 + 8][rb + k], a, t1_v);
                }
                smem.wy_prep.sL[r0][32 + blk * 16 + c] = t0_v;
                smem.wy_prep.sL[r0 + 8][32 + blk * 16 + c] = t1_v;
                __syncthreads();
                float f0 = 0.0f, f1 = 0.0f;
                #pragma unroll 1
                for (int k = c; k < 16; ++k)
                {
                    const float l = smem.wy_prep.sL[cb + k][cb + c];
                    f0 = fmaf(-smem.wy_prep.sL[r0][32 + blk * 16 + k], l, f0);
                    f1 = fmaf(-smem.wy_prep.sL[r0 + 8][32 + blk * 16 + k], l, f1);
                }
                __syncthreads();
                smem.wy_prep.sL[rb + r0][cb + c] = f0;
                smem.wy_prep.sL[rb + r0 + 8][cb + c] = f1;
                smem.wy_prep.sL[r0][32 + blk * 16 + c] = 0.0f;
                smem.wy_prep.sL[r0 + 8][32 + blk * 16 + c] = 0.0f;
            }
            __syncthreads();

            // Level 3: full 64x64 inversion
            {
                const int r = (tid >> 4) * 2, c = (tid & 15) * 2;
                float t[2][2]{};
                #pragma unroll 1
                for (int k = 0; k <= r + 1; ++k)
                {
                    const float l0 = (k <= r) ? smem.wy_prep.sL[32 + r][32 + k] : 0.0f;
                    const float l1 = smem.wy_prep.sL[32 + r + 1][32 + k];
                    const float a0 = smem.wy_prep.sL[32 + k][c], a1 = smem.wy_prep.sL[32 + k][c + 1];
                    t[0][0] = fmaf(l0, a0, t[0][0]); t[0][1] = fmaf(l0, a1, t[0][1]);
                    t[1][0] = fmaf(l1, a0, t[1][0]); t[1][1] = fmaf(l1, a1, t[1][1]);
                }
                smem.wy_prep.sL[r][32 + c] = t[0][0];     smem.wy_prep.sL[r][32 + c + 1] = t[0][1];
                smem.wy_prep.sL[r + 1][32 + c] = t[1][0]; smem.wy_prep.sL[r + 1][32 + c + 1] = t[1][1];
                __syncthreads();
                float f[2][2]{};
                #pragma unroll 1
                for (int k = c; k < 32; ++k)
                {
                    const float l0 = smem.wy_prep.sL[k][c];
                    const float l1 = (k >= c + 1) ? smem.wy_prep.sL[k][c + 1] : 0.0f;
                    const float tr0 = smem.wy_prep.sL[r][32 + k], tr1 = smem.wy_prep.sL[r + 1][32 + k];
                    f[0][0] = fmaf(-tr0, l0, f[0][0]); f[0][1] = fmaf(-tr0, l1, f[0][1]);
                    f[1][0] = fmaf(-tr1, l0, f[1][0]); f[1][1] = fmaf(-tr1, l1, f[1][1]);
                }
                __syncthreads();
                smem.wy_prep.sL[32 + r][c] = f[0][0];     smem.wy_prep.sL[32 + r][c + 1] = f[0][1];
                smem.wy_prep.sL[32 + r + 1][c] = f[1][0]; smem.wy_prep.sL[32 + r + 1][c + 1] = f[1][1];
                smem.wy_prep.sL[r][32 + c] = 0.0f;        smem.wy_prep.sL[r][32 + c + 1] = 0.0f;
                smem.wy_prep.sL[r + 1][32 + c] = 0.0f;    smem.wy_prep.sL[r + 1][32 + c + 1] = 0.0f;
            }
            __syncthreads();

            // Store L_inv[64][64] (coalesced float4 writes, stays L2-resident for Phase 6a2!)
            float *ldst = L_inv_out + ch_idx * (C * C);
            const int r0 = (tid >> 4) * 4, c0 = (tid & 15) * 4;
            #pragma unroll
            for (int di = 0; di < 4; ++di)
            {
                const int r = r0 + di;
                *reinterpret_cast<float4 *>(ldst + r * C + c0) =
                    make_float4(smem.wy_prep.sL[r][c0 + 0], smem.wy_prep.sL[r][c0 + 1],
                                smem.wy_prep.sL[r][c0 + 2], smem.wy_prep.sL[r][c0 + 3]);
            }
            __syncthreads();
        }
    }

    // =========================================================================
    // Phase 6a2 (Long, live_rows >= 192): Parallel Double-Buffered W & U0 Materialization
    //   384 tasks ({W, U0} x {col 0..63, col 64..127}) across all 180 CTAs with
    //   double-buffered BK=16 float4 loads via smem.wy_out.
    // =========================================================================
    __device__ __forceinline__ void phase6a2WYMat(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        const float *__restrict__ K_compact,
        const float *__restrict__ L_inv_in,
        const float *__restrict__ Beta_in,
        const float *__restrict__ G_meta,
        float *__restrict__ W_out,
        float *__restrict__ U0_out)
    {
        constexpr int C = kWyChunk, DK = 128, DV = 128, BK = 16;
        const int tid = freshTid();
        const int nc = __builtin_amdgcn_readfirstlane((live_rows + C - 1) / C);
        const int nv = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int nk = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int qk_stride = __builtin_amdgcn_readfirstlane(nk * DK);
        const int v_stride = __builtin_amdgcn_readfirstlane(inv.w_qkv.n);
        const int v_col_off = __builtin_amdgcn_readfirstlane(2 * qk_stride);
        const int total_tasks = __builtin_amdgcn_readfirstlane(nv * nc * 4);
        const int r0 = (tid >> 4) * 4, c0 = (tid & 15) * 4;
        const int r4 = r0 >> 2, c4 = c0 >> 2;

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int sub = __builtin_amdgcn_readfirstlane(task & 3);
            const int pass = sub >> 1;          // 0 = W, 1 = U0
            const int col_base = (sub & 1) * 64;
            const int ch = __builtin_amdgcn_readfirstlane(task >> 2);
            const int h = __builtin_amdgcn_readfirstlane(ch % nv);
            const int cid = __builtin_amdgcn_readfirstlane(ch / nv);
            const int kh = __builtin_amdgcn_readfirstlane((h + inv.global_v_offset) % nk);
            const int t0 = __builtin_amdgcn_readfirstlane(cid * C);
            const int clen = __builtin_amdgcn_readfirstlane(min(C, live_rows - t0));
            if (clen <= 0) continue;

            const std::size_t ch_idx = static_cast<std::size_t>(ch);
            const float *lsrc = L_inv_in + ch_idx * (C * C);
            const float *gm = G_meta + ch_idx * kWyGMetaStride;
            const float *bp = Beta_in + ch_idx * C;
            if (tid < C)
                smem.wy_out.sSc[tid] = (tid < clen) ? ((pass == 0) ? (bp[tid] * gm[tid]) : bp[tid]) : 0.0f;
            __syncthreads();

            auto loadTile = [&](int jb, float4 &la, float4 &vb) __attribute__((always_inline)) {
                const int r = tid >> 2, j4 = (tid & 3) * 4;
                la = (r < clen) ? *reinterpret_cast<const float4 *>(lsrc + r * C + jb + j4)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int ur = tid >> 4, uc4 = (tid & 15) * 4;
                if (jb + ur < clen)
                {
                    const float sc = smem.wy_out.sSc[jb + ur];
                    const std::size_t off = (pass == 0)
                        ? (static_cast<std::size_t>(t0 + jb + ur) * qk_stride + static_cast<std::size_t>(kh) * DK + col_base + uc4)
                        : (static_cast<std::size_t>(t0 + jb + ur) * v_stride + v_col_off + static_cast<std::size_t>(h) * DV + col_base + uc4);
                    vb = *reinterpret_cast<const float4 *>((pass == 0 ? K_compact : inv.gdn_recurrence_in) + off);
                    vb.x *= sc; vb.y *= sc; vb.z *= sc; vb.w *= sc;
                }
                else vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            };
            auto stageTile = [&](int buf, float4 la, float4 vb) __attribute__((always_inline)) {
                const int r = tid >> 2, j4 = (tid & 3) * 4;
                auto *sAf = reinterpret_cast<float (*)[16][68]>(smem.wy_out.sA);
                sAf[buf][j4 + 0][r] = la.x; sAf[buf][j4 + 1][r] = la.y;
                sAf[buf][j4 + 2][r] = la.z; sAf[buf][j4 + 3][r] = la.w;
                smem.wy_out.sB[buf][tid >> 4][tid & 15] = vb;
            };

            float acc[4][4]{};
            float4 pl, pv;
            loadTile(0, pl, pv);
            stageTile(0, pl, pv);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int jb = 0; jb < clen; jb += BK)
            {
                if (jb + BK < clen) loadTile(jb + BK, pl, pv);
                if (r0 + 3 >= jb)
                {
                    const int jlim = min(BK, clen - jb);
                    #pragma unroll 2
                    for (int j = 0; j < jlim; ++j)
                    {
                        const float4 a4 = smem.wy_out.sA[cur][j][r4];
                        const float4 b4 = smem.wy_out.sB[cur][j][c4];
                        const float a[4] = {a4.x, a4.y, a4.z, a4.w};
                        const float b[4] = {b4.x, b4.y, b4.z, b4.w};
                        #pragma unroll
                        for (int di = 0; di < 4; ++di)
                            #pragma unroll
                            for (int dj = 0; dj < 4; ++dj)
                                acc[di][dj] = fmaf(a[di], b[dj], acc[di][dj]);
                    }
                }
                if (jb + BK < clen) { cur ^= 1; stageTile(cur, pl, pv); __syncthreads(); }
            }

            float *dst = (pass == 0 ? W_out : U0_out) + ch_idx * (C * 128);
            using f32x4 = float __attribute__((ext_vector_type(4)));
            #pragma unroll
            for (int di = 0; di < 4; ++di)
            {
                if (r0 + di < clen)
                {
                    if (pass == 1)
                    {
                        // U0 is read only once in Phase 6b; NT store keeps W_out (read 15x!) hot in L2!
                        __builtin_nontemporal_store(
                            f32x4{acc[di][0], acc[di][1], acc[di][2], acc[di][3]},
                            reinterpret_cast<f32x4 *>(dst + (r0 + di) * 128 + col_base + c0));
                    }
                    else
                    {
                        *reinterpret_cast<float4 *>(dst + (r0 + di) * 128 + col_base + c0) =
                            make_float4(acc[di][0], acc[di][1], acc[di][2], acc[di][3]);
                    }
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Topology-general 0-ULP bit-exact BV=16 double-buffered chunkwise WY state propagation.
     *
     * Runs `nv * 8` tasks (16 V-columns per CTA, halving redundant W/K traffic vs 15-block)
     * with a two-phase overlaid LDS layout (`20,480 B <= 21,504 B`):
     *   - Phase A (`U_corr = U0 - W @ S`): double-buffered `BK=16`, exact sequential `k = 0..127`
     *     `1x4` outer product (1 thread per `(row, v4)` -> 0-ULP bit-exact, zero `sRed` LDS/sync).
     *   - Phase B (`S = exp(g_end) * S + K_dec^T @ U_corr`): double-buffered `BJ=16` (`4` iters
     *     instead of `8`), `2x4` register-resident `S` update, `0B` spills on `gfx906` & `gfx1100`.
     */
    __device__ __forceinline__ void phase6bWYStateProp(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        const float *__restrict__ K_compact,
        const float *__restrict__ W_in,
        float *__restrict__ U_inout,
        const float *__restrict__ G_meta,
        float *__restrict__ S_hist)
    {
        constexpr int C = kWyChunk, DK = 128, DV = 128, BV = 16;
        const int tid = freshTid();
        const int nv = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int nk = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int qk_stride = __builtin_amdgcn_readfirstlane(nk * DK);
        const int nchunks = __builtin_amdgcn_readfirstlane((live_rows + C - 1) / C);
        const int total_tasks = __builtin_amdgcn_readfirstlane(nv * (DV / BV));

        const int r_row = tid >> 2;     // 0..63 (1 row per thread, exact sequential k=0..127!)
        const int vc4 = tid & 3;        // 0..3 (4 V-cols per thread)
        const int kp = tid >> 2;        // 0..63 (2 K-rows per thread in Phase B)
        const int bvc = tid & 3;        // 0..3 (4 V-cols per thread in Phase B)

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int h = __builtin_amdgcn_readfirstlane(task % nv);
            const int v_blk = __builtin_amdgcn_readfirstlane((task / nv) * BV);
            const int kh = __builtin_amdgcn_readfirstlane((h + inv.global_v_offset) % nk);
            float *S_ptr = inv.recurrence_state + static_cast<std::size_t>(h) * DV * DK;
            auto *sSf = reinterpret_cast<float (*)[16]>(smem.wy_state.a.sS);

            for (int idx = tid; idx < BV * (DK / 4); idx += kThreads)
            {
                const int v = idx >> 5, k4 = (idx & 31) * 4;
                const float4 sv = *reinterpret_cast<const float4 *>(
                    S_ptr + static_cast<std::size_t>(v_blk + v) * DK + k4);
                sSf[k4 + 0][v] = sv.x; sSf[k4 + 1][v] = sv.y;
                sSf[k4 + 2][v] = sv.z; sSf[k4 + 3][v] = sv.w;
            }
            __syncthreads();

            #pragma unroll 1
            for (int cid = 0; cid < nchunks; ++cid)
            {
                const int t0 = cid * C;
                const int clen = min(C, live_rows - t0);
                const std::size_t ch_idx = static_cast<std::size_t>(cid) * nv + h;
                const float *w_src = W_in + ch_idx * (C * DK);
                float *u_ptr = U_inout + ch_idx * (C * DV);
                const float *gm = G_meta + ch_idx * kWyGMetaStride;
                float *sh_dst = S_hist + ch_idx * (DK * DV);

                using f32x4 = float __attribute__((ext_vector_type(4)));
                for (int idx = tid; idx < DK * 4; idx += kThreads)
                {
                    const int k = idx >> 2, v4_idx = idx & 3;
                    const float4 sv = smem.wy_state.a.sS[k][v4_idx];
                    __builtin_nontemporal_store(
                        f32x4{sv.x, sv.y, sv.z, sv.w},
                        reinterpret_cast<f32x4 *>(sh_dst + k * DV + v_blk + v4_idx * 4));
                }

                // Phase A: U_corr = U0 - W @ S (double-buffered BK=16, exact sequential k=0..127 1x4!)
                auto *sWf = reinterpret_cast<float (*)[16][66]>(smem.wy_state.a.sW);
                auto loadW16 = [&](int kb) __attribute__((always_inline)) -> float4 {
                    const int r = tid >> 2, k4 = (tid & 3) * 4;
                    return (r < clen) ? *reinterpret_cast<const float4 *>(w_src + r * DK + kb + k4)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                };
                auto stageW16 = [&](int buf, float4 v) __attribute__((always_inline)) {
                    const int r = tid >> 2, k4 = (tid & 3) * 4;
                    sWf[buf][k4 + 0][r] = v.x; sWf[buf][k4 + 1][r] = v.y;
                    sWf[buf][k4 + 2][r] = v.z; sWf[buf][k4 + 3][r] = v.w;
                };
                float4 pw = loadW16(0);
                stageW16(0, pw);
                __syncthreads();
                int cur = 0;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll 1
                for (int kb = 0; kb < DK; kb += 16)
                {
                    if (kb + 16 < DK) pw = loadW16(kb + 16);
                    #pragma unroll 4
                    for (int k = 0; k < 16; ++k)
                    {
                        const float wv = sWf[cur][k][r_row];
                        const float4 s4 = smem.wy_state.a.sS[kb + k][vc4];
                        a0 = fmaf(wv, s4.x, a0); a1 = fmaf(wv, s4.y, a1);
                        a2 = fmaf(wv, s4.z, a2); a3 = fmaf(wv, s4.w, a3);
                    }
                    if (kb + 16 < DK) { cur ^= 1; stageW16(cur, pw); __syncthreads(); }
                }

                float4 u_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r_row < clen)
                {
                    const float4 g0 = *reinterpret_cast<const float4 *>(u_ptr + r_row * DV + v_blk + vc4 * 4);
                    u_val = make_float4(g0.x - a0, g0.y - a1, g0.z - a2, g0.w - a3);
                    *reinterpret_cast<float4 *>(u_ptr + r_row * DV + v_blk + vc4 * 4) = u_val;
                }

                // Snapshot S[2x4] into 8 VGPRs before overlaying smem.wy_state.a with smem.wy_state.b
                const float cdec = gm[2 * C];
                const float4 s0 = smem.wy_state.a.sS[kp * 2 + 0][bvc];
                const float4 s1 = smem.wy_state.a.sS[kp * 2 + 1][bvc];
                float sr00 = s0.x * cdec, sr01 = s0.y * cdec, sr02 = s0.z * cdec, sr03 = s0.w * cdec;
                float sr10 = s1.x * cdec, sr11 = s1.y * cdec, sr12 = s1.z * cdec, sr13 = s1.w * cdec;
                __syncthreads();

                smem.wy_state.b.sU[r_row][vc4] = u_val;

                // Phase B: S = exp(g_end) * S + K_dec^T @ U_corr (double-buffered BJ=16 -> 4 iterations!)
                auto loadK16 = [&](int jb, float4 &v0, float4 &v1) __attribute__((always_inline)) {
                    const int r0 = tid >> 5, k4 = tid & 31;
                    if (jb + r0 < clen)
                    {
                        const float kd0 = gm[C + jb + r0];
                        v0 = *reinterpret_cast<const float4 *>(
                            K_compact + static_cast<std::size_t>(t0 + jb + r0) * qk_stride + static_cast<std::size_t>(kh) * DK + k4 * 4);
                        v0.x *= kd0; v0.y *= kd0; v0.z *= kd0; v0.w *= kd0;
                    }
                    else
                    {
                        v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    if (jb + r0 + 8 < clen)
                    {
                        const float kd1 = gm[C + jb + r0 + 8];
                        v1 = *reinterpret_cast<const float4 *>(
                            K_compact + static_cast<std::size_t>(t0 + jb + r0 + 8) * qk_stride + static_cast<std::size_t>(kh) * DK + k4 * 4);
                        v1.x *= kd1; v1.y *= kd1; v1.z *= kd1; v1.w *= kd1;
                    }
                    else
                    {
                        v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                };
                float4 k0, k1;
                loadK16(0, k0, k1);
                smem.wy_state.b.sK[0][tid >> 5][tid & 31] = k0;
                smem.wy_state.b.sK[0][(tid >> 5) + 8][tid & 31] = k1;
                __syncthreads();
                cur = 0;

                #pragma unroll 1
                for (int jb = 0; jb < clen; jb += 16)
                {
                    if (jb + 16 < clen) loadK16(jb + 16, k0, k1);
                    const int jlim = min(16, clen - jb);
                    #pragma unroll 4
                    for (int j = 0; j < jlim; ++j)
                    {
                        const float2 k2 = reinterpret_cast<const float2 *>(smem.wy_state.b.sK[cur][j])[kp];
                        const float4 u4 = smem.wy_state.b.sU[jb + j][bvc];
                        sr00 = fmaf(k2.x, u4.x, sr00); sr01 = fmaf(k2.x, u4.y, sr01);
                        sr02 = fmaf(k2.x, u4.z, sr02); sr03 = fmaf(k2.x, u4.w, sr03);
                        sr10 = fmaf(k2.y, u4.x, sr10); sr11 = fmaf(k2.y, u4.y, sr11);
                        sr12 = fmaf(k2.y, u4.z, sr12); sr13 = fmaf(k2.y, u4.w, sr13);
                    }
                    if (jb + 16 < clen)
                    {
                        cur ^= 1;
                        smem.wy_state.b.sK[cur][tid >> 5][tid & 31] = k0;
                        smem.wy_state.b.sK[cur][(tid >> 5) + 8][tid & 31] = k1;
                        __syncthreads();
                    }
                }
                __syncthreads();
                smem.wy_state.a.sS[kp * 2 + 0][bvc] = make_float4(sr00, sr01, sr02, sr03);
                smem.wy_state.a.sS[kp * 2 + 1][bvc] = make_float4(sr10, sr11, sr12, sr13);
                __syncthreads();
            }

            for (int idx = tid; idx < BV * (DK / 4); idx += kThreads)
            {
                const int v = idx >> 5, k4 = (idx & 31) * 4;
                *reinterpret_cast<float4 *>(S_ptr + static_cast<std::size_t>(v_blk + v) * DK + k4) =
                    make_float4(sSf[k4 + 0][v], sSf[k4 + 1][v],
                                sSf[k4 + 2][v], sSf[k4 + 3][v]);
            }
            __syncthreads();
        }
    }

    __device__ __forceinline__ void phase6cWYOutput(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        const float *__restrict__ Q_compact,
        const float *__restrict__ S_hist,
        const float *__restrict__ QKT_in,
        const float *__restrict__ U_in,
        const float *__restrict__ G_meta)
    {
        constexpr int C = kWyChunk, DK = 128, DV = 128, BN = 64, BK = 16;
        const int tid = static_cast<int>(threadIdx.x);
        const int nv = inv.n_v_heads, nk = inv.n_k_heads;
        const int qk_stride = nk * DK;
        const int v_stride = nv * DV;
        const int nc = (live_rows + C - 1) / C;
        const int total_tasks = nv * nc * 2; // 12 * 8 * 2 = 192 tiles on C1!

        const int grp = tid >> 6, lane = tid & 63;
        const int r0 = ((grp & 1) * 8 + (lane & 7)) * 4;
        const int c0 = ((grp >> 1) * 8 + (lane >> 3)) * 4;

        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int v_half = task & 1;
            const int tmp = task >> 1;
            const int h = tmp % nv;
            const int cid = tmp / nv;
            const int kh = (h + inv.global_v_offset) % nk;
            const int v_blk = v_half * BN;
            const int t0 = cid * C;
            const int clen = min(C, live_rows - t0);
            if (clen <= 0) continue;
            const std::size_t ch_idx = static_cast<std::size_t>(cid) * nv + h;
            const float *sh_src = S_hist + ch_idx * (DK * DV);
            const float *qkt_src = QKT_in + ch_idx * (C * C);
            const float *u_src = U_in + ch_idx * (C * DV);
            const float *gm = G_meta + ch_idx * kWyGMetaStride;

            using f32x4 = float __attribute__((ext_vector_type(4)));
            float acc[4][4]{};
            auto loadQS = [&](int kb, float4 &qv, float4 &sv) __attribute__((always_inline)) {
                const int r = tid >> 2, k4 = (tid & 3) * 4;
                qv = (r < clen)
                    ? *reinterpret_cast<const float4 *>(Q_compact + static_cast<std::size_t>(t0 + r) * qk_stride + static_cast<std::size_t>(kh) * DK + kb + k4)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int sr = tid >> 4, sc4 = (tid & 15) * 4;
                const f32x4 sv_nt = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(sh_src + (kb + sr) * DV + v_blk + sc4));
                sv = make_float4(sv_nt[0], sv_nt[1], sv_nt[2], sv_nt[3]);
            };
            auto stageQS = [&](int buf, float4 qv, float4 sv) __attribute__((always_inline)) {
                const int r = tid >> 2, k4 = (tid & 3) * 4;
                auto *sAf = reinterpret_cast<float (*)[16][68]>(smem.wy_out.sA);
                sAf[buf][k4 + 0][r] = qv.x; sAf[buf][k4 + 1][r] = qv.y;
                sAf[buf][k4 + 2][r] = qv.z; sAf[buf][k4 + 3][r] = qv.w;
                const int sr = tid >> 4, sc4i = tid & 15;
                smem.wy_out.sB[buf][sr][sc4i] = sv;
            };
            float4 pq, ps;
            loadQS(0, pq, ps); stageQS(0, pq, ps); __syncthreads();
            int cur = 0;
            const int r4 = r0 >> 2, c4 = c0 >> 2;
            for (int kb = 0; kb < DK; kb += BK)
            {
                if (kb + BK < DK) loadQS(kb + BK, pq, ps);
                #pragma unroll 2
                for (int k = 0; k < BK; ++k)
                {
                    const float4 a4 = smem.wy_out.sA[cur][k][r4];
                    const float4 b4 = smem.wy_out.sB[cur][k][c4];
                    const float a[4] = {a4.x, a4.y, a4.z, a4.w}, b[4] = {b4.x, b4.y, b4.z, b4.w};
                    #pragma unroll
                    for (int di = 0; di < 4; ++di)
                        #pragma unroll
                        for (int dj = 0; dj < 4; ++dj)
                            acc[di][dj] = fmaf(a[di], b[dj], acc[di][dj]);
                }
                if (kb + BK < DK) { cur ^= 1; stageQS(cur, pq, ps); __syncthreads(); }
            }
            #pragma unroll
            for (int di = 0; di < 4; ++di)
            {
                const float eg = (r0 + di < clen) ? gm[r0 + di] : 0.0f;
                #pragma unroll
                for (int dj = 0; dj < 4; ++dj) acc[di][dj] *= eg;
            }
            auto loadMU = [&](int jb, float4 &mv, float4 &uv) __attribute__((always_inline)) {
                const int r = tid >> 2, j4 = (tid & 3) * 4;
                mv = (r < clen) ? *reinterpret_cast<const float4 *>(qkt_src + r * C + jb + j4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int ur = tid >> 4, uc4 = (tid & 15) * 4;
                uv = (jb + ur < clen) ? *reinterpret_cast<const float4 *>(u_src + (jb + ur) * DV + v_blk + uc4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            };
            __syncthreads();
            loadMU(0, pq, ps); stageQS(0, pq, ps); __syncthreads();
            cur = 0;
            for (int jb = 0; jb < clen; jb += BK)
            {
                if (jb + BK < clen) loadMU(jb + BK, pq, ps);
                if (r0 + 3 >= jb)
                {
                    const int jlim = min(BK, clen - jb);
                    #pragma unroll 2
                    for (int j = 0; j < jlim; ++j)
                    {
                        const float4 a4 = smem.wy_out.sA[cur][j][r4];
                        const float4 b4 = smem.wy_out.sB[cur][j][c4];
                        const float a[4] = {a4.x, a4.y, a4.z, a4.w}, b[4] = {b4.x, b4.y, b4.z, b4.w};
                        #pragma unroll
                        for (int di = 0; di < 4; ++di)
                            #pragma unroll
                            for (int dj = 0; dj < 4; ++dj)
                                acc[di][dj] = fmaf(a[di], b[dj], acc[di][dj]);
                    }
                }
                if (jb + BK < clen) { cur ^= 1; stageQS(cur, pq, ps); __syncthreads(); }
            }
            #pragma unroll
            for (int di = 0; di < 4; ++di)
            {
                if (r0 + di < clen)
                {
                    *reinterpret_cast<float4 *>(
                        inv.attn_output + static_cast<std::size_t>(t0 + r0 + di) * v_stride + static_cast<std::size_t>(h) * DV + v_blk + c0) =
                        make_float4(acc[di][0], acc[di][1], acc[di][2], acc[di][3]);
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Exact deterministic 32-lane butterfly all-reduce of two floats simultaneously.
     *
     * On GFX9, interleaves `a` and `b` through VALU DPP instructions (`quad_perm` for
     * XOR 1 & 2, `row_half_mirror` for XOR 4 on quads, `row_mirror` for XOR 8 on
     * half-rows, with explicit 2-cycle VALU->DPP hazard spacing) followed by one
     * `ds_swizzle` XOR 16. Every lane computes the exact identical butterfly tree sum
     * without LDS latency on the first four stages.
     */
    __device__ __forceinline__ void reduce32DualButterfly(float &a, float &b)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        __asm__ volatile(
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 0\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 0\n\t"
            "v_add_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %1, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 0\n\t"
            "v_add_f32_dpp %0, %0, %0 row_mirror row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %1, %1, %1 row_mirror row_mask:0xf bank_mask:0xf\n\t"
            : "+v"(a), "+v"(b));
        a += __uint_as_float(__hip_ds_swizzle_N<(16 << 10) | 0x1F>(__float_as_uint(a)));
        b += __uint_as_float(__hip_ds_swizzle_N<(16 << 10) | 0x1F>(__float_as_uint(b)));
#else
        a += shflXor32(a, 1);  b += shflXor32(b, 1);
        a += shflXor32(a, 2);  b += shflXor32(b, 2);
        a += shflXor32(a, 4);  b += shflXor32(b, 4);
        a += shflXor32(a, 8);  b += shflXor32(b, 8);
        a += shflXor32(a, 16); b += shflXor32(b, 16);
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /** @brief Exact deterministic 16-lane pure-DPP butterfly all-reduce (zero ds_swizzle!). */
    __device__ __forceinline__ float reduce16Butterfly(float a)
    {
        __asm__ volatile(
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 row_mirror row_mask:0xf bank_mask:0xf\n\t"
            : "+v"(a));
        return a;
    }
#endif

    // =========================================================================
    // Phase 6 (Short, live_rows < 192): Exact Deterministic Serial Per-Head Recurrence
    //   GFX9: 16 lanes/K-row x 1 V-row/thread (2x float4 state) -> 16 V-cols/CTA,
    //         pure 4-stage VALU DPP reduction (zero ds_swizzle!) + double-buffered TILE_T=8!
    //   Other: portable 32 lanes/K-row x 2 V-rows/thread -> 16 V-cols/CTA.
    // =========================================================================
    __device__ __forceinline__ void phase6SerialRecurrence(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        const float *__restrict__ Q_compact,
        const float *__restrict__ K_compact)
    {
        constexpr int DK = 128, DV = 128, CPB = 16;
        const int tid = freshTid();
        const int nv = inv.n_v_heads;
        const int nk = inv.n_k_heads;
        const int qk_stride = nk * DK;
        const int v_in_stride = inv.w_qkv.n;
        const int v_in_off = 2 * qk_stride;
        const int v_out_stride = nv * DV;
        const int total_tasks = nv * (DV / CPB);

#if defined(__GFX9__)
        constexpr int TILE_T = 8;
        const int v_loc = tid >> 4;   // 0..15 (16 V-cols/CTA, 1 V-row/thread!)
        const int kp = tid & 15;      // 0..15 (16 lanes x 2 float4 = 128 K-dims!)

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int h = task % nv;
            const int v_blk = (task / nv) * CPB;
            const int vi = v_blk + v_loc;
            const int kh = (h + inv.global_v_offset) % nk;
            const float a_log = inv.A_log[h];
            const float dt_b = inv.dt_bias[h];
            float *S_r = inv.recurrence_state + (static_cast<std::size_t>(h) * DV + vi) * DK + kp * 8;
            float4 s0 = *reinterpret_cast<const float4 *>(S_r);
            float4 s1 = *reinterpret_cast<const float4 *>(S_r + 4);

            if (tid < live_rows)
            {
                const float x = inv.a_out[static_cast<std::size_t>(tid) * nv + h] + dt_b;
                const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                smem.serial.g_dec[tid] = expf(a_log * sp);
                smem.serial.g_bet[tid] = 1.0f / (1.0f + expf(-inv.b_out[static_cast<std::size_t>(tid) * nv + h]));
            }
            auto loadT = [&](int t0, int tc, float4 &pq, float4 &pk, float &pv) __attribute__((always_inline)) {
                const int tr = tid >> 5, k4 = tid & 31;
                if (tr < tc)
                {
                    const std::size_t base = static_cast<std::size_t>(t0 + tr) * qk_stride + static_cast<std::size_t>(kh) * DK + k4 * 4;
                    pq = *reinterpret_cast<const float4 *>(Q_compact + base);
                    pk = *reinterpret_cast<const float4 *>(K_compact + base);
                }
                if (tid < tc * CPB)
                {
                    const int vr = tid >> 4, vc = tid & 15;
                    pv = inv.gdn_recurrence_in[
                        static_cast<std::size_t>(t0 + vr) * v_in_stride + v_in_off + static_cast<std::size_t>(h) * DV + v_blk + vc];
                }
            };
            auto stageT = [&](int buf, int tc, float4 pq, float4 pk, float pv) __attribute__((always_inline)) {
                const int tr = tid >> 5, k4 = tid & 31;
                if (tr < tc)
                {
                    smem.serial.q_tile[buf][tr][k4] = pq;
                    smem.serial.k_tile[buf][tr][k4] = pk;
                }
                if (tid < tc * CPB)
                {
                    smem.serial.v_tile[buf][tid >> 4][tid & 15] = pv;
                }
            };
            float4 pq{}, pk{};
            float pv = 0.0f;
            const int tc0 = min(TILE_T, live_rows);
            loadT(0, tc0, pq, pk, pv);
            stageT(0, tc0, pq, pk, pv);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int t0 = 0; t0 < live_rows; t0 += TILE_T)
            {
                const int t_cnt = min(TILE_T, live_rows - t0);
                const int nxt_cnt = (t0 + TILE_T < live_rows) ? min(TILE_T, live_rows - (t0 + TILE_T)) : 0;
                if (nxt_cnt > 0) loadT(t0 + TILE_T, nxt_cnt, pq, pk, pv);

                #pragma unroll 1
                for (int tr = 0; tr < t_cnt; ++tr)
                {
                    const float dec = smem.serial.g_dec[t0 + tr];
                    const float bet = smem.serial.g_bet[t0 + tr];
                    const float4 ka0 = smem.serial.k_tile[cur][tr][kp * 2 + 0];
                    const float4 ka1 = smem.serial.k_tile[cur][tr][kp * 2 + 1];
                    const float4 qa0 = smem.serial.q_tile[cur][tr][kp * 2 + 0];
                    const float4 qa1 = smem.serial.q_tile[cur][tr][kp * 2 + 1];

                    s0.x *= dec; s0.y *= dec; s0.z *= dec; s0.w *= dec;
                    s1.x *= dec; s1.y *= dec; s1.z *= dec; s1.w *= dec;

                    float kv = fmaf(s0.x, ka0.x, fmaf(s0.y, ka0.y, fmaf(s0.z, ka0.z, s0.w * ka0.w)))
                             + fmaf(s1.x, ka1.x, fmaf(s1.y, ka1.y, fmaf(s1.z, ka1.z, s1.w * ka1.w)));
                    kv = reduce16Butterfly(kv);

                    const float d = (smem.serial.v_tile[cur][tr][v_loc] - kv) * bet;
                    s0.x = fmaf(ka0.x, d, s0.x); s0.y = fmaf(ka0.y, d, s0.y);
                    s0.z = fmaf(ka0.z, d, s0.z); s0.w = fmaf(ka0.w, d, s0.w);
                    s1.x = fmaf(ka1.x, d, s1.x); s1.y = fmaf(ka1.y, d, s1.y);
                    s1.z = fmaf(ka1.z, d, s1.z); s1.w = fmaf(ka1.w, d, s1.w);

                    float ov = fmaf(s0.x, qa0.x, fmaf(s0.y, qa0.y, fmaf(s0.z, qa0.z, s0.w * qa0.w)))
                             + fmaf(s1.x, qa1.x, fmaf(s1.y, qa1.y, fmaf(s1.z, qa1.z, s1.w * qa1.w)));
                    ov = reduce16Butterfly(ov);

                    if (kp == 0)
                    {
                        inv.attn_output[static_cast<std::size_t>(t0 + tr) * v_out_stride + static_cast<std::size_t>(h) * DV + vi] = ov;
                    }
                }
                if (nxt_cnt > 0)
                {
                    cur ^= 1;
                    stageT(cur, nxt_cnt, pq, pk, pv);
                    __syncthreads();
                }
            }

            *reinterpret_cast<float4 *>(S_r) = s0;
            *reinterpret_cast<float4 *>(S_r + 4) = s1;
            __syncthreads();
        }
#else
        constexpr int TILE_T = 16;
        const int v_loc = tid >> 5;
        const int kp = tid & 31;

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int h = task % nv;
            const int v_blk = (task / nv) * CPB;
            const int vi0 = v_blk + v_loc;
            const int vi1 = vi0 + 8;
            const int kh = (h + inv.global_v_offset) % nk;
            const float a_log = inv.A_log[h];
            const float dt_b = inv.dt_bias[h];
            float *S_r0 = inv.recurrence_state + (static_cast<std::size_t>(h) * DV + vi0) * DK + kp * 4;
            float *S_r1 = inv.recurrence_state + (static_cast<std::size_t>(h) * DV + vi1) * DK + kp * 4;
            float4 s0 = *reinterpret_cast<const float4 *>(S_r0);
            float4 s1 = *reinterpret_cast<const float4 *>(S_r1);

            if (tid < live_rows)
            {
                const float x = inv.a_out[static_cast<std::size_t>(tid) * nv + h] + dt_b;
                const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                smem.serial.g_dec[tid] = expf(a_log * sp);
                smem.serial.g_bet[tid] = 1.0f / (1.0f + expf(-inv.b_out[static_cast<std::size_t>(tid) * nv + h]));
            }
            __syncthreads();

            #pragma unroll 1
            for (int t0 = 0; t0 < live_rows; t0 += TILE_T)
            {
                const int t_cnt = min(TILE_T, live_rows - t0);
                for (int idx = tid; idx < t_cnt * 32; idx += kThreads)
                {
                    const int tr = idx >> 5, k4 = idx & 31;
                    const std::size_t base = static_cast<std::size_t>(t0 + tr) * qk_stride + static_cast<std::size_t>(kh) * DK + k4 * 4;
                    smem.serial.q_tile[tr][k4] = *reinterpret_cast<const float4 *>(Q_compact + base);
                    smem.serial.k_tile[tr][k4] = *reinterpret_cast<const float4 *>(K_compact + base);
                }
                for (int idx = tid; idx < t_cnt * CPB; idx += kThreads)
                {
                    const int tr = idx >> 4, vc = idx & 15;
                    smem.serial.v_tile[tr][vc] = inv.gdn_recurrence_in[
                        static_cast<std::size_t>(t0 + tr) * v_in_stride + v_in_off + static_cast<std::size_t>(h) * DV + v_blk + vc];
                }
                __syncthreads();

                #pragma unroll 1
                for (int tr = 0; tr < t_cnt; ++tr)
                {
                    const float dec = smem.serial.g_dec[t0 + tr];
                    const float bet = smem.serial.g_bet[t0 + tr];
                    const float4 ka = smem.serial.k_tile[tr][kp];
                    const float4 qa = smem.serial.q_tile[tr][kp];

                    s0.x *= dec; s0.y *= dec; s0.z *= dec; s0.w *= dec;
                    s1.x *= dec; s1.y *= dec; s1.z *= dec; s1.w *= dec;

                    float kv0 = fmaf(s0.x, ka.x, fmaf(s0.y, ka.y, fmaf(s0.z, ka.z, s0.w * ka.w)));
                    float kv1 = fmaf(s1.x, ka.x, fmaf(s1.y, ka.y, fmaf(s1.z, ka.z, s1.w * ka.w)));
                    reduce32DualButterfly(kv0, kv1);

                    const float d0 = (smem.serial.v_tile[tr][v_loc] - kv0) * bet;
                    const float d1 = (smem.serial.v_tile[tr][v_loc + 8] - kv1) * bet;
                    s0.x = fmaf(ka.x, d0, s0.x); s0.y = fmaf(ka.y, d0, s0.y);
                    s0.z = fmaf(ka.z, d0, s0.z); s0.w = fmaf(ka.w, d0, s0.w);
                    s1.x = fmaf(ka.x, d1, s1.x); s1.y = fmaf(ka.y, d1, s1.y);
                    s1.z = fmaf(ka.z, d1, s1.z); s1.w = fmaf(ka.w, d1, s1.w);

                    float ov0 = fmaf(s0.x, qa.x, fmaf(s0.y, qa.y, fmaf(s0.z, qa.z, s0.w * qa.w)));
                    float ov1 = fmaf(s1.x, qa.x, fmaf(s1.y, qa.y, fmaf(s1.z, qa.z, s1.w * qa.w)));
                    reduce32DualButterfly(ov0, ov1);

                    if (kp == 0)
                    {
                        const std::size_t out_base = static_cast<std::size_t>(t0 + tr) * v_out_stride + static_cast<std::size_t>(h) * DV;
                        inv.attn_output[out_base + vi0] = ov0;
                        inv.attn_output[out_base + vi1] = ov1;
                    }
                }
                __syncthreads();
            }

            *reinterpret_cast<float4 *>(S_r0) = s0;
            *reinterpret_cast<float4 *>(S_r1) = s1;
            __syncthreads();
        }
#endif
    }

    // =========================================================================
    // Phase 6d: Fused GatedRMSNorm(attn_output, Z, gamma) + SingleQ8(gdn_out)
    //   8 heads/CTA (32 lanes/head x float4 = 128 dims), ZERO __syncthreads()!
    // =========================================================================
    __device__ __forceinline__ void phase6dGatedNormSingleQ8(
        const PrefillGDNInvocation &inv,
        PrefillGDNShared &smem,
        int live_rows,
        int8_t *__restrict__ out_q8,
        float *__restrict__ out_scales)
    {
        (void)smem;
        const int tid = freshTid();
        const int sg = tid >> 5;   // 0..7 (8 heads per CTA!)
        const int lane = tid & 31; // 0..31 (4 floats per lane = 128 dims!)
        const int nv = inv.n_v_heads;
        const int total_heads = live_rows * nv;
        const int total_ctas = (total_heads + 7) / 8;
        const int n_bpr = nv * 4;
        const float4 gam4 = *reinterpret_cast<const float4 *>(inv.ssm_norm_gamma + lane * 4);
        const float4 g_eff = inv.ssm_norm_subtract_one
            ? make_float4(1.0f + gam4.x, 1.0f + gam4.y, 1.0f + gam4.z, 1.0f + gam4.w)
            : gam4;

        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int hi = c * 8 + sg;
            if (hi >= total_heads) continue;
            const std::size_t v_off = static_cast<std::size_t>(hi) * 32u + static_cast<std::size_t>(lane);
            const float4 v = reinterpret_cast<const float4 *>(inv.attn_output)[v_off];
            const float4 z = reinterpret_cast<const float4 *>(inv.z_out)[v_off];
            float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            sq += shflXor32(sq, 16); sq += shflXor32(sq, 8);
            sq += shflXor32(sq, 4);  sq += shflXor32(sq, 2); sq += shflXor32(sq, 1);
            const float inv_rms = rsqrtf(device_fp32_contract::add(sq * (1.0f / 128.0f), inv.ssm_norm_eps));
            auto act = [&](float zv) __attribute__((always_inline)) -> float {
                return (inv.ssm_norm_activation == GatedNormActivation::SiLU)
                    ? (zv / (1.0f + __expf(-zv)))
                    : (1.0f / (1.0f + __expf(-zv)));
            };
            const float4 out_val = make_float4(
                (v.x * inv_rms) * g_eff.x * act(z.x),
                (v.y * inv_rms) * g_eff.y * act(z.y),
                (v.z * inv_rms) * g_eff.z * act(z.z),
                (v.w * inv_rms) * g_eff.w * act(z.w));
            if (!inv.skip_attn_output_store)
                reinterpret_cast<float4 *>(inv.attn_output)[v_off] = out_val;
            const int row = hi / nv;
            const int h = hi - row * nv;
            const std::size_t blk_off = static_cast<std::size_t>(row) * n_bpr + static_cast<std::size_t>(h) * 4u + (lane >> 3);
            quantizeFloat4Group8(out_val, reinterpret_cast<std::uint32_t *>(out_q8), out_scales, v_off, blk_off);
        }
    }

    // =========================================================================
    // Phase 7b: Optional Split-K Reduce for ssm_out (when SK > 1 on C2)
    // =========================================================================
    __device__ __forceinline__ void phase7bReduceOutProj(
        const PrefillGDNInvocation &inv,
        const float *__restrict__ partials,
        int live_rows, int sk)
    {
        const int H = inv.hidden;
        const int total_vec = live_rows * (H / 4);
        const int tid = freshTid();
        const int total_ctas = (total_vec + kThreads - 1) / kThreads;
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int vi = c * kThreads + tid;
            if (vi >= total_vec) continue;
            const int row = vi / (H / 4);
            const int col4 = (vi - row * (H / 4)) * 4;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < sk; ++s)
            {
                const float4 p = *reinterpret_cast<const float4 *>(
                    partials + (static_cast<std::size_t>(s) * inv.row_capacity + row) * H + col4);
                acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
            }
            *reinterpret_cast<float4 *>(inv.attn_proj_out + static_cast<std::size_t>(row) * H + col4) = acc;
        }
    }

    // =========================================================================
    // Complete Persistent Cooperative Per-Layer Pre-Attention Full GDN Kernel
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, GeneralCodebooks ? 2 : 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillGDNKernel(PrefillGDNInvocation inv)
    {
        __shared__ PrefillGDNShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0) return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        // --- Phase 1: Optional previous HC write + BranchRMSNorm + SingleQ8(norm) + FP32 Injection partials ---
        auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
        auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
        const bool use_fused_p3 = (!GeneralCodebooks || inv.hc_up.quantised.codebook_id == 19) && ((inv.hidden & 63) == 0);
        const bool need_norm_fp32 = !use_fused_p3 ||
            (GeneralCodebooks && inv.injection.encoding != WeightEncoding::Absent &&
             inv.injection.encoding != WeightEncoding::FP32 && inv.injection_out != nullptr);
        phase1HCWriteNormQ8Inj<ShortChunk, !GeneralCodebooks>(inv, smem, live_rows,
            reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
            reinterpret_cast<float *>(sp(kOffNormScales)),
            inj_partials, inv_rms_buf, !need_norm_fp32);
        prefillGridSync<0u>(inv.scratch);
        phase1bReduceInject(inv, inj_partials, live_rows);

        if constexpr (GeneralCodebooks)
        {
            if (inv.injection.encoding != WeightEncoding::Absent &&
                inv.injection.encoding != WeightEncoding::FP32 &&
                inv.injection_out)
            {
                rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
                phaseSmallProjection<true>(smem, decoder, inv.normalized_out,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inv.injection, inv.injection_out, live_rows, inv.hidden * 4, 0, static_cast<int>(gridDim.x));
                prefillGridSync<1u>(inv.scratch);
            }
        }

        // --- Phase 2: HC Down + Split-K Reduce + /4-SiLU + Two-Term Q8 ---
        {
            const int sk_down = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
            auto *norm_q8 = reinterpret_cast<int8_t *>(sp(kOffNormQ8));
            auto *norm_scales = reinterpret_cast<float *>(sp(kOffNormScales));
            auto *down_partials = reinterpret_cast<float *>(sp(kOffDownPartials));
            if constexpr (!GeneralCodebooks)
            {
                const int tiles = q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.low_rank) * sk_down;
                phaseQ8GemmDispatch<ShortChunk>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                    down_partials, live_rows, inv.low_rank, inv.hidden * 4, sk_down, 0, tiles, live_rows);
            }
            else
            {
                rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
                if (inv.hc_down.quantised.codebook_id == 19)
                {
                    const int tiles = q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.low_rank) * sk_down;
                    phaseQ8GemmDispatch<ShortChunk>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, live_rows, inv.low_rank, inv.hidden * 4, sk_down, 0, tiles, live_rows);
                }
                else
                {
                    phaseGeneralGemm(decoder, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, live_rows, inv.low_rank, inv.hidden * 4, sk_down, live_rows);
                }
            }
        }
        prefillGridSync<2u>(inv.scratch);
        {
            const int sk_down = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
            phase2bDownReducePublish(inv,
                reinterpret_cast<float *>(sp(kOffDownPartials)), live_rows, sk_down,
                reinterpret_cast<int8_t *>(sp(kOffDownP)),
                reinterpret_cast<float *>(sp(kOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kOffDownR)),
                reinterpret_cast<float *>(sp(kOffDownRs)));
        }
        prefillGridSync<3u>(inv.scratch);

        // --- Phase 3: Fused HC Up (Two-Term Q8) + ResidualRead + SingleQ8(mixed) ---
        {
            rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
            const bool p3_fused = phase3FusedHCUpReadQ8<GeneralCodebooks, ShortChunk>(inv, smem, decoder, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffDownP)),
                reinterpret_cast<float *>(sp(kOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kOffDownR)),
                reinterpret_cast<float *>(sp(kOffDownRs)),
                inv_rms_buf,
                reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                reinterpret_cast<float *>(sp(kOffMixedScales)));
            prefillGridSync<4u>(inv.scratch);
            if (!p3_fused)
            {
                phase3bResidualReadQ8(inv, live_rows,
                    reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kOffMixedScales)));
                prefillGridSync<5u>(inv.scratch);
            }
        }

        // --- Phase 4: Fused GDN_Proj (QKV + Z + LDS-cached alpha/beta) with zero inter-GEMM barrier ---
        {
            auto *mixed_q8 = reinterpret_cast<int8_t *>(sp(kOffMixedQ8));
            auto *mixed_scales = reinterpret_cast<float *>(sp(kOffMixedScales));
            const int mTiles = q8MTiles<ShortChunk>(live_rows);
            const int qkv_tiles = mTiles * q8NTiles<ShortChunk>(inv.w_qkv.n);
            const int z_tiles = mTiles * q8NTiles<ShortChunk>(inv.w_z.n);
            rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
            if constexpr (!GeneralCodebooks)
            {
                phaseQ8GemmDispatch<ShortChunk>(smem, mixed_q8, mixed_scales, inv.w_qkv.quantised,
                    inv.qkv_out, live_rows, inv.w_qkv.n, inv.hidden, 1, 0, qkv_tiles, inv.row_capacity);
                phaseQ8GemmDispatch<ShortChunk>(smem, mixed_q8, mixed_scales, inv.w_z.quantised,
                    inv.z_out, live_rows, inv.w_z.n, inv.hidden, 1, qkv_tiles, qkv_tiles + z_tiles, inv.row_capacity);
            }
            else
            {
                if (inv.w_qkv.quantised.codebook_id == 19)
                    phaseQ8GemmDispatch<ShortChunk>(smem, mixed_q8, mixed_scales, inv.w_qkv.quantised,
                        inv.qkv_out, live_rows, inv.w_qkv.n, inv.hidden, 1, 0, qkv_tiles, inv.row_capacity);
                else
                    phaseGeneralGemm(decoder, mixed_q8, mixed_scales, inv.w_qkv.quantised,
                        inv.qkv_out, live_rows, inv.w_qkv.n, inv.hidden, 1, inv.row_capacity);
                if (inv.w_z.quantised.codebook_id == 19)
                    phaseQ8GemmDispatch<ShortChunk>(smem, mixed_q8, mixed_scales, inv.w_z.quantised,
                        inv.z_out, live_rows, inv.w_z.n, inv.hidden, 1, qkv_tiles, qkv_tiles + z_tiles, inv.row_capacity);
                else
                    phaseGeneralGemm(decoder, mixed_q8, mixed_scales, inv.w_z.quantised,
                        inv.z_out, live_rows, inv.w_z.n, inv.hidden, 1, inv.row_capacity);
            }
            if (inv.hidden <= 4096 &&
                inv.w_a.encoding != WeightEncoding::NativeQuantised &&
                inv.w_b.encoding != WeightEncoding::NativeQuantised)
            {
                const int ab_start = (qkv_tiles + z_tiles) % static_cast<int>(gridDim.x);
                const bool pack_idle = (!GeneralCodebooks) ||
                    (inv.w_qkv.quantised.codebook_id == 19 && inv.w_z.quantised.codebook_id == 19);
                phase4FusedAlphaBetaLDS(smem, inv, live_rows, ab_start, pack_idle);
            }
            else
            {
                #pragma unroll 1
                for (int sp_i = 0; sp_i < 2; ++sp_i)
                {
                    const auto &op = (sp_i == 0) ? inv.w_a : inv.w_b;
                    float *dst = (sp_i == 0) ? inv.a_out : inv.b_out;
                    phaseSmallProjection<GeneralCodebooks>(smem, decoder, inv.mixed_out, mixed_q8, mixed_scales,
                        op, dst, live_rows, inv.hidden, 0, static_cast<int>(gridDim.x));
                }
            }
        }
        prefillGridSync<6u>(inv.scratch);

        // --- Phase 5: ShortConv1d (k=4) + SiLU + conv_state update + Compact Q_norm/K_norm ---
        phase5aShortConv(inv, live_rows);
        prefillGridSync<7u>(inv.scratch);
        phase5bConvStateAndCompactQK(inv, live_rows,
            reinterpret_cast<float *>(sp(kOffQNorm)),
            reinterpret_cast<float *>(sp(kOffKNorm)));
        prefillGridSync<8u>(inv.scratch);

        // --- Phase 6: GDN Recurrence (Chunkwise WY for >=192, Exact Serial for <192) + GatedRMSNorm + SingleQ8 ---
        if constexpr (ShortChunk)
        {
            phase6SerialRecurrence(inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)));
            prefillGridSync<11u>(inv.scratch);
            phase6dGatedNormSingleQ8(inv, smem, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8)),
                reinterpret_cast<float *>(sp(kOffGdnOutScales)));
            prefillGridSync<12u>(inv.scratch);
        }
        else if (live_rows >= kSerialThreshold)
        {
            auto *wy_sh = reinterpret_cast<float *>(sp(kOffWySh));
            const std::size_t ch_total = static_cast<std::size_t>((live_rows + kWyChunk - 1) / kWyChunk) *
                                         static_cast<std::size_t>(inv.n_v_heads);
            float *wy_linv = wy_sh + ch_total * 8192u;
            float *wy_beta = wy_sh + ch_total * 12288u;
            phase6a0WYGram(inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)),
                wy_sh);
            prefillGridSync<14u>(inv.scratch);
            phase6a1WYInv(inv, smem, live_rows,
                wy_sh, wy_linv, wy_beta,
                reinterpret_cast<float *>(sp(kOffWyQkt)),
                reinterpret_cast<float *>(sp(kOffWyG)));
            prefillGridSync<15u>(inv.scratch);
            phase6a2WYMat(inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffKNorm)),
                wy_linv, wy_beta,
                reinterpret_cast<float *>(sp(kOffWyG)),
                reinterpret_cast<float *>(sp(kOffWyW)),
                reinterpret_cast<float *>(sp(kOffWyU)));
            prefillGridSync<9u>(inv.scratch);
            phase6bWYStateProp(inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffKNorm)),
                reinterpret_cast<float *>(sp(kOffWyW)),
                reinterpret_cast<float *>(sp(kOffWyU)),
                reinterpret_cast<float *>(sp(kOffWyG)),
                wy_sh);
            prefillGridSync<10u>(inv.scratch);
            phase6cWYOutput(inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                wy_sh,
                reinterpret_cast<float *>(sp(kOffWyQkt)),
                reinterpret_cast<float *>(sp(kOffWyU)),
                reinterpret_cast<float *>(sp(kOffWyG)));
            prefillGridSync<11u>(inv.scratch);
            phase6dGatedNormSingleQ8(inv, smem, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8)),
                reinterpret_cast<float *>(sp(kOffGdnOutScales)));
            prefillGridSync<12u>(inv.scratch);
        }
        else
        {
            phase6SerialRecurrence(inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)));
            prefillGridSync<11u>(inv.scratch);
            phase6dGatedNormSingleQ8(inv, smem, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8)),
                reinterpret_cast<float *>(sp(kOffGdnOutScales)));
            prefillGridSync<12u>(inv.scratch);
        }

        // --- Phase 7: GDN ssm_out Projection -> attn_proj_out ---
        {
            const int sk_out = selectOutProjSplitK(live_rows, inv.ssm_out.k >> 5);
            float *out_dst = (sk_out > 1) ? reinterpret_cast<float *>(sp(kOffOutPartials)) : inv.attn_proj_out;
            auto *gdn_out_q8 = reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8));
            auto *gdn_out_scales = reinterpret_cast<float *>(sp(kOffGdnOutScales));
            if constexpr (!GeneralCodebooks)
            {
                const int tiles = q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.hidden) * sk_out;
                phaseQ8GemmDispatch<ShortChunk>(smem, gdn_out_q8, gdn_out_scales, inv.ssm_out.quantised,
                    out_dst, live_rows, inv.hidden, inv.ssm_out.k, sk_out, 0, tiles, inv.row_capacity);
            }
            else
            {
                rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
                if (inv.ssm_out.quantised.codebook_id == 19)
                {
                    const int tiles = q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.hidden) * sk_out;
                    phaseQ8GemmDispatch<ShortChunk>(smem, gdn_out_q8, gdn_out_scales, inv.ssm_out.quantised,
                        out_dst, live_rows, inv.hidden, inv.ssm_out.k, sk_out, 0, tiles, inv.row_capacity);
                }
                else
                {
                    phaseGeneralGemm(decoder, gdn_out_q8, gdn_out_scales, inv.ssm_out.quantised,
                        out_dst, live_rows, inv.hidden, inv.ssm_out.k, sk_out, inv.row_capacity);
                }
            }
            if (sk_out > 1)
            {
                prefillGridSync<13u>(inv.scratch);
                phase7bReduceOutProj(inv, out_dst, live_rows, sk_out);
            }
        }
    }

    bool isQ8Fast(const PrefillProjectionOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::NativeQuantised && op.quantised.codebook_id == 19;
    }

    bool isSupportedQuantised(const PrefillProjectionOperand &op) noexcept
    {
        if (op.encoding != WeightEncoding::NativeQuantised || !op.quantised.payload || !op.quantised.scales)
            return false;
        const int cb = op.quantised.codebook_id;
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 23 || cb == 24;
    }
} // namespace

std::size_t retainedROCmPrefillGDNScratchBytes(
    int row_capacity, int hidden, int low_rank, int n_k_heads, int n_v_heads) noexcept
{
    return computeScratchLayout(row_capacity, hidden, low_rank, n_k_heads, n_v_heads).total_bytes;
}

hipError_t prepareROCmRetainedPrefillGDN(
    const PrefillGDNInvocation &invocation,
    int device,
    PrefillGDNAdmission &admission)
{
    if (device < 0 || invocation.row_capacity <= 1 ||
        invocation.hidden <= 0 || (invocation.hidden % 64) != 0 ||
        invocation.low_rank <= 0 || (invocation.low_rank % 32) != 0 ||
        invocation.n_k_heads <= 0 || invocation.n_v_heads <= 0 ||
        (invocation.w_qkv.n != 2 * invocation.n_k_heads * 128 + invocation.n_v_heads * 128) ||
        (invocation.w_z.n != invocation.n_v_heads * 128) ||
        !invocation.trunk_out || !invocation.norm_gain || !invocation.normalized_out ||
        !invocation.activated_down_out || !invocation.read_logits_out || !invocation.mixed_out ||
        !invocation.qkv_out || !invocation.z_out || !invocation.a_out || !invocation.b_out ||
        !invocation.conv_weight || !invocation.conv_state || !invocation.gdn_recurrence_in ||
        !invocation.A_log || !invocation.dt_bias || !invocation.recurrence_state ||
        !invocation.attn_output || !invocation.ssm_norm_gamma || !invocation.attn_proj_out ||
        !invocation.scratch)
    {
        return hipErrorInvalidValue;
    }
    if (invocation.has_previous_write &&
        (!invocation.prev_write_residual || !invocation.prev_write_block || !invocation.prev_write_gates))
    {
        return hipErrorInvalidValue;
    }
    if (!isSupportedQuantised(invocation.hc_down) || !isSupportedQuantised(invocation.hc_up) ||
        !isSupportedQuantised(invocation.w_qkv) || !isSupportedQuantised(invocation.w_z) ||
        !isSupportedQuantised(invocation.ssm_out))
    {
        return hipErrorInvalidValue;
    }
    const std::size_t required = retainedROCmPrefillGDNScratchBytes(
        invocation.row_capacity, invocation.hidden, invocation.low_rank,
        invocation.n_k_heads, invocation.n_v_heads);
    if (invocation.scratch_bytes < required)
        return hipErrorInvalidValue;

    // 32-bit saddr byte offsets require each single activation/weight matrix span <= UINT32_MAX.
    const auto fitsU32 = [](std::size_t a, std::size_t b) noexcept {
        return a <= (static_cast<std::size_t>(0xFFFFFFFFu) / (b ? b : 1u));
    };
    const std::size_t uH = static_cast<std::size_t>(invocation.hidden);
    const std::size_t uR = static_cast<std::size_t>(invocation.low_rank);
    const std::size_t uM = static_cast<std::size_t>(invocation.row_capacity);
    if (!fitsU32(uM, 4u * uH) || !fitsU32(4u * uH, uR) ||
        !fitsU32(static_cast<std::size_t>(invocation.w_qkv.n), uH) ||
        !fitsU32(static_cast<std::size_t>(invocation.w_z.n), uH))
        return hipErrorInvalidValue;

    const bool q8_only = isQ8Fast(invocation.hc_down) && isQ8Fast(invocation.hc_up) &&
        isQ8Fast(invocation.w_qkv) && isQ8Fast(invocation.w_z) && isQ8Fast(invocation.ssm_out) &&
        (invocation.hidden % 64) == 0 &&
        (invocation.injection.encoding == WeightEncoding::Absent ||
         invocation.injection.encoding == WeightEncoding::FP32) &&
        invocation.w_a.encoding != WeightEncoding::NativeQuantised &&
        invocation.w_b.encoding != WeightEncoding::NativeQuantised;

    const bool short_chunk = (invocation.row_capacity <= 128);
    const void *fn = q8_only
        ? (short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<false, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<false, false>))
        : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<true, false>);

    int prev_device = -1;
    (void)hipGetDevice(&prev_device);
    hipError_t err = hipSetDevice(device);
    if (err != hipSuccess) return err;

    int cu_count = 0;
    err = hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, device);
    if (err != hipSuccess || cu_count <= 0)
    {
        if (prev_device >= 0) (void)hipSetDevice(prev_device);
        return err != hipSuccess ? err : hipErrorInvalidDevice;
    }
    int blocks_per_cu = 0;
    err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, fn, kThreads, 0);
    if (prev_device >= 0) (void)hipSetDevice(prev_device);
    if (err != hipSuccess || blocks_per_cu <= 0)
        return err != hipSuccess ? err : hipErrorInvalidConfiguration;

    PrefillGDNInvocation bound = invocation;
    const ScratchLayout L = computeScratchLayout(
        bound.row_capacity, bound.hidden, bound.low_rank, bound.n_k_heads, bound.n_v_heads);
    bound.scratch_off[kOffMixedQ8] = L.mixed_q8_off;
    bound.scratch_off[kOffMixedScales] = L.mixed_scales_off;
    bound.scratch_off[kOffInjPartials] = L.inj_partials_off;
    bound.scratch_off[kOffNormQ8] = L.norm_q8_off;
    bound.scratch_off[kOffNormScales] = L.norm_scales_off;
    bound.scratch_off[kOffDownPartials] = L.down_partials_off;
    bound.scratch_off[kOffDownP] = L.down_p_off;
    bound.scratch_off[kOffDownR] = L.down_r_off;
    bound.scratch_off[kOffDownPs] = L.down_ps_off;
    bound.scratch_off[kOffDownRs] = L.down_rs_off;
    bound.scratch_off[kOffQNorm] = L.q_norm_off;
    bound.scratch_off[kOffKNorm] = L.k_norm_off;
    bound.scratch_off[kOffGdnOutQ8] = L.gdn_out_q8_off;
    bound.scratch_off[kOffGdnOutScales] = L.gdn_out_scales_off;
    bound.scratch_off[kOffOutPartials] = L.out_partials_off;
    bound.scratch_off[kOffWyW] = L.wy_w_off;
    bound.scratch_off[kOffWyU] = L.wy_u_off;
    bound.scratch_off[kOffWyQkt] = L.wy_qkt_off;
    bound.scratch_off[kOffWySh] = L.wy_sh_off;
    bound.scratch_off[kOffWyG] = L.wy_g_off;
    if (!q8_only)
    {
        if (!rocmNativeEmbeddingIQTableView(device, &bound.iq_tables))
            return hipErrorInvalidValue;
    }

    admission.invocation = bound;
    admission.function = fn;
    admission.device = device;
    admission.grid = static_cast<unsigned>(cu_count * blocks_per_cu);
    admission.general_codebooks = !q8_only;
    return hipSuccess;
}

hipError_t launchROCmRetainedPrefillGDN(
    const PrefillGDNAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid == 0u ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    void *args[] = {const_cast<PrefillGDNInvocation *>(&admission.invocation)};
    return hipLaunchKernel(
        admission.function,
        dim3(admission.grid),
        dim3(kThreads),
        args,
        0,
        stream);
}

} // namespace llaminar2::rocm::retained_prefill_gdn
