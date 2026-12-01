/**
 * @file ROCmRetainedPrefillQSA.hip
 * @brief Spill-free resident ROCm cooperative QSA Pre-Attention & Post-Attention Prefill megakernels.
 *
 * Compiles with ZERO VGPR/SGPR spills across both gfx906 (MI50: 3 CTAs/CU = 180 CTAs,
 * 18,432 B LDS) and gfx1100 (RDNA3) and supports ALL 18 NativeQuantised codebooks
 * (0, 4..17, 19, 23, 24) plus BF16/FP16/FP32 indexer and injection projections.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSA.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"

#include <cmath>
#include <cstdint>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::retained_prefill_qsa
{
namespace
{
    constexpr int kThreads = 256;
    constexpr int kHeadDim = 256;
    constexpr std::size_t kBarrierBytes = 512u;

    __host__ __device__ __forceinline__ std::size_t align64(std::size_t v) noexcept
    {
        return (v + 63u) & ~std::size_t(63u);
    }

    __device__ __forceinline__ int freshTid() noexcept
    {
        int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__("" : "+v"(t));
#endif
        return t;
    }

    __device__ __forceinline__ float shflXor32(float v, int mask) noexcept
    {
#if defined(__GFX9__)
        return __shfl_xor(v, mask, 64);
#else
        return __shfl_xor(v, mask, 32);
#endif
    }

    __host__ __device__ __forceinline__ int selectHCDownSplitK(int live_rows, int k_blocks) noexcept
    {
        int sk = (live_rows <= 128) ? 12 : 6;
        if (sk > k_blocks) sk = (k_blocks > 0) ? k_blocks : 1;
        return sk;
    }

    template <bool ShortChunk>
    __host__ __device__ __forceinline__ int q8MTiles(int live_rows) noexcept
    {
        if constexpr (ShortChunk)
            return (live_rows + 31) >> 5;
        else
            return (live_rows + 63) >> 6;
    }

    __host__ __device__ __forceinline__ int selectIndexerSplitK(int live_rows, int n_cols, int k_tiles16) noexcept
    {
        const int mTiles = (live_rows + 63) >> 6;
        const int nTiles = (n_cols + 63) >> 6;
        const int base = (mTiles * nTiles > 0) ? (mTiles * nTiles) : 1;
        int sk = 180 / base;
        if (sk > 16) sk = 16;
        if (sk < 1) sk = 1;
        if (sk > k_tiles16) sk = (k_tiles16 > 0) ? k_tiles16 : 1;
        return sk;
    }

    __host__ __device__ __forceinline__ int selectWoSplitK(int live_rows, int k_blocks) noexcept
    {
        int sk = (live_rows <= 64) ? 2 : 1;
        if (sk > k_blocks) sk = (k_blocks > 0) ? k_blocks : 1;
        return sk;
    }

    // Pre-Attention scratch offset indices
    constexpr int kPreOffMixedQ8      = 0;
    constexpr int kPreOffMixedScales  = 1;
    constexpr int kPreOffInjPartials  = 2;
    constexpr int kPreOffNormQ8       = 3;
    constexpr int kPreOffNormScales   = 4;
    constexpr int kPreOffDownPartials = 5;
    constexpr int kPreOffDownP        = 6;
    constexpr int kPreOffDownR        = 7;
    constexpr int kPreOffDownPs       = 8;
    constexpr int kPreOffDownRs       = 9;
    constexpr int kPreOffIdxPartials  = 10;

    // Post-Attention scratch offset indices
    constexpr int kPostOffAttnQ8      = 0;
    constexpr int kPostOffAttnScales  = 1;
    constexpr int kPostOffWoPartials  = 2;

    struct PreScratchLayout
    {
        std::size_t mixed_q8_off = 0;
        std::size_t mixed_scales_off = 0;
        std::size_t inj_partials_off = 0;
        std::size_t norm_q8_off = 0;
        std::size_t norm_scales_off = 0;
        std::size_t down_partials_off = 0;
        std::size_t down_p_off = 0;
        std::size_t down_r_off = 0;
        std::size_t down_ps_off = 0;
        std::size_t down_rs_off = 0;
        std::size_t idx_partials_off = 0;
        std::size_t total_bytes = 0;
    };

    __host__ __device__ __forceinline__ PreScratchLayout computePreScratchLayout(
        int row_cap, int hidden, int low_rank) noexcept
    {
        PreScratchLayout L{};
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t H = static_cast<std::size_t>(hidden > 0 ? hidden : 1);
        const std::size_t R = static_cast<std::size_t>(low_rank > 0 ? low_rank : 1);

        std::size_t off = kBarrierBytes;
        L.mixed_q8_off = off; off += align64(M * H);
        L.mixed_scales_off = off; off += align64(M * (H / 32u) * sizeof(float));
        const std::size_t overlay_base = off;

        // Overlay A: HC prefix (Phases 1..3; inj_partials holds 16 floats/row + 4 inv_rms floats/row = 20 floats/row)
        std::size_t a = overlay_base;
        L.inj_partials_off = a; a += align64(M * 20u * sizeof(float));
        L.norm_q8_off = a; a += align64(M * 4u * H);
        L.norm_scales_off = a; a += align64(M * ((4u * H) / 32u) * sizeof(float));
        const std::size_t max_hc_sk_rows = (9u * M > 16u * (M < 128u ? M : 128u))
            ? (9u * M) : (16u * (M < 128u ? M : 128u));
        L.down_partials_off = a; a += align64(max_hc_sk_rows * R * sizeof(float));
        L.down_p_off = a; a += align64(M * R);
        L.down_r_off = a; a += align64(M * R);
        L.down_ps_off = a; a += align64(M * (R / 32u) * sizeof(float));
        L.down_rs_off = a; a += align64(M * (R / 32u) * sizeof(float));

        // Overlay B: Floating indexer split-K partials (max 512 cols x 16 splits)
        std::size_t b = overlay_base;
        L.idx_partials_off = b; b += align64(16u * M * 512u * sizeof(float));

        L.total_bytes = align64(a > b ? a : b);
        return L;
    }

    struct PostScratchLayout
    {
        std::size_t attn_q8_off = 0;
        std::size_t attn_scales_off = 0;
        std::size_t wo_partials_off = 0;
        std::size_t total_bytes = 0;
    };

    __host__ __device__ __forceinline__ PostScratchLayout computePostScratchLayout(
        int row_cap, int hidden, int feature_dim) noexcept
    {
        PostScratchLayout L{};
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t H = static_cast<std::size_t>(hidden > 0 ? hidden : 1);
        const std::size_t F = static_cast<std::size_t>(feature_dim > 0 ? feature_dim : 1);

        std::size_t off = kBarrierBytes;
        L.attn_q8_off = off; off += align64(M * F);
        L.attn_scales_off = off; off += align64(M * (F / 32u) * sizeof(float));
        // Only needed when SK > 1 (M <= 256 -> max 3 * M * H floats)
        const std::size_t max_sk_rows = (M <= 256u) ? (3u * M) : (3u * 256u);
        L.wo_partials_off = off; off += align64(max_sk_rows * H * sizeof(float));
        L.total_bytes = align64(off);
        return L;
    }

    template <unsigned Phase>
    __device__ __forceinline__ void prefillGridSync(void *scratch_base)
    {
        static_assert(Phase < 8u, "Max 8 resident grid barrier phases");
        constexpr unsigned kStride = 65536u;
        constexpr unsigned kMask = kStride - 1u;
        std::uint32_t *counter = reinterpret_cast<std::uint32_t *>(scratch_base) + Phase * 16u;
#if defined(__GFX9__)
        const unsigned members = __builtin_amdgcn_readfirstlane(gridDim.x);
        const unsigned bid0 = __builtin_amdgcn_readfirstlane(blockIdx.x);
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
                if ((cur & ~kMask) != before) break;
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
            const unsigned members = gridDim.x;
            const unsigned add_v = (blockIdx.x == 0u) ? (kStride - members + 1u) : 1u;
            const unsigned old = atomicAdd(counter, add_v);
            const unsigned before = old & ~kMask;
            while ((__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & ~kMask) == before)
            {
            }
        }
        __syncthreads();
        __threadfence();
#endif
    }

    /** @brief Phase-exclusive static LDS union (<= 21,504 B -> 3 CTAs/CU on gfx906!). */
    union alignas(16) PrefillQSAShared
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
        } norm_red; // 2,304 B (<< 21,504 B; both rows stay in VGPRs -> ZERO sV LDS traffic!)
        struct
        {
            struct {
                alignas(16) int4 b0[8][17];
                alignas(16) int4 pad[4];
                alignas(16) int4 b1[8][17];
            } sA[2];
            alignas(16) int4 sB[2][16][17];
            alignas(16) float4 sAS[2][2][20];
            alignas(16) float4 sBS[2][2][16];
        } q8_gemm;
        struct
        {
            alignas(16) int4 sA[2][2][8][9];   // 4,608 B
            alignas(16) int4 sB[2][2][8][17];  // 8,704 B
            alignas(16) float sAs[2][2][32];   // 512 B
            alignas(16) float sBs[2][2][64];   // 1,024 B
        } q8_32; // 14,848 B (32x64 K-parallel BPT=2 tile for M<=128)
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
            alignas(16) float4 sA[2][16][17];
            alignas(16) float4 sB[2][16][17];
        } f_gemm;
    };
    static_assert(sizeof(PrefillQSAShared) <= 21504u, "PrefillQSAShared must stay <= 21,504 B for 3 CTAs/CU on gfx906");

    /** @brief Dedicated <=16 KB LDS for ShortChunk QSAPost -> unlocks 4 CTAs/CU (240 CTAs) on gfx906! */
    struct alignas(16) PrefillQSAPostShortShared
    {
        struct
        {
            alignas(16) int4 sA[2][2][8][9];   // 4,608 B
            alignas(16) int4 sB[2][2][8][17];  // 8,704 B
            alignas(16) float sAs[2][2][32];   //   512 B
            alignas(16) float sBs[2][2][64];   // 1,024 B
        } q8_32; // 14,848 B <= 16,384 B (4 CTAs/CU on gfx906!)
    };
    static_assert(sizeof(PrefillQSAPostShortShared) <= 16384u, "ShortChunk QSAPost LDS must fit 4 CTAs/CU on gfx906");

    // =========================================================================
    // Subgroup-32 and Float4-Group-8 Q8 Quantization Helpers
    // =========================================================================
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

    __device__ __forceinline__ void quantizeFloat4Group8(
        float4 v,
        std::uint32_t *__restrict__ out_q8_u32,
        float *__restrict__ out_scales,
        std::size_t vec_idx,
        std::size_t blk_idx)
    {
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float scale = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = max(-127, min(127, static_cast<int>(rintf(v.x * inv))));
        const int q1 = max(-127, min(127, static_cast<int>(rintf(v.y * inv))));
        const int q2 = max(-127, min(127, static_cast<int>(rintf(v.z * inv))));
        const int q3 = max(-127, min(127, static_cast<int>(rintf(v.w * inv))));
        const std::uint32_t packed =
            (static_cast<std::uint32_t>(q0 & 0xFF)) |
            (static_cast<std::uint32_t>(q1 & 0xFF) << 8u) |
            (static_cast<std::uint32_t>(q2 & 0xFF) << 16u) |
            (static_cast<std::uint32_t>(q3 & 0xFF) << 24u);
        out_q8_u32[vec_idx] = packed;
        if ((threadIdx.x & 7u) == 0u)
            out_scales[blk_idx] = scale;
    }

    /** @brief Bit-exact 16-lane x 2-float Q8_0 quantization (32 floats/block) for ShortChunk 32x32 P3_Up. */
    __device__ __forceinline__ void quantizeFloat2Group16(
        float2 v,
        std::uint16_t *__restrict__ out_q8_u16,
        float *__restrict__ out_scales,
        std::size_t vec2_idx,
        std::size_t blk_idx)
    {
        float amax = fmaxf(fabsf(v.x), fabsf(v.y));
        amax = fmaxf(amax, fastXorF32<8>(amax));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float scale = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q0 = max(-127, min(127, static_cast<int>(rintf(v.x * inv))));
        const int q1 = max(-127, min(127, static_cast<int>(rintf(v.y * inv))));
        out_q8_u16[vec2_idx] = static_cast<std::uint16_t>(
            (static_cast<std::uint32_t>(q0 & 0xFF)) |
            (static_cast<std::uint32_t>(q1 & 0xFF) << 8u));
        if ((threadIdx.x & 15u) == 0u)
            out_scales[blk_idx] = scale;
    }

    __device__ __forceinline__ void quantizeSubgroup32(
        float val,
        int8_t *__restrict__ out_q8,
        float *__restrict__ out_scales,
        std::size_t elem_off,
        std::size_t blk_off)
    {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        float amax = fabsf(val);
        amax = fmaxf(amax, fastXorF32<16>(amax));
        amax = fmaxf(amax, fastXorF32<8>(amax));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float scale = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, static_cast<int>(rintf(val * inv))));
        out_q8[elem_off] = static_cast<int8_t>(q);
        if (lane == 0) out_scales[blk_off] = scale;
    }

    __device__ __forceinline__ uint32_t packHalf2(float a, float b)
    {
        const __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t *>(&h);
    }

    __device__ __forceinline__ float fdot2Pair(uint32_t a_h2, uint32_t b_h2, float acc)
    {
#if defined(__GFX9__) || defined(__GFX11__) || defined(__GFX12__)
        using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));
        Half2Vec av, bv;
        *reinterpret_cast<uint32_t *>(&av) = a_h2;
        *reinterpret_cast<uint32_t *>(&bv) = b_h2;
        return __builtin_amdgcn_fdot2(av, bv, acc, false);
#else
        const float2 af = __half22float2(*reinterpret_cast<const __half2 *>(&a_h2));
        const float2 bf = __half22float2(*reinterpret_cast<const __half2 *>(&b_h2));
        return __fadd_rn(acc, __fadd_rn(__fmul_rn(af.x, bf.x), __fmul_rn(af.y, bf.y)));
#endif
    }

    __device__ __forceinline__ void quantizeTwoTermSubgroup32(
        float val,
        int8_t *__restrict__ p_q8, float *__restrict__ p_scale,
        int8_t *__restrict__ r_q8, float *__restrict__ r_scale,
        std::size_t elem_off, std::size_t blk_off)
    {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        float amax = fabsf(val);
        amax = fmaxf(amax, shflXor32(amax, 16));
        amax = fmaxf(amax, shflXor32(amax, 8));
        amax = fmaxf(amax, shflXor32(amax, 4));
        amax = fmaxf(amax, shflXor32(amax, 2));
        amax = fmaxf(amax, shflXor32(amax, 1));
        const float ps = amax * (1.0f / 127.0f);
        const float pinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qp = max(-127, min(127, static_cast<int>(rintf(val * pinv))));
        p_q8[elem_off] = static_cast<int8_t>(qp);
        if (lane == 0) p_scale[blk_off] = ps;

        const float res = val - static_cast<float>(qp) * ps;
        float ramax = fabsf(res);
        ramax = fmaxf(ramax, shflXor32(ramax, 16));
        ramax = fmaxf(ramax, shflXor32(ramax, 8));
        ramax = fmaxf(ramax, shflXor32(ramax, 4));
        ramax = fmaxf(ramax, shflXor32(ramax, 2));
        ramax = fmaxf(ramax, shflXor32(ramax, 1));
        const float rs = ramax * (1.0f / 127.0f);
        const float rinv = (ramax > 0.0f) ? (127.0f / ramax) : 0.0f;
        const int qr = max(-127, min(127, static_cast<int>(rintf(res * rinv))));
        r_q8[elem_off] = static_cast<int8_t>(qr);
        if (lane == 0) r_scale[blk_off] = rs;
    }

    // =========================================================================
    // Universal All-18-Codebook K32 Block Dot (0, 4..17, 19, 23, 24)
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
        default: __builtin_trap(); return 0.0f;
        }
    }

    // =========================================================================
    // Phase 0: QSA PrepareReplay (replay_out + row_params_out[0..row_capacity-1])
    // =========================================================================
    __device__ __forceinline__ void phase0PrepareReplay(
        const PrefillQSAPreInvocation &inv,
        int live_rows)
    {
        const int prefix = __builtin_amdgcn_readfirstlane(*inv.d_cached_tokens);
        const int cursor = __builtin_amdgcn_readfirstlane(*inv.d_ring_head);
        const int cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
        const int first_pos = __builtin_amdgcn_readfirstlane(
            inv.position_ids_device ? inv.position_ids_device[0] : inv.first_position);
        if (cursor < 0 || cursor >= cap || prefix < 0 || prefix > cap ||
            static_cast<long long>(prefix) + live_rows > cap || first_pos < prefix)
            __builtin_trap();
        const int origin = (cursor >= prefix) ? (cursor - prefix) : (cursor - prefix + cap);

        const int tid = freshTid();
        const int gtid = static_cast<int>(blockIdx.x) * kThreads + tid;
        if (gtid == 0)
            *inv.replay_out = {prefix, live_rows, first_pos - prefix};
        const int stride = static_cast<int>(gridDim.x) * kThreads;
        for (int row = gtid; row < inv.row_capacity; row += stride)
        {
            if (row >= live_rows)
            {
                inv.row_params_out[row] = {};
            }
            else
            {
                const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (first_pos + row);
                inv.row_params_out[row] = {prefix + row + 1, cap, pos, 0, origin, cap};
            }
        }
    }

    // =========================================================================
    // Phase 1: Optional HC Write + BranchRMSNorm + SingleQ8(norm) + FP32 Inj
    //   Single-pass float4 register cache; emits inv_rms_out and skips normalized_out
    //   write on the fast path (saving 20.97 MB/layer HBM traffic!).
    // =========================================================================
    template <bool ShortChunk, bool SkipNormStore>
    __device__ __forceinline__ void phase1HCWriteNormQ8Inj(
        const PrefillQSAPreInvocation &inv,
        PrefillQSAShared &smem,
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
        if constexpr (SkipNormStore && !ShortChunk)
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
                    smem.norm_red.sums2w[db][half][l128] = __fadd_rn(p_even, p_odd);
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    if (l128 < 64u && valid)
                    {
                        float sum = __fadd_rn(smem.norm_red.sums2w[db][half][l128], smem.norm_red.sums2w[db][half][l128 + 64u]);
                        #pragma unroll
                        for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                        {
                            const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                            if (l128 < stride) sum = __fadd_rn(sum, partner);
                        }
                        if (l128 == 0u) smem.norm_red.sums2w[db][half][0] = sum;
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    const float ir = valid
                        ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm_red.sums2w[db][half][0], H, inv.hc_eps)
                        : 0.0f;
                    if (valid && l128 == 0u) inv_rms_out[t0] = ir;

                    float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
                    float ao0 = 0.0f, ao1 = 0.0f, ao2 = 0.0f, ao3 = 0.0f;
                    const unsigned elane = static_cast<unsigned>(freshTid());
                    const unsigned ehalf = elane >> 7;
                    const unsigned el128 = elane & 127u;
                    if (valid)
                    {
                        const float4 *__restrict__ gain4 = reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(branch) * uH);
                        std::uint32_t *__restrict__ code0 = reinterpret_cast<std::uint32_t *>(norm_q8 + b0);
                        float *__restrict__ sc0 = norm_scales + (b0 >> 5);
                        const float4 *__restrict__ w_b = w_inj4 + static_cast<std::size_t>(branch) * vh;
                        #pragma unroll
                        for (unsigned k = 0u; k < 5u; ++k)
                        {
                            const unsigned idx = k * 128u + el128;
                            const float4 g = gain4[idx];
                            const float4 q0 = c[k];
                            const float4 n0 = make_float4(
                                qwen4exp::branch_norm_native::normalizedElement(q0.x, ir, g.x),
                                qwen4exp::branch_norm_native::normalizedElement(q0.y, ir, g.y),
                                qwen4exp::branch_norm_native::normalizedElement(q0.z, ir, g.z),
                                qwen4exp::branch_norm_native::normalizedElement(q0.w, ir, g.w));
                            quantizeFloat4Group8(n0, code0 + k * 128u, sc0 + k * 16u, el128, el128 >> 3);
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
                        const unsigned sg = el128 >> 5;
                        auto redSg = [&](float v, int j, unsigned sg_off) __attribute__((always_inline)) {
                            v += fastXorF32<16>(v); v += fastXorF32<8>(v);
                            v += fastXorF32<4>(v);  v += fastXorF32<2>(v); v += fastXorF32<1>(v);
                            if ((el128 & 31u) == 0u) smem.norm_red.inj2w[db][ehalf][j][sg + sg_off] = v;
                        };
                        redSg(ae0, 0, 0u); redSg(ae1, 1, 0u); redSg(ae2, 2, 0u); redSg(ae3, 3, 0u);
                        redSg(ao0, 0, 4u); redSg(ao1, 1, 4u); redSg(ao2, 2, 4u); redSg(ao3, 3, 4u);
                        __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                        if (valid && el128 < 4u)
                        {
                            float t = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < 8; ++s) t += smem.norm_red.inj2w[db][ehalf][el128][s];
                            inj_partials[static_cast<std::size_t>(t0) * 4u + el128] = t;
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
                smem.norm_red.sums0[lane] = p0;
                smem.norm_red.sums1[lane] = p1;
#if defined(__GFX9__)
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                if (lane < 64u)
                {
                    const float left = __fadd_rn(smem.norm_red.sums0[lane], smem.norm_red.sums0[lane + 128u]);
                    const float right = __fadd_rn(smem.norm_red.sums0[lane + 64u], smem.norm_red.sums0[lane + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (lane < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (lane == 0u) smem.norm_red.sums0[0] = sum;
                }
                else if (lane < 128u && has_r1)
                {
                    const unsigned l = lane - 64u;
                    const float left = __fadd_rn(smem.norm_red.sums1[l], smem.norm_red.sums1[l + 128u]);
                    const float right = __fadd_rn(smem.norm_red.sums1[l + 64u], smem.norm_red.sums1[l + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (l < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (l == 0u) smem.norm_red.sums1[0] = sum;
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(smem.norm_red.sums0[0], H, inv.hc_eps);
                const float ir1 = has_r1
                    ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm_red.sums1[0], H, inv.hc_eps)
                    : 0.0f;
#else
                const float sq0 = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    p0, smem.norm_red.sums0, lane, true);
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(sq0, H, inv.hc_eps);
                float ir1 = 0.0f;
                if (has_r1)
                {
                    const float sq1 = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        p1, smem.norm_red.sums1, lane, true);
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
                        if ((elane & 31u) == 0u) smem.norm_red.inj[j][sg] = v;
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
                        for (int s = 0; s < 8; ++s) t += smem.norm_red.inj[elane][s];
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

        #pragma unroll 1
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
                    partial, smem.norm_red.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;

                const auto *gain4 = reinterpret_cast<const float4 *>(inv.norm_gain + static_cast<std::size_t>(branch) * uH);
                auto *norm4 = reinterpret_cast<float4 *>(inv.normalized_out + base);
                auto *code4 = reinterpret_cast<std::uint32_t *>(norm_q8 + base);
                float *sc_out = norm_scales + (base >> 5);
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
                        if ((lane & 31u) == 0u) smem.norm_red.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm_red.inj[lane][s];
                        inj_partials[static_cast<std::size_t>(task) * 4u + lane] = t;
                    }
                    __syncthreads();
                }
            }
            else
            {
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
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sum_sq, smem.norm_red.sums0, lane, true);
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
                        if ((lane & 31u) == 0u) smem.norm_red.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm_red.inj[lane][s];
                        inj_partials[static_cast<std::size_t>(task) * 4u + lane] = t;
                    }
                    __syncthreads();
                }
            }
        }
    }

    __device__ __forceinline__ void phase1bReduceInject(
        const PrefillQSAPreInvocation &inv,
        const float *__restrict__ inj_partials,
        int live_rows)
    {
        if (inv.injection.encoding != WeightEncoding::FP32 || !inv.injection_out)
            return;
        const int total_elems = live_rows * 4;
        const int total_ctas = (total_elems + kThreads - 1) / kThreads;
        const int tid = freshTid();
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
    // Reusable Fast Double-Buffered 64x64 Q8_0 GEMM (optional Wq Q/gate split!)
    // =========================================================================
    template <bool SplitQGate>
    __device__ __forceinline__ void phaseQ8Gemm64x64(
        PrefillQSAShared &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int row_cap)
    {
        constexpr int Rows = 64, Cols = 64, Words = 8, BPT = 2;
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uM + Rows - 1u) >> 6);
        const unsigned colTiles = __builtin_amdgcn_readfirstlane((nCols + Cols - 1u) >> 6);
        const unsigned sk = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(split_k));
        const unsigned qCols = SplitQGate ? __builtin_amdgcn_readfirstlane(nCols >> 1) : nCols;

        #pragma unroll 1
        for (int gtile = static_cast<int>(blockIdx.x); gtile < tile_end; gtile += static_cast<int>(gridDim.x))
        {
            if (gtile < tile_begin) continue;
            const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
            const unsigned sk_id = __builtin_amdgcn_readfirstlane(sk > 1u ? (tile % sk) : 0u);
            const unsigned mn = __builtin_amdgcn_readfirstlane(sk > 1u ? (tile / sk) : tile);
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((mn % rowTiles) * Rows);
            const unsigned colBase = __builtin_amdgcn_readfirstlane((mn / rowTiles) * Cols);
            const unsigned kBegin = __builtin_amdgcn_readfirstlane((kBlocks * sk_id) / sk);
            const unsigned kEnd   = __builtin_amdgcn_readfirstlane((kBlocks * (sk_id + 1u)) / sk);
            if (kBegin >= kEnd) continue;
            const bool mFull = (rowBase + Rows <= uM);
            const bool nFull = (colBase + Cols <= nCols);

            uint4 d0, d1;
            unsigned sc_raw;
            const auto *ap_s = readfirstlanePtr(a_q8);
            const auto *as_s = readfirstlanePtr(a_scales);
            const auto *wp_s = readfirstlanePtr(W.payload);
            const auto *ws_s = readfirstlanePtr(W.scales);
            auto issue = [&](unsigned blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1u < kEnd);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gm = rowBase + static_cast<unsigned>(idx64);
                    if (kFull && mFull)
                    {
                        const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(kBlocks) + static_cast<std::uint32_t>(gb);
                        const std::uint32_t aoff = ab * 32u;
                        d0 = loadSAddrU4(ap_s, aoff);
                        d1 = loadSAddrU4(ap_s, aoff + 16u);
                        sc_raw = loadSAddrU32(as_s, ab * 4u);
                    }
                    else if (gb < kEnd && gm < uM)
                    {
                        const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(kBlocks) + static_cast<std::uint32_t>(gb);
                        const std::uint32_t aoff = ab * 32u;
                        d0 = loadSAddrU4(ap_s, aoff);
                        d1 = loadSAddrU4(ap_s, aoff + 16u);
                        sc_raw = loadSAddrU32(as_s, ab * 4u);
                    }
                    else
                    {
                        d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    if (kFull && nFull)
                    {
                        const std::uint32_t wb = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(nCols) + static_cast<std::uint32_t>(gn);
                        const std::uint32_t woff = wb * 32u;
                        d0 = loadSAddrU4(wp_s, woff);
                        d1 = loadSAddrU4(wp_s, woff + 16u);
                        sc_raw = loadSAddrU16(ws_s, wb * 2u);
                    }
                    else if (gb < kEnd && gn < nCols)
                    {
                        const std::uint32_t wb = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(nCols) + static_cast<std::uint32_t>(gn);
                        const std::uint32_t woff = wb * 32u;
                        d0 = loadSAddrU4(wp_s, woff);
                        d1 = loadSAddrU4(wp_s, woff + 16u);
                        sc_raw = loadSAddrU16(ws_s, wb * 2u);
                    }
                    else
                    {
                        d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8_gemm.sB);
                auto *sASF = reinterpret_cast<float (*)[2][80]>(smem.q8_gemm.sAS);
                auto *sBSF = reinterpret_cast<float (*)[2][64]>(smem.q8_gemm.sBS);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[68]>(bp ? smem.q8_gemm.sA[buf].b1 : smem.q8_gemm.sA[buf].b0);
                    sA32[0][idx64] = static_cast<int32_t>(d0.x);
                    sA32[1][idx64] = static_cast<int32_t>(d0.y);
                    sA32[2][idx64] = static_cast<int32_t>(d0.z);
                    sA32[3][idx64] = static_cast<int32_t>(d0.w);
                    sA32[4][idx64] = static_cast<int32_t>(d1.x);
                    sA32[5][idx64] = static_cast<int32_t>(d1.y);
                    sA32[6][idx64] = static_cast<int32_t>(d1.z);
                    sA32[7][idx64] = static_cast<int32_t>(d1.w);
                    sASF[buf][bp][idx64] = __uint_as_float(sc_raw);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp * Words;
                    sB32[buf][kg + 0][idx64] = static_cast<int32_t>(d0.x);
                    sB32[buf][kg + 1][idx64] = static_cast<int32_t>(d0.y);
                    sB32[buf][kg + 2][idx64] = static_cast<int32_t>(d0.z);
                    sB32[buf][kg + 3][idx64] = static_cast<int32_t>(d0.w);
                    sB32[buf][kg + 4][idx64] = static_cast<int32_t>(d1.x);
                    sB32[buf][kg + 5][idx64] = static_cast<int32_t>(d1.y);
                    sB32[buf][kg + 6][idx64] = static_cast<int32_t>(d1.z);
                    sB32[buf][kg + 7][idx64] = static_cast<int32_t>(d1.w);
                    sBSF[buf][bp][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc_raw)));
                }
            };

            float sum[4][4]{};
            issue(kBegin);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (unsigned gb = kBegin; gb < kEnd; gb += 2u)
            {
                const bool hasNext = (gb + 2u < kEnd);
                if (hasNext) issue(gb + 2u);
                const int ctid = freshTid();
                const int lr4 = ctid & 15;
                const int lc4 = ctid >> 4;
                auto doSlot = [&](int slot) __attribute__((always_inline)) {
                    if (gb + static_cast<unsigned>(slot) >= kEnd) return;
                    int dot[4][4];
                    const int4 (*sAsel)[17] = (slot == 0) ? smem.q8_gemm.sA[cur].b0 : smem.q8_gemm.sA[cur].b1;
                    int4 av_cur = sAsel[0][lr4];
                    int4 bv_cur = smem.q8_gemm.sB[cur][slot * Words + 0][lc4];
                    float4 asv{}, bsv{};
                    #pragma unroll
                    for (int word = 0; word < Words; ++word)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (word < Words - 1)
                        {
                            av_nxt = sAsel[word + 1][lr4];
                            bv_nxt = smem.q8_gemm.sB[cur][slot * Words + word + 1][lc4];
                        }
                        else
                        {
                            // Overlap scale LDS fetch with the final 16 v_dot4 instructions.
                            asv = smem.q8_gemm.sAS[cur][slot][lr4];
                            bsv = smem.q8_gemm.sBS[cur][slot][lc4];
                        }
                        const int a[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int b[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                dot[r][c] = (word == 0)
                                    ? rocm_integer_contract::signedDot4(a[r], b[c], 0)
                                    : rocm_integer_contract::signedDot4(a[r], b[c], dot[r][c]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {asv.x, asv.y, asv.z, asv.w};
                    const float bf[4] = {bsv.x, bsv.y, bsv.z, bsv.w};
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                            sum[r][c] = fmaf(af[r] * bf[c], static_cast<float>(dot[r][c]), sum[r][c]);
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            {
                const int etid = freshTid();
                const int lr = (etid & 15) * 4;
                const int lc = (etid >> 4) * 4;
                if constexpr (SplitQGate)
                {
                    // colBase is a multiple of 64 and head_dim == 256 -> entire 64-col tile belongs to Q or fa_gate!
                    const unsigned head = colBase >> 9;
                    const unsigned within = colBase & 511u;
                    const bool is_gate = (within >= 256u);
                    const unsigned dst_col = head * 256u + (is_gate ? (within - 256u) : within) + static_cast<unsigned>(lc);
                    float *base_dst = is_gate ? dst_gate : dst_primary;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                            *reinterpret_cast<float4 *>(base_dst + static_cast<std::size_t>(gr) * qCols + dst_col) =
                                make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
                    }
                }
                else
                {
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    float *plane = dst_primary + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(row_cap) * nCols;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            float *row_dst = plane + static_cast<std::size_t>(gr) * nCols;
                            if (nFull || gc + 3u < nCols)
                                *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
                            else
                            {
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = sum[r][c];
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Persistent 32x64 K-parallel (BPT=2) Q8_0 GEMM for short chunks (M <= 128).
     *
     * Supports fused Q/fa_gate output splitting when SplitQGate == true.
     */
    template <bool SplitQGate, typename SmemT>
    __device__ __forceinline__ void phaseQ8Gemm32x64K2(
        SmemT &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int row_cap)
    {
        constexpr int BM = 32, BN = 64, BPT = 2;
        const unsigned uM = static_cast<unsigned>(M);
        const unsigned nCols = static_cast<unsigned>(N);
        const unsigned bpr = static_cast<unsigned>(K >> 5);
        const unsigned qCols = nCols >> 1;
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += static_cast<int>(gridDim.x))
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(local % split_k);
            const int mn = __builtin_amdgcn_readfirstlane(local / split_k);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const unsigned rowBase = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(mt * BM));
            const unsigned colBase = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(nt * BN));
            const int b0 = __builtin_amdgcn_readfirstlane((static_cast<int>(bpr) * sk_id) / split_k);
            const int b1 = __builtin_amdgcn_readfirstlane((static_cast<int>(bpr) * (sk_id + 1)) / split_k);
            if (b0 >= b1) continue;
            const bool mFull = (rowBase + static_cast<unsigned>(BM) <= uM);
            const bool nFull = (colBase + static_cast<unsigned>(BN) <= nCols);

            uint4 v0{}, v1{};
            uint32_t sc = 0u;
            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1 < b1);
                if (t < 64)
                {
                    const int bp_st = t & 1;
                    const int idx32 = t >> 1;
                    const int gb = blkBase + bp_st;
                    const unsigned gm = rowBase + static_cast<unsigned>(idx32);
                    if ((kFull || gb < b1) && (mFull || gm < uM))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(gb);
                        const std::uint32_t aoff = lin * 32u;
                        const auto *ap = readfirstlanePtr(a_q8);
                        v0 = loadSAddrU4(ap, aoff);
                        v1 = loadSAddrU4(ap, aoff + 16u);
                        sc = loadSAddrU32(readfirstlanePtr(a_scales), lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blkBase + bp_st;
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    if ((kFull || gb < b1) && (nFull || gn < nCols))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(nCols) + static_cast<std::uint32_t>(gn);
                        const std::uint32_t woff = lin * 32u;
                        const auto *wp = readfirstlanePtr(W.payload);
                        v0 = loadSAddrU4(wp, woff);
                        v1 = loadSAddrU4(wp, woff + 16u);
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
                if (t < 64)
                {
                    const int bp_st = t & 1;
                    const int idx32 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sA[buf][bp_st]);
                    sA32[0][idx32] = static_cast<int32_t>(v0.x);
                    sA32[1][idx32] = static_cast<int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<int32_t>(v0.z);
                    sA32[3][idx32] = static_cast<int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<int32_t>(v1.x);
                    sA32[5][idx32] = static_cast<int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<int32_t>(v1.z);
                    sA32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sAs[buf][bp_st][idx32] = __uint_as_float(sc);
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    auto *sB32 = reinterpret_cast<int32_t (*)[68]>(smem.q8_32.sB[buf][bp_st]);
                    sB32[0][idx64] = static_cast<int32_t>(v0.x);
                    sB32[1][idx64] = static_cast<int32_t>(v0.y);
                    sB32[2][idx64] = static_cast<int32_t>(v0.z);
                    sB32[3][idx64] = static_cast<int32_t>(v0.w);
                    sB32[4][idx64] = static_cast<int32_t>(v1.x);
                    sB32[5][idx64] = static_cast<int32_t>(v1.y);
                    sB32[6][idx64] = static_cast<int32_t>(v1.z);
                    sB32[7][idx64] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sBs[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float sum[4][4]{};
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
                const int ks = tc >> 7;
                const int mr4 = tc & 7;
                const int nc4 = (tc >> 3) & 15;
                if (blk + ks < b1)
                {
                    int32_t dot[4][4];
                    int4 av_cur = smem.q8_32.sA[cur][ks][0][mr4];
                    int4 bv_cur = smem.q8_32.sB[cur][ks][0][nc4];
                    float4 as4{}, bs4{};
                    #pragma unroll
                    for (int kg = 0; kg < 8; ++kg)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (kg < 7)
                        {
                            av_nxt = smem.q8_32.sA[cur][ks][kg + 1][mr4];
                            bv_nxt = smem.q8_32.sB[cur][ks][kg + 1][nc4];
                        }
                        else
                        {
                            as4 = reinterpret_cast<const float4 *>(smem.q8_32.sAs[cur][ks])[mr4];
                            bs4 = reinterpret_cast<const float4 *>(smem.q8_32.sBs[cur][ks])[nc4];
                        }
                        const int32_t ax[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t bx[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                dot[r][c] = (kg == 0)
                                    ? rocm_integer_contract::signedDot4(ax[r], bx[c], 0)
                                    : rocm_integer_contract::signedDot4(ax[r], bx[c], dot[r][c]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                            sum[r][c] = fmaf(af[r] * bf[c], static_cast<float>(dot[r][c]), sum[r][c]);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[64]>(&smem.q8_32);
            const int etid = freshTid();
            const int ks_out = etid >> 7;
            const int lr = (etid & 7) * 4;
            const int lc = ((etid >> 3) & 15) * 4;
            if (ks_out == 1)
            {
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<float4 *>(&sRed[lr + r][lc]) =
                        make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
            }
            __syncthreads();
            if (ks_out == 0)
            {
                if constexpr (SplitQGate)
                {
                    const unsigned head = colBase >> 9;
                    const unsigned within = colBase & 511u;
                    const bool is_gate = (within >= 256u);
                    const unsigned dst_col = head * 256u + (is_gate ? (within - 256u) : within) + static_cast<unsigned>(lc);
                    float *base_dst = is_gate ? dst_gate : dst_primary;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[lr + r][lc]);
                            *reinterpret_cast<float4 *>(base_dst + static_cast<std::size_t>(gr) * qCols + dst_col) =
                                make_float4(sum[r][0] + r1.x, sum[r][1] + r1.y, sum[r][2] + r1.z, sum[r][3] + r1.w);
                        }
                    }
                }
                else
                {
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    float *plane = dst_primary + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(row_cap) * nCols;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[lr + r][lc]);
                            const float o0 = sum[r][0] + r1.x;
                            const float o1 = sum[r][1] + r1.y;
                            const float o2 = sum[r][2] + r1.z;
                            const float o3 = sum[r][3] + r1.w;
                            float *row_dst = plane + static_cast<std::size_t>(gr) * nCols;
                            if (nFull || gc + 3u < nCols)
                                *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(o0, o1, o2, o3);
                            else
                            {
                                const float ov[4] = {o0, o1, o2, o3};
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = ov[c];
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    template <bool SplitQGate, bool ShortChunk, typename SmemT>
    __device__ __forceinline__ void phaseQ8GemmDispatch(
        SmemT &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int row_cap)
    {
        if constexpr (ShortChunk)
            phaseQ8Gemm32x64K2<SplitQGate>(smem, a_q8, a_scales, W, dst_primary, dst_gate,
                M, N, K, split_k, tile_begin, tile_end, row_cap);
        else
            phaseQ8Gemm64x64<SplitQGate>(smem, a_q8, a_scales, W, dst_primary, dst_gate,
                M, N, K, split_k, tile_begin, tile_end, row_cap);
    }

    // Universal all-18-codebook GEMM fallback (only instantiated in GeneralCodebooks == true kernel)
    template <bool SplitQGate>
    __device__ __forceinline__ void phaseGeneralQuantisedGemm(
        rocm_q8_residual::NativeDecoder &decoder,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int row_cap)
    {
        const int bpr = K >> 5;
        const int tid = freshTid();
        const int total_elems = M * N * split_k;
        const int total_ctas = (total_elems + kThreads - 1) / kThreads;
        const int qCols = N >> 1;
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int idx = c * kThreads + tid;
            if (idx >= total_elems) continue;
            const int sk_id = (split_k > 1) ? (idx % split_k) : 0;
            const int mn = (split_k > 1) ? (idx / split_k) : idx;
            const int row = mn / N;
            const int col = mn - row * N;
            const int b0 = (bpr * sk_id) / split_k;
            const int b1 = (bpr * (sk_id + 1)) / split_k;
            float acc = 0.0f;
            for (int b = b0; b < b1; ++b)
            {
                const std::size_t alin = static_cast<std::size_t>(row) * bpr + b;
                const std::size_t wlin = static_cast<std::size_t>(b) * N + col;
                const int4 *ap = reinterpret_cast<const int4 *>(a_q8 + alin * 32u);
                const int32_t a[8] = {ap[0].x, ap[0].y, ap[0].z, ap[0].w, ap[1].x, ap[1].y, ap[1].z, ap[1].w};
                acc = device_fp32_contract::add(acc, dispatchAllCodebooksBlock(decoder, W, wlin, a, a_scales[alin]));
            }
            if constexpr (SplitQGate)
            {
                const int head = col >> 9;
                const int within = col & 511;
                if (within < 256)
                    dst_primary[static_cast<std::size_t>(row) * qCols + head * 256 + within] = acc;
                else
                    dst_gate[static_cast<std::size_t>(row) * qCols + head * 256 + (within - 256)] = acc;
            }
            else
            {
                dst_primary[(static_cast<std::size_t>(sk_id) * row_cap + row) * N + col] = acc;
            }
        }
    }

    // =========================================================================
    // Phase 2b: HC Down Split-K Reduce + /4-SiLU + Two-Term Q8
    // =========================================================================
    __device__ __forceinline__ void phase2bDownReducePublish(
        const PrefillQSAPreInvocation &inv,
        const float *__restrict__ partials,
        int live_rows, int sk,
        int8_t *__restrict__ down_p, float *__restrict__ down_ps,
        int8_t *__restrict__ down_r, float *__restrict__ down_rs)
    {
        const int R = __builtin_amdgcn_readfirstlane(inv.low_rank);
        const int bpr = R >> 5;
        const int total_blocks = live_rows * bpr;
        const int tid = freshTid();
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_ctas = (total_blocks + 7) / 8;

        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int blk = c * 8 + sg;
            if (blk >= total_blocks) continue;
            const int row = blk / bpr;
            const int b = blk - row * bpr;
            const int col = b * 32 + lane;
            float acc = 0.0f;
            for (int s = 0; s < sk; ++s)
                acc = device_fp32_contract::add(
                    acc, partials[(static_cast<std::size_t>(s) * live_rows + row) * R + col]);
            const std::size_t eoff = static_cast<std::size_t>(row) * R + col;
            if (inv.raw_down_out && inv.raw_down_out != inv.activated_down_out)
                inv.raw_down_out[eoff] = acc;
            const float x = acc * 0.25f;
            const float act = x / (1.0f + __expf(-x));
            inv.activated_down_out[eoff] = act;
            quantizeTwoTermSubgroup32(act, down_p, down_ps, down_r, down_rs, eoff, static_cast<std::size_t>(row) * bpr + b);
        }
    }

    // =========================================================================
    // Phase 3: Fused HC Up (Two-Term Q8) + ResidualRead + SingleQ8(mixed)
    // Eliminates 20.97MB normalized_out write + 41.94MB read_logits_out R+W + P3b barrier!
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk>
    __device__ __forceinline__ bool phase3FusedHCUpReadQ8(
        const PrefillQSAPreInvocation &inv,
        PrefillQSAShared &smem,
        rocm_q8_residual::NativeDecoder &decoder,
        int live_rows,
        const int8_t *__restrict__ pBase, const float *__restrict__ pScBase,
        const int8_t *__restrict__ rBase, const float *__restrict__ rScBase,
        const float *__restrict__ inv_rms_buf,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales)
    {
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int N4 = __builtin_amdgcn_readfirstlane(H * 4);
        const int R = __builtin_amdgcn_readfirstlane(inv.low_rank);
        const int bpr = R >> 5;

        if constexpr (GeneralCodebooks)
        {
            if (inv.hc_up.quantised.codebook_id != 19 || (H & 63) != 0)
            {
                const int tid = freshTid();
                const int total = live_rows * N4;
                const int total_ctas = (total + kThreads - 1) / kThreads;
                for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
                {
                    const int idx = c * kThreads + tid;
                    if (idx >= total) continue;
                    const int gm = idx / N4, gn = idx - gm * N4;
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
    // Phase 3b: Deterministic HC ResidualRead + SingleQ8(mixed)
    // =========================================================================
    __device__ __forceinline__ void phase3bResidualReadQ8(
        const PrefillQSAPreInvocation &inv,
        int live_rows,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales)
    {
        const int tid = freshTid();
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int vh = H >> 2;
        const int bpr = H >> 5;
        const int total_vec = live_rows * vh;
        const int total_ctas = (total_vec + kThreads - 1) / kThreads;

        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int vi = c * kThreads + tid;
            if (vi >= total_vec) continue;
            const int row = vi / vh;
            const int col4 = vi - row * vh;
            const std::size_t rbase = static_cast<std::size_t>(row) * 4u * vh + col4;
            const float4 *n4 = reinterpret_cast<const float4 *>(inv.normalized_out) + rbase;
            const float4 *l4 = reinterpret_cast<const float4 *>(inv.read_logits_out) + rbase;

            float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int b = 0; b < 4; ++b)
            {
                const float4 g = l4[static_cast<std::size_t>(b) * vh];
                const float4 n = n4[static_cast<std::size_t>(b) * vh];
                s.x = appendReadBranch0ULP(s.x, g.x, n.x);
                s.y = appendReadBranch0ULP(s.y, g.y, n.y);
                s.z = appendReadBranch0ULP(s.z, g.z, n.z);
                s.w = appendReadBranch0ULP(s.w, g.w, n.w);
            }
            const float4 mv = make_float4(s.x * 0.25f, s.y * 0.25f, s.z * 0.25f, s.w * 0.25f);
            reinterpret_cast<float4 *>(inv.mixed_out)[vi] = mv;
            quantizeFloat4Group8(mv, reinterpret_cast<std::uint32_t *>(mixed_q8), mixed_scales,
                                 vi, static_cast<std::size_t>(row) * bpr + (col4 >> 3));
        }
    }

    // =========================================================================
    // Phase 4b: Double-Buffered 64x64 BK=16 Floating GEMM (BF16/FP16/FP32)
    //           for qsa_key_proj [128, H] and optional qsa_query_proj [512, H]
    // =========================================================================
    __device__ __forceinline__ float4 loadWeightFloat4(const void *ptr, WeightEncoding enc, std::size_t elem_off)
    {
        if (enc == WeightEncoding::BF16)
        {
            const uint2 v = *reinterpret_cast<const uint2 *>(static_cast<const __hip_bfloat16 *>(ptr) + elem_off);
            const __hip_bfloat162 b0 = *reinterpret_cast<const __hip_bfloat162 *>(&v.x);
            const __hip_bfloat162 b1 = *reinterpret_cast<const __hip_bfloat162 *>(&v.y);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        if (enc == WeightEncoding::FP16)
        {
            const uint2 v = *reinterpret_cast<const uint2 *>(static_cast<const __half *>(ptr) + elem_off);
            const __half2 h0 = *reinterpret_cast<const __half2 *>(&v.x);
            const __half2 h1 = *reinterpret_cast<const __half2 *>(&v.y);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        return *reinterpret_cast<const float4 *>(static_cast<const float *>(ptr) + elem_off);
    }

    __device__ __forceinline__ void phaseFloatingGemm64x64(
        PrefillQSAShared &smem,
        const float *__restrict__ A,
        const MatrixOperand &W,
        float *__restrict__ dst,
        int M, int N, int K,
        int split_k, int row_cap,
        int tile_begin = 0)
    {
        constexpr int BM = 64, BN = 64;
        const WeightEncoding enc = W.encoding;
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 6);
        const int sk = __builtin_amdgcn_readfirstlane(split_k);
        const int totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * sk);
        const int tile_end = __builtin_amdgcn_readfirstlane(tile_begin + totalTiles);

        if ((enc == WeightEncoding::FP16 || enc == WeightEncoding::BF16) && (K & 31) == 0)
        {
            constexpr int BK_PAIRS = 16; // 32 FP16/BF16 elems/tile via v_dot2_f32_f16 (2x FLOP/cycle!)
            const int kTiles = __builtin_amdgcn_readfirstlane(K / (BK_PAIRS * 2));
            const uint16_t *w_f16 = static_cast<const uint16_t *>(W.floating_weights);
            auto *sh_x = reinterpret_cast<uint32_t (*)[BK_PAIRS][68]>(smem.f_gemm.sA);
            auto *sh_w = reinterpret_cast<uint32_t (*)[BK_PAIRS][68]>(smem.f_gemm.sB);

            #pragma unroll 1
            for (int gtile = static_cast<int>(blockIdx.x); gtile < tile_end; gtile += static_cast<int>(gridDim.x))
            {
                if (gtile < tile_begin) continue;
                const int tile = __builtin_amdgcn_readfirstlane(gtile - tile_begin);
                const int sk_id = __builtin_amdgcn_readfirstlane(sk > 1 ? (tile % sk) : 0);
                const int mn = __builtin_amdgcn_readfirstlane(sk > 1 ? (tile / sk) : tile);
                const int m0 = __builtin_amdgcn_readfirstlane((mn % mTiles) * BM);
                const int n0 = __builtin_amdgcn_readfirstlane((mn / mTiles) * BN);
                const int kt0 = __builtin_amdgcn_readfirstlane((kTiles * sk_id) / sk);
                const int kt1 = __builtin_amdgcn_readfirstlane((kTiles * (sk_id + 1)) / sk);
                if (kt0 >= kt1) continue;
                const bool mFull = (m0 + BM <= M);
                const bool nFull = (n0 + BN <= N);

                float4 a0{}, a1{};
                uint4 w4{};
                auto issue = [&](int kt) __attribute__((always_inline)) {
                    const int t = freshTid();
                    const int row64 = t >> 2;
                    const int kp4 = (t & 3) * 4;
                    const int k_elem = kt * (BK_PAIRS * 2) + kp4 * 2;
                    const int gm = m0 + row64;
                    const int gn = n0 + row64;
                    if (mFull || gm < M)
                    {
                        const float4 *ap = reinterpret_cast<const float4 *>(A + static_cast<std::size_t>(gm) * K + k_elem);
                        a0 = ap[0]; a1 = ap[1];
                    }
                    else
                    {
                        a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    if (nFull || gn < N)
                        w4 = *reinterpret_cast<const uint4 *>(w_f16 + static_cast<std::size_t>(gn) * K + k_elem);
                    else
                        w4 = make_uint4(0u, 0u, 0u, 0u);
                };
                auto stage = [&](int buf) __attribute__((always_inline)) {
                    const int t = freshTid();
                    const int row64 = t >> 2;
                    const int kp4 = (t & 3) * 4;
                    sh_x[buf][kp4 + 0][row64] = packHalf2(a0.x, a0.y);
                    sh_x[buf][kp4 + 1][row64] = packHalf2(a0.z, a0.w);
                    sh_x[buf][kp4 + 2][row64] = packHalf2(a1.x, a1.y);
                    sh_x[buf][kp4 + 3][row64] = packHalf2(a1.z, a1.w);
                    if (enc == WeightEncoding::FP16)
                    {
                        sh_w[buf][kp4 + 0][row64] = w4.x;
                        sh_w[buf][kp4 + 1][row64] = w4.y;
                        sh_w[buf][kp4 + 2][row64] = w4.z;
                        sh_w[buf][kp4 + 3][row64] = w4.w;
                    }
                    else
                    {
                        auto bf2ToH2 = [](uint32_t pair) __attribute__((always_inline)) -> uint32_t {
                            const float lo = __uint_as_float((pair & 0xFFFFu) << 16);
                            const float hi = __uint_as_float(pair & 0xFFFF0000u);
                            return packHalf2(lo, hi);
                        };
                        sh_w[buf][kp4 + 0][row64] = bf2ToH2(w4.x);
                        sh_w[buf][kp4 + 1][row64] = bf2ToH2(w4.y);
                        sh_w[buf][kp4 + 2][row64] = bf2ToH2(w4.z);
                        sh_w[buf][kp4 + 3][row64] = bf2ToH2(w4.w);
                    }
                };

                float acc[4][4]{};
                issue(kt0); stage(0); __syncthreads();
                int cur = 0;

                #pragma unroll 1
                for (int kt = kt0; kt < kt1; ++kt)
                {
                    const bool hasNext = (kt + 1 < kt1);
                    if (hasNext) issue(kt + 1);
                    const int ctid = freshTid();
                    const int mr4 = ctid & 15;
                    const int nc4 = ctid >> 4;
                    float4 xv_cur = smem.f_gemm.sA[cur][0][mr4];
                    float4 wv_cur = smem.f_gemm.sB[cur][0][nc4];
                    #pragma unroll 2
                    for (int kk = 0; kk < BK_PAIRS; ++kk)
                    {
                        float4 xv_nxt{}, wv_nxt{};
                        if (kk < BK_PAIRS - 1)
                        {
                            xv_nxt = smem.f_gemm.sA[cur][kk + 1][mr4];
                            wv_nxt = smem.f_gemm.sB[cur][kk + 1][nc4];
                        }
                        const uint32_t xa[4] = {__float_as_uint(xv_cur.x), __float_as_uint(xv_cur.y), __float_as_uint(xv_cur.z), __float_as_uint(xv_cur.w)};
                        const uint32_t wb[4] = {__float_as_uint(wv_cur.x), __float_as_uint(wv_cur.y), __float_as_uint(wv_cur.z), __float_as_uint(wv_cur.w)};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fdot2Pair(xa[i], wb[j], acc[i][j]);
                        xv_cur = xv_nxt;
                        wv_cur = wv_nxt;
                    }
                    if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                {
                    const int etid = freshTid();
                    const int mr = (etid & 15) * 4;
                    const int nc = (etid >> 4) * 4;
                    float *plane = dst + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(row_cap) * N;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        const int gm = m0 + mr + i;
                        if (mFull || gm < M)
                        {
                            const int gn = n0 + nc;
                            float *row_dst = plane + static_cast<std::size_t>(gm) * N;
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
                }
                __syncthreads();
            }
            return;
        }

        constexpr int BK = 16;
        const int kTiles = __builtin_amdgcn_readfirstlane(K / BK);

        #pragma unroll 1
        for (int gtile = static_cast<int>(blockIdx.x); gtile < tile_end; gtile += static_cast<int>(gridDim.x))
        {
            if (gtile < tile_begin) continue;
            const int tile = __builtin_amdgcn_readfirstlane(gtile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(sk > 1 ? (tile % sk) : 0);
            const int mn = __builtin_amdgcn_readfirstlane(sk > 1 ? (tile / sk) : tile);
            const int m0 = __builtin_amdgcn_readfirstlane((mn % mTiles) * BM);
            const int n0 = __builtin_amdgcn_readfirstlane((mn / mTiles) * BN);
            const int kt0 = __builtin_amdgcn_readfirstlane((kTiles * sk_id) / sk);
            const int kt1 = __builtin_amdgcn_readfirstlane((kTiles * (sk_id + 1)) / sk);
            if (kt0 >= kt1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            float4 ar{}, br{};
            auto issue = [&](int kt) __attribute__((always_inline)) {
                const int t = freshTid();
                const int row64 = t >> 2;
                const int k4 = (t & 3) * 4;
                const int k_elem = kt * BK + k4;
                const int gm = m0 + row64;
                const int gn = n0 + row64;
                ar = (mFull || gm < M)
                    ? *reinterpret_cast<const float4 *>(A + static_cast<std::size_t>(gm) * K + k_elem)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                br = (nFull || gn < N)
                    ? loadWeightFloat4(W.floating_weights, enc, static_cast<std::size_t>(gn) * K + k_elem)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                const int row64 = t >> 2;
                const int k4 = (t & 3) * 4;
                auto *sAf = reinterpret_cast<float (*)[16][68]>(smem.f_gemm.sA);
                auto *sBf = reinterpret_cast<float (*)[16][68]>(smem.f_gemm.sB);
                sAf[buf][k4 + 0][row64] = ar.x; sAf[buf][k4 + 1][row64] = ar.y;
                sAf[buf][k4 + 2][row64] = ar.z; sAf[buf][k4 + 3][row64] = ar.w;
                sBf[buf][k4 + 0][row64] = br.x; sBf[buf][k4 + 1][row64] = br.y;
                sBf[buf][k4 + 2][row64] = br.z; sBf[buf][k4 + 3][row64] = br.w;
            };

            float acc[4][4]{};
            issue(kt0); stage(0); __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int kt = kt0; kt < kt1; ++kt)
            {
                const bool hasNext = (kt + 1 < kt1);
                if (hasNext) issue(kt + 1);
                const int ctid = freshTid();
                const int mr4 = ctid & 15;
                const int nc4 = ctid >> 4;
                float4 av_cur = smem.f_gemm.sA[cur][0][mr4];
                float4 bv_cur = smem.f_gemm.sB[cur][0][nc4];
                #pragma unroll 2
                for (int kk = 0; kk < BK; ++kk)
                {
                    float4 av_nxt{}, bv_nxt{};
                    if (kk < BK - 1)
                    {
                        av_nxt = smem.f_gemm.sA[cur][kk + 1][mr4];
                        bv_nxt = smem.f_gemm.sB[cur][kk + 1][nc4];
                    }
                    const float af[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                    const float bf[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i], bf[j], acc[i][j]);
                    av_cur = av_nxt;
                    bv_cur = bv_nxt;
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            {
                const int etid = freshTid();
                const int mr = (etid & 15) * 4;
                const int nc = (etid >> 4) * 4;
                float *plane = dst + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(row_cap) * N;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int gm = m0 + mr + i;
                    if (mFull || gm < M)
                    {
                        const int gn = n0 + nc;
                        float *row_dst = plane + static_cast<std::size_t>(gm) * N;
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
            }
            __syncthreads();
        }
    }

    __device__ __forceinline__ void phaseReduceSplitK(
        const float *__restrict__ partials,
        float *__restrict__ out,
        int M, int N, int sk, int row_cap)
    {
        if (sk <= 1) return;
        const int tid = freshTid();
        const int vn = N >> 2;
        const int total_vec = M * vn;
        const int total_ctas = (total_vec + kThreads - 1) / kThreads;
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int vi = c * kThreads + tid;
            if (vi >= total_vec) continue;
            const int row = vi / vn;
            const int col4 = (vi - row * vn) * 4;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < sk; ++s)
            {
                const float4 p = *reinterpret_cast<const float4 *>(
                    partials + (static_cast<std::size_t>(s) * row_cap + row) * N + col4);
                acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
            }
            *reinterpret_cast<float4 *>(out + static_cast<std::size_t>(row) * N + col4) = acc;
        }
    }

    // =========================================================================
    // Phase 5: Fused Q/K RMSNorm + 64-dim Split-Half RoPE + FP16 KV Ring Append
    //          + Canonical Device ring_head / cached_tokens Advance
    // =========================================================================
    __device__ __forceinline__ float4 wave64NormAndRoPE256(
        float4 v,
        const float *gamma,
        float eps,
        bool do_rope,
        int pos,
        unsigned rotary_dim,
        const float (&inv_freq)[4],
        unsigned lane)
    {
        if (gamma)
        {
            float sum_sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            sum_sq += __shfl_xor(sum_sq, 32);
            sum_sq += __shfl_xor(sum_sq, 16);
            sum_sq += __shfl_xor(sum_sq, 8);
            sum_sq += __shfl_xor(sum_sq, 4);
            sum_sq += __shfl_xor(sum_sq, 2);
            sum_sq += __shfl_xor(sum_sq, 1);
            const float inv_rms = rsqrtf(sum_sq * (1.0f / 256.0f) + eps);
            const float4 g = reinterpret_cast<const float4 *>(gamma)[lane];
            v.x = v.x * inv_rms * g.x; v.y = v.y * inv_rms * g.y;
            v.z = v.z * inv_rms * g.z; v.w = v.w * inv_rms * g.w;
        }
        if (do_rope)
        {
            const unsigned half_rotary = rotary_dim >> 1;
            const unsigned half_lanes = half_rotary >> 2;
            const unsigned partner = (lane < half_lanes)
                ? (lane + half_lanes)
                : ((lane < 2u * half_lanes) ? (lane - half_lanes) : lane);
            const float px = __shfl(v.x, static_cast<int>(partner), 64);
            const float py = __shfl(v.y, static_cast<int>(partner), 64);
            const float pz = __shfl(v.z, static_cast<int>(partner), 64);
            const float pw = __shfl(v.w, static_cast<int>(partner), 64);
            if (lane < 2u * half_lanes)
            {
                const bool is_low = lane < half_lanes;
                const float vals[4] = {v.x, v.y, v.z, v.w};
                const float pvals[4] = {px, py, pz, pw};
                const float fpos = static_cast<float>(pos);
                float out[4];
                #pragma unroll
                for (unsigned c = 0u; c < 4u; ++c)
                {
                    const float angle = fpos * inv_freq[c];
                    const float cv = __cosf(angle);
                    const float sv = __sinf(angle);
                    out[c] = is_low ? (vals[c] * cv - pvals[c] * sv) : (pvals[c] * sv + vals[c] * cv);
                }
                v = make_float4(out[0], out[1], out[2], out[3]);
            }
        }
        return v;
    }

    __device__ __forceinline__ void phase5QKNormRoPEKVAppend(
        const PrefillQSAPreInvocation &inv,
        int live_rows)
    {
        const int tid = freshTid();
        const int prefix = __builtin_amdgcn_readfirstlane(inv.replay_out->prefix_tokens);
        const int cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
        const int origin = __builtin_amdgcn_readfirstlane(inv.row_params_out[0].ring_row_origin);
        const int old_head = __builtin_amdgcn_readfirstlane((origin + prefix) % cap);
        const int n_q = __builtin_amdgcn_readfirstlane(inv.local_q_heads);
        const int n_kv = __builtin_amdgcn_readfirstlane(inv.local_kv_heads);
        const int heads_per_row = __builtin_amdgcn_readfirstlane(n_q + n_kv);
        const int total_head_tasks = __builtin_amdgcn_readfirstlane(live_rows * heads_per_row);

        if (blockIdx.x == 0u && tid == 0)
        {
            *inv.d_ring_head = (old_head + live_rows) % cap;
            const int next_count = prefix + live_rows;
            *inv.d_cached_tokens = (next_count > cap) ? cap : next_count;
        }

#if defined(__GFX9__)
        // 4 wave64s per CTA -> 1 wave64 per (row, head) of 256 dims = 64 float4s!
        const unsigned wave = static_cast<unsigned>(tid >> 6);
        const unsigned lane = static_cast<unsigned>(tid & 63);
        const int global_wave = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(wave);
        const int wave_stride = static_cast<int>(gridDim.x) * 4;
        const unsigned rotary_dim = static_cast<unsigned>(inv.rotary_dim);
        const unsigned half_lanes = rotary_dim >> 3;
        const unsigned pair_base = ((lane < half_lanes) ? lane : (lane - half_lanes)) * 4u;
        float inv_freq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (lane < 2u * half_lanes)
        {
            #pragma unroll
            for (unsigned c = 0u; c < 4u; ++c)
            {
                const float exponent = (2.0f * static_cast<float>(pair_base + c)) / static_cast<float>(rotary_dim);
                inv_freq[c] = expf(inv.rope_neg_log_theta * exponent);
            }
        }

        #pragma unroll 1
        for (int ht = global_wave; ht < total_head_tasks; ht += wave_stride)
        {
            const int row = ht / heads_per_row;
            const int h = ht - row * heads_per_row;
            const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
            if (h < n_q)
            {
                auto *q4 = reinterpret_cast<float4 *>(
                    inv.Q + (static_cast<std::size_t>(row) * n_q + h) * kHeadDim);
                q4[lane] = wave64NormAndRoPE256(
                    q4[lane], inv.q_norm_gamma, inv.qk_norm_eps,
                    true, pos, rotary_dim, inv_freq, lane);
            }
            else
            {
                const int kv_h = h - n_q;
                const std::size_t kv_off = (static_cast<std::size_t>(row) * n_kv + kv_h) * kHeadDim;
                auto *k4 = reinterpret_cast<float4 *>(inv.K + kv_off);
                const auto *v4 = reinterpret_cast<const float4 *>(inv.V + kv_off);
                const float4 kv = wave64NormAndRoPE256(
                    k4[lane], inv.k_norm_gamma, inv.qk_norm_eps,
                    !inv.skip_k_rope, pos, rotary_dim, inv_freq, lane);
                const float4 vv = v4[lane];
                k4[lane] = kv;

                const int ring_slot = (old_head + row) % cap;
                const std::size_t byte_off =
                    static_cast<std::size_t>(ring_slot) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                using f16x4 = _Float16 __attribute__((ext_vector_type(4)));
                const f16x4 kh{
                    static_cast<_Float16>(kv.x), static_cast<_Float16>(kv.y),
                    static_cast<_Float16>(kv.z), static_cast<_Float16>(kv.w)};
                const f16x4 vh{
                    static_cast<_Float16>(vv.x), static_cast<_Float16>(vv.y),
                    static_cast<_Float16>(vv.z), static_cast<_Float16>(vv.w)};
                __builtin_nontemporal_store(
                    kh, reinterpret_cast<f16x4 *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off) + lane);
                __builtin_nontemporal_store(
                    vh, reinterpret_cast<f16x4 *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off) + lane);
            }
        }
#else
        // RDNA wave32 fallback: 1 CTA per (row, head) with 256 threads (1 float per thread)
        __shared__ float sBuf[256];
        for (int ht = static_cast<int>(blockIdx.x); ht < total_head_tasks; ht += static_cast<int>(gridDim.x))
        {
            const int row = ht / heads_per_row;
            const int h = ht - row * heads_per_row;
            const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
            const bool is_q = (h < n_q);
            const int kv_h = h - n_q;
            float *src = is_q
                ? (inv.Q + (static_cast<std::size_t>(row) * n_q + h) * kHeadDim)
                : (inv.K + (static_cast<std::size_t>(row) * n_kv + kv_h) * kHeadDim);
            float val = src[tid];
            const float *gamma = is_q ? inv.q_norm_gamma : inv.k_norm_gamma;
            if (gamma)
            {
                sBuf[tid] = val * val;
                __syncthreads();
                for (int s = 128; s > 0; s >>= 1) { if (tid < s) sBuf[tid] += sBuf[tid + s]; __syncthreads(); }
                const float inv_rms = rsqrtf(sBuf[0] * (1.0f / 256.0f) + inv.qk_norm_eps);
                val = val * inv_rms * gamma[tid];
            }
            const bool do_rope = is_q || !inv.skip_k_rope;
            if (do_rope)
            {
                sBuf[tid] = val;
                __syncthreads();
                const int half_r = inv.rotary_dim >> 1;
                if (tid < inv.rotary_dim)
                {
                    const bool is_low = (tid < half_r);
                    const int pair = is_low ? tid : (tid - half_r);
                    const float partner = sBuf[is_low ? (tid + half_r) : (tid - half_r)];
                    const float angle = static_cast<float>(pos) * expf(inv.rope_neg_log_theta * (2.0f * pair) / static_cast<float>(inv.rotary_dim));
                    const float cv = __cosf(angle), sv = __sinf(angle);
                    val = is_low ? (val * cv - partner * sv) : (partner * sv + val * cv);
                }
                __syncthreads();
            }
            src[tid] = val;
            if (!is_q)
            {
                const float vv = inv.V[(static_cast<std::size_t>(row) * n_kv + kv_h) * kHeadDim + tid];
                const int ring_slot = (old_head + row) % cap;
                const std::size_t byte_off =
                    static_cast<std::size_t>(ring_slot) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                reinterpret_cast<_Float16 *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off)[tid] = static_cast<_Float16>(val);
                reinterpret_cast<_Float16 *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off)[tid] = static_cast<_Float16>(vv);
            }
        }
#endif
    }

    // =========================================================================
    // Complete Persistent Cooperative QSA Pre-Attention Prefill Megakernel
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, GeneralCodebooks ? 2 : 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillQSAPreKernel(PrefillQSAPreInvocation inv)
    {
        __shared__ PrefillQSAShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0) return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        // Phase 0: Replay + row_params_out publication (uses pre-append KV cursor/count!)
        phase0PrepareReplay(inv, live_rows);

        float *inj_partials = reinterpret_cast<float *>(sp(kPreOffInjPartials));
        float *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
        const bool skip_norm_fp32_store = (!GeneralCodebooks) &&
            (inv.injection.encoding == WeightEncoding::Absent || inv.injection.encoding == WeightEncoding::FP32);

        // Phase 1: Optional previous HC write + BranchRMSNorm + SingleQ8(norm) + FP32 injection
        phase1HCWriteNormQ8Inj<ShortChunk, !GeneralCodebooks>(inv, smem, live_rows,
            reinterpret_cast<int8_t *>(sp(kPreOffNormQ8)),
            reinterpret_cast<float *>(sp(kPreOffNormScales)),
            inj_partials,
            inv_rms_buf,
            skip_norm_fp32_store);
        prefillGridSync<0u>(inv.scratch);
        phase1bReduceInject(inv, inj_partials, live_rows);

        if constexpr (GeneralCodebooks)
        {
            if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out)
            {
                rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
                phaseGeneralQuantisedGemm<false>(decoder,
                    reinterpret_cast<const int8_t *>(sp(kPreOffNormQ8)),
                    reinterpret_cast<const float *>(sp(kPreOffNormScales)),
                    inv.injection.quantised, inv.injection_out, nullptr,
                    live_rows, 4, inv.hidden * 4, 1, inv.row_capacity);
                prefillGridSync<1u>(inv.scratch);
            }
            else if ((inv.injection.encoding == WeightEncoding::FP16 || inv.injection.encoding == WeightEncoding::BF16) &&
                     inv.injection_out)
            {
                phaseFloatingGemm64x64(smem, inv.normalized_out, inv.injection,
                    inv.injection_out, live_rows, 4, inv.hidden * 4, 1, inv.row_capacity);
                prefillGridSync<1u>(inv.scratch);
            }
        }

        // Phase 2: HC Down + Split-K Reduce + /4-SiLU + Two-Term Q8
        {
            const int sk_down = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
            auto *norm_q8 = reinterpret_cast<int8_t *>(sp(kPreOffNormQ8));
            auto *norm_scales = reinterpret_cast<float *>(sp(kPreOffNormScales));
            auto *down_partials = reinterpret_cast<float *>(sp(kPreOffDownPartials));
            if constexpr (!GeneralCodebooks)
            {
                const int tiles = q8MTiles<ShortChunk>(live_rows) * ((inv.low_rank + 63) >> 6) * sk_down;
                phaseQ8GemmDispatch<false, ShortChunk>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                    down_partials, nullptr, live_rows, inv.low_rank, inv.hidden * 4, sk_down, 0, tiles, live_rows);
            }
            else
            {
                rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
                if (inv.hc_down.quantised.codebook_id == 19)
                {
                    const int tiles = q8MTiles<ShortChunk>(live_rows) * ((inv.low_rank + 63) >> 6) * sk_down;
                    phaseQ8GemmDispatch<false, ShortChunk>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, nullptr, live_rows, inv.low_rank, inv.hidden * 4, sk_down, 0, tiles, live_rows);
                }
                else
                {
                    phaseGeneralQuantisedGemm<false>(decoder, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, nullptr, live_rows, inv.low_rank, inv.hidden * 4, sk_down, live_rows);
                }
            }
            prefillGridSync<2u>(inv.scratch);
            phase2bDownReducePublish(inv, down_partials, live_rows, sk_down,
                reinterpret_cast<int8_t *>(sp(kPreOffDownP)), reinterpret_cast<float *>(sp(kPreOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kPreOffDownR)), reinterpret_cast<float *>(sp(kPreOffDownRs)));
        }
        prefillGridSync<3u>(inv.scratch);

        // Phase 3: Fused HC Up Two-Term + ResidualRead + SingleQ8(mixed) (eliminates P3b & 1 grid barrier on Q8 fast path!)
        {
            rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
            const bool fused_done = phase3FusedHCUpReadQ8<GeneralCodebooks, ShortChunk>(inv, smem, decoder, live_rows,
                reinterpret_cast<const int8_t *>(sp(kPreOffDownP)), reinterpret_cast<const float *>(sp(kPreOffDownPs)),
                reinterpret_cast<const int8_t *>(sp(kPreOffDownR)), reinterpret_cast<const float *>(sp(kPreOffDownRs)),
                inv_rms_buf,
                reinterpret_cast<int8_t *>(sp(kPreOffMixedQ8)),
                reinterpret_cast<float *>(sp(kPreOffMixedScales)));
            if (!fused_done)
            {
                prefillGridSync<4u>(inv.scratch);
                phase3bResidualReadQ8(inv, live_rows,
                    reinterpret_cast<int8_t *>(sp(kPreOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kPreOffMixedScales)));
            }
        }
        prefillGridSync<5u>(inv.scratch);

        // Phase 4: Barrier-free Wq (split Q/fa_gate) + Wk + Wv + qsa_key + optional qsa_query
        {
            auto *mixed_q8 = reinterpret_cast<const int8_t *>(sp(kPreOffMixedQ8));
            auto *mixed_scales = reinterpret_cast<const float *>(sp(kPreOffMixedScales));
            const int mTiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(live_rows));
            const int q_tiles = mTiles * ((inv.wq.n + 63) >> 6);
            const int k_tiles = mTiles * ((inv.wk.n + 63) >> 6);
            const int v_tiles = mTiles * ((inv.wv.n + 63) >> 6);

            if constexpr (!GeneralCodebooks)
            {
                phaseQ8GemmDispatch<true, ShortChunk>(smem, mixed_q8, mixed_scales, inv.wq.quantised,
                    inv.Q, inv.fa_gate, live_rows, inv.wq.n, inv.hidden, 1, 0, q_tiles, inv.row_capacity);
                phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, inv.wk.quantised,
                    inv.K, nullptr, live_rows, inv.wk.n, inv.hidden, 1, q_tiles, q_tiles + k_tiles, inv.row_capacity);
                phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, inv.wv.quantised,
                    inv.V, nullptr, live_rows, inv.wv.n, inv.hidden, 1, q_tiles + k_tiles, q_tiles + k_tiles + v_tiles, inv.row_capacity);
            }
            else
            {
                rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
                if (inv.wq.quantised.codebook_id == 19)
                    phaseQ8GemmDispatch<true, ShortChunk>(smem, mixed_q8, mixed_scales, inv.wq.quantised,
                        inv.Q, inv.fa_gate, live_rows, inv.wq.n, inv.hidden, 1, 0, q_tiles, inv.row_capacity);
                else
                    phaseGeneralQuantisedGemm<true>(decoder, mixed_q8, mixed_scales, inv.wq.quantised,
                        inv.Q, inv.fa_gate, live_rows, inv.wq.n, inv.hidden, 1, inv.row_capacity);

                if (inv.wk.quantised.codebook_id == 19)
                    phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, inv.wk.quantised,
                        inv.K, nullptr, live_rows, inv.wk.n, inv.hidden, 1, q_tiles, q_tiles + k_tiles, inv.row_capacity);
                else
                    phaseGeneralQuantisedGemm<false>(decoder, mixed_q8, mixed_scales, inv.wk.quantised,
                        inv.K, nullptr, live_rows, inv.wk.n, inv.hidden, 1, inv.row_capacity);

                if (inv.wv.quantised.codebook_id == 19)
                    phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, inv.wv.quantised,
                        inv.V, nullptr, live_rows, inv.wv.n, inv.hidden, 1, q_tiles + k_tiles, q_tiles + k_tiles + v_tiles, inv.row_capacity);
                else
                    phaseGeneralQuantisedGemm<false>(decoder, mixed_q8, mixed_scales, inv.wv.quantised,
                        inv.V, nullptr, live_rows, inv.wv.n, inv.hidden, 1, inv.row_capacity);
            }

            // qsa_key_proj [128, H]: pack into Wave-3 / Wave-1 idle CTAs left over by Q+K+V!
            const int qkv_tiles = q_tiles + k_tiles + v_tiles;
            const bool qkv_packed = (!GeneralCodebooks) ||
                (inv.wq.quantised.codebook_id == 19 &&
                 inv.wk.quantised.codebook_id == 19 &&
                 inv.wv.quantised.codebook_id == 19);
            const int key_tb = qkv_packed ? qkv_tiles : 0;
            int key_sk = 1;
            if (inv.qsa_key.encoding != WeightEncoding::NativeQuantised &&
                inv.qsa_key.encoding != WeightEncoding::Absent)
            {
                const bool key_fdot2_fast = ((inv.qsa_key.encoding == WeightEncoding::FP16 || inv.qsa_key.encoding == WeightEncoding::BF16) && (inv.hidden & 31) == 0);
                const int k_tiles_key = key_fdot2_fast ? (inv.hidden / 32) : (inv.hidden / 16);
                key_sk = selectIndexerSplitK(live_rows, inv.qsa_key.n, k_tiles_key);
                // Pack into Wave-3 idle CTAs when enough idle CTAs exist to keep split-K >= 4 (avoids starving C2 when idle_ctas is small).
                if (qkv_packed && key_fdot2_fast)
                {
                    const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
                    const int rem = qkv_tiles % gdim;
                    const int idle_ctas = (rem > 0) ? (gdim - rem) : 0;
                    const int base_tiles = ((live_rows + 63) >> 6) * ((inv.qsa_key.n + 63) >> 6);
                    if (base_tiles > 0 && idle_ctas >= base_tiles * 4)
                    {
                        const int fit_sk = idle_ctas / base_tiles;
                        if (fit_sk < key_sk) key_sk = fit_sk;
                    }
                }
            }
            if (inv.qsa_key.encoding == WeightEncoding::NativeQuantised)
            {
                const int kt = mTiles * ((inv.qsa_key.n + 63) >> 6);
                if constexpr (!GeneralCodebooks)
                {
                    phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, inv.qsa_key.quantised,
                        inv.qsa_key_out, nullptr, live_rows, inv.qsa_key.n, inv.hidden, 1, key_tb, key_tb + kt, inv.row_capacity);
                }
                else
                {
                    rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
                    if (inv.qsa_key.quantised.codebook_id == 19)
                        phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, inv.qsa_key.quantised,
                            inv.qsa_key_out, nullptr, live_rows, inv.qsa_key.n, inv.hidden, 1, key_tb, key_tb + kt, inv.row_capacity);
                    else
                        phaseGeneralQuantisedGemm<false>(decoder, mixed_q8, mixed_scales, inv.qsa_key.quantised,
                            inv.qsa_key_out, nullptr, live_rows, inv.qsa_key.n, inv.hidden, 1, inv.row_capacity);
                }
            }
            else if (inv.qsa_key.encoding != WeightEncoding::Absent)
            {
                float *dst = (key_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : inv.qsa_key_out;
                phaseFloatingGemm64x64(smem, inv.mixed_out, inv.qsa_key, dst,
                    live_rows, inv.qsa_key.n, inv.hidden, key_sk, inv.row_capacity, key_tb);
            }

            // Optional qsa_query_proj [512, H]
            const int prefix_tokens = __builtin_amdgcn_readfirstlane(inv.replay_out->prefix_tokens);
            const bool run_query = (inv.qsa_query.encoding != WeightEncoding::Absent && inv.qsa_query_out != nullptr) &&
                (!inv.qsa_query_ranking_only ||
                 (prefix_tokens + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
            const bool qry_fdot2_fast = ((inv.qsa_query.encoding == WeightEncoding::FP16 || inv.qsa_query.encoding == WeightEncoding::BF16) && (inv.hidden & 31) == 0);
            const int qry_sk = (run_query && inv.qsa_query.encoding != WeightEncoding::NativeQuantised)
                ? selectIndexerSplitK(live_rows, inv.qsa_query.n, qry_fdot2_fast ? (inv.hidden / 32) : (inv.hidden / 16)) : 1;

            if (key_sk > 1)
            {
                prefillGridSync<6u>(inv.scratch);
                phaseReduceSplitK(reinterpret_cast<const float *>(sp(kPreOffIdxPartials)),
                    inv.qsa_key_out, live_rows, inv.qsa_key.n, key_sk, inv.row_capacity);
                if (run_query)
                {
                    if (inv.qsa_query.encoding == WeightEncoding::NativeQuantised)
                    {
                        const int qt = mTiles * ((inv.qsa_query.n + 63) >> 6);
                        if constexpr (!GeneralCodebooks)
                        {
                            phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, inv.qsa_query.quantised,
                                inv.qsa_query_out, nullptr, live_rows, inv.qsa_query.n, inv.hidden, 1, 0, qt, inv.row_capacity);
                        }
                        else
                        {
                            rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
                            if (inv.qsa_query.quantised.codebook_id == 19)
                                phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, inv.qsa_query.quantised,
                                    inv.qsa_query_out, nullptr, live_rows, inv.qsa_query.n, inv.hidden, 1, 0, qt, inv.row_capacity);
                            else
                                phaseGeneralQuantisedGemm<false>(decoder, mixed_q8, mixed_scales, inv.qsa_query.quantised,
                                    inv.qsa_query_out, nullptr, live_rows, inv.qsa_query.n, inv.hidden, 1, inv.row_capacity);
                        }
                    }
                    else
                    {
                        prefillGridSync<7u>(inv.scratch);
                        float *qdst = (qry_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : inv.qsa_query_out;
                        phaseFloatingGemm64x64(smem, inv.mixed_out, inv.qsa_query, qdst,
                            live_rows, inv.qsa_query.n, inv.hidden, qry_sk, inv.row_capacity);
                        if (qry_sk > 1)
                        {
                            prefillGridSync<0u>(inv.scratch);
                            phaseReduceSplitK(reinterpret_cast<const float *>(sp(kPreOffIdxPartials)),
                                inv.qsa_query_out, live_rows, inv.qsa_query.n, qry_sk, inv.row_capacity);
                        }
                    }
                }
            }
            else
            {
                if (run_query)
                {
                    if (inv.qsa_query.encoding == WeightEncoding::NativeQuantised)
                    {
                        const int qt = mTiles * ((inv.qsa_query.n + 63) >> 6);
                        if constexpr (!GeneralCodebooks)
                        {
                            phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, inv.qsa_query.quantised,
                                inv.qsa_query_out, nullptr, live_rows, inv.qsa_query.n, inv.hidden, 1, 0, qt, inv.row_capacity);
                        }
                        else
                        {
                            rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
                            if (inv.qsa_query.quantised.codebook_id == 19)
                                phaseQ8GemmDispatch<false, ShortChunk>(smem, mixed_q8, mixed_scales, inv.qsa_query.quantised,
                                    inv.qsa_query_out, nullptr, live_rows, inv.qsa_query.n, inv.hidden, 1, 0, qt, inv.row_capacity);
                            else
                                phaseGeneralQuantisedGemm<false>(decoder, mixed_q8, mixed_scales, inv.qsa_query.quantised,
                                    inv.qsa_query_out, nullptr, live_rows, inv.qsa_query.n, inv.hidden, 1, inv.row_capacity);
                        }
                    }
                    else
                    {
                        float *qdst = (qry_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : inv.qsa_query_out;
                        phaseFloatingGemm64x64(smem, inv.mixed_out, inv.qsa_query, qdst,
                            live_rows, inv.qsa_query.n, inv.hidden, qry_sk, inv.row_capacity);
                    }
                }
                prefillGridSync<6u>(inv.scratch);
                if (run_query && qry_sk > 1)
                {
                    phaseReduceSplitK(reinterpret_cast<const float *>(sp(kPreOffIdxPartials)),
                        inv.qsa_query_out, live_rows, inv.qsa_query.n, qry_sk, inv.row_capacity);
                }
            }
        }

        // Phase 5: Q/K RMSNorm + RoPE + FP16 KV Ring Append + ring_head/cached_tokens advance
        phase5QKNormRoPEKVAppend(inv, live_rows);
    }

    // =========================================================================
    // Complete Persistent Cooperative QSA Post-Attention Prefill Megakernel
    // (Fused attn_output_gate + SingleQ8 + Wo 64x64 + optional Split-K Reduce)
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, GeneralCodebooks ? 2 : (ShortChunk ? 4 : 3))
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillQSAPostKernel(PrefillQSAPostInvocation inv)
    {
        using PostSmem = std::conditional_t<(!GeneralCodebooks && ShortChunk), PrefillQSAPostShortShared, PrefillQSAShared>;
        __shared__ PostSmem smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0) return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        auto *attn_q8 = reinterpret_cast<int8_t *>(sp(kPostOffAttnQ8));
        auto *attn_scales = reinterpret_cast<float *>(sp(kPostOffAttnScales));

        // Phase 1: Fused sigmoid(fa_gate) * attn_in_out + SingleQ8
        {
            const int tid = freshTid();
            const int F = __builtin_amdgcn_readfirstlane(inv.feature_dim);
            const int vf = F >> 2;
            const int bpr = F >> 5;
            const int total_vec = live_rows * vf;
            const int total_ctas = (total_vec + kThreads - 1) / kThreads;
            auto *a4 = reinterpret_cast<float4 *>(inv.attn_in_out);
            const auto *g4 = reinterpret_cast<const float4 *>(inv.fa_gate);
            for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
            {
                const int vi = c * kThreads + tid;
                if (vi >= total_vec) continue;
                const float4 av = a4[vi];
                const float4 gv = g4[vi];
                const float4 out_v = make_float4(
                    av.x / (1.0f + __expf(-gv.x)),
                    av.y / (1.0f + __expf(-gv.y)),
                    av.z / (1.0f + __expf(-gv.z)),
                    av.w / (1.0f + __expf(-gv.w)));
                if constexpr (GeneralCodebooks)
                    a4[vi] = out_v;
                const int row = vi / vf;
                const int col4 = vi - row * vf;
                quantizeFloat4Group8(out_v, reinterpret_cast<std::uint32_t *>(attn_q8), attn_scales,
                                     vi, static_cast<std::size_t>(row) * bpr + (col4 >> 3));
            }
        }
        prefillGridSync<0u>(inv.scratch);

        // Phase 2: Wo projection [H, F]
        const int sk = selectWoSplitK(live_rows, inv.feature_dim >> 5);
        float *dst = (sk > 1) ? reinterpret_cast<float *>(sp(kPostOffWoPartials)) : inv.wo_out;
        if constexpr (!GeneralCodebooks)
        {
            const int tiles = q8MTiles<ShortChunk>(live_rows) * ((inv.hidden + 63) >> 6) * sk;
            phaseQ8GemmDispatch<false, ShortChunk>(smem, attn_q8, attn_scales, inv.wo.quantised,
                dst, nullptr, live_rows, inv.hidden, inv.feature_dim, sk, 0, tiles, inv.row_capacity);
        }
        else
        {
            rocm_q8_residual::NativeDecoder decoder{inv.iq_tables};
            if (inv.wo.quantised.codebook_id == 19)
            {
                const int tiles = q8MTiles<ShortChunk>(live_rows) * ((inv.hidden + 63) >> 6) * sk;
                phaseQ8GemmDispatch<false, ShortChunk>(smem, attn_q8, attn_scales, inv.wo.quantised,
                    dst, nullptr, live_rows, inv.hidden, inv.feature_dim, sk, 0, tiles, inv.row_capacity);
            }
            else
            {
                phaseGeneralQuantisedGemm<false>(decoder, attn_q8, attn_scales, inv.wo.quantised,
                    dst, nullptr, live_rows, inv.hidden, inv.feature_dim, sk, inv.row_capacity);
            }
        }
        if (sk > 1)
        {
            prefillGridSync<1u>(inv.scratch);
            phaseReduceSplitK(dst, inv.wo_out, live_rows, inv.hidden, sk, inv.row_capacity);
        }
    }

    bool isSupportedQuantised(const MatrixOperand &op, int n, int k) noexcept
    {
        if (op.encoding != WeightEncoding::NativeQuantised ||
            op.n != n || op.k != k || !op.quantised.valid() ||
            op.quantised.n != n || op.quantised.k != k)
            return false;
        const int cb = op.quantised.codebook_id;
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 23 || cb == 24;
    }

    bool isSupportedFlex(const MatrixOperand &op, int n, int k, bool allow_absent) noexcept
    {
        if (op.encoding == WeightEncoding::Absent) return allow_absent;
        if (op.encoding == WeightEncoding::NativeQuantised) return isSupportedQuantised(op, n, k);
        return op.n == n && op.k == k && op.floating_weights != nullptr &&
               (op.encoding == WeightEncoding::FP16 || op.encoding == WeightEncoding::BF16 ||
                op.encoding == WeightEncoding::FP32);
    }

    bool isQ8Fast(const MatrixOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::NativeQuantised && op.quantised.codebook_id == 19;
    }
} // namespace

std::size_t retainedROCmPrefillQSAPreScratchBytes(int row_capacity, int hidden, int low_rank) noexcept
{
    return computePreScratchLayout(row_capacity, hidden, low_rank).total_bytes;
}

std::size_t retainedROCmPrefillQSAPostScratchBytes(int row_capacity, int hidden, int feature_dim) noexcept
{
    return computePostScratchLayout(row_capacity, hidden, feature_dim).total_bytes;
}

hipError_t prepareROCmRetainedPrefillQSAPre(
    const PrefillQSAPreInvocation &invocation,
    int device,
    PrefillQSAPreAdmission &admission)
{
    admission = {};
    const int H = invocation.hidden;
    const int R = invocation.low_rank;
    if (device < 0 || invocation.row_capacity <= 1 ||
        H <= 0 || (H % 64) != 0 || R <= 0 || (R % 32) != 0 ||
        invocation.local_q_heads <= 0 || invocation.local_kv_heads <= 0 ||
        invocation.kv_token_capacity <= 0 || invocation.rotary_dim <= 0 || (invocation.rotary_dim % 8) != 0 ||
        !invocation.trunk_out || !invocation.norm_gain || !invocation.normalized_out || !invocation.activated_down_out ||
        !invocation.read_logits_out || !invocation.mixed_out ||
        !invocation.Q || !invocation.fa_gate || !invocation.K || !invocation.V ||
        !invocation.qsa_key_out || !invocation.d_ring_head || !invocation.d_cached_tokens ||
        !invocation.kv_keys_data || !invocation.kv_values_data ||
        !invocation.replay_out || !invocation.row_params_out || !invocation.scratch)
        return hipErrorInvalidValue;

    if (invocation.has_previous_write &&
        (!invocation.prev_write_residual || !invocation.prev_write_block || !invocation.prev_write_gates))
        return hipErrorInvalidValue;

    const int n_q_gate = invocation.local_q_heads * 2 * kHeadDim;
    const int n_kv = invocation.local_kv_heads * kHeadDim;
    const auto fitsU32 = [](std::size_t a, std::size_t b) noexcept {
        return a <= (static_cast<std::size_t>(0xFFFFFFFFu) / (b ? b : 1u));
    };
    if (!fitsU32(static_cast<std::size_t>(invocation.row_capacity), 4u * static_cast<std::size_t>(H)) ||
        !fitsU32(4u * static_cast<std::size_t>(H), static_cast<std::size_t>(R)) ||
        !fitsU32(static_cast<std::size_t>(n_q_gate), static_cast<std::size_t>(H)) ||
        !fitsU32(static_cast<std::size_t>(n_kv), static_cast<std::size_t>(H)))
        return hipErrorInvalidValue;
    if (!isSupportedQuantised(invocation.hc_down, R, 4 * H) ||
        !isSupportedQuantised(invocation.hc_up, 4 * H, R) ||
        !isSupportedQuantised(invocation.wq, n_q_gate, H) ||
        !isSupportedQuantised(invocation.wk, n_kv, H) ||
        !isSupportedQuantised(invocation.wv, n_kv, H) ||
        !isSupportedFlex(invocation.injection, 4, 4 * H, true) ||
        !isSupportedFlex(invocation.qsa_key, 128, H, false) ||
        !isSupportedFlex(invocation.qsa_query, 512, H, true))
        return hipErrorInvalidValue;

    const PreScratchLayout L = computePreScratchLayout(invocation.row_capacity, H, R);
    if (invocation.scratch_bytes < L.total_bytes || L.total_bytes > 0xFFFFFFFFu)
        return hipErrorInvalidValue;

    PrefillQSAPreInvocation bound = invocation;
    bound.scratch_off[kPreOffMixedQ8]      = static_cast<std::uint32_t>(L.mixed_q8_off);
    bound.scratch_off[kPreOffMixedScales]  = static_cast<std::uint32_t>(L.mixed_scales_off);
    bound.scratch_off[kPreOffInjPartials]  = static_cast<std::uint32_t>(L.inj_partials_off);
    bound.scratch_off[kPreOffNormQ8]       = static_cast<std::uint32_t>(L.norm_q8_off);
    bound.scratch_off[kPreOffNormScales]   = static_cast<std::uint32_t>(L.norm_scales_off);
    bound.scratch_off[kPreOffDownPartials] = static_cast<std::uint32_t>(L.down_partials_off);
    bound.scratch_off[kPreOffDownP]        = static_cast<std::uint32_t>(L.down_p_off);
    bound.scratch_off[kPreOffDownR]        = static_cast<std::uint32_t>(L.down_r_off);
    bound.scratch_off[kPreOffDownPs]       = static_cast<std::uint32_t>(L.down_ps_off);
    bound.scratch_off[kPreOffDownRs]       = static_cast<std::uint32_t>(L.down_rs_off);
    bound.scratch_off[kPreOffIdxPartials]  = static_cast<std::uint32_t>(L.idx_partials_off);

    const bool q8_fast = isQ8Fast(bound.hc_down) && isQ8Fast(bound.hc_up) &&
        isQ8Fast(bound.wq) && isQ8Fast(bound.wk) && isQ8Fast(bound.wv) &&
        (bound.injection.encoding == WeightEncoding::Absent || bound.injection.encoding == WeightEncoding::FP32) &&
        (bound.qsa_key.encoding != WeightEncoding::NativeQuantised || isQ8Fast(bound.qsa_key)) &&
        (bound.qsa_query.encoding != WeightEncoding::NativeQuantised || isQ8Fast(bound.qsa_query));

    if (!q8_fast && !rocmNativeEmbeddingIQTableView(device, &bound.iq_tables))
        return hipErrorInvalidValue;

    const bool short_chunk = (bound.row_capacity <= 128);
    const void *fn = q8_fast
        ? (short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillQSAPreKernel<false, true>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillQSAPreKernel<false, false>))
        : reinterpret_cast<const void *>(rocmRetainedPrefillQSAPreKernel<true, false>);

    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (prev_dev != device)
    {
        const hipError_t st = hipSetDevice(device);
        if (st != hipSuccess) return st;
    }
    int active = 0;
    hipError_t st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, kThreads, 0);
    if (st == hipSuccess)
    {
        int cus = 0;
        st = hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, device);
        if (st == hipSuccess && active > 0 && cus > 0)
        {
            admission.invocation = bound;
            admission.function = fn;
            admission.device = device;
            admission.grid = static_cast<unsigned>(active * cus);
            admission.general_codebooks = !q8_fast;
        }
        else if (st == hipSuccess) st = hipErrorInvalidConfiguration;
    }
    if (prev_dev >= 0 && prev_dev != device) (void)hipSetDevice(prev_dev);
    return st;
}

hipError_t launchROCmRetainedPrefillQSAPre(
    const PrefillQSAPreAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid == 0u || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    PrefillQSAPreInvocation arg = admission.invocation;
    void *args[1] = {&arg};
    return hipLaunchKernel(admission.function, dim3(admission.grid), dim3(kThreads), args, 0, stream);
}

hipError_t prepareROCmRetainedPrefillQSAPost(
    const PrefillQSAPostInvocation &invocation,
    int device,
    PrefillQSAPostAdmission &admission)
{
    admission = {};
    if (device < 0 || invocation.row_capacity <= 1 ||
        invocation.hidden <= 0 || (invocation.hidden % 64) != 0 ||
        invocation.feature_dim <= 0 || (invocation.feature_dim % 64) != 0 ||
        !invocation.attn_in_out || !invocation.fa_gate || !invocation.wo_out || !invocation.scratch ||
        !isSupportedQuantised(invocation.wo, invocation.hidden, invocation.feature_dim))
        return hipErrorInvalidValue;

    const PostScratchLayout L = computePostScratchLayout(
        invocation.row_capacity, invocation.hidden, invocation.feature_dim);
    if (invocation.scratch_bytes < L.total_bytes || L.total_bytes > 0xFFFFFFFFu ||
        static_cast<std::size_t>(invocation.hidden) >
            (static_cast<std::size_t>(0xFFFFFFFFu) / static_cast<std::size_t>(invocation.feature_dim)))
        return hipErrorInvalidValue;

    PrefillQSAPostInvocation bound = invocation;
    bound.scratch_off[kPostOffAttnQ8]     = static_cast<std::uint32_t>(L.attn_q8_off);
    bound.scratch_off[kPostOffAttnScales] = static_cast<std::uint32_t>(L.attn_scales_off);
    bound.scratch_off[kPostOffWoPartials] = static_cast<std::uint32_t>(L.wo_partials_off);

    const bool q8_fast = isQ8Fast(bound.wo);
    if (!q8_fast && !rocmNativeEmbeddingIQTableView(device, &bound.iq_tables))
        return hipErrorInvalidValue;

    const bool short_chunk = (bound.row_capacity <= 128);
    const void *fn = q8_fast
        ? (short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillQSAPostKernel<false, true>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillQSAPostKernel<false, false>))
        : reinterpret_cast<const void *>(rocmRetainedPrefillQSAPostKernel<true, false>);

    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (prev_dev != device)
    {
        const hipError_t st = hipSetDevice(device);
        if (st != hipSuccess) return st;
    }
    int active = 0;
    hipError_t st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, kThreads, 0);
    if (st == hipSuccess)
    {
        int cus = 0;
        st = hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, device);
        if (st == hipSuccess && active > 0 && cus > 0)
        {
            admission.invocation = bound;
            admission.function = fn;
            admission.device = device;
            admission.grid = static_cast<unsigned>(active * cus);
            admission.general_codebooks = !q8_fast;
        }
        else if (st == hipSuccess) st = hipErrorInvalidConfiguration;
    }
    if (prev_dev >= 0 && prev_dev != device) (void)hipSetDevice(prev_dev);
    return st;
}

hipError_t launchROCmRetainedPrefillQSAPost(
    const PrefillQSAPostAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid == 0u || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    PrefillQSAPostInvocation arg = admission.invocation;
    void *args[1] = {&arg};
    return hipLaunchKernel(admission.function, dim3(admission.grid), dim3(kThreads), args, 0, stream);
}

} // namespace llaminar2::rocm::retained_prefill_qsa
