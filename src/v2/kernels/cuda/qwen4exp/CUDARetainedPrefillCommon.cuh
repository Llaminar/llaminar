/**
 * @file CUDARetainedPrefillCommon.cuh
 * @brief Shared sm_86 Tensor-Core (m16n8k32 + cp.async) & HyperConnection primitives
 *        for persistent cooperative CUDA Prefill megakernels (GDN, QSA, HC+MoE FFN).
 *
 * Design invariants:
 * - Zero register spills (`0B` lmem, `STL+LDL = 0`) on sm_86 at 3-4 CTAs/SM.
 * - Complete 19-codebook NativeQuantised coverage + FP16/BF16/FP32 floating matrices.
 * - Double-buffered `cp.async.cg.shared.global.L2::128B` pipeline behind 1 barrier/K32:
 *   - Q8_0 (CB=19): lower 4 warps issue A `cp.async`, upper 4 warps issue B `cp.async`.
 *   - Other 18 codebooks: all 8 warps run 32-lane cooperative weight decode directly into
 *     stride-48 bank-conflict-free SMEM (`0` idle lanes, `0` duplicate dual-scale buffer).
 * - Exact canonical NativeQuantised FP32 block contribution contract (`loadBlockMetadata`
 *   + `native_quantised_block_contribution_from_reduced_terms_rn`) and exact HC Write,
 *   BranchRMSNorm, /4-SiLU, Two-Term Q8, and ResidualRead arithmetic.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillDevice.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    struct CompactPrefillIQ1Grid
    {
        uint16_t words[sizeof(::llaminar2::iq1s_ternary_grid) / sizeof(uint16_t)];
    };
    consteval CompactPrefillIQ1Grid make_compact_prefill_iq1_grid()
    {
        CompactPrefillIQ1Grid g{};
        for (size_t i = 0; i < sizeof(g.words) / sizeof(uint16_t); ++i)
            g.words[i] = ::llaminar2::iq1s_ternary_grid[i];
        return g;
    }
    __device__ const CompactPrefillIQ1Grid compact_prefill_iq1_grid = make_compact_prefill_iq1_grid();

    template <size_t Entries>
    struct PrefillIQ2SelectorGrid
    {
        uint32_t words[Entries];
    };
    template <const auto &Source>
    consteval auto make_prefill_iq2_selector_grid()
    {
        constexpr size_t kEntries = sizeof(Source) / sizeof(Source[0]);
        PrefillIQ2SelectorGrid<kEntries> g{};
        for (size_t i = 0; i < kEntries; ++i)
        {
            for (unsigned lane = 0; lane < 8; ++lane)
            {
                const uint32_t mag = (Source[i] >> (8 * lane)) & 0xffu;
                const uint32_t sel = (mag == 8) ? 0u : ((mag == 25) ? 1u : 2u);
                g.words[i] |= sel << (4 * lane);
            }
        }
        return g;
    }
    __device__ const auto prefill_iq2_s_selectors   = make_prefill_iq2_selector_grid<::llaminar2::iq2s_grid>();
    __device__ const auto prefill_iq2_xs_selectors  = make_prefill_iq2_selector_grid<::llaminar2::iq2xs_grid>();
    __device__ const auto prefill_iq2_xxs_selectors = make_prefill_iq2_selector_grid<::llaminar2::iq2xxs_grid>();

    __host__ __device__ __forceinline__ constexpr uint32_t prefill_iq2_sign_selectors(uint32_t signs)
    {
        const uint32_t even = ((signs & 0x55u) * 0x104104u) & 0x04040404u;
        const uint32_t odd  = (((signs >> 1) & 0x55u) * 0x1041040u) & 0x40404040u;
        return even | odd;
    }
#endif
} // namespace

namespace llaminar2::cuda::retained_prefill
{
    /**
     * @brief Zero-CALL inline PTX warp shuffle / sync primitives for `-rdc=true` cooperative megakernels.
     *
     * Avoids `CALL.ABS.NOINC __cuda_sm70_shflsync` ABI caller-save spills when 32-64 accumulator registers
     * are live across inner MMA loops.
     */
    __device__ __forceinline__ uint32_t ptxShflIdx32(uint32_t val, int src_lane)
    {
        uint32_t out;
        asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(out) : "r"(val), "r"(src_lane));
        return out;
    }
    __device__ __forceinline__ float ptxShflIdxF32(float val, int src_lane)
    {
        float out;
        asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(out) : "f"(val), "r"(src_lane));
        return out;
    }
    __device__ __forceinline__ uint32_t ptxShflBfly32(uint32_t val, int mask)
    {
        uint32_t out;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(out) : "r"(val), "r"(mask));
        return out;
    }
    __device__ __forceinline__ float ptxShflBflyF32(float val, int mask)
    {
        float out;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(out) : "f"(val), "r"(mask));
        return out;
    }
    __device__ __forceinline__ uint32_t ptxShflUp32(uint32_t val, int delta)
    {
        uint32_t out;
        asm volatile("shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;" : "=r"(out) : "r"(val), "r"(delta));
        return out;
    }
    __device__ __forceinline__ int localTid()
    {
        int t;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
        return t;
    }
    __device__ __forceinline__ void ptxWarpSync()
    {
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    }
    __device__ __forceinline__ void ptxWarpBar4(int w)
    {
        if (w == 0)      asm volatile("bar.sync 1, 32;" ::: "memory");
        else if (w == 1) asm volatile("bar.sync 2, 32;" ::: "memory");
        else if (w == 2) asm volatile("bar.sync 3, 32;" ::: "memory");
        else             asm volatile("bar.sync 4, 32;" ::: "memory");
    }
    __device__ __forceinline__ uint32_t ptxPrmtB32(uint32_t a, uint32_t b, uint32_t sel)
    {
        uint32_t r;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
        return r;
    }

    /** @brief Compile-time epilogue selector for single-argument IMMA body dispatch. */
    enum class PrefillEpilogueKind : std::uint8_t
    {
        DirectStore = 0,
        AddStore = 1,
        QSASplitQGate = 2,
        RoutedDownScatter = 3,
        FusedGateUpSwiGLUQ8 = 4,
        SplitKStore = 5,
    };

    /** @brief POD SMEM-staged argument block so IMMA bodies take 1 register (&sh). */
    struct alignas(16) PrefillImmaArgs
    {
        const int8_t *A_codes;
        const float *A_scales;
        const int16_t *A_sub_sums;
        const int8_t *B_res_codes;
        const float *B_res_scales;
        const uint8_t *w_payload;
        const void *w_scales;
        const void *w_mins;
        const void *w_emins;
        const uint8_t *w2_payload;
        const void *w2_scales;
        const void *w2_mins;
        const void *w2_emins;
        int w_n;
        int w_k;
        uint32_t w_blocks_per_row;
        uint8_t w_codebook_id;
        uint8_t w_metadata_layout;
        uint8_t w_source_codebook_id;
        uint8_t w_source_flags;
        uint8_t w2_codebook_id;
        uint8_t w2_metadata_layout;
        uint8_t w2_source_codebook_id;
        uint8_t w2_source_flags;
        int M;
        int tile_start;
        int tile_stride;
        int tile_end;
        float *ep_ptr0;
        float *ep_ptr1;
        int8_t *ep_q8_codes;
        int16_t *ep_q8_sums;
        const std::int32_t *ep_idx;
        int ep_i0;
        int ep_i1;
        int split_k;

        __device__ __forceinline__ void setWeight(const DeviceNativeQuantisedMatrixDesc &w)
        {
            w_payload = w.payload;
            w_scales = w.scales;
            w_mins = w.mins;
            w_emins = w.emins;
            w_n = w.n;
            w_k = w.k;
            w_blocks_per_row = w.blocks_per_row;
            w_codebook_id = w.codebook_id;
            w_metadata_layout = w.metadata_layout;
            w_source_codebook_id = w.source_codebook_id;
            w_source_flags = static_cast<uint8_t>(
                (w.source_is_superblock & 1u) | ((w.source_identity_present & 1u) << 1));
        }
        __device__ __forceinline__ void setWeight2(const DeviceNativeQuantisedMatrixDesc &w)
        {
            w2_payload = w.payload;
            w2_scales = w.scales;
            w2_mins = w.mins;
            w2_emins = w.emins;
            w2_codebook_id = w.codebook_id;
            w2_metadata_layout = w.metadata_layout;
            w2_source_codebook_id = w.source_codebook_id;
            w2_source_flags = static_cast<uint8_t>(
                (w.source_is_superblock & 1u) | ((w.source_identity_present & 1u) << 1));
        }
        __device__ __forceinline__ DeviceNativeQuantisedMatrixDesc loadWeight() const
        {
            DeviceNativeQuantisedMatrixDesc w{};
            w.payload = w_payload;
            w.scales = w_scales;
            w.mins = w_mins;
            w.emins = w_emins;
            w.n = w_n;
            w.k = w_k;
            w.blocks_per_row = w_blocks_per_row;
            w.codebook_id = w_codebook_id;
            w.metadata_layout = w_metadata_layout;
            w.source_codebook_id = w_source_codebook_id;
            w.source_is_superblock = w_source_flags & 1u;
            w.source_identity_present = (w_source_flags >> 1) & 1u;
            return w;
        }
        __device__ __forceinline__ DeviceNativeQuantisedMatrixDesc loadWeight2() const
        {
            DeviceNativeQuantisedMatrixDesc w{};
            w.payload = w2_payload;
            w.scales = w2_scales;
            w.mins = w2_mins;
            w.emins = w2_emins;
            w.n = w_n;
            w.k = w_k;
            w.blocks_per_row = w_blocks_per_row;
            w.codebook_id = w2_codebook_id;
            w.metadata_layout = w2_metadata_layout;
            w.source_codebook_id = w2_source_codebook_id;
            w.source_is_superblock = w2_source_flags & 1u;
            w.source_identity_present = (w2_source_flags >> 1) & 1u;
            return w;
        }
    };

    /** @brief Shared CTA scratch for BM=64 x BN=64 x BK=32 double-buffered IMMA GEMM (15,744 B <= 16 KB). */
    struct alignas(16) PrefillImmaShared
    {
        alignas(16) int32_t smem_a[2][64][12];     // 6,144 B (stride 12 int32 = 48 B, 16B-aligned)
        alignas(16) int32_t smem_b[2][64][12];     // 6,144 B
        alignas(16) float smem_scale_a[2][64];     //   512 B
        alignas(16) int16_t smem_sum_a[2][4][64];  // 1,024 B (sub-group int8 sums in [-1024, +1016])
        union
        {
            struct
            {
                alignas(16) float s0[2][64];       //   512 B (pre-unpacked FP32 scale / scale_lo)
                alignas(16) float s1[2][64];       //   512 B (pre-unpacked FP32 scale_hi / asym min)
            } fp32;
            struct
            {
                alignas(16) uint16_t sc[2][64];    //   256 B (raw primary metadata for GeneralCompat)
                alignas(16) uint16_t sec[2][64];   //   256 B (raw secondary metadata for GeneralCompat)
            } raw;
        } b_meta;                                  // 1,024 B
        alignas(16) uint32_t smem_emin_b[2][64];   //   512 B
        alignas(16) uint16_t smem_qh_b[2][64];     //   256 B
        alignas(16) uint8_t  smem_bn128_pad[256];  //   256 B (total pre-args = 15,872 B -> fits Q8_0 BN=128 double-buf!)
        PrefillImmaArgs args;                      //   128 B
        int loop_state[8];                         //    32 B (CTA-uniform tile/row/col/blk_begin/blk_end/ks/sk -> 0 live regs!)
    };
    static_assert(sizeof(PrefillImmaShared) <= 16384u);
    static_assert(offsetof(PrefillImmaShared, args) >= 15872u);

    /** @brief Shared CTA scratch for Two-Term Q8 IMMA GEMM (HC Up: primary + residual, <= 23,552 B -> 2 CTAs/SM inside 48 KB SMEM). */
    struct alignas(16) PrefillTwoTermImmaShared
    {
        PrefillImmaShared base;
        alignas(16) int32_t smem_a_res[2][64][12]; // 6,144 B
        alignas(16) float smem_scale_res[2][64];   //   512 B
    };
    static_assert(sizeof(PrefillTwoTermImmaShared) <= 23552u);

    /** @brief Shared CTA scratch for Wave C2 BM=32 MoE Routed Gate+Up (22,784 B) & Q2_0 Down (21,760 B), <= 23,552 B. */
    struct alignas(16) PrefillMoeShared
    {
        alignas(16) uint8_t raw[23040]; // Overlaid double-buffered B/A/d16/cd8 + resident SMEM IQ2 LUT
        PrefillImmaArgs args;           // 128 B
        int loop_state[8];              // 32 B (loop_state[7] also carries work-stealing ticket!)
    };
    static_assert(sizeof(PrefillMoeShared) <= 23552u);

    // alignUp64 is defined in CUDARetainedPrefillCommon.h

    /** @brief Streaming L2-evict-first FP32 load/store helpers (prevent 20 MB trunk/norm buffers from thrashing 6 MB L2). */
    __device__ __forceinline__ float ldcs_f32(const float *p)
    {
        float v;
        asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
        return v;
    }
    __device__ __forceinline__ void stcs_f32(float *p, float v)
    {
        asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v));
    }
    __device__ __forceinline__ void stcs_f2(float *p, float a, float b)
    {
        asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b));
    }
    __device__ __forceinline__ float4 ldcs_f4(const float *p)
    {
        float4 v;
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
        return v;
    }
    __device__ __forceinline__ void stcs_f4(float *p, float4 v)
    {
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
            :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __device__ __forceinline__ void cp_async_ca_4_zfill(void *dst, const void *src, int src_bytes)
    {
        const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(d), "l"(src), "r"(src_bytes));
    }
    __device__ __forceinline__ void cp_async_ca_8_zfill(void *dst, const void *src, int src_bytes)
    {
        const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(d), "l"(src), "r"(src_bytes));
    }
#endif

    /** @brief Load an FP16/BF16/FP32 scalar element as FP32. */
    __device__ __forceinline__ float loadFloatingWeightElem(
        WeightEncoding enc, const void *base, std::size_t idx)
    {
        if (enc == WeightEncoding::FP16)
            return __half2float(static_cast<const __half *>(base)[idx]);
        if (enc == WeightEncoding::BF16)
            return __bfloat162float(static_cast<const __nv_bfloat16 *>(base)[idx]);
        return static_cast<const float *>(base)[idx];
    }

    /** @brief Exact CUDA warp32 blockwise Q8 quantization + optional 4-subgroup int16 sums & 4B-packed store. */
    template <bool kPack32 = false>
    __device__ __forceinline__ void quantizeWarp32BlockQ8(
        float val,
        int8_t *__restrict__ dst_codes,
        float *__restrict__ dst_scale,
        int16_t *__restrict__ dst_sub_sums,
        unsigned lane,
        bool stream_out = false)
    {
        float amax = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            amax = fmaxf(amax, ptxShflBflyF32(amax, mask));
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / scale;
        const int32_t q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, val * inv))));
        if constexpr (kPack32)
        {
            // Keep warp shuffles unconditional so -rdc=true emits zero BRA.DIV / CALL.ABS stubs.
            const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(q));
            const uint32_t b1 = ptxShflBfly32(b0, 1);
            const uint32_t b2 = ptxShflBfly32(b0, 2);
            const uint32_t b3 = ptxShflBfly32(b1, 2);
            if ((reinterpret_cast<std::uintptr_t>(dst_codes) & 3u) == 0u)
            {
                if ((lane & 3u) == 0u)
                {
                    const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    auto *dp = reinterpret_cast<uint32_t *>(dst_codes) + (lane >> 2);
                    if (stream_out)
                        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dp), "r"(pk));
                    else
                        asm volatile("st.global.u32 [%0], %1;" :: "l"(dp), "r"(pk));
                }
            }
            else
            {
                dst_codes[lane] = static_cast<int8_t>(q);
            }
            if (lane == 0u)
            {
                if (stream_out)
                    stcs_f32(dst_scale, scale);
                else
                    *dst_scale = scale;
            }
        }
        else
        {
            (void)stream_out;
            dst_codes[lane] = static_cast<int8_t>(q);
            if (lane == 0u)
                *dst_scale = scale;
        }
        if (dst_sub_sums != nullptr)
        {
            int32_t sg = q;
            sg += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(sg), 1));
            sg += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(sg), 2));
            sg += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(sg), 4));
            if ((lane & 7u) == 0u)
                dst_sub_sums[lane >> 3] = static_cast<int16_t>(sg);
        }
    }

    /**
     * @brief Zero-CALL CTA-uniform warp32 blockwise Q8 quantization (`bar.sync 0`, 1 CTA barrier).
     *
     * Under `-rdc=true`, `ptxas` lowers `shfl.sync` and `bar.warp.sync` inside loops into `CALL.ABS.NOINC`
     * ABI stubs that clobber live accumulators (e.g. `HCUp BM=128` `sum0..sum3`), while a dynamic
     * `bar.sync %r, 32` forces `ptxas` to reserve all 16 SM barriers (`EIATTR_NUM_BARRIERS = 0x10`),
     * physically capping occupancy to 1 CTA/SM and deadlocking 2-CTA/SM cooperative launches on
     * `sm_86`/`sm_89`. Using barrier 0 (`bar.sync 0`) over `1,280 B` of warp-disjoint SMEM
     * (`s_amax[8][32]` + `s_q8[8][32]`) keeps `EIATTR_NUM_BARRIERS <= 5` (safe for 2-3 CTAs/SM),
     * emits zero `CALL` instructions, keeps `0B` spills, and is 100% bit-identical (`0-ULP`) to
     * `quantizeWarp32BlockQ8<true>`. All threads in the CTA must execute this call uniformly.
     */
    template <bool kCheckSums = true, bool kStreamOut = false>
    __device__ __forceinline__ void quantizeWarp32BlockQ8WarpBar(
        bool active,
        float val,
        float (*s_amax)[32],
        int8_t (*s_q8)[32],
        int8_t *__restrict__ dst_codes,
        float *__restrict__ dst_scale,
        int16_t *__restrict__ dst_sub_sums,
        unsigned warp,
        unsigned lane)
    {
        s_amax[warp][lane] = active ? fabsf(val) : 0.0f;
        asm volatile("bar.sync 0;" ::: "memory");
        if (lane < 8u)
        {
            const float m0 = fmaxf(s_amax[warp][lane], s_amax[warp][lane + 8u]);
            const float m1 = fmaxf(s_amax[warp][lane + 16u], s_amax[warp][lane + 24u]);
            s_amax[warp][lane] = fmaxf(m0, m1);
        }
        asm volatile("bar.sync 0;" ::: "memory");
        const float amax = fmaxf(
            fmaxf(fmaxf(s_amax[warp][0], s_amax[warp][1]), fmaxf(s_amax[warp][2], s_amax[warp][3])),
            fmaxf(fmaxf(s_amax[warp][4], s_amax[warp][5]), fmaxf(s_amax[warp][6], s_amax[warp][7])));
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / scale;
        const int32_t q = active ? static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, val * inv)))) : 0;
        s_q8[warp][lane] = static_cast<int8_t>(q);
        asm volatile("bar.sync 0;" ::: "memory");
        if (active)
        {
            if ((reinterpret_cast<std::uintptr_t>(dst_codes) & 3u) == 0u)
            {
                if ((lane & 3u) == 0u)
                {
                    const uint32_t pk = *reinterpret_cast<const uint32_t *>(&s_q8[warp][lane]);
                    auto *dp = reinterpret_cast<uint32_t *>(dst_codes) + (lane >> 2);
                    if constexpr (kStreamOut)
                        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dp), "r"(pk));
                    else
                        asm volatile("st.global.u32 [%0], %1;" :: "l"(dp), "r"(pk));
                }
            }
            else
            {
                dst_codes[lane] = static_cast<int8_t>(q);
            }
            if (lane == 0u)
            {
                if constexpr (kStreamOut)
                    stcs_f32(dst_scale, scale);
                else
                    *dst_scale = scale;
            }
            if constexpr (kCheckSums)
            {
                if (dst_sub_sums != nullptr && (lane & 7u) == 0u)
                {
                    const uint32_t w0 = *reinterpret_cast<const uint32_t *>(&s_q8[warp][lane]);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t *>(&s_q8[warp][lane + 4u]);
                    const int32_t sg = __dp4a(static_cast<int>(w0), 0x01010101,
                        __dp4a(static_cast<int>(w1), 0x01010101, 0));
                    dst_sub_sums[lane >> 3] = static_cast<int16_t>(sg);
                }
            }
        }
    }

    /**
     * @brief Zero-CALL warp-synchronous warp32 Q8 quantization using 32 floats of warp-private SMEM.
     *
     * Uses only `bar.warp.sync` (`ptxWarpSync()`), emitting ZERO `__shfl_xor_sync` / `__syncwarp` / `redux.sync`
     * instructions and ZERO CTA-wide barriers while preserving `ptxas`'s 0B-spill register schedule across
     * live BM=32 accumulator tiles.
     */
    template <bool kHasEpSums = false>
    __device__ __forceinline__ void quantizeWarp32BlockQ8Bar(
        bool active,
        float val,
        float *s_warp32,
        const PrefillImmaArgs &args,
        int q_blk_i,
        unsigned lane)
    {
        s_warp32[lane] = active ? fabsf(val) : 0.0f;
        ptxWarpSync();
        if (lane < 8u)
        {
            const float m0 = fmaxf(s_warp32[lane], s_warp32[lane + 8u]);
            const float m1 = fmaxf(s_warp32[lane + 16u], s_warp32[lane + 24u]);
            s_warp32[lane] = fmaxf(m0, m1);
        }
        ptxWarpSync();
        if (lane == 0u)
        {
            const float m0 = fmaxf(fmaxf(s_warp32[0], s_warp32[1]), fmaxf(s_warp32[2], s_warp32[3]));
            const float m1 = fmaxf(fmaxf(s_warp32[4], s_warp32[5]), fmaxf(s_warp32[6], s_warp32[7]));
            s_warp32[0] = fmaxf(m0, m1);
        }
        ptxWarpSync();
        int32_t q = 0;
        const std::size_t q_blk = static_cast<std::size_t>(q_blk_i);
        if (active)
        {
            const float amax = s_warp32[0];
            const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = 1.0f / scale;
            q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, val * inv))));
            args.ep_q8_codes[q_blk * 32u + lane] = static_cast<int8_t>(q);
            if (lane == 0u)
                args.ep_ptr0[q_blk] = scale;
        }
        if constexpr (kHasEpSums)
        {
            if (args.ep_q8_sums != nullptr)
            {
                int32_t sg = active ? q : 0;
                sg += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(sg), 1));
                sg += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(sg), 2));
                sg += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(sg), 4));
                if (active && (lane & 7u) == 0u)
                    args.ep_q8_sums[q_blk * 4u + (lane >> 3)] = static_cast<int16_t>(sg);
            }
        }
    }

    /**
     * @brief Exact 0-ULP block contribution from pre-unpacked column FP32 scales (`s0`, `s1`).
     *
     * Matches `native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>` bit-for-bit
     * while avoiding redundant per-warp/per-row FP16/sub-scale unpacking across all 4 M-warps!
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ float evalPrefillContribFromFP32Scales(
        int32_t dot_lo,
        int32_t dot_hi,
        float act_scale,
        float s0,
        float s1,
        uint32_t emin_bits,
        int32_t sum_a,
        int32_t sum_lo,
        int32_t sum_hi,
        uint16_t iq1m_qh,
        int32_t sg0,
        int32_t sg1,
        int32_t sg2,
        int32_t sg3)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        using Traits = CodebookTraits<CodebookId>;
        if constexpr (Traits::is_dual_scale)
        {
            float contrib = device_native_quantised_contract::dualScaleBlock(
                dot_lo, dot_hi, s0, s1, act_scale);
            if constexpr (Traits::is_dual_scale_asym)
            {
                contrib = device_native_quantised_contract::accumulate(
                    contrib,
                    device_native_quantised_contract::dualScaleCorrection(
                        sum_lo, sum_hi,
                        fp16_bits_to_float(static_cast<uint16_t>(emin_bits)),
                        fp16_bits_to_float(static_cast<uint16_t>(emin_bits >> 16)),
                        act_scale));
            }
            if constexpr (Traits::is_iq1_m)
            {
                constexpr float kIQ1MDelta = 0.125f;
                const uint8_t qh0 = static_cast<uint8_t>(iq1m_qh);
                const uint8_t qh1 = static_cast<uint8_t>(iq1m_qh >> 8);
                contrib = device_native_quantised_contract::accumulate(
                    contrib,
                    device_native_quantised_contract::iq1MDeltaCorrection(
                        sg0, sg1, sg2, sg3,
                        (qh0 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta,
                        (qh0 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta,
                        (qh1 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta,
                        (qh1 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta,
                        s0, s1, act_scale));
            }
            return contrib;
        }
        else
        {
            float contrib = device_native_quantised_contract::singleScaleBlock(
                dot_lo, s0, act_scale);
            if constexpr (Traits::is_asymmetric)
            {
                contrib = device_native_quantised_contract::accumulate(
                    contrib,
                    device_native_quantised_contract::singleScaleCorrection(
                        sum_a, s1, act_scale));
            }
            return contrib;
        }
    }

    /**
     * @brief 32-lane cooperative weight decode into stride-48 (12 int32) bank-conflict-free SMEM.
     *
     * Decodes 8 contiguous columns [col_base .. col_base+7] across all 32 warp lanes
     * (4 lanes/col -> 0 idle lanes across all 19 codebooks) and stages pre-unpacked FP32 scales
     * (or raw metadata for GeneralCompat) ONCE per column via `group == 0`.
     */
    template <uint8_t CodebookId, bool PreUnpackFP32 = true>
    __device__ __forceinline__ void decodePrefillB8ColsStride48(
        const DeviceNativeQuantisedMatrixDesc &w,
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &meta_planes,
        int block,
        int col_base,
        int warp_idx,
        int lane,
        int32_t (*smem_b_stage)[12],
        float *smem_w_s0,
        float *smem_w_s1,
        uint16_t *smem_raw_sc,
        uint16_t *smem_raw_sec,
        uint32_t *smem_emin_b,
        uint16_t *smem_qh_b)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        constexpr int kPayloadBytes = CodebookTraits<CodebookId>::payload_bytes;
        const int n = w.n;
        const int local_col = lane >> 2;
        const int group = lane & 3;
        const int smem_col = warp_idx * 8 + local_col;
        const int col = col_base + smem_col;
        const bool valid_col = col < n;
        const uint8_t *payload = valid_col
            ? (w.payload + (static_cast<std::size_t>(block) * n + col) * kPayloadBytes)
            : nullptr;
        uint32_t *dst_words = reinterpret_cast<uint32_t *>(&smem_b_stage[smem_col][0]);

        if constexpr (CodebookId == 19)
        {
            const uint64_t word = valid_col
                ? reinterpret_cast<const uint64_t *>(payload)[group]
                : uint64_t{0};
            reinterpret_cast<uint64_t *>(dst_words)[group] = word;
        }
        else if constexpr (CodebookId == 0 || CodebookId == 5 || CodebookTraits<CodebookId>::is_nibble_lut)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const uint32_t raw = reinterpret_cast<const uint32_t *>(payload)[group];
                if constexpr (CodebookId == 0)
                {
                    low = ((raw & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                    high = (((raw >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                }
                else if constexpr (CodebookId == 5)
                {
                    low = raw & 0x0F0F0F0Fu;
                    high = (raw >> 4) & 0x0F0F0F0Fu;
                }
                else
                {
                    nibble_lut_decode_word<CodebookId>(raw, low, high);
                }
            }
            dst_words[group] = low;
            dst_words[group + 4] = high;
        }
        else if constexpr (CodebookId == 6 || CodebookId == 7)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                const uint32_t raw = p32[group];
                const uint32_t qh = p32[4];
                const uint32_t hb_lo = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (group * 4)) & 0xFu);
                const uint32_t hb_hi = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (group * 4 + 16)) & 0xFu);
                low = (raw & 0x0F0F0F0Fu) | hb_lo;
                high = ((raw >> 4) & 0x0F0F0F0Fu) | hb_hi;
                if constexpr (CodebookId == 6)
                {
                    low = centered_sub_16(low);
                    high = centered_sub_16(high);
                }
            }
            dst_words[group] = low;
            dst_words[group + 4] = high;
        }
        else if constexpr (CodebookId == 8)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const uint32_t raw = reinterpret_cast<const uint32_t *>(payload)[group];
                const uint32_t qhl = payload[16 + group];
                const uint32_t qhh = payload[20 + group];
                const uint32_t hb_lo = ((qhl & 0x03u) << 4) | ((qhl & 0x0Cu) << 10) |
                                       ((qhl & 0x30u) << 16) | ((qhl & 0xC0u) << 22);
                const uint32_t hb_hi = ((qhh & 0x03u) << 4) | ((qhh & 0x0Cu) << 10) |
                                       ((qhh & 0x30u) << 16) | ((qhh & 0xC0u) << 22);
                low = __vsub4((raw & 0x0F0F0F0Fu) | hb_lo, 0x20202020u);
                high = __vsub4(((raw >> 4) & 0x0F0F0F0Fu) | hb_hi, 0x20202020u);
            }
            dst_words[group] = low;
            dst_words[group + 4] = high;
        }
        else if constexpr (CodebookId == 9)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                const uint32_t raw_lo = p32[0];
                const uint32_t raw_hi = p32[1];
                const uint32_t hbits = p32[2];
                low = centered_sub_4(((raw_lo >> (group * 2)) & 0x03030303u) |
                    q3k_highbit_pack((hbits >> (group * 4)) & 0xFu));
                high = centered_sub_4(((raw_hi >> (group * 2)) & 0x03030303u) |
                    q3k_highbit_pack((hbits >> (16 + group * 4)) & 0xFu));
            }
            dst_words[group] = low;
            dst_words[group + 4] = high;
        }
        else if constexpr (CodebookId == 10)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                low = (p32[0] >> (group * 2)) & 0x03030303u;
                high = (p32[1] >> (group * 2)) & 0x03030303u;
            }
            dst_words[group] = low;
            dst_words[group + 4] = high;
        }
        else if constexpr (CodebookId == 11 || CodebookId == 12)
        {
            constexpr int kSignBase = (CodebookId == 11) ? 9 : 8;
            uint64_t packed = 0u;
            if (valid_col)
            {
                const int g0 = group * 2;
                const int g1 = g0 + 1;
                int idx0 = static_cast<int>(payload[g0]);
                int idx1 = static_cast<int>(payload[g1]);
                if constexpr (CodebookId == 11)
                {
                    const uint8_t qh = payload[8];
                    idx0 |= static_cast<int>((qh >> g0) & 1u) << 8;
                    idx1 |= static_cast<int>((qh >> g1) & 1u) << 8;
                }
                const uint32_t grid0 = iq3_grid_lookup<CodebookId>(idx0);
                const uint32_t grid1 = iq3_grid_lookup<CodebookId>(idx1);
                uint8_t signs = payload[kSignBase + group];
                if constexpr (CodebookId == 12)
                    signs = static_cast<uint8_t>((signs & 0x7Fu) | ((__popc(signs & 0x7Fu) & 1u) << 7));
                const uint32_t w0 = iq_apply_signs_4(grid0, signs & 0x0Fu);
                const uint32_t w1 = iq_apply_signs_4(grid1, signs >> 4);
                packed = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
            }
            reinterpret_cast<uint64_t *>(dst_words)[group] = packed;
        }
        else if constexpr (CodebookId == 13 || CodebookId == 14 || CodebookId == 15)
        {
            constexpr int kSignBase = (CodebookId == 15) ? 4 : 5;
            uint64_t signed_grid = 0u;
            if (valid_col)
            {
                int index = static_cast<int>(payload[group]);
                if constexpr (CodebookId == 13)
                    index |= static_cast<int>((payload[4] >> (2 * group)) & 0x3u) << 8;
                else if constexpr (CodebookId == 14)
                    index |= static_cast<int>((payload[4] >> group) & 0x1u) << 8;
                uint32_t signs = static_cast<uint32_t>(payload[kSignBase + group]);
                if constexpr (CodebookId == 14 || CodebookId == 15)
                {
                    const uint32_t lo7 = signs & 0x7Fu;
                    uint32_t p = lo7 ^ (lo7 >> 4);
                    p ^= (p >> 2);
                    p ^= (p >> 1);
                    signs = lo7 | ((p & 1u) << 7);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 900
                constexpr uint32_t kPos = 0x002b1908u;
                constexpr uint32_t kNeg = 0x00d5e7f8u;
                uint32_t mag = 0u;
                if constexpr (CodebookId == 13)      mag = __ldg(prefill_iq2_s_selectors.words + index);
                else if constexpr (CodebookId == 14) mag = __ldg(prefill_iq2_xs_selectors.words + index);
                else                                 mag = __ldg(prefill_iq2_xxs_selectors.words + index);
                const uint32_t sel = mag | prefill_iq2_sign_selectors(signs);
                const uint32_t low = __byte_perm(kPos, kNeg, sel);
                const uint32_t high = __byte_perm(kPos, kNeg, sel >> 16);
                signed_grid = static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32);
#else
                const uint64_t grid = iq2_grid_lookup<CodebookId>(index);
                const uint32_t low = iq_apply_signs_4(static_cast<uint32_t>(grid), signs & 0x0Fu);
                const uint32_t high = iq_apply_signs_4(static_cast<uint32_t>(grid >> 32), signs >> 4);
                signed_grid = static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32);
#endif
            }
            reinterpret_cast<uint64_t *>(dst_words)[group] = signed_grid;
        }
        else if constexpr (CodebookId == 16 || CodebookId == 17)
        {
            uint64_t grid8 = 0u;
            if (valid_col)
            {
                const uint16_t qh = reinterpret_cast<const uint16_t *>(payload)[2];
                constexpr int kShiftStep = (CodebookId == 16) ? 3 : 4;
                const int idx = static_cast<int>(payload[group]) |
                                (static_cast<int>((qh >> (kShiftStep * group)) & 0x7u) << 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 900
                const uint32_t tern = __ldg(compact_prefill_iq1_grid.words + idx);
                const auto exp_iq1 = [](uint32_t byte) __attribute__((always_inline)) -> uint32_t {
                    const uint32_t b = byte & 0xffu;
                    const uint32_t pairs = (b | (b << 4)) & 0x0f0fu;
                    const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                    return __byte_perm(0xff000100u, 0u, sel);
                };
                grid8 = static_cast<uint64_t>(exp_iq1(tern)) | (static_cast<uint64_t>(exp_iq1(tern >> 8)) << 32);
#else
                grid8 = iq1_grid_lookup(idx);
#endif
            }
            reinterpret_cast<uint64_t *>(dst_words)[group] = grid8;
        }
        else if constexpr (CodebookId == ::llaminar2::kNativeQuantisedQ2_0Codebook)
        {
            uint64_t packed = 0u;
            if (valid_col)
            {
                const uint16_t b2 = reinterpret_cast<const uint16_t *>(payload)[group];
                const auto exp_q2 = [](uint32_t b) __attribute__((always_inline)) -> uint32_t {
                    const uint32_t pairs = (b | (b << 4)) & 0x0f0fu;
                    const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                    return __byte_perm(0x020100ffu, 0u, sel);
                };
                packed = static_cast<uint64_t>(exp_q2(b2 & 0xFFu)) | (static_cast<uint64_t>(exp_q2(b2 >> 8)) << 32);
            }
            reinterpret_cast<uint64_t *>(dst_words)[group] = packed;
        }

        if (group == 0)
        {
            using Traits = CodebookTraits<CodebookId>;
            if (valid_col)
            {
                const auto meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(
                    meta_planes, ::llaminar2::native_quantised_scale::blockMajorAddress(meta_planes, block, col, n));
                if constexpr (PreUnpackFP32)
                {
                    if constexpr (Traits::is_dual_scale)
                    {
                        const auto sc = native_quantised_dual_scales_rn<CodebookId>(meta.primary, meta.secondary);
                        smem_w_s0[smem_col] = sc.low;
                        smem_w_s1[smem_col] = sc.high;
                    }
                    else
                    {
                        smem_w_s0[smem_col] = native_quantised_single_scale_rn<CodebookId>(meta.primary, meta.secondary);
                        if constexpr (Traits::is_asymmetric)
                            smem_w_s1[smem_col] = fp16_bits_to_float(meta.secondary);
                    }
                }
                else
                {
                    smem_raw_sc[smem_col] = meta.primary;
                    if constexpr (Traits::requires_secondary_metadata)
                        smem_raw_sec[smem_col] = meta.secondary;
                }
                if constexpr (Traits::is_dual_scale_asym)
                    smem_emin_b[smem_col] = meta.emin;
                if constexpr (CodebookId == 17)
                {
                    smem_qh_b[smem_col] = static_cast<uint16_t>(payload[4]) |
                                          (static_cast<uint16_t>(payload[5]) << 8);
                }
            }
            else
            {
                if constexpr (PreUnpackFP32)
                {
                    smem_w_s0[smem_col] = 0.0f;
                    if constexpr (Traits::is_dual_scale || Traits::is_asymmetric)
                        smem_w_s1[smem_col] = 0.0f;
                }
                else
                {
                    smem_raw_sc[smem_col] = 0u;
                    if constexpr (Traits::requires_secondary_metadata)
                        smem_raw_sec[smem_col] = 0u;
                }
                if constexpr (Traits::is_dual_scale_asym)
                    smem_emin_b[smem_col] = 0u;
                if constexpr (CodebookId == 17)
                    smem_qh_b[smem_col] = 0u;
            }
        }
    }

    /** @brief Default direct FP32 matrix store epilogue for persistentImmaGemm. */
    struct DirectStoreEpilogue
    {
        static constexpr PrefillEpilogueKind kKind = PrefillEpilogueKind::DirectStore;
        float *__restrict__ dst;
        int ld;
        __device__ __forceinline__ void fillArgs(PrefillImmaArgs &a) const
        {
            a.ep_ptr0 = dst; a.ep_ptr1 = nullptr; a.ep_idx = nullptr; a.ep_i0 = ld; a.ep_i1 = 0;
        }
    };

    /** @brief Exact FP32 add-store epilogue: dst[row * ld + col] = add(dst[...], val). */
    struct AddStoreEpilogue
    {
        static constexpr PrefillEpilogueKind kKind = PrefillEpilogueKind::AddStore;
        float *__restrict__ dst;
        int ld;
        __device__ __forceinline__ void fillArgs(PrefillImmaArgs &a) const
        {
            a.ep_ptr0 = dst; a.ep_ptr1 = nullptr; a.ep_idx = nullptr; a.ep_i0 = ld; a.ep_i1 = 0;
        }
    };

    /** @brief Split-Q / fa_gate epilogue for QSA Wq projection ([M, 2*QDim] -> Q + fa_gate). */
    struct QSASplitQGateEpilogue
    {
        static constexpr PrefillEpilogueKind kKind = PrefillEpilogueKind::QSASplitQGate;
        float *__restrict__ q_dst;
        float *__restrict__ gate_dst;
        int q_dim;
        __device__ __forceinline__ void fillArgs(PrefillImmaArgs &a) const
        {
            a.ep_ptr0 = q_dst; a.ep_ptr1 = gate_dst; a.ep_idx = nullptr; a.ep_i0 = q_dim; a.ep_i1 = 0;
        }
    };

    template <PrefillEpilogueKind EpKind>
    __device__ __forceinline__ void storePrefillImmaElem(const PrefillImmaArgs &a, int row, int col, float val)
    {
        if constexpr (EpKind == PrefillEpilogueKind::DirectStore)
        {
            a.ep_ptr0[static_cast<std::size_t>(row) * a.ep_i0 + col] = val;
        }
        else if constexpr (EpKind == PrefillEpilogueKind::AddStore)
        {
            const std::size_t idx = static_cast<std::size_t>(row) * a.ep_i0 + col;
            a.ep_ptr0[idx] = device_fp32_contract::add(a.ep_ptr0[idx], val);
        }
        else if constexpr (EpKind == PrefillEpilogueKind::QSASplitQGate)
        {
            const int head = col >> 9;
            const int within = col & 511;
            const std::size_t row_off = static_cast<std::size_t>(row) * a.ep_i0 + head * 256;
            if (within < 256)
                a.ep_ptr0[row_off + within] = val;
            else
                a.ep_ptr1[row_off + (within - 256)] = val;
        }
        else if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
        {
            const int32_t packed = a.ep_idx[row];
            const int g_row = packed >> 8;
            const int slot = packed & 0xFF;
            const std::size_t flat_slot = static_cast<std::size_t>(g_row) * a.ep_i0 + slot;
            // Regular coherent load (NEVER __ldg: routing_weights_out is written earlier in Phase 4b).
            if (a.ep_ptr1 != nullptr)
                val = __fmul_rn(a.ep_ptr1[flat_slot], val);
            a.ep_ptr0[flat_slot * a.ep_i1 + col] = val;
        }
    }

    /**
     * @brief Single-argument sm_86 Tensor-Core GEMM body.
     *
     * For hot dense codebooks (`Q8_0=19, Q6_K=8, Q5_K=7, Q4_K=5, IQ4_NL=4, Q4_0=0, Q5_0=6`) runs
     * **`BM=64, BN=128, BK=32` double-buffered `cp.async` raw-payload + hidden cached superblock
     * metadata + `float2` stores** (`1.56-2.14x` faster than `BN=64`, `0B` spills, fits inside `15,872 B`!).
     * Reads all arguments from `sh.args` (1 pointer register ABI).
     */
    template <uint8_t CodebookId, PrefillEpilogueKind EpKind>
    static __device__ __forceinline__ void persistentImmaGemmBody(PrefillImmaShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        using Traits = CodebookTraits<CodebookId>;
        constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;
        constexpr bool kDualScale = Traits::is_dual_scale;
        constexpr bool kAsym = Traits::is_asymmetric;
        constexpr bool kIsSplitK = (EpKind == PrefillEpilogueKind::SplitKStore);
        constexpr int kStrideWords = 12;
        constexpr bool kUseBN128 =
            (CodebookId == 19 || CodebookId == 8 || CodebookId == 7 ||
             CodebookId == 5  || CodebookId == 4 || CodebookId == 0 || CodebookId == 6);

        const int M = sh.args.M;
        const int N = sh.args.w_n;
        const int blocks = static_cast<int>(sh.args.w_blocks_per_row);
        const int K = blocks * 32;
        if (M <= 0 || N <= 0 || blocks <= 0)
            return;

        const int tid = localTid();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int warp_m = warp >> 1; // 0..3 -> 16 rows/warp
        const int warp_n = warp & 1;  // 0..1 -> 64 (BN128) or 32 (BN64) cols/warp
        const int r0_local = warp_m * 16 + (lane >> 2);
        const int r1_local = r0_local + 8;
        const int c_off0 = (lane & 3) * 2;
        const int c_off1 = c_off0 + 1;

        if constexpr (kUseBN128)
        {
            constexpr int kPB = Traits::payload_bytes;
            constexpr int kBChunks16 = (128 * kPB) / 16; // 128 (Q4/IQ4), 160 (Q5), 192 (Q6), 256 (Q8)
            constexpr std::size_t kBOff = kNeedsSums ? 7680u : 6656u;
            constexpr std::size_t kWs0Off = kBOff + 2u * 128u * kPB;
            constexpr std::size_t kWs1Off = kWs0Off + 1024u;
            constexpr std::size_t kSbOff  = kWs1Off + ((kDualScale || kAsym) ? 1024u : 0u);
            static_assert(kSbOff + ((CodebookId != 19 && ::llaminar2::native_quantised_superblock::isSuperblockCoded(CodebookId)) ? 512u : 0u) <= 15872u,
                "BN=128 double-buffered layout must fit inside PrefillImmaShared pre-args storage");

            // Derive typed SMEM views on demand from sh.smem_a so ptxas resolves compile-time SMEM offsets (0 pointer regs!)
            auto get_s_a   = [&]() -> int32_t  (*)[64][kStrideWords] { return reinterpret_cast<int32_t  (*)[64][kStrideWords]>(sh.smem_a); };
            auto get_s_sa  = [&]() -> float    (*)[64]               { return reinterpret_cast<float    (*)[64]>(reinterpret_cast<uint8_t *>(sh.smem_a) + 6144u); };
            auto get_s_sum = [&]() -> int16_t  (*)[64][4]            { return reinterpret_cast<int16_t  (*)[64][4]>(reinterpret_cast<uint8_t *>(sh.smem_a) + 6656u); };
            auto get_s_bp  = [&]() -> uint8_t  (*)[128 * kPB]        { return reinterpret_cast<uint8_t  (*)[128 * kPB]>(reinterpret_cast<uint8_t *>(sh.smem_a) + kBOff); };
            auto get_s_ws0 = [&]() -> float    (*)[128]              { return reinterpret_cast<float    (*)[128]>(reinterpret_cast<uint8_t *>(sh.smem_a) + kWs0Off); };
            auto get_s_ws1 = [&]() -> float    (*)[128]              { return reinterpret_cast<float    (*)[128]>(reinterpret_cast<uint8_t *>(sh.smem_a) + kWs1Off); };
            auto get_s_sb  = [&]() -> uint32_t *                     { return reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(sh.smem_a) + kSbOff); };

            auto issue_cp = [&](int stg, int blk) {
                const int l_tid = localTid();
                const int l_M = sh.args.M;
                const int l_N = sh.args.w_n;
                const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
                const int row_base = sh.loop_state[1];
                const int col_base = sh.loop_state[2];
                if (l_tid < 128)
                {
                    auto *s_a = get_s_a();
                    auto *s_sa = get_s_sa();
                    auto *s_sum = get_s_sum();
                    const int8_t *__restrict__ A_codes = sh.args.A_codes;
                    const float *__restrict__ A_scales = sh.args.A_scales;
                    const int r = l_tid >> 1;
                    const int half = l_tid & 1;
                    const int gr = row_base + r;
                    const bool vr = gr < l_M;
                    const int8_t *src_a = vr ? (A_codes + (static_cast<std::size_t>(gr) * l_blocks + blk) * 32u + half * 16) : A_codes;
                    if constexpr (kNeedsSums)
                    {
                        const int16_t *__restrict__ A_sub_sums = sh.args.A_sub_sums;
                        if (A_sub_sums != nullptr)
                        {
                            cp_async_cg_16_zfill_128(&s_a[stg][r][half * 4], src_a, vr ? 16 : 0);
                            if (half == 0)
                            {
                                cp_async_ca_4_zfill(&s_sa[stg][r],
                                    vr ? (A_scales + static_cast<std::size_t>(gr) * l_blocks + blk) : A_scales, vr ? 4 : 0);
                                cp_async_ca_8_zfill(&s_sum[stg][r][0],
                                    vr ? (A_sub_sums + (static_cast<std::size_t>(gr) * l_blocks + blk) * 4u) : A_sub_sums, vr ? 8 : 0);
                            }
                        }
                        else
                        {
                            const int4 a4 = vr ? *reinterpret_cast<const int4 *>(src_a) : make_int4(0, 0, 0, 0);
                            *reinterpret_cast<int4 *>(&s_a[stg][r][half * 4]) = a4;
                            s_sum[stg][r][half * 2 + 0] = static_cast<int16_t>(__dp4a(a4.y, 0x01010101, __dp4a(a4.x, 0x01010101, 0)));
                            s_sum[stg][r][half * 2 + 1] = static_cast<int16_t>(__dp4a(a4.w, 0x01010101, __dp4a(a4.z, 0x01010101, 0)));
                            if (half == 0)
                                cp_async_ca_4_zfill(&s_sa[stg][r],
                                    vr ? (A_scales + static_cast<std::size_t>(gr) * l_blocks + blk) : A_scales, vr ? 4 : 0);
                        }
                    }
                    else
                    {
                        cp_async_cg_16_zfill_128(&s_a[stg][r][half * 4], src_a, vr ? 16 : 0);
                        if (half == 0)
                            cp_async_ca_4_zfill(&s_sa[stg][r],
                                vr ? (A_scales + static_cast<std::size_t>(gr) * l_blocks + blk) : A_scales, vr ? 4 : 0);
                    }
                }
                if (l_tid < kBChunks16)
                {
                    auto *s_bp = get_s_bp();
                    const int byte_off = l_tid * 16;
                    const int valid_bytes = min(128, l_N - col_base) * kPB;
                    const uint8_t *w_pay = sh.args.w_payload;
                    const std::size_t row_byte_base = (static_cast<std::size_t>(blk) * l_N + col_base) * kPB;
                    if (((l_N & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(w_pay) & 15u) == 0u))
                    {
                        const bool vc = byte_off < valid_bytes;
                        cp_async_cg_16_zfill_128(&s_bp[stg][byte_off], vc ? (w_pay + row_byte_base + byte_off) : w_pay, vc ? 16 : 0);
                    }
                    else
                    {
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi)
                        {
                            const int bo = byte_off + wi * 4;
                            *reinterpret_cast<uint32_t *>(&s_bp[stg][bo]) =
                                (bo < valid_bytes) ? __ldg(reinterpret_cast<const uint32_t *>(w_pay + row_byte_base + bo)) : 0u;
                        }
                    }
                }
                if constexpr (CodebookId == 19)
                {
                    if (l_tid >= 128 && l_tid < 144)
                    {
                        const int q = l_tid - 128; // 16 threads x 16B = 256B = 128 fp16 scales!
                        const uint16_t *w_sc = static_cast<const uint16_t *>(sh.args.w_scales);
                        const bool align_ok = ((l_N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(w_sc) & 15u) == 0u);
                        auto *s_ws16 = reinterpret_cast<uint16_t (*)[128]>(get_s_ws0());
                        if (align_ok)
                        {
                            const bool vc = (col_base + q * 8) < l_N;
                            cp_async_cg_16_zfill_128(
                                &s_ws16[stg][q * 8],
                                vc ? (w_sc + static_cast<std::size_t>(blk) * l_N + col_base + q * 8) : w_sc,
                                vc ? 16 : 0);
                        }
                        else
                        {
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                            {
                                const int gc = col_base + q * 8 + j;
                                s_ws16[stg][q * 8 + j] = (gc < l_N) ? __ldg(w_sc + static_cast<std::size_t>(blk) * l_N + gc) : uint16_t{0};
                            }
                        }
                    }
                }
                cp_async_commit();
            };

            auto load_meta_stage = [&](int stg, int blk, bool reload_sb) {
                const int l_tid = localTid();
                if (l_tid >= 128)
                {
                    const int l_N = sh.args.w_n;
                    const int col_base = sh.loop_state[2];
                    auto *s_ws0 = get_s_ws0();
                    auto *s_ws1 = get_s_ws1();
                    const int c = l_tid - 128;
                    const int gc = col_base + c;
                    if (gc < l_N)
                    {
                        if constexpr (CodebookId == 19)
                        {
                            s_ws0[stg][c] = __half2float(__ushort_as_half(
                                __ldg(static_cast<const uint16_t *>(sh.args.w_scales) + static_cast<std::size_t>(blk) * l_N + gc)));
                        }
                        else
                        {
                            const DeviceNativeQuantisedMatrixDesc w = sh.args.loadWeight();
                            const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(w);
                            const auto addr = ::llaminar2::native_quantised_scale::blockMajorAddress(mp, blk, gc, l_N);
                            ::llaminar2::native_quantised_superblock::StagedBlockMetadata meta;
                            if constexpr (::llaminar2::native_quantised_superblock::isSuperblockCoded(CodebookId))
                            {
                                if (mp.coded())
                                {
                                    uint32_t sb_val;
                                    if (reload_sb)
                                    {
                                        sb_val = ::llaminar2::native_quantised_superblock::loadSuperblock<CodebookId>(mp.secondary, addr.superblock);
                                        get_s_sb()[c] = sb_val;
                                    }
                                    else
                                    {
                                        sb_val = get_s_sb()[c];
                                    }
                                    const uint32_t code = ::llaminar2::native_quantised_superblock::loadCode<CodebookId>(mp.primary, addr.linear, mp.code_bit_shift);
                                    meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CodebookId>(code, sb_val);
                                }
                                else
                                {
                                    meta = ::llaminar2::native_quantised_scale::loadBlockMetadataAs<
                                        CodebookId, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm::PerBlock>(mp, addr);
                                }
                            }
                            else
                            {
                                meta = ::llaminar2::native_quantised_scale::loadBlockMetadataAs<
                                    CodebookId, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm::PerBlock>(mp, addr);
                            }
                            if constexpr (kDualScale)
                            {
                                const auto sc = native_quantised_dual_scales_rn<CodebookId>(meta.primary, meta.secondary);
                                s_ws0[stg][c] = sc.low;
                                s_ws1[stg][c] = sc.high;
                            }
                            else
                            {
                                s_ws0[stg][c] = native_quantised_single_scale_rn<CodebookId>(meta.primary, meta.secondary);
                                if constexpr (kAsym)
                                    s_ws1[stg][c] = fp16_bits_to_float(meta.secondary);
                            }
                        }
                    }
                    else
                    {
                        s_ws0[stg][c] = 0.0f;
                        if constexpr (kDualScale || kAsym)
                            s_ws1[stg][c] = 0.0f;
                    }
                }
            };

            if (localTid() == 0)
            {
                const int tiles_m = (sh.args.M + 63) / 64;
                const int tiles_n = (sh.args.w_n + 127) / 128;
                const int tiles_mn = tiles_m * tiles_n;
                const int sk = kIsSplitK ? max(1, sh.args.split_k) : 1;
                sh.loop_state[0] = sh.args.tile_start;
                sh.loop_state[6] = min(tiles_mn * sk, sh.args.tile_end);
                sh.loop_state[7] = tiles_n;
            }
            __syncthreads();

#pragma unroll 1
            for (;;)
            {
                const int tile = sh.loop_state[0];
                if (tile >= sh.loop_state[6])
                    break;
                if (localTid() == 0)
                {
                    const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
                    const int l_tiles_n = sh.loop_state[7];
                    const int l_tiles_mn = ((sh.args.M + 63) / 64) * l_tiles_n;
                    const int l_sk = kIsSplitK ? max(1, sh.args.split_k) : 1;
                    const int ks = kIsSplitK ? (tile / l_tiles_mn) : 0;
                    const int rem_tile = kIsSplitK ? (tile - ks * l_tiles_mn) : tile;
                    const int tm = rem_tile / l_tiles_n;
                    const int tn = rem_tile - tm * l_tiles_n;
                    sh.loop_state[1] = tm * 64;
                    sh.loop_state[2] = tn * 128;
                    sh.loop_state[3] = kIsSplitK ? ((ks * l_blocks) / l_sk) : 0;
                    sh.loop_state[4] = kIsSplitK ? (((ks + 1) * l_blocks) / l_sk) : l_blocks;
                    sh.loop_state[5] = ks;
                }
                __syncthreads();
                const int blk_begin = sh.loop_state[3];
                const int blk_end   = sh.loop_state[4];
                if (blk_begin < blk_end)
                {
                    float acc[8][4] = {};

                    issue_cp(0, blk_begin);
                    if constexpr (CodebookId != 19)
                        load_meta_stage(0, blk_begin, true);
                    cp_async_wait<0>();
                    __syncthreads();

#pragma unroll 1
                    for (int blk = blk_begin; blk < blk_end; ++blk)
                    {
                        const int cur = (blk - blk_begin) & 1;
                        const int nxt = cur ^ 1;
                        const bool has_nxt = (blk + 1 < blk_end);
                        if (has_nxt)
                            issue_cp(nxt, blk + 1);

                        const int l_tid = localTid();
                        const int l_warp = l_tid >> 5;
                        const int l_lane = l_tid & 31;
                        const int l_wm = l_warp >> 1;
                        const int l_wn = l_warp & 1;
                        const int l_r0 = l_wm * 16 + (l_lane >> 2);
                        const int l_r1 = l_r0 + 8;
                        const int l_lc = l_lane >> 2;
                        const int l_grp = l_lane & 3;
                        const int l_co0 = l_grp * 2;
                        const int l_co1 = l_co0 + 1;

                        uint32_t a_frag[4];
                        load_ldmatrix_a_m16n8k32(a_frag, &get_s_a()[cur][l_wm * 16][0], kStrideWords, l_lane);
                        const float sa0 = get_s_sa()[cur][l_r0];
                        const float sa1 = get_s_sa()[cur][l_r1];
                        int32_t r0_all = 0, r1_all = 0;
                        if constexpr (kAsym)
                        {
                            auto *s_sum = get_s_sum();
                            r0_all = (s_sum[cur][l_r0][0] + s_sum[cur][l_r0][1]) +
                                     (s_sum[cur][l_r0][2] + s_sum[cur][l_r0][3]);
                            r1_all = (s_sum[cur][l_r1][0] + s_sum[cur][l_r1][1]) +
                                     (s_sum[cur][l_r1][2] + s_sum[cur][l_r1][3]);
                        }

#pragma unroll
                        for (int nf = 0; nf < 8; ++nf)
                        {
                            const int col_off = l_wn * 64 + nf * 8;
                            const uint8_t *bp = &get_s_bp()[cur][(col_off + l_lc) * kPB];
                            uint32_t b_frag[2];
                            if constexpr (CodebookId == 19)
                            {
                                const auto *p32 = reinterpret_cast<const uint32_t *>(bp);
                                b_frag[0] = p32[l_grp];
                                b_frag[1] = p32[l_grp + 4];
                            }
                            else if constexpr (CodebookId == 0 || CodebookId == 5 || CodebookId == 4)
                            {
                                const uint32_t raw = reinterpret_cast<const uint32_t *>(bp)[l_grp];
                                if constexpr (CodebookId == 0)
                                {
                                    b_frag[0] = ((raw & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                                    b_frag[1] = (((raw >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                                }
                                else if constexpr (CodebookId == 5)
                                {
                                    b_frag[0] = raw & 0x0F0F0F0Fu;
                                    b_frag[1] = (raw >> 4) & 0x0F0F0F0Fu;
                                }
                                else
                                {
                                    nibble_lut_decode_word<4>(raw, b_frag[0], b_frag[1]);
                                }
                            }
                            else if constexpr (CodebookId == 6 || CodebookId == 7)
                            {
                                const auto *p32 = reinterpret_cast<const uint32_t *>(bp);
                                const uint32_t raw = p32[l_grp];
                                const uint32_t qh = p32[4];
                                const uint32_t m_lo = (qh >> (l_grp * 4)) & 0xFu;
                                const uint32_t m_hi = (qh >> (l_grp * 4 + 16)) & 0xFu;
                                const uint32_t hb_lo = (m_lo * 0x02040810u) & 0x10101010u;
                                const uint32_t hb_hi = (m_hi * 0x02040810u) & 0x10101010u;
                                uint32_t lo = (raw & 0x0F0F0F0Fu) | hb_lo;
                                uint32_t hi = ((raw >> 4) & 0x0F0F0F0Fu) | hb_hi;
                                if constexpr (CodebookId == 6)
                                {
                                    lo = centered_sub_16(lo);
                                    hi = centered_sub_16(hi);
                                }
                                b_frag[0] = lo;
                                b_frag[1] = hi;
                            }
                            else if constexpr (CodebookId == 8)
                            {
                                const uint32_t raw = reinterpret_cast<const uint32_t *>(bp)[l_grp];
                                const uint32_t qhl = bp[16 + l_grp];
                                const uint32_t qhh = bp[20 + l_grp];
                                b_frag[0] = q6k_decode_4_signed(raw & 0x0F0F0F0Fu, qhl);
                                b_frag[1] = q6k_decode_4_signed((raw >> 4) & 0x0F0F0F0Fu, qhh);
                            }

                            int32_t dot_lo[4] = {0, 0, 0, 0};
                            int32_t dot_hi[4] = {0, 0, 0, 0};
                            if constexpr (kDualScale)
                            {
                                const uint32_t b_lo[2] = {b_frag[0], 0u};
                                const uint32_t b_hi[2] = {0u, b_frag[1]};
                                mma_m16n8k32_s8(dot_lo, a_frag, b_lo);
                                mma_m16n8k32_s8(dot_hi, a_frag, b_hi);
                            }
                            else
                            {
                                mma_m16n8k32_s8(dot_lo, a_frag, b_frag);
                            }

                            const int c0 = col_off + l_co0;
                            const int c1 = col_off + l_co1;
                            if constexpr (CodebookId == 19)
                            {
                                auto *s_ws16 = reinterpret_cast<const uint16_t (*)[128]>(get_s_ws0());
                                const float ws0_0 = __half2float(__ushort_as_half(s_ws16[cur][c0]));
                                const float ws0_1 = __half2float(__ushort_as_half(s_ws16[cur][c1]));
                                acc[nf][0] = __fadd_rn(acc[nf][0], device_native_quantised_contract::singleScaleBlock(dot_lo[0], ws0_0, sa0));
                                acc[nf][1] = __fadd_rn(acc[nf][1], device_native_quantised_contract::singleScaleBlock(dot_lo[1], ws0_1, sa0));
                                acc[nf][2] = __fadd_rn(acc[nf][2], device_native_quantised_contract::singleScaleBlock(dot_lo[2], ws0_0, sa1));
                                acc[nf][3] = __fadd_rn(acc[nf][3], device_native_quantised_contract::singleScaleBlock(dot_lo[3], ws0_1, sa1));
                            }
                            else
                            {
                                const float ws0_0 = get_s_ws0()[cur][c0];
                                const float ws0_1 = get_s_ws0()[cur][c1];
                                const float ws1_0 = (kDualScale || kAsym) ? get_s_ws1()[cur][c0] : 0.0f;
                                const float ws1_1 = (kDualScale || kAsym) ? get_s_ws1()[cur][c1] : 0.0f;
                                acc[nf][0] = __fadd_rn(acc[nf][0], evalPrefillContribFromFP32Scales<CodebookId>(dot_lo[0], dot_hi[0], sa0, ws0_0, ws1_0, 0u, r0_all, 0,0,0u,0,0,0,0));
                                acc[nf][1] = __fadd_rn(acc[nf][1], evalPrefillContribFromFP32Scales<CodebookId>(dot_lo[1], dot_hi[1], sa0, ws0_1, ws1_1, 0u, r0_all, 0,0,0u,0,0,0,0));
                                acc[nf][2] = __fadd_rn(acc[nf][2], evalPrefillContribFromFP32Scales<CodebookId>(dot_lo[2], dot_hi[2], sa1, ws0_0, ws1_0, 0u, r1_all, 0,0,0u,0,0,0,0));
                                acc[nf][3] = __fadd_rn(acc[nf][3], evalPrefillContribFromFP32Scales<CodebookId>(dot_lo[3], dot_hi[3], sa1, ws0_1, ws1_1, 0u, r1_all, 0,0,0u,0,0,0,0));
                            }
                            asm volatile("" : "+f"(acc[nf][0]), "+f"(acc[nf][1]), "+f"(acc[nf][2]), "+f"(acc[nf][3]));
                        }

                        if (has_nxt)
                        {
                            if constexpr (CodebookId != 19)
                                load_meta_stage(nxt, blk + 1, ((blk + 1) & 7) == 0);
                            cp_async_wait<0>();
                            __syncthreads();
                        }
                    }

                    // Vectorized float2 epilogue
                    const int l_tid = localTid();
                    const int l_warp = l_tid >> 5;
                    const int l_lane = l_tid & 31;
                    const int l_wm = l_warp >> 1;
                    const int l_wn = l_warp & 1;
                    const int l_M = sh.args.M;
                    const int l_N = sh.args.w_n;
                    const int row_base = sh.loop_state[1];
                    const int col_base = sh.loop_state[2];
                    const int gr0 = row_base + l_wm * 16 + (l_lane >> 2);
                    const int gr1 = gr0 + 8;
                    const int l_co0 = (l_lane & 3) * 2;
                    if constexpr (kIsSplitK)
                    {
                        const int l_sk = max(1, sh.args.split_k);
                        const int l_ks = sh.loop_state[5];
                        float *dst = (l_sk > 1)
                            ? (sh.args.ep_ptr1 + static_cast<std::size_t>(l_ks) * l_M * l_N)
                            : sh.args.ep_ptr0;
#pragma unroll
                        for (int nf = 0; nf < 8; ++nf)
                        {
                            const int gc0 = col_base + l_wn * 64 + nf * 8 + l_co0;
                            if (((l_N & 1) == 0) && gc0 + 1 < l_N)
                            {
                                if (gr0 < l_M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr0) * l_N + gc0) = make_float2(acc[nf][0], acc[nf][1]);
                                if (gr1 < l_M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr1) * l_N + gc0) = make_float2(acc[nf][2], acc[nf][3]);
                            }
                            else
                            {
                                if (gr0 < l_M) { if (gc0 < l_N) dst[static_cast<std::size_t>(gr0)*l_N + gc0] = acc[nf][0]; if (gc0+1 < l_N) dst[static_cast<std::size_t>(gr0)*l_N + gc0+1] = acc[nf][1]; }
                                if (gr1 < l_M) { if (gc0 < l_N) dst[static_cast<std::size_t>(gr1)*l_N + gc0] = acc[nf][2]; if (gc0+1 < l_N) dst[static_cast<std::size_t>(gr1)*l_N + gc0+1] = acc[nf][3]; }
                            }
                        }
                    }
                    else if constexpr (EpKind == PrefillEpilogueKind::DirectStore)
                    {
                        float *dst = sh.args.ep_ptr0;
                        const int ld = sh.args.ep_i0;
#pragma unroll
                        for (int nf = 0; nf < 8; ++nf)
                        {
                            const int gc0 = col_base + l_wn * 64 + nf * 8 + l_co0;
                            if (((ld & 1) == 0) && gc0 + 1 < l_N)
                            {
                                if (gr0 < l_M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr0) * ld + gc0) = make_float2(acc[nf][0], acc[nf][1]);
                                if (gr1 < l_M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr1) * ld + gc0) = make_float2(acc[nf][2], acc[nf][3]);
                            }
                            else
                            {
                                if (gr0 < l_M) { if (gc0 < l_N) dst[static_cast<std::size_t>(gr0)*ld + gc0] = acc[nf][0]; if (gc0+1 < l_N) dst[static_cast<std::size_t>(gr0)*ld + gc0+1] = acc[nf][1]; }
                                if (gr1 < l_M) { if (gc0 < l_N) dst[static_cast<std::size_t>(gr1)*ld + gc0] = acc[nf][2]; if (gc0+1 < l_N) dst[static_cast<std::size_t>(gr1)*ld + gc0+1] = acc[nf][3]; }
                            }
                        }
                    }
                    else if constexpr (EpKind == PrefillEpilogueKind::QSASplitQGate)
                    {
                        float *q_dst = sh.args.ep_ptr0;
                        float *g_dst = sh.args.ep_ptr1;
                        const int q_dim = sh.args.ep_i0;
#pragma unroll
                        for (int nf = 0; nf < 8; ++nf)
                        {
                            const int gc0 = col_base + l_wn * 64 + nf * 8 + l_co0;
                            if (gc0 + 1 < l_N)
                            {
                                const int head = gc0 >> 9;
                                const int within = gc0 & 511;
                                float *base_ptr = (within < 256) ? q_dst : g_dst;
                                const int col_in = head * 256 + ((within < 256) ? within : (within - 256));
                                if (gr0 < l_M) *reinterpret_cast<float2 *>(base_ptr + static_cast<std::size_t>(gr0) * q_dim + col_in) = make_float2(acc[nf][0], acc[nf][1]);
                                if (gr1 < l_M) *reinterpret_cast<float2 *>(base_ptr + static_cast<std::size_t>(gr1) * q_dim + col_in) = make_float2(acc[nf][2], acc[nf][3]);
                            }
                        }
                    }
                    else
                    {
#pragma unroll
                        for (int nf = 0; nf < 8; ++nf)
                        {
                            const int col_off = l_wn * 64 + nf * 8;
#pragma unroll
                            for (int e = 0; e < 4; ++e)
                            {
                                const int g_row = row_base + l_wm * 16 + frag_row(l_lane, e);
                                const int g_col = col_base + col_off + frag_col(l_lane, e);
                                if (g_row < l_M && g_col < l_N)
                                    storePrefillImmaElem<EpKind>(sh.args, g_row, g_col, acc[nf][e]);
                            }
                        }
                    }
                }
                __syncthreads();
                if (localTid() == 0)
                    sh.loop_state[0] = tile + sh.args.tile_stride;
                __syncthreads();
            }
            return;
        }

        const int tiles_m = (M + 63) / 64;
        const int tiles_n = (N + 63) / 64;
        const int tiles_mn = tiles_m * tiles_n;
        const int sk = kIsSplitK ? max(1, sh.args.split_k) : 1;
        const int total_tiles = min(tiles_mn * sk, sh.args.tile_end);

        auto load_stage = [&](int stage, int row_base, int col_base, int blk) {
            // Read pointers from sh.args inside load_stage so they are NOT live across the MMA loop!
            if (tid < 128)
            {
                const int8_t *__restrict__ A_codes = sh.args.A_codes;
                const float *__restrict__ A_scales = sh.args.A_scales;
                const int16_t *__restrict__ A_sub_sums = sh.args.A_sub_sums;
                const int r = tid >> 1;
                const int half = tid & 1;
                const int g_row = row_base + r;
                const bool valid_r = g_row < M;
                const int8_t *src_a = valid_r
                    ? (A_codes + static_cast<std::size_t>(g_row) * K + blk * 32 + half * 16)
                    : A_codes;
                if constexpr (kNeedsSums)
                {
                    if (A_sub_sums != nullptr)
                    {
                        cp_async_cg_16_zfill_128(&sh.smem_a[stage][r][half * 4], src_a, valid_r ? 16 : 0);
                        if (half == 0)
                        {
                            sh.smem_scale_a[stage][r] = valid_r ? A_scales[static_cast<std::size_t>(g_row) * blocks + blk] : 0.0f;
                            const std::size_t sbase = (static_cast<std::size_t>(g_row) * blocks + blk) * 4u;
                            sh.smem_sum_a[stage][0][r] = valid_r ? A_sub_sums[sbase + 0u] : int16_t{0};
                            sh.smem_sum_a[stage][1][r] = valid_r ? A_sub_sums[sbase + 1u] : int16_t{0};
                            sh.smem_sum_a[stage][2][r] = valid_r ? A_sub_sums[sbase + 2u] : int16_t{0};
                            sh.smem_sum_a[stage][3][r] = valid_r ? A_sub_sums[sbase + 3u] : int16_t{0};
                        }
                    }
                    else
                    {
                        const int4 a4 = valid_r ? *reinterpret_cast<const int4 *>(src_a) : make_int4(0, 0, 0, 0);
                        *reinterpret_cast<int4 *>(&sh.smem_a[stage][r][half * 4]) = a4;
                        sh.smem_sum_a[stage][half * 2 + 0][r] = static_cast<int16_t>(__dp4a(a4.y, 0x01010101, __dp4a(a4.x, 0x01010101, 0)));
                        sh.smem_sum_a[stage][half * 2 + 1][r] = static_cast<int16_t>(__dp4a(a4.w, 0x01010101, __dp4a(a4.z, 0x01010101, 0)));
                        if (half == 0)
                            sh.smem_scale_a[stage][r] = valid_r ? A_scales[static_cast<std::size_t>(g_row) * blocks + blk] : 0.0f;
                    }
                }
                else
                {
                    cp_async_cg_16_zfill_128(&sh.smem_a[stage][r][half * 4], src_a, valid_r ? 16 : 0);
                    if (half == 0)
                        sh.smem_scale_a[stage][r] = valid_r ? A_scales[static_cast<std::size_t>(g_row) * blocks + blk] : 0.0f;
                }
            }
            // B tile loading
            const DeviceNativeQuantisedMatrixDesc w = sh.args.loadWeight();
            if constexpr (CodebookId == 19)
            {
                if (tid >= 128)
                {
                    const int c = (tid - 128) >> 1;
                    const int half = tid & 1;
                    const int g_col = col_base + c;
                    const bool valid_c = g_col < N;
                    const std::size_t elem = static_cast<std::size_t>(blk) * N + g_col;
                    cp_async_cg_16_zfill_128(
                        &sh.smem_b[stage][c][half * 4],
                        valid_c ? (w.payload + elem * 32u + half * 16u) : w.payload,
                        valid_c ? 16 : 0);
                    if (half == 0)
                        sh.b_meta.fp32.s0[stage][c] = valid_c
                            ? __half2float(__ushort_as_half(static_cast<const uint16_t *>(w.scales)[elem]))
                            : 0.0f;
                }
            }
            else
            {
                const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);
                decodePrefillB8ColsStride48<CodebookId, true>(
                    w, meta_planes, blk, col_base, warp, lane,
                    sh.smem_b[stage], sh.b_meta.fp32.s0[stage], sh.b_meta.fp32.s1[stage],
                    nullptr, nullptr, sh.smem_emin_b[stage], sh.smem_qh_b[stage]);
            }
            cp_async_commit();
        };

        for (int tile = sh.args.tile_start; tile < total_tiles; tile += sh.args.tile_stride)
        {
            const int ks = kIsSplitK ? (tile / tiles_mn) : 0;
            const int rem_tile = kIsSplitK ? (tile - ks * tiles_mn) : tile;
            const int tm = rem_tile / tiles_n;
            const int tn = rem_tile - tm * tiles_n;
            const int row_base = tm * 64;
            const int col_base = tn * 64;
            const int blk_begin = kIsSplitK ? ((ks * blocks) / sk) : 0;
            const int blk_end   = kIsSplitK ? (((ks + 1) * blocks) / sk) : blocks;
            if (blk_begin >= blk_end)
                continue;

            float acc[4][4] = {};
            load_stage(0, row_base, col_base, blk_begin);
            cp_async_wait<0>();
            __syncthreads();

#pragma unroll 1
            for (int blk = blk_begin; blk < blk_end; ++blk)
            {
                const int cur = (blk - blk_begin) & 1;
                const int nxt = cur ^ 1;
                if (blk + 1 < blk_end)
                    load_stage(nxt, row_base, col_base, blk + 1);

                uint32_t a_frag[4];
                load_ldmatrix_a_m16n8k32(a_frag, &sh.smem_a[cur][warp_m * 16][0], kStrideWords, lane);

                // Hoist A row scales & only the exact subgroup sums needed by CodebookId (saves 12 regs on Q4_K/Q5_K!)
                const float sa0 = sh.smem_scale_a[cur][r0_local];
                const float sa1 = sh.smem_scale_a[cur][r1_local];
                int32_t r0_s0 = 0, r0_s1 = 0, r0_s2 = 0, r0_s3 = 0, r0_lo = 0, r0_hi = 0, r0_all = 0;
                int32_t r1_s0 = 0, r1_s1 = 0, r1_s2 = 0, r1_s3 = 0, r1_lo = 0, r1_hi = 0, r1_all = 0;
                if constexpr (Traits::is_iq1_m)
                {
                    r0_s0 = sh.smem_sum_a[cur][0][r0_local]; r0_s1 = sh.smem_sum_a[cur][1][r0_local];
                    r0_s2 = sh.smem_sum_a[cur][2][r0_local]; r0_s3 = sh.smem_sum_a[cur][3][r0_local];
                    r1_s0 = sh.smem_sum_a[cur][0][r1_local]; r1_s1 = sh.smem_sum_a[cur][1][r1_local];
                    r1_s2 = sh.smem_sum_a[cur][2][r1_local]; r1_s3 = sh.smem_sum_a[cur][3][r1_local];
                }
                else if constexpr (Traits::is_dual_scale_asym)
                {
                    r0_lo = sh.smem_sum_a[cur][0][r0_local] + sh.smem_sum_a[cur][1][r0_local];
                    r0_hi = sh.smem_sum_a[cur][2][r0_local] + sh.smem_sum_a[cur][3][r0_local];
                    r1_lo = sh.smem_sum_a[cur][0][r1_local] + sh.smem_sum_a[cur][1][r1_local];
                    r1_hi = sh.smem_sum_a[cur][2][r1_local] + sh.smem_sum_a[cur][3][r1_local];
                }
                else if constexpr (Traits::is_asymmetric)
                {
                    r0_all = (sh.smem_sum_a[cur][0][r0_local] + sh.smem_sum_a[cur][1][r0_local]) +
                             (sh.smem_sum_a[cur][2][r0_local] + sh.smem_sum_a[cur][3][r0_local]);
                    r1_all = (sh.smem_sum_a[cur][0][r1_local] + sh.smem_sum_a[cur][1][r1_local]) +
                             (sh.smem_sum_a[cur][2][r1_local] + sh.smem_sum_a[cur][3][r1_local]);
                }

#pragma unroll
                for (int nf = 0; nf < 4; ++nf)
                {
                    const int col_off = warp_n * 32 + nf * 8;
                    uint32_t b_frag[2];
                    load_ldmatrix_b_m16n8k32(b_frag, &sh.smem_b[cur][col_off][0], kStrideWords, lane);

                    int32_t dot_lo[4] = {0, 0, 0, 0};
                    int32_t dot_hi[4] = {0, 0, 0, 0};
                    if constexpr (kDualScale)
                    {
                        const uint32_t b_lo[2] = {b_frag[0], 0u};
                        const uint32_t b_hi[2] = {0u, b_frag[1]};
                        mma_m16n8k32_s8(dot_lo, a_frag, b_lo);
                        mma_m16n8k32_s8(dot_hi, a_frag, b_hi);
                    }
                    else
                    {
                        mma_m16n8k32_s8(dot_lo, a_frag, b_frag);
                    }

                    // Load pre-unpacked FP32 scales ONCE for col0 & col1, reuse across r0 & r1!
                    const int c0 = col_off + c_off0;
                    const int c1 = col_off + c_off1;
                    const float ws0_0 = sh.b_meta.fp32.s0[cur][c0];
                    const float ws0_1 = sh.b_meta.fp32.s0[cur][c1];
                    const float ws1_0 = (kDualScale || Traits::is_asymmetric) ? sh.b_meta.fp32.s1[cur][c0] : 0.0f;
                    const float ws1_1 = (kDualScale || Traits::is_asymmetric) ? sh.b_meta.fp32.s1[cur][c1] : 0.0f;
                    const uint32_t em0 = Traits::is_dual_scale_asym ? sh.smem_emin_b[cur][c0] : 0u;
                    const uint32_t em1 = Traits::is_dual_scale_asym ? sh.smem_emin_b[cur][c1] : 0u;
                    const uint16_t qh0 = (CodebookId == 17) ? sh.smem_qh_b[cur][c0] : 0u;
                    const uint16_t qh1 = (CodebookId == 17) ? sh.smem_qh_b[cur][c1] : 0u;

                    if constexpr (CodebookId == 19)
                    {
                        acc[nf][0] = __fadd_rn(acc[nf][0], device_native_quantised_contract::singleScaleBlock(dot_lo[0], ws0_0, sa0));
                        acc[nf][1] = __fadd_rn(acc[nf][1], device_native_quantised_contract::singleScaleBlock(dot_lo[1], ws0_1, sa0));
                        acc[nf][2] = __fadd_rn(acc[nf][2], device_native_quantised_contract::singleScaleBlock(dot_lo[2], ws0_0, sa1));
                        acc[nf][3] = __fadd_rn(acc[nf][3], device_native_quantised_contract::singleScaleBlock(dot_lo[3], ws0_1, sa1));
                    }
                    else
                    {
                        acc[nf][0] = __fadd_rn(acc[nf][0], evalPrefillContribFromFP32Scales<CodebookId>(
                            dot_lo[0], dot_hi[0], sa0, ws0_0, ws1_0, em0, r0_all, r0_lo, r0_hi, qh0, r0_s0, r0_s1, r0_s2, r0_s3));
                        acc[nf][1] = __fadd_rn(acc[nf][1], evalPrefillContribFromFP32Scales<CodebookId>(
                            dot_lo[1], dot_hi[1], sa0, ws0_1, ws1_1, em1, r0_all, r0_lo, r0_hi, qh1, r0_s0, r0_s1, r0_s2, r0_s3));
                        acc[nf][2] = __fadd_rn(acc[nf][2], evalPrefillContribFromFP32Scales<CodebookId>(
                            dot_lo[2], dot_hi[2], sa1, ws0_0, ws1_0, em0, r1_all, r1_lo, r1_hi, qh0, r1_s0, r1_s1, r1_s2, r1_s3));
                        acc[nf][3] = __fadd_rn(acc[nf][3], evalPrefillContribFromFP32Scales<CodebookId>(
                            dot_lo[3], dot_hi[3], sa1, ws0_1, ws1_1, em1, r1_all, r1_lo, r1_hi, qh1, r1_s0, r1_s1, r1_s2, r1_s3));
                    }
                    asm volatile("" : "+f"(acc[nf][0]), "+f"(acc[nf][1]), "+f"(acc[nf][2]), "+f"(acc[nf][3]));
                }

                if (blk + 1 < blk_end)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Epilogue store
            if constexpr (kIsSplitK)
            {
                float *dst = (sk > 1)
                    ? (sh.args.ep_ptr1 + static_cast<std::size_t>(ks) * M * N)
                    : sh.args.ep_ptr0;
                const int gr0 = row_base + r0_local;
                const int gr1 = row_base + r1_local;
#pragma unroll
                for (int nf = 0; nf < 4; ++nf)
                {
                    const int gc0 = col_base + warp_n * 32 + nf * 8 + c_off0;
                    if (gc0 + 1 < N && ((N & 1) == 0))
                    {
                        if (gr0 < M)
                            *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr0) * N + gc0) = make_float2(acc[nf][0], acc[nf][1]);
                        if (gr1 < M)
                            *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr1) * N + gc0) = make_float2(acc[nf][2], acc[nf][3]);
                    }
                    else
                    {
                        if (gr0 < M)
                        {
                            if (gc0 < N)     dst[static_cast<std::size_t>(gr0) * N + gc0]     = acc[nf][0];
                            if (gc0 + 1 < N) dst[static_cast<std::size_t>(gr0) * N + gc0 + 1] = acc[nf][1];
                        }
                        if (gr1 < M)
                        {
                            if (gc0 < N)     dst[static_cast<std::size_t>(gr1) * N + gc0]     = acc[nf][2];
                            if (gc0 + 1 < N) dst[static_cast<std::size_t>(gr1) * N + gc0 + 1] = acc[nf][3];
                        }
                    }
                }
            }
            else
            {
#pragma unroll
                for (int nf = 0; nf < 4; ++nf)
                {
                    const int col_off = warp_n * 32 + nf * 8;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        const int g_row = row_base + warp_m * 16 + frag_row(lane, e);
                        const int g_col = col_base + col_off + frag_col(lane, e);
                        if (g_row < M && g_col < N)
                            storePrefillImmaElem<EpKind>(sh.args, g_row, g_col, acc[nf][e]);
                    }
                }
            }
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Decode one 8-col x K32 block directly into mma.sync.m16n8k32 register layout `b_frag[2]`
     *        for payload_bytes >= 12 codebooks (Class D: Q8_0, Q4_*, Q5_*, Q6_K, Q3_K, IQ3_*).
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void decodeRegBDirectClassD(
        const DeviceNativeQuantisedMatrixDesc &w,
        int blk,
        int col,
        bool valid_col,
        int lane,
        int group,
        uint32_t b_frag[2])
    {
        using namespace ::llaminar2::cuda_native_quantised;
        constexpr int kPayloadBytes = CodebookTraits<CodebookId>::payload_bytes;
        const uint8_t *payload = valid_col
            ? (w.payload + (static_cast<std::size_t>(blk) * w.n + col) * kPayloadBytes)
            : nullptr;

        if constexpr (CodebookId == 19)
        {
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                b_frag[0] = __ldg(p32 + group);
                b_frag[1] = __ldg(p32 + group + 4);
            }
            else
            {
                b_frag[0] = 0u;
                b_frag[1] = 0u;
            }
        }
        else if constexpr (CodebookId == 0 || CodebookId == 5 || CodebookTraits<CodebookId>::is_nibble_lut)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const uint32_t raw = __ldg(reinterpret_cast<const uint32_t *>(payload) + group);
                if constexpr (CodebookId == 0)
                {
                    low = ((raw & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                    high = (((raw >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                }
                else if constexpr (CodebookId == 5)
                {
                    low = raw & 0x0F0F0F0Fu;
                    high = (raw >> 4) & 0x0F0F0F0Fu;
                }
                else
                {
                    nibble_lut_decode_word<CodebookId>(raw, low, high);
                }
            }
            b_frag[0] = low;
            b_frag[1] = high;
        }
        else if constexpr (CodebookId == 6 || CodebookId == 7)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                const uint32_t raw = __ldg(p32 + group);
                const uint32_t qh = __ldg(p32 + 4);
                const uint32_t hb_lo = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (group * 4)) & 0xFu);
                const uint32_t hb_hi = ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (group * 4 + 16)) & 0xFu);
                low = (raw & 0x0F0F0F0Fu) | hb_lo;
                high = ((raw >> 4) & 0x0F0F0F0Fu) | hb_hi;
                if constexpr (CodebookId == 6)
                {
                    low = centered_sub_16(low);
                    high = centered_sub_16(high);
                }
            }
            b_frag[0] = low;
            b_frag[1] = high;
        }
        else if constexpr (CodebookId == 8)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const uint32_t raw = __ldg(reinterpret_cast<const uint32_t *>(payload) + group);
                const uint32_t qhl = __ldg(payload + 16 + group);
                const uint32_t qhh = __ldg(payload + 20 + group);
                low = q6k_decode_4_signed(raw & 0x0F0F0F0Fu, qhl);
                high = q6k_decode_4_signed((raw >> 4) & 0x0F0F0F0Fu, qhh);
            }
            b_frag[0] = low;
            b_frag[1] = high;
        }
        else if constexpr (CodebookId == 9)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                const uint32_t raw_lo = __ldg(p32 + 0);
                const uint32_t raw_hi = __ldg(p32 + 1);
                const uint32_t hbits = __ldg(p32 + 2);
                low = centered_sub_4(((raw_lo >> (group * 2)) & 0x03030303u) |
                    q3k_highbit_pack((hbits >> (group * 4)) & 0xFu));
                high = centered_sub_4(((raw_hi >> (group * 2)) & 0x03030303u) |
                    q3k_highbit_pack((hbits >> (16 + group * 4)) & 0xFu));
            }
            b_frag[0] = low;
            b_frag[1] = high;
        }
        else if constexpr (CodebookId == 11 || CodebookId == 12)
        {
            constexpr int kSignBase = (CodebookId == 11) ? 9 : 8;
            uint32_t w0 = 0u, w1 = 0u;
            if (valid_col)
            {
                const int g0 = group * 2;
                const int g1 = g0 + 1;
                int idx0 = static_cast<int>(__ldg(payload + g0));
                int idx1 = static_cast<int>(__ldg(payload + g1));
                if constexpr (CodebookId == 11)
                {
                    const uint8_t qh = __ldg(payload + 8);
                    idx0 |= static_cast<int>((qh >> g0) & 1u) << 8;
                    idx1 |= static_cast<int>((qh >> g1) & 1u) << 8;
                }
                const uint32_t grid0 = iq3_grid_lookup<CodebookId>(idx0);
                const uint32_t grid1 = iq3_grid_lookup<CodebookId>(idx1);
                uint8_t signs = __ldg(payload + kSignBase + group);
                if constexpr (CodebookId == 12)
                    signs = static_cast<uint8_t>((signs & 0x7Fu) | ((__popc(signs & 0x7Fu) & 1u) << 7));
                w0 = iq_apply_signs_4(grid0, signs & 0x0Fu);
                w1 = iq_apply_signs_4(grid1, signs >> 4);
            }
            const int base_lane = lane & ~3;
            const int src_lo = base_lane | (group >> 1);
            const int src_hi = base_lane | (2 + (group >> 1));
            const uint32_t l0 = ptxShflIdx32(w0, src_lo);
            const uint32_t l1 = ptxShflIdx32(w1, src_lo);
            const uint32_t h0 = ptxShflIdx32(w0, src_hi);
            const uint32_t h1 = ptxShflIdx32(w1, src_hi);
            b_frag[0] = (group & 1) ? l1 : l0;
            b_frag[1] = (group & 1) ? h1 : h0;
        }
    }

    /**
     * @brief Unified 0-ULP Register-Direct 4-Kblock Coalesced-Pipelined `BM=16, BN=64*NT` IMMA GEMM.
     *
     * Saturates RTX 3090 GDDR6X Little's Law (`16 KB/SM` in-flight across 4 K-blocks x NT strips)
     * with ZERO SMEM staging for weights B, 0% idle warps on small-M routed MoE experts, and
     * complete 19-codebook support:
     *  - `FusedGateUpSwiGLUQ8` (`NT=2`, `BN=64`): computes Gate + Up simultaneously in registers,
     *    fuses SwiGLU + warp32 Q8 quantization via 4 KB SMEM, eliminating global `gate_buf`/`up_buf`!
     *  - `StageGateSmem` + `UpWithSmemGateSwiGLUQ8` (`NT=1`, `BN=64`): exact mixed `gate_cb != up_cb`
     *    fused Gate+Up+SwiGLU-Q8 with O(C) instantiations and zero global `gate_buf`/`up_buf`!
     *  - `RoutedDownScatter` (`NT=4`, `BN=256`): 710 GB/s R+W routed Down directly into `route_partials`.
     *  - `DirectStore` / `SplitKStore` (`NT=1` or `4`): HC Down (`SK=1..5`) and Shared Down!
     */
    template <uint8_t CodebookId, int NT, PrefillEpilogueKind EpKind, uint8_t CodebookId2 = CodebookId>
    static __device__ __forceinline__ void persistentImmaRegBM16Body(PrefillImmaShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        using Traits = CodebookTraits<CodebookId>;
        using Traits2 = CodebookTraits<CodebookId2>;
        constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m ||
                                    Traits2::is_asymmetric || Traits2::is_dual_scale_asym || Traits2::is_iq1_m;
        constexpr bool kHasS1 = Traits::is_dual_scale || Traits::is_asymmetric ||
                                Traits2::is_dual_scale || Traits2::is_asymmetric;
        constexpr bool kHasEmin = Traits::is_dual_scale_asym || Traits2::is_dual_scale_asym;
        constexpr int kPayloadBytes = Traits::payload_bytes;
        constexpr bool kPipeB = (Traits::payload_bytes <= 9) && (Traits2::payload_bytes <= 9);
        constexpr bool kHasEx = (CodebookId == 13 || CodebookId == 14 || CodebookId2 == 13 || CodebookId2 == 14);
        constexpr bool kIsFusedGU = (EpKind == PrefillEpilogueKind::FusedGateUpSwiGLUQ8);
        constexpr bool kIsSplitK = (EpKind == PrefillEpilogueKind::SplitKStore);
        constexpr int kTileCols = kIsFusedGU ? 64 : (64 * NT);
        constexpr int kStrideWords = 12;

        static_assert(!kIsFusedGU || NT == 2, "FusedGateUpSwiGLUQ8 requires NT == 2");
        static_assert(NT >= 1 && NT <= 4, "NT must be in [1, 4]");

        // Alias PrefillImmaShared activation banks into 4-Kblock double buffers (exact sizes: 6144B, 512B, 1024B).
        auto *s_a    = reinterpret_cast<int32_t (*)[4][16][12]>(sh.smem_a);
        auto *s_sa   = reinterpret_cast<float   (*)[4][16]>(sh.smem_scale_a);
        auto *s_suma = reinterpret_cast<int16_t (*)[4][4][16]>(sh.smem_sum_a);

        if (sh.args.M <= 0 || sh.args.w_n <= 0 || sh.args.w_blocks_per_row == 0u)
            return;

        const int tid = localTid();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int local_col = lane >> 2;   // 0..7 (also == r0)
        const int group = lane & 3;        // 0..3
        const int r0 = local_col;          // 0..7
        const int r1 = local_col + 8;      // 8..15
        const int c_in_warp0 = group * 2;
        const int c_in_warp1 = c_in_warp0 + 1;

        constexpr bool kUse1kPay = (kPipeB && NT == 4); // 32-lane coalesced 256B/warp payload load
        // Reuse already-allocated unused SMEM banks (sh.smem_b=6144B, sh.b_meta=1024B, sh.smem_emin_b=512B)
        // for per-warp payload & FP32 scales so 0 payload/scale regs live across the MMA inner loop!
        constexpr bool kUseSmemPipe = kPipeB && (NT == 4 || kIsFusedGU);
        static_assert(sizeof(sh.smem_b) >= 6144u);
        auto *sb_base = reinterpret_cast<uint8_t *>(sh.smem_b);
        auto *pay4_s  = reinterpret_cast<uint64_t (*)[32]>(sb_base);                  // NT=4: 2048 B [8][32]
        auto *pay2_s  = reinterpret_cast<uint64_t (*)[2][32]>(sb_base);               // NT=2: 4096 B [8][2][32]
        auto *ex_s    = reinterpret_cast<uint32_t (*)[32]>(sb_base + 4096u);          // 1024 B [8][32]
        auto *s0_4_s  = reinterpret_cast<float    (*)[32]>(sb_base + 2048u);          // NT=4: 1024 B [8][32]
        auto *s1_4_s  = reinterpret_cast<float    (*)[32]>(sb_base + 3072u);          // NT=4: 1024 B [8][32]
        auto *em_4_s  = reinterpret_cast<uint32_t (*)[32]>(sb_base + 5120u);          // NT=4: 1024 B [8][32]
        auto *s0_2_s  = reinterpret_cast<float    (*)[16]>(sh.b_meta.fp32.s0);        // NT=2:  512 B [8][16]
        auto *s1_2_s  = reinterpret_cast<float    (*)[16]>(sh.b_meta.fp32.s1);        // NT=2:  512 B [8][16]
        auto *em_2_s  = reinterpret_cast<uint32_t (*)[16]>(sh.smem_emin_b);           // NT=2:  512 B [8][16]

        struct RegBPay
        {
            uint64_t raw[(kPipeB && !kUseSmemPipe) ? NT : 1];
            uint32_t ex;
        };

        auto load_pay_elem = [&]<int kPB>(const uint8_t *pay_base, int blk, int col, int blk_end, uint64_t &out_raw, uint32_t &out_ex_byte) {
            const int l_N = sh.args.w_n;
            if (blk < blk_end && col < l_N)
            {
                const std::size_t elem = static_cast<std::size_t>(blk) * l_N + col;
                if constexpr (kPB == 8)
                {
                    out_raw = __ldg(reinterpret_cast<const uint64_t *>(pay_base) + elem);
                }
                else if constexpr (kPB == 6)
                {
                    const auto *p16 = reinterpret_cast<const uint16_t *>(pay_base + elem * 6u);
                    const uint64_t u0 = __ldg(p16 + 0);
                    const uint64_t u1 = __ldg(p16 + 1);
                    const uint64_t u2 = __ldg(p16 + 2);
                    out_raw = u0 | (u1 << 16) | (u2 << 32);
                }
                else // kPB == 9 (CB 13, 14)
                {
                    const uint8_t *p = pay_base + elem * 9u;
                    const uint32_t rlo = static_cast<uint32_t>(__ldg(p + 0)) |
                                         (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
                                         (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
                                         (static_cast<uint32_t>(__ldg(p + 3)) << 24);
                    out_ex_byte = static_cast<uint32_t>(__ldg(p + 4));
                    const uint32_t rhi = static_cast<uint32_t>(__ldg(p + 5)) |
                                         (static_cast<uint32_t>(__ldg(p + 6)) << 8) |
                                         (static_cast<uint32_t>(__ldg(p + 7)) << 16) |
                                         (static_cast<uint32_t>(__ldg(p + 8)) << 24);
                    out_raw = static_cast<uint64_t>(rlo) | (static_cast<uint64_t>(rhi) << 32);
                }
            }
            else
            {
                out_raw = 0u;
                out_ex_byte = 0u;
            }
        };

        auto load_A = [&](int stg, int row_base, int blk0, int blk_end) {
            if (tid < 128)
            {
                const int l_M = sh.args.M;
                const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
                const int b_off = tid >> 5;
                const int rem = tid & 31;
                const int r = rem >> 1;
                const int half = rem & 1;
                const int g_row = row_base + r;
                const int blk = blk0 + b_off;
                const bool vr = (g_row < l_M) && (blk < blk_end);
                const int8_t *A_codes = sh.args.A_codes;
                const float *A_scales = sh.args.A_scales;
                const int8_t *src_a = vr
                    ? (A_codes + (static_cast<std::size_t>(g_row) * l_blocks + blk) * 32u + half * 16)
                    : A_codes;
                if constexpr (kNeedsSums)
                {
                    const int16_t *A_sub_sums = sh.args.A_sub_sums;
                    cp_async_cg_16_zfill_128(&s_a[stg][b_off][r][half * 4], src_a, vr ? 16 : 0);
                    if (half == 0)
                    {
                        s_sa[stg][b_off][r] = vr ? A_scales[static_cast<std::size_t>(g_row) * l_blocks + blk] : 0.0f;
                        const std::size_t sbase = (static_cast<std::size_t>(g_row) * l_blocks + blk) * 4u;
                        s_suma[stg][b_off][0][r] = (vr && A_sub_sums) ? A_sub_sums[sbase + 0u] : int16_t{0};
                        s_suma[stg][b_off][1][r] = (vr && A_sub_sums) ? A_sub_sums[sbase + 1u] : int16_t{0};
                        s_suma[stg][b_off][2][r] = (vr && A_sub_sums) ? A_sub_sums[sbase + 2u] : int16_t{0};
                        s_suma[stg][b_off][3][r] = (vr && A_sub_sums) ? A_sub_sums[sbase + 3u] : int16_t{0};
                    }
                }
                else
                {
                    cp_async_cg_16_zfill_128(&s_a[stg][b_off][r][half * 4], src_a, vr ? 16 : 0);
                    if (half == 0)
                        s_sa[stg][b_off][r] = vr ? A_scales[static_cast<std::size_t>(g_row) * l_blocks + blk] : 0.0f;
                }
            }
            cp_async_commit();
        };

        // Pure 4-Kblock coalesced payload loader for NT <= 2 (supports mixed Gate!=Up codebooks!).
        auto load_B_pay = [&](int blk0, int blk_end, int col_base, RegBPay &st) {
            if constexpr (kPipeB && !kUse1kPay)
            {
                const int blk = blk0 + (lane >> 3);
                const int c_ld = lane & 7;
                uint32_t ex_pack = 0u;
                auto load_one_t = [&]<int T>() {
                    constexpr uint8_t kCB = (kIsFusedGU && T == 1) ? CodebookId2 : CodebookId;
                    constexpr int kPB = CodebookTraits<kCB>::payload_bytes;
                    constexpr bool kExT = (kCB == 13 || kCB == 14);
                    const int col_off_t = kIsFusedGU ? (warp * 8) : ((warp * NT + T) * 8);
                    const int col = col_base + col_off_t + c_ld;
                    const uint8_t *pay_base = (kIsFusedGU && T == 1) ? sh.args.w2_payload : sh.args.w_payload;
                    uint64_t raw_v = 0u;
                    uint32_t ex_b = 0u;
                    load_pay_elem.template operator()<kPB>(pay_base, blk, col, blk_end, raw_v, ex_b);
                    if constexpr (kUseSmemPipe)
                        pay2_s[warp][T][lane] = raw_v;
                    else
                        st.raw[T] = raw_v;
                    if constexpr (kExT) ex_pack |= (ex_b << (T * 8));
                };
                load_one_t.template operator()<0>();
                if constexpr (NT >= 2) load_one_t.template operator()<1>();
                if constexpr (kHasEx)
                {
                    if constexpr (kUseSmemPipe) ex_s[warp][lane] = ex_pack;
                    else                        st.ex = ex_pack;
                }
            }
        };

        // Single-copy 32-lane warp-parallel metadata loader (supports mixed Gate!=Up codebooks!).
        auto load_meta_1k = [&](int blk, int col_base, float &my_s0, float &my_s1, uint32_t &my_emin) {
            const int l_N = sh.args.w_n;
            const int m_t = lane >> 3;
            const int m_c = lane & 7;
            const bool active_t = (m_t < NT);
            const int col_off_t = kIsFusedGU ? (warp * 8) : ((warp * NT + m_t) * 8);
            const int col = col_base + col_off_t + m_c;
            float v_s0 = 0.0f;
            float v_s1 = 0.0f;
            uint32_t v_em = 0u;
            if (active_t && col < l_N)
            {
                auto unpack_meta = [&]<uint8_t kCB>(const DeviceNativeQuantisedMatrixDesc &wd) {
                    using Tr = CodebookTraits<kCB>;
                    const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(wd);
                    const auto meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<kCB>(
                        mp, ::llaminar2::native_quantised_scale::blockMajorAddress(mp, blk, col, l_N));
                    if constexpr (Tr::is_dual_scale)
                    {
                        const auto sc = native_quantised_dual_scales_rn<kCB>(meta.primary, meta.secondary);
                        v_s0 = sc.low;
                        v_s1 = sc.high;
                    }
                    else
                    {
                        v_s0 = native_quantised_single_scale_rn<kCB>(meta.primary, meta.secondary);
                        if constexpr (Tr::is_asymmetric)
                            v_s1 = fp16_bits_to_float(meta.secondary);
                    }
                    if constexpr (Tr::is_dual_scale_asym)
                        v_em = meta.emin;
                };
                if constexpr (kIsFusedGU && CodebookId != CodebookId2)
                {
                    if (m_t == 1) unpack_meta.template operator()<CodebookId2>(sh.args.loadWeight2());
                    else          unpack_meta.template operator()<CodebookId>(sh.args.loadWeight());
                }
                else
                {
                    const DeviceNativeQuantisedMatrixDesc wd = (kIsFusedGU && m_t == 1) ? sh.args.loadWeight2() : sh.args.loadWeight();
                    unpack_meta.template operator()<CodebookId>(wd);
                }
            }
            if constexpr (kUseSmemPipe)
            {
                if constexpr (kUse1kPay)
                {
                    s0_4_s[warp][lane] = v_s0;
                    if constexpr (kHasS1)   s1_4_s[warp][lane] = v_s1;
                    if constexpr (kHasEmin) em_4_s[warp][lane] = v_em;
                }
                else if (lane < 16)
                {
                    s0_2_s[warp][lane] = v_s0;
                    if constexpr (kHasS1)   s1_2_s[warp][lane] = v_s1;
                    if constexpr (kHasEmin) em_2_s[warp][lane] = v_em;
                }
            }
            else
            {
                my_s0 = v_s0;
                my_s1 = v_s1;
                my_emin = v_em;
            }
        };

        if (localTid() == 0)
        {
            const int tm_all = (sh.args.M + 15) / 16;
            const int tn_all = (sh.args.w_n + kTileCols - 1) / kTileCols;
            const int sk_v = kIsSplitK ? max(1, sh.args.split_k) : 1;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(tm_all * tn_all * sk_v, sh.args.tile_end);
            sh.loop_state[7] = sk_v;
        }
        __syncthreads();

#pragma unroll 1
        for (;;)
        {
            const int tile = static_cast<const volatile int *>(sh.loop_state)[0];
            if (tile >= sh.loop_state[1])
                break;
            if (localTid() == 0)
            {
                const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
                const int l_tiles_n = (sh.args.w_n + kTileCols - 1) / kTileCols;
                const int l_tiles_mn = ((sh.args.M + 15) / 16) * l_tiles_n;
                const int l_sk = sh.loop_state[7];
                const int ks = kIsSplitK ? (tile / l_tiles_mn) : 0;
                const int rem_tile = kIsSplitK ? (tile - ks * l_tiles_mn) : tile;
                const int tm = rem_tile / l_tiles_n;
                const int tn = rem_tile - tm * l_tiles_n;
                sh.loop_state[2] = tm * 16;                                             // row_base
                sh.loop_state[3] = tn * kTileCols;                                      // col_base
                sh.loop_state[4] = kIsSplitK ? ((ks * l_blocks) / l_sk) : 0;            // blk_begin
                sh.loop_state[5] = kIsSplitK ? (((ks + 1) * l_blocks) / l_sk) : l_blocks; // blk_end
                sh.loop_state[6] = ks;
            }
            __syncthreads();
            if (sh.loop_state[4] >= sh.loop_state[5])
            {
                if (localTid() == 0) sh.loop_state[0] = sh.loop_state[0] + sh.args.tile_stride;
                __syncthreads();
                continue;
            }

            float acc[NT][4] = {};
            load_A(0, sh.loop_state[2], sh.loop_state[4], sh.loop_state[5]);

            int iter = 0;
#pragma unroll 1
            for (int blk0 = sh.loop_state[4]; blk0 < sh.loop_state[5]; blk0 += 4, ++iter)
            {
                const int cur = iter & 1;
                const int nxt = cur ^ 1;
                const int blk_end = sh.loop_state[5];
                const int col_base = sh.loop_state[3];
                const bool has_nxt = (blk0 + 4 < blk_end);
                if (has_nxt) load_A(nxt, sh.loop_state[2], blk0 + 4, blk_end);

                // Issue coalesced 4-Kblock payload LDGs while cp.async & barrier complete (NT <= 2).
                RegBPay b_cur;
                if constexpr (kPipeB && !kUse1kPay)
                {
                    load_B_pay(blk0, blk_end, col_base, b_cur);
                }

                if (has_nxt) cp_async_wait<1>();
                else         cp_async_wait<0>();
                __syncthreads();

#pragma unroll 1
                for (int k = 0; k < 4; ++k)
                {
                    const int blk = blk0 + k;
                    if (blk >= blk_end)
                        break;

                    // 32-lane coalesced 256B payload load into SMEM for NT=4 (0 live payload regs across MMA!).
                    if constexpr (kUse1kPay)
                    {
                        uint64_t raw_v = 0u;
                        uint32_t ex_v = 0u;
                        load_pay_elem.template operator()<kPayloadBytes>(sh.args.w_payload, blk, col_base + warp * 32 + lane, blk_end, raw_v, ex_v);
                        pay4_s[warp][lane] = raw_v;
                        if constexpr (kHasEx) ex_s[warp][lane] = ex_v;
                    }

                    // Load pre-unpacked FP32 scales ONCE for all NT*8 cols in 32-lane lockstep.
                    float my_s0 = 0.0f, my_s1 = 0.0f;
                    uint32_t my_emin = 0u;
                    load_meta_1k(blk, col_base, my_s0, my_s1, my_emin);
                    if constexpr (kUseSmemPipe)
                        ptxWarpSync();

                    uint32_t a_frag[4];
                    load_ldmatrix_a_m16n8k32(a_frag, &s_a[cur][k][0][0], kStrideWords, lane);
                    const float sa0 = s_sa[cur][k][r0];
                    const float sa1 = s_sa[cur][k][r1];
                    constexpr bool kHoistSums = !((NT == 4 || kIsFusedGU) && (Traits::is_iq1_m || Traits::is_dual_scale_asym));
                    int32_t r0_s0 = 0, r0_s1 = 0, r0_s2 = 0, r0_s3 = 0, r0_lo = 0, r0_hi = 0, r0_all = 0;
                    int32_t r1_s0 = 0, r1_s1 = 0, r1_s2 = 0, r1_s3 = 0, r1_lo = 0, r1_hi = 0, r1_all = 0;
                    if constexpr (kHoistSums)
                    {
                        if constexpr (Traits::is_iq1_m)
                        {
                            r0_s0 = s_suma[cur][k][0][r0]; r0_s1 = s_suma[cur][k][1][r0];
                            r0_s2 = s_suma[cur][k][2][r0]; r0_s3 = s_suma[cur][k][3][r0];
                            r1_s0 = s_suma[cur][k][0][r1]; r1_s1 = s_suma[cur][k][1][r1];
                            r1_s2 = s_suma[cur][k][2][r1]; r1_s3 = s_suma[cur][k][3][r1];
                        }
                        else if constexpr (Traits::is_dual_scale_asym)
                        {
                            r0_lo = s_suma[cur][k][0][r0] + s_suma[cur][k][1][r0];
                            r0_hi = s_suma[cur][k][2][r0] + s_suma[cur][k][3][r0];
                            r1_lo = s_suma[cur][k][0][r1] + s_suma[cur][k][1][r1];
                            r1_hi = s_suma[cur][k][2][r1] + s_suma[cur][k][3][r1];
                        }
                        else if constexpr (Traits::is_asymmetric)
                        {
                            r0_all = (s_suma[cur][k][0][r0] + s_suma[cur][k][1][r0]) +
                                     (s_suma[cur][k][2][r0] + s_suma[cur][k][3][r0]);
                            r1_all = (s_suma[cur][k][0][r1] + s_suma[cur][k][1][r1]) +
                                     (s_suma[cur][k][2][r1] + s_suma[cur][k][3][r1]);
                        }
                    }

                    auto run_strip = [&]<int T>() {
                        constexpr uint8_t kCB = (kIsFusedGU && T == 1) ? CodebookId2 : CodebookId;
                        using TraitsT = CodebookTraits<kCB>;
                        constexpr bool kDualT = TraitsT::is_dual_scale;
                        constexpr bool kHasS1T = TraitsT::is_dual_scale || TraitsT::is_asymmetric;
                        constexpr bool kHasEminT = TraitsT::is_dual_scale_asym;
                        [[maybe_unused]] constexpr bool kHasExT = (kCB == 13 || kCB == 14);
                        uint32_t b_frag[2];
                        if constexpr (kPipeB)
                        {
                            const int src_c = kUse1kPay ? (T * 8 + local_col) : (k * 8 + local_col);
                            uint32_t rlo, rhi;
                            if constexpr (kUseSmemPipe)
                            {
                                const uint64_t raw_v = kUse1kPay ? pay4_s[warp][src_c] : pay2_s[warp][T][src_c];
                                rlo = static_cast<uint32_t>(raw_v);
                                rhi = static_cast<uint32_t>(raw_v >> 32);
                            }
                            else
                            {
                                rlo = ptxShflIdx32(static_cast<uint32_t>(b_cur.raw[T]), src_c);
                                rhi = ptxShflIdx32(static_cast<uint32_t>(b_cur.raw[T] >> 32), src_c);
                            }
                            if constexpr (kCB == ::llaminar2::kNativeQuantisedQ2_0Codebook)
                            {
                                auto exp_q2 = [](uint32_t b) __attribute__((always_inline)) -> uint32_t {
                                    const uint32_t pairs = (b | (b << 4)) & 0x0f0fu;
                                    const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                                    return __byte_perm(0x020100ffu, 0u, sel);
                                };
                                b_frag[0] = exp_q2((rlo >> (group * 8)) & 0xffu);
                                b_frag[1] = exp_q2((rhi >> (group * 8)) & 0xffu);
                            }
                            else if constexpr (kCB == 10)
                            {
                                b_frag[0] = (rlo >> (group * 2)) & 0x03030303u;
                                b_frag[1] = (rhi >> (group * 2)) & 0x03030303u;
                            }
                            else if constexpr (kCB == 13 || kCB == 14 || kCB == 15)
                            {
                                const int base_l = lane & ~3;
                                const int s_lo = base_l | (group >> 1);
                                const int s_hi = base_l | (2 + (group >> 1));
                                int index = static_cast<int>((rlo >> (group * 8)) & 0xffu);
                                if constexpr (kHasExT)
                                {
                                    uint32_t ex_b;
                                    if constexpr (kUseSmemPipe)
                                        ex_b = kUse1kPay ? ex_s[warp][src_c] : ((ex_s[warp][src_c] >> (T * 8)) & 0xffu);
                                    else
                                        ex_b = (ptxShflIdx32(b_cur.ex, src_c) >> (T * 8)) & 0xffu;
                                    if constexpr (kCB == 13)
                                        index |= static_cast<int>((ex_b >> (2 * group)) & 0x3u) << 8;
                                    else
                                        index |= static_cast<int>((ex_b >> group) & 0x1u) << 8;
                                }
                                uint32_t signs = (rhi >> (group * 8)) & 0xffu;
                                if constexpr (kCB == 14 || kCB == 15)
                                {
                                    const uint32_t lo7 = signs & 0x7Fu;
                                    uint32_t par = lo7 ^ (lo7 >> 4);
                                    par ^= (par >> 2);
                                    par ^= (par >> 1);
                                    signs = lo7 | ((par & 1u) << 7);
                                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 900
                                constexpr uint32_t kPos = 0x002b1908u;
                                constexpr uint32_t kNeg = 0x00d5e7f8u;
                                uint32_t mag = 0u;
                                if constexpr (kCB == 13)      mag = __ldg(prefill_iq2_s_selectors.words + index);
                                else if constexpr (kCB == 14) mag = __ldg(prefill_iq2_xs_selectors.words + index);
                                else                          mag = __ldg(prefill_iq2_xxs_selectors.words + index);
                                const uint32_t sel = mag | prefill_iq2_sign_selectors(signs);
                                const uint32_t w0 = __byte_perm(kPos, kNeg, sel);
                                const uint32_t w1 = __byte_perm(kPos, kNeg, sel >> 16);
#else
                                const uint64_t grid = iq2_grid_lookup<kCB>(index);
                                const uint32_t w0 = iq_apply_signs_4(static_cast<uint32_t>(grid), signs & 0x0Fu);
                                const uint32_t w1 = iq_apply_signs_4(static_cast<uint32_t>(grid >> 32), signs >> 4);
#endif
                                const uint32_t l0 = ptxShflIdx32(w0, s_lo);
                                const uint32_t l1 = ptxShflIdx32(w1, s_lo);
                                const uint32_t h0 = ptxShflIdx32(w0, s_hi);
                                const uint32_t h1 = ptxShflIdx32(w1, s_hi);
                                b_frag[0] = (group & 1) ? l1 : l0;
                                b_frag[1] = (group & 1) ? h1 : h0;
                            }
                            else // kCB == 16 || kCB == 17
                            {
                                const int base_l = lane & ~3;
                                const int s_lo = base_l | (group >> 1);
                                const int s_hi = base_l | (2 + (group >> 1));
                                constexpr int kShiftStep = (kCB == 16) ? 3 : 4;
                                const int idx = static_cast<int>((rlo >> (group * 8)) & 0xffu) |
                                                (static_cast<int>((rhi >> (kShiftStep * group)) & 0x7u) << 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 900
                                const uint32_t tern = __ldg(compact_prefill_iq1_grid.words + idx);
                                const auto exp_iq1 = [](uint32_t byte) __attribute__((always_inline)) -> uint32_t {
                                    const uint32_t b = byte & 0xffu;
                                    const uint32_t pairs = (b | (b << 4)) & 0x0f0fu;
                                    const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                                    return __byte_perm(0xff000100u, 0u, sel);
                                };
                                const uint32_t w0 = exp_iq1(tern);
                                const uint32_t w1 = exp_iq1(tern >> 8);
#else
                                const uint64_t g8 = iq1_grid_lookup(idx);
                                const uint32_t w0 = static_cast<uint32_t>(g8);
                                const uint32_t w1 = static_cast<uint32_t>(g8 >> 32);
#endif
                                const uint32_t l0 = ptxShflIdx32(w0, s_lo);
                                const uint32_t l1 = ptxShflIdx32(w1, s_lo);
                                const uint32_t h0 = ptxShflIdx32(w0, s_hi);
                                const uint32_t h1 = ptxShflIdx32(w1, s_hi);
                                b_frag[0] = (group & 1) ? l1 : l0;
                                b_frag[1] = (group & 1) ? h1 : h0;
                            }
                        }
                        else
                        {
                            const int col_off_t = kIsFusedGU ? (warp * 8) : ((warp * NT + T) * 8);
                            const int g_col = col_base + col_off_t + local_col;
                            const DeviceNativeQuantisedMatrixDesc wd = (kIsFusedGU && T == 1) ? sh.args.loadWeight2() : sh.args.loadWeight();
                            decodeRegBDirectClassD<kCB>(wd, blk, g_col, g_col < wd.n, lane, group, b_frag);
                        }

                        int32_t dot_lo[4] = {0, 0, 0, 0};
                        int32_t dot_hi[4] = {0, 0, 0, 0};
                        if constexpr (kDualT)
                        {
                            const uint32_t b_lo[2] = {b_frag[0], 0u};
                            const uint32_t b_hi[2] = {0u, b_frag[1]};
                            mma_m16n8k32_s8(dot_lo, a_frag, b_lo);
                            mma_m16n8k32_s8(dot_hi, a_frag, b_hi);
                        }
                        else
                        {
                            mma_m16n8k32_s8(dot_lo, a_frag, b_frag);
                        }

                        const int sc_lane0 = T * 8 + c_in_warp0;
                        const int sc_lane1 = T * 8 + c_in_warp1;
                        float ws0_0, ws0_1;
                        if constexpr (kUseSmemPipe)
                        {
                            ws0_0 = kUse1kPay ? s0_4_s[warp][sc_lane0] : s0_2_s[warp][sc_lane0];
                            ws0_1 = kUse1kPay ? s0_4_s[warp][sc_lane1] : s0_2_s[warp][sc_lane1];
                        }
                        else
                        {
                            ws0_0 = ptxShflIdxF32(my_s0, sc_lane0);
                            ws0_1 = ptxShflIdxF32(my_s0, sc_lane1);
                        }
                        if constexpr (kCB == 19)
                        {
                            acc[T][0] = __fadd_rn(acc[T][0], device_native_quantised_contract::singleScaleBlock(dot_lo[0], ws0_0, sa0));
                            acc[T][1] = __fadd_rn(acc[T][1], device_native_quantised_contract::singleScaleBlock(dot_lo[1], ws0_1, sa0));
                            acc[T][2] = __fadd_rn(acc[T][2], device_native_quantised_contract::singleScaleBlock(dot_lo[2], ws0_0, sa1));
                            acc[T][3] = __fadd_rn(acc[T][3], device_native_quantised_contract::singleScaleBlock(dot_lo[3], ws0_1, sa1));
                        }
                        else
                        {
                            float ws1_0 = 0.0f, ws1_1 = 0.0f;
                            uint32_t em0 = 0u, em1 = 0u;
                            uint16_t qh0 = 0u, qh1 = 0u;
                            if constexpr (kUseSmemPipe)
                            {
                                if constexpr (kHasS1T)
                                {
                                    ws1_0 = kUse1kPay ? s1_4_s[warp][sc_lane0] : s1_2_s[warp][sc_lane0];
                                    ws1_1 = kUse1kPay ? s1_4_s[warp][sc_lane1] : s1_2_s[warp][sc_lane1];
                                }
                                if constexpr (kHasEminT)
                                {
                                    em0 = kUse1kPay ? em_4_s[warp][sc_lane0] : em_2_s[warp][sc_lane0];
                                    em1 = kUse1kPay ? em_4_s[warp][sc_lane1] : em_2_s[warp][sc_lane1];
                                }
                                if constexpr (kCB == 17)
                                {
                                    const int qh_lane0 = kUse1kPay ? sc_lane0 : (k * 8 + c_in_warp0);
                                    const int qh_lane1 = kUse1kPay ? sc_lane1 : (k * 8 + c_in_warp1);
                                    qh0 = static_cast<uint16_t>((kUse1kPay ? pay4_s[warp][qh_lane0] : pay2_s[warp][T][qh_lane0]) >> 32);
                                    qh1 = static_cast<uint16_t>((kUse1kPay ? pay4_s[warp][qh_lane1] : pay2_s[warp][T][qh_lane1]) >> 32);
                                }
                            }
                            else
                            {
                                ws1_0 = kHasS1T ? ptxShflIdxF32(my_s1, sc_lane0) : 0.0f;
                                ws1_1 = kHasS1T ? ptxShflIdxF32(my_s1, sc_lane1) : 0.0f;
                                em0 = kHasEminT ? ptxShflIdx32(my_emin, sc_lane0) : 0u;
                                em1 = kHasEminT ? ptxShflIdx32(my_emin, sc_lane1) : 0u;
                                if constexpr (kCB == 17)
                                {
                                    const int qh_lane0 = k * 8 + c_in_warp0;
                                    const int qh_lane1 = k * 8 + c_in_warp1;
                                    const uint32_t qh_src = static_cast<uint32_t>(b_cur.raw[T] >> 32);
                                    qh0 = static_cast<uint16_t>(ptxShflIdx32(qh_src, qh_lane0));
                                    qh1 = static_cast<uint16_t>(ptxShflIdx32(qh_src, qh_lane1));
                                }
                            }
                            const int32_t lr0_s0 = kHoistSums ? r0_s0 : static_cast<int32_t>(s_suma[cur][k][0][r0]);
                            const int32_t lr0_s1 = kHoistSums ? r0_s1 : static_cast<int32_t>(s_suma[cur][k][1][r0]);
                            const int32_t lr0_s2 = kHoistSums ? r0_s2 : static_cast<int32_t>(s_suma[cur][k][2][r0]);
                            const int32_t lr0_s3 = kHoistSums ? r0_s3 : static_cast<int32_t>(s_suma[cur][k][3][r0]);
                            const int32_t lr1_s0 = kHoistSums ? r1_s0 : static_cast<int32_t>(s_suma[cur][k][0][r1]);
                            const int32_t lr1_s1 = kHoistSums ? r1_s1 : static_cast<int32_t>(s_suma[cur][k][1][r1]);
                            const int32_t lr1_s2 = kHoistSums ? r1_s2 : static_cast<int32_t>(s_suma[cur][k][2][r1]);
                            const int32_t lr1_s3 = kHoistSums ? r1_s3 : static_cast<int32_t>(s_suma[cur][k][3][r1]);
                            const int32_t lr0_lo = kHoistSums ? r0_lo : (lr0_s0 + lr0_s1);
                            const int32_t lr0_hi = kHoistSums ? r0_hi : (lr0_s2 + lr0_s3);
                            const int32_t lr1_lo = kHoistSums ? r1_lo : (lr1_s0 + lr1_s1);
                            const int32_t lr1_hi = kHoistSums ? r1_hi : (lr1_s2 + lr1_s3);
                            acc[T][0] = __fadd_rn(acc[T][0], evalPrefillContribFromFP32Scales<kCB>(
                                dot_lo[0], dot_hi[0], sa0, ws0_0, ws1_0, em0, r0_all, lr0_lo, lr0_hi, qh0, lr0_s0, lr0_s1, lr0_s2, lr0_s3));
                            acc[T][1] = __fadd_rn(acc[T][1], evalPrefillContribFromFP32Scales<kCB>(
                                dot_lo[1], dot_hi[1], sa0, ws0_1, ws1_1, em1, r0_all, lr0_lo, lr0_hi, qh1, lr0_s0, lr0_s1, lr0_s2, lr0_s3));
                            acc[T][2] = __fadd_rn(acc[T][2], evalPrefillContribFromFP32Scales<kCB>(
                                dot_lo[2], dot_hi[2], sa1, ws0_0, ws1_0, em0, r1_all, lr1_lo, lr1_hi, qh0, lr1_s0, lr1_s1, lr1_s2, lr1_s3));
                            acc[T][3] = __fadd_rn(acc[T][3], evalPrefillContribFromFP32Scales<kCB>(
                                dot_lo[3], dot_hi[3], sa1, ws0_1, ws1_1, em1, r1_all, lr1_lo, lr1_hi, qh1, lr1_s0, lr1_s1, lr1_s2, lr1_s3));
                        }
                        // Zero-cost scheduling fence: prevents ptxas from overlapping decode/MMA temps across T=0..NT-1.
                        asm volatile("" : "+f"(acc[T][0]), "+f"(acc[T][1]), "+f"(acc[T][2]), "+f"(acc[T][3]));
                    };
                    run_strip.template operator()<0>();
                    if constexpr (NT >= 2) run_strip.template operator()<1>();
                    if constexpr (NT >= 3) run_strip.template operator()<2>();
                    if constexpr (NT >= 4) run_strip.template operator()<3>();
                    if constexpr (kUseSmemPipe)
                        ptxWarpSync(); // Prevent intra-warp WAR before next k overwrites pay4_s/s0/s1/em.
                }

                if (has_nxt)
                    __syncthreads();
            }

            // Epilogue
            const int ep_M = sh.args.M;
            const int ep_N = sh.args.w_n;
            const int row_base = sh.loop_state[2];
            const int col_base = sh.loop_state[3];
            const int ks = sh.loop_state[6];
            if constexpr (EpKind == PrefillEpilogueKind::FusedGateUpSwiGLUQ8)
            {
                if constexpr (kUseSmemPipe)
                    __syncthreads(); // Ensure all warps finish reading pay2_s/ex_s in sh.smem_b before epilogue reuse.
                auto *y_smem = reinterpret_cast<float (*)[64]>(sh.smem_b);
#pragma unroll
                for (int e = 0; e < 4; ++e)
                {
                    const int lr = (e < 2) ? r0 : r1;
                    const int lc = warp * 8 + ((e & 1) ? c_in_warp1 : c_in_warp0);
                    const float gv = acc[0][e];
                    const float uv = acc[1][e];
                    y_smem[lr][lc] = (gv / (1.0f + expf(-gv))) * uv;
                }
                __syncthreads();
                const int m_tile = min(16, ep_M - row_base);
                const int n_blks = min(2, (ep_N - col_base) / 32);
                const int blocks_per_row = ep_N / 32;
                const int total_b = m_tile * n_blks;
                for (int idx = warp; idx < total_b; idx += 8)
                {
                    const int lr = idx / n_blks;
                    const int lb = idx - lr * n_blks;
                    const float val = y_smem[lr][lb * 32 + lane];
                    const std::size_t q_blk = static_cast<std::size_t>(row_base + lr) * blocks_per_row + (col_base / 32) + lb;
                    quantizeWarp32BlockQ8(
                        val,
                        sh.args.ep_q8_codes + q_blk * 32u,
                        sh.args.ep_ptr0 + q_blk,
                        sh.args.ep_q8_sums ? (sh.args.ep_q8_sums + q_blk * 4u) : nullptr,
                        static_cast<unsigned>(lane));
                }
                __syncthreads();
            }
            else if constexpr (EpKind == PrefillEpilogueKind::SplitKStore)
            {
                const int ep_sk = sh.loop_state[7];
                float *dst = (ep_sk > 1)
                    ? (sh.args.ep_ptr1 + static_cast<std::size_t>(ks) * ep_M * ep_N)
                    : sh.args.ep_ptr0;
#pragma unroll
                for (int e = 0; e < 4; ++e)
                {
                    const int g_row = row_base + ((e < 2) ? r0 : r1);
                    const int g_col = col_base + warp * 8 + ((e & 1) ? c_in_warp1 : c_in_warp0);
                    if (g_row < ep_M && g_col < ep_N)
                        dst[static_cast<std::size_t>(g_row) * ep_N + g_col] = acc[0][e];
                }
                __syncthreads();
            }
            else
            {
#pragma unroll
                for (int t = 0; t < NT; ++t)
                {
                    const int col_off_t = (warp * NT + t) * 8;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        const int g_row = row_base + ((e < 2) ? r0 : r1);
                        const int g_col = col_base + col_off_t + ((e & 1) ? c_in_warp1 : c_in_warp0);
                        if (g_row < ep_M && g_col < ep_N)
                            storePrefillImmaElem<EpKind>(sh.args, g_row, g_col, acc[t][e]);
                    }
                }
                __syncthreads();
            }
            if (localTid() == 0)
                sh.loop_state[0] = sh.loop_state[0] + sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }

    // Routed MoE IQ2/Q2_0 prefill kernels live in CUDARetainedPrefillMoeKernels.cuh (TU modularity).

    /**
     * @brief Adaptive `BN = 32` (`BM = 32` for `M > 256`, `BM = 16` for `M <= 256`) `BK = 64` Q8_0 Fused Gate+Up+SwiGLU-Q8 IMMA.
     *
     * 2-stage `BK = 64` (2x K32) XOR-swizzled `cp.async.cg` fits in the exact same `13,312 B <= 15,872 B` pre-args SMEM,
     * halving `__syncthreads()` barriers (`80 -> 40`), issuing back-to-back `mma(nf=0) + mma(nf=1)` with `half2` scale loads,
     * and packing 4B Q8 stores (`58.4 -> 31.7 us` @ M=512 [`1.84x`!], `37.9 -> 24.6 us` @ M=83 [`1.54x`!], `0-ULP` & `0B` spills!).
     */
    template <bool kBreakTid = false>
    static __device__ __forceinline__ void persistentSharedGateUpSwiGLUQ8BM32(PrefillImmaShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda::prefill;
        auto get_tid = []() __attribute__((always_inline)) -> int {
            if constexpr (kBreakTid) { int t; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t)); return t; }
            else { return localTid(); }
        };
        if (sh.args.M <= 0 || sh.args.w_n <= 0 || sh.args.w_blocks_per_row == 0u)
            return;

        // 2-stage BK=64 (2x BK=32) XOR-swizzled SMEM layout (13,312 B <= 15,872 B pre-args PrefillImmaShared):
        //   s_a[2][2][32][8]  (int32_t)  = 4,096 B (offset      0)
        //   s_bg[2][2][32][8] (int32_t)  = 4,096 B (offset  4,096)
        //   s_bu[2][2][32][8] (int32_t)  = 4,096 B (offset  8,192)
        //   s_sa[2][2][32]    (float)    =   512 B (offset 12,288)
        //   s_sg[2][2][32]    (uint16_t) =   256 B (offset 12,800)
        //   s_su[2][2][32]    (uint16_t) =   256 B (offset 13,056 -> end 13,312 B <= 15,872 B!)
        auto raw_s = [&]() -> uint8_t * { return reinterpret_cast<uint8_t *>(sh.smem_a); };
        auto get_s_a  = [&]() -> int32_t  (*)[2][32][8] { return reinterpret_cast<int32_t  (*)[2][32][8]>(raw_s()); };
        auto get_s_bg = [&]() -> int32_t  (*)[2][32][8] { return reinterpret_cast<int32_t  (*)[2][32][8]>(raw_s() + 4096u); };
        auto get_s_bu = [&]() -> int32_t  (*)[2][32][8] { return reinterpret_cast<int32_t  (*)[2][32][8]>(raw_s() + 8192u); };
        auto get_s_sa = [&]() -> float    (*)[2][32]    { return reinterpret_cast<float    (*)[2][32]>(raw_s() + 12288u); };
        auto get_s_sg = [&]() -> uint16_t (*)[2][32]    { return reinterpret_cast<uint16_t (*)[2][32]>(raw_s() + 12800u); };
        auto get_s_su = [&]() -> uint16_t (*)[2][32]    { return reinterpret_cast<uint16_t (*)[2][32]>(raw_s() + 13056u); };
        auto get_s_gt = [&]() -> float    (*)[32]       { return reinterpret_cast<float    (*)[32]>(raw_s()); }; // 4,096 B

        if (localTid() == 0)
        {
            const int bm = (sh.args.M > 256) ? 32 : 16; // M=512 -> 160 exact CTAs, M=256 -> 160 exact CTAs!
            const int tn_c = (sh.args.w_n + 31) >> 5;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = ((sh.args.M + bm - 1) / bm) * tn_c;
            sh.loop_state[2] = tn_c;
            sh.loop_state[6] = bm;
        }
        __syncthreads();

        auto issue_2k = [&](int stg, int blk0) {
            const int l_tid = get_tid();
            const PrefillImmaArgs &a = sh.args;
            const int l_M = a.M, l_N = a.w_n, l_blocks = static_cast<int>(a.w_blocks_per_row);
            const int rb = sh.loop_state[3], cb = sh.loop_state[4], bm_v = sh.loop_state[6];
            if (l_tid < 128)
            {
                const int kk = l_tid >> 6, rem = l_tid & 63, ar = rem >> 1, ah = rem & 1;
                const int gr = rb + ar, blk = blk0 + kk;
                const bool vr = (ar < bm_v) && (gr < l_M) && (blk < l_blocks);
                cp_async_cg_16_zfill_128(
                    &get_s_a()[stg][kk][ar][((ar & 1) ^ ah) * 4],
                    vr ? (a.A_codes + (static_cast<std::size_t>(gr) * l_blocks + blk) * 32u + ah * 16) : a.A_codes,
                    vr ? 16 : 0);
                if (ah == 0)
                    cp_async_ca_4_zfill(&get_s_sa()[stg][kk][ar],
                        vr ? (a.A_scales + static_cast<std::size_t>(gr) * l_blocks + blk) : a.A_scales, vr ? 4 : 0);
            }
            else
            {
                const int q = l_tid - 128;
                const int kk = q >> 6, rem = q & 63, bc = rem >> 1, bh = rem & 1;
                const int gc = cb + bc, blk = blk0 + kk;
                const bool vc = (gc < l_N) && (blk < l_blocks);
                cp_async_cg_16_zfill_128(
                    &get_s_bg()[stg][kk][bc][((bc & 1) ^ bh) * 4],
                    vc ? (a.w_payload + (static_cast<std::size_t>(blk) * l_N + gc) * 32u + bh * 16) : a.w_payload,
                    vc ? 16 : 0);
                cp_async_cg_16_zfill_128(
                    &get_s_bu()[stg][kk][bc][((bc & 1) ^ bh) * 4],
                    vc ? (a.w2_payload + (static_cast<std::size_t>(blk) * l_N + gc) * 32u + bh * 16) : a.w2_payload,
                    vc ? 16 : 0);
                if (q < 16)
                {
                    const int skk = q >> 3, sq = q & 7, sm = sq >> 2, so = (sq & 3) * 8;
                    const int sblk = blk0 + skk, gc_s = cb + so;
                    const uint16_t *sp = static_cast<const uint16_t *>(sm ? a.w2_scales : a.w_scales);
                    auto *dsc = sm ? get_s_su() : get_s_sg();
                    const bool sc_al = ((l_N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(sp) & 15u) == 0u);
                    if (sblk < l_blocks && sc_al && gc_s + 7 < l_N)
                    {
                        cp_async_cg_16_zfill_128(&dsc[stg][skk][so], sp + static_cast<std::size_t>(sblk) * l_N + gc_s, 16);
                    }
                    else
                    {
#pragma unroll 1
                        for (int j = 0; j < 8; ++j)
                            dsc[stg][skk][so + j] = (sblk < l_blocks && gc_s + j < l_N)
                                ? __ldg(sp + static_cast<std::size_t>(sblk) * l_N + gc_s + j) : uint16_t{0};
                    }
                }
            }
            cp_async_commit();
        };

#pragma unroll 1
        for (;;)
        {
            if (static_cast<volatile int *>(sh.loop_state)[0] >= static_cast<volatile int *>(sh.loop_state)[1])
                break;
            if (localTid() == 0)
            {
                const int ct = sh.loop_state[0];
                const int tn_c = sh.loop_state[2];
                const int tm = ct / tn_c, tn = ct - tm * tn_c;
                sh.loop_state[3] = tm * sh.loop_state[6];
                sh.loop_state[4] = tn * 32;
                sh.loop_state[5] = static_cast<int>(sh.args.w_blocks_per_row);
            }
            __syncthreads();
            const bool is_bm32 = (sh.loop_state[6] == 32);
            const int nb0 = static_cast<volatile int *>(sh.loop_state)[5];
            const int n_pairs = (nb0 + 1) >> 1;
            float acc[2][4] = {};

#pragma unroll 1
            for (int step = 0; step <= n_pairs; ++step)
            {
                if (step < n_pairs)
                    issue_2k(step & 1, step << 1);
                if (step > 0)
                {
                    const int pi = step - 1;
                    const int cur = pi & 1;
                    const int blk0 = pi << 1;
                    const int nb = static_cast<volatile int *>(sh.loop_state)[5];
                    const int l_tid = get_tid();
                    const int warp = l_tid >> 5, lane = l_tid & 31;
                    const int wm  = is_bm32 ? (warp >> 2) : 0;
                    const int mat = is_bm32 ? ((warp >> 1) & 1) : (warp >> 2);
                    const int wn  = is_bm32 ? (warp & 1) : (warp & 3);
                    const int r0 = wm * 16 + (lane >> 2);
                    const int r1 = r0 + 8;
                    const int c0 = wn * (is_bm32 ? 16 : 8) + (lane & 3) * 2;
                    const int row_ld = wm * 16 + (lane & 15);
                    const int swz_a = ((row_ld & 1) ^ (lane >> 4)) * 4;
                    const int col_ld_off = lane & 7;
                    const int bhalf_ld = (lane >> 3) & 1;
#pragma unroll 1
                    for (int kk = 0; kk < 2; ++kk)
                    {
                        if (kk == 0 || blk0 + 1 < nb)
                        {
                            uint32_t af[4];
                            const uint32_t pa = static_cast<uint32_t>(__cvta_generic_to_shared(&get_s_a()[cur][kk][row_ld][swz_a]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(pa));
                            const float sa0 = get_s_sa()[cur][kk][r0], sa1 = get_s_sa()[cur][kk][r1];
                            auto *sb_cur = mat ? get_s_bu()[cur][kk] : get_s_bg()[cur][kk];
                            const uint16_t *sc_cur = mat ? get_s_su()[cur][kk] : get_s_sg()[cur][kk];
                            const int bc0 = wn * (is_bm32 ? 16 : 8) + col_ld_off;
                            uint32_t bf0[2], bf1[2];
                            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                : "=r"(bf0[0]), "=r"(bf0[1])
                                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sb_cur[bc0][((bc0 & 1) ^ bhalf_ld) * 4]))));
                            int32_t d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
                            if (is_bm32)
                            {
                                const int bc1 = bc0 + 8;
                                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                    : "=r"(bf1[0]), "=r"(bf1[1])
                                    : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sb_cur[bc1][((bc1 & 1) ^ bhalf_ld) * 4]))));
                                mma_m16n8k32_s8(d0, af, bf0);
                                mma_m16n8k32_s8(d1, af, bf1);
                            }
                            else
                            {
                                mma_m16n8k32_s8(d0, af, bf0);
                            }
                            const uint32_t sp0 = *reinterpret_cast<const uint32_t *>(&sc_cur[c0]);
                            const float2 ws0 = __half22float2(*reinterpret_cast<const __half2 *>(&sp0));
                            acc[0][0] = device_fp32_contract::add(acc[0][0], device_native_quantised_contract::singleScaleBlock(d0[0], ws0.x, sa0));
                            acc[0][1] = device_fp32_contract::add(acc[0][1], device_native_quantised_contract::singleScaleBlock(d0[1], ws0.y, sa0));
                            acc[0][2] = device_fp32_contract::add(acc[0][2], device_native_quantised_contract::singleScaleBlock(d0[2], ws0.x, sa1));
                            acc[0][3] = device_fp32_contract::add(acc[0][3], device_native_quantised_contract::singleScaleBlock(d0[3], ws0.y, sa1));
                            if (is_bm32)
                            {
                                const uint32_t sp1 = *reinterpret_cast<const uint32_t *>(&sc_cur[c0 + 8]);
                                const float2 ws1 = __half22float2(*reinterpret_cast<const __half2 *>(&sp1));
                                acc[1][0] = device_fp32_contract::add(acc[1][0], device_native_quantised_contract::singleScaleBlock(d1[0], ws1.x, sa0));
                                acc[1][1] = device_fp32_contract::add(acc[1][1], device_native_quantised_contract::singleScaleBlock(d1[1], ws1.y, sa0));
                                acc[1][2] = device_fp32_contract::add(acc[1][2], device_native_quantised_contract::singleScaleBlock(d1[2], ws1.x, sa1));
                                acc[1][3] = device_fp32_contract::add(acc[1][3], device_native_quantised_contract::singleScaleBlock(d1[3], ws1.y, sa1));
                            }
                        }
                    }
                }
                if (step < n_pairs)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
            __syncthreads();
            {
                const int l_tid = get_tid();
                const int warp = l_tid >> 5, lane = l_tid & 31;
                const int wm  = is_bm32 ? (warp >> 2) : 0;
                const int mat = is_bm32 ? ((warp >> 1) & 1) : (warp >> 2);
                const int wn  = is_bm32 ? (warp & 1) : (warp & 3);
                const int n_nf = is_bm32 ? 2 : 1;
                const int r0 = wm * 16 + (lane >> 2);
                const int r1 = r0 + 8;
                const int c0 = wn * (is_bm32 ? 16 : 8) + (lane & 3) * 2;
                auto *s_gate = get_s_gt();
                if (mat == 0)
                {
#pragma unroll
                    for (int nf = 0; nf < 2; ++nf)
                    {
                        if (nf < n_nf)
                        {
                            const int cc = c0 + nf * 8;
                            s_gate[r0][cc] = acc[nf][0]; s_gate[r0][cc + 1] = acc[nf][1];
                            s_gate[r1][cc] = acc[nf][2]; s_gate[r1][cc + 1] = acc[nf][3];
                        }
                    }
                }
                __syncthreads();
                if (mat == 1)
                {
#pragma unroll
                    for (int nf = 0; nf < 2; ++nf)
                    {
                        if (nf < n_nf)
                        {
                            const int cc = c0 + nf * 8;
                            const float g00 = s_gate[r0][cc], g01 = s_gate[r0][cc + 1];
                            const float g10 = s_gate[r1][cc], g11 = s_gate[r1][cc + 1];
                            s_gate[r0][cc]     = (g00 / (1.0f + expf(-g00))) * acc[nf][0];
                            s_gate[r0][cc + 1] = (g01 / (1.0f + expf(-g01))) * acc[nf][1];
                            s_gate[r1][cc]     = (g10 / (1.0f + expf(-g10))) * acc[nf][2];
                            s_gate[r1][cc + 1] = (g11 / (1.0f + expf(-g11))) * acc[nf][3];
                        }
                    }
                }
            }
            __syncthreads();
            {
                const int l_tid = get_tid();
                const int warp = l_tid >> 5, lane = l_tid & 31;
                const int l_M = sh.args.M, l_N = sh.args.w_n;
                const int rb = sh.loop_state[3], cb = sh.loop_state[4], bm_v = sh.loop_state[6];
                const int blocks_n = l_N >> 5;
                const int b_base = cb >> 5;
                int8_t *dst_c = sh.args.ep_q8_codes;
                float *dst_s = sh.args.ep_ptr0;
                int16_t *dst_sm = sh.args.ep_q8_sums;
                auto *s_gate = get_s_gt();
                if (b_base < blocks_n)
                {
#pragma unroll 1
                    for (int r = warp; r < bm_v; r += 8)
                    {
                        const int gr = rb + r;
                        if (gr < l_M)
                        {
                            const std::size_t q_blk = static_cast<std::size_t>(gr) * blocks_n + b_base;
                            quantizeWarp32BlockQ8<true>(
                                s_gate[r][lane],
                                dst_c + q_blk * 32u,
                                dst_s + q_blk,
                                dst_sm ? (dst_sm + q_blk * 4u) : nullptr,
                                static_cast<unsigned>(lane),
                                false);
                        }
                    }
                }
            }
            if (localTid() == 0)
                sh.loop_state[0] = sh.loop_state[0] + sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Roofline HC Down projection (`N=low_rank=320, K=4H=10240`, `Q8_0`/`Q4_0`/etc.):
     *        For `Q8_0 (19)` runs zero-stall `BM=64, BN=64` double-buffered `cp.async` (`5` exact tiles on `N=320`
     *        x `sk=4` = `160` exact CTAs, 0% column waste, `57.3 us` vs `86.9 us`!).
     *        Returns `sk`; when `sk > 1`, caller does top-level `grid.sync()` + `foldHCDownSplitK`.
     */
    template <uint8_t CodebookId, bool kUseBK64 = false>
    __device__ __forceinline__ int persistentHCDownImmaGemm(
        PrefillImmaShared &sh,
        const int8_t *__restrict__ A_codes,
        const float *__restrict__ A_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        float *__restrict__ out,
        float *__restrict__ partials_buf,
        int partials_stride_floats_per_row,
        int cta_id,
        int num_ctas,
        const int16_t *__restrict__ A_sub_sums = nullptr,
        uint8_t *smem_20k = nullptr,
        int sk_ref_m = 0,
        int sk_ref_ctas = 0)
    {
        const int N = w.n;
        const int blocks = static_cast<int>(w.blocks_per_row);
        if (M <= 0 || N <= 0 || blocks <= 0)
            return 1;
        if constexpr (CodebookId == 19)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::cuda::prefill;
            const int tm_cnt = (M + 63) / 64;
            const int tn_cnt = (N + 63) / 64;
            const int tmn = tm_cnt * tn_cnt;
            const int sk_tmn = (((sk_ref_m > 0) ? sk_ref_m : M) + 63) / 64 * tn_cnt;
            const int sk_ctas = (sk_ref_ctas > 0) ? sk_ref_ctas : num_ctas;
            int sk = 1;
            if (partials_buf != nullptr && sk_tmn < sk_ctas && blocks >= 16)
            {
                const int max_sk_mem = partials_stride_floats_per_row / max(1, N);
                // Floor division keeps total = sk_tmn * sk <= sk_ctas (1 exact wave on arbitrary SM counts).
                const int want_sk = sk_ctas / max(1, sk_tmn);
                sk = min(min(want_sk, 16), min(max_sk_mem, blocks / 8));
                if (sk < 1) sk = 1;
            }
            const int total = tmn * sk;
            const int tid = localTid();
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int wm = warp >> 1;
            const int wn = warp & 1;
            const int r0 = wm * 16 + (lane >> 2);
            const int r1 = r0 + 8;
            const int co0 = (lane & 3) * 2;
            const uint16_t *wsc = static_cast<const uint16_t *>(w.scales);
            const bool sc_aligned16 = ((N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(wsc) & 15u) == 0u);
            const int row_ld = wm * 16 + (lane & 15);
            const int swz_a  = ((row_ld & 1) ^ (lane >> 4)) * 4;
            const int col_ld_off = lane & 7;
            const int bhalf_ld   = (lane >> 3) & 1;

            if constexpr (kUseBK64)
            {
                // 2-stage BK=64 (2x BK=32) XOR-swizzled double-buffered cp.async.cg (17,920 B <= 20,480 B).
                // Halves __syncthreads() barriers & cp.async_commit groups (-9.22 us/L on HCDown, 0-ULP exact!).
                //   s_a[2][2][64][8]    = 8,192 B (offset      0)
                //   s_b[2][2][64][8]    = 8,192 B (offset  8,192)
                //   s_sa[2][64][2]      = 1,024 B (offset 16,384)
                //   s_ws16[2][2][64]    =   512 B (offset 17,408 -> end 17,920 B)
                auto *s_a    = reinterpret_cast<int32_t  (*)[2][64][8]>(smem_20k);
                auto *s_b    = reinterpret_cast<int32_t  (*)[2][64][8]>(smem_20k + 8192u);
                auto *s_sa   = reinterpret_cast<float    (*)[64][2]>(smem_20k + 16384u);
                auto *s_ws16 = reinterpret_cast<uint16_t (*)[2][64]>(smem_20k + 17408u);
                const bool as_even_row = ((blocks & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(A_scales) & 7u) == 0u);

                auto issue2 = [&](int stg, int rb, int cb, int blk0, int b1) __attribute__((always_inline)) {
                    const int r = tid >> 2;
                    const int q = tid & 3;
                    const int kk = q >> 1;
                    const int h = q & 1;
                    const int blk = blk0 + kk;
                    const bool vk = (blk < b1);
                    const int gr = rb + r;
                    const bool vr = vk && (gr < M);
                    cp_async_cg_16_zfill_128(
                        &s_a[stg][kk][r][((r & 1) ^ h) * 4],
                        vr ? (A_codes + (static_cast<std::size_t>(gr) * blocks + blk) * 32u + h * 16) : A_codes,
                        vr ? 16 : 0);
                    const int gc = cb + r;
                    const bool vc = vk && (gc < N);
                    cp_async_cg_16_zfill_128(
                        &s_b[stg][kk][r][((r & 1) ^ h) * 4],
                        vc ? (w.payload + (static_cast<std::size_t>(blk) * N + gc) * 32u + h * 16) : w.payload,
                        vc ? 16 : 0);
                    if (tid < 16)
                    {
                        const int skk = tid >> 3;
                        const int sq = tid & 7;
                        const int sblk = blk0 + skk;
                        const bool svk = (sblk < b1);
                        if (svk && sc_aligned16 && cb + sq * 8 + 7 < N)
                        {
                            cp_async_cg_16_zfill_128(
                                &s_ws16[stg][skk][sq * 8],
                                wsc + static_cast<std::size_t>(sblk) * N + cb + sq * 8, 16);
                        }
                        else
                        {
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                            {
                                const int gcj = cb + sq * 8 + j;
                                s_ws16[stg][skk][sq * 8 + j] =
                                    (svk && gcj < N) ? __ldg(wsc + static_cast<std::size_t>(sblk) * N + gcj) : uint16_t{0};
                            }
                        }
                    }
                    if (as_even_row && ((blk0 & 1) == 0) && (blk0 + 1 < b1))
                    {
                        if (tid < 64)
                        {
                            const int sgr = rb + tid;
                            const bool svr = (sgr < M);
                            cp_async_ca_8_zfill(
                                &s_sa[stg][tid][0],
                                svr ? (A_scales + static_cast<std::size_t>(sgr) * blocks + blk0) : A_scales,
                                svr ? 8 : 0);
                        }
                    }
                    else if (tid < 128)
                    {
                        const int sr = tid >> 1;
                        const int skk = tid & 1;
                        const int sgr = rb + sr;
                        const int sblk = blk0 + skk;
                        const bool svr = (sgr < M) && (sblk < b1);
                        cp_async_ca_4_zfill(
                            &s_sa[stg][sr][skk],
                            svr ? (A_scales + static_cast<std::size_t>(sgr) * blocks + sblk) : A_scales,
                            svr ? 4 : 0);
                    }
                    cp_async_commit();
                };

#pragma unroll 1
                for (int tile = cta_id; tile < total; tile += num_ctas)
                {
                    const int ks = tile / tmn, rem = tile - ks * tmn;
                    const int tm = rem / tn_cnt, tn = rem - tm * tn_cnt;
                    const int rb = tm * 64, cb = tn * 64;
                    const int b0 = (ks * blocks) / sk, b1 = ((ks + 1) * blocks) / sk;
                    const int n_blks = b1 - b0;
                    if (n_blks <= 0)
                        continue;
                    const int n_pairs = (n_blks + 1) >> 1;
                    float acc[4][4] = {};
                    issue2(0, rb, cb, b0, b1);
                    cp_async_wait<0>();
                    __syncthreads();
#pragma unroll 1
                    for (int pi = 0; pi < n_pairs; ++pi)
                    {
                        const int cur = pi & 1;
                        const int blk0 = b0 + (pi << 1);
                        if (pi + 1 < n_pairs)
                            issue2(cur ^ 1, rb, cb, blk0 + 2, b1);
#pragma unroll
                        for (int kk = 0; kk < 2; ++kk)
                        {
                            if (kk == 0 || blk0 + 1 < b1)
                            {
                                uint32_t af[4];
                                const uint32_t pa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][kk][row_ld][swz_a]));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(pa));
                                const float sa0 = s_sa[cur][r0][kk], sa1 = s_sa[cur][r1][kk];
#pragma unroll
                                for (int nf = 0; nf < 4; ++nf)
                                {
                                    const int col_off = wn * 32 + nf * 8;
                                    const int bc = col_off + col_ld_off;
                                    uint32_t bf[2];
                                    const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[cur][kk][bc][((bc & 1) ^ bhalf_ld) * 4]));
                                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(bf[0]), "=r"(bf[1]) : "r"(pb));
                                    int32_t dot[4] = {0, 0, 0, 0};
                                    mma_m16n8k32_s8(dot, af, bf);
                                    const uint32_t spair = *reinterpret_cast<const uint32_t *>(&s_ws16[cur][kk][col_off + co0]);
                                    const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&spair));
                                    acc[nf][0] = __fadd_rn(acc[nf][0], device_native_quantised_contract::singleScaleBlock(dot[0], ws01.x, sa0));
                                    acc[nf][1] = __fadd_rn(acc[nf][1], device_native_quantised_contract::singleScaleBlock(dot[1], ws01.y, sa0));
                                    acc[nf][2] = __fadd_rn(acc[nf][2], device_native_quantised_contract::singleScaleBlock(dot[2], ws01.x, sa1));
                                    acc[nf][3] = __fadd_rn(acc[nf][3], device_native_quantised_contract::singleScaleBlock(dot[3], ws01.y, sa1));
                                }
                            }
                        }
                        if (pi + 1 < n_pairs)
                        {
                            cp_async_wait<0>();
                            __syncthreads();
                        }
                    }
                    float *dst = (sk > 1) ? (partials_buf + static_cast<std::size_t>(ks) * M * N) : out;
                    const int gr0 = rb + r0, gr1 = rb + r1;
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
                    {
                        const int gc0 = cb + wn * 32 + nf * 8 + co0;
                        if (((N & 1) == 0) && gc0 + 1 < N)
                        {
                            if (gr0 < M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr0) * N + gc0) = make_float2(acc[nf][0], acc[nf][1]);
                            if (gr1 < M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr1) * N + gc0) = make_float2(acc[nf][2], acc[nf][3]);
                        }
                        else
                        {
                            if (gr0 < M) { if (gc0 < N) dst[static_cast<std::size_t>(gr0) * N + gc0] = acc[nf][0]; if (gc0 + 1 < N) dst[static_cast<std::size_t>(gr0) * N + gc0 + 1] = acc[nf][1]; }
                            if (gr1 < M) { if (gc0 < N) dst[static_cast<std::size_t>(gr1) * N + gc0] = acc[nf][2]; if (gc0 + 1 < N) dst[static_cast<std::size_t>(gr1) * N + gc0 + 1] = acc[nf][3]; }
                        }
                    }
                    __syncthreads();
                }
                return sk;
            }
            (void)smem_20k;

            // 3-stage XOR-swizzled SMEM layout (13,440 B <= 15,872 B pre-args -> 2 stages in flight, 0 bank conflicts!):
            //   s_a[3][64][8]  (int32_t)  = 6,144 B (offset      0)
            //   s_b[3][64][8]  (int32_t)  = 6,144 B (offset  6,144)
            //   s_sa[3][64]    (float)    =   768 B (offset 12,288)
            //   s_ws16[3][64]  (uint16_t) =   384 B (offset 13,056 -> end 13,440 B <= 15,872 B!)
            auto *raw_s  = reinterpret_cast<uint8_t *>(sh.smem_a);
            auto *s_a    = reinterpret_cast<int32_t  (*)[64][8]>(raw_s);
            auto *s_b    = reinterpret_cast<int32_t  (*)[64][8]>(raw_s + 6144u);
            auto *s_sa   = reinterpret_cast<float    (*)[64]>(raw_s + 12288u);
            auto *s_ws16 = reinterpret_cast<uint16_t (*)[64]>(raw_s + 13056u);

            auto issue = [&](int stg, int rb, int cb, int blk) {
                if (tid < 128)
                {
                    const int r = tid >> 1, h = tid & 1, gr = rb + r;
                    const bool vr = gr < M;
                    cp_async_cg_16_zfill_128(&s_a[stg][r][((r & 1) ^ h) * 4],
                        vr ? (A_codes + (static_cast<std::size_t>(gr) * blocks + blk) * 32u + h * 16) : A_codes, vr ? 16 : 0);
                    if (h == 0)
                        cp_async_ca_4_zfill(&s_sa[stg][r],
                            vr ? (A_scales + static_cast<std::size_t>(gr) * blocks + blk) : A_scales, vr ? 4 : 0);
                }
                else
                {
                    const int c = (tid - 128) >> 1, h = tid & 1, gc = cb + c;
                    const bool vc = gc < N;
                    cp_async_cg_16_zfill_128(&s_b[stg][c][((c & 1) ^ h) * 4],
                        vc ? (w.payload + (static_cast<std::size_t>(blk) * N + gc) * 32u + h * 16) : w.payload, vc ? 16 : 0);
                    if (tid < 136)
                    {
                        const int q = tid - 128;
                        if (sc_aligned16 && cb + q * 8 + 7 < N)
                        {
                            cp_async_cg_16_zfill_128(&s_ws16[stg][q * 8],
                                wsc + static_cast<std::size_t>(blk) * N + cb + q * 8, 16);
                        }
                        else
                        {
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                            {
                                const int gcj = cb + q * 8 + j;
                                s_ws16[stg][q * 8 + j] = (gcj < N) ? __ldg(wsc + static_cast<std::size_t>(blk) * N + gcj) : uint16_t{0};
                            }
                        }
                    }
                }
                cp_async_commit();
            };

#pragma unroll 1
            for (int tile = cta_id; tile < total; tile += num_ctas)
            {
                const int ks = tile / tmn, rem = tile - ks * tmn;
                const int tm = rem / tn_cnt, tn = rem - tm * tn_cnt;
                const int rb = tm * 64, cb = tn * 64;
                const int b0 = (ks * blocks) / sk, b1 = ((ks + 1) * blocks) / sk;
                const int n_blks = b1 - b0;
                if (n_blks <= 0)
                    continue;
                float acc[4][4] = {};
                issue(0, rb, cb, b0);
                if (n_blks > 1)
                    issue(1, rb, cb, b0 + 1);
                if (n_blks > 1) cp_async_wait<1>();
                else            cp_async_wait<0>();
                __syncthreads();
                int cur = 0;
#pragma unroll 1
                for (int bi = 0; bi < n_blks; ++bi)
                {
                    if (bi + 2 < n_blks)
                    {
                        const int stg_n = (cur == 0) ? 2 : (cur - 1);
                        issue(stg_n, rb, cb, b0 + bi + 2);
                    }
                    uint32_t af[4];
                    const uint32_t pa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][row_ld][swz_a]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(pa));
                    const float sa0 = s_sa[cur][r0], sa1 = s_sa[cur][r1];
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
                    {
                        const int col_off = wn * 32 + nf * 8;
                        const int bc = col_off + col_ld_off;
                        uint32_t bf[2];
                        const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[cur][bc][((bc & 1) ^ bhalf_ld) * 4]));
                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(bf[0]), "=r"(bf[1]) : "r"(pb));
                        int32_t dot[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dot, af, bf);
                        const uint32_t spair = *reinterpret_cast<const uint32_t *>(&s_ws16[cur][col_off + co0]);
                        const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&spair));
                        acc[nf][0] = __fadd_rn(acc[nf][0], device_native_quantised_contract::singleScaleBlock(dot[0], ws01.x, sa0));
                        acc[nf][1] = __fadd_rn(acc[nf][1], device_native_quantised_contract::singleScaleBlock(dot[1], ws01.y, sa0));
                        acc[nf][2] = __fadd_rn(acc[nf][2], device_native_quantised_contract::singleScaleBlock(dot[2], ws01.x, sa1));
                        acc[nf][3] = __fadd_rn(acc[nf][3], device_native_quantised_contract::singleScaleBlock(dot[3], ws01.y, sa1));
                    }
                    if (bi + 1 < n_blks)
                    {
                        if (bi + 2 < n_blks) cp_async_wait<1>();
                        else                 cp_async_wait<0>();
                        __syncthreads();
                    }
                    cur = (cur == 2) ? 0 : (cur + 1);
                }
                float *dst = (sk > 1) ? (partials_buf + static_cast<std::size_t>(ks) * M * N) : out;
                const int gr0 = rb + r0, gr1 = rb + r1;
#pragma unroll
                for (int nf = 0; nf < 4; ++nf)
                {
                    const int gc0 = cb + wn * 32 + nf * 8 + co0;
                    if (((N & 1) == 0) && gc0 + 1 < N)
                    {
                        if (gr0 < M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr0) * N + gc0) = make_float2(acc[nf][0], acc[nf][1]);
                        if (gr1 < M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr1) * N + gc0) = make_float2(acc[nf][2], acc[nf][3]);
                    }
                    else
                    {
                        if (gr0 < M) { if (gc0 < N) dst[static_cast<std::size_t>(gr0) * N + gc0] = acc[nf][0]; if (gc0 + 1 < N) dst[static_cast<std::size_t>(gr0) * N + gc0 + 1] = acc[nf][1]; }
                        if (gr1 < M) { if (gc0 < N) dst[static_cast<std::size_t>(gr1) * N + gc0] = acc[nf][2]; if (gc0 + 1 < N) dst[static_cast<std::size_t>(gr1) * N + gc0 + 1] = acc[nf][3]; }
                    }
                }
                __syncthreads();
            }
            return sk;
#endif
        }
        constexpr bool kUseBN128 =
            (CodebookId == 8 || CodebookId == 7 || CodebookId == 5 ||
             CodebookId == 4 || CodebookId == 0 || CodebookId == 6);
        const int bn = kUseBN128 ? 128 : 64;
        const int sk_tiles_mn = (((sk_ref_m > 0) ? sk_ref_m : M) + 63) / 64 * ((N + bn - 1) / bn);
        const int sk_ctas = (sk_ref_ctas > 0) ? sk_ref_ctas : num_ctas;
        int sk = 1;
        if (partials_buf != nullptr && sk_tiles_mn < sk_ctas && blocks >= 16)
        {
            const int max_sk_mem = partials_stride_floats_per_row / max(1, N);
            const int want_sk = sk_ctas / max(1, sk_tiles_mn);
            sk = min(min(want_sk, 16), min(max_sk_mem, blocks / 8));
            if (sk < 1) sk = 1;
        }
        if (localTid() == 0)
        {
            sh.args.A_codes = A_codes;
            sh.args.A_scales = A_scales;
            sh.args.A_sub_sums = A_sub_sums;
            sh.args.setWeight(w);
            sh.args.M = M;
            sh.args.tile_start = cta_id;
            sh.args.tile_stride = num_ctas;
            sh.args.tile_end = 0x3fffffff;
            sh.args.ep_ptr0 = out;
            sh.args.ep_ptr1 = partials_buf;
            sh.args.ep_i0 = N;
            sh.args.split_k = sk;
        }
        __syncthreads();
        persistentImmaGemmBody<CodebookId, PrefillEpilogueKind::SplitKStore>(sh);
        return sk;
    }

    /**
     * @brief Exact ascending `sk = 1` `BM=16, BN=64` HC Down (`0-ULP` vs `GeneralCompat`, 160 tiles @ `M=512, N=320`).
     *
     * Eliminates both Split-K FP32 rounding divergence (matching `GeneralCompat` `dispatchImmaGemmAll19` bit-for-bit!)
     * and the `BN=128` 24-tile under-occupancy cliff on `IQ4_NL` (`M=512, N=320` -> `32 x 5 = 160` tiles = 100% 1-wave
     * occupancy on 2-CTA/SM grids with zero Split-K partial buffer writes or fold overhead).
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ int persistentHCDownImmaBM16Exact(
        PrefillImmaShared &sh,
        const int8_t *__restrict__ A_codes,
        const float *__restrict__ A_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        float *__restrict__ out,
        int cta_id,
        int num_ctas)
    {
        const int N = w.n;
        const int blocks = static_cast<int>(w.blocks_per_row);
        if (M <= 0 || N <= 0 || blocks <= 0)
            return 1;
        if (localTid() == 0)
        {
            sh.args.A_codes = A_codes;
            sh.args.A_scales = A_scales;
            sh.args.A_sub_sums = nullptr;
            sh.args.setWeight(w);
            sh.args.M = M;
            sh.args.tile_start = cta_id;
            sh.args.tile_stride = num_ctas;
            sh.args.tile_end = 0x3fffffff;
            sh.args.ep_ptr0 = out;
            sh.args.ep_ptr1 = nullptr;
            sh.args.ep_i0 = N;
            sh.args.split_k = 1;
        }
        __syncthreads();
        persistentImmaRegBM16Body<CodebookId, 1, PrefillEpilogueKind::DirectStore>(sh);
        return 1;
    }

    /** @brief Deterministic fixed-order Split-K fold for HC Down (`sk > 1`, vectorized `float4`). */
    __device__ __forceinline__ void foldHCDownSplitK(
        const float *__restrict__ partials_buf,
        float *__restrict__ out,
        int M,
        int N,
        int sk,
        int cta_id,
        int num_ctas)
    {
        const int total = M * N;
        const int stride = num_ctas * 256;
        if ((total & 3) == 0)
        {
            const int total4 = total >> 2;
            const auto *p4 = reinterpret_cast<const float4 *>(partials_buf);
            auto *o4 = reinterpret_cast<float4 *>(out);
#pragma unroll 1
            for (int idx = cta_id * 256 + localTid(); idx < total4; idx += stride)
            {
                float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int ks = 0; ks < sk; ++ks)
                {
                    const float4 v = p4[static_cast<std::size_t>(ks) * total4 + idx];
                    s.x = __fadd_rn(s.x, v.x);
                    s.y = __fadd_rn(s.y, v.y);
                    s.z = __fadd_rn(s.z, v.z);
                    s.w = __fadd_rn(s.w, v.w);
                }
                o4[idx] = s;
            }
            return;
        }
#pragma unroll 1
        for (int idx = cta_id * 256 + localTid(); idx < total; idx += stride)
        {
            float s = 0.0f;
            for (int ks = 0; ks < sk; ++ks)
                s = __fadd_rn(s, partials_buf[static_cast<std::size_t>(ks) * total + idx]);
            out[idx] = s;
        }
    }

    template <uint8_t CB = 19u>
    __device__ __forceinline__ void persistentHCInjectionQuant(
        const int8_t *__restrict__ A_codes,
        const float *__restrict__ A_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        float *__restrict__ out,
        int cta_id,
        int num_ctas);

    __device__ __forceinline__ void persistentQ8HCInjection(
        const int8_t *__restrict__ A_codes,
        const float *__restrict__ A_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        float *__restrict__ out,
        int cta_id,
        int num_ctas);

    /** @brief Stage SMEM call args once and invoke 1-arg __noinline__ IMMA GEMM body. */
    template <uint8_t CodebookId, class Epilogue>
    __device__ __forceinline__ void persistentImmaGemmTileLoop(
        PrefillImmaShared &sh,
        const int8_t *__restrict__ A_codes,
        const float *__restrict__ A_scales,
        const int16_t *__restrict__ A_sub_sums,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        int tile_start,
        int tile_stride,
        const Epilogue &epilogue,
        int tile_end = 0x3fffffff)
    {
        if constexpr (CodebookId == 19 && Epilogue::kKind == PrefillEpilogueKind::DirectStore)
        {
            // Fast 0-ULP warp-per-(row,col) Q8_0 hc_injection (N == 4) for HCFFN, GDN, and QSA!
            if (w.n == 4 && epilogue.ld == 4 && tile_end == 0x3fffffff)
            {
                persistentQ8HCInjection(A_codes, A_scales, w, M, epilogue.dst, tile_start, tile_stride);
                return;
            }
        }
        if (localTid() == 0)
        {
            sh.args.A_codes = A_codes;
            sh.args.A_scales = A_scales;
            sh.args.A_sub_sums = A_sub_sums;
            sh.args.setWeight(w);
            sh.args.M = M;
            sh.args.tile_start = tile_start;
            sh.args.tile_stride = tile_stride;
            sh.args.tile_end = tile_end;
            epilogue.fillArgs(sh.args);
        }
        __syncthreads();
        persistentImmaGemmBody<CodebookId, Epilogue::kKind>(sh);
    }

    /** @brief Compact 5-mode runtime arithmetic classifier matching `CodebookTraits<CB>` 0-ULP! */
    __host__ __device__ __forceinline__ constexpr uint8_t prefillCodebookEvalMode(uint8_t cb) noexcept
    {
        // 0 = single-scale sym (1 MMA), 1 = single-scale asym (1 MMA + s1),
        // 2 = dual-scale sym (2 MMAs), 3 = dual-scale asym Q2_K (2 MMAs + emin),
        // 4 = IQ1_M (2 MMAs + qh delta).
        switch (cb)
        {
        case 5: case 7: case 16:          return 1u;
        case 8: case 9: case 13: case 14: return 2u;
        case 10:                          return 3u;
        case 17:                          return 4u;
        default:                          return 0u;
        }
    }

    /** @brief Compact runtime B-tile decode across all 19 codebooks with pre-unpacked FP32 scales. */
    __device__ __forceinline__ void decodePrefillB8ColsStride48Dynamic(
        const DeviceNativeQuantisedMatrixDesc &w,
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &meta_planes,
        int block,
        int col_base,
        int warp_idx,
        int lane,
        int32_t (*smem_b_stage)[12],
        float *smem_w_s0,
        float *smem_w_s1,
        uint32_t *smem_emin_b,
        uint16_t *smem_qh_b)
    {
        switch (w.codebook_id)
        {
        case 19: decodePrefillB8ColsStride48<19, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 8:  decodePrefillB8ColsStride48<8,  true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 7:  decodePrefillB8ColsStride48<7,  true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 5:  decodePrefillB8ColsStride48<5,  true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 6:  decodePrefillB8ColsStride48<6,  true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 0:  decodePrefillB8ColsStride48<0,  true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 4:  decodePrefillB8ColsStride48<4,  true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 24: decodePrefillB8ColsStride48<24, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 25: decodePrefillB8ColsStride48<25, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 26: decodePrefillB8ColsStride48<26, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 9:  decodePrefillB8ColsStride48<9,  true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 10: decodePrefillB8ColsStride48<10, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 11: decodePrefillB8ColsStride48<11, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 12: decodePrefillB8ColsStride48<12, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 13: decodePrefillB8ColsStride48<13, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 14: decodePrefillB8ColsStride48<14, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 15: decodePrefillB8ColsStride48<15, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 16: decodePrefillB8ColsStride48<16, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        case 17: decodePrefillB8ColsStride48<17, true>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_w_s0, smem_w_s1, nullptr, nullptr, smem_emin_b, smem_qh_b); return;
        default: __trap();
        }
    }

    /** @brief Exact 0-ULP 5-mode FP32 block contribution from pre-unpacked scales (replaces 19-case inner switch!). */
    __device__ __forceinline__ float evalPrefillContribByMode5(
        uint8_t mode,
        int32_t dot_lo,
        int32_t dot_hi,
        float act_scale,
        float s0,
        float s1,
        uint32_t emin_bits,
        uint16_t iq1m_qh,
        int32_t sg0,
        int32_t sg1,
        int32_t sg2,
        int32_t sg3)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        if (mode < 2u)
        {
            float contrib = device_native_quantised_contract::singleScaleBlock(dot_lo, s0, act_scale);
            if (mode == 1u)
            {
                contrib = device_native_quantised_contract::accumulate(
                    contrib,
                    device_native_quantised_contract::singleScaleCorrection(
                        (sg0 + sg1) + (sg2 + sg3), s1, act_scale));
            }
            return contrib;
        }
        float contrib = device_native_quantised_contract::dualScaleBlock(dot_lo, dot_hi, s0, s1, act_scale);
        if (mode == 3u)
        {
            contrib = device_native_quantised_contract::accumulate(
                contrib,
                device_native_quantised_contract::dualScaleCorrection(
                    sg0 + sg1, sg2 + sg3,
                    fp16_bits_to_float(static_cast<uint16_t>(emin_bits)),
                    fp16_bits_to_float(static_cast<uint16_t>(emin_bits >> 16)),
                    act_scale));
        }
        else if (mode == 4u)
        {
            constexpr float kIQ1MDelta = 0.125f;
            const uint8_t qh0 = static_cast<uint8_t>(iq1m_qh);
            const uint8_t qh1 = static_cast<uint8_t>(iq1m_qh >> 8);
            contrib = device_native_quantised_contract::accumulate(
                contrib,
                device_native_quantised_contract::iq1MDeltaCorrection(
                    sg0, sg1, sg2, sg3,
                    (qh0 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta,
                    (qh0 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta,
                    (qh1 & 0x08u) ? -kIQ1MDelta : kIQ1MDelta,
                    (qh1 & 0x80u) ? -kIQ1MDelta : kIQ1MDelta,
                    s0, s1, act_scale));
        }
        return contrib;
    }

    /** @brief Runtime epilogue store dispatcher shared across all GeneralCompat IMMA call sites. */
    __device__ __forceinline__ void storePrefillImmaElemRuntime(
        PrefillEpilogueKind ep_kind,
        const PrefillImmaArgs &a,
        int row,
        int col,
        float val)
    {
        switch (ep_kind)
        {
        case PrefillEpilogueKind::DirectStore:
            storePrefillImmaElem<PrefillEpilogueKind::DirectStore>(a, row, col, val);
            return;
        case PrefillEpilogueKind::AddStore:
            storePrefillImmaElem<PrefillEpilogueKind::AddStore>(a, row, col, val);
            return;
        case PrefillEpilogueKind::QSASplitQGate:
            storePrefillImmaElem<PrefillEpilogueKind::QSASplitQGate>(a, row, col, val);
            return;
        case PrefillEpilogueKind::RoutedDownScatter:
            storePrefillImmaElem<PrefillEpilogueKind::RoutedDownScatter>(a, row, col, val);
            return;
        default:
            __trap();
        }
    }

    /**
     * @brief Single-instance `__noinline__` double-buffered 19-codebook IMMA GEMM body for GeneralCompat.
     *
     * Key optimizations (preserving 0-ULP arithmetic across all 19 codebooks & 0 B spills):
     * - Single `__noinline__` body per TU (~1 MB `.text` savings on `*ShardCompat.cu` + L1I residency!).
     * - Double-buffered `stage = blk & 1` `cp.async` A + pre-unpacked FP32 B scale staging (`PreUnpackFP32=true`).
     * - 1-MMA fast path for all 13 single-scale codebooks (`mode < 2u`: 2x Tensor Core throughput!).
     * - 5-mode FP32 scale eval (`evalPrefillContribByMode5`) replacing 19-way inner switch.
     * - Adaptive `BM = 16 / 32 / 64` per tile (`nf_cnt = 1 / 2 / 4`) eliminating wasted M-warps on MoE routed experts!
     */
    template <int CallerTag = 0>
    static __device__ __noinline__ void dispatchImmaGemmAll19Body(
        PrefillImmaShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda::prefill;
        using namespace ::llaminar2::cuda_native_quantised;
        constexpr int kStrideWords = 12;

        if (sh.args.M <= 0 || sh.args.w_n <= 0 || sh.args.w_blocks_per_row == 0u)
            return;

        if (localTid() == 0)
        {
            const int M0 = sh.args.M;
            const int N0 = sh.args.w_n;
            const int tn0 = (N0 + 63) / 64;
            sh.loop_state[1] = tn0;
            sh.loop_state[2] = min(((M0 + 63) / 64) * tn0, sh.args.tile_end);
            sh.loop_state[3] = sh.args.tile_start;
        }
        __syncthreads();

#pragma unroll 1
        while (sh.loop_state[3] < sh.loop_state[2])
        {
            if (localTid() == 0)
            {
                const int tile = sh.loop_state[3];
                const int tn0 = sh.loop_state[1];
                const int tm = tile / tn0;
                const int tn = tile - tm * tn0;
                const int rb = tm * 64;
                const int rem_m = sh.args.M - rb;
                sh.loop_state[4] = rb;
                sh.loop_state[5] = tn * 64;
                sh.loop_state[6] = (rem_m <= 16) ? 16 : ((rem_m <= 32) ? 32 : 64);
                sh.loop_state[7] = 0;
            }
            __syncthreads();

            const int blocks = static_cast<int>(sh.args.w_blocks_per_row);
            const uint8_t eval_mode = prefillCodebookEvalMode(sh.args.w_codebook_id);
            const int bm = sh.loop_state[6];
            const int nf_cnt = (bm == 16) ? 1 : ((bm == 32) ? 2 : 4);

            float acc0[4] = {}, acc1[4] = {}, acc2[4] = {}, acc3[4] = {};

            // Single-instance software-pipelined K-loop (0 live wd/meta regs across MMA!).
#pragma unroll 1
            for (int step = 0; step <= blocks; ++step)
            {
                if (step < blocks)
                {
                    const int stg = step & 1;
                    const int tid = localTid();
                    const int row_base = sh.loop_state[4];
                    const int col_base = sh.loop_state[5];
                    const bool need_sums = (eval_mode == 1u) || (eval_mode >= 3u);
                    if (tid < bm * 2)
                    {
                        const int r = tid >> 1;
                        const int half = tid & 1;
                        const int g_row = row_base + r;
                        const bool valid_r = g_row < sh.args.M;
                        const int K = blocks * 32;
                        const int8_t *src_a = valid_r
                            ? (sh.args.A_codes + static_cast<std::size_t>(g_row) * K + step * 32 + half * 16)
                            : sh.args.A_codes;
                        if (!need_sums || sh.args.A_sub_sums != nullptr)
                        {
                            cp_async_cg_16_zfill_128(&sh.smem_a[stg][r][half * 4], src_a, valid_r ? 16 : 0);
                            if (half == 0)
                            {
                                sh.smem_scale_a[stg][r] = valid_r
                                    ? sh.args.A_scales[static_cast<std::size_t>(g_row) * blocks + step]
                                    : 0.0f;
                                if (need_sums)
                                {
                                    const std::size_t sbase = (static_cast<std::size_t>(g_row) * blocks + step) * 4u;
                                    sh.smem_sum_a[stg][0][r] = valid_r ? sh.args.A_sub_sums[sbase + 0u] : int16_t{0};
                                    sh.smem_sum_a[stg][1][r] = valid_r ? sh.args.A_sub_sums[sbase + 1u] : int16_t{0};
                                    sh.smem_sum_a[stg][2][r] = valid_r ? sh.args.A_sub_sums[sbase + 2u] : int16_t{0};
                                    sh.smem_sum_a[stg][3][r] = valid_r ? sh.args.A_sub_sums[sbase + 3u] : int16_t{0};
                                }
                            }
                        }
                        else
                        {
                            const int4 a4 = valid_r ? *reinterpret_cast<const int4 *>(src_a) : make_int4(0, 0, 0, 0);
                            *reinterpret_cast<int4 *>(&sh.smem_a[stg][r][half * 4]) = a4;
                            sh.smem_sum_a[stg][half * 2 + 0][r] = static_cast<int16_t>(__dp4a(a4.y, 0x01010101, __dp4a(a4.x, 0x01010101, 0)));
                            sh.smem_sum_a[stg][half * 2 + 1][r] = static_cast<int16_t>(__dp4a(a4.w, 0x01010101, __dp4a(a4.z, 0x01010101, 0)));
                            if (half == 0)
                                sh.smem_scale_a[stg][r] = valid_r
                                    ? sh.args.A_scales[static_cast<std::size_t>(g_row) * blocks + step]
                                    : 0.0f;
                        }
                    }
                    cp_async_commit();
                    const DeviceNativeQuantisedMatrixDesc wd = sh.args.loadWeight();
                    const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(wd);
                    decodePrefillB8ColsStride48Dynamic(
                        wd, meta_planes, step, col_base, tid >> 5, tid & 31,
                        sh.smem_b[stg], sh.b_meta.fp32.s0[stg], sh.b_meta.fp32.s1[stg],
                        sh.smem_emin_b[stg], sh.smem_qh_b[stg]);
                }

                if (step > 0)
                {
                    const int cur = (step - 1) & 1;
                    const int tid = localTid();
                    const int warp = tid >> 5;
                    const int lane = tid & 31;
                    const int warp_m = (bm == 16) ? 0 : ((bm == 32) ? (warp >> 2) : (warp >> 1));
                    const int warp_n = (bm == 16) ? warp : ((bm == 32) ? (warp & 3) : (warp & 1));
                    const int n_warp_base = warp_n * (nf_cnt * 8);
                    const int c_off0 = (lane & 3) * 2;
                    const int r0 = warp_m * 16 + (lane >> 2);
                    const int r1 = r0 + 8;

                    uint32_t a_frag[4];
                    load_ldmatrix_a_m16n8k32(a_frag, &sh.smem_a[cur][warp_m * 16][0], kStrideWords, lane);
                    const float sa0 = sh.smem_scale_a[cur][r0];
                    const float sa1 = sh.smem_scale_a[cur][r1];

                    if (eval_mode < 2u)
                    {
                        const int32_t stot0 = (eval_mode == 1u)
                            ? ((static_cast<int32_t>(sh.smem_sum_a[cur][0][r0]) + static_cast<int32_t>(sh.smem_sum_a[cur][1][r0])) +
                               (static_cast<int32_t>(sh.smem_sum_a[cur][2][r0]) + static_cast<int32_t>(sh.smem_sum_a[cur][3][r0])))
                            : 0;
                        const int32_t stot1 = (eval_mode == 1u)
                            ? ((static_cast<int32_t>(sh.smem_sum_a[cur][0][r1]) + static_cast<int32_t>(sh.smem_sum_a[cur][1][r1])) +
                               (static_cast<int32_t>(sh.smem_sum_a[cur][2][r1]) + static_cast<int32_t>(sh.smem_sum_a[cur][3][r1])))
                            : 0;
                        auto run_1mma = [&](int nf_idx, float (&ac)[4]) __attribute__((always_inline)) {
                            const int col_off = n_warp_base + nf_idx * 8;
                            const int c0 = col_off + c_off0;
                            const int c1 = c0 + 1;
                            uint32_t b_frag[2];
                            load_ldmatrix_b_m16n8k32(b_frag, &sh.smem_b[cur][col_off][0], kStrideWords, lane);
                            int32_t d[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(d, a_frag, b_frag);
                            const float ws0_0 = sh.b_meta.fp32.s0[cur][c0];
                            const float ws0_1 = sh.b_meta.fp32.s0[cur][c1];
                            float c_0 = device_native_quantised_contract::singleScaleBlock(d[0], ws0_0, sa0);
                            float c_1 = device_native_quantised_contract::singleScaleBlock(d[1], ws0_1, sa0);
                            float c_2 = device_native_quantised_contract::singleScaleBlock(d[2], ws0_0, sa1);
                            float c_3 = device_native_quantised_contract::singleScaleBlock(d[3], ws0_1, sa1);
                            if (eval_mode == 1u)
                            {
                                const float ws1_0 = sh.b_meta.fp32.s1[cur][c0];
                                const float ws1_1 = sh.b_meta.fp32.s1[cur][c1];
                                c_0 = device_native_quantised_contract::accumulate(c_0, device_native_quantised_contract::singleScaleCorrection(stot0, ws1_0, sa0));
                                c_1 = device_native_quantised_contract::accumulate(c_1, device_native_quantised_contract::singleScaleCorrection(stot0, ws1_1, sa0));
                                c_2 = device_native_quantised_contract::accumulate(c_2, device_native_quantised_contract::singleScaleCorrection(stot1, ws1_0, sa1));
                                c_3 = device_native_quantised_contract::accumulate(c_3, device_native_quantised_contract::singleScaleCorrection(stot1, ws1_1, sa1));
                            }
                            ac[0] = __fadd_rn(ac[0], c_0);
                            ac[1] = __fadd_rn(ac[1], c_1);
                            ac[2] = __fadd_rn(ac[2], c_2);
                            ac[3] = __fadd_rn(ac[3], c_3);
                            asm volatile("" : "+f"(ac[0]), "+f"(ac[1]), "+f"(ac[2]), "+f"(ac[3]));
                        };
                        run_1mma(0, acc0);
                        if (nf_cnt >= 2) run_1mma(1, acc1);
                        if (nf_cnt >= 4) { run_1mma(2, acc2); run_1mma(3, acc3); }
                    }
                    else
                    {
                        const bool need_sums = (eval_mode >= 3u);
                        auto run_2mma = [&](int nf_idx, float (&ac)[4]) __attribute__((always_inline)) {
                            const int col_off = n_warp_base + nf_idx * 8;
                            const int c0 = col_off + c_off0;
                            const int c1 = c0 + 1;
                            uint32_t b_frag[2];
                            load_ldmatrix_b_m16n8k32(b_frag, &sh.smem_b[cur][col_off][0], kStrideWords, lane);
                            int32_t d_lo[4] = {0, 0, 0, 0};
                            int32_t d_hi[4] = {0, 0, 0, 0};
                            const uint32_t b_lo[2] = {b_frag[0], 0u};
                            const uint32_t b_hi[2] = {0u, b_frag[1]};
                            mma_m16n8k32_s8(d_lo, a_frag, b_lo);
                            mma_m16n8k32_s8(d_hi, a_frag, b_hi);
                            auto ev = [&](int e, int rr, int cc, float sa) __attribute__((always_inline)) -> float {
                                const float ws0 = sh.b_meta.fp32.s0[cur][cc];
                                const float ws1 = sh.b_meta.fp32.s1[cur][cc];
                                const uint32_t em = (eval_mode == 3u) ? sh.smem_emin_b[cur][cc] : 0u;
                                const uint16_t qh = (eval_mode == 4u) ? sh.smem_qh_b[cur][cc] : uint16_t{0};
                                const int32_t sg0 = need_sums ? static_cast<int32_t>(sh.smem_sum_a[cur][0][rr]) : 0;
                                const int32_t sg1 = need_sums ? static_cast<int32_t>(sh.smem_sum_a[cur][1][rr]) : 0;
                                const int32_t sg2 = need_sums ? static_cast<int32_t>(sh.smem_sum_a[cur][2][rr]) : 0;
                                const int32_t sg3 = need_sums ? static_cast<int32_t>(sh.smem_sum_a[cur][3][rr]) : 0;
                                return evalPrefillContribByMode5(eval_mode, d_lo[e], d_hi[e], sa, ws0, ws1, em, qh, sg0, sg1, sg2, sg3);
                            };
                            ac[0] = __fadd_rn(ac[0], ev(0, r0, c0, sa0));
                            ac[1] = __fadd_rn(ac[1], ev(1, r0, c1, sa0));
                            ac[2] = __fadd_rn(ac[2], ev(2, r1, c0, sa1));
                            ac[3] = __fadd_rn(ac[3], ev(3, r1, c1, sa1));
                            asm volatile("" : "+f"(ac[0]), "+f"(ac[1]), "+f"(ac[2]), "+f"(ac[3]));
                        };
                        run_2mma(0, acc0);
                        if (nf_cnt >= 2) run_2mma(1, acc1);
                        if (nf_cnt >= 4) { run_2mma(2, acc2); run_2mma(3, acc3); }
                    }
                }

                if (step < blocks)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            {
                const PrefillEpilogueKind ep_kind = static_cast<PrefillEpilogueKind>(sh.loop_state[0]);
                const int tid = localTid();
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const int warp_m = (bm == 16) ? 0 : ((bm == 32) ? (warp >> 2) : (warp >> 1));
                const int warp_n = (bm == 16) ? warp : ((bm == 32) ? (warp & 3) : (warp & 1));
                const int n_warp_base = warp_n * (nf_cnt * 8);
                const int c_off0 = (lane & 3) * 2;
                const int r0 = warp_m * 16 + (lane >> 2);
                const int gr0 = sh.loop_state[4] + r0;
                const int gr1 = gr0 + 8;
                const int col_base = sh.loop_state[5];
                const int M = sh.args.M;
                const int N = sh.args.w_n;
                auto store_nf = [&](int nf_idx, const float (&ac)[4]) __attribute__((always_inline)) {
                    const int gc0 = col_base + n_warp_base + nf_idx * 8 + c_off0;
                    const int gc1 = gc0 + 1;
                    if (gr0 < M)
                    {
                        if (gc0 < N) storePrefillImmaElemRuntime(ep_kind, sh.args, gr0, gc0, ac[0]);
                        if (gc1 < N) storePrefillImmaElemRuntime(ep_kind, sh.args, gr0, gc1, ac[1]);
                    }
                    if (gr1 < M)
                    {
                        if (gc0 < N) storePrefillImmaElemRuntime(ep_kind, sh.args, gr1, gc0, ac[2]);
                        if (gc1 < N) storePrefillImmaElemRuntime(ep_kind, sh.args, gr1, gc1, ac[3]);
                    }
                };
                store_nf(0, acc0);
                if (nf_cnt >= 2)
                    store_nf(1, acc1);
                if (nf_cnt >= 4)
                {
                    store_nf(2, acc2);
                    store_nf(3, acc3);
                }
            }
            __syncthreads();
            if (localTid() == 0)
                sh.loop_state[3] += sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Single-body runtime 19-codebook IMMA GEMM for guarded GeneralCompat prefill.
     *
     * Stages arguments into SMEM once and invokes the single 1-pointer-ABI `__noinline__`
     * double-buffered adaptive-BM Tensor-Core engine (`dispatchImmaGemmAll19Body`).
     */
    template <class Epilogue, int CallerTag = 0>
    __device__ __forceinline__ void dispatchImmaGemmAll19(
        PrefillImmaShared &sh,
        const int8_t *__restrict__ A_codes,
        const float *__restrict__ A_scales,
        const int16_t *__restrict__ A_sub_sums,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        int tile_start,
        int tile_stride,
        const Epilogue &epilogue,
        int tile_end = 0x3fffffff)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (Epilogue::kKind == PrefillEpilogueKind::DirectStore)
        {
            if (w.codebook_id == 19u && w.n == 4 && epilogue.ld == 4 && tile_end == 0x3fffffff)
            {
                persistentQ8HCInjection(A_codes, A_scales, w, M, epilogue.dst, tile_start, tile_stride);
                return;
            }
        }
        if (localTid() == 0)
        {
            sh.args.A_codes = A_codes;
            sh.args.A_scales = A_scales;
            sh.args.A_sub_sums = A_sub_sums;
            sh.args.setWeight(w);
            sh.args.M = M;
            sh.args.tile_start = tile_start;
            sh.args.tile_stride = tile_stride;
            sh.args.tile_end = tile_end;
            epilogue.fillArgs(sh.args);
            sh.loop_state[0] = static_cast<int>(Epilogue::kKind);
        }
        __syncthreads();
        dispatchImmaGemmAll19Body<CallerTag>(sh);
#endif
    }

    /**
     * @brief Single-argument __noinline__ Two-Term Q8 IMMA body (HC Up: primary + residual, 1 weight read).
     *
     * Reads all arguments from `sh.base.args` (1 pointer register ABI -> 0B stack frame, 0B spills).
     */
    template <uint8_t CodebookId>
    static __device__ __forceinline__ void persistentTwoTermImmaGemmBody(PrefillTwoTermImmaShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        using Traits = CodebookTraits<CodebookId>;
        constexpr bool kDualScale = Traits::is_dual_scale;
        constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;
        static_assert(!kNeedsSums,
            "persistentTwoTermImmaGemmBody is for symmetric HC Up codebooks; asymmetric codebooks use 2-pass dispatchImmaGemmAll19");
        constexpr int kStrideWords = 12;

        const int8_t *__restrict__ prim_codes = sh.base.args.A_codes;
        const float *__restrict__ prim_scales = sh.base.args.A_scales;
        const int8_t *__restrict__ res_codes = sh.base.args.B_res_codes;
        const float *__restrict__ res_scales = sh.base.args.B_res_scales;
        const DeviceNativeQuantisedMatrixDesc w = sh.base.args.loadWeight();
        const int M = sh.base.args.M;

        const int N = w.n;
        const int blocks = w.blocks_per_row;
        const int K = blocks * 32;
        if (M <= 0 || N <= 0 || blocks <= 0)
            return;

        const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);
        const int tiles_m = (M + 63) / 64;
        const int tiles_n = (N + 63) / 64;
        const int tile_start = const_cast<const volatile int &>(sh.base.args.tile_start);

        const int tid = localTid();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int warp_m = warp >> 1;
        const int warp_n = warp & 1;

        auto load_stage = [&](int stage, int row_base, int col_base, int blk) {
            if (tid < 128)
            {
                const int r = tid >> 1;
                const int half = tid & 1;
                const int g_row = row_base + r;
                const bool valid_r = g_row < M;
                const std::size_t off = static_cast<std::size_t>(g_row) * K + blk * 32 + half * 16;
                cp_async_cg_16_zfill_128(&sh.base.smem_a[stage][r][half * 4], valid_r ? (prim_codes + off) : prim_codes, valid_r ? 16 : 0);
                cp_async_cg_16_zfill_128(&sh.smem_a_res[stage][r][half * 4], valid_r ? (res_codes + off) : res_codes, valid_r ? 16 : 0);
                if (half == 0)
                {
                    const std::size_t soff = static_cast<std::size_t>(g_row) * blocks + blk;
                    cp_async_ca_4_zfill(&sh.base.smem_scale_a[stage][r], valid_r ? (prim_scales + soff) : prim_scales, valid_r ? 4 : 0);
                    cp_async_ca_4_zfill(&sh.smem_scale_res[stage][r], valid_r ? (res_scales + soff) : res_scales, valid_r ? 4 : 0);
                }
            }
            if constexpr (CodebookId == 19)
            {
                if (tid >= 128)
                {
                    const int c = (tid - 128) >> 1;
                    const int half = tid & 1;
                    const int g_col = col_base + c;
                    const bool valid_c = g_col < N;
                    const std::size_t elem = static_cast<std::size_t>(blk) * N + g_col;
                    cp_async_cg_16_zfill_128(
                        &sh.base.smem_b[stage][c][half * 4],
                        valid_c ? (w.payload + elem * 32u + half * 16u) : w.payload,
                        valid_c ? 16 : 0);
                    if (tid < 136)
                    {
                        const int q = tid - 128;
                        const uint16_t *wsc = static_cast<const uint16_t *>(w.scales);
                        const bool sc_ok = ((N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(wsc) & 15u) == 0u);
                        if (sc_ok && col_base + q * 8 + 7 < N)
                        {
                            cp_async_cg_16_zfill_128(&sh.base.b_meta.raw.sc[stage][q * 8],
                                wsc + static_cast<std::size_t>(blk) * N + col_base + q * 8, 16);
                        }
                        else
                        {
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                            {
                                const int gcj = col_base + q * 8 + j;
                                sh.base.b_meta.raw.sc[stage][q * 8 + j] = (gcj < N)
                                    ? __ldg(wsc + static_cast<std::size_t>(blk) * N + gcj) : uint16_t{0};
                            }
                        }
                    }
                }
            }
            else
            {
                decodePrefillB8ColsStride48<CodebookId, true>(
                    w, meta_planes, blk, col_base, warp, lane,
                    sh.base.smem_b[stage], sh.base.b_meta.fp32.s0[stage], sh.base.b_meta.fp32.s1[stage],
                    nullptr, nullptr, sh.base.smem_emin_b[stage], sh.base.smem_qh_b[stage]);
            }
            cp_async_commit();
        };

        const int r0_local = warp_m * 16 + (lane >> 2);
        const int r1_local = r0_local + 8;
        const int c_off0 = (lane & 3) * 2;
        const int c_off1 = c_off0 + 1;

        if constexpr (kDualScale)
        {
            // Dual-scale symmetric HC Up (e.g. Q6_K): single-buffered 2-pass (primary then residual)
            // keeps only 16 accumulators + 1 decodePrefillB8ColsStride48 call site -> 0B spills & compact .text!
            for (int tile = tile_start;
                 tile < min(tiles_m * tiles_n, const_cast<const volatile int &>(sh.base.args.tile_end));
                 tile += const_cast<const volatile int &>(sh.base.args.tile_stride))
            {
                const int tm = tile / tiles_n;
                const int tn = tile - tm * tiles_n;
                const int row_base = tm * 64;
                const int col_base = tn * 64;

#pragma unroll 1
                for (int term = 0; term < 2; ++term)
                {
                    float sum[4][4] = {};
#pragma unroll 1
                    for (int blk = 0; blk < blocks; ++blk)
                    {
                        if (tid < 128)
                        {
                            const int8_t *__restrict__ t_codes = (term == 0) ? sh.base.args.A_codes : sh.base.args.B_res_codes;
                            const float *__restrict__ t_scales = (term == 0) ? sh.base.args.A_scales : sh.base.args.B_res_scales;
                            const int r = tid >> 1;
                            const int half = tid & 1;
                            const int g_row = row_base + r;
                            const bool valid_r = g_row < M;
                            const std::size_t off = static_cast<std::size_t>(g_row) * K + blk * 32 + half * 16;
                            cp_async_cg_16_zfill_128(&sh.base.smem_a[0][r][half * 4],
                                valid_r ? (t_codes + off) : t_codes, valid_r ? 16 : 0);
                            if (half == 0)
                            {
                                const std::size_t soff = static_cast<std::size_t>(g_row) * blocks + blk;
                                cp_async_ca_4_zfill(&sh.base.smem_scale_a[0][r],
                                    valid_r ? (t_scales + soff) : t_scales, valid_r ? 4 : 0);
                            }
                        }
                        decodePrefillB8ColsStride48<CodebookId, true>(
                            w, meta_planes, blk, col_base, warp, lane,
                            sh.base.smem_b[0], sh.base.b_meta.fp32.s0[0], sh.base.b_meta.fp32.s1[0],
                            nullptr, nullptr, sh.base.smem_emin_b[0], sh.base.smem_qh_b[0]);
                        cp_async_commit();
                        cp_async_wait<0>();
                        __syncthreads();

                        uint32_t a_frag[4];
                        load_ldmatrix_a_m16n8k32(a_frag, &sh.base.smem_a[0][warp_m * 16][0], kStrideWords, lane);
                        const float sa0 = sh.base.smem_scale_a[0][r0_local];
                        const float sa1 = sh.base.smem_scale_a[0][r1_local];

#pragma unroll
                        for (int nf = 0; nf < 4; ++nf)
                        {
                            const int col_off = warp_n * 32 + nf * 8;
                            uint32_t b_frag[2];
                            load_ldmatrix_b_m16n8k32(b_frag, &sh.base.smem_b[0][col_off][0], kStrideWords, lane);
                            const int c0 = col_off + c_off0;
                            const int c1 = col_off + c_off1;
                            const float ws0_0 = sh.base.b_meta.fp32.s0[0][c0];
                            const float ws0_1 = sh.base.b_meta.fp32.s0[0][c1];
                            const float ws1_0 = sh.base.b_meta.fp32.s1[0][c0];
                            const float ws1_1 = sh.base.b_meta.fp32.s1[0][c1];
                            int32_t d_lo[4] = {0, 0, 0, 0}, d_hi[4] = {0, 0, 0, 0};
                            const uint32_t b_lo[2] = {b_frag[0], 0u};
                            const uint32_t b_hi[2] = {0u, b_frag[1]};
                            mma_m16n8k32_s8(d_lo, a_frag, b_lo);
                            mma_m16n8k32_s8(d_hi, a_frag, b_hi);
                            sum[nf][0] = __fadd_rn(sum[nf][0], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[0], d_hi[0], sa0, ws0_0, ws1_0, 0u, 0,0,0,0u,0,0,0,0));
                            sum[nf][1] = __fadd_rn(sum[nf][1], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[1], d_hi[1], sa0, ws0_1, ws1_1, 0u, 0,0,0,0u,0,0,0,0));
                            sum[nf][2] = __fadd_rn(sum[nf][2], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[2], d_hi[2], sa1, ws0_0, ws1_0, 0u, 0,0,0,0u,0,0,0,0));
                            sum[nf][3] = __fadd_rn(sum[nf][3], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[3], d_hi[3], sa1, ws0_1, ws1_1, 0u, 0,0,0,0u,0,0,0,0));
                            asm volatile("" : "+f"(sum[nf][0]), "+f"(sum[nf][1]), "+f"(sum[nf][2]), "+f"(sum[nf][3]));
                        }
                        __syncthreads();
                    }

                    float *__restrict__ out = reinterpret_cast<float *>(
                        const_cast<void *>(reinterpret_cast<void *const volatile &>(sh.base.args.ep_ptr0)));
                    const int gr0 = row_base + r0_local;
                    const int gr1 = row_base + r1_local;
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
                    {
                        const int gc0 = col_base + warp_n * 32 + nf * 8 + c_off0;
                        auto write_cell = [&](int gr, int gc, float sv) __attribute__((always_inline)) {
                            if (gr < M && gc < N)
                            {
                                const std::size_t idx = static_cast<std::size_t>(gr) * N + gc;
                                if (term == 0)
                                    out[idx] = sv;
                                else
                                    stcs_f32(out + idx, device_fp32_contract::add(out[idx], sv));
                            }
                        };
                        write_cell(gr0, gc0,     sum[nf][0]);
                        write_cell(gr0, gc0 + 1, sum[nf][1]);
                        write_cell(gr1, gc0,     sum[nf][2]);
                        write_cell(gr1, gc0 + 1, sum[nf][3]);
                    }
                    __syncthreads();
                }
            }
        }
        else
        {
        for (int tile = tile_start;
             tile < min(tiles_m * tiles_n, const_cast<const volatile int &>(sh.base.args.tile_end));
             tile += const_cast<const volatile int &>(sh.base.args.tile_stride))
        {
            const int tm = tile / tiles_n;
            const int tn = tile - tm * tiles_n;
            const int row_base = tm * 64;
            const int col_base = tn * 64;

            float sum0[4][4] = {};
            float sum1[4][4] = {};
            load_stage(0, row_base, col_base, 0);
            cp_async_wait<0>();
            __syncthreads();

#pragma unroll 1
            for (int blk = 0; blk < blocks; ++blk)
            {
                const int cur = blk & 1;
                const int nxt = cur ^ 1;
                if (blk + 1 < blocks)
                    load_stage(nxt, row_base, col_base, blk + 1);

                // Hoist BOTH primary & residual A fragments + scales ONCE outside nf=0..3 (4x fewer LDSM.x4!)
                uint32_t a0[4], a1[4];
                load_ldmatrix_a_m16n8k32(a0, &sh.base.smem_a[cur][warp_m * 16][0], kStrideWords, lane);
                load_ldmatrix_a_m16n8k32(a1, &sh.smem_a_res[cur][warp_m * 16][0], kStrideWords, lane);
                const float sa0 = sh.base.smem_scale_a[cur][r0_local];
                const float sa1 = sh.base.smem_scale_a[cur][r1_local];
                const float sr0 = sh.smem_scale_res[cur][r0_local];
                const float sr1 = sh.smem_scale_res[cur][r1_local];

#pragma unroll
                for (int nf = 0; nf < 4; ++nf)
                {
                    const int col_off = warp_n * 32 + nf * 8;
                    uint32_t b_frag[2];
                    load_ldmatrix_b_m16n8k32(b_frag, &sh.base.smem_b[cur][col_off][0], kStrideWords, lane);
                    const int c0 = col_off + c_off0;
                    const int c1 = col_off + c_off1;
                    const float ws0_0 = (CodebookId == 19)
                        ? __half2float(__ushort_as_half(sh.base.b_meta.raw.sc[cur][c0]))
                        : sh.base.b_meta.fp32.s0[cur][c0];
                    const float ws0_1 = (CodebookId == 19)
                        ? __half2float(__ushort_as_half(sh.base.b_meta.raw.sc[cur][c1]))
                        : sh.base.b_meta.fp32.s0[cur][c1];

                    // Term 0 (primary)
                    {
                        int32_t d_lo[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(d_lo, a0, b_frag);
                        if constexpr (CodebookId == 19)
                        {
                            sum0[nf][0] = __fadd_rn(sum0[nf][0], device_native_quantised_contract::singleScaleBlock(d_lo[0], ws0_0, sa0));
                            sum0[nf][1] = __fadd_rn(sum0[nf][1], device_native_quantised_contract::singleScaleBlock(d_lo[1], ws0_1, sa0));
                            sum0[nf][2] = __fadd_rn(sum0[nf][2], device_native_quantised_contract::singleScaleBlock(d_lo[2], ws0_0, sa1));
                            sum0[nf][3] = __fadd_rn(sum0[nf][3], device_native_quantised_contract::singleScaleBlock(d_lo[3], ws0_1, sa1));
                        }
                        else
                        {
                            sum0[nf][0] = __fadd_rn(sum0[nf][0], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[0], 0, sa0, ws0_0, 0.0f, 0u, 0,0,0,0u,0,0,0,0));
                            sum0[nf][1] = __fadd_rn(sum0[nf][1], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[1], 0, sa0, ws0_1, 0.0f, 0u, 0,0,0,0u,0,0,0,0));
                            sum0[nf][2] = __fadd_rn(sum0[nf][2], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[2], 0, sa1, ws0_0, 0.0f, 0u, 0,0,0,0u,0,0,0,0));
                            sum0[nf][3] = __fadd_rn(sum0[nf][3], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[3], 0, sa1, ws0_1, 0.0f, 0u, 0,0,0,0u,0,0,0,0));
                        }
                    }

                    // Term 1 (residual)
                    {
                        int32_t d_lo[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(d_lo, a1, b_frag);
                        if constexpr (CodebookId == 19)
                        {
                            sum1[nf][0] = __fadd_rn(sum1[nf][0], device_native_quantised_contract::singleScaleBlock(d_lo[0], ws0_0, sr0));
                            sum1[nf][1] = __fadd_rn(sum1[nf][1], device_native_quantised_contract::singleScaleBlock(d_lo[1], ws0_1, sr0));
                            sum1[nf][2] = __fadd_rn(sum1[nf][2], device_native_quantised_contract::singleScaleBlock(d_lo[2], ws0_0, sr1));
                            sum1[nf][3] = __fadd_rn(sum1[nf][3], device_native_quantised_contract::singleScaleBlock(d_lo[3], ws0_1, sr1));
                        }
                        else
                        {
                            sum1[nf][0] = __fadd_rn(sum1[nf][0], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[0], 0, sr0, ws0_0, 0.0f, 0u, 0,0,0,0u,0,0,0,0));
                            sum1[nf][1] = __fadd_rn(sum1[nf][1], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[1], 0, sr0, ws0_1, 0.0f, 0u, 0,0,0,0u,0,0,0,0));
                            sum1[nf][2] = __fadd_rn(sum1[nf][2], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[2], 0, sr1, ws0_0, 0.0f, 0u, 0,0,0,0u,0,0,0,0));
                            sum1[nf][3] = __fadd_rn(sum1[nf][3], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[3], 0, sr1, ws0_1, 0.0f, 0u, 0,0,0,0u,0,0,0,0));
                        }
                    }
                    asm volatile("" : "+f"(sum0[nf][0]), "+f"(sum0[nf][1]), "+f"(sum0[nf][2]), "+f"(sum0[nf][3]),
                                      "+f"(sum1[nf][0]), "+f"(sum1[nf][1]), "+f"(sum1[nf][2]), "+f"(sum1[nf][3]));
                }

                if (blk + 1 < blocks)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Streaming float2 stores keep 21 MB read_logits_out from evicting 3.5 MB hc_up weights from L2!
            // Re-read `out` from SMEM after the K-loop so it holds 0 live registers across 32 FP32 accumulators.
            float *__restrict__ out = reinterpret_cast<float *>(
                const_cast<void *>(reinterpret_cast<void *const volatile &>(sh.base.args.ep_ptr0)));
            const int gr0 = row_base + r0_local;
            const int gr1 = row_base + r1_local;
#pragma unroll
            for (int nf = 0; nf < 4; ++nf)
            {
                const int gc0 = col_base + warp_n * 32 + nf * 8 + c_off0;
                const float v00 = device_fp32_contract::add(sum0[nf][0], sum1[nf][0]);
                const float v01 = device_fp32_contract::add(sum0[nf][1], sum1[nf][1]);
                const float v10 = device_fp32_contract::add(sum0[nf][2], sum1[nf][2]);
                const float v11 = device_fp32_contract::add(sum0[nf][3], sum1[nf][3]);
                if (((N & 1) == 0) && gc0 + 1 < N)
                {
                    if (gr0 < M) stcs_f2(out + static_cast<std::size_t>(gr0) * N + gc0, v00, v01);
                    if (gr1 < M) stcs_f2(out + static_cast<std::size_t>(gr1) * N + gc0, v10, v11);
                }
                else
                {
                    if (gr0 < M)
                    {
                        if (gc0 < N)     stcs_f32(out + static_cast<std::size_t>(gr0) * N + gc0, v00);
                        if (gc0 + 1 < N) stcs_f32(out + static_cast<std::size_t>(gr0) * N + gc0 + 1, v01);
                    }
                    if (gr1 < M)
                    {
                        if (gc0 < N)     stcs_f32(out + static_cast<std::size_t>(gr1) * N + gc0, v10);
                        if (gc0 + 1 < N) stcs_f32(out + static_cast<std::size_t>(gr1) * N + gc0 + 1, v11);
                    }
                }
            }
            __syncthreads();
        }
        }
#endif
    }

    /** @brief Stage SMEM args once and invoke 1-reg fused Two-Term Q8 IMMA GEMM (`Q8_0`/`Q4_0`/etc.). */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void persistentTwoTermImmaGemm(
        PrefillTwoTermImmaShared &sh,
        const int8_t *__restrict__ prim_codes,
        const float *__restrict__ prim_scales,
        const int8_t *__restrict__ res_codes,
        const float *__restrict__ res_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        float *__restrict__ out,
        int tile_start,
        int tile_stride)
    {
        if (localTid() == 0)
        {
            sh.base.args.A_codes = prim_codes;
            sh.base.args.A_scales = prim_scales;
            sh.base.args.A_sub_sums = nullptr;
            sh.base.args.B_res_codes = res_codes;
            sh.base.args.B_res_scales = res_scales;
            sh.base.args.setWeight(w);
            sh.base.args.M = M;
            sh.base.args.tile_start = tile_start;
            sh.base.args.tile_stride = tile_stride;
            sh.base.args.tile_end = 0x3fffffff;
            sh.base.args.ep_ptr0 = out;
            sh.base.args.ep_i0 = w.n;
        }
        __syncthreads();
        persistentTwoTermImmaGemmBody<CodebookId>(sh);
    }

    /**
     * @brief Runtime all-19-codebook Two-Term Q8 IMMA dispatcher for guarded GeneralCompat HC Up.
     *
     * Uses fused single-weight-read Two-Term IMMA for hot HC Up codebooks (`Q8_0`, `Q4_0`, `Q6_K`),
     * and exact 2-pass `DirectStore` + `AddStore` via `dispatchImmaGemmAll19` for all other 16
     * codebooks (preserving exact `add(sum0, sum1)` math with 0B spills & zero .text bloat!).
     */
    __device__ __forceinline__ void dispatchTwoTermImmaGemmAll19(
        PrefillTwoTermImmaShared &sh,
        const int8_t *__restrict__ prim_codes,
        const float *__restrict__ prim_scales,
        const int8_t *__restrict__ res_codes,
        const float *__restrict__ res_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        float *__restrict__ out,
        int tile_start,
        int tile_stride)
    {
        if (w.codebook_id == 19u)
        {
            persistentTwoTermImmaGemm<19>(sh, prim_codes, prim_scales, res_codes, res_scales, w, M, out, tile_start, tile_stride);
        }
        else if (w.codebook_id == 4u)
        {
            persistentTwoTermImmaGemm<4>(sh, prim_codes, prim_scales, res_codes, res_scales, w, M, out, tile_start, tile_stride);
        }
        else
        {
            dispatchImmaGemmAll19(sh.base, prim_codes, prim_scales, nullptr, w, M, tile_start, tile_stride, DirectStoreEpilogue{out, w.n});
            dispatchImmaGemmAll19(sh.base, res_codes, res_scales, nullptr, w, M, tile_start, tile_stride, AddStoreEpilogue{out, w.n});
        }
    }

    /**
     * @brief Persistent floating-point (FP16/BF16/FP32) linear projection [M, K] x [N, K]^T -> [M, N].
     *
     * Used for alpha/beta controls, qsa_key/qsa_query indexer projections, HC injection, and MoE router.
     * On sm_80+ for `M >= 16 && N >= 16 && K >= 64`:
     *  - Double-buffered `cp.async` 2/3-term FP32-exact TF32 (`BM=32, BN=64, BK=16`) when `tiles >= 64`
     *  - Double-buffered `cp.async` Small-Tile 2-K-warp TF32 (`BM=16, BN=32, BK=16`) for small `M`/`N`
     *    (e.g. M=83 Router -> 96 tiles, M=512 GDN w_a/w_b -> 32 tiles, QSA indexer -> 10x faster!).
     */
    template <bool EnableLargeTF32 = true>
    __device__ __forceinline__ void persistentFloatingProjection(
        const float *__restrict__ x,
        const PrefillMatrixOperand &w,
        float *__restrict__ out,
        int M,
        int cta_id,
        int num_ctas,
        PrefillImmaShared *sh_opt = nullptr)
    {
        if (w.encoding == WeightEncoding::Absent || w.n <= 0 || w.k <= 0 || M <= 0)
            return;
        const int N = w.n;
        const int K = w.k;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (sh_opt != nullptr && M >= 16 && N >= 16 && K >= 64)
        {
            using namespace ::llaminar2::cuda::prefill;
            static_assert(offsetof(PrefillImmaShared, args) >= 15360u,
                "PrefillImmaShared must fit double-buffered TF32 tiles before args");
            constexpr int BK = 16;
            constexpr int kStride = 20; // bank-conflict-free 80 B row stride (16B aligned for load_c=0,4,8,12)
            const int tid = localTid();
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int group_id = lane >> 2;
            const int tid_in_group = lane & 3;
            const int load_r = tid >> 2;      // 0..63
            const int load_c = (tid & 3) * 4; // 0, 4, 8, 12
            const bool x_aligned16 = ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);
            const bool w_aligned16 = ((reinterpret_cast<std::uintptr_t>(w.floating_weights) & 15u) == 0u);
            const bool k_aligned4 = ((K & 3) == 0);
            const bool w_is_fp32 = (w.encoding == WeightEncoding::FP32);
            const int tiles_32x64 = ((M + 31) / 32) * ((N + 63) / 64);

            auto load_a_row = [&](float *dst4, int gr, int gk, bool full4) __attribute__((always_inline)) {
                if (gr < M && full4 && x_aligned16)
                {
                    cp_async_cg_16_zfill_128(dst4, x + static_cast<std::size_t>(gr) * K + gk, 16);
                }
                else if (gr >= M)
                {
                    cp_async_cg_16_zfill_128(dst4, x, 0);
                }
                else
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        dst4[j] = (gk + j < K) ? x[static_cast<std::size_t>(gr) * K + gk + j] : 0.0f;
                }
            };

            auto load_b_row = [&](float *dst4, int gc, int gk, bool full4) __attribute__((always_inline)) {
                if (w_is_fp32 && full4 && w_aligned16)
                {
                    if (gc < N)
                        cp_async_cg_16_zfill_128(
                            dst4, static_cast<const float *>(w.floating_weights) + static_cast<std::size_t>(gc) * K + gk, 16);
                    else
                        cp_async_cg_16_zfill_128(dst4, w.floating_weights, 0);
                }
                else if (gc < N && full4)
                {
                    if (w.encoding == WeightEncoding::BF16)
                    {
                        const uint2 w2 = __ldg(reinterpret_cast<const uint2 *>(
                            static_cast<const uint16_t *>(w.floating_weights) + static_cast<std::size_t>(gc) * K + gk));
                        dst4[0] = __uint_as_float((w2.x & 0xffffu) << 16);
                        dst4[1] = __uint_as_float(w2.x & 0xffff0000u);
                        dst4[2] = __uint_as_float((w2.y & 0xffffu) << 16);
                        dst4[3] = __uint_as_float(w2.y & 0xffff0000u);
                    }
                    else
                    {
                        const uint2 w2 = __ldg(reinterpret_cast<const uint2 *>(
                            static_cast<const uint16_t *>(w.floating_weights) + static_cast<std::size_t>(gc) * K + gk));
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.x));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.y));
                        dst4[0] = f0.x; dst4[1] = f0.y; dst4[2] = f1.x; dst4[3] = f1.y;
                    }
                }
                else
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        dst4[j] = (gc < N && gk + j < K)
                            ? loadFloatingWeightElem(w.encoding, w.floating_weights, static_cast<std::size_t>(gc) * K + gk + j)
                            : 0.0f;
                }
            };

            auto mma_tf32_k8 = [&](float (&acc4)[4], const float (*sa_cur)[kStride], const float (*sb_cur)[kStride],
                                   int mr, int nc, int ks) __attribute__((always_inline)) {
                const float fa[4] = {
                    sa_cur[mr][ks + tid_in_group],
                    sa_cur[mr + 8][ks + tid_in_group],
                    sa_cur[mr][ks + tid_in_group + 4],
                    sa_cur[mr + 8][ks + tid_in_group + 4]
                };
                uint32_t a_hi[4], a_lo[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                {
                    uint32_t hi_u, lo_u;
                    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(hi_u) : "f"(fa[e]));
                    const float rem = fa[e] - __uint_as_float(hi_u);
                    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(lo_u) : "f"(rem));
                    a_hi[e] = hi_u;
                    a_lo[e] = lo_u;
                }
                const float fb0 = sb_cur[nc][ks + tid_in_group];
                const float fb1 = sb_cur[nc][ks + tid_in_group + 4];
                uint32_t b_hi0, b_hi1;
                asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b_hi0) : "f"(fb0));
                asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b_hi1) : "f"(fb1));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc4[0]), "+f"(acc4[1]), "+f"(acc4[2]), "+f"(acc4[3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_hi0), "r"(b_hi1));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc4[0]), "+f"(acc4[1]), "+f"(acc4[2]), "+f"(acc4[3])
                    : "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_lo[2]), "r"(a_lo[3]), "r"(b_hi0), "r"(b_hi1));
                if (w_is_fp32)
                {
                    uint32_t b_lo0, b_lo1;
                    const float rb0 = fb0 - __uint_as_float(b_hi0);
                    const float rb1 = fb1 - __uint_as_float(b_hi1);
                    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b_lo0) : "f"(rb0));
                    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b_lo1) : "f"(rb1));
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc4[0]), "+f"(acc4[1]), "+f"(acc4[2]), "+f"(acc4[3])
                        : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_lo0), "r"(b_lo1));
                }
            };

            auto *raw_smem = reinterpret_cast<uint8_t *>(sh_opt->smem_a);

            // Fast zero-stall cp.async 2-term exact BF16 Tensor Core (163/2 = 81.5 TFLOPS, 2.03x faster Router & w_a/w_b!)
            // Fits completely inside 15,872 B pre-args storage:
            //   Large (BM=32, BN=64, BK=16, 2x4 warps): s_a[2][32][20]=5120B + s_b[2][64][24]=6144B = 11,264 B!
            //   Small (BM=16, BN=32, BK=32, 2 K-warps x 1x4): s_a[2][16][36]=4608B + s_b[2][32][40]=5120B = 9,728 B!
            if (w.encoding == WeightEncoding::BF16 && x_aligned16 && w_aligned16 && ((K & 31) == 0))
            {
                const auto *w_bf16 = static_cast<const uint16_t *>(w.floating_weights);
                auto split_pair = [](float f0, float f1, uint32_t &hi, uint32_t &lo) __attribute__((always_inline)) {
                    const __nv_bfloat16 h0 = __float2bfloat16_rn(f0), h1 = __float2bfloat16_rn(f1);
                    const __nv_bfloat16 l0 = __float2bfloat16_rn(f0 - __bfloat162float(h0));
                    const __nv_bfloat16 l1 = __float2bfloat16_rn(f1 - __bfloat162float(h1));
                    hi = __bfloat16_as_ushort(h0) | (static_cast<uint32_t>(__bfloat16_as_ushort(h1)) << 16);
                    lo = __bfloat16_as_ushort(l0) | (static_cast<uint32_t>(__bfloat16_as_ushort(l1)) << 16);
                };

                if constexpr (EnableLargeTF32)
                if (tiles_32x64 >= 64)
                {
                    auto *s_a = reinterpret_cast<float    (*)[32][20]>(raw_smem);
                    auto *s_b = reinterpret_cast<uint16_t (*)[64][24]>(raw_smem + 5120u);
                    const int tn_cnt = (N + 63) / 64;
                    const int wm = warp >> 2, wn = warp & 3;
                    const int r0 = wm * 16 + group_id, r1 = r0 + 8;
                    const int k_base = tid_in_group * 2;
                    const int k_iters = K / 16;

                    auto issue16 = [&](int stg, int rb, int cb, int k0) {
                        if (tid < 128)
                        {
                            const int r = tid >> 2, q = tid & 3, gr = rb + r;
                            const bool vr = gr < M;
                            cp_async_cg_16_zfill_128(&s_a[stg][r][q * 4], vr ? (x + static_cast<std::size_t>(gr) * K + k0 + q * 4) : x, vr ? 16 : 0);
                        }
                        else
                        {
                            const int b_id = tid - 128;
                            const int c = b_id >> 1, h = b_id & 1, gc = cb + c;
                            const bool vc = gc < N;
                            cp_async_cg_16_zfill_128(&s_b[stg][c][h * 8], vc ? (w_bf16 + static_cast<std::size_t>(gc) * K + k0 + h * 8) : w_bf16, vc ? 16 : 0);
                        }
                        cp_async_commit();
                    };

#pragma unroll 1
                    for (int tile = cta_id; tile < tiles_32x64; tile += num_ctas)
                    {
                        const int tm = tile / tn_cnt, tn = tile - tm * tn_cnt;
                        const int rb = tm * 32, cb = tn * 64;
                        float acc[2][4] = {};
                        issue16(0, rb, cb, 0);
                        cp_async_wait<0>();
                        __syncthreads();
#pragma unroll 1
                        for (int ki = 0; ki < k_iters; ++ki)
                        {
                            const int cur = ki & 1, nxt = cur ^ 1;
                            if (ki + 1 < k_iters) issue16(nxt, rb, cb, (ki + 1) * 16);
                            uint32_t ahi[4], alo[4];
                            split_pair(s_a[cur][r0][k_base],     s_a[cur][r0][k_base + 1], ahi[0], alo[0]);
                            split_pair(s_a[cur][r1][k_base],     s_a[cur][r1][k_base + 1], ahi[1], alo[1]);
                            split_pair(s_a[cur][r0][k_base + 8], s_a[cur][r0][k_base + 9], ahi[2], alo[2]);
                            split_pair(s_a[cur][r1][k_base + 8], s_a[cur][r1][k_base + 9], ahi[3], alo[3]);
#pragma unroll
                            for (int nf = 0; nf < 2; ++nf)
                            {
                                const int col_b = wn * 16 + nf * 8 + (lane & 7);
                                const int half_b = ((lane >> 3) & 1) * 8;
                                uint32_t bf[2];
                                const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[cur][col_b][half_b]));
                                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(bf[0]), "=r"(bf[1]) : "r"(pb));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                    : "+f"(acc[nf][0]), "+f"(acc[nf][1]), "+f"(acc[nf][2]), "+f"(acc[nf][3])
                                    : "r"(ahi[0]), "r"(ahi[1]), "r"(ahi[2]), "r"(ahi[3]), "r"(bf[0]), "r"(bf[1]));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                    : "+f"(acc[nf][0]), "+f"(acc[nf][1]), "+f"(acc[nf][2]), "+f"(acc[nf][3])
                                    : "r"(alo[0]), "r"(alo[1]), "r"(alo[2]), "r"(alo[3]), "r"(bf[0]), "r"(bf[1]));
                            }
                            if (ki + 1 < k_iters) { cp_async_wait<0>(); __syncthreads(); }
                        }
                        const int gr0 = rb + r0, gr1 = rb + r1;
                        const int lco = wn * 16 + tid_in_group * 2;
#pragma unroll
                        for (int nf = 0; nf < 2; ++nf)
                        {
                            const int gc0 = cb + lco + nf * 8;
                            if (gr0 < M)
                            {
                                if (gc0 < N)     out[static_cast<std::size_t>(gr0) * N + gc0]     = acc[nf][0];
                                if (gc0 + 1 < N) out[static_cast<std::size_t>(gr0) * N + gc0 + 1] = acc[nf][1];
                            }
                            if (gr1 < M)
                            {
                                if (gc0 < N)     out[static_cast<std::size_t>(gr1) * N + gc0]     = acc[nf][2];
                                if (gc0 + 1 < N) out[static_cast<std::size_t>(gr1) * N + gc0 + 1] = acc[nf][3];
                            }
                        }
                        __syncthreads();
                    }
                    return;
                }

                // Small-tile BF16 2-term exact TC: BM=16, BN=32, BK=32 (2 K-warps x 4 N-warps -> 9,728 B SMEM!)
                {
                    auto *s_a   = reinterpret_cast<float    (*)[16][36]>(raw_smem);
                    auto *s_b   = reinterpret_cast<uint16_t (*)[32][40]>(raw_smem + 4608u);
                    auto *s_red = reinterpret_cast<float    (*)[32]>(raw_smem + 9728u); // 2,048 B -> total 11,776 B <= 15,872 B!
                    const int tn_cnt = (N + 31) / 32;
                    const int total_sm = ((M + 15) / 16) * tn_cnt;
                    const int wk = warp >> 2, wn = warp & 3;
                    const int r0 = group_id, r1 = r0 + 8;
                    const int k_base = wk * 16 + tid_in_group * 2;
                    const int k_iters = K / 32;

                    auto issue32 = [&](int stg, int rb, int cb, int k0) {
                        if (tid < 128)
                        {
                            const int r = tid >> 3, q = tid & 7, gr = rb + r;
                            const bool vr = gr < M;
                            cp_async_cg_16_zfill_128(&s_a[stg][r][q * 4], vr ? (x + static_cast<std::size_t>(gr) * K + k0 + q * 4) : x, vr ? 16 : 0);
                        }
                        else
                        {
                            const int b_id = tid - 128;
                            const int c = b_id >> 2, q = b_id & 3, gc = cb + c;
                            const bool vc = gc < N;
                            cp_async_cg_16_zfill_128(&s_b[stg][c][q * 8], vc ? (w_bf16 + static_cast<std::size_t>(gc) * K + k0 + q * 8) : w_bf16, vc ? 16 : 0);
                        }
                        cp_async_commit();
                    };

#pragma unroll 1
                    for (int tile = cta_id; tile < total_sm; tile += num_ctas)
                    {
                        const int tm = tile / tn_cnt, tn = tile - tm * tn_cnt;
                        const int rb = tm * 16, cb = tn * 32;
                        float acc[4] = {};
                        issue32(0, rb, cb, 0);
                        cp_async_wait<0>();
                        __syncthreads();
#pragma unroll 1
                        for (int ki = 0; ki < k_iters; ++ki)
                        {
                            const int cur = ki & 1, nxt = cur ^ 1;
                            if (ki + 1 < k_iters) issue32(nxt, rb, cb, (ki + 1) * 32);
                            uint32_t ahi[4], alo[4];
                            split_pair(s_a[cur][r0][k_base],     s_a[cur][r0][k_base + 1], ahi[0], alo[0]);
                            split_pair(s_a[cur][r1][k_base],     s_a[cur][r1][k_base + 1], ahi[1], alo[1]);
                            split_pair(s_a[cur][r0][k_base + 8], s_a[cur][r0][k_base + 9], ahi[2], alo[2]);
                            split_pair(s_a[cur][r1][k_base + 8], s_a[cur][r1][k_base + 9], ahi[3], alo[3]);
                            const int col_b = wn * 8 + (lane & 7);
                            const int half_b = wk * 16 + ((lane >> 3) & 1) * 8;
                            uint32_t bf[2];
                            const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[cur][col_b][half_b]));
                            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(bf[0]), "=r"(bf[1]) : "r"(pb));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                                : "r"(ahi[0]), "r"(ahi[1]), "r"(ahi[2]), "r"(ahi[3]), "r"(bf[0]), "r"(bf[1]));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                                : "r"(alo[0]), "r"(alo[1]), "r"(alo[2]), "r"(alo[3]), "r"(bf[0]), "r"(bf[1]));
                            if (ki + 1 < k_iters) { cp_async_wait<0>(); __syncthreads(); }
                        }
                        const int lco = wn * 8 + tid_in_group * 2;
                        if (wk == 1)
                        {
                            s_red[r0][lco] = acc[0]; s_red[r0][lco + 1] = acc[1];
                            s_red[r1][lco] = acc[2]; s_red[r1][lco + 1] = acc[3];
                        }
                        __syncthreads();
                        if (wk == 0)
                        {
                            const int gr0 = rb + r0, gr1 = rb + r1, gc0 = cb + lco;
                            if (gr0 < M)
                            {
                                if (gc0 < N)     out[static_cast<std::size_t>(gr0) * N + gc0]     = acc[0] + s_red[r0][lco];
                                if (gc0 + 1 < N) out[static_cast<std::size_t>(gr0) * N + gc0 + 1] = acc[1] + s_red[r0][lco + 1];
                            }
                            if (gr1 < M)
                            {
                                if (gc0 < N)     out[static_cast<std::size_t>(gr1) * N + gc0]     = acc[2] + s_red[r1][lco];
                                if (gc0 + 1 < N) out[static_cast<std::size_t>(gr1) * N + gc0 + 1] = acc[3] + s_red[r1][lco + 1];
                            }
                        }
                        __syncthreads();
                    }
                    return;
                }
            }

            // Fast zero-stall cp.async 3-term BF16 Tensor Core for F32 Router (163 TFLOPS!)
            // Large (tiles_32x64 >= 64 -> M >= 256): BM=32, BN=64, BK=16 (15,360 B SMEM)
            // Small (M < 256, e.g. M=83 -> 96 tiles vs 24!): BM=16, BN=32, BK=32 (2 K-warps x 4 N-warps, 15,872 B SMEM!)
            if constexpr (EnableLargeTF32)
            if (w_is_fp32 && x_aligned16 && w_aligned16 && ((K & 31) == 0))
            {
                const auto *w_f32 = static_cast<const float *>(w.floating_weights);
                auto split_pair = [](float f0, float f1, uint32_t &hi, uint32_t &lo) __attribute__((always_inline)) {
                    const __nv_bfloat16 h0 = __float2bfloat16_rn(f0), h1 = __float2bfloat16_rn(f1);
                    const __nv_bfloat16 l0 = __float2bfloat16_rn(f0 - __bfloat162float(h0));
                    const __nv_bfloat16 l1 = __float2bfloat16_rn(f1 - __bfloat162float(h1));
                    hi = __bfloat16_as_ushort(h0) | (static_cast<uint32_t>(__bfloat16_as_ushort(h1)) << 16);
                    lo = __bfloat16_as_ushort(l0) | (static_cast<uint32_t>(__bfloat16_as_ushort(l1)) << 16);
                };
                if (tiles_32x64 >= 64)
                {
                auto *s_a = reinterpret_cast<float (*)[32][20]>(raw_smem);
                auto *s_b = reinterpret_cast<float (*)[64][20]>(raw_smem + 5120u);
                const int tn_cnt = (N + 63) / 64;
                const int wm = warp >> 2, wn = warp & 3;
                const int r0 = wm * 16 + group_id, r1 = r0 + 8;
                const int c_b = wn * 16 + group_id;
                const int k_base = tid_in_group * 2;
                const int k_iters = K / 16;

                auto issue16 = [&](int stg, int rb, int cb, int k0) {
                    {
                        const int c = tid >> 2, q = tid & 3, gc = cb + c;
                        const bool vc = gc < N;
                        cp_async_cg_16_zfill_128(&s_b[stg][c][q * 4], vc ? (w_f32 + static_cast<std::size_t>(gc) * K + k0 + q * 4) : w_f32, vc ? 16 : 0);
                    }
                    if (tid < 128)
                    {
                        const int r = tid >> 2, q = tid & 3, gr = rb + r;
                        const bool vr = gr < M;
                        cp_async_cg_16_zfill_128(&s_a[stg][r][q * 4], vr ? (x + static_cast<std::size_t>(gr) * K + k0 + q * 4) : x, vr ? 16 : 0);
                    }
                    cp_async_commit();
                };

#pragma unroll 1
                for (int tile = cta_id; tile < tiles_32x64; tile += num_ctas)
                {
                    const int tm = tile / tn_cnt, tn = tile - tm * tn_cnt;
                    const int rb = tm * 32, cb = tn * 64;
                    float acc[2][4] = {};
                    issue16(0, rb, cb, 0);
                    cp_async_wait<0>();
                    __syncthreads();
#pragma unroll 1
                    for (int ki = 0; ki < k_iters; ++ki)
                    {
                        const int cur = ki & 1, nxt = cur ^ 1;
                        if (ki + 1 < k_iters) issue16(nxt, rb, cb, (ki + 1) * 16);
                        uint32_t ahi[4], alo[4];
                        split_pair(s_a[cur][r0][k_base],     s_a[cur][r0][k_base + 1], ahi[0], alo[0]);
                        split_pair(s_a[cur][r1][k_base],     s_a[cur][r1][k_base + 1], ahi[1], alo[1]);
                        split_pair(s_a[cur][r0][k_base + 8], s_a[cur][r0][k_base + 9], ahi[2], alo[2]);
                        split_pair(s_a[cur][r1][k_base + 8], s_a[cur][r1][k_base + 9], ahi[3], alo[3]);
#pragma unroll
                        for (int nf = 0; nf < 2; ++nf)
                        {
                            const int cc = c_b + nf * 8;
                            uint32_t bhi[2], blo[2];
                            split_pair(s_b[cur][cc][k_base],     s_b[cur][cc][k_base + 1], bhi[0], blo[0]);
                            split_pair(s_b[cur][cc][k_base + 8], s_b[cur][cc][k_base + 9], bhi[1], blo[1]);
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                : "+f"(acc[nf][0]), "+f"(acc[nf][1]), "+f"(acc[nf][2]), "+f"(acc[nf][3])
                                : "r"(ahi[0]), "r"(ahi[1]), "r"(ahi[2]), "r"(ahi[3]), "r"(bhi[0]), "r"(bhi[1]));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                : "+f"(acc[nf][0]), "+f"(acc[nf][1]), "+f"(acc[nf][2]), "+f"(acc[nf][3])
                                : "r"(alo[0]), "r"(alo[1]), "r"(alo[2]), "r"(alo[3]), "r"(bhi[0]), "r"(bhi[1]));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                : "+f"(acc[nf][0]), "+f"(acc[nf][1]), "+f"(acc[nf][2]), "+f"(acc[nf][3])
                                : "r"(ahi[0]), "r"(ahi[1]), "r"(ahi[2]), "r"(ahi[3]), "r"(blo[0]), "r"(blo[1]));
                        }
                        if (ki + 1 < k_iters) { cp_async_wait<0>(); __syncthreads(); }
                    }
                    const int gr0 = rb + r0, gr1 = rb + r1;
                    const int lco = wn * 16 + tid_in_group * 2;
#pragma unroll
                    for (int nf = 0; nf < 2; ++nf)
                    {
                        const int gc0 = cb + lco + nf * 8;
                        if (gr0 < M)
                        {
                            if (gc0 < N)     out[static_cast<std::size_t>(gr0) * N + gc0]     = acc[nf][0];
                            if (gc0 + 1 < N) out[static_cast<std::size_t>(gr0) * N + gc0 + 1] = acc[nf][1];
                        }
                        if (gr1 < M)
                        {
                            if (gc0 < N)     out[static_cast<std::size_t>(gr1) * N + gc0]     = acc[nf][2];
                            if (gc0 + 1 < N) out[static_cast<std::size_t>(gr1) * N + gc0 + 1] = acc[nf][3];
                        }
                    }
                    __syncthreads();
                }
                return;
                }
                else
                {
                auto *s_a   = reinterpret_cast<float (*)[16][36]>(raw_smem);          // 4,608 B
                auto *s_b   = reinterpret_cast<float (*)[32][36]>(raw_smem + 4608u);  // 9,216 B
                auto *s_red = reinterpret_cast<float (*)[32]>(raw_smem + 13824u);     // 2,048 B -> 15,872 B exact!
                const int tn_cnt = (N + 31) / 32;
                const int total_sm = ((M + 15) / 16) * tn_cnt;
                const int wk = warp >> 2, wn = warp & 3;
                const int r0 = group_id, r1 = r0 + 8;
                const int cc = wn * 8 + group_id;
                const int k_base = wk * 16 + tid_in_group * 2;
                const int k_iters = K / 32;

                auto issue32 = [&](int stg, int rb, int cb, int k0) {
                    {
                        const int c = tid >> 3, q = tid & 7, gc = cb + c;
                        const bool vc = gc < N;
                        cp_async_cg_16_zfill_128(&s_b[stg][c][q * 4], vc ? (w_f32 + static_cast<std::size_t>(gc) * K + k0 + q * 4) : w_f32, vc ? 16 : 0);
                    }
                    if (tid < 128)
                    {
                        const int r = tid >> 3, q = tid & 7, gr = rb + r;
                        const bool vr = gr < M;
                        cp_async_cg_16_zfill_128(&s_a[stg][r][q * 4], vr ? (x + static_cast<std::size_t>(gr) * K + k0 + q * 4) : x, vr ? 16 : 0);
                    }
                    cp_async_commit();
                };

#pragma unroll 1
                for (int tile = cta_id; tile < total_sm; tile += num_ctas)
                {
                    const int tm = tile / tn_cnt, tn = tile - tm * tn_cnt;
                    const int rb = tm * 16, cb = tn * 32;
                    float acc[4] = {};
                    issue32(0, rb, cb, 0);
                    cp_async_wait<0>();
                    __syncthreads();
#pragma unroll 1
                    for (int ki = 0; ki < k_iters; ++ki)
                    {
                        const int cur = ki & 1, nxt = cur ^ 1;
                        if (ki + 1 < k_iters) issue32(nxt, rb, cb, (ki + 1) * 32);
                        uint32_t ahi[4], alo[4], bhi[2], blo[2];
                        split_pair(s_a[cur][r0][k_base],     s_a[cur][r0][k_base + 1], ahi[0], alo[0]);
                        split_pair(s_a[cur][r1][k_base],     s_a[cur][r1][k_base + 1], ahi[1], alo[1]);
                        split_pair(s_a[cur][r0][k_base + 8], s_a[cur][r0][k_base + 9], ahi[2], alo[2]);
                        split_pair(s_a[cur][r1][k_base + 8], s_a[cur][r1][k_base + 9], ahi[3], alo[3]);
                        split_pair(s_b[cur][cc][k_base],     s_b[cur][cc][k_base + 1], bhi[0], blo[0]);
                        split_pair(s_b[cur][cc][k_base + 8], s_b[cur][cc][k_base + 9], bhi[1], blo[1]);
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                            : "r"(ahi[0]), "r"(ahi[1]), "r"(ahi[2]), "r"(ahi[3]), "r"(bhi[0]), "r"(bhi[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                            : "r"(alo[0]), "r"(alo[1]), "r"(alo[2]), "r"(alo[3]), "r"(bhi[0]), "r"(bhi[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                            : "r"(ahi[0]), "r"(ahi[1]), "r"(ahi[2]), "r"(ahi[3]), "r"(blo[0]), "r"(blo[1]));
                        if (ki + 1 < k_iters) { cp_async_wait<0>(); __syncthreads(); }
                    }
                    const int lco = wn * 8 + tid_in_group * 2;
                    if (wk == 1)
                    {
                        s_red[r0][lco] = acc[0]; s_red[r0][lco + 1] = acc[1];
                        s_red[r1][lco] = acc[2]; s_red[r1][lco + 1] = acc[3];
                    }
                    __syncthreads();
                    if (wk == 0)
                    {
                        const int gr0 = rb + r0, gr1 = rb + r1, gc0 = cb + lco;
                        if (gr0 < M)
                        {
                            if (gc0 < N)     out[static_cast<std::size_t>(gr0) * N + gc0]     = acc[0] + s_red[r0][lco];
                            if (gc0 + 1 < N) out[static_cast<std::size_t>(gr0) * N + gc0 + 1] = acc[1] + s_red[r0][lco + 1];
                        }
                        if (gr1 < M)
                        {
                            if (gc0 < N)     out[static_cast<std::size_t>(gr1) * N + gc0]     = acc[2] + s_red[r1][lco];
                            if (gc0 + 1 < N) out[static_cast<std::size_t>(gr1) * N + gc0 + 1] = acc[3] + s_red[r1][lco + 1];
                        }
                    }
                    __syncthreads();
                }
                return;
                }
            }

            // Remaining small FP16/FP32 tiles use the compact double-buffered BM=16, BN=32, BK=16 TF32 TC path below.
            {
                // Double-buffered Small-Tile TF32: BM=16, BN=32, BK=16 (4 N-warps x 2 K-warps = 9,728 B SMEM)
                constexpr int BM = 16;
                constexpr int BN = 32;
                auto *sa  = reinterpret_cast<float (*)[BM][kStride]>(raw_smem);
                auto *sb  = reinterpret_cast<float (*)[BN][kStride]>(raw_smem + 2u * BM * kStride * sizeof(float));
                auto *red = reinterpret_cast<float (*)[BN]>(raw_smem + 2u * (BM + BN) * kStride * sizeof(float));
                const int tiles_m = (M + BM - 1) / BM;
                const int tiles_n = (N + BN - 1) / BN;
                const int total_tiles = tiles_m * tiles_n;
                const int warp_n = (warp & 3) * 8;
                const int warp_k = (warp >> 2) * 8; // 0 for warps 0..3, 8 for warps 4..7

                auto load_stg_sm = [&](int stg, int m_base, int n_base, int k0) {
                    const int gk = k0 + load_c;
                    const bool full4 = k_aligned4 && (gk + 3 < K);
                    if (load_r < BM)
                        load_a_row(&sa[stg][load_r][load_c], m_base + load_r, gk, full4);
                    else if (load_r < BM + BN)
                        load_b_row(&sb[stg][load_r - BM][load_c], n_base + (load_r - BM), gk, full4);
                    cp_async_commit();
                };

#pragma unroll 1
                for (int tile = cta_id; tile < total_tiles; tile += num_ctas)
                {
                    const int tm = tile / tiles_n;
                    const int tn = tile - tm * tiles_n;
                    const int m_base = tm * BM;
                    const int n_base = tn * BN;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                    load_stg_sm(0, m_base, n_base, 0);
                    cp_async_wait<0>();
                    __syncthreads();

                    int iter = 0;
#pragma unroll 1
                    for (int k0 = 0; k0 < K; k0 += BK, ++iter)
                    {
                        const int cur = iter & 1;
                        const int nxt = cur ^ 1;
                        const bool has_nxt = (k0 + BK < K);
                        if (has_nxt)
                            load_stg_sm(nxt, m_base, n_base, k0 + BK);

                        mma_tf32_k8(acc, sa[cur], sb[cur], group_id, warp_n + group_id, warp_k);

                        if (has_nxt)
                        {
                            cp_async_wait<0>();
                            __syncthreads();
                        }
                    }

                    const int lc0 = warp_n + tid_in_group * 2;
                    if (warp_k != 0)
                    {
                        red[group_id][lc0]     = acc[0];
                        red[group_id][lc0 + 1] = acc[1];
                        red[group_id + 8][lc0]     = acc[2];
                        red[group_id + 8][lc0 + 1] = acc[3];
                    }
                    __syncthreads();
                    if (warp_k == 0)
                    {
                        const float v0 = __fadd_rn(acc[0], red[group_id][lc0]);
                        const float v1 = __fadd_rn(acc[1], red[group_id][lc0 + 1]);
                        const float v2 = __fadd_rn(acc[2], red[group_id + 8][lc0]);
                        const float v3 = __fadd_rn(acc[3], red[group_id + 8][lc0 + 1]);
                        const int r0 = m_base + group_id;
                        const int r1 = r0 + 8;
                        const int c0 = n_base + lc0;
                        if (((N & 1) == 0) && c0 + 1 < N)
                        {
                            if (r0 < M) *reinterpret_cast<float2 *>(out + static_cast<std::size_t>(r0) * N + c0) = make_float2(v0, v1);
                            if (r1 < M) *reinterpret_cast<float2 *>(out + static_cast<std::size_t>(r1) * N + c0) = make_float2(v2, v3);
                        }
                        else
                        {
                            if (r0 < M)
                            {
                                if (c0 < N)     out[static_cast<std::size_t>(r0) * N + c0]     = v0;
                                if (c0 + 1 < N) out[static_cast<std::size_t>(r0) * N + c0 + 1] = v1;
                            }
                            if (r1 < M)
                            {
                                if (c0 < N)     out[static_cast<std::size_t>(r1) * N + c0]     = v2;
                                if (c0 + 1 < N) out[static_cast<std::size_t>(r1) * N + c0 + 1] = v3;
                            }
                        }
                    }
                    __syncthreads();
                }
                return;
            }
        }
#endif
        const int warp_in_cta = (localTid() >> 5);
        const int lane = (localTid() & 31);
        const int total_warps = num_ctas * 8;
        const int global_warp = cta_id * 8 + warp_in_cta;

        auto load_w4 = [&](int col, int k4) __attribute__((always_inline)) -> float4 {
            const std::size_t off = static_cast<std::size_t>(col) * K + k4;
            if (w.encoding == WeightEncoding::BF16)
            {
                const uint2 u = __ldg(reinterpret_cast<const uint2 *>(
                    static_cast<const uint16_t *>(w.floating_weights) + off));
                return make_float4(
                    __uint_as_float((u.x & 0xffffu) << 16),
                    __uint_as_float(u.x & 0xffff0000u),
                    __uint_as_float((u.y & 0xffffu) << 16),
                    __uint_as_float(u.y & 0xffff0000u));
            }
            if (w.encoding == WeightEncoding::FP16)
            {
                const uint2 u = __ldg(reinterpret_cast<const uint2 *>(
                    static_cast<const uint16_t *>(w.floating_weights) + off));
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
                return make_float4(f0.x, f0.y, f1.x, f1.y);
            }
            return __ldg(reinterpret_cast<const float4 *>(
                static_cast<const float *>(w.floating_weights) + off));
        };

        // Single compact coalesced float4/uint2 1-row x 2-col warp-parallel path (low register footprint!)
        if ((K & 3) == 0)
        {
            const int nc2 = (N + 1) / 2;
            const int total_tasks = M * nc2;
#pragma unroll 1
            for (int task = global_warp; task < total_tasks; task += total_warps)
            {
                const int row = task / nc2;
                const int c0 = (task - row * nc2) * 2;
                const bool vc1 = (c0 + 1 < N);
                const float *xr = x + static_cast<std::size_t>(row) * K;
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
                for (int k = lane * 4; k < K; k += 128)
                {
                    const float4 xv = __ldg(reinterpret_cast<const float4 *>(xr + k));
                    const float4 w0 = load_w4(c0, k);
                    a0 = fmaf(xv.x, w0.x, fmaf(xv.y, w0.y, fmaf(xv.z, w0.z, fmaf(xv.w, w0.w, a0))));
                    if (vc1)
                    {
                        const float4 w1 = load_w4(c0 + 1, k);
                        a1 = fmaf(xv.x, w1.x, fmaf(xv.y, w1.y, fmaf(xv.z, w1.z, fmaf(xv.w, w1.w, a1))));
                    }
                }
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                {
                    a0 = __fadd_rn(a0, ptxShflBflyF32(a0, m));
                    if (vc1) a1 = __fadd_rn(a1, ptxShflBflyF32(a1, m));
                }
                if (lane == 0)
                {
                    out[static_cast<std::size_t>(row) * N + c0] = a0;
                    if (vc1) out[static_cast<std::size_t>(row) * N + c0 + 1] = a1;
                }
            }
            return;
        }

        const int total_outputs = M * N;
#pragma unroll 1
        for (int idx = global_warp; idx < total_outputs; idx += total_warps)
        {
            const int row = idx / N;
            const int col = idx - row * N;
            const float *xr = x + static_cast<std::size_t>(row) * K;
            const std::size_t w_row_off = static_cast<std::size_t>(col) * K;
            float acc = 0.0f;
            if (w.encoding == WeightEncoding::FP16)
            {
                const auto *wh = static_cast<const __half *>(w.floating_weights) + w_row_off;
#pragma unroll 1
                for (int k = lane; k < K; k += 32)
                    acc = fmaf(xr[k], __half2float(wh[k]), acc);
            }
            else if (w.encoding == WeightEncoding::BF16)
            {
                const auto *wb = static_cast<const __nv_bfloat16 *>(w.floating_weights) + w_row_off;
#pragma unroll 1
                for (int k = lane; k < K; k += 32)
                    acc = fmaf(xr[k], __bfloat162float(wb[k]), acc);
            }
            else
            {
                const auto *wf = static_cast<const float *>(w.floating_weights) + w_row_off;
#pragma unroll 1
                for (int k = lane; k < K; k += 32)
                    acc = fmaf(xr[k], wf[k], acc);
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
                acc = __fadd_rn(acc, ptxShflBflyF32(acc, mask));
            if (lane == 0)
                out[static_cast<std::size_t>(row) * N + col] = acc;
        }
    }

    /**
     * @brief Phase 1: Optional HC ResidualWrite + BranchRMSNorm(4H) + SingleQ8 + optional FP32/BF16/FP16 Injection.
     *
     * Distributes `(row, branch)` tasks (`4 * live_rows`) across all CTAs to eliminate 512/160 wave tail,
     * caches all 10 branch elements (`hidden == 2560`) in registers with streaming `.cs` loads/stores to saturate
     * GDDR6X (`792 GB/s` floor) without L2 thrash, and emits per-branch injection partials for deterministic fold.
     */
    __device__ __forceinline__ void phasePrefillHCWriteNormQ8(
        float *norm_smem_256,
        int live_rows,
        int hidden,
        float hc_eps,
        bool has_previous_write,
        const float *__restrict__ prev_residual,
        const float *__restrict__ prev_block,
        const float *__restrict__ prev_gates,
        float *__restrict__ trunk_out,
        const float *__restrict__ norm_gain,
        float *__restrict__ normalized_out,
        int8_t *__restrict__ norm_q8_codes,
        float *__restrict__ norm_q8_scales,
        int16_t *__restrict__ norm_q8_sums,
        const PrefillMatrixOperand &injection,
        float *__restrict__ injection_out,
        int cta_id,
        int num_ctas,
        float *row_cache_2560 = nullptr,
        float *__restrict__ inj_branch_partials = nullptr,
        float *__restrict__ inv_rms_out = nullptr)
    {
        const unsigned tid = static_cast<unsigned>(localTid());
        const unsigned lane = tid & 31u;
        const int warp = static_cast<int>(tid >> 5);
        const int width = hidden * 4;
        const int blocks_per_branch = hidden / 32;
        const bool do_float_inj = (injection.encoding == WeightEncoding::FP32 ||
                                   injection.encoding == WeightEncoding::FP16 ||
                                   injection.encoding == WeightEncoding::BF16) &&
                                  (injection_out != nullptr);
        const bool split_branches = (!do_float_inj) || (inj_branch_partials != nullptr);

        // Dedicated branch-free 0-ULP H=2560 FP32-injection fast path (PreparedWeightRepresentationContract
        // promotes all hc_{attn,ffn}_inject.weight matrices to FP32 on device): keeps residual float4 o0/o1/o2
        // register-resident across squareSum -> 8-lane float4 quant4 (3 shuffles/block vs 8, stcs_u32) ->
        // caches normalized values in row_cache_2560 -> unrolled exact 0-ULP i=0..9 ia0..ia3 fold
        // (-5.12 us M=512, -4.10 us M=83 vs 1-block pipe; diffB=0 on ALL outputs incl. inj_branch_partials!).
        if ((hidden == 2048 || hidden == 2560) && split_branches && has_previous_write && row_cache_2560 != nullptr &&
            normalized_out == nullptr && norm_q8_sums == nullptr && do_float_inj &&
            injection.encoding == WeightEncoding::FP32 &&
            ((reinterpret_cast<std::uintptr_t>(trunk_out) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(prev_residual) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(prev_block) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(norm_gain) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(norm_q8_codes) & 3u) == 0u))
        {
            const int kH = hidden;
            const int kW = hidden * 4;
            const int kBlks = hidden >> 5;
            const int kStrides = hidden >> 8;
            const int total_tasks = live_rows * 4;
            const bool stream_io = (live_rows > 128);
            const auto *wf = static_cast<const float *>(injection.floating_weights);
            const int c0 = static_cast<int>(tid) << 2;
            const int c1 = (static_cast<int>(tid) + 256) << 2;
            const int c2 = (static_cast<int>(tid) + 512) << 2;
            const bool v2 = (kH == 2560) && (tid < 128u);
            const int sub_lane = static_cast<int>(tid & 7u);
            const int ch_base = warp * 32 + static_cast<int>(lane);
#pragma unroll 1
            for (int task = cta_id; task < total_tasks; task += num_ctas)
            {
                const int row = task >> 2;
                const int br = task & 3;
                const std::size_t r1 = static_cast<std::size_t>(row) * kH;
                const std::size_t br_base = static_cast<std::size_t>(row) * kW + static_cast<std::size_t>(br) * kH;
                const float gb = qwen4exp::branch_norm_native::residualGate(
                    prev_gates[static_cast<std::size_t>(row) * 4u + br]);
                const float4 pr0 = stream_io ? ldcs_f4(prev_residual + br_base + c0)
                                             : *reinterpret_cast<const float4 *>(prev_residual + br_base + c0);
                const float4 pb0 = __ldg(reinterpret_cast<const float4 *>(prev_block + r1 + c0));
                const float4 pr1 = stream_io ? ldcs_f4(prev_residual + br_base + c1)
                                             : *reinterpret_cast<const float4 *>(prev_residual + br_base + c1);
                const float4 pb1 = __ldg(reinterpret_cast<const float4 *>(prev_block + r1 + c1));
                float4 pr2{}, pb2{};
                if (v2)
                {
                    pr2 = stream_io ? ldcs_f4(prev_residual + br_base + c2)
                                    : *reinterpret_cast<const float4 *>(prev_residual + br_base + c2);
                    pb2 = __ldg(reinterpret_cast<const float4 *>(prev_block + r1 + c2));
                }
                float sq_sum = 0.0f;
                auto apply3 = [&](float4 pr, float4 pb, int ch, float4 &o_out) __attribute__((always_inline)) {
                    float4 o;
                    o.x = qwen4exp::branch_norm_native::residualValue(pr.x, gb, pb.x);
                    o.y = qwen4exp::branch_norm_native::residualValue(pr.y, gb, pb.y);
                    o.z = qwen4exp::branch_norm_native::residualValue(pr.z, gb, pb.z);
                    o.w = qwen4exp::branch_norm_native::residualValue(pr.w, gb, pb.w);
                    if (stream_io) stcs_f4(trunk_out + br_base + ch, o);
                    else           *reinterpret_cast<float4 *>(trunk_out + br_base + ch) = o;
                    o_out = o;
                    sq_sum = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, sq_sum))));
                };
                float4 o0{}, o1{}, o2{};
                apply3(pr0, pb0, c0, o0);
                apply3(pr1, pb1, c1, o1);
                if (v2) apply3(pr2, pb2, c2, o2);

                const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, norm_smem_256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, kH, hc_eps);
                if (inv_rms_out != nullptr && tid == 0u)
                    inv_rms_out[task] = inv_rms;

                const std::size_t q_row_base = static_cast<std::size_t>(task) * kBlks;
                const int c_br = br * kH;
                auto quant4_st = [&](float4 ov, int c_off, std::size_t q_off) __attribute__((always_inline)) {
                    const float4 ng = __ldg(reinterpret_cast<const float4 *>(norm_gain + c_br + c_off));
                    float4 nv;
                    nv.x = qwen4exp::branch_norm_native::normalizedElement(ov.x, inv_rms, ng.x);
                    nv.y = qwen4exp::branch_norm_native::normalizedElement(ov.y, inv_rms, ng.y);
                    nv.z = qwen4exp::branch_norm_native::normalizedElement(ov.z, inv_rms, ng.z);
                    nv.w = qwen4exp::branch_norm_native::normalizedElement(ov.w, inv_rms, ng.w);
                    *reinterpret_cast<float4 *>(row_cache_2560 + c_off) = nv;
                    float amax = fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w)));
                    amax = fmaxf(amax, ptxShflBflyF32(amax, 4));
                    amax = fmaxf(amax, ptxShflBflyF32(amax, 2));
                    amax = fmaxf(amax, ptxShflBflyF32(amax, 1));
                    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                    const float inv_s = 1.0f / scale;
                    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, nv.x * inv_s))))));
                    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, nv.y * inv_s))))));
                    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, nv.z * inv_s))))));
                    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, nv.w * inv_s))))));
                    const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    const std::size_t q_blk = q_row_base + q_off + (tid >> 3);
                    uint32_t *dst_u = reinterpret_cast<uint32_t *>(norm_q8_codes + q_blk * 32u) + sub_lane;
                    if (stream_io) asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dst_u), "r"(pk));
                    else           *dst_u = pk;
                    if (sub_lane == 0)
                        norm_q8_scales[q_blk] = scale;
                };
                quant4_st(o0, c0, 0u);
                quant4_st(o1, c1, 32u);
                if (v2)
                    quant4_st(o2, c2, 64u);
                __syncthreads();

                float ia0 = 0.0f, ia1 = 0.0f, ia2 = 0.0f, ia3 = 0.0f;
                const float *wf0 = wf + c_br + ch_base;
                const float *wf1 = wf0 + kW;
                const float *wf2 = wf0 + 2 * kW;
                const float *wf3 = wf0 + 3 * kW;
#pragma unroll 1
                for (int i = 0; i < kStrides; ++i)
                {
                    const int off = i * 256;
                    const float nval = row_cache_2560[ch_base + off];
                    ia0 = fmaf(nval, __ldg(wf0 + off), ia0);
                    ia1 = fmaf(nval, __ldg(wf1 + off), ia1);
                    ia2 = fmaf(nval, __ldg(wf2 + off), ia2);
                    ia3 = fmaf(nval, __ldg(wf3 + off), ia3);
                }
#pragma unroll 1
                for (int idx = 0; idx < 4; ++idx)
                {
                    float s = (idx == 0) ? ia0 : ((idx == 1) ? ia1 : ((idx == 2) ? ia2 : ia3));
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        s = __fadd_rn(s, ptxShflBflyF32(s, m));
                    if (lane == 0u)
                        norm_smem_256[32 + idx * 8 + warp] = s;
                }
                __syncthreads();
                if (tid < 4u)
                {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w)
                        s = __fadd_rn(s, norm_smem_256[32 + tid * 8 + w]);
                    inj_branch_partials[static_cast<std::size_t>(task) * 4u + tid] = s;
                }
            }
            return;
        }

        auto accum_inj = [&](float nval, int c, float &ia0, float &ia1, float &ia2, float &ia3) __attribute__((always_inline)) {
            if (injection.encoding == WeightEncoding::BF16)
            {
                const auto *wb = static_cast<const uint16_t *>(injection.floating_weights);
                ia0 = fmaf(nval, __uint_as_float(static_cast<uint32_t>(__ldg(wb + c)) << 16), ia0);
                ia1 = fmaf(nval, __uint_as_float(static_cast<uint32_t>(__ldg(wb + width + c)) << 16), ia1);
                ia2 = fmaf(nval, __uint_as_float(static_cast<uint32_t>(__ldg(wb + 2 * width + c)) << 16), ia2);
                ia3 = fmaf(nval, __uint_as_float(static_cast<uint32_t>(__ldg(wb + 3 * width + c)) << 16), ia3);
            }
            else if (injection.encoding == WeightEncoding::FP16)
            {
                const auto *wh = static_cast<const __half *>(injection.floating_weights);
                ia0 = fmaf(nval, __half2float(__ldg(wh + c)), ia0);
                ia1 = fmaf(nval, __half2float(__ldg(wh + width + c)), ia1);
                ia2 = fmaf(nval, __half2float(__ldg(wh + 2 * width + c)), ia2);
                ia3 = fmaf(nval, __half2float(__ldg(wh + 3 * width + c)), ia3);
            }
            else
            {
                const auto *wf = static_cast<const float *>(injection.floating_weights);
                ia0 = fmaf(nval, __ldg(wf + c), ia0);
                ia1 = fmaf(nval, __ldg(wf + width + c), ia1);
                ia2 = fmaf(nval, __ldg(wf + 2 * width + c), ia2);
                ia3 = fmaf(nval, __ldg(wf + 3 * width + c), ia3);
            }
        };

        auto run_one_branch = [&](int row, int br, float &ia0, float &ia1, float &ia2, float &ia3) __attribute__((always_inline)) {
            const bool use_cache = (row_cache_2560 != nullptr && hidden <= 2560);
            const std::size_t r4 = static_cast<std::size_t>(row) * width;
            const std::size_t r1 = static_cast<std::size_t>(row) * hidden;
            const std::size_t br_base = r4 + static_cast<std::size_t>(br) * hidden;
            const float gb = has_previous_write
                ? qwen4exp::branch_norm_native::residualGate(prev_gates[static_cast<std::size_t>(row) * 4u + br])
                : 0.0f;

            float sq_sum = 0.0f;
            const bool stream_io = (live_rows > 128);
            if (((hidden & 3) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(trunk_out) & 15u) == 0u) &&
                (!has_previous_write ||
                 (((reinterpret_cast<std::uintptr_t>(prev_residual) & 15u) == 0u) &&
                  ((reinterpret_cast<std::uintptr_t>(prev_block) & 15u) == 0u))))
            {
                const int hidden4 = hidden >> 2;
#pragma unroll 1
                for (int ch4 = static_cast<int>(tid); ch4 < hidden4; ch4 += 256)
                {
                    const int ch = ch4 << 2;
                    float4 v4;
                    if (has_previous_write)
                    {
                        const float4 pr = stream_io
                            ? ldcs_f4(prev_residual + br_base + ch)
                            : *reinterpret_cast<const float4 *>(prev_residual + br_base + ch);
                        const float4 pb = __ldg(reinterpret_cast<const float4 *>(prev_block + r1 + ch));
                        v4.x = qwen4exp::branch_norm_native::residualValue(pr.x, gb, pb.x);
                        v4.y = qwen4exp::branch_norm_native::residualValue(pr.y, gb, pb.y);
                        v4.z = qwen4exp::branch_norm_native::residualValue(pr.z, gb, pb.z);
                        v4.w = qwen4exp::branch_norm_native::residualValue(pr.w, gb, pb.w);
                        if (stream_io)
                            stcs_f4(trunk_out + br_base + ch, v4);
                        else
                            *reinterpret_cast<float4 *>(trunk_out + br_base + ch) = v4;
                    }
                    else
                    {
                        v4 = stream_io
                            ? ldcs_f4(trunk_out + br_base + ch)
                            : *reinterpret_cast<const float4 *>(trunk_out + br_base + ch);
                    }
                    if (use_cache)
                        *reinterpret_cast<float4 *>(row_cache_2560 + ch) = v4;
                    sq_sum = fmaf(v4.x, v4.x, fmaf(v4.y, v4.y, fmaf(v4.z, v4.z, fmaf(v4.w, v4.w, sq_sum))));
                }
            }
            else
            {
#pragma unroll 1
                for (int ch = static_cast<int>(tid); ch < hidden; ch += 256)
                {
                    float v;
                    if (has_previous_write)
                    {
                        v = qwen4exp::branch_norm_native::residualValue(
                            ldcs_f32(prev_residual + br_base + ch), gb, __ldg(prev_block + r1 + ch));
                        stcs_f32(trunk_out + br_base + ch, v);
                    }
                    else
                    {
                        v = ldcs_f32(trunk_out + br_base + ch);
                    }
                    if (use_cache)
                        row_cache_2560[ch] = v;
                    sq_sum = fmaf(v, v, sq_sum);
                }
            }
            const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, norm_smem_256);
            const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, hidden, hc_eps);
            if (inv_rms_out != nullptr && tid == 0u)
                inv_rms_out[static_cast<std::size_t>(row) * 4u + br] = inv_rms;

#pragma unroll 1
            for (int blk = warp; blk < blocks_per_branch; blk += 8)
            {
                const int ch = blk * 32 + static_cast<int>(lane);
                const int c = br * hidden + ch;
                const float v = use_cache ? row_cache_2560[ch] : trunk_out[br_base + ch];
                const float nval = qwen4exp::branch_norm_native::normalizedElement(
                    v, inv_rms, __ldg(norm_gain + c));
                if (normalized_out != nullptr)
                    stcs_f32(normalized_out + br_base + ch, nval);
                const std::size_t q_blk =
                    (static_cast<std::size_t>(row) * 4u + br) * blocks_per_branch + blk;
                quantizeWarp32BlockQ8<true>(
                    nval,
                    norm_q8_codes + q_blk * 32u,
                    norm_q8_scales + q_blk,
                    norm_q8_sums ? (norm_q8_sums + q_blk * 4u) : nullptr,
                    lane,
                    false);
                if (do_float_inj)
                    accum_inj(nval, c, ia0, ia1, ia2, ia3);
            }
            __syncthreads();
        };

        const int total_tasks = split_branches ? (live_rows * 4) : live_rows;
#pragma unroll 1
        for (int task = cta_id; task < total_tasks; task += num_ctas)
        {
            const int row = split_branches ? (task >> 2) : task;
            const int br0 = split_branches ? (task & 3) : 0;
            const int br1 = split_branches ? (br0 + 1) : 4;
            float ia0 = 0.0f, ia1 = 0.0f, ia2 = 0.0f, ia3 = 0.0f;
#pragma unroll 1
            for (int br = br0; br < br1; ++br)
                run_one_branch(row, br, ia0, ia1, ia2, ia3);
            if (do_float_inj)
            {
                auto reduce_br = [&](int idx, float s) {
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        s = __fadd_rn(s, ptxShflBflyF32(s, mask));
                    if (lane == 0u)
                        norm_smem_256[idx * 8 + warp] = s;
                };
                reduce_br(0, ia0);
                reduce_br(1, ia1);
                reduce_br(2, ia2);
                reduce_br(3, ia3);
                __syncthreads();
                if (tid < 4u)
                {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w)
                        s = __fadd_rn(s, norm_smem_256[tid * 8 + w]);
                    float *inj_dst = split_branches ? inj_branch_partials : injection_out;
                    inj_dst[static_cast<std::size_t>(task) * 4u + tid] = s;
                }
                __syncthreads();
            }
        }
    }

    /** @brief Deterministic 4-branch fold of floating HC injection partials right after Phase 1 grid.sync(). */
    __device__ __forceinline__ void phasePrefillHCFoldInjection(
        const PrefillMatrixOperand &injection,
        const float *__restrict__ inj_branch_partials,
        float *__restrict__ injection_out,
        int live_rows,
        int cta_id,
        int num_ctas)
    {
        const bool do_float_inj = (injection.encoding == WeightEncoding::FP32 ||
                                   injection.encoding == WeightEncoding::FP16 ||
                                   injection.encoding == WeightEncoding::BF16) &&
                                  (injection_out != nullptr) &&
                                  (inj_branch_partials != nullptr);
        if (!do_float_inj)
            return;
        const int total = live_rows * 4;
        const int stride = num_ctas * 256;
        for (int idx = cta_id * 256 + localTid(); idx < total; idx += stride)
        {
            const int row = idx >> 2;
            const int j = idx & 3;
            const std::size_t base = static_cast<std::size_t>(row) * 16u + j;
            const float s = __fadd_rn(
                __fadd_rn(inj_branch_partials[base + 0u], inj_branch_partials[base + 4u]),
                __fadd_rn(inj_branch_partials[base + 8u], inj_branch_partials[base + 12u]));
            injection_out[idx] = s;
        }
    }

    /**
     * @brief Warp-per-(row, col) 16-block coalesced exact ascending HC injection (`Q8_0` & `IQ4_NL`, 0-ULP!).
     *
     * Processes 16 K32 blocks per iteration (2 lanes/block) with coalesced `int4`/`uint2` loads
     * (`16` concurrent warps/SM saturate memory latency with minimal registers -> `0B` spills across
     * all megakernels and smaller `.text` than the 4-block scalar version), a single `ptxShflBfly32(d, 1)`
     * reduction per block, and strict ascending `blk = 0..blocks-1` FP32 `__fadd_rn` accumulation.
     */
    template <uint8_t CB>
    __device__ __forceinline__ void persistentHCInjectionQuant(
        const int8_t *__restrict__ A_codes,
        const float *__restrict__ A_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        float *__restrict__ out,
        int cta_id,
        int num_ctas)
    {
        static_assert(CB == 19u || CB == 4u, "persistentHCInjectionQuant supports Q8_0 (19) and IQ4_NL (4)");
        const int N = w.n;
        const int blocks = static_cast<int>(w.blocks_per_row);
        if (M <= 0 || N <= 0 || blocks <= 0)
            return;

        const int total_tasks = M * N;
        const int g_warp = cta_id * 8 + (localTid() >> 5);
        const int stride_warps = num_ctas * 8;

#pragma unroll 1
        for (int task = g_warp; task < total_tasks; task += stride_warps)
        {
            const int row = task / N;
            const int col = task - row * N;
            const std::size_t a_row_b = static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks);
            float acc = 0.0f;

#pragma unroll 1
            for (int blk0 = 0; blk0 < blocks; blk0 += 16)
            {
                const int lane = localTid() & 31;
                const int b_off = lane >> 1;
                const int h = lane & 1;
                const int blk = blk0 + b_off;
                int32_t d = 0;
                uint16_t ws = 0u;
                float as = 0.0f;
                if (blk < blocks)
                {
                    if (h == 0)
                    {
                        ws = __ldg(static_cast<const uint16_t *>(w.scales) + static_cast<std::size_t>(blk) * N + col);
                        as = __ldg(A_scales + a_row_b + blk);
                    }
                    if constexpr (CB == 19u)
                    {
                        const int4 a0 = __ldg(reinterpret_cast<const int4 *>(
                            A_codes + (a_row_b + blk) * 32u + static_cast<std::size_t>(h) * 16u));
                        const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(
                            w.payload + (static_cast<std::size_t>(blk) * N + col) * 32u + static_cast<std::size_t>(h) * 16u));
                        d = __dp4a(a0.x, static_cast<int>(w0.x),
                            __dp4a(a0.y, static_cast<int>(w0.y),
                            __dp4a(a0.z, static_cast<int>(w0.z),
                            __dp4a(a0.w, static_cast<int>(w0.w), 0))));
                    }
                    else
                    {
                        const std::size_t ao0 = (a_row_b + blk) * 32u + static_cast<std::size_t>(h) * 8u;
                        const int2 alo = __ldg(reinterpret_cast<const int2 *>(A_codes + ao0));
                        const int2 ahi = __ldg(reinterpret_cast<const int2 *>(A_codes + ao0 + 16u));
                        const uint2 w2 = __ldg(reinterpret_cast<const uint2 *>(
                            w.payload + (static_cast<std::size_t>(blk) * N + col) * 16u + static_cast<std::size_t>(h) * 8u));
                        uint32_t b0, b1, b2, b3;
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<4>(w2.x, b0, b1);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<4>(w2.y, b2, b3);
                        d = __dp4a(alo.x, static_cast<int>(b0),
                            __dp4a(ahi.x, static_cast<int>(b1),
                            __dp4a(alo.y, static_cast<int>(b2),
                            __dp4a(ahi.y, static_cast<int>(b3), 0))));
                    }
                }
                d += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(d), 1));
                float contrib = 0.0f;
                if (h == 0 && blk < blocks)
                {
                    contrib = device_native_quantised_contract::singleScaleBlock(
                        d, __half2float(__ushort_as_half(ws)), as);
                }
                const int lim = min(16, blocks - blk0);
#pragma unroll 1
                for (int i = 0; i < lim; ++i)
                {
                    const float ci = ptxShflIdxF32(contrib, i * 2);
                    if (lane == 0)
                        acc = __fadd_rn(acc, ci);
                }
            }
            if ((localTid() & 31) == 0)
                out[static_cast<std::size_t>(row) * N + col] = acc;
        }
    }

    __device__ __forceinline__ void persistentQ8HCInjection(
        const int8_t *__restrict__ A_codes,
        const float *__restrict__ A_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        float *__restrict__ out,
        int cta_id,
        int num_ctas)
    {
        persistentHCInjectionQuant<19u>(A_codes, A_scales, w, M, out, cta_id, num_ctas);
    }

    /** @brief Phase 2b: Optional canonical Split-K fold + /4-SiLU + Two-Term Q8 publication for HC Down output [live_rows, low_rank]. */
    __device__ __forceinline__ void phasePrefillHCDownSiluTwoTerm(
        int live_rows,
        int low_rank,
        float *__restrict__ raw_down,
        float *__restrict__ activated_down,
        int8_t *__restrict__ prim_codes,
        float *__restrict__ prim_scales,
        int8_t *__restrict__ res_codes,
        float *__restrict__ res_scales,
        int cta_id,
        int num_ctas,
        const float *__restrict__ partials_buf = nullptr,
        int sk = 1)
    {
        const int blocks_per_row = low_rank / 32;
        const int total_blocks = live_rows * blocks_per_row;
        const int total_warps = num_ctas * 8;
        const int g_warp = cta_id * 8 + (localTid() >> 5);
        const unsigned lane = (static_cast<unsigned>(localTid()) & 31u);
        const std::size_t stride_elems = static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(low_rank);

        for (int blk = g_warp; blk < total_blocks; blk += total_warps)
        {
            const std::uint64_t off = static_cast<std::uint64_t>(blk) * 32u + lane;
            float raw;
            if (sk > 1 && partials_buf != nullptr)
            {
                raw = 0.0f;
                for (int ks = 0; ks < sk; ++ks)
                    raw = __fadd_rn(raw, partials_buf[static_cast<std::size_t>(ks) * stride_elems + off]);
                if (raw_down != nullptr)
                    raw_down[off] = raw;
            }
            else
            {
                raw = raw_down[off];
            }
            // Bit-identical zero-CALL mirror of hc_down_publication::publish<OriginalScalePublication>:
            const float scaled = raw * 0.25f;
            const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
            if (activated_down != nullptr)
                activated_down[off] = value;
            if (!isfinite(value))
                __trap();
            float maximum = fabsf(value);
#pragma unroll
            for (int d = 16; d > 0; d >>= 1)
                maximum = fmaxf(maximum, ptxShflBflyF32(maximum, d));
            const float stored = hc_down_publication::scale(maximum);
            const int primary = hc_down_publication::quantize(value, stored);
            prim_codes[off] = static_cast<int8_t>(primary);
            const float residual = device_fp32_contract::add(
                value, -device_fp32_contract::multiply(stored, static_cast<float>(primary)));
            if (!isfinite(residual))
                __trap();
            float res_max = fabsf(residual);
#pragma unroll
            for (int d = 16; d > 0; d >>= 1)
                res_max = fmaxf(res_max, ptxShflBflyF32(res_max, d));
            const float res_scale = hc_down_publication::scale(res_max);
            res_codes[off] = static_cast<int8_t>(hc_down_publication::quantize(residual, res_scale));
            if (lane == 0u)
            {
                prim_scales[blk] = stored;
                res_scales[blk] = res_scale;
            }
        }
    }

    /**
     * @brief Phase 3b: Fused HC ResidualRead + optional FFN RMSNorm + SingleQ8(mixed) + optional SharedGateDot.
     */
    __device__ __forceinline__ void phasePrefillHCReadNormQ8(
        float *norm_smem_256,
        int live_rows,
        int hidden,
        const float *__restrict__ normalized_branches,
        const float *__restrict__ read_logits,
        float *__restrict__ mixed_out,
        bool apply_ffn_norm,
        const float *__restrict__ ffn_norm_gain,
        float ffn_eps,
        bool ffn_norm_subtract_one,
        float *__restrict__ ffn_normalized_out,
        int8_t *__restrict__ q8_codes_out,
        float *__restrict__ q8_scales_out,
        int16_t *__restrict__ q8_sums_out,
        const float *__restrict__ shared_gate_vec,
        float *__restrict__ shared_gate_out,
        int cta_id,
        int num_ctas,
        float *row_cache_2560 = nullptr,
        bool skip_hc_read = false)
    {
        const unsigned tid = static_cast<unsigned>(localTid());
        const unsigned lane = tid & 31u;
        const int warp = static_cast<int>(tid >> 5);
        const int blocks = hidden / 32;
        const bool use_cache = (row_cache_2560 != nullptr && hidden <= 2560);

        // Zero-tail warp-distributed fast path for GDN/QSA (!apply_ffn_norm && no shared gate reduction)
        if (!apply_ffn_norm && (shared_gate_vec == nullptr || shared_gate_out == nullptr))
        {
            const int total_blocks = live_rows * blocks;
            const int total_warps = num_ctas * 8;
            const int g_warp = cta_id * 8 + warp;
#pragma unroll 1
            for (int q_blk = g_warp; q_blk < total_blocks; q_blk += total_warps)
            {
                const int row = q_blk / blocks;
                const int blk = q_blk - row * blocks;
                const int ch = blk * 32 + static_cast<int>(lane);
                const std::size_t r1 = static_cast<std::size_t>(row) * hidden;
                float sum = 0.0f;
                if (skip_hc_read)
                {
                    sum = mixed_out[r1 + ch];
                }
                else
                {
                    const std::size_t r4 = static_cast<std::size_t>(row) * (hidden * 4);
                    const float rl0 = ldcs_f32(read_logits + r4 + 0u * hidden + ch);
                    const float nb0 = ldcs_f32(normalized_branches + r4 + 0u * hidden + ch);
                    const float rl1 = ldcs_f32(read_logits + r4 + 1u * hidden + ch);
                    const float nb1 = ldcs_f32(normalized_branches + r4 + 1u * hidden + ch);
                    const float rl2 = ldcs_f32(read_logits + r4 + 2u * hidden + ch);
                    const float nb2 = ldcs_f32(normalized_branches + r4 + 2u * hidden + ch);
                    const float rl3 = ldcs_f32(read_logits + r4 + 3u * hidden + ch);
                    const float nb3 = ldcs_f32(normalized_branches + r4 + 3u * hidden + ch);
                    sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl0, nb0);
                    sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl1, nb1);
                    sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl2, nb2);
                    sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl3, nb3);
                    sum = __fmul_rn(sum, 0.25f);
                    if (mixed_out != nullptr)
                        stcs_f32(mixed_out + r1 + ch, sum);
                }
                if (q8_codes_out != nullptr)
                    quantizeWarp32BlockQ8(
                        sum,
                        q8_codes_out + static_cast<std::size_t>(q_blk) * 32u,
                        q8_scales_out + q_blk,
                        q8_sums_out ? (q8_sums_out + static_cast<std::size_t>(q_blk) * 4u) : nullptr,
                        lane);
            }
            return;
        }

#pragma unroll 1
        for (int row = cta_id; row < live_rows; row += num_ctas)
        {
            const std::size_t r4 = static_cast<std::size_t>(row) * (hidden * 4);
            const std::size_t r1 = static_cast<std::size_t>(row) * hidden;

            float sq_sum = 0.0f;
            float sh_gate_acc = 0.0f;

            if (!apply_ffn_norm)
            {
#pragma unroll 1
                for (int blk = warp; blk < blocks; blk += 8)
                {
                    const int ch = blk * 32 + static_cast<int>(lane);
                    float sum = 0.0f;
                    if (skip_hc_read)
                    {
                        sum = mixed_out[r1 + ch];
                    }
                    else
                    {
#pragma unroll
                        for (int br = 0; br < 4; ++br)
                        {
                            const std::size_t idx = r4 + static_cast<std::size_t>(br) * hidden + ch;
                            sum = qwen4exp::branch_norm_native::appendReadBranch(
                                sum, ldcs_f32(read_logits + idx), ldcs_f32(normalized_branches + idx));
                        }
                        sum = __fmul_rn(sum, 0.25f);
                        if (mixed_out != nullptr)
                            stcs_f32(mixed_out + r1 + ch, sum);
                    }
                    const std::size_t q_blk = static_cast<std::size_t>(row) * blocks + blk;
                    quantizeWarp32BlockQ8(
                        sum,
                        q8_codes_out + q_blk * 32u,
                        q8_scales_out + q_blk,
                        q8_sums_out ? (q8_sums_out + q_blk * 4u) : nullptr,
                        lane);
                    if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
                        sh_gate_acc = fmaf(sum, __ldg(shared_gate_vec + ch), sh_gate_acc);
                }
                if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
                {
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        sh_gate_acc = __fadd_rn(sh_gate_acc, ptxShflBflyF32(sh_gate_acc, mask));
                    if (lane == 0u)
                        norm_smem_256[warp] = sh_gate_acc;
                    __syncthreads();
                    if (tid == 0u)
                    {
                        float s = 0.0f;
#pragma unroll
                        for (int w = 0; w < 8; ++w)
                            s = __fadd_rn(s, norm_smem_256[w]);
                        shared_gate_out[row] = 1.0f / (1.0f + expf(-s));
                    }
                    __syncthreads();
                }
            }
            else if ((hidden == 2048 || hidden == 2560) && use_cache)
            {
                const int kStrides = hidden >> 8;
                const int kBlks = hidden >> 5;
                // Streaming .cs 4-branch loads + SMEM row_cache (0B stack/spill!)
#pragma unroll 1
                for (int i = 0; i < kStrides; ++i)
                {
                    const int ch = static_cast<int>(tid) + i * 256;
                    float sum = 0.0f;
                    if (skip_hc_read)
                    {
                        sum = mixed_out[r1 + ch];
                    }
                    else
                    {
                        const std::size_t h_s = static_cast<std::size_t>(hidden);
                        const float rl0 = ldcs_f32(read_logits + r4 + 0u * h_s + ch);
                        const float nb0 = ldcs_f32(normalized_branches + r4 + 0u * h_s + ch);
                        const float rl1 = ldcs_f32(read_logits + r4 + 1u * h_s + ch);
                        const float nb1 = ldcs_f32(normalized_branches + r4 + 1u * h_s + ch);
                        const float rl2 = ldcs_f32(read_logits + r4 + 2u * h_s + ch);
                        const float nb2 = ldcs_f32(normalized_branches + r4 + 2u * h_s + ch);
                        const float rl3 = ldcs_f32(read_logits + r4 + 3u * h_s + ch);
                        const float nb3 = ldcs_f32(normalized_branches + r4 + 3u * h_s + ch);
                        sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl0, nb0);
                        sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl1, nb1);
                        sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl2, nb2);
                        sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl3, nb3);
                        sum = __fmul_rn(sum, 0.25f);
                        stcs_f32(mixed_out + r1 + ch, sum);
                    }
                    row_cache_2560[ch] = sum;
                    sq_sum = fmaf(sum, sum, sq_sum);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, norm_smem_256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, hidden, ffn_eps);

#pragma unroll 1
                for (int blk = warp; blk < kBlks; blk += 8)
                {
                    const int ch = blk * 32 + static_cast<int>(lane);
                    const float g = ffn_norm_subtract_one ? (1.0f + __ldg(ffn_norm_gain + ch)) : __ldg(ffn_norm_gain + ch);
                    const float nval = qwen4exp::branch_norm_native::normalizedElement(row_cache_2560[ch], inv_rms, g);
                    if (ffn_normalized_out != nullptr)
                        stcs_f32(ffn_normalized_out + r1 + ch, nval);
                    const std::size_t q_blk = static_cast<std::size_t>(row) * static_cast<unsigned>(kBlks) + blk;
                    quantizeWarp32BlockQ8(
                        nval,
                        q8_codes_out + q_blk * 32u,
                        q8_scales_out + q_blk,
                        q8_sums_out ? (q8_sums_out + q_blk * 4u) : nullptr,
                        lane);
                    if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
                        sh_gate_acc = fmaf(nval, __ldg(shared_gate_vec + ch), sh_gate_acc);
                }
                __syncthreads();
                if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
                {
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        sh_gate_acc = __fadd_rn(sh_gate_acc, ptxShflBflyF32(sh_gate_acc, mask));
                    if (lane == 0u)
                        norm_smem_256[warp] = sh_gate_acc;
                    __syncthreads();
                    if (tid == 0u)
                    {
                        float s = 0.0f;
#pragma unroll
                        for (int w = 0; w < 8; ++w)
                            s = __fadd_rn(s, norm_smem_256[w]);
                        shared_gate_out[row] = 1.0f / (1.0f + expf(-s));
                    }
                    __syncthreads();
                }
            }
            else
            {
#pragma unroll 1
                for (int ch = static_cast<int>(tid); ch < hidden; ch += 256)
                {
                    float sum = 0.0f;
                    if (skip_hc_read)
                    {
                        sum = mixed_out[r1 + ch];
                    }
                    else
                    {
#pragma unroll
                        for (int br = 0; br < 4; ++br)
                        {
                            const std::size_t idx = r4 + static_cast<std::size_t>(br) * hidden + ch;
                            sum = qwen4exp::branch_norm_native::appendReadBranch(
                                sum, ldcs_f32(read_logits + idx), ldcs_f32(normalized_branches + idx));
                        }
                        sum = __fmul_rn(sum, 0.25f);
                        stcs_f32(mixed_out + r1 + ch, sum);
                    }
                    if (use_cache)
                        row_cache_2560[ch] = sum;
                    sq_sum = fmaf(sum, sum, sq_sum);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, norm_smem_256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, hidden, ffn_eps);

#pragma unroll 1
                for (int blk = warp; blk < blocks; blk += 8)
                {
                    const int ch = blk * 32 + static_cast<int>(lane);
                    const float g = ffn_norm_subtract_one ? (1.0f + __ldg(ffn_norm_gain + ch)) : __ldg(ffn_norm_gain + ch);
                    const float mv = use_cache ? row_cache_2560[ch] : mixed_out[r1 + ch];
                    const float nval = qwen4exp::branch_norm_native::normalizedElement(mv, inv_rms, g);
                    if (ffn_normalized_out != nullptr)
                        stcs_f32(ffn_normalized_out + r1 + ch, nval);
                    const std::size_t q_blk = static_cast<std::size_t>(row) * blocks + blk;
                    quantizeWarp32BlockQ8(
                        nval,
                        q8_codes_out + q_blk * 32u,
                        q8_scales_out + q_blk,
                        q8_sums_out ? (q8_sums_out + q_blk * 4u) : nullptr,
                        lane);
                    if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
                        sh_gate_acc = fmaf(nval, __ldg(shared_gate_vec + ch), sh_gate_acc);
                }
                __syncthreads();
                if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
                {
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        sh_gate_acc = __fadd_rn(sh_gate_acc, ptxShflBflyF32(sh_gate_acc, mask));
                    if (lane == 0u)
                        norm_smem_256[warp] = sh_gate_acc;
                    __syncthreads();
                    if (tid == 0u)
                    {
                        float s = 0.0f;
#pragma unroll
                        for (int w = 0; w < 8; ++w)
                            s = __fadd_rn(s, norm_smem_256[w]);
                        shared_gate_out[row] = 1.0f / (1.0f + expf(-s));
                    }
                    __syncthreads();
                }
            }
        }
    }

    /**
     * @brief Sequence-parallel HC entry for CUDA prefill megakernels: quantize already-allgathered
     *        FP32 `mixed_in` into canonical SingleQ8 (+ optional FFN RMSNorm + optional SharedGateDot).
     */
    /**
     * @brief Compact `skip_hc_prefix` SingleQ8 (+ optional FFN RMSNorm & SharedGateDot) helper.
     *
     * Uses `quantizeWarp32BlockQ8<false>` (bit-identical to `<true>`, tiny `.text`, minimal regs)
     * and compile-time strips FFN RMSNorm / SharedGateDot for GDN & QSA (`kWithNormAndGate=false`).
     */
    template <bool kWithNormAndGate = false>
    __device__ __forceinline__ void phasePrefillSkipHCQuantizeMixed(
        float *norm_smem_256,
        int live_rows,
        int hidden,
        const float *__restrict__ mixed_in,
        bool apply_ffn_norm,
        const float *__restrict__ ffn_norm_gain,
        float ffn_eps,
        bool ffn_norm_subtract_one,
        float *__restrict__ ffn_normalized_out,
        int8_t *__restrict__ q8_codes_out,
        float *__restrict__ q8_scales_out,
        int16_t *__restrict__ q8_sums_out,
        const float *__restrict__ shared_gate_vec,
        float *__restrict__ shared_gate_out,
        int cta_id,
        int num_ctas)
    {
        static_assert(!kWithNormAndGate,
            "HCFFN skip-HC shares phasePrefillHCReadNormQ8(..., /*skip_hc_read=*/true) to avoid .text duplication");
        const unsigned tid = static_cast<unsigned>(localTid());
        const unsigned lane = tid & 31u;
        const int warp = static_cast<int>(tid >> 5);
        const int blocks = hidden / 32;
        (void)norm_smem_256;
        (void)apply_ffn_norm;
        (void)ffn_norm_gain;
        (void)ffn_eps;
        (void)ffn_norm_subtract_one;
        (void)ffn_normalized_out;
        (void)shared_gate_vec;
        (void)shared_gate_out;
#pragma unroll 1
        for (int row = cta_id; row < live_rows; row += num_ctas)
        {
            const std::size_t r1 = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
            const std::size_t rb = static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks);
#pragma unroll 1
            for (int blk = warp; blk < blocks; blk += 8)
            {
                const int ch = blk * 32 + static_cast<int>(lane);
                const float val = mixed_in[r1 + ch];
                const std::size_t q_blk = rb + blk;
                quantizeWarp32BlockQ8<false>(
                    val,
                    q8_codes_out + q_blk * 32u,
                    q8_scales_out + q_blk,
                    q8_sums_out ? (q8_sums_out + q_blk * 4u) : nullptr,
                    lane);
            }
        }
    }
} // namespace llaminar2::cuda::retained_prefill
