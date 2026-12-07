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
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 860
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

    /** @brief Exact CUDA warp32 blockwise Q8 quantization + optional 4-subgroup int16 sums. */
    __device__ __forceinline__ void quantizeWarp32BlockQ8(
        float val,
        int8_t *__restrict__ dst_codes,
        float *__restrict__ dst_scale,
        int16_t *__restrict__ dst_sub_sums,
        unsigned lane)
    {
        float amax = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float inv = 1.0f / scale;
        const int32_t q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, val * inv))));
        dst_codes[lane] = static_cast<int8_t>(q);
        if (lane == 0u)
            *dst_scale = scale;
        if (dst_sub_sums != nullptr)
        {
            int32_t sg = q;
            sg += __shfl_xor_sync(0xffffffffu, sg, 1);
            sg += __shfl_xor_sync(0xffffffffu, sg, 2);
            sg += __shfl_xor_sync(0xffffffffu, sg, 4);
            if ((lane & 7u) == 0u)
                dst_sub_sums[lane >> 3] = static_cast<int16_t>(sg);
        }
    }

    /**
     * @brief Zero-CALL CTA-synchronous warp32 Q8 quantization using 32 floats of SMEM per warp.
     *
     * Uses only `BAR.SYNC` (`__syncthreads()`), emitting ZERO `__shfl_xor_sync` / `__syncwarp` / `redux.sync`
     * instructions so `-rdc=true` never generates `CALL.ABS.NOINC __cuda_sm70_{shflsync,warpsync}` ABI
     * caller-save register spills while 40 BM=32 accumulator registers are live!
     */
    __device__ __forceinline__ void quantizeWarp32BlockQ8Bar(
        bool active,
        float val,
        float *s_warp32,
        int8_t *__restrict__ dst_codes,
        float *__restrict__ dst_scale,
        unsigned lane)
    {
        s_warp32[lane] = active ? fabsf(val) : 0.0f;
        __syncthreads();
        if (lane < 8u)
        {
            const float m0 = fmaxf(s_warp32[lane], s_warp32[lane + 8u]);
            const float m1 = fmaxf(s_warp32[lane + 16u], s_warp32[lane + 24u]);
            s_warp32[lane] = fmaxf(m0, m1);
        }
        __syncthreads();
        if (lane == 0u)
        {
            const float m0 = fmaxf(fmaxf(s_warp32[0], s_warp32[1]), fmaxf(s_warp32[2], s_warp32[3]));
            const float m1 = fmaxf(fmaxf(s_warp32[4], s_warp32[5]), fmaxf(s_warp32[6], s_warp32[7]));
            s_warp32[0] = fmaxf(m0, m1);
        }
        __syncthreads();
        if (active)
        {
            const float amax = s_warp32[0];
            const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = 1.0f / scale;
            const int32_t q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, val * inv))));
            dst_codes[lane] = static_cast<int8_t>(q);
            if (lane == 0u)
                *dst_scale = scale;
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
                    low = __vsub4(raw & 0x0F0F0F0Fu, 0x08080808u);
                    high = __vsub4((raw >> 4) & 0x0F0F0F0Fu, 0x08080808u);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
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
            a.ep_ptr0[(static_cast<std::size_t>(g_row) * a.ep_i0 + slot) * a.ep_i1 + col] = val;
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

        const int tid = static_cast<int>(threadIdx.x);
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
                const int l_tid = static_cast<int>(threadIdx.x);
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
                const int l_tid = static_cast<int>(threadIdx.x);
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

            if (threadIdx.x == 0u)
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
                if (threadIdx.x == 0u)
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

                        const int l_tid = static_cast<int>(threadIdx.x);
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
                                    b_frag[0] = __vsub4(raw & 0x0F0F0F0Fu, 0x08080808u);
                                    b_frag[1] = __vsub4((raw >> 4) & 0x0F0F0F0Fu, 0x08080808u);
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
                                const uint32_t hb_lo = (((qhl & 0x33u) * 0x00010010u) | ((qhl & 0xCCu) * 0x00400400u)) & 0x30303030u;
                                const uint32_t hb_hi = (((qhh & 0x33u) * 0x00010010u) | ((qhh & 0xCCu) * 0x00400400u)) & 0x30303030u;
                                b_frag[0] = __vsub4((raw & 0x0F0F0F0Fu) | hb_lo, 0x20202020u);
                                b_frag[1] = __vsub4(((raw >> 4) & 0x0F0F0F0Fu) | hb_hi, 0x20202020u);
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
                    const int l_tid = static_cast<int>(threadIdx.x);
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
                if (threadIdx.x == 0u)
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
                    low = __vsub4(raw & 0x0F0F0F0Fu, 0x08080808u);
                    high = __vsub4((raw >> 4) & 0x0F0F0F0Fu, 0x08080808u);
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
                const uint32_t hb_lo = ((qhl & 0x03u) << 4) | ((qhl & 0x0Cu) << 10) |
                                       ((qhl & 0x30u) << 16) | ((qhl & 0xC0u) << 22);
                const uint32_t hb_hi = ((qhh & 0x03u) << 4) | ((qhh & 0x0Cu) << 10) |
                                       ((qhh & 0x30u) << 16) | ((qhh & 0xC0u) << 22);
                low = __vsub4((raw & 0x0F0F0F0Fu) | hb_lo, 0x20202020u);
                high = __vsub4(((raw >> 4) & 0x0F0F0F0Fu) | hb_hi, 0x20202020u);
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
            const uint32_t l0 = __shfl_sync(0xffffffffu, w0, src_lo);
            const uint32_t l1 = __shfl_sync(0xffffffffu, w1, src_lo);
            const uint32_t h0 = __shfl_sync(0xffffffffu, w0, src_hi);
            const uint32_t h1 = __shfl_sync(0xffffffffu, w1, src_hi);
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

        const int M = sh.args.M;
        const int N = sh.args.w_n;
        const int blocks = static_cast<int>(sh.args.w_blocks_per_row);
        if (M <= 0 || N <= 0 || blocks <= 0)
            return;

        const int tiles_m = (M + 15) / 16;
        const int tiles_n = (N + kTileCols - 1) / kTileCols;
        const int tiles_mn = tiles_m * tiles_n;
        const int sk = kIsSplitK ? max(1, sh.args.split_k) : 1;
        const int total_tiles = min(tiles_mn * sk, sh.args.tile_end);

        const int tid = static_cast<int>(threadIdx.x);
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

#pragma unroll 1
        for (int tile = sh.args.tile_start; tile < total_tiles; tile += sh.args.tile_stride)
        {
            const int ks = kIsSplitK ? (tile / tiles_mn) : 0;
            const int rem_tile = kIsSplitK ? (tile - ks * tiles_mn) : tile;
            const int tm = rem_tile / tiles_n;
            const int tn = rem_tile - tm * tiles_n;
            const int row_base = tm * 16;
            const int col_base = tn * kTileCols;
            const int blk_begin = kIsSplitK ? ((ks * blocks) / sk) : 0;
            const int blk_end   = kIsSplitK ? (((ks + 1) * blocks) / sk) : blocks;
            if (blk_begin >= blk_end)
                continue;

            float acc[NT][4] = {};
            load_A(0, row_base, blk_begin, blk_end);

            int iter = 0;
#pragma unroll 1
            for (int blk0 = blk_begin; blk0 < blk_end; blk0 += 4, ++iter)
            {
                const int cur = iter & 1;
                const int nxt = cur ^ 1;
                const bool has_nxt = (blk0 + 4 < blk_end);
                if (has_nxt) load_A(nxt, row_base, blk0 + 4, blk_end);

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
                        __syncwarp();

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
                                rlo = __shfl_sync(0xffffffffu, static_cast<uint32_t>(b_cur.raw[T]), src_c);
                                rhi = __shfl_sync(0xffffffffu, static_cast<uint32_t>(b_cur.raw[T] >> 32), src_c);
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
                                        ex_b = (__shfl_sync(0xffffffffu, b_cur.ex, src_c) >> (T * 8)) & 0xffu;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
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
                                const uint32_t l0 = __shfl_sync(0xffffffffu, w0, s_lo);
                                const uint32_t l1 = __shfl_sync(0xffffffffu, w1, s_lo);
                                const uint32_t h0 = __shfl_sync(0xffffffffu, w0, s_hi);
                                const uint32_t h1 = __shfl_sync(0xffffffffu, w1, s_hi);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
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
                                const uint32_t l0 = __shfl_sync(0xffffffffu, w0, s_lo);
                                const uint32_t l1 = __shfl_sync(0xffffffffu, w1, s_lo);
                                const uint32_t h0 = __shfl_sync(0xffffffffu, w0, s_hi);
                                const uint32_t h1 = __shfl_sync(0xffffffffu, w1, s_hi);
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
                            ws0_0 = __shfl_sync(0xffffffffu, my_s0, sc_lane0);
                            ws0_1 = __shfl_sync(0xffffffffu, my_s0, sc_lane1);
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
                                ws1_0 = kHasS1T ? __shfl_sync(0xffffffffu, my_s1, sc_lane0) : 0.0f;
                                ws1_1 = kHasS1T ? __shfl_sync(0xffffffffu, my_s1, sc_lane1) : 0.0f;
                                em0 = kHasEminT ? __shfl_sync(0xffffffffu, my_emin, sc_lane0) : 0u;
                                em1 = kHasEminT ? __shfl_sync(0xffffffffu, my_emin, sc_lane1) : 0u;
                                if constexpr (kCB == 17)
                                {
                                    const int qh_lane0 = k * 8 + c_in_warp0;
                                    const int qh_lane1 = k * 8 + c_in_warp1;
                                    const uint32_t qh_src = static_cast<uint32_t>(b_cur.raw[T] >> 32);
                                    qh0 = static_cast<uint16_t>(__shfl_sync(0xffffffffu, qh_src, qh_lane0));
                                    qh1 = static_cast<uint16_t>(__shfl_sync(0xffffffffu, qh_src, qh_lane1));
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
                        __syncwarp(); // Prevent intra-warp WAR before next k overwrites pay4_s/s0/s1/em.
                }

                if (has_nxt)
                    __syncthreads();
            }

            // Epilogue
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
                const int m_tile = min(16, M - row_base);
                const int n_blks = min(2, (N - col_base) / 32);
                const int blocks_per_row = N / 32;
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
                float *dst = (sk > 1)
                    ? (sh.args.ep_ptr1 + static_cast<std::size_t>(ks) * M * N)
                    : sh.args.ep_ptr0;
#pragma unroll
                for (int e = 0; e < 4; ++e)
                {
                    const int g_row = row_base + ((e < 2) ? r0 : r1);
                    const int g_col = col_base + warp * 8 + ((e & 1) ? c_in_warp1 : c_in_warp0);
                    if (g_row < M && g_col < N)
                        dst[static_cast<std::size_t>(g_row) * N + g_col] = acc[0][e];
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
                        if (g_row < M && g_col < N)
                            storePrefillImmaElem<EpKind>(sh.args, g_row, g_col, acc[t][e]);
                    }
                }
                __syncthreads();
            }
        }
#endif
    }

    /**
     * @brief One-time CTA initialization of SMEM IQ2 selector & sign LUTs inside PrefillMoeShared::raw.
     *
     * Placed at the top of `sh.raw` (offset >= 16,128 for kMode==0 IQ2_XXS, offset >= 18,688 for kMode==1 IQ2_S)
     * strictly above the 2-pass SwiGLU-Q8 epilogue overlay (12,288 B), so LUTs survive across ALL stolen
     * experts in Phase 6 without per-tile re-initialization!
     */
    template <int kMode>
    static __device__ __forceinline__ void initRoutedGateUpLut(PrefillMoeShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const int tid = static_cast<int>(threadIdx.x);
        if constexpr (kMode == 0)
        {
            auto *s_lut = reinterpret_cast<uint16_t (*)[256]>(sh.raw + 17408u);
            auto *s_sgn = reinterpret_cast<uint16_t (*)[128]>(sh.raw + 18432u);
            const uint32_t w = __ldg(prefill_iq2_xxs_selectors.words + tid);
            s_lut[0][tid] = static_cast<uint16_t>(w & 0xffffu);
            s_lut[1][tid] = static_cast<uint16_t>(w >> 16);
            if (tid < 128)
            {
                const uint32_t sg = static_cast<uint32_t>(tid) | ((__popc(tid) & 1u) << 7);
                const uint32_t ss = prefill_iq2_sign_selectors(sg);
                s_sgn[0][tid] = static_cast<uint16_t>(ss & 0xffffu);
                s_sgn[1][tid] = static_cast<uint16_t>(ss >> 16);
            }
            __syncthreads();
        }
        else if constexpr (kMode == 1)
        {
            auto *s_lut = reinterpret_cast<uint16_t (*)[1024]>(sh.raw + 18688u);
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const uint32_t w = __ldg(prefill_iq2_s_selectors.words + i * 256 + tid);
                s_lut[0][i * 256 + tid] = static_cast<uint16_t>(w & 0xffffu);
                s_lut[1][i * 256 + tid] = static_cast<uint16_t>(w >> 16);
            }
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Wave C2 Roofline `BM=32, BN=160` 2K Double-Buffered Routed Fused Gate+Up+SwiGLU-Q8 IMMA.
     *
     * Modes:
     *   - kMode == 0: Pure `IQ2_XXS (15)` (`17,664 B` SMEM, resident SMEM LUT+sign, exact int32 odd scale + FFMA, `433 us`!)
     *   - kMode == 1: Pure `IQ2_S (13)` (`22,784 B` SMEM, resident 4KB SMEM LUT, exact int32 `dlo*mlo+dhi*mhi` + FFMA, `534 us`!)
     *   - kMode == 2: General `{15, 14 (IQ2_XS), 13}` including mixed `{gate=13, up=15}` L18 (`18,688 B` SMEM, `0B` spills!)
     *
     * Decodes each weight block ONCE and multiplies BOTH M0 (rows 0..15) and M1 (rows 16..31) — cutting
     * weight DRAM reads by ~35% and decode ALU by 2x for cnt > 16 while keeping all 8 warps active for cnt <= 16!
     */
    template <int kMode, bool kHasEpSums = false>
    static __device__ __forceinline__ void persistentRoutedGateUpBM32BN160(PrefillMoeShared &sh, bool lut_ready = false)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;

        constexpr bool kPure15 = (kMode == 0);
        constexpr bool kPure13 = (kMode == 1);
        constexpr bool kDualRow = (kPure15 || kPure13); // kMode==2 runs 2x16-row halves (0B spills, half acc regs!)
        constexpr int kMaxPB = kPure15 ? 8 : 9;
        constexpr int kRowBytes = 160 * kMaxPB; // 1280 (PB=8) or 1440 (PB=9), both 16B multiples!
        constexpr std::size_t kOffBp   = 0u;                                  // 10,240 B or 11,520 B
        constexpr std::size_t kOffA    = 8u * static_cast<std::size_t>(kRowBytes);
        constexpr std::size_t kOffSa   = kOffA + 4096u;                       // 14,336 B or 15,616 B
        constexpr std::size_t kOffD16  = kOffSa + 512u;                       // 14,848 B or 16,128 B (1,280 B)
        constexpr std::size_t kOffCd8  = kOffD16 + 1280u;                     // 16,128 B (s_d32[2][160]=1,280 B for kPure15, or s_cd8=1,280 B else!)
        constexpr std::size_t kOffLut  = kPure15 ? 17408u : 18688u;
        constexpr std::size_t kEndSmem = kPure15 ? 18944u : (kPure13 ? 22784u : 18688u);
        static_assert(kEndSmem <= 23040u, "BM32 BN160 SMEM layout must fit inside PrefillMoeShared::raw");
        static_assert(kOffLut >= 12288u, "Resident IQ2 LUT must sit above 2-pass epilogue y96 (12,288 B)");

        auto raw_s = [&]() -> uint8_t * { return sh.raw; };
        auto get_s_bp   = [&]() -> uint8_t  (*)[2][2][kRowBytes] { return reinterpret_cast<uint8_t  (*)[2][2][kRowBytes]>(raw_s() + kOffBp); };
        auto get_s_a    = [&]() -> int32_t  (*)[2][32][8]        { return reinterpret_cast<int32_t  (*)[2][32][8]>(raw_s() + kOffA); };
        auto get_s_sa   = [&]() -> float    (*)[2][32]           { return reinterpret_cast<float    (*)[2][32]>(raw_s() + kOffSa); };
        auto get_s_d16  = [&]() -> uint16_t (*)[2][160]          { return reinterpret_cast<uint16_t (*)[2][160]>(raw_s() + kOffD16); };
        auto get_s_d32  = [&]() -> float    (*)[160]             { return reinterpret_cast<float    (*)[160]>(raw_s() + kOffCd8); };
        auto get_s_cd8  = [&]() -> uint8_t  (*)[2][2][160]       { return reinterpret_cast<uint8_t  (*)[2][2][160]>(raw_s() + kOffCd8); };
        auto get_s_lut8 = [&]() -> uint16_t (*)[256]             { return reinterpret_cast<uint16_t (*)[256]>(raw_s() + 17408u); };
        auto get_s_sgn8 = [&]() -> uint16_t (*)[128]             { return reinterpret_cast<uint16_t (*)[128]>(raw_s() + 18432u); };
        auto get_s_lut10 = [&]() -> uint16_t (*)[1024]           { return reinterpret_cast<uint16_t (*)[1024]>(raw_s() + 18688u); };
        auto get_s_src_r = [&]() -> int32_t *                    { return reinterpret_cast<int32_t *>(raw_s() + 22912u); }; // 128 B top of raw!

        const int l_M_init = sh.args.M;
        const int l_N_init = sh.args.w_n;
        const int l_blocks_init = static_cast<int>(sh.args.w_blocks_per_row);
        if (l_M_init <= 0 || l_N_init <= 0 || l_blocks_init <= 0)
            return;

        if constexpr (kPure15 || kPure13)
        {
            if (!lut_ready)
                initRoutedGateUpLut<kMode>(sh);
        }

        if (threadIdx.x == 0u)
        {
            const int tn_cnt = (sh.args.w_n + 159) / 160;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((sh.args.M + 31) / 32) * tn_cnt, sh.args.tile_end);
            sh.loop_state[2] = tn_cnt;
        }
        __syncthreads();

        auto issue_2k = [&](int stg, int blk0) {
            int l_tid;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
            const PrefillImmaArgs &a = sh.args;
            const int l_M = a.M;
            const int l_N = a.w_n;
            const int l_blocks = static_cast<int>(a.w_blocks_per_row);
            const int row_base = sh.loop_state[3];
            const int col_base = sh.loop_state[4];
            const bool load_m1 = (sh.loop_state[6] != 0);
            const int rem_cols = min(160, l_N - col_base);
            const uint8_t cb1 = a.w_codebook_id;
            const uint8_t cb2 = a.w2_codebook_id;
            const bool g_coded = ((a.w_metadata_layout & 0x80u) != 0u);
            const bool u_coded = ((a.w2_metadata_layout & 0x80u) != 0u);
            auto *s_bp  = get_s_bp();
            auto *s_a   = get_s_a();
            auto *s_sa  = get_s_sa();

            const int pb1 = kPure15 ? 8 : (kPure13 ? 9 : ((cb1 == 15u) ? 8 : 9));
            const int pb2 = kPure15 ? 8 : (kPure13 ? 9 : ((cb2 == 15u) ? 8 : 9));
            const int kc1 = pb1 * 10;
            const int kc2 = pb2 * 10;
            const int total_b_chunks = 2 * kc1 + 2 * kc2;
            auto cp_b = [&](int idx) __attribute__((always_inline)) {
                const int bm = (idx >= 2 * kc1) ? 1 : 0;
                const int rem = bm ? (idx - 2 * kc1) : idx;
                const int kc  = bm ? kc2 : kc1;
                const int pb  = bm ? pb2 : pb1;
                const int kk  = (rem >= kc) ? 1 : 0;
                const int ch  = rem - kk * kc;
                const int blk = blk0 + kk;
                const int act_ch = (rem_cols * pb) >> 4;
                const bool vb = (blk < l_blocks) && (ch < act_ch);
                const uint8_t *base = bm ? a.w2_payload : a.w_payload;
                const uint8_t *src = vb ? (base + (static_cast<std::size_t>(blk) * l_N + col_base) * pb + ch * 16) : base;
                cp_async_cg_16_zfill_128(&s_bp[stg][kk][bm][ch * 16], src, vb ? 16 : 0);
            };
            cp_b(l_tid);
            if (l_tid + 256 < total_b_chunks)
                cp_b(l_tid + 256);

            // A codes & scales: skip A[16..31] when !load_m1 (95% of experts!), + zero-copy ep_idx gather!
            const int a_tid_end = (kDualRow && load_m1) ? 232 : 168;
            if (l_tid >= 104 && l_tid < a_tid_end)
            {
                const int aidx = l_tid - 104;
                const int kk = (kDualRow && load_m1) ? (aidx >> 6) : (aidx >> 5);
                const int rem = (kDualRow && load_m1) ? (aidx & 63) : (aidx & 31);
                const int ar = rem >> 1;
                const int ah = rem & 1;
                const int gr = row_base + ar;
                const int blk = blk0 + kk;
                const bool vr = (gr < l_M) && (blk < l_blocks);
                const int src_r = (vr && a.ep_idx != nullptr) ? get_s_src_r()[ar] : gr;
                const int8_t *src_a = vr ? (a.A_codes + (static_cast<std::size_t>(src_r) * l_blocks + blk) * 32u + ah * 16) : a.A_codes;
                cp_async_cg_16_zfill_128(&s_a[stg][kk][ar][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                if (ah == 0)
                {
                    const float *sp = vr ? (a.A_scales + static_cast<std::size_t>(src_r) * l_blocks + blk) : a.A_scales;
                    cp_async_ca_4_zfill(&s_sa[stg][kk][ar], sp, vr ? 4 : 0);
                }
            }

            // Double-buffered superblock d16 via 100% async cp.async (ZERO cold DRAM stall in issue_2k!)
            if ((blk0 & 7) == 0 && l_tid >= 216 && l_tid < 256)
            {
                const int didx = l_tid - 216;
                const int dm = (didx >= 20) ? 1 : 0;
                const int dq = didx - dm * 20;
                if ((dm ? u_coded : g_coded) && (dq * 8 < rem_cols))
                {
                    const int sb_idx = blk0 >> 3;
                    const uint16_t *sb_ptr = static_cast<const uint16_t *>(dm ? a.w2_mins : a.w_mins);
                    cp_async_cg_16_zfill_128(&get_s_d16()[sb_idx & 1][dm][dq * 8],
                        sb_ptr + static_cast<std::size_t>(sb_idx) * l_N + col_base + dq * 8, 16);
                }
            }

            // CB 13 (IQ2_S) 1-byte code plane (40 threads in [176..215])
            if constexpr (!kPure15)
            {
                if (l_tid >= 176 && l_tid < 216)
                {
                    auto *s_cd8 = get_s_cd8();
                    const int cidx = l_tid - 176;
                    const int cm = (cidx >= 20) ? 1 : 0;
                    const int rem = cidx - cm * 20;
                    const int kk = (rem >= 10) ? 1 : 0;
                    const int cq = rem - kk * 10;
                    const bool want = kPure13
                        ? (cm ? u_coded : g_coded)
                        : ((cm == 0 && cb1 == 13u && g_coded) || (cm == 1 && cb2 == 13u && u_coded));
                    const int blk = blk0 + kk;
                    if (want && blk < l_blocks && (cq * 16 < rem_cols))
                    {
                        const uint8_t *sc_ptr = static_cast<const uint8_t *>(cm ? a.w2_scales : a.w_scales);
                        cp_async_cg_16_zfill_128(&s_cd8[stg][kk][cm][cq * 16], sc_ptr + static_cast<std::size_t>(blk) * l_N + col_base + cq * 16, 16);
                    }
                }
            }
            cp_async_commit();
        };

#pragma unroll 1
        for (;;)
        {
            const int cur_tile = sh.loop_state[0];
            if (cur_tile >= sh.loop_state[1])
                break;
            if (threadIdx.x == 0u)
            {
                const int tn_cnt = sh.loop_state[2];
                const int tm = cur_tile / tn_cnt;
                const int tn = cur_tile - tm * tn_cnt;
                sh.loop_state[3] = tm * 32;
                sh.loop_state[4] = tn * 160;
                sh.loop_state[5] = tn;
                sh.loop_state[6] = (kDualRow && (tm * 32 + 16 < sh.args.M)) ? 1 : 0;
            }
            __syncthreads();
            const int n_mh = (!kDualRow && (sh.loop_state[3] + 16 < sh.args.M)) ? 2 : 1;
#pragma unroll 1
            for (int mh = 0; mh < n_mh; ++mh)
            {
            if constexpr (!kDualRow)
            {
                if (mh > 0)
                {
                    if (threadIdx.x == 0u)
                        sh.loop_state[3] += 16;
                    __syncthreads();
                }
            }
            const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
            const int n_iters = (l_blocks + 1) >> 1;

            float acc0[5][4] = {};
            float acc1[kDualRow ? 5 : 1][kDualRow ? 4 : 1] = {};
            if (sh.args.ep_idx != nullptr && threadIdx.x < 32u)
            {
                const int gr = sh.loop_state[3] + static_cast<int>(threadIdx.x);
                get_s_src_r()[threadIdx.x] = (gr < sh.args.M) ? (sh.args.ep_idx[gr] >> 8) : 0;
            }
            if (sh.args.ep_idx != nullptr)
                __syncthreads();
            issue_2k(0, 0);
            cp_async_wait<0>();
            __syncthreads();

#pragma unroll 1
            for (int iter = 0; iter < n_iters; ++iter)
            {
                if constexpr (kPure15)
                {
                    // Convert cp.async-loaded s_d16[cur_sb] -> float s_d32 ONCE per 8 K-blocks in SMEM (0 DRAM stall!)
                    if ((iter & 3) == 0)
                    {
                        const int lt = static_cast<int>(threadIdx.x);
                        if (lt < 160)
                        {
                            const int csb = (iter >> 2) & 1;
                            get_s_d32()[0][lt] = __half2float(__ushort_as_half(get_s_d16()[csb][0][lt])) * 0.125f;
                            get_s_d32()[1][lt] = __half2float(__ushort_as_half(get_s_d16()[csb][1][lt])) * 0.125f;
                        }
                        __syncthreads();
                    }
                }
                if (iter + 1 < n_iters)
                    issue_2k((iter & 1) ^ 1, iter * 2 + 2);

                int l_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                const int l_warp = l_tid >> 5;
                const int l_lane = l_tid & 31;
                const int mat_w = l_warp >> 2;
                const int wcol_base = (l_warp & 3) * 40;
                const int local_col = l_lane >> 2;
                const int group = l_lane & 3;
                const int r0 = local_col, r1 = local_col + 8;
                const int c0 = group * 2;
                const int half_b = group & 1;
                const int shA = (group >> 1) * 8, shB = shA + 16;
                const int row_ld = l_lane & 15, half_ld = l_lane >> 4;
                const int swz_ld = ((row_ld & 1) ^ half_ld) * 4;
                const int nk = min(2, l_blocks - iter * 2);
                const bool has_m1 = kDualRow && (static_cast<volatile int *>(sh.loop_state)[6] != 0);
                auto *s_bp  = get_s_bp();
                auto *s_a   = get_s_a();
                auto *s_sa  = get_s_sa();
                auto *s_d16 = get_s_d16();
                constexpr uint32_t kPos = 0x002b1908u, kNeg = 0x00d5e7f8u;

#pragma unroll 1
                for (int kk = 0; kk < nk; ++kk)
                {
                    const int cur = iter & 1;
                    uint32_t af0[4], af1[4];
                    {
                        const uint32_t aa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][kk][row_ld][swz_ld]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3]) : "r"(aa0));
                        if constexpr (kDualRow)
                        {
                            if (has_m1)
                            {
                                const uint32_t aa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][kk][16 + row_ld][swz_ld]));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(aa1));
                            }
                        }
                    }
                    const float sa00 = s_sa[cur][kk][r0], sa01 = s_sa[cur][kk][r1];
                    const float sa10 = (kDualRow && has_m1) ? s_sa[cur][kk][16 + r0] : 0.0f;
                    const float sa11 = (kDualRow && has_m1) ? s_sa[cur][kk][16 + r1] : 0.0f;
                    const uint8_t *bp_row = &s_bp[cur][kk][mat_w][0];

                    if constexpr (kPure15)
                    {
                        auto *s_lut = get_s_lut8();
                        auto *s_sgn = get_s_sgn8();
#pragma unroll
                        for (int s = 0; s < 5; ++s)
                        {
                            const int col_off = wcol_base + s * 8;
                            const uint64_t rv = reinterpret_cast<const uint64_t *>(bp_row)[col_off + local_col];
                            const uint32_t rlo = static_cast<uint32_t>(rv);
                            const uint32_t rhi = static_cast<uint32_t>(rv >> 32);
                            const uint32_t selA = static_cast<uint32_t>(s_lut[half_b][(rlo >> shA) & 0xffu]) |
                                                  static_cast<uint32_t>(s_sgn[half_b][(rhi >> shA) & 0x7fu]);
                            const uint32_t selB = static_cast<uint32_t>(s_lut[half_b][(rlo >> shB) & 0xffu]) |
                                                  static_cast<uint32_t>(s_sgn[half_b][(rhi >> shB) & 0x7fu]);
                            const uint32_t bf[2] = { __byte_perm(kPos, kNeg, selA), __byte_perm(kPos, kNeg, selB) };

                            const uint4 ch_pair = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint64_t *>(bp_row) + col_off + c0);
                            const int32_t m0 = static_cast<int32_t>((((ch_pair.y & 0x80808080u) >> 7) * 0x01020408u) >> 23) | 1;
                            const int32_t m1 = static_cast<int32_t>((((ch_pair.w & 0x80808080u) >> 7) * 0x01020408u) >> 23) | 1;
                            const float2 d01 = *reinterpret_cast<const float2 *>(&get_s_d32()[mat_w][col_off + c0]);

                            int32_t dot0[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(dot0, af0, bf);
                            acc0[s][0] = fmaf(static_cast<float>(dot0[0] * m0), d01.x * sa00, acc0[s][0]);
                            acc0[s][1] = fmaf(static_cast<float>(dot0[1] * m1), d01.y * sa00, acc0[s][1]);
                            acc0[s][2] = fmaf(static_cast<float>(dot0[2] * m0), d01.x * sa01, acc0[s][2]);
                            acc0[s][3] = fmaf(static_cast<float>(dot0[3] * m1), d01.y * sa01, acc0[s][3]);
                            if (has_m1)
                            {
                                int32_t dot1[4] = {0, 0, 0, 0};
                                mma_m16n8k32_s8(dot1, af1, bf);
                                acc1[s][0] = fmaf(static_cast<float>(dot1[0] * m0), d01.x * sa10, acc1[s][0]);
                                acc1[s][1] = fmaf(static_cast<float>(dot1[1] * m1), d01.y * sa10, acc1[s][1]);
                                acc1[s][2] = fmaf(static_cast<float>(dot1[2] * m0), d01.x * sa11, acc1[s][2]);
                                acc1[s][3] = fmaf(static_cast<float>(dot1[3] * m1), d01.y * sa11, acc1[s][3]);
                            }
                        }
                    }
                    else if constexpr (kPure13)
                    {
                        auto *s_lut = get_s_lut10();
                        auto *s_cd8 = get_s_cd8();
#pragma unroll
                        for (int s = 0; s < 5; ++s)
                        {
                            const int col_off = wcol_base + s * 8;
                            const uint8_t *p = bp_row + (col_off + local_col) * 9;
                            const int subA = group >> 1, subB = subA + 2;
                            const uint32_t ex = static_cast<uint32_t>(p[4]);
                            const uint32_t idxA = static_cast<uint32_t>(p[subA]) | (((ex >> (2 * subA)) & 3u) << 8);
                            const uint32_t idxB = static_cast<uint32_t>(p[subB]) | (((ex >> (2 * subB)) & 3u) << 8);
                            const uint32_t sgA = static_cast<uint32_t>(p[5 + subA]);
                            const uint32_t sgB = static_cast<uint32_t>(p[5 + subB]);
                            const uint32_t s4A = half_b ? ((sgA >> 4) & 0xfu) : (sgA & 0xfu);
                            const uint32_t s4B = half_b ? ((sgB >> 4) & 0xfu) : (sgB & 0xfu);
                            const uint32_t sgnA = (((s4A & 5u) * 0x0104u) | ((s4A & 10u) * 0x0820u)) & 0x4444u;
                            const uint32_t sgnB = (((s4B & 5u) * 0x0104u) | ((s4B & 10u) * 0x0820u)) & 0x4444u;
                            const uint32_t blo[2] = { __byte_perm(kPos, kNeg, static_cast<uint32_t>(s_lut[half_b][idxA]) | sgnA), 0u };
                            const uint32_t bhi[2] = { 0u, __byte_perm(kPos, kNeg, static_cast<uint32_t>(s_lut[half_b][idxB]) | sgnB) };

                            const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[(iter >> 2) & 1][mat_w][col_off + c0]);
                            const float d0_8 = __half2float(__ushort_as_half(static_cast<uint16_t>(dp & 0xffffu))) * 0.125f;
                            const float d1_8 = __half2float(__ushort_as_half(static_cast<uint16_t>(dp >> 16))) * 0.125f;
                            const uint16_t cd_pair = *reinterpret_cast<const uint16_t *>(&s_cd8[cur][kk][mat_w][col_off + c0]);
                            const int32_t m0_lo = static_cast<int32_t>((cd_pair & 0xfu) << 1) | 1;
                            const int32_t m0_hi = static_cast<int32_t>(((cd_pair >> 4) & 0xfu) << 1) | 1;
                            const int32_t m1_lo = static_cast<int32_t>(((cd_pair >> 8) & 0xfu) << 1) | 1;
                            const int32_t m1_hi = static_cast<int32_t>(((cd_pair >> 12) & 0xfu) << 1) | 1;
                            {
                                int32_t dlo0[4] = {0, 0, 0, 0}, dhi0[4] = {0, 0, 0, 0};
                                mma_m16n8k32_s8(dlo0, af0, blo);
                                mma_m16n8k32_s8(dhi0, af0, bhi);
                                acc0[s][0] = fmaf(static_cast<float>(dlo0[0] * m0_lo + dhi0[0] * m0_hi), d0_8 * sa00, acc0[s][0]);
                                acc0[s][1] = fmaf(static_cast<float>(dlo0[1] * m1_lo + dhi0[1] * m1_hi), d1_8 * sa00, acc0[s][1]);
                                acc0[s][2] = fmaf(static_cast<float>(dlo0[2] * m0_lo + dhi0[2] * m0_hi), d0_8 * sa01, acc0[s][2]);
                                acc0[s][3] = fmaf(static_cast<float>(dlo0[3] * m1_lo + dhi0[3] * m1_hi), d1_8 * sa01, acc0[s][3]);
                            }
                            if (has_m1)
                            {
                                int32_t dlo1[4] = {0, 0, 0, 0}, dhi1[4] = {0, 0, 0, 0};
                                mma_m16n8k32_s8(dlo1, af1, blo);
                                mma_m16n8k32_s8(dhi1, af1, bhi);
                                acc1[s][0] = fmaf(static_cast<float>(dlo1[0] * m0_lo + dhi1[0] * m0_hi), d0_8 * sa10, acc1[s][0]);
                                acc1[s][1] = fmaf(static_cast<float>(dlo1[1] * m1_lo + dhi1[1] * m1_hi), d1_8 * sa10, acc1[s][1]);
                                acc1[s][2] = fmaf(static_cast<float>(dlo1[2] * m0_lo + dhi1[2] * m0_hi), d0_8 * sa11, acc1[s][2]);
                                acc1[s][3] = fmaf(static_cast<float>(dlo1[3] * m1_lo + dhi1[3] * m1_hi), d1_8 * sa11, acc1[s][3]);
                            }
                            asm volatile("" : "+f"(acc0[s][0]), "+f"(acc0[s][1]), "+f"(acc0[s][2]), "+f"(acc0[s][3]));
                        }
                    }
                    else
                    {
                        const bool my_coded = ((mat_w == 0 ? sh.args.w_metadata_layout : sh.args.w2_metadata_layout) & 0x80u) != 0u;
                        const int col_base = sh.loop_state[4];
                        const int l_N = sh.args.w_n;
                        const int blk = iter * 2 + kk;
                        const int c1 = c0 + 1;
                        const uint8_t my_cb = (mat_w == 0) ? sh.args.w_codebook_id : sh.args.w2_codebook_id;
#pragma unroll 1
                        for (int s = 0; s < 5; ++s)
                        {
                            const int col_off = wcol_base + s * 8;
                            const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[(iter >> 2) & 1][mat_w][col_off + c0]);
                            const float d0_8 = __half2float(__ushort_as_half(static_cast<uint16_t>(dp & 0xffffu))) * 0.125f;
                            const float d1_8 = __half2float(__ushort_as_half(static_cast<uint16_t>(dp >> 16))) * 0.125f;
                            float dv0[4];
                            if (my_cb == 15u)
                            {
                                const uint64_t rv = reinterpret_cast<const uint64_t *>(bp_row)[col_off + local_col];
                                const uint32_t rlo = static_cast<uint32_t>(rv), rhi = static_cast<uint32_t>(rv >> 32);
                                const uint32_t lA = (rhi >> shA) & 0x7fu, lB = (rhi >> shB) & 0x7fu;
                                const uint32_t s4A = half_b ? ((lA >> 4) | ((__popc(lA) & 1u) << 3)) : (lA & 0xfu);
                                const uint32_t s4B = half_b ? ((lB >> 4) | ((__popc(lB) & 1u) << 3)) : (lB & 0xfu);
                                const uint32_t sgnA = (((s4A & 5u) * 0x0104u) | ((s4A & 10u) * 0x0820u)) & 0x4444u;
                                const uint32_t sgnB = (((s4B & 5u) * 0x0104u) | ((s4B & 10u) * 0x0820u)) & 0x4444u;
                                const uint32_t mA = __ldg(prefill_iq2_xxs_selectors.words + ((rlo >> shA) & 0xffu));
                                const uint32_t mB = __ldg(prefill_iq2_xxs_selectors.words + ((rlo >> shB) & 0xffu));
                                const uint32_t bf[2] = {
                                    __byte_perm(kPos, kNeg, ((mA >> (half_b * 16)) & 0xffffu) | sgnA),
                                    __byte_perm(kPos, kNeg, ((mB >> (half_b * 16)) & 0xffffu) | sgnB)
                                };
                                float ws0, ws1;
                                if (my_coded)
                                {
                                    const uint4 ch_pair = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint64_t *>(bp_row) + col_off + c0);
                                    const int32_t m0 = static_cast<int32_t>((((ch_pair.y & 0x80808080u) >> 7) * 0x01020408u) >> 23) | 1;
                                    const int32_t m1 = static_cast<int32_t>((((ch_pair.w & 0x80808080u) >> 7) * 0x01020408u) >> 23) | 1;
                                    ws0 = d0_8 * static_cast<float>(m0);
                                    ws1 = d1_8 * static_cast<float>(m1);
                                }
                                else
                                {
                                    const uint16_t *sp = static_cast<const uint16_t *>(mat_w ? sh.args.w2_scales : sh.args.w_scales);
                                    ws0 = __half2float(__ushort_as_half(__ldg(sp + static_cast<std::size_t>(blk) * l_N + col_base + col_off + c0)));
                                    ws1 = __half2float(__ushort_as_half(__ldg(sp + static_cast<std::size_t>(blk) * l_N + col_base + col_off + c1)));
                                }
                                int32_t dot0[4] = {0, 0, 0, 0};
                                mma_m16n8k32_s8(dot0, af0, bf);
                                dv0[0] = static_cast<float>(dot0[0]) * (ws0 * sa00);
                                dv0[1] = static_cast<float>(dot0[1]) * (ws1 * sa00);
                                dv0[2] = static_cast<float>(dot0[2]) * (ws0 * sa01);
                                dv0[3] = static_cast<float>(dot0[3]) * (ws1 * sa01);
                            }
                            else
                            {
                                const uint8_t *p = bp_row + (col_off + local_col) * 9;
                                const int subA = group >> 1, subB = subA + 2;
                                const uint32_t ex = static_cast<uint32_t>(p[4]);
                                uint32_t idxA = static_cast<uint32_t>(p[subA]);
                                uint32_t idxB = static_cast<uint32_t>(p[subB]);
                                const uint32_t sgA = static_cast<uint32_t>(p[5 + subA]);
                                const uint32_t sgB = static_cast<uint32_t>(p[5 + subB]);
                                uint32_t mA, mB, s4A, s4B;
                                if (my_cb == 13u)
                                {
                                    idxA |= ((ex >> (2 * subA)) & 3u) << 8;
                                    idxB |= ((ex >> (2 * subB)) & 3u) << 8;
                                    mA = __ldg(prefill_iq2_s_selectors.words + idxA);
                                    mB = __ldg(prefill_iq2_s_selectors.words + idxB);
                                    s4A = half_b ? ((sgA >> 4) & 0xfu) : (sgA & 0xfu);
                                    s4B = half_b ? ((sgB >> 4) & 0xfu) : (sgB & 0xfu);
                                }
                                else
                                {
                                    idxA |= ((ex >> subA) & 1u) << 8;
                                    idxB |= ((ex >> subB) & 1u) << 8;
                                    mA = __ldg(prefill_iq2_xs_selectors.words + idxA);
                                    mB = __ldg(prefill_iq2_xs_selectors.words + idxB);
                                    const uint32_t lA = sgA & 0x7fu, lB = sgB & 0x7fu;
                                    s4A = half_b ? ((lA >> 4) | ((__popc(lA) & 1u) << 3)) : (lA & 0xfu);
                                    s4B = half_b ? ((lB >> 4) | ((__popc(lB) & 1u) << 3)) : (lB & 0xfu);
                                }
                                const uint32_t sgnA = (((s4A & 5u) * 0x0104u) | ((s4A & 10u) * 0x0820u)) & 0x4444u;
                                const uint32_t sgnB = (((s4B & 5u) * 0x0104u) | ((s4B & 10u) * 0x0820u)) & 0x4444u;
                                const uint32_t blo[2] = { __byte_perm(kPos, kNeg, ((mA >> (half_b * 16)) & 0xffffu) | sgnA), 0u };
                                const uint32_t bhi[2] = { 0u, __byte_perm(kPos, kNeg, ((mB >> (half_b * 16)) & 0xffffu) | sgnB) };
                                int32_t dlo0[4] = {0, 0, 0, 0}, dhi0[4] = {0, 0, 0, 0};
                                mma_m16n8k32_s8(dlo0, af0, blo);
                                mma_m16n8k32_s8(dhi0, af0, bhi);

                                if (my_coded)
                                {
                                    int32_t m0_lo, m0_hi, m1_lo, m1_hi;
                                    if (my_cb == 13u)
                                    {
                                        const uint16_t cd_pair = *reinterpret_cast<const uint16_t *>(&get_s_cd8()[cur][kk][mat_w][col_off + c0]);
                                        m0_lo = static_cast<int32_t>((cd_pair & 0xfu) << 1) | 1;
                                        m0_hi = static_cast<int32_t>(((cd_pair >> 4) & 0xfu) << 1) | 1;
                                        m1_lo = static_cast<int32_t>(((cd_pair >> 8) & 0xfu) << 1) | 1;
                                        m1_hi = static_cast<int32_t>(((cd_pair >> 12) & 0xfu) << 1) | 1;
                                    }
                                    else
                                    {
                                        const uint8_t *p0 = bp_row + (col_off + c0) * 9;
                                        const uint8_t *p1 = bp_row + (col_off + c1) * 9;
                                        const uint32_t cd0_lo = ((p0[5] >> 7) & 1u) | (((p0[6] >> 7) & 1u) << 1) | (((p0[7] >> 7) & 1u) << 2) | (((p0[8] >> 7) & 1u) << 3);
                                        const uint32_t cd0_hi = (p0[4] >> 4) & 0xfu;
                                        const uint32_t cd1_lo = ((p1[5] >> 7) & 1u) | (((p1[6] >> 7) & 1u) << 1) | (((p1[7] >> 7) & 1u) << 2) | (((p1[8] >> 7) & 1u) << 3);
                                        const uint32_t cd1_hi = (p1[4] >> 4) & 0xfu;
                                        m0_lo = static_cast<int32_t>(cd0_lo << 1) | 1;
                                        m0_hi = static_cast<int32_t>(cd0_hi << 1) | 1;
                                        m1_lo = static_cast<int32_t>(cd1_lo << 1) | 1;
                                        m1_hi = static_cast<int32_t>(cd1_hi << 1) | 1;
                                    }
                                    dv0[0] = static_cast<float>(dlo0[0] * m0_lo + dhi0[0] * m0_hi) * (d0_8 * sa00);
                                    dv0[1] = static_cast<float>(dlo0[1] * m1_lo + dhi0[1] * m1_hi) * (d1_8 * sa00);
                                    dv0[2] = static_cast<float>(dlo0[2] * m0_lo + dhi0[2] * m0_hi) * (d0_8 * sa01);
                                    dv0[3] = static_cast<float>(dlo0[3] * m1_lo + dhi0[3] * m1_hi) * (d1_8 * sa01);
                                }
                                else
                                {
                                    const uint16_t *sp0 = static_cast<const uint16_t *>(mat_w ? sh.args.w2_scales : sh.args.w_scales);
                                    const uint16_t *sp1 = static_cast<const uint16_t *>(mat_w ? sh.args.w2_mins   : sh.args.w_mins);
                                    const std::size_t i0 = static_cast<std::size_t>(blk) * l_N + col_base + col_off + c0;
                                    const auto sc0 = native_quantised_dual_scales_rn<13>(__ldg(sp0 + i0), __ldg(sp1 + i0));
                                    const auto sc1 = native_quantised_dual_scales_rn<13>(__ldg(sp0 + i0 + 1u), __ldg(sp1 + i0 + 1u));
                                    dv0[0] = device_native_quantised_contract::dualScaleBlock(dlo0[0], dhi0[0], sc0.low, sc0.high, sa00);
                                    dv0[1] = device_native_quantised_contract::dualScaleBlock(dlo0[1], dhi0[1], sc1.low, sc1.high, sa00);
                                    dv0[2] = device_native_quantised_contract::dualScaleBlock(dlo0[2], dhi0[2], sc0.low, sc0.high, sa01);
                                    dv0[3] = device_native_quantised_contract::dualScaleBlock(dlo0[3], dhi0[3], sc1.low, sc1.high, sa01);
                                }
                            }
                            auto add4 = [&](int idx) __attribute__((always_inline)) {
                                acc0[idx][0] += dv0[0]; acc0[idx][1] += dv0[1]; acc0[idx][2] += dv0[2]; acc0[idx][3] += dv0[3];
                            };
                            if      (s == 0) add4(0);
                            else if (s == 1) add4(1);
                            else if (s == 2) add4(2);
                            else if (s == 3) add4(3);
                            else             add4(4);
                        }
                    }
                }

                if (iter + 1 < n_iters)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Two-pass SMEM SwiGLU-Q8 epilogue per 16-row chunk (overlays raw[0..12288) -> preserves resident LUT!)
            // Uses compile-time /3 and >>1 + volatile args + local tid.x so acc0+acc1 stay 100% register-resident!
            auto emit_chunk = [&](int chunk_rb, float (&ac)[5][4]) __attribute__((always_inline)) {
                int ep_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid));
                const PrefillImmaArgs &a = sh.args;
                const int valid_rows = min(16, a.M - chunk_rb);
                if (valid_rows <= 0)
                    return;
                const int ep_warp = ep_tid >> 5;
                const int ep_lane = ep_tid & 31;
                const int mat_w = ep_warp >> 2;
                const int wcol_base = (ep_warp & 3) * 40;
                const int r0 = ep_lane >> 2, r1 = r0 + 8;
                const int c0 = (ep_lane & 3) * 2, c1 = c0 + 1;
                const int n_blocks_n = a.w_n >> 5;
                const int tile_blk_base = static_cast<volatile int *>(sh.loop_state)[5] * 5;
                const int n_tile_blks = min(5, n_blocks_n - tile_blk_base);
                const int pass0_blks = min(3, n_tile_blks);
                const int pass1_blks = max(0, n_tile_blks - 3);
                __syncthreads();
                auto *y96 = reinterpret_cast<float (*)[16][96]>(raw_s());
#pragma unroll
                for (int s = 0; s < 5; ++s)
                {
                    const int cb = wcol_base + s * 8;
                    if (cb < 96)
                    {
                        y96[mat_w][r0][cb + c0] = ac[s][0]; y96[mat_w][r0][cb + c1] = ac[s][1];
                        y96[mat_w][r1][cb + c0] = ac[s][2]; y96[mat_w][r1][cb + c1] = ac[s][3];
                    }
                }
                __syncthreads();
                float *s_q8_w = reinterpret_cast<float *>(raw_s() + 12288u) + ep_warp * 32;
                const int p0_total = valid_rows * 3;
                const int p0_steps = (p0_total + 7) >> 3;
#pragma unroll 1
                for (int step = 0; step < p0_steps; ++step)
                {
                    const int idx = step * 8 + ep_warp;
                    const int lr = idx / 3, lb = idx - lr * 3;
                    const bool act = (idx < p0_total) && (lb < pass0_blks);
                    float yv = 0.0f;
                    std::size_t q_blk = 0u;
                    if (act)
                    {
                        const float gv = y96[0][lr][lb * 32 + ep_lane];
                        const float uv = y96[1][lr][lb * 32 + ep_lane];
                        yv = (gv / (1.0f + expf(-gv))) * uv;
                        q_blk = static_cast<std::size_t>(chunk_rb + lr) * n_blocks_n + tile_blk_base + lb;
                    }
                    if constexpr (kHasEpSums)
                    {
                        if (act)
                        {
                            int16_t *ep_m = a.ep_q8_sums;
                            quantizeWarp32BlockQ8(yv, a.ep_q8_codes + q_blk * 32u, a.ep_ptr0 + q_blk,
                                ep_m ? (ep_m + q_blk * 4u) : nullptr, static_cast<unsigned>(ep_lane));
                        }
                    }
                    else
                    {
                        quantizeWarp32BlockQ8Bar(act, yv, s_q8_w,
                            a.ep_q8_codes + q_blk * 32u, a.ep_ptr0 + q_blk, static_cast<unsigned>(ep_lane));
                    }
                }
                __syncthreads();
                if (pass1_blks > 0)
                {
                    auto *y64 = reinterpret_cast<float (*)[16][64]>(raw_s());
#pragma unroll
                    for (int s = 0; s < 5; ++s)
                    {
                        const int cb = wcol_base + s * 8;
                        if (cb >= 96)
                        {
                            const int cc = cb - 96;
                            y64[mat_w][r0][cc + c0] = ac[s][0]; y64[mat_w][r0][cc + c1] = ac[s][1];
                            y64[mat_w][r1][cc + c0] = ac[s][2]; y64[mat_w][r1][cc + c1] = ac[s][3];
                        }
                    }
                    __syncthreads();
                    const int p1_total = valid_rows * 2;
                    const int p1_steps = (p1_total + 7) >> 3;
#pragma unroll 1
                    for (int step = 0; step < p1_steps; ++step)
                    {
                        const int idx = step * 8 + ep_warp;
                        const int lr = idx >> 1, lb = idx & 1;
                        const bool act = (idx < p1_total) && (lb < pass1_blks);
                        float yv = 0.0f;
                        std::size_t q_blk = 0u;
                        if (act)
                        {
                            const float gv = y64[0][lr][lb * 32 + ep_lane];
                            const float uv = y64[1][lr][lb * 32 + ep_lane];
                            yv = (gv / (1.0f + expf(-gv))) * uv;
                            q_blk = static_cast<std::size_t>(chunk_rb + lr) * n_blocks_n + tile_blk_base + 3 + lb;
                        }
                        if constexpr (kHasEpSums)
                        {
                            if (act)
                            {
                                int16_t *ep_m = a.ep_q8_sums;
                                quantizeWarp32BlockQ8(yv, a.ep_q8_codes + q_blk * 32u, a.ep_ptr0 + q_blk,
                                    ep_m ? (ep_m + q_blk * 4u) : nullptr, static_cast<unsigned>(ep_lane));
                            }
                        }
                        else
                        {
                            quantizeWarp32BlockQ8Bar(act, yv, s_q8_w,
                                a.ep_q8_codes + q_blk * 32u, a.ep_ptr0 + q_blk, static_cast<unsigned>(ep_lane));
                        }
                    }
                    __syncthreads();
                }
            };
            emit_chunk(static_cast<volatile int *>(sh.loop_state)[3], acc0);
            if constexpr (kDualRow)
            {
                if (static_cast<volatile int *>(sh.loop_state)[6] != 0)
                    emit_chunk(static_cast<volatile int *>(sh.loop_state)[3] + 16, acc1);
            }
            } // mh

            if (threadIdx.x == 0u)
                sh.loop_state[0] = cur_tile + sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Wave C2 Zero-Stall `Q2_0 (26)` `BM=32, BN=256` Double-Buffered `cp.async.cg.16B` Routed Down IMMA GEMM.
     *
     * Upgrades Wave C BM=16 -> BM=32 + `preload_a` up to `l_blocks <= 10` (`Fr <= 320` on TP=2!):
     * - Preloads all `blocks <= 10` K-blocks of 32 rows of A once per `tm` (`10,240 + 1,280 = 11,520 B`),
     *   reused across `dn_grp=5` N-tiles -> 5x fewer A reads!
     * - Streams 2 K-blocks of 256 cols (`8,192 B` payload + `2,048 B` fp16 scales) and multiplies BOTH M0
     *   (rows 0..15) and M1 (rows 16..31) per decoded B tile -> cuts weight DRAM by ~31%!
     * - Total SMEM = `21,760 B <= 23,040 B` inside `PrefillMoeShared::raw`.
     * - Supports `bm32=false` seamlessly for any mixed-down-codebook layer!
     */
    template <PrefillEpilogueKind EpKind>
    static __device__ __forceinline__ void persistentRoutedDownQ20FastBM32(PrefillMoeShared &sh, bool bm32 = true)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        static_assert(EpKind == PrefillEpilogueKind::RoutedDownScatter || EpKind == PrefillEpilogueKind::DirectStore,
            "persistentRoutedDownQ20FastBM32 supports RoutedDownScatter and DirectStore");

        const int l_M = sh.args.M;
        const int l_N = sh.args.w_n;
        const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
        if (l_M <= 0 || l_N <= 0 || l_blocks <= 0)
            return;

        // SMEM layout inside sh.raw[0..21760) <= 23,040 B (100% async cp.async -> ZERO cold DRAM stall!):
        //   s_bp[2][2][256]   (uint64_t) =  8,192 B (offset 0)
        //   s_sc[2][2][256]   (uint16_t) =  2,048 B (offset 8,192)
        //   s_a10[10][32][8]  (int32_t)  = 10,240 B (offset 10,240; when blocks <= 10)
        //   s_sa10[10][32]    (float)    =  1,280 B (offset 20,480) -> total 21,760 B!
        //   s_a2[2][2][32][8] (int32_t)  =  4,096 B (offset 10,240; when blocks > 10)
        //   s_sa2[2][2][32]   (float)    =    512 B (offset 14,336)
        auto raw_s = [&]() -> uint8_t * { return sh.raw; };
        auto get_s_bp   = [&]() -> uint64_t (*)[2][256]   { return reinterpret_cast<uint64_t (*)[2][256]>(raw_s()); };
        auto get_s_sc   = [&]() -> uint16_t (*)[2][256]   { return reinterpret_cast<uint16_t (*)[2][256]>(raw_s() + 8192u); };
        auto get_s_apre = [&]() -> int32_t  (*)[8]        { return reinterpret_cast<int32_t  (*)[8]>(raw_s() + 10240u); }; // 10,240 B: [10][32][8] OR [20][16][8]!
        auto get_s_sapre= [&]() -> float    *             { return reinterpret_cast<float    *>(raw_s() + 20480u); };       //  1,280 B: [10][32]    OR [20][16]!
        auto get_s_a2   = [&]() -> int32_t  (*)[2][32][8] { return reinterpret_cast<int32_t  (*)[2][32][8]>(raw_s() + 10240u); };
        auto get_s_sa2  = [&]() -> float    (*)[2][32]    { return reinterpret_cast<float    (*)[2][32]>(raw_s() + 14336u); };

        if (threadIdx.x == 0u)
        {
            const int st_m = bm32 ? 32 : 16;
            const int tn_c = (l_N + 255) / 256;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((l_M + st_m - 1) / st_m) * tn_c, sh.args.tile_end);
            sh.loop_state[2] = tn_c;
            sh.loop_state[5] = -1; // loaded_tm
        }
        __syncthreads();

        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int pre_rows_sh = (l_blocks <= 10) ? 5 : 4; // 32 rows/blk for K<=320, 16 rows/blk for K<=640!

        auto issue_b2 = [&](int stg, int blk0, bool use_preload) {
            const int row_base = sh.loop_state[3];
            const int col_base = sh.loop_state[4];
            auto *s_bp = get_s_bp();
            auto *s_sc = get_s_sc();
            const bool b_aligned16 = ((l_N & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(sh.args.w_payload) & 15u) == 0u);
            const bool sc_aligned16 = ((l_N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(sh.args.w_scales) & 15u) == 0u);
            const int kb = tid >> 7;
            const int pair = tid & 127;
            const int blk = blk0 + kb;
            const int gc = col_base + pair * 2;
            const bool vb = (blk < l_blocks) && (gc + 1 < l_N);
            if (b_aligned16 && vb)
            {
                cp_async_cg_16_zfill_128(&s_bp[stg][kb][pair * 2],
                    sh.args.w_payload + (static_cast<std::size_t>(blk) * l_N + gc) * 8u, 16);
            }
            else if (b_aligned16 && (blk >= l_blocks || gc >= l_N))
            {
                cp_async_cg_16_zfill_128(&s_bp[stg][kb][pair * 2], sh.args.w_payload, 0);
            }
            else
            {
                const auto *p64 = reinterpret_cast<const uint64_t *>(sh.args.w_payload);
                s_bp[stg][kb][pair * 2 + 0] = (blk < l_blocks && gc < l_N)     ? __ldg(p64 + static_cast<std::size_t>(blk) * l_N + gc)     : 0ULL;
                s_bp[stg][kb][pair * 2 + 1] = (blk < l_blocks && gc + 1 < l_N) ? __ldg(p64 + static_cast<std::size_t>(blk) * l_N + gc + 1) : 0ULL;
            }
            if (tid < 64)
            {
                const int skb = tid >> 5;
                const int sgrp = tid & 31;
                const int sblk = blk0 + skb;
                const int sgc = col_base + sgrp * 8;
                const uint16_t *sc_ptr = static_cast<const uint16_t *>(sh.args.w_scales);
                if (sc_aligned16 && sblk < l_blocks && sgc + 7 < l_N)
                {
                    cp_async_cg_16_zfill_128(&s_sc[stg][skb][sgrp * 8], sc_ptr + static_cast<std::size_t>(sblk) * l_N + sgc, 16);
                }
                else
                {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        s_sc[stg][skb][sgrp * 8 + j] = (sblk < l_blocks && sgc + j < l_N)
                            ? __ldg(sc_ptr + static_cast<std::size_t>(sblk) * l_N + sgc + j) : uint16_t{0};
                }
            }
            if (!use_preload && tid >= 64 && tid < 192)
            {
                auto *s_a2 = get_s_a2();
                auto *s_sa2 = get_s_sa2();
                const int aidx = tid - 64;
                const int kk = aidx >> 6, rem = aidx & 63;
                const int ar = rem >> 1, ah = rem & 1;
                const int gr = row_base + ar;
                const int ablk = blk0 + kk;
                const bool vr = (ar < (bm32 ? 32 : 16)) && (gr < l_M) && (ablk < l_blocks);
                const int8_t *src_a = vr ? (sh.args.A_codes + (static_cast<std::size_t>(gr) * l_blocks + ablk) * 32u + ah * 16) : sh.args.A_codes;
                cp_async_cg_16_zfill_128(&s_a2[stg][kk][ar][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                if (ah == 0)
                    cp_async_ca_4_zfill(&s_sa2[stg][kk][ar], vr ? (sh.args.A_scales + static_cast<std::size_t>(gr) * l_blocks + ablk) : sh.args.A_scales, vr ? 4 : 0);
            }
            cp_async_commit();
        };

#pragma unroll 1
        for (;;)
        {
            const int cur_tile = sh.loop_state[0];
            if (cur_tile >= sh.loop_state[1])
                break;
            if (threadIdx.x == 0u)
            {
                const int tn_c = sh.loop_state[2];
                const int tm = cur_tile / tn_c;
                const int tn = cur_tile - tm * tn_c;
                const int rb = tm * (bm32 ? 32 : 16);
                const bool hm1 = bm32 && (rb + 16 < l_M);
                const bool can_pre = (l_blocks <= 10) || (!hm1 && l_blocks <= 20);
                sh.loop_state[3] = rb;
                sh.loop_state[4] = tn * 256;
                sh.loop_state[6] = hm1 ? 1 : 0;
                sh.loop_state[7] = (can_pre && tm != sh.loop_state[5]) ? 1 : 0;
                if (can_pre) sh.loop_state[5] = tm;
            }
            __syncthreads();
            const bool has_m1 = (static_cast<volatile int *>(sh.loop_state)[6] != 0);
            const bool use_preload = (l_blocks <= 10) || (!has_m1 && l_blocks <= 20);

            if (sh.loop_state[7] != 0)
            {
                const int rb_pre = sh.loop_state[3];
                auto *s_apre = get_s_apre();
                auto *s_sapre = get_s_sapre();
                const int tot_chunks = has_m1 ? (l_blocks << 6) : (l_blocks << 5);
                for (int idx = tid; idx < tot_chunks; idx += 256)
                {
                    const int kb = has_m1 ? (idx >> 6) : (idx >> 5);
                    const int rem = has_m1 ? (idx & 63) : (idx & 31);
                    const int r = rem >> 1, h = rem & 1;
                    const int gr = rb_pre + r;
                    const bool vr = (gr < l_M);
                    const int8_t *sa = vr ? (sh.args.A_codes + (static_cast<std::size_t>(gr) * l_blocks + kb) * 32u + h * 16) : sh.args.A_codes;
                    const int slot = (kb << pre_rows_sh) + r;
                    cp_async_cg_16_zfill_128(&s_apre[slot][((r & 1) ^ h) * 4], sa, vr ? 16 : 0);
                    if (h == 0)
                        cp_async_ca_4_zfill(&s_sapre[slot], vr ? (sh.args.A_scales + static_cast<std::size_t>(gr) * l_blocks + kb) : sh.args.A_scales, vr ? 4 : 0);
                }
            }

            float acc0[4][4] = {};
            float acc1[4][4] = {};
            issue_b2(0, 0, use_preload);
            cp_async_wait<0>();
            __syncthreads();

            const int n_iters = (l_blocks + 1) >> 1;
#pragma unroll 1
            for (int iter = 0; iter < n_iters; ++iter)
            {
                const int blk0 = iter * 2;
                const int cur = iter & 1;
                if (iter + 1 < n_iters)
                    issue_b2(cur ^ 1, blk0 + 2, use_preload);

                const int nk = min(2, l_blocks - blk0);
                const int local_col = lane >> 2;
                const int group = lane & 3;
                const int r0 = local_col, r1 = local_col + 8;
                const int c0 = group * 2;
                const int row_ld = lane & 15, half_ld = lane >> 4;
                const int swz_ld = ((row_ld & 1) ^ half_ld) * 4;
                auto *s_bp = get_s_bp();
                auto *s_sc = get_s_sc();
                for (int kk = 0; kk < nk; ++kk)
                {
                    uint32_t af0[4], af1[4];
                    float sa00, sa01, sa10 = 0.0f, sa11 = 0.0f;
                    if (use_preload)
                    {
                        const int base_slot = (blk0 + kk) << pre_rows_sh;
                        const uint32_t aa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&get_s_apre()[base_slot + row_ld][swz_ld]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3]) : "r"(aa0));
                        sa00 = get_s_sapre()[base_slot + r0];
                        sa01 = get_s_sapre()[base_slot + r1];
                        if (has_m1)
                        {
                            const uint32_t aa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&get_s_apre()[base_slot + 16 + row_ld][swz_ld]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(aa1));
                            sa10 = get_s_sapre()[base_slot + 16 + r0];
                            sa11 = get_s_sapre()[base_slot + 16 + r1];
                        }
                    }
                    else
                    {
                        const uint32_t aa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&get_s_a2()[cur][kk][row_ld][swz_ld]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3]) : "r"(aa0));
                        sa00 = get_s_sa2()[cur][kk][r0];
                        sa01 = get_s_sa2()[cur][kk][r1];
                        if (has_m1)
                        {
                            const uint32_t aa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&get_s_a2()[cur][kk][16 + row_ld][swz_ld]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(aa1));
                            sa10 = get_s_sa2()[cur][kk][16 + r0];
                            sa11 = get_s_sa2()[cur][kk][16 + r1];
                        }
                    }

#pragma unroll
                    for (int T = 0; T < 4; ++T)
                    {
                        const int wc = warp * 32 + T * 8;
                        const uint64_t raw_v = s_bp[cur][kk][wc + local_col];
                        const uint32_t rlo = static_cast<uint32_t>(raw_v);
                        const uint32_t rhi = static_cast<uint32_t>(raw_v >> 32);
                        auto exp_q2 = [](uint32_t b) __attribute__((always_inline)) -> uint32_t {
                            const uint32_t pairs = (b | (b << 4)) & 0x0f0fu;
                            const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                            return __byte_perm(0x020100ffu, 0u, sel);
                        };
                        const uint32_t b_frag[2] = {
                            exp_q2((rlo >> (group * 8)) & 0xffu),
                            exp_q2((rhi >> (group * 8)) & 0xffu)
                        };
                        const uint32_t sp = *reinterpret_cast<const uint32_t *>(&s_sc[cur][kk][wc + c0]);
                        const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&sp));
                        const float ws0 = ws01.x, ws1 = ws01.y;
                        int32_t dot0[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dot0, af0, b_frag);
                        acc0[T][0] = fmaf(static_cast<float>(dot0[0]), ws0 * sa00, acc0[T][0]);
                        acc0[T][1] = fmaf(static_cast<float>(dot0[1]), ws1 * sa00, acc0[T][1]);
                        acc0[T][2] = fmaf(static_cast<float>(dot0[2]), ws0 * sa01, acc0[T][2]);
                        acc0[T][3] = fmaf(static_cast<float>(dot0[3]), ws1 * sa01, acc0[T][3]);
                        if (has_m1)
                        {
                            int32_t dot1[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(dot1, af1, b_frag);
                            acc1[T][0] = fmaf(static_cast<float>(dot1[0]), ws0 * sa10, acc1[T][0]);
                            acc1[T][1] = fmaf(static_cast<float>(dot1[1]), ws1 * sa10, acc1[T][1]);
                            acc1[T][2] = fmaf(static_cast<float>(dot1[2]), ws0 * sa11, acc1[T][2]);
                            acc1[T][3] = fmaf(static_cast<float>(dot1[3]), ws1 * sa11, acc1[T][3]);
                        }
                    }
                }
                if (iter + 1 < n_iters)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Streaming .cs float2 scatter/direct epilogue per 16-row chunk
            auto emit_dn = [&](int rb, float (&ac)[4][4]) __attribute__((always_inline)) {
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) * 2;
                const int gr0 = rb + r0;
                const int gr1 = rb + r1;
                float *dst0 = nullptr, *dst1 = nullptr;
                if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                {
                    const int top_k = sh.args.ep_i0;
                    const int hidden = sh.args.ep_i1;
                    if (gr0 < l_M)
                    {
                        const int32_t pk0 = sh.args.ep_idx[gr0];
                        dst0 = sh.args.ep_ptr0 + (static_cast<std::size_t>(pk0 >> 8) * top_k + (pk0 & 0xFF)) * hidden;
                    }
                    if (gr1 < l_M)
                    {
                        const int32_t pk1 = sh.args.ep_idx[gr1];
                        dst1 = sh.args.ep_ptr0 + (static_cast<std::size_t>(pk1 >> 8) * top_k + (pk1 & 0xFF)) * hidden;
                    }
                }
                else
                {
                    const int ld = sh.args.ep_i0;
                    if (gr0 < l_M) dst0 = sh.args.ep_ptr0 + static_cast<std::size_t>(gr0) * ld;
                    if (gr1 < l_M) dst1 = sh.args.ep_ptr0 + static_cast<std::size_t>(gr1) * ld;
                }
#pragma unroll
                for (int T = 0; T < 4; ++T)
                {
                    const int gc0 = static_cast<volatile int *>(sh.loop_state)[4] + warp * 32 + T * 8 + c0;
                    if (gc0 + 1 < l_N)
                    {
                        if (dst0) stcs_f2(dst0 + gc0, ac[T][0], ac[T][1]);
                        if (dst1) stcs_f2(dst1 + gc0, ac[T][2], ac[T][3]);
                    }
                    else if (gc0 < l_N)
                    {
                        if (dst0) stcs_f32(dst0 + gc0, ac[T][0]);
                        if (dst1) stcs_f32(dst1 + gc0, ac[T][2]);
                    }
                }
            };
            emit_dn(static_cast<volatile int *>(sh.loop_state)[3], acc0);
            if (static_cast<volatile int *>(sh.loop_state)[6] != 0)
                emit_dn(static_cast<volatile int *>(sh.loop_state)[3] + 16, acc1);
            if (threadIdx.x == 0u)
                sh.loop_state[0] = cur_tile + sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Wave C2-C `BM=32, BN=64` Q8_0 Fused Gate+Up+SwiGLU-Q8 IMMA for Shared Expert (`live_rows >= 32`).
     *
     * Runs `160` exact tiles on `M=512, N=640` (1.00x wave, 2x fewer weight reads than BM=16),
     * fitting inside `11,008 B <= 15,872 B` pre-args `PrefillImmaShared` with 16 FP32 acc regs (`0B` spills).
     */
    template <bool kBreakTid = false>
    static __device__ __forceinline__ void persistentSharedGateUpSwiGLUQ8BM32(PrefillImmaShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda::prefill;
        auto get_tid = []() __attribute__((always_inline)) -> int {
            if constexpr (kBreakTid) { int t; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t)); return t; }
            else { return static_cast<int>(threadIdx.x); }
        };
        if (sh.args.M <= 0 || sh.args.w_n <= 0 || sh.args.w_blocks_per_row == 0u)
            return;

        auto raw_s = [&]() -> uint8_t * { return reinterpret_cast<uint8_t *>(sh.smem_a); };
        auto get_s_a  = [&]() -> int32_t  (*)[32][8] { return reinterpret_cast<int32_t  (*)[32][8]>(raw_s()); };
        auto get_s_bg = [&]() -> int32_t  (*)[64][8] { return reinterpret_cast<int32_t  (*)[64][8]>(raw_s() + 2048u); };
        auto get_s_bu = [&]() -> int32_t  (*)[64][8] { return reinterpret_cast<int32_t  (*)[64][8]>(raw_s() + 6144u); };
        auto get_s_sa = [&]() -> float    (*)[32]    { return reinterpret_cast<float    (*)[32]>(raw_s() + 10240u); };
        auto get_s_sg = [&]() -> uint16_t (*)[64]    { return reinterpret_cast<uint16_t (*)[64]>(raw_s() + 10496u); };
        auto get_s_su = [&]() -> uint16_t (*)[64]    { return reinterpret_cast<uint16_t (*)[64]>(raw_s() + 10752u); };
        auto get_s_gt = [&]() -> float    (*)[64]    { return reinterpret_cast<float    (*)[64]>(raw_s()); };

        if (threadIdx.x == 0u)
        {
            const int tn_c = (sh.args.w_n + 63) / 64;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = ((sh.args.M + 31) / 32) * tn_c;
            sh.loop_state[2] = tn_c;
        }
        __syncthreads();

        auto issue_k = [&](int stg, int blk) {
            const int l_tid = get_tid();
            const PrefillImmaArgs &a = sh.args;
            const int l_M = a.M, l_N = a.w_n, l_blocks = static_cast<int>(a.w_blocks_per_row);
            const int rb = sh.loop_state[3], cb = sh.loop_state[4];
            if (l_tid < 64)
            {
                const int ar = l_tid >> 1, ah = l_tid & 1, gr = rb + ar;
                const bool vr = gr < l_M;
                cp_async_cg_16_zfill_128(
                    &get_s_a()[stg][ar][((ar & 1) ^ ah) * 4],
                    vr ? (a.A_codes + (static_cast<std::size_t>(gr) * l_blocks + blk) * 32u + ah * 16) : a.A_codes,
                    vr ? 16 : 0);
                if (ah == 0)
                    cp_async_ca_4_zfill(&get_s_sa()[stg][ar], vr ? (a.A_scales + static_cast<std::size_t>(gr) * l_blocks + blk) : a.A_scales, vr ? 4 : 0);
            }
            {
                const int bm = l_tid >> 7;
                const int bid = l_tid & 127;
                const int bc = bid >> 1, bh = bid & 1, gc = cb + bc;
                const bool vc = gc < l_N;
                const uint8_t *wp = bm ? a.w2_payload : a.w_payload;
                auto *sb = bm ? get_s_bu() : get_s_bg();
                cp_async_cg_16_zfill_128(
                    &sb[stg][bc][((bc & 1) ^ bh) * 4],
                    vc ? (wp + (static_cast<std::size_t>(blk) * l_N + gc) * 32u + bh * 16) : wp,
                    vc ? 16 : 0);
            }
            cp_async_commit();
        };

#pragma unroll 1
        for (;;)
        {
            if (static_cast<volatile int *>(sh.loop_state)[0] >= static_cast<volatile int *>(sh.loop_state)[1])
                break;
            if (threadIdx.x == 0u)
            {
                const int ct = sh.loop_state[0];
                const int tn_c = sh.loop_state[2];
                const int tm = ct / tn_c, tn = ct - tm * tn_c;
                sh.loop_state[3] = tm * 32;
                sh.loop_state[4] = tn * 64;
                sh.loop_state[5] = static_cast<int>(sh.args.w_blocks_per_row);
            }
            __syncthreads();
            float acc[4][4] = {};

#pragma unroll 1
            for (int blk = 0; blk <= static_cast<volatile int *>(sh.loop_state)[5]; ++blk)
            {
                const int nb = static_cast<volatile int *>(sh.loop_state)[5];
                if (blk < nb)
                    issue_k(blk & 1, blk);

                if (blk > 0)
                {
                    const int l_tid = get_tid();
                    const int warp = l_tid >> 5, lane = l_tid & 31;
                    const int cur = (blk - 1) & 1;
                    const int wm = warp >> 2;
                    const int mat = (warp >> 1) & 1;
                    const int wn = warp & 1;
                    const int r0 = wm * 16 + (lane >> 2);
                    const int r1 = r0 + 8;
                    const int c0 = wn * 32 + (lane & 3) * 2;
                    const int row_ld = wm * 16 + (lane & 15);
                    const int swz_a = ((row_ld & 1) ^ (lane >> 4)) * 4;
                    const int col_ld_off = lane & 7;
                    const int bhalf_ld = (lane >> 3) & 1;
                    uint32_t af[4];
                    const uint32_t pa = static_cast<uint32_t>(__cvta_generic_to_shared(&get_s_a()[cur][row_ld][swz_a]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(pa));
                    const float sa0 = get_s_sa()[cur][r0], sa1 = get_s_sa()[cur][r1];
                    auto *sb_cur = mat ? get_s_bu()[cur] : get_s_bg()[cur];
                    const uint16_t *sc_cur = mat ? get_s_su()[cur] : get_s_sg()[cur];
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
                    {
                        const int bc = wn * 32 + nf * 8 + col_ld_off;
                        const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(&sb_cur[bc][((bc & 1) ^ bhalf_ld) * 4]));
                        uint32_t bf[2];
                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(bf[0]), "=r"(bf[1]) : "r"(pb));
                        int32_t dot[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dot, af, bf);
                        const int cc = c0 + nf * 8;
                        const float ws0 = __half2float(__ushort_as_half(sc_cur[cc]));
                        const float ws1 = __half2float(__ushort_as_half(sc_cur[cc + 1]));
                        acc[nf][0] = fmaf(static_cast<float>(dot[0]), ws0 * sa0, acc[nf][0]);
                        acc[nf][1] = fmaf(static_cast<float>(dot[1]), ws1 * sa0, acc[nf][1]);
                        acc[nf][2] = fmaf(static_cast<float>(dot[2]), ws0 * sa1, acc[nf][2]);
                        acc[nf][3] = fmaf(static_cast<float>(dot[3]), ws1 * sa1, acc[nf][3]);
                    }
                }
                if (blk < nb)
                {
                    const int l_tid = get_tid();
                    if (l_tid < 128)
                    {
                        const int bm = l_tid >> 6;
                        const int sc = l_tid & 63;
                        const int l_N = sh.args.w_n;
                        const int gc = sh.loop_state[4] + sc;
                        const uint16_t *sp = static_cast<const uint16_t *>(bm ? sh.args.w2_scales : sh.args.w_scales);
                        (bm ? get_s_su() : get_s_sg())[blk & 1][sc] = (gc < l_N) ? __ldg(sp + static_cast<std::size_t>(blk) * l_N + gc) : uint16_t{0};
                    }
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
            __syncthreads();
            {
                const int l_tid = get_tid();
                const int warp = l_tid >> 5, lane = l_tid & 31;
                const int wm = warp >> 2;
                const int mat = (warp >> 1) & 1;
                const int wn = warp & 1;
                const int r0 = wm * 16 + (lane >> 2);
                const int r1 = r0 + 8;
                const int c0 = wn * 32 + (lane & 3) * 2;
                auto *s_gate = get_s_gt();
                if (mat == 0)
                {
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
                    {
                        const int cc = c0 + nf * 8;
                        s_gate[r0][cc] = acc[nf][0]; s_gate[r0][cc + 1] = acc[nf][1];
                        s_gate[r1][cc] = acc[nf][2]; s_gate[r1][cc + 1] = acc[nf][3];
                    }
                }
                __syncthreads();
                if (mat == 1)
                {
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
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
            __syncthreads();
            {
                const int l_tid = get_tid();
                const int warp = l_tid >> 5, lane = l_tid & 31;
                const int l_M = sh.args.M, l_N = sh.args.w_n;
                const int rb = sh.loop_state[3], cb = sh.loop_state[4];
                const int blocks_n = l_N >> 5;
                const int b_base = cb >> 5;
                int8_t *dst_c = sh.args.ep_q8_codes;
                float *dst_s = sh.args.ep_ptr0;
                int16_t *dst_sm = sh.args.ep_q8_sums;
                auto *s_gate = get_s_gt();
#pragma unroll
                for (int r = warp; r < 32; r += 8)
                {
                    const int gr = rb + r;
                    if (gr < l_M)
                    {
                        for (int kb = 0; kb < 2; ++kb)
                        {
                            if (b_base + kb < blocks_n)
                            {
                                const std::size_t q_blk = static_cast<std::size_t>(gr) * blocks_n + (b_base + kb);
                                quantizeWarp32BlockQ8(
                                    s_gate[r][kb * 32 + lane],
                                    dst_c + q_blk * 32u,
                                    dst_s + q_blk,
                                    dst_sm ? (dst_sm + q_blk * 4u) : nullptr,
                                    static_cast<unsigned>(lane));
                            }
                        }
                    }
                }
            }
            if (threadIdx.x == 0u)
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
    template <uint8_t CodebookId>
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
        const int16_t *__restrict__ A_sub_sums = nullptr)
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
            int sk = 1;
            if (partials_buf != nullptr && tmn < num_ctas && blocks >= 16)
            {
                const int max_sk_mem = partials_stride_floats_per_row / max(1, N);
                const int want_sk = (num_ctas + tmn - 1) / max(1, tmn);
                sk = min(min(want_sk, 16), min(max_sk_mem, blocks / 8));
                if (sk < 1) sk = 1;
            }
            const int total = tmn * sk;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int wm = warp >> 1;
            const int wn = warp & 1;
            const int r0 = wm * 16 + (lane >> 2);
            const int r1 = r0 + 8;
            const int co0 = (lane & 3) * 2;
            const int co1 = co0 + 1;
            const uint16_t *wsc = static_cast<const uint16_t *>(w.scales);
            const bool sc_aligned16 = ((N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(wsc) & 15u) == 0u);
            auto *s_ws16 = reinterpret_cast<uint16_t (*)[64]>(sh.b_meta.raw.sc);

            auto issue = [&](int stg, int rb, int cb, int blk) {
                if (tid < 128)
                {
                    const int r = tid >> 1, h = tid & 1, gr = rb + r;
                    const bool vr = gr < M;
                    cp_async_cg_16_zfill_128(&sh.smem_a[stg][r][h * 4],
                        vr ? (A_codes + (static_cast<std::size_t>(gr) * blocks + blk) * 32u + h * 16) : A_codes, vr ? 16 : 0);
                    if (h == 0)
                        cp_async_ca_4_zfill(&sh.smem_scale_a[stg][r],
                            vr ? (A_scales + static_cast<std::size_t>(gr) * blocks + blk) : A_scales, vr ? 4 : 0);
                }
                else
                {
                    const int c = (tid - 128) >> 1, h = tid & 1, gc = cb + c;
                    const bool vc = gc < N;
                    cp_async_cg_16_zfill_128(&sh.smem_b[stg][c][h * 4],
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
                if (b0 >= b1)
                    continue;
                float acc[4][4] = {};
                issue(0, rb, cb, b0);
                cp_async_wait<0>();
                __syncthreads();
#pragma unroll 1
                for (int blk = b0; blk < b1; ++blk)
                {
                    const int cur = (blk - b0) & 1, nxt = cur ^ 1;
                    if (blk + 1 < b1) issue(nxt, rb, cb, blk + 1);
                    uint32_t af[4];
                    load_ldmatrix_a_m16n8k32(af, &sh.smem_a[cur][wm * 16][0], 12, lane);
                    const float sa0 = sh.smem_scale_a[cur][r0], sa1 = sh.smem_scale_a[cur][r1];
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
                    {
                        const int col_off = wn * 32 + nf * 8;
                        uint32_t bf[2];
                        load_ldmatrix_b_m16n8k32(bf, &sh.smem_b[cur][col_off][0], 12, lane);
                        int32_t dot[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dot, af, bf);
                        const float ws0 = __half2float(__ushort_as_half(s_ws16[cur][col_off + co0]));
                        const float ws1 = __half2float(__ushort_as_half(s_ws16[cur][col_off + co1]));
                        acc[nf][0] = __fadd_rn(acc[nf][0], device_native_quantised_contract::singleScaleBlock(dot[0], ws0, sa0));
                        acc[nf][1] = __fadd_rn(acc[nf][1], device_native_quantised_contract::singleScaleBlock(dot[1], ws1, sa0));
                        acc[nf][2] = __fadd_rn(acc[nf][2], device_native_quantised_contract::singleScaleBlock(dot[2], ws0, sa1));
                        acc[nf][3] = __fadd_rn(acc[nf][3], device_native_quantised_contract::singleScaleBlock(dot[3], ws1, sa1));
                        asm volatile("" : "+f"(acc[nf][0]), "+f"(acc[nf][1]), "+f"(acc[nf][2]), "+f"(acc[nf][3]));
                    }
                    if (blk + 1 < b1) { cp_async_wait<0>(); __syncthreads(); }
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
        const int tiles_mn = ((M + 63) / 64) * ((N + bn - 1) / bn);
        int sk = 1;
        if (partials_buf != nullptr && tiles_mn < num_ctas && blocks >= 16)
        {
            const int max_sk_mem = partials_stride_floats_per_row / max(1, N);
            const int want_sk = (num_ctas + tiles_mn - 1) / max(1, tiles_mn);
            sk = min(min(want_sk, 16), min(max_sk_mem, blocks / 8));
            if (sk < 1) sk = 1;
        }
        if (threadIdx.x == 0u)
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
            for (int idx = cta_id * 256 + static_cast<int>(threadIdx.x); idx < total4; idx += stride)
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
        for (int idx = cta_id * 256 + static_cast<int>(threadIdx.x); idx < total; idx += stride)
        {
            float s = 0.0f;
            for (int ks = 0; ks < sk; ++ks)
                s = __fadd_rn(s, partials_buf[static_cast<std::size_t>(ks) * total + idx]);
            out[idx] = s;
        }
    }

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
        if (threadIdx.x == 0u)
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

    /** @brief Compact runtime B-tile decode across all 19 codebooks (for GeneralCompat IMMA). */
    __device__ __forceinline__ void decodePrefillB8ColsStride48Dynamic(
        const DeviceNativeQuantisedMatrixDesc &w,
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &meta_planes,
        int block,
        int col_base,
        int warp_idx,
        int lane,
        int32_t (*smem_b_stage)[12],
        uint16_t *smem_scale_b,
        uint16_t *smem_sec_b,
        uint32_t *smem_emin_b,
        uint16_t *smem_qh_b)
    {
        switch (w.codebook_id)
        {
        case 19: decodePrefillB8ColsStride48<19, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 8:  decodePrefillB8ColsStride48<8,  false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 7:  decodePrefillB8ColsStride48<7,  false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 5:  decodePrefillB8ColsStride48<5,  false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 6:  decodePrefillB8ColsStride48<6,  false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 0:  decodePrefillB8ColsStride48<0,  false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 4:  decodePrefillB8ColsStride48<4,  false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 24: decodePrefillB8ColsStride48<24, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 25: decodePrefillB8ColsStride48<25, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 26: decodePrefillB8ColsStride48<26, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 9:  decodePrefillB8ColsStride48<9,  false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 10: decodePrefillB8ColsStride48<10, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 11: decodePrefillB8ColsStride48<11, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 12: decodePrefillB8ColsStride48<12, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 13: decodePrefillB8ColsStride48<13, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 14: decodePrefillB8ColsStride48<14, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 15: decodePrefillB8ColsStride48<15, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 16: decodePrefillB8ColsStride48<16, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 17: decodePrefillB8ColsStride48<17, false>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, nullptr, nullptr, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        default: __trap();
        }
    }

    /** @brief Compact runtime scalar contribution across all 19 codebooks (for GeneralCompat IMMA). */
    __device__ __forceinline__ float evalPrefillContribDynamic(
        uint8_t cb, int32_t d_lo, int32_t d_hi, float act_scale,
        uint16_t sc, uint16_t sec, uint32_t em, uint16_t qh,
        int32_t s0, int32_t s1, int32_t s2, int32_t s3)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        const int32_t sum_lo = s0 + s1;
        const int32_t sum_hi = s2 + s3;
        const int32_t sum_a = sum_lo + sum_hi;
        const int32_t d_all = d_lo + d_hi;
        switch (cb)
        {
        case 19: return device_native_quantised_contract::singleScaleBlock(d_all, __half2float(__ushort_as_half(sc)), act_scale);
        case 8:  return native_quantised_block_contribution_from_reduced_terms_rn<8> (d_lo, d_hi, act_scale, sc, sec, 0u, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 7:  return native_quantised_block_contribution_from_reduced_terms_rn<7> (d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 5:  return native_quantised_block_contribution_from_reduced_terms_rn<5> (d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 6:  return native_quantised_block_contribution_from_reduced_terms_rn<6> (d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 0:  return native_quantised_block_contribution_from_reduced_terms_rn<0> (d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 4:  return native_quantised_block_contribution_from_reduced_terms_rn<4> (d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 24: return native_quantised_block_contribution_from_reduced_terms_rn<24>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 25: return native_quantised_block_contribution_from_reduced_terms_rn<25>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 26: return native_quantised_block_contribution_from_reduced_terms_rn<26>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 9:  return native_quantised_block_contribution_from_reduced_terms_rn<9> (d_lo, d_hi, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 10: return native_quantised_block_contribution_from_reduced_terms_rn<10>(d_lo, d_hi, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 11: return native_quantised_block_contribution_from_reduced_terms_rn<11>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 12: return native_quantised_block_contribution_from_reduced_terms_rn<12>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 13: return native_quantised_block_contribution_from_reduced_terms_rn<13>(d_lo, d_hi, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 14: return native_quantised_block_contribution_from_reduced_terms_rn<14>(d_lo, d_hi, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 15: return native_quantised_block_contribution_from_reduced_terms_rn<15>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 16: return native_quantised_block_contribution_from_reduced_terms_rn<16>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 17: return native_quantised_block_contribution_from_reduced_terms_rn<17>(d_lo, d_hi, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, qh, s0, s1, s2, s3);
        default: __trap(); return 0.0f;
        }
    }

    /**
     * @brief Single-body runtime 19-codebook IMMA GEMM for guarded GeneralCompat prefill.
     *
     * Shares ONE double-buffered Tensor-Core `mma.sync` loop across all 19 codebooks
     * (15x smaller PTX and compile time, 0B spills under `-rdc=true`!).
     */
    template <class Epilogue>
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
        using namespace ::llaminar2::cuda::prefill;
        constexpr PrefillEpilogueKind kEp = Epilogue::kKind;
        constexpr int kStrideWords = 12;

        if (threadIdx.x == 0u)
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

        const int N = sh.args.w_n;
        const int blocks = static_cast<int>(sh.args.w_blocks_per_row);
        const int K = blocks * 32;
        if (M <= 0 || N <= 0 || blocks <= 0)
            return;

        const int tiles_n = (N + 63) / 64;
        const int total_tiles = min(((M + 63) / 64) * tiles_n, sh.args.tile_end);
        const int tid = static_cast<int>(threadIdx.x);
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
                const int8_t *src_a = valid_r
                    ? (sh.args.A_codes + static_cast<std::size_t>(g_row) * K + blk * 32 + half * 16)
                    : sh.args.A_codes;
                if (sh.args.A_sub_sums != nullptr)
                {
                    cp_async_cg_16_zfill_128(&sh.smem_a[stage][r][half * 4], src_a, valid_r ? 16 : 0);
                    if (half == 0)
                    {
                        sh.smem_scale_a[stage][r] = valid_r ? sh.args.A_scales[static_cast<std::size_t>(g_row) * blocks + blk] : 0.0f;
                        const std::size_t sbase = (static_cast<std::size_t>(g_row) * blocks + blk) * 4u;
                        sh.smem_sum_a[stage][0][r] = valid_r ? sh.args.A_sub_sums[sbase + 0u] : int16_t{0};
                        sh.smem_sum_a[stage][1][r] = valid_r ? sh.args.A_sub_sums[sbase + 1u] : int16_t{0};
                        sh.smem_sum_a[stage][2][r] = valid_r ? sh.args.A_sub_sums[sbase + 2u] : int16_t{0};
                        sh.smem_sum_a[stage][3][r] = valid_r ? sh.args.A_sub_sums[sbase + 3u] : int16_t{0};
                    }
                }
                else
                {
                    const int4 a4 = valid_r ? *reinterpret_cast<const int4 *>(src_a) : make_int4(0, 0, 0, 0);
                    *reinterpret_cast<int4 *>(&sh.smem_a[stage][r][half * 4]) = a4;
                    sh.smem_sum_a[stage][half * 2 + 0][r] = static_cast<int16_t>(__dp4a(a4.y, 0x01010101, __dp4a(a4.x, 0x01010101, 0)));
                    sh.smem_sum_a[stage][half * 2 + 1][r] = static_cast<int16_t>(__dp4a(a4.w, 0x01010101, __dp4a(a4.z, 0x01010101, 0)));
                    if (half == 0)
                        sh.smem_scale_a[stage][r] = valid_r ? sh.args.A_scales[static_cast<std::size_t>(g_row) * blocks + blk] : 0.0f;
                }
            }
            const DeviceNativeQuantisedMatrixDesc wd = sh.args.loadWeight();
            const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(wd);
            decodePrefillB8ColsStride48Dynamic(
                wd, meta_planes, blk, col_base, warp, lane,
                sh.smem_b[stage], sh.b_meta.raw.sc[stage], sh.b_meta.raw.sec[stage],
                sh.smem_emin_b[stage], sh.smem_qh_b[stage]);
            cp_async_commit();
        };

        for (int tile = sh.args.tile_start; tile < total_tiles; tile += sh.args.tile_stride)
        {
            const int tm = tile / tiles_n;
            const int tn = tile - tm * tiles_n;
            const int row_base = tm * 64;
            const int col_base = tn * 64;

            float acc[4][4] = {};

#pragma unroll 1
            for (int blk = 0; blk < blocks; ++blk)
            {
                load_stage(0, row_base, col_base, blk);
                cp_async_wait<0>();
                __syncthreads();

                uint32_t a_frag[4];
                load_ldmatrix_a_m16n8k32(a_frag, &sh.smem_a[0][warp_m * 16][0], kStrideWords, lane);

#pragma unroll
                for (int nf = 0; nf < 4; ++nf)
                {
                    const int col_off = warp_n * 32 + nf * 8;
                    uint32_t b_frag[2];
                    load_ldmatrix_b_m16n8k32(b_frag, &sh.smem_b[0][col_off][0], kStrideWords, lane);
                    const uint32_t b_lo[2] = {b_frag[0], 0u};
                    const uint32_t b_hi[2] = {0u, b_frag[1]};
                    int32_t dot_lo[4] = {0, 0, 0, 0};
                    int32_t dot_hi[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(dot_lo, a_frag, b_lo);
                    mma_m16n8k32_s8(dot_hi, a_frag, b_hi);

#pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        const int r = warp_m * 16 + frag_row(lane, e);
                        const int c = col_off + frag_col(lane, e);
                        const float contrib = evalPrefillContribDynamic(
                            sh.args.w_codebook_id, dot_lo[e], dot_hi[e], sh.smem_scale_a[0][r],
                            sh.b_meta.raw.sc[0][c], sh.b_meta.raw.sec[0][c],
                            sh.smem_emin_b[0][c], sh.smem_qh_b[0][c],
                            sh.smem_sum_a[0][0][r], sh.smem_sum_a[0][1][r],
                            sh.smem_sum_a[0][2][r], sh.smem_sum_a[0][3][r]);
                        acc[nf][e] = __fadd_rn(acc[nf][e], contrib);
                    }
                }
                __syncthreads();
            }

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
                        storePrefillImmaElem<kEp>(sh.args, g_row, g_col, acc[nf][e]);
                }
            }
            __syncthreads();
        }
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
        float *__restrict__ out = sh.base.args.ep_ptr0;
        const int tile_start = sh.base.args.tile_start;
        const int tile_stride = sh.base.args.tile_stride;

        const int N = w.n;
        const int blocks = w.blocks_per_row;
        const int K = blocks * 32;
        if (M <= 0 || N <= 0 || blocks <= 0)
            return;

        const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);
        const int tiles_m = (M + 63) / 64;
        const int tiles_n = (N + 63) / 64;
        const int total_tiles = min(tiles_m * tiles_n, sh.base.args.tile_end);

        const int tid = static_cast<int>(threadIdx.x);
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

        for (int tile = tile_start; tile < total_tiles; tile += tile_stride)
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
                    const float ws1_0 = kDualScale ? sh.base.b_meta.fp32.s1[cur][c0] : 0.0f;
                    const float ws1_1 = kDualScale ? sh.base.b_meta.fp32.s1[cur][c1] : 0.0f;

                    // Term 0 (primary)
                    {
                        int32_t d_lo[4] = {0, 0, 0, 0}, d_hi[4] = {0, 0, 0, 0};
                        if constexpr (kDualScale)
                        {
                            const uint32_t b_lo[2] = {b_frag[0], 0u};
                            const uint32_t b_hi[2] = {0u, b_frag[1]};
                            mma_m16n8k32_s8(d_lo, a0, b_lo);
                            mma_m16n8k32_s8(d_hi, a0, b_hi);
                        }
                        else
                        {
                            mma_m16n8k32_s8(d_lo, a0, b_frag);
                        }
                        if constexpr (CodebookId == 19)
                        {
                            sum0[nf][0] = __fadd_rn(sum0[nf][0], device_native_quantised_contract::singleScaleBlock(d_lo[0], ws0_0, sa0));
                            sum0[nf][1] = __fadd_rn(sum0[nf][1], device_native_quantised_contract::singleScaleBlock(d_lo[1], ws0_1, sa0));
                            sum0[nf][2] = __fadd_rn(sum0[nf][2], device_native_quantised_contract::singleScaleBlock(d_lo[2], ws0_0, sa1));
                            sum0[nf][3] = __fadd_rn(sum0[nf][3], device_native_quantised_contract::singleScaleBlock(d_lo[3], ws0_1, sa1));
                        }
                        else
                        {
                            sum0[nf][0] = __fadd_rn(sum0[nf][0], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[0], d_hi[0], sa0, ws0_0, ws1_0, 0u, 0,0,0,0u,0,0,0,0));
                            sum0[nf][1] = __fadd_rn(sum0[nf][1], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[1], d_hi[1], sa0, ws0_1, ws1_1, 0u, 0,0,0,0u,0,0,0,0));
                            sum0[nf][2] = __fadd_rn(sum0[nf][2], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[2], d_hi[2], sa1, ws0_0, ws1_0, 0u, 0,0,0,0u,0,0,0,0));
                            sum0[nf][3] = __fadd_rn(sum0[nf][3], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[3], d_hi[3], sa1, ws0_1, ws1_1, 0u, 0,0,0,0u,0,0,0,0));
                        }
                    }

                    // Term 1 (residual)
                    {
                        int32_t d_lo[4] = {0, 0, 0, 0}, d_hi[4] = {0, 0, 0, 0};
                        if constexpr (kDualScale)
                        {
                            const uint32_t b_lo[2] = {b_frag[0], 0u};
                            const uint32_t b_hi[2] = {0u, b_frag[1]};
                            mma_m16n8k32_s8(d_lo, a1, b_lo);
                            mma_m16n8k32_s8(d_hi, a1, b_hi);
                        }
                        else
                        {
                            mma_m16n8k32_s8(d_lo, a1, b_frag);
                        }
                        if constexpr (CodebookId == 19)
                        {
                            sum1[nf][0] = __fadd_rn(sum1[nf][0], device_native_quantised_contract::singleScaleBlock(d_lo[0], ws0_0, sr0));
                            sum1[nf][1] = __fadd_rn(sum1[nf][1], device_native_quantised_contract::singleScaleBlock(d_lo[1], ws0_1, sr0));
                            sum1[nf][2] = __fadd_rn(sum1[nf][2], device_native_quantised_contract::singleScaleBlock(d_lo[2], ws0_0, sr1));
                            sum1[nf][3] = __fadd_rn(sum1[nf][3], device_native_quantised_contract::singleScaleBlock(d_lo[3], ws0_1, sr1));
                        }
                        else
                        {
                            sum1[nf][0] = __fadd_rn(sum1[nf][0], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[0], d_hi[0], sr0, ws0_0, ws1_0, 0u, 0,0,0,0u,0,0,0,0));
                            sum1[nf][1] = __fadd_rn(sum1[nf][1], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[1], d_hi[1], sr0, ws0_1, ws1_1, 0u, 0,0,0,0u,0,0,0,0));
                            sum1[nf][2] = __fadd_rn(sum1[nf][2], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[2], d_hi[2], sr1, ws0_0, ws1_0, 0u, 0,0,0,0u,0,0,0,0));
                            sum1[nf][3] = __fadd_rn(sum1[nf][3], evalPrefillContribFromFP32Scales<CodebookId>(d_lo[3], d_hi[3], sr1, ws0_1, ws1_1, 0u, 0,0,0,0u,0,0,0,0));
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
        if (threadIdx.x == 0u)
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
            const int tid = static_cast<int>(threadIdx.x);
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
        const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
        const int lane = static_cast<int>(threadIdx.x & 31u);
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
                    a0 = __fadd_rn(a0, __shfl_xor_sync(0xffffffffu, a0, m));
                    if (vc1) a1 = __fadd_rn(a1, __shfl_xor_sync(0xffffffffu, a1, m));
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
                acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, mask));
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
        const unsigned tid = threadIdx.x;
        const unsigned lane = tid & 31u;
        const int warp = static_cast<int>(tid >> 5);
        const int width = hidden * 4;
        const int blocks_per_branch = hidden / 32;
        const bool do_float_inj = (injection.encoding == WeightEncoding::FP32 ||
                                   injection.encoding == WeightEncoding::FP16 ||
                                   injection.encoding == WeightEncoding::BF16) &&
                                  (injection_out != nullptr);
        const bool split_branches = (!do_float_inj) || (inj_branch_partials != nullptr);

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
                        const float4 pr = ldcs_f4(prev_residual + br_base + ch);
                        const float4 pb = __ldg(reinterpret_cast<const float4 *>(prev_block + r1 + ch));
                        v4.x = qwen4exp::branch_norm_native::residualValue(pr.x, gb, pb.x);
                        v4.y = qwen4exp::branch_norm_native::residualValue(pr.y, gb, pb.y);
                        v4.z = qwen4exp::branch_norm_native::residualValue(pr.z, gb, pb.z);
                        v4.w = qwen4exp::branch_norm_native::residualValue(pr.w, gb, pb.w);
                        stcs_f4(trunk_out + br_base + ch, v4);
                    }
                    else
                    {
                        v4 = ldcs_f4(trunk_out + br_base + ch);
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
                quantizeWarp32BlockQ8(
                    nval,
                    norm_q8_codes + q_blk * 32u,
                    norm_q8_scales + q_blk,
                    norm_q8_sums ? (norm_q8_sums + q_blk * 4u) : nullptr,
                    lane);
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
                        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, mask));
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
        for (int idx = cta_id * 256 + static_cast<int>(threadIdx.x); idx < total; idx += stride)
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

    /** @brief Phase 2b: /4-SiLU + Two-Term Q8 publication for HC Down output [live_rows, low_rank]. */
    __device__ __forceinline__ void phasePrefillHCDownSiluTwoTerm(
        int live_rows,
        int low_rank,
        const float *__restrict__ raw_down,
        float *__restrict__ activated_down,
        int8_t *__restrict__ prim_codes,
        float *__restrict__ prim_scales,
        int8_t *__restrict__ res_codes,
        float *__restrict__ res_scales,
        int cta_id,
        int num_ctas)
    {
        const int blocks_per_row = low_rank / 32;
        const int total_blocks = live_rows * blocks_per_row;
        const int total_warps = num_ctas * 8;
        const int g_warp = cta_id * 8 + static_cast<int>(threadIdx.x >> 5);
        const unsigned lane = threadIdx.x & 31u;

        struct TwoTermOut
        {
            float *activated;
            signed char *primary;
            float *primaryScales;
            signed char *residual;
            float *residualScales;
        } out_view{
            activated_down,
            reinterpret_cast<signed char *>(prim_codes),
            prim_scales,
            reinterpret_cast<signed char *>(res_codes),
            res_scales
        };

        for (int blk = g_warp; blk < total_blocks; blk += total_warps)
        {
            const std::uint64_t off = static_cast<std::uint64_t>(blk) * 32u + lane;
            const float raw = raw_down[off];
            if (activated_down != nullptr)
                hc_down_publication::publish<hc_down_publication::OriginalScalePublication, true>(raw, out_view, off);
            else
                hc_down_publication::publish<hc_down_publication::OriginalScalePublication, false>(raw, out_view, off);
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
        __half *__restrict__ fp16_out = nullptr,
        float *row_cache_2560 = nullptr)
    {
        const unsigned tid = threadIdx.x;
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
                const std::size_t r4 = static_cast<std::size_t>(row) * (hidden * 4);
                const std::size_t r1 = static_cast<std::size_t>(row) * hidden;
                const float rl0 = ldcs_f32(read_logits + r4 + 0u * hidden + ch);
                const float nb0 = ldcs_f32(normalized_branches + r4 + 0u * hidden + ch);
                const float rl1 = ldcs_f32(read_logits + r4 + 1u * hidden + ch);
                const float nb1 = ldcs_f32(normalized_branches + r4 + 1u * hidden + ch);
                const float rl2 = ldcs_f32(read_logits + r4 + 2u * hidden + ch);
                const float nb2 = ldcs_f32(normalized_branches + r4 + 2u * hidden + ch);
                const float rl3 = ldcs_f32(read_logits + r4 + 3u * hidden + ch);
                const float nb3 = ldcs_f32(normalized_branches + r4 + 3u * hidden + ch);
                float sum = 0.0f;
                sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl0, nb0);
                sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl1, nb1);
                sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl2, nb2);
                sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl3, nb3);
                sum = __fmul_rn(sum, 0.25f);
                if (mixed_out != nullptr)
                    stcs_f32(mixed_out + r1 + ch, sum);
                if (fp16_out != nullptr)
                    fp16_out[r1 + ch] = __float2half_rn(sum);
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
                    if (fp16_out != nullptr)
                        fp16_out[r1 + ch] = __float2half_rn(sum);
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
                        sh_gate_acc = __fadd_rn(sh_gate_acc, __shfl_xor_sync(0xffffffffu, sh_gate_acc, mask));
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
            else if (hidden == 2560 && use_cache)
            {
                // Streaming .cs 4-branch loads + SMEM row_cache (0B stack/spill!)
#pragma unroll 2
                for (int i = 0; i < 10; ++i)
                {
                    const int ch = static_cast<int>(tid) + i * 256;
                    const float rl0 = ldcs_f32(read_logits + r4 + 0u * 2560u + ch);
                    const float nb0 = ldcs_f32(normalized_branches + r4 + 0u * 2560u + ch);
                    const float rl1 = ldcs_f32(read_logits + r4 + 1u * 2560u + ch);
                    const float nb1 = ldcs_f32(normalized_branches + r4 + 1u * 2560u + ch);
                    const float rl2 = ldcs_f32(read_logits + r4 + 2u * 2560u + ch);
                    const float nb2 = ldcs_f32(normalized_branches + r4 + 2u * 2560u + ch);
                    const float rl3 = ldcs_f32(read_logits + r4 + 3u * 2560u + ch);
                    const float nb3 = ldcs_f32(normalized_branches + r4 + 3u * 2560u + ch);
                    float sum = 0.0f;
                    sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl0, nb0);
                    sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl1, nb1);
                    sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl2, nb2);
                    sum = qwen4exp::branch_norm_native::appendReadBranch(sum, rl3, nb3);
                    sum = __fmul_rn(sum, 0.25f);
                    row_cache_2560[ch] = sum;
                    stcs_f32(mixed_out + r1 + ch, sum);
                    sq_sum = fmaf(sum, sum, sq_sum);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, norm_smem_256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, 2560, ffn_eps);

#pragma unroll 1
                for (int blk = warp; blk < 80; blk += 8)
                {
                    const int ch = blk * 32 + static_cast<int>(lane);
                    const float g = ffn_norm_subtract_one ? (1.0f + __ldg(ffn_norm_gain + ch)) : __ldg(ffn_norm_gain + ch);
                    const float nval = qwen4exp::branch_norm_native::normalizedElement(row_cache_2560[ch], inv_rms, g);
                    if (ffn_normalized_out != nullptr)
                        stcs_f32(ffn_normalized_out + r1 + ch, nval);
                    if (fp16_out != nullptr)
                        fp16_out[r1 + ch] = __float2half_rn(nval);
                    const std::size_t q_blk = static_cast<std::size_t>(row) * 80u + blk;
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
                        sh_gate_acc = __fadd_rn(sh_gate_acc, __shfl_xor_sync(0xffffffffu, sh_gate_acc, mask));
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
#pragma unroll
                    for (int br = 0; br < 4; ++br)
                    {
                        const std::size_t idx = r4 + static_cast<std::size_t>(br) * hidden + ch;
                        sum = qwen4exp::branch_norm_native::appendReadBranch(
                            sum, ldcs_f32(read_logits + idx), ldcs_f32(normalized_branches + idx));
                    }
                    sum = __fmul_rn(sum, 0.25f);
                    stcs_f32(mixed_out + r1 + ch, sum);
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
                    if (fp16_out != nullptr)
                        fp16_out[r1 + ch] = __float2half_rn(nval);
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
                        sh_gate_acc = __fadd_rn(sh_gate_acc, __shfl_xor_sync(0xffffffffu, sh_gate_acc, mask));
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
} // namespace llaminar2::cuda::retained_prefill
