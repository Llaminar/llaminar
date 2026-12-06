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

namespace llaminar2::cuda::retained_prefill
{
    /** @brief Compile-time epilogue selector for single-argument IMMA body dispatch. */
    enum class PrefillEpilogueKind : std::uint8_t
    {
        DirectStore = 0,
        AddStore = 1,
        QSASplitQGate = 2,
        RoutedDownScatter = 3,
    };

    /** @brief POD SMEM-staged argument block so __noinline__ IMMA bodies take 1 register (&sh). */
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
        int w_n;
        int w_k;
        uint32_t w_blocks_per_row;
        uint8_t w_codebook_id;
        uint8_t w_metadata_layout;
        uint8_t w_source_codebook_id;
        uint8_t w_source_flags;
        int M;
        int tile_start;
        int tile_stride;
        float *ep_ptr0;
        float *ep_ptr1;
        const std::int32_t *ep_idx;
        int ep_i0;
        int ep_i1;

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
    };

    /** @brief Shared CTA scratch for BM=64 x BN=64 x BK=32 double-buffered IMMA GEMM (16,256 B). */
    struct alignas(16) PrefillImmaShared
    {
        alignas(16) int32_t smem_a[2][64][12];     // 6,144 B (stride 12 int32 = 48 B, 16B-aligned)
        alignas(16) int32_t smem_b[2][64][12];     // 6,144 B
        alignas(16) float smem_scale_a[2][64];     //   512 B
        alignas(16) int32_t smem_sum_a[2][4][64];  // 2,048 B
        alignas(16) uint16_t smem_scale_b[2][64];  //   256 B
        alignas(16) uint16_t smem_sec_b[2][64];    //   256 B
        alignas(16) uint32_t smem_emin_b[2][64];   //   512 B
        alignas(16) uint16_t smem_qh_b[2][64];     //   256 B
        PrefillImmaArgs args;                      //   128 B
    };
    static_assert(sizeof(PrefillImmaShared) <= 16384u);

    /** @brief Shared CTA scratch for Two-Term Q8 IMMA GEMM (HC Up: primary + residual, <= 23,552 B -> 2 CTAs/SM inside 48 KB SMEM). */
    struct alignas(16) PrefillTwoTermImmaShared
    {
        PrefillImmaShared base;
        alignas(16) int32_t smem_a_res[2][64][12]; // 6,144 B
        alignas(16) float smem_scale_res[2][64];   //   512 B
    };
    static_assert(sizeof(PrefillTwoTermImmaShared) <= 23552u);

    // alignUp64 is defined in CUDARetainedPrefillCommon.h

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
     * @brief 32-lane cooperative weight decode into stride-48 (12 int32) bank-conflict-free SMEM.
     *
     * Decodes 8 contiguous columns [col_base .. col_base+7] across all 32 warp lanes
     * (4 lanes/col -> 0 idle lanes across all 19 codebooks) and stages metadata for those 8 cols.
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void decodePrefillB8ColsStride48(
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
                const uint64_t grid = iq2_grid_lookup<CodebookId>(index);
                uint8_t signs = payload[kSignBase + group];
                if constexpr (CodebookId == 14 || CodebookId == 15)
                    signs = static_cast<uint8_t>((signs & 0x7Fu) | ((__popc(signs & 0x7Fu) & 1u) << 7));
                const uint32_t low = iq_apply_signs_4(static_cast<uint32_t>(grid), signs & 0x0Fu);
                const uint32_t high = iq_apply_signs_4(static_cast<uint32_t>(grid >> 32), signs >> 4);
                signed_grid = static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32);
            }
            reinterpret_cast<uint64_t *>(dst_words)[group] = signed_grid;
        }
        else if constexpr (CodebookId == 16 || CodebookId == 17)
        {
            uint64_t grid8 = 0u;
            if (valid_col)
            {
                const uint16_t qh = static_cast<uint16_t>(payload[4]) |
                                    (static_cast<uint16_t>(payload[5]) << 8);
                constexpr int kShiftStep = (CodebookId == 16) ? 3 : 4;
                const int idx = static_cast<int>(payload[group]) |
                                (static_cast<int>((qh >> (kShiftStep * group)) & 0x7u) << 8);
                grid8 = iq1_grid_lookup(idx);
            }
            reinterpret_cast<uint64_t *>(dst_words)[group] = grid8;
        }
        else if constexpr (CodebookId == ::llaminar2::kNativeQuantisedQ2_0Codebook)
        {
            uint64_t packed = 0u;
            if (valid_col)
            {
                const uint16_t b2 = reinterpret_cast<const uint16_t *>(payload)[group];
                const uint32_t b0 = b2 & 0xFFu;
                const uint32_t b1 = b2 >> 8;
                const uint32_t u0 = (b0 & 0x03u) | ((b0 & 0x0Cu) << 6) | ((b0 & 0x30u) << 12) | ((b0 & 0xC0u) << 18);
                const uint32_t u1 = (b1 & 0x03u) | ((b1 & 0x0Cu) << 6) | ((b1 & 0x30u) << 12) | ((b1 & 0xC0u) << 18);
                const uint32_t w0 = (u0 + 0x7F7F7F7Fu) ^ 0x80808080u;
                const uint32_t w1 = (u1 + 0x7F7F7F7Fu) ^ 0x80808080u;
                packed = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
            }
            reinterpret_cast<uint64_t *>(dst_words)[group] = packed;
        }

        if (group == 0)
        {
            if (valid_col)
            {
                const auto meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(
                    meta_planes, ::llaminar2::native_quantised_scale::blockMajorAddress(meta_planes, block, col, n));
                smem_scale_b[smem_col] = meta.primary;
                if constexpr (CodebookTraits<CodebookId>::requires_secondary_metadata)
                    smem_sec_b[smem_col] = meta.secondary;
                if constexpr (CodebookTraits<CodebookId>::is_dual_scale_asym)
                    smem_emin_b[smem_col] = meta.emin;
                if constexpr (CodebookId == 17)
                {
                    smem_qh_b[smem_col] = static_cast<uint16_t>(payload[4]) |
                                          (static_cast<uint16_t>(payload[5]) << 8);
                }
            }
            else
            {
                smem_scale_b[smem_col] = 0u;
                if constexpr (CodebookTraits<CodebookId>::requires_secondary_metadata)
                    smem_sec_b[smem_col] = 0u;
                if constexpr (CodebookTraits<CodebookId>::is_dual_scale_asym)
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
     * @brief Single-argument __noinline__ sm_86 Tensor-Core GEMM body (`BM=64, BN=64, BK=32`).
     *
     * Reads all arguments from `sh.args` (1 pointer register ABI -> zero caller-save spills
     * across persistent megakernel phases!).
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
        constexpr int kStrideWords = 12;

        const int8_t *__restrict__ A_codes = sh.args.A_codes;
        const float *__restrict__ A_scales = sh.args.A_scales;
        const int16_t *__restrict__ A_sub_sums = sh.args.A_sub_sums;
        const DeviceNativeQuantisedMatrixDesc w = sh.args.loadWeight();
        const int M = sh.args.M;
        const int tile_start = sh.args.tile_start;
        const int tile_stride = sh.args.tile_stride;

        const int N = w.n;
        const int blocks = w.blocks_per_row;
        const int K = blocks * 32;
        if (M <= 0 || N <= 0 || blocks <= 0)
            return;

        const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);
        const int tiles_m = (M + 63) / 64;
        const int tiles_n = (N + 63) / 64;
        const int total_tiles = tiles_m * tiles_n;

        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int warp_m = warp >> 1; // 0..3 -> 16 rows/warp
        const int warp_n = warp & 1;  // 0..1 -> 32 cols/warp

        auto load_stage = [&](int stage, int row_base, int col_base, int blk) {
            // Lower 128 threads load A (64 rows x 32B) via cp.async (or sync int4 when computing sums inline)
            if (tid < 128)
            {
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
                            sh.smem_sum_a[stage][0][r] = valid_r ? static_cast<int32_t>(A_sub_sums[sbase + 0u]) : 0;
                            sh.smem_sum_a[stage][1][r] = valid_r ? static_cast<int32_t>(A_sub_sums[sbase + 1u]) : 0;
                            sh.smem_sum_a[stage][2][r] = valid_r ? static_cast<int32_t>(A_sub_sums[sbase + 2u]) : 0;
                            sh.smem_sum_a[stage][3][r] = valid_r ? static_cast<int32_t>(A_sub_sums[sbase + 3u]) : 0;
                        }
                    }
                    else
                    {
                        const int4 a4 = valid_r ? *reinterpret_cast<const int4 *>(src_a) : make_int4(0, 0, 0, 0);
                        *reinterpret_cast<int4 *>(&sh.smem_a[stage][r][half * 4]) = a4;
                        sh.smem_sum_a[stage][half * 2 + 0][r] = __dp4a(a4.y, 0x01010101, __dp4a(a4.x, 0x01010101, 0));
                        sh.smem_sum_a[stage][half * 2 + 1][r] = __dp4a(a4.w, 0x01010101, __dp4a(a4.z, 0x01010101, 0));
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
                        sh.smem_scale_b[stage][c] = valid_c ? static_cast<const uint16_t *>(w.scales)[elem] : 0u;
                }
            }
            else
            {
                decodePrefillB8ColsStride48<CodebookId>(
                    w, meta_planes, blk, col_base, warp, lane,
                    sh.smem_b[stage], sh.smem_scale_b[stage], sh.smem_sec_b[stage],
                    sh.smem_emin_b[stage], sh.smem_qh_b[stage]);
            }
            cp_async_commit();
        };

        for (int tile = tile_start; tile < total_tiles; tile += tile_stride)
        {
            const int tm = tile / tiles_n;
            const int tn = tile - tm * tiles_n;
            const int row_base = tm * 64;
            const int col_base = tn * 64;

            float acc[4][4] = {};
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

                uint32_t a_frag[4];
                load_ldmatrix_a_m16n8k32(a_frag, &sh.smem_a[cur][warp_m * 16][0], kStrideWords, lane);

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

#pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        const int r = warp_m * 16 + frag_row(lane, e);
                        const int c = col_off + frag_col(lane, e);
                        if constexpr (CodebookId == 19)
                        {
                            const float ws = __half2float(__ushort_as_half(sh.smem_scale_b[cur][c]));
                            acc[nf][e] = __fadd_rn(acc[nf][e],
                                device_native_quantised_contract::singleScaleBlock(
                                    dot_lo[e], ws, sh.smem_scale_a[cur][r]));
                        }
                        else
                        {
                            const int32_t s0 = kNeedsSums ? sh.smem_sum_a[cur][0][r] : 0;
                            const int32_t s1 = kNeedsSums ? sh.smem_sum_a[cur][1][r] : 0;
                            const int32_t s2 = kNeedsSums ? sh.smem_sum_a[cur][2][r] : 0;
                            const int32_t s3 = kNeedsSums ? sh.smem_sum_a[cur][3][r] : 0;
                            const int32_t sum_lo = s0 + s1;
                            const int32_t sum_hi = s2 + s3;
                            const int32_t sum_a = sum_lo + sum_hi;
                            const uint16_t sc = sh.smem_scale_b[cur][c];
                            const uint16_t sec = Traits::requires_secondary_metadata ? sh.smem_sec_b[cur][c] : 0u;
                            const uint32_t em = Traits::is_dual_scale_asym ? sh.smem_emin_b[cur][c] : 0u;
                            const uint16_t qh = (CodebookId == 17) ? sh.smem_qh_b[cur][c] : 0u;
                            const float contrib = native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                                dot_lo[e], dot_hi[e], sh.smem_scale_a[cur][r], sc, sec, em,
                                sum_a, sum_lo, sum_hi, qh, s0, s1, s2, s3);
                            acc[nf][e] = __fadd_rn(acc[nf][e], contrib);
                        }
                    }
                }

                if (blk + 1 < blocks)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Epilogue store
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
            __syncthreads();
        }
#endif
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
        const Epilogue &epilogue)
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
        case 19: decodePrefillB8ColsStride48<19>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 8:  decodePrefillB8ColsStride48<8> (w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 7:  decodePrefillB8ColsStride48<7> (w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 5:  decodePrefillB8ColsStride48<5> (w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 6:  decodePrefillB8ColsStride48<6> (w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 0:  decodePrefillB8ColsStride48<0> (w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 4:  decodePrefillB8ColsStride48<4> (w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 24: decodePrefillB8ColsStride48<24>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 25: decodePrefillB8ColsStride48<25>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 26: decodePrefillB8ColsStride48<26>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 9:  decodePrefillB8ColsStride48<9> (w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 10: decodePrefillB8ColsStride48<10>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 11: decodePrefillB8ColsStride48<11>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 12: decodePrefillB8ColsStride48<12>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 13: decodePrefillB8ColsStride48<13>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 14: decodePrefillB8ColsStride48<14>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 15: decodePrefillB8ColsStride48<15>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 16: decodePrefillB8ColsStride48<16>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
        case 17: decodePrefillB8ColsStride48<17>(w, meta_planes, block, col_base, warp_idx, lane, smem_b_stage, smem_scale_b, smem_sec_b, smem_emin_b, smem_qh_b); return;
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
        case 10: return native_quantised_block_contribution_from_reduced_terms_rn<10>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 11: return native_quantised_block_contribution_from_reduced_terms_rn<11>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 12: return native_quantised_block_contribution_from_reduced_terms_rn<12>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 13: return native_quantised_block_contribution_from_reduced_terms_rn<13>(d_lo, d_hi, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 14: return native_quantised_block_contribution_from_reduced_terms_rn<14>(d_lo, d_hi, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 15: return native_quantised_block_contribution_from_reduced_terms_rn<15>(d_lo, d_hi, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 16: return native_quantised_block_contribution_from_reduced_terms_rn<16>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, 0u, s0, s1, s2, s3);
        case 17: return native_quantised_block_contribution_from_reduced_terms_rn<17>(d_all, 0, act_scale, sc, sec, em, sum_a, sum_lo, sum_hi, qh, s0, s1, s2, s3);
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
        const Epilogue &epilogue)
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
            epilogue.fillArgs(sh.args);
        }
        __syncthreads();

        const int N = sh.args.w_n;
        const int blocks = static_cast<int>(sh.args.w_blocks_per_row);
        const int K = blocks * 32;
        if (M <= 0 || N <= 0 || blocks <= 0)
            return;

        const int tiles_n = (N + 63) / 64;
        const int total_tiles = ((M + 63) / 64) * tiles_n;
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
                        sh.smem_sum_a[stage][0][r] = valid_r ? static_cast<int32_t>(sh.args.A_sub_sums[sbase + 0u]) : 0;
                        sh.smem_sum_a[stage][1][r] = valid_r ? static_cast<int32_t>(sh.args.A_sub_sums[sbase + 1u]) : 0;
                        sh.smem_sum_a[stage][2][r] = valid_r ? static_cast<int32_t>(sh.args.A_sub_sums[sbase + 2u]) : 0;
                        sh.smem_sum_a[stage][3][r] = valid_r ? static_cast<int32_t>(sh.args.A_sub_sums[sbase + 3u]) : 0;
                    }
                }
                else
                {
                    const int4 a4 = valid_r ? *reinterpret_cast<const int4 *>(src_a) : make_int4(0, 0, 0, 0);
                    *reinterpret_cast<int4 *>(&sh.smem_a[stage][r][half * 4]) = a4;
                    sh.smem_sum_a[stage][half * 2 + 0][r] = __dp4a(a4.y, 0x01010101, __dp4a(a4.x, 0x01010101, 0));
                    sh.smem_sum_a[stage][half * 2 + 1][r] = __dp4a(a4.w, 0x01010101, __dp4a(a4.z, 0x01010101, 0));
                    if (half == 0)
                        sh.smem_scale_a[stage][r] = valid_r ? sh.args.A_scales[static_cast<std::size_t>(g_row) * blocks + blk] : 0.0f;
                }
            }
            const DeviceNativeQuantisedMatrixDesc wd = sh.args.loadWeight();
            const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(wd);
            decodePrefillB8ColsStride48Dynamic(
                wd, meta_planes, blk, col_base, warp, lane,
                sh.smem_b[stage], sh.smem_scale_b[stage], sh.smem_sec_b[stage],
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
                            sh.smem_scale_b[0][c], sh.smem_sec_b[0][c],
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
        const int total_tiles = tiles_m * tiles_n;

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
                    sh.base.smem_scale_a[stage][r] = valid_r ? prim_scales[soff] : 0.0f;
                    sh.smem_scale_res[stage][r] = valid_r ? res_scales[soff] : 0.0f;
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
                    if (half == 0)
                        sh.base.smem_scale_b[stage][c] = valid_c ? static_cast<const uint16_t *>(w.scales)[elem] : 0u;
                }
            }
            else
            {
                decodePrefillB8ColsStride48<CodebookId>(
                    w, meta_planes, blk, col_base, warp, lane,
                    sh.base.smem_b[stage], sh.base.smem_scale_b[stage], sh.base.smem_sec_b[stage],
                    sh.base.smem_emin_b[stage], sh.base.smem_qh_b[stage]);
            }
            cp_async_commit();
        };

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

                uint32_t a0[4];
                load_ldmatrix_a_m16n8k32(a0, &sh.base.smem_a[cur][warp_m * 16][0], kStrideWords, lane);

#pragma unroll
                for (int nf = 0; nf < 4; ++nf)
                {
                    const int col_off = warp_n * 32 + nf * 8;
                    uint32_t b_frag[2];
                    load_ldmatrix_b_m16n8k32(b_frag, &sh.base.smem_b[cur][col_off][0], kStrideWords, lane);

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
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                        {
                            const int r = warp_m * 16 + frag_row(lane, e);
                            const int c = col_off + frag_col(lane, e);
                            if constexpr (CodebookId == 19)
                            {
                                const float ws = __half2float(__ushort_as_half(sh.base.smem_scale_b[cur][c]));
                                sum0[nf][e] = __fadd_rn(sum0[nf][e],
                                    device_native_quantised_contract::singleScaleBlock(
                                        d_lo[e], ws, sh.base.smem_scale_a[cur][r]));
                            }
                            else
                            {
                                const uint16_t sc = sh.base.smem_scale_b[cur][c];
                                const uint16_t sec = Traits::requires_secondary_metadata ? sh.base.smem_sec_b[cur][c] : 0u;
                                const uint32_t em = Traits::is_dual_scale_asym ? sh.base.smem_emin_b[cur][c] : 0u;
                                const uint16_t qh = (CodebookId == 17) ? sh.base.smem_qh_b[cur][c] : 0u;
                                const int32_t p0 = kNeedsSums ? sh.base.smem_sum_a[cur][0][r] : 0;
                                const int32_t p1 = kNeedsSums ? sh.base.smem_sum_a[cur][1][r] : 0;
                                const int32_t p2 = kNeedsSums ? sh.base.smem_sum_a[cur][2][r] : 0;
                                const int32_t p3 = kNeedsSums ? sh.base.smem_sum_a[cur][3][r] : 0;
                                sum0[nf][e] = __fadd_rn(sum0[nf][e],
                                    native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                                        d_lo[e], d_hi[e], sh.base.smem_scale_a[cur][r], sc, sec, em,
                                        p0 + p1 + p2 + p3, p0 + p1, p2 + p3, qh, p0, p1, p2, p3));
                            }
                        }
                    }

                    // Term 1 (residual) - disjoint register lifetime reuses d_lo/d_hi/a1!
                    {
                        uint32_t a1[4];
                        load_ldmatrix_a_m16n8k32(a1, &sh.smem_a_res[cur][warp_m * 16][0], kStrideWords, lane);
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
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                        {
                            const int r = warp_m * 16 + frag_row(lane, e);
                            const int c = col_off + frag_col(lane, e);
                            if constexpr (CodebookId == 19)
                            {
                                const float ws = __half2float(__ushort_as_half(sh.base.smem_scale_b[cur][c]));
                                sum1[nf][e] = __fadd_rn(sum1[nf][e],
                                    device_native_quantised_contract::singleScaleBlock(
                                        d_lo[e], ws, sh.smem_scale_res[cur][r]));
                            }
                            else
                            {
                                const uint16_t sc = sh.base.smem_scale_b[cur][c];
                                const uint16_t sec = Traits::requires_secondary_metadata ? sh.base.smem_sec_b[cur][c] : 0u;
                                sum1[nf][e] = __fadd_rn(sum1[nf][e],
                                    native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                                        d_lo[e], d_hi[e], sh.smem_scale_res[cur][r], sc, sec, 0u,
                                        0, 0, 0, 0u, 0, 0, 0, 0));
                            }
                        }
                    }
                }

                if (blk + 1 < blocks)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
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
                        out[static_cast<std::size_t>(g_row) * N + g_col] =
                            device_fp32_contract::add(sum0[nf][e], sum1[nf][e]);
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
     * 1 warp per (row, col) output element using warp-wide K reduction (zero SMEM required).
     */
    __device__ __forceinline__ void persistentFloatingProjection(
        const float *__restrict__ x,
        const PrefillMatrixOperand &w,
        float *__restrict__ out,
        int M,
        int cta_id,
        int num_ctas)
    {
        if (w.encoding == WeightEncoding::Absent || w.n <= 0 || w.k <= 0 || M <= 0)
            return;
        const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
        const int lane = static_cast<int>(threadIdx.x & 31u);
        const int total_warps = num_ctas * 8;
        const int global_warp = cta_id * 8 + warp_in_cta;
        const int total_outputs = M * w.n;

        for (int idx = global_warp; idx < total_outputs; idx += total_warps)
        {
            const int row = idx / w.n;
            const int col = idx - row * w.n;
            const float *xr = x + static_cast<std::size_t>(row) * w.k;
            const std::size_t w_row_off = static_cast<std::size_t>(col) * w.k;
            float acc = 0.0f;
            if (w.encoding == WeightEncoding::FP16)
            {
                const auto *wh = static_cast<const __half *>(w.floating_weights) + w_row_off;
                for (int k = lane; k < w.k; k += 32)
                    acc = fmaf(xr[k], __half2float(wh[k]), acc);
            }
            else if (w.encoding == WeightEncoding::BF16)
            {
                const auto *wb = static_cast<const __nv_bfloat16 *>(w.floating_weights) + w_row_off;
                for (int k = lane; k < w.k; k += 32)
                    acc = fmaf(xr[k], __bfloat162float(wb[k]), acc);
            }
            else
            {
                const auto *wf = static_cast<const float *>(w.floating_weights) + w_row_off;
                for (int k = lane; k < w.k; k += 32)
                    acc = fmaf(xr[k], wf[k], acc);
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
                acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, mask));
            if (lane == 0)
                out[static_cast<std::size_t>(row) * w.n + col] = acc;
        }
    }

    /**
     * @brief Phase 1: Optional HC ResidualWrite + BranchRMSNorm(4H) + SingleQ8 + optional FP32/Quantised Injection.
     *
     * Each CTA owns full token rows (grid-strided over live_rows) and uses exact 256-lane
     * `branch_norm_native::squareSum` for canonical bit-accurate RMSNorm.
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
        int num_ctas)
    {
        const unsigned tid = threadIdx.x;
        const unsigned lane = tid & 31u;
        const int width = hidden * 4;
        const int blocks_per_branch = hidden / 32;
        const bool do_float_inj = (injection.encoding == WeightEncoding::FP32 ||
                                   injection.encoding == WeightEncoding::FP16 ||
                                   injection.encoding == WeightEncoding::BF16) &&
                                  (injection_out != nullptr);

        for (int row = cta_id; row < live_rows; row += num_ctas)
        {
            const std::size_t r4 = static_cast<std::size_t>(row) * width;
            const std::size_t r1 = static_cast<std::size_t>(row) * hidden;
            float ia0 = 0.0f, ia1 = 0.0f, ia2 = 0.0f, ia3 = 0.0f;

            // Exact per-branch HC ResidualWrite + BranchRMSNorm(hidden) matching GPUBranchRMSNormBody.cuh
#pragma unroll 1
            for (int br = 0; br < 4; ++br)
            {
                const std::size_t br_off = static_cast<std::size_t>(br) * hidden;
                const std::size_t br_base = r4 + br_off;
                const float gb = has_previous_write
                    ? qwen4exp::branch_norm_native::residualGate(prev_gates[static_cast<std::size_t>(row) * 4u + br])
                    : 0.0f;

                float sq_sum = 0.0f;
                for (int ch = static_cast<int>(tid); ch < hidden; ch += 256)
                {
                    float v;
                    if (has_previous_write)
                    {
                        v = qwen4exp::branch_norm_native::residualValue(
                            prev_residual[br_base + ch], gb, prev_block[r1 + ch]);
                        trunk_out[br_base + ch] = v;
                    }
                    else
                    {
                        v = trunk_out[br_base + ch];
                    }
                    sq_sum = fmaf(v, v, sq_sum);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, norm_smem_256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, hidden, hc_eps);

                for (int blk = static_cast<int>(tid >> 5); blk < blocks_per_branch; blk += 8)
                {
                    const int ch = blk * 32 + static_cast<int>(lane);
                    const int c = br * hidden + ch;
                    const float nval = qwen4exp::branch_norm_native::normalizedElement(
                        trunk_out[br_base + ch], inv_rms, norm_gain[c]);
                    if (normalized_out != nullptr)
                        normalized_out[br_base + ch] = nval;
                    const std::size_t q_blk =
                        (static_cast<std::size_t>(row) * 4u + br) * blocks_per_branch + blk;
                    quantizeWarp32BlockQ8(
                        nval,
                        norm_q8_codes + q_blk * 32u,
                        norm_q8_scales + q_blk,
                        norm_q8_sums ? (norm_q8_sums + q_blk * 4u) : nullptr,
                        lane);
                    if (do_float_inj)
                    {
                        ia0 = fmaf(nval, loadFloatingWeightElem(injection.encoding, injection.floating_weights, static_cast<std::size_t>(0) * width + c), ia0);
                        ia1 = fmaf(nval, loadFloatingWeightElem(injection.encoding, injection.floating_weights, static_cast<std::size_t>(1) * width + c), ia1);
                        ia2 = fmaf(nval, loadFloatingWeightElem(injection.encoding, injection.floating_weights, static_cast<std::size_t>(2) * width + c), ia2);
                        ia3 = fmaf(nval, loadFloatingWeightElem(injection.encoding, injection.floating_weights, static_cast<std::size_t>(3) * width + c), ia3);
                    }
                }
                __syncthreads();
            }
            if (do_float_inj)
            {
                auto reduce_br = [&](int br, float s) {
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, mask));
                    if (lane == 0u)
                        norm_smem_256[br * 8 + (tid >> 5)] = s;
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
                    injection_out[static_cast<std::size_t>(row) * 4u + tid] = s;
                }
                __syncthreads();
            }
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
        __half *__restrict__ fp16_out = nullptr)
    {
        const unsigned tid = threadIdx.x;
        const unsigned lane = tid & 31u;
        const int blocks = hidden / 32;

        for (int row = cta_id; row < live_rows; row += num_ctas)
        {
            const std::size_t r4 = static_cast<std::size_t>(row) * (hidden * 4);
            const std::size_t r1 = static_cast<std::size_t>(row) * hidden;

            float sq_sum = 0.0f;
            float sh_gate_acc = 0.0f;

            if (!apply_ffn_norm)
            {
                for (int blk = static_cast<int>(tid >> 5); blk < blocks; blk += 8)
                {
                    const int ch = blk * 32 + static_cast<int>(lane);
                    float sum = 0.0f;
#pragma unroll
                    for (int br = 0; br < 4; ++br)
                    {
                        const std::size_t idx = r4 + static_cast<std::size_t>(br) * hidden + ch;
                        sum = qwen4exp::branch_norm_native::appendReadBranch(
                            sum, read_logits[idx], normalized_branches[idx]);
                    }
                    // Canonical 4-branch HC average (matches GPUQwen4ExpKernels.cuh and CUDARetainedHCPrefix.cuh).
                    sum = __fmul_rn(sum, 0.25f);
                    if (mixed_out != nullptr)
                        mixed_out[r1 + ch] = sum;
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
                        sh_gate_acc = fmaf(sum, shared_gate_vec[ch], sh_gate_acc);
                }
                if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
                {
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        sh_gate_acc = __fadd_rn(sh_gate_acc, __shfl_xor_sync(0xffffffffu, sh_gate_acc, mask));
                    if (lane == 0u)
                        norm_smem_256[tid >> 5] = sh_gate_acc;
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
                for (int ch = static_cast<int>(tid); ch < hidden; ch += 256)
                {
                    float sum = 0.0f;
#pragma unroll
                    for (int br = 0; br < 4; ++br)
                    {
                        const std::size_t idx = r4 + static_cast<std::size_t>(br) * hidden + ch;
                        sum = qwen4exp::branch_norm_native::appendReadBranch(
                            sum, read_logits[idx], normalized_branches[idx]);
                    }
                    // Canonical 4-branch HC average (matches GPUQwen4ExpKernels.cuh and CUDARetainedHCPrefix.cuh).
                    sum = __fmul_rn(sum, 0.25f);
                    mixed_out[r1 + ch] = sum;
                    sq_sum = fmaf(sum, sum, sq_sum);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, norm_smem_256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, hidden, ffn_eps);

                for (int blk = static_cast<int>(tid >> 5); blk < blocks; blk += 8)
                {
                    const int ch = blk * 32 + static_cast<int>(lane);
                    const float g = ffn_norm_subtract_one ? (1.0f + ffn_norm_gain[ch]) : ffn_norm_gain[ch];
                    const float nval = qwen4exp::branch_norm_native::normalizedElement(mixed_out[r1 + ch], inv_rms, g);
                    if (ffn_normalized_out != nullptr)
                        ffn_normalized_out[r1 + ch] = nval;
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
                        sh_gate_acc = fmaf(nval, shared_gate_vec[ch], sh_gate_acc);
                }
                __syncthreads();
                if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
                {
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        sh_gate_acc = __fadd_rn(sh_gate_acc, __shfl_xor_sync(0xffffffffu, sh_gate_acc, mask));
                    if (lane == 0u)
                        norm_smem_256[tid >> 5] = sh_gate_acc;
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
