/**
 * @file ROCmRetainedQSA.hip
 * @brief Spill-free resident ROCm cooperative QSA Pre-Attention and Post-Attention megakernels.
 *
 * Replaces all 35 participant-local ROCm QSA attention kernels per layer with 4:
 *   1. rocmRetainedQSAPreAttentionKernel (HC prefix + replay + Wq(split)/Wk/Wv +
 *      qsa_key/query + QK RMSNorm + 64-dim RoPE + FP16 KV ring append + advance)
 *   2. Standalone QSA Indexer
 *   3. Standalone selectedAttentionFP16Tiles
 *   4. rocmRetainedQSAPostAttentionKernel (foldAttentionPrefix + commitPartial +
 *      sigmoid fa_gate + Q8 staging + Wo projection)
 *
 * Compiles with zero VGPR/SGPR spills across both gfx906 and gfx1100 and supports
 * all 18 NativeQuantised codebooks plus BF16/FP16/FP32 indexer weights across
 * arbitrary ROCm topologies (4xROCm TP4, 2xROCm+2xCPU TP2, singleton, etc.).
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "kernels/rocm/qwen4exp/ROCmRetainedQSA.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/FullNativeHCFFNBarrierLayout.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/NativeCounter64.h"
#include "kernels/common/OriginalSingleQ8Block32.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/qwen4exp/QwenSparseMath.h"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/gemm/ROCmFullNativeHCFFNPrefixBody.hip.inc"
#include "kernels/rocm/gemm/ROCmNativeQuantisedBlockMetadata.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedDecodeEquivalentMath.h"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"
#include "kernels/rocm/moe/ROCmOriginalRouterPhase.hip.inc"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::retained_qsa
{
namespace
{
    constexpr unsigned kHidden = 2560u;
    constexpr unsigned kLowRank = 320u;
    constexpr unsigned kThreads = 1024u;
    constexpr unsigned kMaxKPartitions = 32u;
    constexpr unsigned kMaxOutBlocks = kMaxROCmRetainedQSAQHeads * 8u; // 192

    template <class T>
    __device__ __forceinline__ T qsaGlobalRead(const void *pointer)
    {
        const auto *source = reinterpret_cast<const unsigned char __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(pointer));
        T value;
        __builtin_memcpy(&value, source, sizeof(T));
        return value;
    }

    /** @brief Non-temporal streaming weight load (glc+slc on gfx906) preserving MI50's 4 MB L2 for activations/KV. */
    template <class T>
    __device__ __forceinline__ T qsaNtWeightRead(const void *pointer)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (sizeof(T) == 16u)
        {
            using RawV4 = int __attribute__((ext_vector_type(4)));
            const auto *source = reinterpret_cast<const RawV4 __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(pointer));
            const RawV4 v = __builtin_nontemporal_load(source);
            T out;
            __builtin_memcpy(&out, &v, sizeof(T));
            return out;
        }
        else if constexpr (sizeof(T) == 8u)
        {
            using RawV2 = unsigned int __attribute__((ext_vector_type(2)));
            const auto *source = reinterpret_cast<const RawV2 __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(pointer));
            const RawV2 v = __builtin_nontemporal_load(source);
            T out;
            __builtin_memcpy(&out, &v, sizeof(T));
            return out;
        }
        else
        {
            const auto *source = reinterpret_cast<const T __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(pointer));
            return __builtin_nontemporal_load(source);
        }
#else
        return qsaGlobalRead<T>(pointer);
#endif
    }

    /** @brief 16-byte-aligned 48-byte Q8 block for bank-conflict-free ds_read_b128. */
    struct alignas(16) QSAQ8Block48
    {
        union
        {
            std::int32_t qs[8];
            struct
            {
                int4 q0;
                int4 q1;
            };
        };
        float scale;
        std::int32_t pad[3];
    };
    static_assert(sizeof(QSAQ8Block48) == 48u && alignof(QSAQ8Block48) == 16u);

    constexpr std::size_t kBarrierBytes =
        (FullNativeHCFFNBarrierLayout::bytes + 63u) & ~std::size_t(63u);
    constexpr std::size_t kPostBarrierOffset = kBarrierBytes;
    constexpr std::size_t kOutQ8Offset = kPostBarrierOffset + 64u;
    constexpr std::size_t kTotalScratchBytes =
        ((kOutQ8Offset + kMaxOutBlocks * sizeof(QSAQ8Block48)) + 15u) & ~std::size_t(15u);

    /** @brief Single-RMW weighted scalar resident grid barrier for gfx906 across arbitrary gridDim.x <= 65536. */
    template <unsigned PhaseCount>
    struct QSAScalarGridBarrier
    {
        static constexpr unsigned kStride = 65536u;
        static constexpr unsigned kMask = kStride - 1u;
        std::uint32_t *words;
        unsigned phase = 0u;
        __device__ __forceinline__ void syncEx(bool drain_vm)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if (!words || phase >= PhaseCount)
                __builtin_trap();
            const unsigned members = __builtin_amdgcn_readfirstlane(gridDim.x);
            const unsigned bid0 = __builtin_amdgcn_readfirstlane(blockIdx.x);
            std::uint32_t *counter = words + ResidentGridBarrierLayout<PhaseCount>::words_per_phase * phase;
            if (drain_vm)
                __asm__ volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            else
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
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
            ++phase;
#else
            (void)drain_vm;
            __builtin_trap();
#endif
        }
        __device__ __forceinline__ void sync() { syncEx(true); }
    };

    /** @brief Wave-uniform LDS holder for IQ lookup tables and active projection metadata (0B VGPR spills). */
    struct QsaGeneralLds
    {
        const std::uint32_t *iq3s;
        const std::uint32_t *iq3xxs;
        const std::uint64_t *iq2s;
        const std::uint64_t *iq2xs;
        const std::uint64_t *iq2xxs;
        const std::uint64_t *iq1s;
        const std::uint8_t *payload;
        const void *scales;
        const void *mins;
        const void *emins;
        float *output;
        unsigned n;
        unsigned k_partitions;
        unsigned cb;
        unsigned metadata_layout;
        unsigned split_q_gate;
    };

    /** @brief Phase-exclusive static LDS for Pre-Attention. */
    union ROCmQSAPreShared
    {
        FullNativeHCFFNPrefixScratch hc;
        QSAQ8Block48 activation[kHidden / 32u];
    };

    /** @brief Phase-exclusive static LDS for Post-Attention. */
    union ROCmQSAPostShared
    {
        struct
        {
            float scales[33];
            float denominator;
            float cached_maximum[33];
            float cached_denominator[33];
            std::uint32_t cached_keys[33];
            std::uint32_t cached_values[33];
        } fold;
        QSAQ8Block48 wo_act[kMaxOutBlocks];
    };

    /** @brief Exact all-codebook K32 block dot contribution on ROCm (vectorized loads, AS3 act, 0 spills). */
    template <std::uint8_t CB>
    __device__ __forceinline__ float qsaGeneralBlockContribution(
        const QsaGeneralLds &gen_lds,
        unsigned blk,
        unsigned col,
        unsigned n_cols,
        const QSAQ8Block48 __attribute__((opencl_local)) *act)
    {
        NativeEmbeddingIQTables single_iq{};
        if constexpr (CB == 11u) single_iq.iq3s = full_hc_native::prefixWaveUniform(gen_lds.iq3s);
        else if constexpr (CB == 12u) single_iq.iq3xxs = full_hc_native::prefixWaveUniform(gen_lds.iq3xxs);
        else if constexpr (CB == 13u) single_iq.iq2s = full_hc_native::prefixWaveUniform(gen_lds.iq2s);
        else if constexpr (CB == 14u) single_iq.iq2xs = full_hc_native::prefixWaveUniform(gen_lds.iq2xs);
        else if constexpr (CB == 15u) single_iq.iq2xxs = full_hc_native::prefixWaveUniform(gen_lds.iq2xxs);
        else if constexpr (CB == 16u || CB == 17u) single_iq.iq1s = full_hc_native::prefixWaveUniform(gen_lds.iq1s);
        rocm_q8_residual::NativeDecoder decoder(single_iq);
        using Traits = rocm_q8_residual::NativeDecoder::CodebookTraits<CB>;
        using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
        constexpr unsigned bytes = static_cast<unsigned>(Traits::payload_bytes);
        const std::size_t linear = static_cast<std::size_t>(blk) * n_cols + col;
        const auto *a128 = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local)) *>(act->qs);
        constexpr std::int32_t ones = 0x01010101;
        const std::uint8_t *pay_src = full_hc_native::prefixWaveUniform(gen_lds.payload) + linear * bytes;

        if constexpr (CB == 19u)
        {
            std::int32_t dot = 0;
            {
                const int4 w0 = qsaNtWeightRead<int4>(pay_src);
                const RawLdsInt4 a0 = a128[0];
                dot = rocm_integer_contract::signedDot4(a0[0], w0.x, dot);
                dot = rocm_integer_contract::signedDot4(a0[1], w0.y, dot);
                dot = rocm_integer_contract::signedDot4(a0[2], w0.z, dot);
                dot = rocm_integer_contract::signedDot4(a0[3], w0.w, dot);
            }
            {
                const int4 w1 = qsaNtWeightRead<int4>(pay_src + 16u);
                const RawLdsInt4 a1 = a128[1];
                dot = rocm_integer_contract::signedDot4(a1[0], w1.x, dot);
                dot = rocm_integer_contract::signedDot4(a1[1], w1.y, dot);
                dot = rocm_integer_contract::signedDot4(a1[2], w1.z, dot);
                dot = rocm_integer_contract::signedDot4(a1[3], w1.w, dot);
            }
            const std::uint16_t primary = qsaGlobalRead<std::uint16_t>(
                full_hc_native::prefixWaveUniform(static_cast<const std::uint16_t *>(gen_lds.scales)) + linear);
            return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CB>(
                dot, 0, act->scale, primary, 0u, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
        }

        std::int32_t w[8];
        decoder.template decode_groups_vec<CB>(pay_src, w);
        const std::uint16_t iq1m_qh = Traits::is_iq1_m
            ? static_cast<std::uint16_t>(
                  static_cast<std::uint16_t>(qsaGlobalRead<std::uint8_t>(pay_src + 4u)) |
                  (static_cast<std::uint16_t>(qsaGlobalRead<std::uint8_t>(pay_src + 5u)) << 8u))
            : 0u;
        const auto load_meta = [&]() {
            const auto meta_planes = rocm_native_metadata::planesFromLayout(
                full_hc_native::prefixWaveUniform(gen_lds.scales),
                full_hc_native::prefixWaveUniform(gen_lds.mins),
                full_hc_native::prefixWaveUniform(gen_lds.emins),
                static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gen_lds.metadata_layout)));
            return rocm_native_metadata::blockMetadata<CB>(meta_planes, blk, col, n_cols);
        };
        if constexpr (Traits::is_dual_scale)
        {
            std::int32_t dot_lo = 0, dot_hi = 0, sum_lo = 0, sum_hi = 0;
            std::int32_t sg0 = 0, sg1 = 0, sg2 = 0, sg3 = 0;
            {
                const RawLdsInt4 a0 = a128[0];
                dot_lo = rocm_integer_contract::signedDot4(a0[0], w[0], dot_lo);
                dot_lo = rocm_integer_contract::signedDot4(a0[1], w[1], dot_lo);
                dot_lo = rocm_integer_contract::signedDot4(a0[2], w[2], dot_lo);
                dot_lo = rocm_integer_contract::signedDot4(a0[3], w[3], dot_lo);
                if constexpr (Traits::is_iq1_m)
                {
                    sg0 = rocm_integer_contract::signedDot4(a0[1], ones, rocm_integer_contract::signedDot4(a0[0], ones, 0));
                    sg1 = rocm_integer_contract::signedDot4(a0[3], ones, rocm_integer_contract::signedDot4(a0[2], ones, 0));
                    sum_lo = sg0 + sg1;
                }
                else if constexpr (Traits::is_dual_scale_asym || Traits::is_asymmetric)
                {
                    sum_lo = rocm_integer_contract::signedDot4(a0[0], ones, sum_lo);
                    sum_lo = rocm_integer_contract::signedDot4(a0[1], ones, sum_lo);
                    sum_lo = rocm_integer_contract::signedDot4(a0[2], ones, sum_lo);
                    sum_lo = rocm_integer_contract::signedDot4(a0[3], ones, sum_lo);
                }
            }
            {
                const RawLdsInt4 a1 = a128[1];
                dot_hi = rocm_integer_contract::signedDot4(a1[0], w[4], dot_hi);
                dot_hi = rocm_integer_contract::signedDot4(a1[1], w[5], dot_hi);
                dot_hi = rocm_integer_contract::signedDot4(a1[2], w[6], dot_hi);
                dot_hi = rocm_integer_contract::signedDot4(a1[3], w[7], dot_hi);
                if constexpr (Traits::is_iq1_m)
                {
                    sg2 = rocm_integer_contract::signedDot4(a1[1], ones, rocm_integer_contract::signedDot4(a1[0], ones, 0));
                    sg3 = rocm_integer_contract::signedDot4(a1[3], ones, rocm_integer_contract::signedDot4(a1[2], ones, 0));
                    sum_hi = sg2 + sg3;
                }
                else if constexpr (Traits::is_dual_scale_asym || Traits::is_asymmetric)
                {
                    sum_hi = rocm_integer_contract::signedDot4(a1[0], ones, sum_hi);
                    sum_hi = rocm_integer_contract::signedDot4(a1[1], ones, sum_hi);
                    sum_hi = rocm_integer_contract::signedDot4(a1[2], ones, sum_hi);
                    sum_hi = rocm_integer_contract::signedDot4(a1[3], ones, sum_hi);
                }
            }
            const auto meta = load_meta();
            return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CB>(
                dot_lo, dot_hi, act->scale, meta.primary, meta.secondary, meta.emin,
                sum_lo + sum_hi, sum_lo, sum_hi, iq1m_qh, sg0, sg1, sg2, sg3);
        }
        else
        {
            std::int32_t dot = 0, sum_a = 0;
            {
                const RawLdsInt4 a0 = a128[0];
                dot = rocm_integer_contract::signedDot4(a0[0], w[0], dot);
                dot = rocm_integer_contract::signedDot4(a0[1], w[1], dot);
                dot = rocm_integer_contract::signedDot4(a0[2], w[2], dot);
                dot = rocm_integer_contract::signedDot4(a0[3], w[3], dot);
                if constexpr (Traits::is_asymmetric)
                {
                    sum_a = rocm_integer_contract::signedDot4(a0[0], ones, sum_a);
                    sum_a = rocm_integer_contract::signedDot4(a0[1], ones, sum_a);
                    sum_a = rocm_integer_contract::signedDot4(a0[2], ones, sum_a);
                    sum_a = rocm_integer_contract::signedDot4(a0[3], ones, sum_a);
                }
            }
            {
                const RawLdsInt4 a1 = a128[1];
                dot = rocm_integer_contract::signedDot4(a1[0], w[4], dot);
                dot = rocm_integer_contract::signedDot4(a1[1], w[5], dot);
                dot = rocm_integer_contract::signedDot4(a1[2], w[6], dot);
                dot = rocm_integer_contract::signedDot4(a1[3], w[7], dot);
                if constexpr (Traits::is_asymmetric)
                {
                    sum_a = rocm_integer_contract::signedDot4(a1[0], ones, sum_a);
                    sum_a = rocm_integer_contract::signedDot4(a1[1], ones, sum_a);
                    sum_a = rocm_integer_contract::signedDot4(a1[2], ones, sum_a);
                    sum_a = rocm_integer_contract::signedDot4(a1[3], ones, sum_a);
                }
            }
            const auto meta = load_meta();
            return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CB>(
                dot, 0, act->scale, meta.primary, meta.secondary, 0u, sum_a, 0, 0, 0u, 0, 0, 0, 0);
        }
    }

    /** @brief 1-pass float4 exact 0-ULP original_single_q8 publisher into bank-conflict-free QSAQ8Block48 LDS. */
    __device__ __forceinline__ void qsaPublishSingleQ8FourLds(
        float4 val, unsigned quad, QSAQ8Block48 *act_lds)
    {
        float maximum;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
        maximum = full_hc_native::prefixQuietMax32(val);
#else
        float a = fabsf(val.x), b = fabsf(val.y), c = fabsf(val.z), d = fabsf(val.w);
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1)
        {
            a = fmaxf(a, __shfl_down(a, offset, 8));
            b = fmaxf(b, __shfl_down(b, offset, 8));
            c = fmaxf(c, __shfl_down(c, offset, 8));
            d = fmaxf(d, __shfl_down(d, offset, 8));
        }
        maximum = __shfl(fmaxf(fmaxf(a, c), fmaxf(b, d)), 0, 8);
#endif
        const float scale = rocm::decode_equivalent::q8Scale(maximum);
        const float inverse = 1.0f / scale;
        const unsigned q0 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(val.x, inverse)) & 255u;
        const unsigned q1 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(val.y, inverse)) & 255u;
        const unsigned q2 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(val.z, inverse)) & 255u;
        const unsigned q3 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(val.w, inverse)) & 255u;
        const unsigned packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        auto &blk = act_lds[quad >> 3];
        blk.qs[quad & 7u] = __builtin_bit_cast(std::int32_t, packed);
        if ((quad & 7u) == 0u)
            blk.scale = scale;
    }

    template <int Ctrl>
    __device__ __forceinline__ float qsaDppMove(float v) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
        return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), Ctrl, 0xf, 0xf, true));
#else
        return v;
#endif
    }

    /** @brief Exact ascending 0..15 partition fold on lane (p==0) using 1-cycle GFX906 DPP row_shl:1..15 (0 ds_bpermute). */
    __device__ __forceinline__ float qsaFold16Ascending(float part_acc) noexcept
    {
        namespace numeric = device_fp32_contract;
        float total = numeric::add(0.0f, part_acc);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
        total = numeric::add(total, qsaDppMove<0x101>(part_acc));
        total = numeric::add(total, qsaDppMove<0x102>(part_acc));
        total = numeric::add(total, qsaDppMove<0x103>(part_acc));
        total = numeric::add(total, qsaDppMove<0x104>(part_acc));
        total = numeric::add(total, qsaDppMove<0x105>(part_acc));
        total = numeric::add(total, qsaDppMove<0x106>(part_acc));
        total = numeric::add(total, qsaDppMove<0x107>(part_acc));
        total = numeric::add(total, qsaDppMove<0x108>(part_acc));
        total = numeric::add(total, qsaDppMove<0x109>(part_acc));
        total = numeric::add(total, qsaDppMove<0x10a>(part_acc));
        total = numeric::add(total, qsaDppMove<0x10b>(part_acc));
        total = numeric::add(total, qsaDppMove<0x10c>(part_acc));
        total = numeric::add(total, qsaDppMove<0x10d>(part_acc));
        total = numeric::add(total, qsaDppMove<0x10e>(part_acc));
        total = numeric::add(total, qsaDppMove<0x10f>(part_acc));
#else
        total = numeric::add(total, full_hc_native::prefixQuadLane<1>(part_acc));
        total = numeric::add(total, full_hc_native::prefixQuadLane<2>(part_acc));
        total = numeric::add(total, full_hc_native::prefixQuadLane<3>(part_acc));
#pragma unroll
        for (int pi = 4; pi < 16; ++pi)
            total = numeric::add(total, __shfl(part_acc, pi, 16));
#endif
        return total;
    }

    /** @brief Exact ascending canonical k_partitions LDS fold (1-barrier Wave16 when kb <= 16) + Q/fa_gate split publish (0-ULP). */
    template <unsigned NT = kThreads, bool CompactPath = false>
    __device__ __forceinline__ void qsaFoldAndPublishChunk(
        float __attribute__((opencl_local)) *terms_lds,
        unsigned blocks,
        unsigned kb,
        unsigned cols,
        unsigned cb,
        unsigned lds_floats,
        const full_hc_native::PrefixFastDiv32 &col_div,
        bool split_q_gate,
        float *proj_output,
        float *dst_q,
        float *dst_gate)
    {
        namespace numeric = device_fp32_contract;
        const unsigned tid = threadIdx.x;
        const unsigned step = (blocks + kb - 1u) / kb;
        const auto publish_col = [&](unsigned lc, float total)
        {
            const unsigned column = cb + lc;
            if (split_q_gate)
            {
                const unsigned head = column >> 9;
                const unsigned within = column & 511u;
                if (within < 256u)
                    dst_q[head * 256u + within] = total;
                else
                    dst_gate[head * 256u + (within - 256u)] = total;
            }
            else
            {
                proj_output[column] = total;
            }
        };

        // Fast 1-barrier Wave16 exact ascending fold (1-cycle DPP for kb==16, zero parts_lds traffic, zero 2nd barrier!).
        if (CompactPath || (kb > 1u && kb <= 16u))
        {
            constexpr unsigned kGroups = NT >> 4;
            const unsigned group_id = tid >> 4;
            const unsigned p = tid & 15u;
            const unsigned base_lane = (tid & 63u) & ~15u;
            const bool is_kb16 = (kb == 16u);
#pragma unroll 1
            for (unsigned c0 = 0u; c0 < cols; c0 += kGroups)
            {
                const unsigned lc = c0 + group_id;
                if (lc < cols)
                {
                    float part_acc = 0.0f;
                    if (is_kb16 || p < kb)
                    {
                        const unsigned bf = p * step;
                        const unsigned bl = (bf + step < blocks) ? (bf + step) : blocks;
                        if (__builtin_expect(bl - bf == 3u, 0))
                        {
                            float f0 = terms_lds[(bf + 0u) * cols + lc];
                            float f1 = terms_lds[(bf + 1u) * cols + lc];
                            float f2 = terms_lds[(bf + 2u) * cols + lc];
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2));
#endif
                            part_acc = numeric::add(part_acc, f0);
                            part_acc = numeric::add(part_acc, f1);
                            part_acc = numeric::add(part_acc, f2);
                        }
                        else
                        {
                            unsigned b = bf;
#pragma unroll 1
                            for (; b + 4u <= bl; b += 4u)
                            {
                                float f0 = terms_lds[(b + 0u) * cols + lc];
                                float f1 = terms_lds[(b + 1u) * cols + lc];
                                float f2 = terms_lds[(b + 2u) * cols + lc];
                                float f3 = terms_lds[(b + 3u) * cols + lc];
#if defined(__HIP_DEVICE_COMPILE__)
                                asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3));
#endif
                                part_acc = numeric::add(part_acc, f0);
                                part_acc = numeric::add(part_acc, f1);
                                part_acc = numeric::add(part_acc, f2);
                                part_acc = numeric::add(part_acc, f3);
                            }
                            for (; b < bl; ++b)
                                part_acc = numeric::add(part_acc, terms_lds[b * cols + lc]);
                        }
                    }
                    float total = 0.0f;
                    if (__builtin_expect(is_kb16, 1))
                    {
                        total = qsaFold16Ascending(part_acc);
                    }
                    else
                    {
#pragma unroll 4
                        for (unsigned k = 0u; k < kb; ++k)
                        {
                            const float pv = __shfl(part_acc, static_cast<int>(base_lane + k), 64);
                            if (p == 0u)
                                total = numeric::add(total, pv);
                        }
                    }
                    if (p == 0u)
                        publish_col(lc, total);
                }
            }
            return;
        }

        if constexpr (!CompactPath)
        {
            const unsigned part_tasks = kb * cols;
            const bool parallel_fold = (kb > 1u && (blocks * cols + part_tasks) <= lds_floats);
            float final_total = 0.0f;
            if (parallel_fold)
            {
                auto *parts_lds = terms_lds + blocks * cols;
                for (unsigned pt = tid; pt < part_tasks; pt += NT)
                {
                    unsigned p = 0u, lc = 0u;
                    col_div.divmod(pt, p, lc);
                    const unsigned bf = p * step;
                    const unsigned bl = (bf + step < blocks) ? (bf + step) : blocks;
                    float part_acc = 0.0f;
                    unsigned b = bf;
#pragma unroll 1
                    for (; b + 4u <= bl; b += 4u)
                    {
                        float f0 = terms_lds[(b + 0u) * cols + lc];
                        float f1 = terms_lds[(b + 1u) * cols + lc];
                        float f2 = terms_lds[(b + 2u) * cols + lc];
                        float f3 = terms_lds[(b + 3u) * cols + lc];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3));
#endif
                        part_acc = numeric::add(part_acc, f0);
                        part_acc = numeric::add(part_acc, f1);
                        part_acc = numeric::add(part_acc, f2);
                        part_acc = numeric::add(part_acc, f3);
                    }
                    for (; b < bl; ++b)
                        part_acc = numeric::add(part_acc, terms_lds[b * cols + lc]);
                    parts_lds[pt] = part_acc;
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                if (tid < cols)
                {
                    unsigned p = 0u;
#pragma unroll 1
                    for (; p + 4u <= kb; p += 4u)
                    {
                        float v0 = parts_lds[(p + 0u) * cols + tid];
                        float v1 = parts_lds[(p + 1u) * cols + tid];
                        float v2 = parts_lds[(p + 2u) * cols + tid];
                        float v3 = parts_lds[(p + 3u) * cols + tid];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
                        final_total = numeric::add(final_total, v0);
                        final_total = numeric::add(final_total, v1);
                        final_total = numeric::add(final_total, v2);
                        final_total = numeric::add(final_total, v3);
                    }
                    for (; p < kb; ++p)
                        final_total = numeric::add(final_total, parts_lds[p * cols + tid]);
                }
            }
            else
            {
                if (tid < cols)
                {
#pragma unroll 1
                    for (unsigned p = 0u; p < kb; ++p)
                    {
                        const unsigned bf = p * step;
                        const unsigned bl = (bf + step < blocks) ? (bf + step) : blocks;
                        float part_acc = 0.0f;
                        for (unsigned b = bf; b < bl; ++b)
                            part_acc = numeric::add(part_acc, terms_lds[b * cols + tid]);
                        final_total = numeric::add(final_total, part_acc);
                    }
                }
            }
            if (tid < cols)
                publish_col(tid, final_total);
        }
    }

    /** @brief Zero-waste flat-task copy-free ping-pong NT Q8_0 projection over contiguous columns [c_begin, c_end). */
    template <unsigned NT = kThreads, bool CompactPath = false, bool TwoWay = true>
    __device__ __forceinline__ void qsaCompleteFlatQ8(
        const ROCmRetainedQSAProjection &proj,
        unsigned c_begin,
        unsigned c_end,
        const QSAQ8Block48 *activated,
        unsigned width,
        float *lds_buf,
        unsigned lds_floats,
        bool split_q_gate,
        float *dst_q,
        float *dst_gate)
    {
        if (c_begin >= c_end)
            return;
        constexpr unsigned kHalfNT = NT >> 1;
        const unsigned tid = threadIdx.x;
        const unsigned pair_id = tid >> 1;
        const unsigned half_part = tid & 1u;
        const unsigned blocks = width >> 5;
        const unsigned kb = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(proj.k_partitions));
        const unsigned n_cols = static_cast<unsigned>(proj.weights.n);
        const std::uint8_t *payload = proj.weights.payload;
        const unsigned short *scales = static_cast<const unsigned short *>(proj.weights.scales);
        using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
        const auto *act_lds = (const QSAQ8Block48 __attribute__((opencl_local)) *)(
            (const unsigned char __attribute__((opencl_local)) *)activated);
        auto *terms_lds = (float __attribute__((opencl_local)) *)(
            (unsigned char __attribute__((opencl_local)) *)lds_buf);

        const unsigned total_c = c_end - c_begin;
        const unsigned per_col_floats = (CompactPath || (kb > 1u && kb <= 16u)) ? blocks : (blocks + kb);
        const unsigned lds_col_cap = (lds_floats >= per_col_floats)
            ? (lds_floats / per_col_floats)
            : max(1u, lds_floats / blocks);
        const unsigned chunks = (total_c + lds_col_cap - 1u) / lds_col_cap;
        const unsigned max_chunk_cols = (total_c + chunks - 1u) / chunks;
#pragma unroll 1
        for (unsigned cb = c_begin; cb < c_end; cb += max_chunk_cols)
        {
            const unsigned cols = min(max_chunk_cols, c_end - cb);
            const unsigned total_tasks = blocks * cols;
            const auto col_div = full_hc_native::PrefixFastDiv32::make(cols);
            const unsigned q_step = kHalfNT / cols;
            const unsigned r_step = kHalfNT - q_step * cols;

            const auto pay_view = full_hc_native::makeSlcBufferView(payload);
            const auto sc_view = full_hc_native::makeSlcBufferView(scales);
            const auto load_at = [&](unsigned blk, unsigned lc, int4 &wv, unsigned short &sv)
            {
                const std::uint32_t e = blk * n_cols + (cb + lc);
                wv = full_hc_native::slcBufLoadInt4(pay_view, (e << 5) | (half_part << 4));
                // Branch-free L1-hit scale load on both lanes removes EXEC-mask divergence in TwoWay loop.
                sv = full_hc_native::slcBufLoadU16(sc_view, e << 1);
            };
            const auto consume_task = [&](unsigned t, unsigned blk, int4 wv, unsigned short sv)
            {
                const RawLdsInt4 aq = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local)) *>(
                    act_lds[blk].qs)[half_part];
                int d = 0;
                d = rocm_integer_contract::signedDot4(aq[0], wv.x, d);
                d = rocm_integer_contract::signedDot4(aq[1], wv.y, d);
                d = rocm_integer_contract::signedDot4(aq[2], wv.z, d);
                d = rocm_integer_contract::signedDot4(aq[3], wv.w, d);
                const int full = full_hc_native::prefixPairSumXor1(d);
                if (half_part == 0u)
                {
                    unsigned sv_u = sv;
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(sv_u));
#endif
                    const float ws = __half2float(__ushort_as_half(static_cast<unsigned short>(sv_u)));
                    terms_lds[t] =
                        device_native_quantised_contract::singleScaleBlock(full, ws, act_lds[blk].scale);
                }
            };
            const auto step_blk_lc = [&](unsigned b, unsigned l, unsigned &bo, unsigned &lo)
            {
                bo = b + q_step;
                lo = l + r_step;
                if (lo >= cols)
                {
                    lo -= cols;
                    ++bo;
                }
            };

            if (pair_id < total_tasks)
            {
                if constexpr (TwoWay)
                {
                    int4 w0{}, w1{};
                    unsigned short sc0 = 0u, sc1 = 0u;
                    unsigned blk0 = 0u, lc0 = 0u, blk1 = 0u, lc1 = 0u;
                    col_div.divmod(pair_id, blk0, lc0);
                    load_at(blk0, lc0, w0, sc0);
                    unsigned t = pair_id;
                    // Branch-free steady-state 2-in-flight loop: keeps w1/sc1 strictly in flight (vmcnt(2))
                    // across consume_task(op0), avoiding SIInsertWaitcnts CFG-merge vmcnt(0) stalls.
#pragma unroll 1
                    for (; t + 2u * kHalfNT < total_tasks; t += 2u * kHalfNT)
                    {
                        step_blk_lc(blk0, lc0, blk1, lc1);
                        load_at(blk1, lc1, w1, sc1);
                        consume_task(t, blk0, w0, sc0);
                        step_blk_lc(blk1, lc1, blk0, lc0);
                        load_at(blk0, lc0, w0, sc0);
                        consume_task(t + kHalfNT, blk1, w1, sc1);
                    }
                    const bool has1 = (t + kHalfNT < total_tasks);
                    if (has1)
                    {
                        step_blk_lc(blk0, lc0, blk1, lc1);
                        load_at(blk1, lc1, w1, sc1);
                    }
                    consume_task(t, blk0, w0, sc0);
                    if (has1)
                        consume_task(t + kHalfNT, blk1, w1, sc1);
                }
                else
                {
                    unsigned blk = 0u, lc = 0u;
                    col_div.divmod(pair_id, blk, lc);
#pragma unroll 1
                    for (unsigned t = pair_id; t < total_tasks; t += kHalfNT)
                    {
                        int4 w{};
                        unsigned short sc = 0u;
                        load_at(blk, lc, w, sc);
                        consume_task(t, blk, w, sc);
                        step_blk_lc(blk, lc, blk, lc);
                    }
                }
            }

            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            qsaFoldAndPublishChunk<NT, CompactPath>(
                terms_lds, blocks, kb, cols, cb, lds_floats, col_div,
                split_q_gate, proj.output, dst_q, dst_gate);
            if (cb + max_chunk_cols < c_end)
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /** @brief Full-rate 1-cycle GFX9 v_mul_u32_u24 Q6_K high-2-bit unpack (avoids quarter-rate 32-bit mul). */
    __device__ __forceinline__ std::uint32_t qsaUnpackQ6KHi2(std::uint32_t qh_byte) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        std::uint32_t m0, m1;
        asm("v_mul_u32_u24 %0, %1, %2" : "=v"(m0) : "s"(0x00010010u), "v"(qh_byte));
        asm("v_mul_u32_u24 %0, %1, %2" : "=v"(m1) : "s"(0x00400400u), "v"(qh_byte));
        return (m0 & 0x00300030u) | (m1 & 0x30003000u);
#else
        return ((qh_byte & 0x03u) << 4) | ((qh_byte & 0x0Cu) << 10) |
               ((qh_byte & 0x30u) << 16) | ((qh_byte & 0xC0u) << 22);
#endif
    }

    /** @brief Decode and accumulate one Q6_K K32 block against AS3 LDS Q8 activations (0-ULP exact, 1-cycle u24). */
    __device__ __forceinline__ float qsaConsumeQ6KBlock(
        const QSAQ8Block48 __attribute__((opencl_local)) *act_lds,
        unsigned blk,
        uint2 ql01, uint2 ql23, uint2 qh01,
        std::uint16_t primary, std::uint16_t secondary)
    {
        using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
        const auto *a128 = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local)) *>(act_lds[blk].qs);
        const RawLdsInt4 a0 = a128[0];
        const RawLdsInt4 a1 = a128[1];
        const std::uint32_t raws[4]{ql01.x, ql01.y, ql23.x, ql23.y};
        const std::uint32_t qh_lo = qh01.x;
        const std::uint32_t qh_hi = qh01.y;
        std::int32_t dot_lo = 0, dot_hi = 0;
#pragma unroll
        for (unsigned g = 0u; g < 4u; ++g)
        {
            const std::uint32_t raw = raws[g];
            const std::uint32_t lo_u = (raw & 0x0F0F0F0Fu) | qsaUnpackQ6KHi2((qh_lo >> (g * 8u)) & 0xFFu);
            const std::uint32_t hi_u = ((raw >> 4) & 0x0F0F0F0Fu) | qsaUnpackQ6KHi2((qh_hi >> (g * 8u)) & 0xFFu);
            const std::int32_t w_lo = static_cast<std::int32_t>((lo_u + 0x60606060u) ^ 0x80808080u);
            const std::int32_t w_hi = static_cast<std::int32_t>((hi_u + 0x60606060u) ^ 0x80808080u);
            dot_lo = rocm_integer_contract::signedDot4(a0[g], w_lo, dot_lo);
            dot_hi = rocm_integer_contract::signedDot4(a1[g], w_hi, dot_hi);
        }
        NativeEmbeddingIQTables empty_iq{};
        rocm_q8_residual::NativeDecoder decoder(empty_iq);
        return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<8u>(
            dot_lo, dot_hi, act_lds[blk].scale, primary, secondary, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
    }

    /** @brief Decode and accumulate one Q5_K K32 block against AS3 LDS Q8 activations (0-ULP exact). */
    __device__ __forceinline__ float qsaConsumeQ5KBlock(
        const QSAQ8Block48 __attribute__((opencl_local)) *act_lds,
        unsigned blk,
        uint2 ql01, uint2 ql23, std::uint32_t qh,
        std::uint16_t primary, std::uint16_t secondary)
    {
        using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
        const auto *a128 = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local)) *>(act_lds[blk].qs);
        const RawLdsInt4 a0 = a128[0];
        const RawLdsInt4 a1 = a128[1];
        const std::uint32_t raws[4]{ql01.x, ql01.y, ql23.x, ql23.y};
        constexpr std::int32_t ones = 0x01010101;
        std::int32_t dot = 0, sum_a = 0;
#pragma unroll
        for (unsigned g = 0u; g < 4u; ++g)
        {
            const std::uint32_t raw = raws[g];
            const std::uint32_t hb_lo = native_quantised::q5HighBitsToPackedBytes((qh >> (g * 4u)) & 0xFu);
            const std::uint32_t hb_hi = native_quantised::q5HighBitsToPackedBytes((qh >> (g * 4u + 16u)) & 0xFu);
            const std::int32_t w_lo = static_cast<std::int32_t>((raw & 0x0F0F0F0Fu) | hb_lo);
            const std::int32_t w_hi = static_cast<std::int32_t>(((raw >> 4) & 0x0F0F0F0Fu) | hb_hi);
            dot = rocm_integer_contract::signedDot4(a0[g], w_lo, dot);
            dot = rocm_integer_contract::signedDot4(a1[g], w_hi, dot);
            sum_a = rocm_integer_contract::signedDot4(a0[g], ones, sum_a);
            sum_a = rocm_integer_contract::signedDot4(a1[g], ones, sum_a);
        }
        NativeEmbeddingIQTables empty_iq{};
        rocm_q8_residual::NativeDecoder decoder(empty_iq);
        return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<7u>(
            dot, 0, act_lds[blk].scale, primary, secondary, 0u, sum_a, 0, 0, 0u, 0, 0, 0, 0);
    }

    /** @brief Zero-waste flat-task Q5_K projection over contiguous [c_begin, c_end) for UD-IQ1_S Wo. */
    template <unsigned NT = kThreads, bool CompactPath = false, bool TwoWay = true>
    __device__ __forceinline__ void qsaCompleteFlatQ5K(
        const ROCmRetainedQSAProjection &proj,
        unsigned c_begin,
        unsigned c_end,
        const QSAQ8Block48 *activated,
        unsigned width,
        float *lds_buf,
        unsigned lds_floats,
        bool split_q_gate,
        float *dst_q,
        float *dst_gate)
    {
        if (c_begin >= c_end)
            return;
        const unsigned tid = threadIdx.x;
        const unsigned blocks = width >> 5;
        const unsigned kb = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(proj.k_partitions));
        const unsigned n_cols = static_cast<unsigned>(proj.weights.n);
        const std::uint8_t *pay_base = proj.weights.payload;
        const auto meta_planes = native_quantised_scale::metadataPlanes(proj.weights);
        const auto *act_lds = (const QSAQ8Block48 __attribute__((opencl_local)) *)(
            (const unsigned char __attribute__((opencl_local)) *)activated);
        auto *terms_lds = (float __attribute__((opencl_local)) *)(
            (unsigned char __attribute__((opencl_local)) *)lds_buf);

        const unsigned total_c = c_end - c_begin;
        const unsigned per_col_floats = (CompactPath || (kb > 1u && kb <= 16u)) ? blocks : (blocks + kb);
        const unsigned lds_col_cap = (lds_floats >= per_col_floats)
            ? (lds_floats / per_col_floats)
            : max(1u, lds_floats / blocks);
        const unsigned chunks = (total_c + lds_col_cap - 1u) / lds_col_cap;
        const unsigned max_chunk_cols = (total_c + chunks - 1u) / chunks;
#pragma unroll 1
        for (unsigned cb = c_begin; cb < c_end; cb += max_chunk_cols)
        {
            const unsigned cols = min(max_chunk_cols, c_end - cb);
            const unsigned total_tasks = blocks * cols;
            const auto col_div = full_hc_native::PrefixFastDiv32::make(cols);

            const auto load_q5k = [&](unsigned t, uint2 &ql01, uint2 &ql23, std::uint32_t &qh,
                                      std::uint16_t &p, std::uint16_t &s, unsigned &blk_out)
            {
                unsigned blk = 0u, lc = 0u;
                col_div.divmod(t, blk, lc);
                blk_out = blk;
                const unsigned col = cb + lc;
                const std::size_t elem = static_cast<std::size_t>(blk) * n_cols + col;
                const std::uint8_t *src = pay_base + elem * 20u;
                ql01 = qsaGlobalRead<uint2>(src);
                ql23 = qsaGlobalRead<uint2>(src + 8u);
                qh = qsaGlobalRead<std::uint32_t>(src + 16u);
                const auto meta = rocm_native_metadata::blockMetadata<7u>(meta_planes, blk, col, n_cols);
                p = meta.primary;
                s = meta.secondary;
            };
            if (tid < total_tasks)
            {
                if constexpr (TwoWay)
                {
                    uint2 ql01_0{}, ql23_0{}, ql01_1{}, ql23_1{};
                    std::uint32_t qh_0 = 0u, qh_1 = 0u;
                    std::uint16_t p0 = 0u, s0 = 0u, p1 = 0u, s1 = 0u;
                    unsigned blk0 = 0u, blk1 = 0u;
                    load_q5k(tid, ql01_0, ql23_0, qh_0, p0, s0, blk0);
#pragma unroll 1
                    for (unsigned t = tid; t < total_tasks; t += 2u * NT)
                    {
                        const bool has1 = (t + NT < total_tasks);
                        if (has1)
                            load_q5k(t + NT, ql01_1, ql23_1, qh_1, p1, s1, blk1);
                        terms_lds[t] = qsaConsumeQ5KBlock(act_lds, blk0, ql01_0, ql23_0, qh_0, p0, s0);
                        if (t + 2u * NT < total_tasks)
                            load_q5k(t + 2u * NT, ql01_0, ql23_0, qh_0, p0, s0, blk0);
                        if (has1)
                            terms_lds[t + NT] = qsaConsumeQ5KBlock(act_lds, blk1, ql01_1, ql23_1, qh_1, p1, s1);
                    }
                }
                else
                {
#pragma unroll 1
                    for (unsigned t = tid; t < total_tasks; t += NT)
                    {
                        uint2 ql01{}, ql23{};
                        std::uint32_t qh = 0u;
                        std::uint16_t p = 0u, s = 0u;
                        unsigned blk = 0u;
                        load_q5k(t, ql01, ql23, qh, p, s, blk);
                        terms_lds[t] = qsaConsumeQ5KBlock(act_lds, blk, ql01, ql23, qh, p, s);
                    }
                }
            }

            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            qsaFoldAndPublishChunk<NT, CompactPath>(
                terms_lds, blocks, kb, cols, cb, lds_floats, col_div,
                split_q_gate, proj.output, dst_q, dst_gate);
            if (cb + max_chunk_cols < c_end)
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /** @brief Zero-waste flat-task copy-free ping-pong cached Q6_K projection over contiguous [c_begin, c_end). */
    template <unsigned NT = kThreads, bool CompactPath = false, bool TwoWay = true>
    __device__ __forceinline__ void qsaCompleteFlatQ6K(
        const ROCmRetainedQSAProjection &proj,
        unsigned c_begin,
        unsigned c_end,
        const QSAQ8Block48 *activated,
        unsigned width,
        float *lds_buf,
        unsigned lds_floats,
        bool split_q_gate,
        float *dst_q,
        float *dst_gate)
    {
        if (c_begin >= c_end)
            return;
        const unsigned tid = threadIdx.x;
        const unsigned blocks = width >> 5;
        const unsigned kb = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(proj.k_partitions));
        const unsigned n_cols = static_cast<unsigned>(proj.weights.n);
        const std::uint8_t *pay_base = proj.weights.payload;
        const auto meta_planes = native_quantised_scale::metadataPlanes(proj.weights);
        const bool q6_byte_coded = meta_planes.coded() && (meta_planes.code_bit_shift == 0u);
        const bool q6_fast_meta = q6_byte_coded || (!meta_planes.coded() && meta_planes.secondary != nullptr);
        const std::uint16_t *p_base = q6_byte_coded
            ? static_cast<const std::uint16_t *>(meta_planes.secondary)
            : static_cast<const std::uint16_t *>(meta_planes.primary);
        const std::uint16_t *s_base = q6_byte_coded
            ? static_cast<const std::uint16_t *>(meta_planes.primary)
            : static_cast<const std::uint16_t *>(meta_planes.secondary);
        const unsigned p_shift = q6_byte_coded ? 3u : 0u;
        const unsigned p_phase = q6_byte_coded ? static_cast<unsigned>(meta_planes.superblock_phase) : 0u;
        const auto *act_lds = (const QSAQ8Block48 __attribute__((opencl_local)) *)(
            (const unsigned char __attribute__((opencl_local)) *)activated);
        auto *terms_lds = (float __attribute__((opencl_local)) *)(
            (unsigned char __attribute__((opencl_local)) *)lds_buf);

        const unsigned total_c = c_end - c_begin;
        const unsigned per_col_floats = (CompactPath || (kb > 1u && kb <= 16u)) ? blocks : (blocks + kb);
        const unsigned lds_col_cap = (lds_floats >= per_col_floats)
            ? (lds_floats / per_col_floats)
            : max(1u, lds_floats / blocks);
        const unsigned chunks = (total_c + lds_col_cap - 1u) / lds_col_cap;
        const unsigned max_chunk_cols = (total_c + chunks - 1u) / chunks;
#pragma unroll 1
        for (unsigned cb = c_begin; cb < c_end; cb += max_chunk_cols)
        {
            const unsigned cols = min(max_chunk_cols, c_end - cb);
            const unsigned total_tasks = blocks * cols;
            const auto col_div = full_hc_native::PrefixFastDiv32::make(cols);
            const unsigned q_step = NT / cols;
            const unsigned r_step = NT - q_step * cols;

            const auto step_blk_lc = [&](unsigned b, unsigned l, unsigned &bo, unsigned &lo)
            {
                bo = b + q_step;
                lo = l + r_step;
                if (lo >= cols)
                {
                    lo -= cols;
                    ++bo;
                }
            };
            const auto pay_view = full_hc_native::makeSlcBufferView(pay_base);
            const auto p_view = full_hc_native::makeSlcBufferView(p_base);
            const auto s_view = full_hc_native::makeSlcBufferView(s_base);
            const auto load_q6k_fast = [&](unsigned blk, unsigned lc, int4 &ql, uint2 &qh01,
                                           std::uint16_t &p, std::uint16_t &s)
            {
                const unsigned col = cb + lc;
                const std::uint32_t elem = blk * n_cols + col;
                const std::uint32_t pay_off = elem * 24u;
                ql = full_hc_native::slcBufLoadInt4(pay_view, pay_off);
                const std::uint64_t qh64 = full_hc_native::slcBufLoadU64(pay_view, pay_off + 16u);
                qh01 = make_uint2(static_cast<unsigned>(qh64), static_cast<unsigned>(qh64 >> 32));
                const std::uint32_t p_idx = ((blk + p_phase) >> p_shift) * n_cols + col;
                p = full_hc_native::slcBufLoadU16(p_view, p_idx << 1);
                s = full_hc_native::slcBufLoadU16(s_view, elem << 1);
            };
            if (tid < total_tasks)
            {
                if constexpr (TwoWay)
                {
                    if (__builtin_expect(q6_fast_meta, 1))
                    {
                        int4 ql_0{}, ql_1{};
                        uint2 qh01_0{}, qh01_1{};
                        std::uint16_t p0 = 0u, s0 = 0u, p1 = 0u, s1 = 0u;
                        unsigned blk0 = 0u, lc0 = 0u, blk1 = 0u, lc1 = 0u;
                        col_div.divmod(tid, blk0, lc0);
                        load_q6k_fast(blk0, lc0, ql_0, qh01_0, p0, s0);
                        unsigned t = tid;
                        // Branch-free steady-state 2-in-flight loop: 4 cached loads/iter stay in flight (vmcnt(4)).
#pragma unroll 1
                        for (; t + 2u * NT < total_tasks; t += 2u * NT)
                        {
                            step_blk_lc(blk0, lc0, blk1, lc1);
                            load_q6k_fast(blk1, lc1, ql_1, qh01_1, p1, s1);
                            terms_lds[t] = qsaConsumeQ6KBlock(
                                act_lds, blk0,
                                make_uint2(static_cast<unsigned>(ql_0.x), static_cast<unsigned>(ql_0.y)),
                                make_uint2(static_cast<unsigned>(ql_0.z), static_cast<unsigned>(ql_0.w)),
                                qh01_0, p0, s0);
                            step_blk_lc(blk1, lc1, blk0, lc0);
                            load_q6k_fast(blk0, lc0, ql_0, qh01_0, p0, s0);
                            terms_lds[t + NT] = qsaConsumeQ6KBlock(
                                act_lds, blk1,
                                make_uint2(static_cast<unsigned>(ql_1.x), static_cast<unsigned>(ql_1.y)),
                                make_uint2(static_cast<unsigned>(ql_1.z), static_cast<unsigned>(ql_1.w)),
                                qh01_1, p1, s1);
                        }
                        const bool has1 = (t + NT < total_tasks);
                        if (has1)
                        {
                            step_blk_lc(blk0, lc0, blk1, lc1);
                            load_q6k_fast(blk1, lc1, ql_1, qh01_1, p1, s1);
                        }
                        terms_lds[t] = qsaConsumeQ6KBlock(
                            act_lds, blk0,
                            make_uint2(static_cast<unsigned>(ql_0.x), static_cast<unsigned>(ql_0.y)),
                            make_uint2(static_cast<unsigned>(ql_0.z), static_cast<unsigned>(ql_0.w)),
                            qh01_0, p0, s0);
                        if (has1)
                        {
                            terms_lds[t + NT] = qsaConsumeQ6KBlock(
                                act_lds, blk1,
                                make_uint2(static_cast<unsigned>(ql_1.x), static_cast<unsigned>(ql_1.y)),
                                make_uint2(static_cast<unsigned>(ql_1.z), static_cast<unsigned>(ql_1.w)),
                                qh01_1, p1, s1);
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (unsigned t = tid; t < total_tasks; t += NT)
                        {
                            unsigned blk = 0u, lc = 0u;
                            col_div.divmod(t, blk, lc);
                            const unsigned col = cb + lc;
                            const std::size_t elem = static_cast<std::size_t>(blk) * n_cols + col;
                            const std::uint8_t *src = pay_base + elem * 24u;
                            const int4 ql = qsaGlobalRead<int4>(src);
                            const uint2 qh01 = qsaGlobalRead<uint2>(src + 16u);
                            const auto meta = rocm_native_metadata::blockMetadata<8u>(meta_planes, blk, col, n_cols);
                            terms_lds[t] = qsaConsumeQ6KBlock(
                                act_lds, blk,
                                make_uint2(static_cast<unsigned>(ql.x), static_cast<unsigned>(ql.y)),
                                make_uint2(static_cast<unsigned>(ql.z), static_cast<unsigned>(ql.w)),
                                qh01, meta.primary, meta.secondary);
                        }
                    }
                }
                else
                {
#pragma unroll 1
                    for (unsigned t = tid; t < total_tasks; t += NT)
                    {
                        unsigned blk = 0u, lc = 0u;
                        col_div.divmod(t, blk, lc);
                        const unsigned col = cb + lc;
                        const std::size_t elem = static_cast<std::size_t>(blk) * n_cols + col;
                        const std::uint8_t *src = pay_base + elem * 24u;
                        const int4 ql = qsaGlobalRead<int4>(src);
                        const uint2 qh01 = qsaGlobalRead<uint2>(src + 16u);
                        std::uint16_t p = 0u, s = 0u;
                        if (__builtin_expect(q6_fast_meta, 1))
                        {
                            const std::size_t p_idx = static_cast<std::size_t>((blk + p_phase) >> p_shift) * n_cols + col;
                            p = qsaGlobalRead<std::uint16_t>(p_base + p_idx);
                            s = qsaGlobalRead<std::uint16_t>(s_base + elem);
                        }
                        else
                        {
                            const auto meta = rocm_native_metadata::blockMetadata<8u>(meta_planes, blk, col, n_cols);
                            p = meta.primary;
                            s = meta.secondary;
                        }
                        terms_lds[t] = qsaConsumeQ6KBlock(
                            act_lds, blk,
                            make_uint2(static_cast<unsigned>(ql.x), static_cast<unsigned>(ql.y)),
                            make_uint2(static_cast<unsigned>(ql.z), static_cast<unsigned>(ql.w)),
                            qh01, p, s);
                    }
                }
            }

            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            qsaFoldAndPublishChunk<NT, CompactPath>(
                terms_lds, blocks, kb, cols, cb, lds_floats, col_div,
                split_q_gate, proj.output, dst_q, dst_gate);
            if (cb + max_chunk_cols < c_end)
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /** @brief Per-codebook flat-task loop for QSA general all-19-codebook entry (0 VGPR spills). */
    template <std::uint8_t CB, unsigned NT = kThreads>
    __device__ __forceinline__ void qsaGeneralFlatLoop(
        const QsaGeneralLds &gen_lds,
        const QSAQ8Block48 __attribute__((opencl_local)) *act_lds,
        float __attribute__((opencl_local)) *terms_lds,
        unsigned cb_col,
        unsigned cols,
        unsigned total_tasks,
        unsigned n_cols)
    {
        const auto col_div = full_hc_native::PrefixFastDiv32::make(cols);
        const unsigned tid = threadIdx.x;
        if constexpr (CB == 8u)
        {
            const std::uint8_t *pay_base = full_hc_native::prefixWaveUniform(gen_lds.payload);
            const auto meta_planes = rocm_native_metadata::planesFromLayout(
                full_hc_native::prefixWaveUniform(gen_lds.scales),
                full_hc_native::prefixWaveUniform(gen_lds.mins),
                nullptr,
                static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gen_lds.metadata_layout)));
#pragma unroll 1
            for (unsigned t = tid; t < total_tasks; t += NT)
            {
                unsigned blk = 0u, lc = 0u;
                col_div.divmod(t, blk, lc);
                const unsigned col = cb_col + lc;
                const std::size_t elem = static_cast<std::size_t>(blk) * n_cols + col;
                const std::uint8_t *src = pay_base + elem * 24u;
                const uint2 ql01 = qsaGlobalRead<uint2>(src);
                const uint2 ql23 = qsaGlobalRead<uint2>(src + 8u);
                const uint2 qh01 = qsaGlobalRead<uint2>(src + 16u);
                const auto meta = rocm_native_metadata::blockMetadata<8u>(meta_planes, blk, col, n_cols);
                terms_lds[t] = qsaConsumeQ6KBlock(act_lds, blk, ql01, ql23, qh01, meta.primary, meta.secondary);
            }
            return;
        }
#pragma unroll 1
        for (unsigned t = tid; t < total_tasks; t += NT)
        {
            unsigned blk = 0u, lc = 0u;
            col_div.divmod(t, blk, lc);
            terms_lds[t] = qsaGeneralBlockContribution<CB>(gen_lds, blk, cb_col + lc, n_cols, act_lds + blk);
        }
    }

    /** @brief All-19-codebook 1-wave flat-task QSA projection over contiguous [c_begin, c_end). */
    template <unsigned NT = kThreads, bool CompactPath = false>
    __device__ __forceinline__ void qsaCompleteGeneralFlat(
        const QsaGeneralLds &gen_lds,
        unsigned c_begin,
        unsigned c_end,
        const QSAQ8Block48 *activated,
        unsigned width,
        float *lds_buf,
        unsigned lds_floats,
        float *dst_q,
        float *dst_gate)
    {
        if (c_begin >= c_end)
            return;
        const unsigned blocks = __builtin_amdgcn_readfirstlane(width >> 5);
        const unsigned kb = __builtin_amdgcn_readfirstlane(gen_lds.k_partitions);
        const unsigned n_cols = __builtin_amdgcn_readfirstlane(gen_lds.n);
        const std::uint8_t cb_id = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gen_lds.cb));
        const bool split_q = __builtin_amdgcn_readfirstlane(gen_lds.split_q_gate) != 0u;
        float *proj_out = full_hc_native::prefixWaveUniform(gen_lds.output);
        const auto *act_lds = (const QSAQ8Block48 __attribute__((opencl_local)) *)(
            (const unsigned char __attribute__((opencl_local)) *)activated);
        auto *terms_lds = (float __attribute__((opencl_local)) *)(
            (unsigned char __attribute__((opencl_local)) *)lds_buf);

        const unsigned total_c = c_end - c_begin;
        const unsigned per_col_floats = (CompactPath || (kb > 1u && kb <= 16u)) ? blocks : (blocks + kb);
        const unsigned lds_col_cap = (lds_floats >= per_col_floats)
            ? (lds_floats / per_col_floats)
            : max(1u, lds_floats / blocks);
        const unsigned chunks = (total_c + lds_col_cap - 1u) / lds_col_cap;
        const unsigned max_chunk_cols = (total_c + chunks - 1u) / chunks;
#pragma unroll 1
        for (unsigned cb = c_begin; cb < c_end; cb += max_chunk_cols)
        {
            const unsigned cols = min(max_chunk_cols, c_end - cb);
            const unsigned total_tasks = blocks * cols;
            switch (cb_id)
            {
            case 0u:  qsaGeneralFlatLoop<0u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 4u:  qsaGeneralFlatLoop<4u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 5u:  qsaGeneralFlatLoop<5u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 6u:  qsaGeneralFlatLoop<6u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 7u:  qsaGeneralFlatLoop<7u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 8u:  qsaGeneralFlatLoop<8u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 9u:  qsaGeneralFlatLoop<9u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 10u: qsaGeneralFlatLoop<10u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 11u: qsaGeneralFlatLoop<11u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 12u: qsaGeneralFlatLoop<12u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 13u: qsaGeneralFlatLoop<13u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 14u: qsaGeneralFlatLoop<14u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 15u: qsaGeneralFlatLoop<15u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 16u: qsaGeneralFlatLoop<16u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 17u: qsaGeneralFlatLoop<17u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case 19u: qsaGeneralFlatLoop<19u, NT>(gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols); break;
            case kNativeQuantisedIQ4XSSourceScaleCodebook:
                qsaGeneralFlatLoop<kNativeQuantisedIQ4XSSourceScaleCodebook, NT>(
                    gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols);
                break;
            case kNativeQuantisedMXFP4Codebook:
                qsaGeneralFlatLoop<kNativeQuantisedMXFP4Codebook, NT>(
                    gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols);
                break;
            case kNativeQuantisedQ2_0Codebook:
                qsaGeneralFlatLoop<kNativeQuantisedQ2_0Codebook, NT>(
                    gen_lds, act_lds, terms_lds, cb, cols, total_tasks, n_cols);
                break;
            default: __builtin_trap();
            }

            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            const auto col_div = full_hc_native::PrefixFastDiv32::make(cols);
            qsaFoldAndPublishChunk<NT, CompactPath>(
                terms_lds, blocks, kb, cols, cb, lds_floats, col_div,
                split_q, proj_out, dst_q, dst_gate);
            if (cb + max_chunk_cols < c_end)
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /**
     * @brief Branch-free 2-step ping-pong wave64 BF16 projection body with pre-fetched b0/b1.
     *
     * Separating the peeled steady-state loop (`step = 0, 2, 4, 6`) from the final two steps
     * (`step = 8, 9`) eliminates CFG merges inside the loop so `SIInsertWaitcnts` maintains
     * `s_waitcnt vmcnt(1)` throughout (zero `vmcnt(0)` stalls!). Optionally prefetches the next
     * row's `b0, b1` before consuming steps 8..9 + wave reduction.
     */
    template <bool MixedInLds = true>
    __device__ __forceinline__ void qsaCompleteROCmBF16Wave64Prefetched(
        const float *mixed,
        const full_hc_native::SlcBufferView &w_view,
        std::uint32_t lane_off,
        std::uint64_t b0,
        std::uint64_t b1,
        unsigned row,
        float *output,
        bool has_next_row = false,
        const full_hc_native::SlcBufferView *next_w_view = nullptr,
        std::uint64_t *next_b0 = nullptr,
        std::uint64_t *next_b1 = nullptr)
    {
        const unsigned lane = threadIdx.x & 63u;
        float partial[4]{};
        constexpr unsigned kSteps = kHidden / 256u; // 10 (even)
        static_assert((kSteps & 1u) == 0u && kSteps >= 4u);
        using RawLdsFloat4 = float __attribute__((ext_vector_type(4)));
        const auto *mixed_lds4 = (const RawLdsFloat4 __attribute__((opencl_local)) *)(
            (const unsigned char __attribute__((opencl_local)) *)mixed);
        const auto read_mixed4 = [&](unsigned step) -> float4
        {
            if constexpr (MixedInLds)
            {
                const RawLdsFloat4 v = mixed_lds4[step * 64u + lane];
                return make_float4(v[0], v[1], v[2], v[3]);
            }
            else
            {
                return qsaGlobalRead<float4>(mixed + step * 256u + (lane << 2));
            }
        };
        const auto accum_bf16_4 = [&](unsigned step, std::uint64_t b)
        {
            const float4 m4 = read_mixed4(step);
            const std::uint32_t lo = static_cast<std::uint32_t>(b);
            const std::uint32_t hi = static_cast<std::uint32_t>(b >> 32);
            partial[0] += m4.x * __uint_as_float((lo & 0xFFFFu) << 16);
            partial[1] += m4.y * __uint_as_float(lo & 0xFFFF0000u);
            partial[2] += m4.z * __uint_as_float((hi & 0xFFFFu) << 16);
            partial[3] += m4.w * __uint_as_float(hi & 0xFFFF0000u);
        };
#pragma unroll 1
        for (unsigned step = 0u; step + 2u < kSteps; step += 2u)
        {
            accum_bf16_4(step, b0);
            b0 = full_hc_native::slcBufLoadU64(w_view, ((step + 2u) << 9) + lane_off);
            accum_bf16_4(step + 1u, b1);
            b1 = full_hc_native::slcBufLoadU64(w_view, ((step + 3u) << 9) + lane_off);
        }
        accum_bf16_4(kSteps - 2u, b0);
        if (has_next_row)
            *next_b0 = full_hc_native::slcBufLoadU64(*next_w_view, lane_off);
        accum_bf16_4(kSteps - 1u, b1);
        if (has_next_row)
            *next_b1 = full_hc_native::slcBufLoadU64(*next_w_view, 512u + lane_off);

        // Exact 256-lane binary reduction tree matching reduceFloating256 (0-ULP bit-identical on lane 0).
#pragma unroll
        for (unsigned c = 0u; c < 4u; ++c)
        {
            float v = partial[c];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
            v += __shfl_down(v, 32, 64);
            v += __shfl_down(v, 16, 64);
            v += qsaDppMove<0x108>(v);
            v += qsaDppMove<0x104>(v);
            v += qsaDppMove<0x102>(v);
            v += qsaDppMove<0x101>(v);
#else
            for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                v += __shfl_down(v, stride, 64);
#endif
            partial[c] = v;
        }
        if (lane == 0u)
            output[row] = (partial[0] + partial[2]) + (partial[1] + partial[3]);
    }

    /**
     * @brief Exact stride-256 wave64 floating projection row with vectorized 4-contiguous
     *        `slcBufLoad` 2-step ping-pong and 128-bit AS3 LDS `mixed` reads.
     *
     * Lane `l in [0..63]` accumulates `partial[c] = sum_{step=0..9} a[step*256 + 4*l + c] * w[...]`
     * for `c in [0..3]`, then runs the exact 256-lane binary reduction tree (`stride 128, 64, 32,
     * 16, 8, 4` across lanes followed by `(p0+p2)+(p1+p3)` on lane 0) — 0-ULP bit-identical to
     * `reduceFloating256` with 4x fewer VMEM and LDS instructions!
     */
    template <bool MixedInLds = false, bool BF16Only = false>
    __device__ __forceinline__ void qsaCompleteROCmFloatingWave64(
        const float *mixed,
        const void *weights,
        ROCmRetainedQSAIndexerFormat format,
        unsigned row,
        float *output)
    {
        const unsigned lane = threadIdx.x & 63u;
        float partial[4]{};
        const std::size_t row_base = static_cast<std::size_t>(row) * kHidden;
        constexpr unsigned kSteps = kHidden / 256u; // 10 (even)
        static_assert((kSteps & 1u) == 0u);
        if constexpr (BF16Only)
        {
            (void)format;
            const auto *w = static_cast<const std::uint16_t *>(weights) + row_base;
            const auto w_view = full_hc_native::makeSlcBufferView(w);
            const std::uint32_t lane_off = lane << 3;
            const std::uint64_t b0 = full_hc_native::slcBufLoadU64(w_view, lane_off);
            const std::uint64_t b1 = full_hc_native::slcBufLoadU64(w_view, 512u + lane_off);
            qsaCompleteROCmBF16Wave64Prefetched<MixedInLds>(mixed, w_view, lane_off, b0, b1, row, output);
            return;
        }
        const auto *mixed_lds = (const float __attribute__((opencl_local)) *)(
            (const unsigned char __attribute__((opencl_local)) *)mixed);
        const auto read_mixed = [&](unsigned idx) -> float
        {
            if constexpr (MixedInLds)
                return mixed_lds[idx];
            else
                return qsaGlobalRead<float>(mixed + idx);
        };
        if (format == ROCmRetainedQSAIndexerFormat::BF16)
        {
            const auto *w = static_cast<const std::uint16_t *>(weights) + row_base;
            std::uint16_t b0[4], b1[4];
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g)
                b0[g] = qsaNtWeightRead<std::uint16_t>(w + g * 64u + lane);
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g)
                b1[g] = qsaNtWeightRead<std::uint16_t>(w + 256u + g * 64u + lane);
#pragma unroll 1
            for (unsigned step = 0u; step < kSteps; step += 2u)
            {
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g)
                {
                    const unsigned idx = step * 256u + g * 64u + lane;
                    partial[g] += read_mixed(idx) * __uint_as_float(static_cast<std::uint32_t>(b0[g]) << 16);
                }
                if (step + 2u < kSteps)
                {
#pragma unroll
                    for (unsigned g = 0u; g < 4u; ++g)
                        b0[g] = qsaNtWeightRead<std::uint16_t>(w + (step + 2u) * 256u + g * 64u + lane);
                }
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g)
                {
                    const unsigned idx = (step + 1u) * 256u + g * 64u + lane;
                    partial[g] += read_mixed(idx) * __uint_as_float(static_cast<std::uint32_t>(b1[g]) << 16);
                }
                if (step + 3u < kSteps)
                {
#pragma unroll
                    for (unsigned g = 0u; g < 4u; ++g)
                        b1[g] = qsaNtWeightRead<std::uint16_t>(w + (step + 3u) * 256u + g * 64u + lane);
                }
            }
        }
        else if (format == ROCmRetainedQSAIndexerFormat::FP16)
        {
            const auto *w = static_cast<const std::uint16_t *>(weights) + row_base;
            std::uint16_t b0[4], b1[4];
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g)
                b0[g] = qsaNtWeightRead<std::uint16_t>(w + g * 64u + lane);
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g)
                b1[g] = qsaNtWeightRead<std::uint16_t>(w + 256u + g * 64u + lane);
#pragma unroll 1
            for (unsigned step = 0u; step < kSteps; step += 2u)
            {
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g)
                {
                    const unsigned idx = step * 256u + g * 64u + lane;
                    unsigned u = b0[g];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(u));
#endif
                    partial[g] += read_mixed(idx) * __half2float(__ushort_as_half(static_cast<unsigned short>(u)));
                }
                if (step + 2u < kSteps)
                {
#pragma unroll
                    for (unsigned g = 0u; g < 4u; ++g)
                        b0[g] = qsaNtWeightRead<std::uint16_t>(w + (step + 2u) * 256u + g * 64u + lane);
                }
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g)
                {
                    const unsigned idx = (step + 1u) * 256u + g * 64u + lane;
                    unsigned u = b1[g];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(u));
#endif
                    partial[g] += read_mixed(idx) * __half2float(__ushort_as_half(static_cast<unsigned short>(u)));
                }
                if (step + 3u < kSteps)
                {
#pragma unroll
                    for (unsigned g = 0u; g < 4u; ++g)
                        b1[g] = qsaNtWeightRead<std::uint16_t>(w + (step + 3u) * 256u + g * 64u + lane);
                }
            }
        }
        else
        {
            const auto *w = static_cast<const float *>(weights) + row_base;
            float b0[4], b1[4];
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g)
                b0[g] = qsaNtWeightRead<float>(w + g * 64u + lane);
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g)
                b1[g] = qsaNtWeightRead<float>(w + 256u + g * 64u + lane);
#pragma unroll 1
            for (unsigned step = 0u; step < kSteps; step += 2u)
            {
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g)
                    partial[g] += read_mixed(step * 256u + g * 64u + lane) * b0[g];
                if (step + 2u < kSteps)
                {
#pragma unroll
                    for (unsigned g = 0u; g < 4u; ++g)
                        b0[g] = qsaNtWeightRead<float>(w + (step + 2u) * 256u + g * 64u + lane);
                }
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g)
                    partial[g] += read_mixed((step + 1u) * 256u + g * 64u + lane) * b1[g];
                if (step + 3u < kSteps)
                {
#pragma unroll
                    for (unsigned g = 0u; g < 4u; ++g)
                        b1[g] = qsaNtWeightRead<float>(w + (step + 3u) * 256u + g * 64u + lane);
                }
            }
        }
        // Exact 128/64 + 6-step wave64 reduction matching reduceFloating256 (0-ULP bit-identical on lane 0).
        float value = (partial[0] + partial[2]) + (partial[1] + partial[3]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
        value += __shfl_down(value, 32, 64);
        value += __shfl_down(value, 16, 64);
        value += qsaDppMove<0x108>(value);
        value += qsaDppMove<0x104>(value);
        value += qsaDppMove<0x102>(value);
        value += qsaDppMove<0x101>(value);
#else
        for (unsigned stride = 32u; stride > 0u; stride >>= 1)
            value += __shfl_down(value, stride, 64);
#endif
        if (lane == 0u)
            output[row] = value;
    }

    /** @brief Exact single-wave64 256-dim RMSNorm + optional 64-dim split-half RoPE (zero LDS). */
    __device__ __forceinline__ float4 qsaROCmWave64NormAndRoPE(
        float4 v,
        const float *gamma,
        float eps,
        bool do_rope,
        int pos,
        unsigned rotary_dim,
        float neg_log_theta,
        unsigned lane)
    {
        if (gamma)
        {
            float sum_sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            sum_sq += __shfl_xor(sum_sq, 32);
            sum_sq += __shfl_xor(sum_sq, 16);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
            sum_sq += qsaDppMove<0x108>(sum_sq);
            sum_sq += qsaDppMove<0x104>(sum_sq);
            sum_sq += qsaDppMove<0x102>(sum_sq);
            sum_sq += qsaDppMove<0x101>(sum_sq);
            sum_sq = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, sum_sq), 0));
#else
            sum_sq += __shfl_xor(sum_sq, 8);
            sum_sq += __shfl_xor(sum_sq, 4);
            sum_sq += __shfl_xor(sum_sq, 2);
            sum_sq += __shfl_xor(sum_sq, 1);
#endif
            const float inv_rms = rsqrtf(sum_sq * (1.0f / 256.0f) + eps);
            const float4 g = reinterpret_cast<const float4 *>(gamma)[lane];
            v.x = v.x * inv_rms * g.x;
            v.y = v.y * inv_rms * g.y;
            v.z = v.z * inv_rms * g.z;
            v.w = v.w * inv_rms * g.w;
        }
        if (do_rope)
        {
            const unsigned half_rotary = rotary_dim >> 1;
            const unsigned half_lanes = half_rotary >> 2; // 8 lanes for rotary_dim=64
            const unsigned partner_lane = (lane < half_lanes)
                ? (lane + half_lanes)
                : ((lane < 2u * half_lanes) ? (lane - half_lanes) : lane);
            const float px = __shfl(v.x, static_cast<int>(partner_lane), 64);
            const float py = __shfl(v.y, static_cast<int>(partner_lane), 64);
            const float pz = __shfl(v.z, static_cast<int>(partner_lane), 64);
            const float pw = __shfl(v.w, static_cast<int>(partner_lane), 64);
            if (lane < 2u * half_lanes)
            {
                const bool is_low = lane < half_lanes;
                const unsigned pair_base = (is_low ? lane : (lane - half_lanes)) * 4u;
                float vals[4]{v.x, v.y, v.z, v.w};
                const float pvals[4]{px, py, pz, pw};
                float out[4];
#pragma unroll
                for (unsigned c = 0u; c < 4u; ++c)
                {
                    const unsigned pair = pair_base + c;
                    const float exponent = (2.0f * static_cast<float>(pair)) / static_cast<float>(rotary_dim);
                    const float angle = static_cast<float>(pos) * expf(neg_log_theta * exponent);
                    const float cv = __cosf(angle);
                    const float sv = __sinf(angle);
                    out[c] = is_low ? (vals[c] * cv - pvals[c] * sv) : (pvals[c] * sv + vals[c] * cv);
                }
                v = make_float4(out[0], out[1], out[2], out[3]);
            }
        }
        return v;
    }

    __device__ __forceinline__ void qsaROCmRequire(bool cond)
    {
        if (!cond)
            __builtin_trap();
    }

    __device__ __forceinline__ llaminar2::qwen4exp::QwenSparseReplay qsaROCmLoadReplay(
        const llaminar2::qwen4exp::QwenSparseReplay *state, int rows, int tokens)
    {
        const auto r = *state;
        qsaROCmRequire(r.prefix_tokens >= 0 && r.live_rows >= 0 && r.live_rows <= rows &&
                       static_cast<long long>(r.prefix_tokens) + r.live_rows <= tokens &&
                       r.position_origin >= 0 &&
                       static_cast<long long>(r.position_origin) + r.prefix_tokens + r.live_rows <= 0x7fffffff);
        return r;
    }

    /** @brief Exact 4-CTA-per-head quarter fold (64 elems = 2 Q8 blocks/CTA, 32 CUs parallel, 0-ULP exact). */
    template <int StorageParts>
    __device__ __forceinline__ float2 qsaFoldAttentionQuarterIn1024(
        const llaminar2::qwen4exp::QwenSparseAttention &p,
        const llaminar2::qwen4exp::QwenSparseAttentionPartial *parts,
        int fold_parts,
        ROCmQSAPostShared &shared,
        float *w_lds,
        int row,
        int head,
        unsigned quarter,
        unsigned tid)
    {
        constexpr bool PerOutputDenominator = (StorageParts == 33);
        const int fp = __builtin_amdgcn_readfirstlane(fold_parts);
        const unsigned elem_base = quarter << 6; // 0, 64, 128, 192
        using RawLdsFloat2 = float __attribute__((ext_vector_type(2)));
        auto *w_lds2 = (RawLdsFloat2 __attribute__((opencl_local)) *)(
            (unsigned char __attribute__((opencl_local)) *)w_lds);
        const auto *w_lds_ro = (const float __attribute__((opencl_local)) *)(
            (const unsigned char __attribute__((opencl_local)) *)w_lds);

        // Decouple Wave 0 (maximum/denominator/expf) from Waves 1..15 (1..2 coalesced float2 loads/thread
        // for 64 elements x fp <= 33 partitions = 8.4 KB LDS) so Wave 0 never stalls behind weighted loads!
        if (tid < 64u)
        {
            if constexpr (StorageParts == 33)
            {
                const bool in_fp_w0 = (tid < static_cast<unsigned>(fp));
                float2 md0 = make_float2(-INFINITY, 0.0f);
                if (in_fp_w0)
                    md0 = qsaGlobalRead<float2>(&parts[tid].maximum);
                const float my_max = md0.x;
                const float my_den = md0.y;
                if (in_fp_w0)
                {
                    shared.fold.cached_denominator[tid] = my_den;
                    if (quarter == 0u && p.observations)
                    {
                        shared.fold.cached_keys[tid] = parts[tid].key_elements;
                        shared.fold.cached_values[tid] = parts[tid].value_elements;
                    }
                }
                float maximum = my_max;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x108, 0xf, 0xf, false)));
                maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x104, 0xf, 0xf, false)));
                maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x102, 0xf, 0xf, false)));
                maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x101, 0xf, 0xf, false)));
                const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 0));
                const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 16));
                const float r2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 32));
                const float r3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 48));
                maximum = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
#else
#pragma unroll
                for (int offset = 32; offset > 0; offset >>= 1)
                    maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 64));
#endif
                if (in_fp_w0)
                    shared.fold.scales[tid] = (my_den == 0.0f) ? 0.0f : expf(my_max - maximum);
            }
            else if (tid == 0u)
            {
                float maximum = -INFINITY;
#pragma unroll 1
                for (int part = 0; part < fp; ++part)
                    maximum = fmaxf(maximum, parts[part].maximum);
                float sum = 0.0f;
#pragma unroll 1
                for (int part = 0; part < fp; ++part)
                {
                    const float pd = parts[part].denominator;
                    const float pm = parts[part].maximum;
                    shared.fold.cached_denominator[part] = pd;
                    shared.fold.scales[part] = (pd == 0.0f) ? 0.0f : expf(pm - maximum);
                    sum = fmaf(pd, shared.fold.scales[part], sum);
                }
                qsaROCmRequire(isfinite(sum) && sum > 0.0f);
                shared.fold.denominator = sum;
                if (quarter == 0u && p.observations)
                {
                    llaminar2::qwen4exp::QwenSparseAttentionObservation obs{};
#pragma unroll 1
                    for (int part = 0; part < fp; ++part)
                    {
                        obs.key_elements += parts[part].key_elements;
                        obs.value_elements += parts[part].value_elements;
                    }
                    obs.selected_tokens = p.selected_count[row];
                    p.observations[row * p.query_heads + head] = obs;
                }
            }
        }
        else
        {
            const unsigned slot = tid - 64u; // 0..959 -> 30 partitions x 32 float2s
            const unsigned part0 = slot >> 5;
            const unsigned d2 = slot & 31u;
            const bool has0 = (static_cast<int>(part0) < fp);
            const bool has1 = (StorageParts > 30) && (part0 < 3u) && (static_cast<int>(part0 + 30u) < fp);
            float2 w0{}, w1{};
            if (has0) w0 = qsaGlobalRead<float2>(&parts[part0].weighted[elem_base + d2 * 2u]);
            if (has1) w1 = qsaGlobalRead<float2>(&parts[part0 + 30u].weighted[elem_base + d2 * 2u]);
            if (has0) w_lds2[part0 * 32u + d2] = RawLdsFloat2{w0.x, w0.y};
            if (has1) w_lds2[(part0 + 30u) * 32u + d2] = RawLdsFloat2{w1.x, w1.y};
        }
        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();

        if (tid >= 64u)
            return make_float2(0.0f, 1.0f);

        float result = 0.0f;
        float localDenominator = 0.0f;
        int part = 0;
#pragma unroll 1
        for (; part + 4 <= fp; part += 4)
        {
            const float pd0 = shared.fold.cached_denominator[part + 0];
            const float pd1 = shared.fold.cached_denominator[part + 1];
            const float pd2 = shared.fold.cached_denominator[part + 2];
            const float pd3 = shared.fold.cached_denominator[part + 3];
            const float ps0 = shared.fold.scales[part + 0];
            const float ps1 = shared.fold.scales[part + 1];
            const float ps2 = shared.fold.scales[part + 2];
            const float ps3 = shared.fold.scales[part + 3];
            float v0 = w_lds_ro[static_cast<unsigned>(part + 0) * 64u + tid];
            float v1 = w_lds_ro[static_cast<unsigned>(part + 1) * 64u + tid];
            float v2 = w_lds_ro[static_cast<unsigned>(part + 2) * 64u + tid];
            float v3 = w_lds_ro[static_cast<unsigned>(part + 3) * 64u + tid];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
            v0 = (pd0 == 0.0f) ? 0.0f : v0;
            v1 = (pd1 == 0.0f) ? 0.0f : v1;
            v2 = (pd2 == 0.0f) ? 0.0f : v2;
            v3 = (pd3 == 0.0f) ? 0.0f : v3;
            result = fmaf(v0, ps0, result);
            result = fmaf(v1, ps1, result);
            result = fmaf(v2, ps2, result);
            result = fmaf(v3, ps3, result);
            if constexpr (PerOutputDenominator)
            {
                localDenominator = fmaf(pd0, ps0, localDenominator);
                localDenominator = fmaf(pd1, ps1, localDenominator);
                localDenominator = fmaf(pd2, ps2, localDenominator);
                localDenominator = fmaf(pd3, ps3, localDenominator);
            }
        }
#pragma unroll 1
        for (; part < fp; ++part)
        {
            const float pd = shared.fold.cached_denominator[part];
            const float raw_w = w_lds_ro[static_cast<unsigned>(part) * 64u + tid];
            const float weighted = (pd == 0.0f) ? 0.0f : raw_w;
            const float ps = shared.fold.scales[part];
            result = fmaf(weighted, ps, result);
            if constexpr (PerOutputDenominator)
                localDenominator = fmaf(pd, ps, localDenominator);
        }
        if (fp < StorageParts)
            result = fmaf(0.0f, 0.0f, result);
        if (fp + 1 < StorageParts)
            result = fmaf(0.0f, 0.0f, result);
        if constexpr (PerOutputDenominator)
        {
            qsaROCmRequire(isfinite(localDenominator) && localDenominator > 0.0f);
            if (quarter == 0u && tid == 0u && p.observations)
            {
                llaminar2::qwen4exp::QwenSparseAttentionObservation obs{};
#pragma unroll 1
                for (int part = 0; part < fp; ++part)
                {
                    obs.key_elements += shared.fold.cached_keys[part];
                    obs.value_elements += shared.fold.cached_values[part];
                }
                obs.selected_tokens = p.selected_count[row];
                p.observations[row * p.query_heads + head] = obs;
            }
            return make_float2(result, localDenominator);
        }
        return make_float2(result, shared.fold.denominator);
    }

    /** @brief Exact ROCm foldAttentionPrefix executed inside a 1024-thread CTA (1-flight 16-wave LDS stage, 0 spills). */
    template <int StorageParts>
    __device__ __forceinline__ float2 qsaFoldAttentionPrefixIn1024(
        const llaminar2::qwen4exp::QwenSparseAttention &p,
        const llaminar2::qwen4exp::QwenSparseAttentionPartial *parts,
        int fold_parts,
        ROCmQSAPostShared &shared,
        float *w_lds,
        int row,
        int head,
        unsigned tid)
    {
        constexpr bool PerOutputDenominator = (StorageParts == 33);
        const int fp = __builtin_amdgcn_readfirstlane(fold_parts);
        using RawLdsFloat2 = float __attribute__((ext_vector_type(2)));
        auto *w_lds2 = (RawLdsFloat2 __attribute__((opencl_local)) *)(
            (unsigned char __attribute__((opencl_local)) *)w_lds);
        const auto *w_lds_ro = (const float __attribute__((opencl_local)) *)(
            (const unsigned char __attribute__((opencl_local)) *)w_lds);

        // Stage ALL fp <= 33 weighted[256] vectors into dynamic LDS in ONE parallel 16-wave flight
        // (8 groups of 128 threads x 8-byte aligned float2 = 512B/wave coalesced global_load_dwordx2),
        // completely overlapped with Wave 0's maximum/denominator/expf computation before the single barrier!
        const unsigned grp = tid >> 7;   // 0..7
        const unsigned d2 = tid & 127u;  // 0..127 (each covers weighted[2*d2 .. 2*d2+1])
        float2 w0{}, w1{}, w2{}, w3{}, w4{};
        const bool has0 = (static_cast<int>(grp) < fp);
        const bool has1 = (static_cast<int>(grp + 8u) < fp);
        const bool has2 = (StorageParts > 16) && (static_cast<int>(grp + 16u) < fp);
        const bool has3 = (StorageParts > 24) && (static_cast<int>(grp + 24u) < fp);
        const bool has4 = (StorageParts > 32) && (grp == 0u) && (32 < fp);

        float2 md0 = make_float2(-INFINITY, 0.0f);
        const bool in_fp_w0 = (tid < static_cast<unsigned>(fp));
        if constexpr (StorageParts == 33)
        {
            if (tid < 64u && in_fp_w0)
                md0 = qsaGlobalRead<float2>(&parts[tid].maximum);
        }

        if (has0) w0 = qsaGlobalRead<float2>(&parts[grp].weighted[d2 * 2u]);
        if (has1) w1 = qsaGlobalRead<float2>(&parts[grp + 8u].weighted[d2 * 2u]);
        if (has2) w2 = qsaGlobalRead<float2>(&parts[grp + 16u].weighted[d2 * 2u]);
        if (has3) w3 = qsaGlobalRead<float2>(&parts[grp + 24u].weighted[d2 * 2u]);
        if (has4) w4 = qsaGlobalRead<float2>(&parts[32].weighted[d2 * 2u]);

        if constexpr (StorageParts == 33)
        {
            if (tid < 64u)
            {
                const float my_max = md0.x;
                const float my_den = md0.y;
                if (in_fp_w0)
                {
                    shared.fold.cached_denominator[tid] = my_den;
                    if (p.observations)
                    {
                        shared.fold.cached_keys[tid] = parts[tid].key_elements;
                        shared.fold.cached_values[tid] = parts[tid].value_elements;
                    }
                }
                float maximum = my_max;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x108, 0xf, 0xf, false)));
                maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x104, 0xf, 0xf, false)));
                maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x102, 0xf, 0xf, false)));
                maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x101, 0xf, 0xf, false)));
                const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 0));
                const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 16));
                const float r2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 32));
                const float r3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 48));
                maximum = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
#else
#pragma unroll
                for (int offset = 32; offset > 0; offset >>= 1)
                    maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 64));
#endif
                if (in_fp_w0)
                    shared.fold.scales[tid] = (my_den == 0.0f) ? 0.0f : expf(my_max - maximum);
            }
        }
        else
        {
            if (tid == 0u)
            {
                float maximum = -INFINITY;
#pragma unroll 1
                for (int part = 0; part < fp; ++part)
                    maximum = fmaxf(maximum, parts[part].maximum);
                float sum = 0.0f;
#pragma unroll 1
                for (int part = 0; part < fp; ++part)
                {
                    const float pd = parts[part].denominator;
                    const float pm = parts[part].maximum;
                    shared.fold.cached_denominator[part] = pd;
                    shared.fold.scales[part] = (pd == 0.0f) ? 0.0f : expf(pm - maximum);
                    sum = fmaf(pd, shared.fold.scales[part], sum);
                }
                qsaROCmRequire(isfinite(sum) && sum > 0.0f);
                shared.fold.denominator = sum;
                if (p.observations)
                {
                    llaminar2::qwen4exp::QwenSparseAttentionObservation obs{};
#pragma unroll 1
                    for (int part = 0; part < fp; ++part)
                    {
                        obs.key_elements += parts[part].key_elements;
                        obs.value_elements += parts[part].value_elements;
                    }
                    obs.selected_tokens = p.selected_count[row];
                    p.observations[row * p.query_heads + head] = obs;
                }
            }
        }
        if (has0) w_lds2[grp * 128u + d2] = RawLdsFloat2{w0.x, w0.y};
        if (has1) w_lds2[(grp + 8u) * 128u + d2] = RawLdsFloat2{w1.x, w1.y};
        if (has2) w_lds2[(grp + 16u) * 128u + d2] = RawLdsFloat2{w2.x, w2.y};
        if (has3) w_lds2[(grp + 24u) * 128u + d2] = RawLdsFloat2{w3.x, w3.y};
        if (has4) w_lds2[32u * 128u + d2] = RawLdsFloat2{w4.x, w4.y};
        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();

        if (tid >= 256u)
            return make_float2(0.0f, 1.0f);

        // Pure 1-cycle bank-conflict-free LDS ascending fold (0 global loads after barrier, 0-ULP exact!).
        float result = 0.0f;
        float localDenominator = 0.0f;
        int part = 0;
#pragma unroll 1
        for (; part + 4 <= fp; part += 4)
        {
            const float pd0 = shared.fold.cached_denominator[part + 0];
            const float pd1 = shared.fold.cached_denominator[part + 1];
            const float pd2 = shared.fold.cached_denominator[part + 2];
            const float pd3 = shared.fold.cached_denominator[part + 3];
            const float ps0 = shared.fold.scales[part + 0];
            const float ps1 = shared.fold.scales[part + 1];
            const float ps2 = shared.fold.scales[part + 2];
            const float ps3 = shared.fold.scales[part + 3];
            float v0 = w_lds_ro[static_cast<unsigned>(part + 0) * 256u + tid];
            float v1 = w_lds_ro[static_cast<unsigned>(part + 1) * 256u + tid];
            float v2 = w_lds_ro[static_cast<unsigned>(part + 2) * 256u + tid];
            float v3 = w_lds_ro[static_cast<unsigned>(part + 3) * 256u + tid];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
            v0 = (pd0 == 0.0f) ? 0.0f : v0;
            v1 = (pd1 == 0.0f) ? 0.0f : v1;
            v2 = (pd2 == 0.0f) ? 0.0f : v2;
            v3 = (pd3 == 0.0f) ? 0.0f : v3;
            result = fmaf(v0, ps0, result);
            result = fmaf(v1, ps1, result);
            result = fmaf(v2, ps2, result);
            result = fmaf(v3, ps3, result);
            if constexpr (PerOutputDenominator)
            {
                localDenominator = fmaf(pd0, ps0, localDenominator);
                localDenominator = fmaf(pd1, ps1, localDenominator);
                localDenominator = fmaf(pd2, ps2, localDenominator);
                localDenominator = fmaf(pd3, ps3, localDenominator);
            }
        }
#pragma unroll 1
        for (; part < fp; ++part)
        {
            const float pd = shared.fold.cached_denominator[part];
            const float raw_w = w_lds_ro[static_cast<unsigned>(part) * 256u + tid];
            const float weighted = (pd == 0.0f) ? 0.0f : raw_w;
            const float ps = shared.fold.scales[part];
            result = fmaf(weighted, ps, result);
            if constexpr (PerOutputDenominator)
                localDenominator = fmaf(pd, ps, localDenominator);
        }
        if (fp < StorageParts)
            result = fmaf(0.0f, 0.0f, result);
        if (fp + 1 < StorageParts)
            result = fmaf(0.0f, 0.0f, result);
        if constexpr (PerOutputDenominator)
        {
            qsaROCmRequire(isfinite(localDenominator) && localDenominator > 0.0f);
            if (tid == 0u && p.observations)
            {
                llaminar2::qwen4exp::QwenSparseAttentionObservation obs{};
#pragma unroll 1
                for (int part = 0; part < fp; ++part)
                {
                    obs.key_elements += shared.fold.cached_keys[part];
                    obs.value_elements += shared.fold.cached_values[part];
                }
                obs.selected_tokens = p.selected_count[row];
                p.observations[row * p.query_heads + head] = obs;
            }
            return make_float2(result, localDenominator);
        }
        return make_float2(result, shared.fold.denominator);
    }

    /** @brief Exact round-toward-+Inf FP16 encoder for non-negative finite floats (bit-exact with QwenSparseGPU.cuh). */
    __device__ __forceinline__ std::uint16_t qsaROCmEncodeFP16RoundUp(float x) noexcept
    {
        if (!isfinite(x))
            return 0x7c00u;
        if (x <= 0.0f)
            return 0u;
        if (x > 65504.0f)
            return 0x7c00u;
        std::uint16_t h = __half_as_ushort(__float2half_rn(x));
        if (h < 0x7c00u && __half2float(__ushort_as_half(h)) < x)
            ++h;
        return h;
    }

    /**
     * @brief Exact 0-ULP ProvenNoRanking pool block preparation (bit-exact with preparePools).
     *
     * When `p.rotary_dim == 64` (100% of Qwen4Exp production), collapses all 128 elements onto
     * Wave 0 (`tid < 64`, 2 elements/lane: `tid` and `tid + 64`), eliminating ALL 8 CTA-wide
     * `workgroupJoin` barriers and all LDS traffic while preserving the exact binary reduction
     * order (`x[tid] + x[tid+64]`, then `shfl 32, 16` + DPP `8, 4, 2, 1`).
     */
    __device__ __forceinline__ void qsaROCmPreparePoolBlockIn1024(
        const llaminar2::qwen4exp::QwenSparseIndexer &p,
        const llaminar2::qwen4exp::QwenSparseReplay &r,
        float *shared_128)
    {
        namespace qsa_detail = llaminar2::qwen4exp::detail;
        const unsigned tid = threadIdx.x;
        qsaROCmRequire(!p.transaction_prior);
        const int block = r.prefix_tokens / 4;
        if (block >= (r.prefix_tokens + r.live_rows) / 4)
            return;
        const int position = r.position_origin + block * 4;
        qsaROCmRequire(position >= 0 &&
                       (p.rotary_source != llaminar2::qwen4exp::QwenSparseRotarySource::TablePlanes ||
                        position < p.position_capacity) &&
                       block < p.block_capacity);

        if (__builtin_expect(p.rotary_dim == 64, 1))
        {
            // Zero-barrier single-Wave64 exact path: waves 1..15 exit immediately!
            if (tid >= 64u)
                return;
            const int part_base = (r.prefix_tokens / 4) * 4;
            auto load_elem = [&](int member, unsigned idx) -> float
            {
                const int token = block * 4 + member;
                return token < r.prefix_tokens
                    ? p.partial_keys[static_cast<std::size_t>(token - part_base) * 128u + idx]
                    : p.raw_keys[static_cast<std::size_t>(token - r.prefix_tokens) * 128u + idx];
            };
            auto wave64_sum_exact = [](float acc) -> float
            {
                acc += __shfl_down(acc, 32, 64);
                acc += __shfl_down(acc, 16, 64);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                acc += qsaDppMove<0x108>(acc);
                acc += qsaDppMove<0x104>(acc);
                acc += qsaDppMove<0x102>(acc);
                acc += qsaDppMove<0x101>(acc);
                return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, acc), 0));
#else
                acc += __shfl_down(acc, 8, 64);
                acc += __shfl_down(acc, 4, 64);
                acc += __shfl_down(acc, 2, 64);
                acc += __shfl_down(acc, 1, 64);
                return __shfl(acc, 0, 64);
#endif
            };
            auto pool_avg = [&](unsigned idx) -> float
            {
                const float r0 = load_elem(0, idx);
                const float r1 = load_elem(1, idx);
                const float r2 = load_elem(2, idx);
                const float r3 = load_elem(3, idx);
                float pooled = qsa_detail::roundRepresentation(r0, p.representation);
                pooled = pooled + qsa_detail::roundRepresentation(r1, p.representation);
                pooled = pooled + qsa_detail::roundRepresentation(r2, p.representation);
                pooled = pooled + qsa_detail::roundRepresentation(r3, p.representation);
                return qsa_detail::roundRepresentation(
                    qsa_detail::roundRepresentation(pooled * 0.25f, p.representation), p.representation);
            };
            const float v0 = pool_avg(tid);
            const float v1 = pool_avg(tid + 64u);
            const float kn0 = p.key_norm[tid];
            const float kn1 = p.key_norm[tid + 64u];
            const float sum_sq = wave64_sum_exact(v0 * v0 + v1 * v1);
            const float inverse = 1.0f / sqrtf(sum_sq / 128.0f + p.norm_epsilon);
            const float norm0 = qsa_detail::roundRepresentation((v0 * inverse) * kn0, p.representation);
            const float norm1 = qsa_detail::roundRepresentation((v1 * inverse) * kn1, p.representation);

            const float shfl_p = __shfl_xor(norm0, 32, 64);
            const int pair = static_cast<int>(tid & 31u);
            float nativeCosine, nativeSine;
            qsa_detail::rotaryFactors(
                p.rotary_source, p.cosine, p.sine, position, pair,
                64, p.rope_theta, nativeCosine, nativeSine,
                reinterpret_cast<const float *>(&p.inverse_frequencies));
            const float cosine = qsa_detail::roundRepresentation(nativeCosine, p.representation);
            const float sine = qsa_detail::roundRepresentation(nativeSine, p.representation);
            const float partner = (tid < 32u) ? -shfl_p : shfl_p;
            const float first = qsa_detail::roundRepresentation(norm0 * cosine, p.representation);
            const float second = qsa_detail::roundRepresentation(partner * sine, p.representation);
            const float res0 = qsa_detail::roundRepresentation(first + second, p.representation);
            const float res1 = norm1;
            qsaROCmRequire(isfinite(res0) && isfinite(res1));
            const std::size_t out_base = static_cast<std::size_t>(block) * 128u;
            p.pooled_keys[out_base + tid] = res0;
            p.pooled_keys[out_base + tid + 64u] = res1;

            if (p.pooled_keys_q8 != nullptr)
            {
                float max_abs = fmaxf(fabsf(res0), fabsf(res1));
                max_abs = fmaxf(max_abs, __shfl_down(max_abs, 32, 64));
                max_abs = fmaxf(max_abs, __shfl_down(max_abs, 16, 64));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                max_abs = fmaxf(max_abs, qsaDppMove<0x108>(max_abs));
                max_abs = fmaxf(max_abs, qsaDppMove<0x104>(max_abs));
                max_abs = fmaxf(max_abs, qsaDppMove<0x102>(max_abs));
                max_abs = fmaxf(max_abs, qsaDppMove<0x101>(max_abs));
                max_abs = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, max_abs), 0));
#else
                max_abs = fmaxf(max_abs, __shfl_down(max_abs, 8, 64));
                max_abs = fmaxf(max_abs, __shfl_down(max_abs, 4, 64));
                max_abs = fmaxf(max_abs, __shfl_down(max_abs, 2, 64));
                max_abs = fmaxf(max_abs, __shfl_down(max_abs, 1, 64));
                max_abs = __shfl(max_abs, 0, 64);
#endif
                const float scale = max_abs * (1.0f / 127.0f);
                const bool bad = !isfinite(max_abs) || !isfinite(scale) ||
                                 (max_abs != 0.0f && (scale < 1.0e-34f || scale > 1.0e34f));
                auto *rec = p.pooled_keys_q8 + block;
                if (bad || max_abs == 0.0f)
                {
                    rec->codes[tid] = 0;
                    rec->codes[tid + 64u] = 0;
                    if (tid == 0u)
                    {
                        rec->scale = 0.0f;
                        const std::uint16_t sentinel = bad ? 0x7c00u : 0u;
                        rec->residual_l2_hi = sentinel;
                        rec->proxy_l2_hi = sentinel;
                    }
                }
                else
                {
                    const float inv = 1.0f / scale;
                    auto quant_one = [&](float pv, unsigned idx, float &e2_out, float &q2_out)
                    {
                        const float scaled = fminf(127.0f, fmaxf(-127.0f, pv * inv));
                        const int qi = static_cast<int>(rintf(scaled));
                        rec->codes[idx] = static_cast<std::int8_t>(qi);
                        const float qval = static_cast<float>(qi) * scale;
                        const float err = fmaf(-static_cast<float>(qi), scale, pv);
                        float e2 = err * err;
                        if (err != 0.0f && !(e2 > 0.0f))
                            e2 = 1.0e-30f;
                        float q2 = qval * qval;
                        if (qval != 0.0f && !(q2 > 0.0f))
                            q2 = 1.0e-30f;
                        e2_out = e2;
                        q2_out = q2;
                    };
                    float e2_0 = 0.0f, q2_0 = 0.0f, e2_1 = 0.0f, q2_1 = 0.0f;
                    quant_one(res0, tid, e2_0, q2_0);
                    quant_one(res1, tid + 64u, e2_1, q2_1);
                    const float sum_e2 = wave64_sum_exact(e2_0 + e2_1);
                    const float sum_q2 = wave64_sum_exact(q2_0 + q2_1);
                    if (tid == 0u)
                    {
                        rec->scale = scale;
                        rec->residual_l2_hi = qsaROCmEncodeFP16RoundUp(sqrtf(sum_e2) * 1.00001f);
                        rec->proxy_l2_hi = qsaROCmEncodeFP16RoundUp(sqrtf(sum_q2) * 1.00001f);
                    }
                }
            }
            return;
        }
        float value = 0.0f;
        float kn = 0.0f;
        if (tid < 128u)
        {
            const int part_base = (r.prefix_tokens / 4) * 4;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            auto load_m = [&](int member) -> float
            {
                const int token = block * 4 + member;
                return token < r.prefix_tokens
                    ? p.partial_keys[static_cast<std::size_t>(token - part_base) * 128u + tid]
                    : p.raw_keys[static_cast<std::size_t>(token - r.prefix_tokens) * 128u + tid];
            };
            r0 = load_m(0); r1 = load_m(1); r2 = load_m(2); r3 = load_m(3);
            kn = p.key_norm[tid];
            float pooled = qsa_detail::roundRepresentation(r0, p.representation);
            pooled = pooled + qsa_detail::roundRepresentation(r1, p.representation);
            pooled = pooled + qsa_detail::roundRepresentation(r2, p.representation);
            pooled = pooled + qsa_detail::roundRepresentation(r3, p.representation);
            value = qsa_detail::roundRepresentation(
                qsa_detail::roundRepresentation(pooled * 0.25f, p.representation), p.representation);
            shared_128[tid] = value * value;
        }
        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        if (tid < 64u)
        {
            // Exact binary reduction tree matching width=64..1 with GFX906 1-cycle DPP (0-ULP bit-identical).
            float acc = shared_128[tid] + shared_128[tid + 64u];
            acc += __shfl_down(acc, 32, 64);
            acc += __shfl_down(acc, 16, 64);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
            acc += qsaDppMove<0x108>(acc);
            acc += qsaDppMove<0x104>(acc);
            acc += qsaDppMove<0x102>(acc);
            acc += qsaDppMove<0x101>(acc);
#else
            acc += __shfl_down(acc, 8, 64);
            acc += __shfl_down(acc, 4, 64);
            acc += __shfl_down(acc, 2, 64);
            acc += __shfl_down(acc, 1, 64);
#endif
            if (tid == 0u)
                shared_128[128] = acc;
        }
        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        float normalized = 0.0f;
        const bool reg_rope64 = (p.rotary_dim == 64);
        if (tid < 128u)
        {
            const float inverse = 1.0f / sqrtf(shared_128[128] / 128.0f + p.norm_epsilon);
            normalized = qsa_detail::roundRepresentation((value * inverse) * kn, p.representation);
            if (!reg_rope64)
                shared_128[tid] = normalized;
        }
        if (!reg_rope64)
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        float pool_val = 0.0f;
        if (tid < 128u)
        {
            const float shfl_p = (reg_rope64 && tid < 64u) ? __shfl_xor(normalized, 32, 64) : 0.0f;
            float result = normalized;
            if (static_cast<int>(tid) < p.rotary_dim)
            {
                const int half = p.rotary_dim / 2;
                const int pair = static_cast<int>(tid) % half;
                float nativeCosine, nativeSine;
                qsa_detail::rotaryFactors(
                    p.rotary_source, p.cosine, p.sine, position, pair,
                    p.rotary_dim, p.rope_theta, nativeCosine, nativeSine,
                    reinterpret_cast<const float *>(&p.inverse_frequencies));
                const float cosine = qsa_detail::roundRepresentation(nativeCosine, p.representation);
                const float sine = qsa_detail::roundRepresentation(nativeSine, p.representation);
                const float partner = reg_rope64
                    ? ((static_cast<int>(tid) < 32) ? -shfl_p : shfl_p)
                    : (static_cast<int>(tid) < half
                           ? -shared_128[tid + static_cast<unsigned>(half)]
                           : shared_128[tid - static_cast<unsigned>(half)]);
                const float first = qsa_detail::roundRepresentation(normalized * cosine, p.representation);
                const float second = qsa_detail::roundRepresentation(partner * sine, p.representation);
                result = qsa_detail::roundRepresentation(first + second, p.representation);
            }
            qsaROCmRequire(isfinite(result));
            p.pooled_keys[static_cast<std::size_t>(block) * 128u + tid] = result;
            pool_val = result;
        }
        if (p.pooled_keys_q8 != nullptr)
        {
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            if (tid < 128u)
                shared_128[tid] = fabsf(pool_val);
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            if (tid < 64u)
            {
                float acc = fmaxf(shared_128[tid], shared_128[tid + 64u]);
                acc = fmaxf(acc, __shfl_down(acc, 32, 64));
                acc = fmaxf(acc, __shfl_down(acc, 16, 64));
                acc = fmaxf(acc, __shfl_down(acc, 8, 64));
                acc = fmaxf(acc, __shfl_down(acc, 4, 64));
                acc = fmaxf(acc, __shfl_down(acc, 2, 64));
                acc = fmaxf(acc, __shfl_down(acc, 1, 64));
                if (tid == 0u)
                    shared_128[128] = acc;
            }
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            const float max_abs = shared_128[128];
            const float scale = max_abs * (1.0f / 127.0f);
            const bool bad = !isfinite(max_abs) || !isfinite(scale) ||
                             (max_abs != 0.0f && (scale < 1.0e-34f || scale > 1.0e34f));
            auto *rec = p.pooled_keys_q8 + block;
            if (bad || max_abs == 0.0f)
            {
                if (tid < 128u)
                    rec->codes[tid] = 0;
                if (tid == 0u)
                {
                    rec->scale = 0.0f;
                    const std::uint16_t sentinel = bad ? 0x7c00u : 0u;
                    rec->residual_l2_hi = sentinel;
                    rec->proxy_l2_hi = sentinel;
                }
            }
            else
            {
                float q2 = 0.0f;
                if (tid < 128u)
                {
                    const float inv = 1.0f / scale;
                    const float scaled = fminf(127.0f, fmaxf(-127.0f, pool_val * inv));
                    const int qi = static_cast<int>(rintf(scaled));
                    rec->codes[tid] = static_cast<std::int8_t>(qi);
                    const float qval = static_cast<float>(qi) * scale;
                    const float err = fmaf(-static_cast<float>(qi), scale, pool_val);
                    float e2 = err * err;
                    if (err != 0.0f && !(e2 > 0.0f))
                        e2 = 1.0e-30f;
                    q2 = qval * qval;
                    if (qval != 0.0f && !(q2 > 0.0f))
                        q2 = 1.0e-30f;
                    shared_128[tid] = e2;
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                if (tid < 64u)
                {
                    float acc = shared_128[tid] + shared_128[tid + 64u];
                    acc += __shfl_down(acc, 32, 64);
                    acc += __shfl_down(acc, 16, 64);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                    acc += qsaDppMove<0x108>(acc);
                    acc += qsaDppMove<0x104>(acc);
                    acc += qsaDppMove<0x102>(acc);
                    acc += qsaDppMove<0x101>(acc);
#else
                    acc += __shfl_down(acc, 8, 64);
                    acc += __shfl_down(acc, 4, 64);
                    acc += __shfl_down(acc, 2, 64);
                    acc += __shfl_down(acc, 1, 64);
#endif
                    if (tid == 0u)
                        rec->residual_l2_hi = qsaROCmEncodeFP16RoundUp(sqrtf(acc) * 1.00001f);
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                if (tid < 128u)
                    shared_128[tid] = q2;
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                if (tid < 64u)
                {
                    float acc = shared_128[tid] + shared_128[tid + 64u];
                    acc += __shfl_down(acc, 32, 64);
                    acc += __shfl_down(acc, 16, 64);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                    acc += qsaDppMove<0x108>(acc);
                    acc += qsaDppMove<0x104>(acc);
                    acc += qsaDppMove<0x102>(acc);
                    acc += qsaDppMove<0x101>(acc);
#else
                    acc += __shfl_down(acc, 8, 64);
                    acc += __shfl_down(acc, 4, 64);
                    acc += __shfl_down(acc, 2, 64);
                    acc += __shfl_down(acc, 1, 64);
#endif
                    if (tid == 0u)
                    {
                        rec->scale = scale;
                        rec->proxy_l2_hi = qsaROCmEncodeFP16RoundUp(sqrtf(acc) * 1.00001f);
                    }
                }
            }
        }
    }

    /**
     * @brief Zero-LDS wave64 canonical Always-On Hadamard forward transform + Q8_1Block store.
     *
     * Runs inside a single 64-lane wavefront (`lane = tid & 63`, two 32-lane subgroups holding
     * blocks `0..3` and `4..7`). Bit-identical (`0-ULP`) to `quantizeHeadToQ81Host` across
     * `FullHead`, `SplitNoPE64`, and `None`.
     */
    __device__ __forceinline__ void qsaROCmAppendQ81Head256Wave64(
        const float *head_ptr,
        void *kv_dst,
        llaminar2::kv_hadamard::KVHadamardBasis basis,
        int rotary_dim,
        unsigned lane) noexcept
    {
        namespace kh = llaminar2::kv_hadamard;
        namespace fp = llaminar2::device_fp32_contract;
        const int sub_id = static_cast<int>(lane >> 5);
        const int sub_lane = static_cast<int>(lane & 31u);
        const int blk_base = sub_id << 2;
        float v[4];
#pragma unroll
        for (int s = 0; s < 4; ++s)
            v[s] = head_ptr[((blk_base + s) << 5) + sub_lane];

        if (basis == kh::KVHadamardBasis::FullHead)
        {
#pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                const int dim = ((blk_base + s) << 5) + sub_lane;
                v[s] = kh::fwhtWarp32Stages(kh::applyDiagonalSign(v[s], dim), sub_lane);
            }
            {
                const float a0 = v[0], b0 = v[1];
                v[0] = fp::add(a0, b0);
                v[1] = fp::add(a0, -b0);
                const float a1 = v[2], b1 = v[3];
                v[2] = fp::add(a1, b1);
                v[3] = fp::add(a1, -b1);
            }
            {
                const float a0 = v[0], b0 = v[2];
                v[0] = fp::add(a0, b0);
                v[2] = fp::add(a0, -b0);
                const float a1 = v[1], b1 = v[3];
                v[1] = fp::add(a1, b1);
                v[3] = fp::add(a1, -b1);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                const float other = __shfl_xor(v[s], 32, 64);
                const float sum = sub_id ? fp::add(other, -v[s]) : fp::add(v[s], other);
                v[s] = fp::multiply(sum, 0.0625f);
            }
        }
        else if (basis == kh::KVHadamardBasis::SplitNoPE64)
        {
            const int rotary_blocks = rotary_dim >> 5;
#pragma unroll
            for (int s = 0; s < 4; s += 2)
            {
                const int b0 = blk_base + s;
                if (b0 >= rotary_blocks)
                {
                    const float a = kh::fwhtWarp32Stages(
                        kh::applyDiagonalSign(v[s], (b0 << 5) + sub_lane), sub_lane);
                    const float b = kh::fwhtWarp32Stages(
                        kh::applyDiagonalSign(v[s + 1], ((b0 + 1) << 5) + sub_lane), sub_lane);
                    v[s] = fp::multiply(fp::add(a, b), 0.125f);
                    v[s + 1] = fp::multiply(fp::add(a, -b), 0.125f);
                }
            }
        }
        auto *dst_blocks = reinterpret_cast<llaminar2::Q8_1Block *>(kv_dst);
#pragma unroll 1
        for (int s = 0; s < 4; ++s)
            kh::quantizeWarp32ToQ81Block(v[s], dst_blocks + (blk_base + s), sub_lane);
    }

    /** @brief Resident ROCm cooperative QSA Pre-Attention megakernel. */
    template <QSACodebookMode Mode, bool CompactPath = false>
    __global__ __launch_bounds__(kThreads, 1)
    void rocmRetainedQSAPreAttentionKernel(
        ROCmRetainedQSAPreInvocation inv,
        unsigned prefix_bytes,
        NativeEmbeddingIQTables iq_tables)
    {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__GFX9__)
        constexpr bool kIsGeneral = (Mode == QSACodebookMode::GeneralAll19);
        __shared__ ROCmQSAPreShared shared;
        __shared__ QsaGeneralLds gen_lds;
        extern __shared__ __align__(16) unsigned char dynamic_storage[];
        const unsigned tid = threadIdx.x;
        const unsigned bid = blockIdx.x;
        const unsigned num_ctas = gridDim.x;

        if constexpr (kIsGeneral)
        {
            if (tid == 0u)
            {
                gen_lds.iq3s = iq_tables.iq3s;
                gen_lds.iq3xxs = iq_tables.iq3xxs;
                gen_lds.iq2s = iq_tables.iq2s;
                gen_lds.iq2xs = iq_tables.iq2xs;
                gen_lds.iq2xxs = iq_tables.iq2xxs;
                gen_lds.iq1s = iq_tables.iq1s;
            }
        }

        // Publish pre-append replay & row_parameters[0] before HC prefix grid barrier.
        if (bid == 0u && tid == 0u)
        {
            const int prefix = *inv.d_cached_tokens;
            const int cursor = *inv.d_ring_head;
            const int cap = inv.kv_token_capacity;
            const int pos = inv.position_ids_device[0];
            if (cursor < 0 || cursor >= cap || prefix < 0 || prefix >= cap || pos < prefix)
                __builtin_trap();
            const int origin = (cursor >= prefix) ? (cursor - prefix) : (cursor - prefix + cap);
            *inv.replay_out = {prefix, 1, pos - prefix};
            inv.row_params_out[0] = {prefix + 1, cap, pos, 0, origin, cap};
        }

        QSAScalarGridBarrier<FullNativeHCFFNBarrierLayout::prefix_phases> hc_grid{inv.prefix.barrier_state};
        fullNativeHCFFNPrefix<decltype(hc_grid), true, true, CompactPath>(
            inv.prefix, hc_grid, shared.hc, dynamic_storage, prefix_bytes);

        QSAScalarGridBarrier<1> qsa_grid{
            inv.prefix.barrier_state + FullNativeHCFFNBarrierLayout::suffix_word_offset};

        // =====================================================================
        // Phase 1: 1-pass float4 mixed -> LDS Q8 (or FP32 on floating CTAs)
        //          + byte-proportional 1-wave Wq(split)/Wk/Wv + qsa_key/query
        // =====================================================================
        const float *mixed = inv.prefix.hc.mixed;
        float *tile_lds = reinterpret_cast<float *>(dynamic_storage);
        const unsigned lds_floats = prefix_bytes >> 2;

        const int prefix_tokens = inv.replay_out->prefix_tokens;
        const bool run_qsa_query =
            (inv.qsa_query.format != ROCmRetainedQSAIndexerFormat::Absent) &&
            (!inv.qsa_query.ranking_only_guard ||
             prefix_tokens >= llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);

        const unsigned wq_n = static_cast<unsigned>(inv.wq.weights.n);
        const unsigned wk_n = static_cast<unsigned>(inv.wk.weights.n);
        const unsigned wv_n = static_cast<unsigned>(inv.wv.weights.n);
        const unsigned key_q_n = CompactPath
            ? 0u
            : ((inv.qsa_key.format == ROCmRetainedQSAIndexerFormat::NativeQuantised)
                   ? static_cast<unsigned>(inv.qsa_key.n) : 0u);
        const unsigned qry_q_n = CompactPath
            ? 0u
            : ((run_qsa_query && inv.qsa_query.format == ROCmRetainedQSAIndexerFormat::NativeQuantised)
                   ? static_cast<unsigned>(inv.qsa_query.n) : 0u);

        const unsigned key_f_rows = (inv.qsa_key.format == ROCmRetainedQSAIndexerFormat::FP32 ||
                                     inv.qsa_key.format == ROCmRetainedQSAIndexerFormat::FP16 ||
                                     inv.qsa_key.format == ROCmRetainedQSAIndexerFormat::BF16)
            ? static_cast<unsigned>(inv.qsa_key.n) : 0u;
        const unsigned qry_f_rows = (run_qsa_query &&
                                     (inv.qsa_query.format == ROCmRetainedQSAIndexerFormat::FP32 ||
                                      inv.qsa_query.format == ROCmRetainedQSAIndexerFormat::FP16 ||
                                      inv.qsa_query.format == ROCmRetainedQSAIndexerFormat::BF16))
            ? static_cast<unsigned>(inv.qsa_query.n) : 0u;
        const unsigned total_f_rows = key_f_rows + qry_f_rows;
        const unsigned q_total = wq_n + wk_n + wv_n;

        const bool use_split_layout = CompactPath
            ? true
            : (key_q_n == 0u && qry_q_n == 0u && num_ctas >= 4u && wq_n > 0u && wk_n > 0u && wv_n > 0u);

        const auto run_quant_proj = [&](const ROCmRetainedQSAProjection &p, unsigned s0, unsigned s1, bool split_q)
        {
            if constexpr (Mode == QSACodebookMode::AllQ8)
            {
                qsaCompleteFlatQ8<kThreads, CompactPath>(
                    p, s0, s1, shared.activation, kHidden, tile_lds, lds_floats, split_q, inv.Q, inv.fa_gate);
            }
            else if constexpr (Mode == QSACodebookMode::AllQ6K)
            {
                qsaCompleteFlatQ6K<kThreads, CompactPath>(
                    p, s0, s1, shared.activation, kHidden, tile_lds, lds_floats, split_q, inv.Q, inv.fa_gate);
            }
            else
            {
                if (tid == 0u)
                {
                    gen_lds.payload = p.weights.payload;
                    gen_lds.scales = p.weights.scales;
                    gen_lds.mins = p.weights.mins;
                    gen_lds.emins = p.weights.emins;
                    gen_lds.output = p.output;
                    gen_lds.n = static_cast<unsigned>(p.weights.n);
                    gen_lds.k_partitions = static_cast<unsigned>(p.k_partitions);
                    gen_lds.cb = static_cast<unsigned>(p.weights.codebook_id);
                    gen_lds.metadata_layout = static_cast<unsigned>(p.weights.metadata_layout);
                    gen_lds.split_q_gate = split_q ? 1u : 0u;
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                qsaCompleteGeneralFlat<kThreads, CompactPath>(
                    gen_lds, s0, s1, shared.activation, kHidden, tile_lds, lds_floats, inv.Q, inv.fa_gate);
            }
        };

        static_assert((kHidden % 4u) == 0u && (kHidden / 4u) <= kThreads, "1-pass float4 mixed quant requires H/4 <= NT");
        if (use_split_layout)
        {
            // Match Q6_K effective throughput weight to Q8_0 (17) and snap f_ctas DOWN to the minimum
            // CTA count preserving its pass count (e.g. 14 CTAs = 3 passes, 46 CTAs for Wq/Wk/Wv)
            // instead of bumping f_ctas up to 20 (which idled 20 CUs for 14.3 us/L on AllQ6K).
            constexpr unsigned kQBytesPer16 = 17u;
            const unsigned key_w = (!CompactPath && inv.qsa_key.format == ROCmRetainedQSAIndexerFormat::FP32) ? 64u : 32u;
            const unsigned qry_w = (!CompactPath && inv.qsa_query.format == ROCmRetainedQSAIndexerFormat::FP32) ? 64u : 32u;
            const unsigned q_weight = q_total * kQBytesPer16;
            const unsigned f_weight = key_f_rows * key_w + qry_f_rows * qry_w;
            const unsigned total_weight = q_weight + f_weight;
            unsigned f_ctas = (total_f_rows > 0u && num_ctas >= 4u)
                ? min(num_ctas - 3u, max(1u, (num_ctas * f_weight + (total_weight >> 1)) / total_weight))
                : 0u;
            if (f_ctas > 1u && total_f_rows > 0u)
            {
                const unsigned cur_passes = (total_f_rows + 16u * f_ctas - 1u) / (16u * f_ctas);
                const unsigned min_f_for_passes = (total_f_rows + 16u * cur_passes - 1u) / (16u * cur_passes);
                if (min_f_for_passes >= 1u && min_f_for_passes < f_ctas)
                    f_ctas = min_f_for_passes;
            }
            const unsigned q_ctas = num_ctas - f_ctas;
            const bool is_floating_cta = (f_ctas > 0u && bid >= q_ctas);
            const bool stage_mixed = CompactPath ? true : (lds_floats >= kHidden);

            if constexpr ((Mode == QSACodebookMode::AllQ8 || Mode == QSACodebookMode::AllQ6K) && CompactPath)
            {
                // Pre-barrier cold HBM2 weight overlap on BOTH q_ctas (Wq/Wk/Wv Pass 0[+1]) and
                // f_ctas (BF16 row 0 steps 0+1): issue L2-hot mixed read FIRST (VMEM slot 0),
                // then launch cold HBM2 weight loads (slots 1..4), then quantize/stage mixed
                // (vmcnt waits ONLY for slot 0!) + workgroupJoin completely overlapped with HBM2!
                float4 mv4{};
                const bool has_mixed = (tid < (kHidden >> 2));
                if (has_mixed)
                    mv4 = qsaGlobalRead<float4>(mixed + 4u * tid);

                if (!is_floating_cta)
                {
                    unsigned wq_ctas = max(1u, min(q_ctas - 2u, (q_ctas * wq_n + (q_total >> 1)) / q_total));
                    const unsigned kv_ctas = q_ctas - wq_ctas;
                    unsigned wk_ctas = max(1u, min(kv_ctas - 1u, (kv_ctas * wk_n + ((wk_n + wv_n) >> 1)) / (wk_n + wv_n)));
                    unsigned wv_ctas = kv_ctas - wk_ctas;
                    if ((kv_ctas & 1u) != 0u && wk_n == wv_n && wq_ctas > 1u &&
                        wq_n * wv_ctas < wv_n * (wq_ctas - 1u))
                    {
                        --wq_ctas;
                        ++wv_ctas;
                    }
                    ROCmRetainedQSAProjection proj = inv.wq;
                    unsigned sb = bid, sc = wq_ctas, sn = wq_n;
                    bool split_q = true;
                    if (bid >= wq_ctas + wk_ctas)
                    {
                        proj = inv.wv;
                        sb = bid - wq_ctas - wk_ctas;
                        sc = wv_ctas;
                        sn = wv_n;
                        split_q = false;
                    }
                    else if (bid >= wq_ctas)
                    {
                        proj = inv.wk;
                        sb = bid - wq_ctas;
                        sc = wk_ctas;
                        sn = wk_n;
                        split_q = false;
                    }
                    const auto sc_div = full_hc_native::PrefixFastDiv32::make(sc);
                    unsigned s0 = 0u, s1 = 0u, rem = 0u;
                    sc_div.divmod(sb * sn, s0, rem);
                    sc_div.divmod((sb + 1u) * sn, s1, rem);

                    if constexpr (Mode == QSACodebookMode::AllQ8)
                    {
                        constexpr unsigned kHalfNT = kThreads >> 1;
                        const unsigned pair_id = tid >> 1;
                        const unsigned half_part = tid & 1u;
                        const unsigned blocks = kHidden >> 5;
                        const unsigned total_c = (s1 > s0) ? (s1 - s0) : 0u;
                        const unsigned lds_col_cap = max(1u, lds_floats / blocks);
                        const unsigned chunks = (total_c > 0u) ? ((total_c + lds_col_cap - 1u) / lds_col_cap) : 0u;
                        const unsigned max_chunk_cols = (chunks > 0u) ? ((total_c + chunks - 1u) / chunks) : 0u;
                        const unsigned cols0 = min(max_chunk_cols, total_c);
                        const unsigned tasks0 = blocks * cols0;
                        const unsigned n_cols = static_cast<unsigned>(proj.weights.n);
                        const auto pay_view = full_hc_native::makeSlcBufferView(proj.weights.payload);
                        const auto sc_view = full_hc_native::makeSlcBufferView(proj.weights.scales);
                        const auto col_div0 = full_hc_native::PrefixFastDiv32::make(max(1u, cols0));
                        const unsigned q_step0 = (cols0 > 0u) ? (kHalfNT / cols0) : 0u;
                        const unsigned r_step0 = (cols0 > 0u) ? (kHalfNT - q_step0 * cols0) : 0u;

                        int4 w0{}, w1{};
                        unsigned short sc0 = 0u, sc1 = 0u;
                        unsigned blk0 = 0u, lc0 = 0u, blk1 = 0u, lc1 = 0u;
                        const bool has_t0 = (pair_id < tasks0);
                        const bool has_t1 = (pair_id + kHalfNT < tasks0);
                        if (has_t0)
                        {
                            col_div0.divmod(pair_id, blk0, lc0);
                            const std::uint32_t e0 = blk0 * n_cols + (s0 + lc0);
                            w0 = full_hc_native::slcBufLoadInt4(pay_view, (e0 << 5) | (half_part << 4));
                            sc0 = full_hc_native::slcBufLoadU16(sc_view, e0 << 1);
                            if (has_t1)
                            {
                                blk1 = blk0 + q_step0;
                                lc1 = lc0 + r_step0;
                                if (lc1 >= cols0)
                                {
                                    lc1 -= cols0;
                                    ++blk1;
                                }
                                const std::uint32_t e1 = blk1 * n_cols + (s0 + lc1);
                                w1 = full_hc_native::slcBufLoadInt4(pay_view, (e1 << 5) | (half_part << 4));
                                sc1 = full_hc_native::slcBufLoadU16(sc_view, e1 << 1);
                            }
                        }
                        if (has_mixed)
                            qsaPublishSingleQ8FourLds(mv4, tid, shared.activation);
                        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();

                        if (total_c > 0u)
                        {
                            using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
                            const auto *act_lds = (const QSAQ8Block48 __attribute__((opencl_local)) *)(
                                (const unsigned char __attribute__((opencl_local)) *)shared.activation);
                            auto *terms_lds = (float __attribute__((opencl_local)) *)(
                                (unsigned char __attribute__((opencl_local)) *)tile_lds);
                            const unsigned kb = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(proj.k_partitions));
                            const auto consume_task = [&](unsigned t, unsigned blk, int4 wv, unsigned short sv)
                            {
                                const RawLdsInt4 aq = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local)) *>(
                                    act_lds[blk].qs)[half_part];
                                int d = 0;
                                d = rocm_integer_contract::signedDot4(aq[0], wv.x, d);
                                d = rocm_integer_contract::signedDot4(aq[1], wv.y, d);
                                d = rocm_integer_contract::signedDot4(aq[2], wv.z, d);
                                d = rocm_integer_contract::signedDot4(aq[3], wv.w, d);
                                const int full = full_hc_native::prefixPairSumXor1(d);
                                if (half_part == 0u)
                                {
                                    unsigned sv_u = sv;
#if defined(__HIP_DEVICE_COMPILE__)
                                    asm volatile("" : "+v"(sv_u));
#endif
                                    const float ws = __half2float(__ushort_as_half(static_cast<unsigned short>(sv_u)));
                                    terms_lds[t] =
                                        device_native_quantised_contract::singleScaleBlock(full, ws, act_lds[blk].scale);
                                }
                            };
                            const auto load_at0 = [&](unsigned blk, unsigned lc, int4 &wv, unsigned short &sv)
                            {
                                const std::uint32_t e = blk * n_cols + (s0 + lc);
                                wv = full_hc_native::slcBufLoadInt4(pay_view, (e << 5) | (half_part << 4));
                                sv = full_hc_native::slcBufLoadU16(sc_view, e << 1);
                            };
                            const auto step0 = [&](unsigned b, unsigned l, unsigned &bo, unsigned &lo)
                            {
                                bo = b + q_step0;
                                lo = l + r_step0;
                                if (lo >= cols0)
                                {
                                    lo -= cols0;
                                    ++bo;
                                }
                            };
                            if (has_t0)
                            {
                                if (!has_t1)
                                {
                                    consume_task(pair_id, blk0, w0, sc0);
                                }
                                else
                                {
                                    unsigned t = pair_id;
#pragma unroll 1
                                    for (; t + 3u * kHalfNT < tasks0; t += 2u * kHalfNT)
                                    {
                                        unsigned blk2 = 0u, lc2 = 0u;
                                        step0(blk1, lc1, blk2, lc2);
                                        consume_task(t, blk0, w0, sc0);
                                        load_at0(blk2, lc2, w0, sc0);
                                        blk0 = blk2;
                                        lc0 = lc2;
                                        unsigned blk3 = 0u, lc3 = 0u;
                                        step0(blk0, lc0, blk3, lc3);
                                        consume_task(t + kHalfNT, blk1, w1, sc1);
                                        load_at0(blk3, lc3, w1, sc1);
                                        blk1 = blk3;
                                        lc1 = lc3;
                                    }
                                    const bool has_t2 = (t + 2u * kHalfNT < tasks0);
                                    unsigned blk2 = 0u, lc2 = 0u;
                                    if (has_t2)
                                        step0(blk1, lc1, blk2, lc2);
                                    consume_task(t, blk0, w0, sc0);
                                    if (has_t2)
                                        load_at0(blk2, lc2, w0, sc0);
                                    consume_task(t + kHalfNT, blk1, w1, sc1);
                                    if (has_t2)
                                        consume_task(t + 2u * kHalfNT, blk2, w0, sc0);
                                }
                            }
                            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                            qsaFoldAndPublishChunk<kThreads, true>(
                                terms_lds, blocks, kb, cols0, s0, lds_floats, col_div0,
                                split_q, proj.output, inv.Q, inv.fa_gate);
                            if (s0 + max_chunk_cols < s1)
                            {
                                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                                qsaCompleteFlatQ8<kThreads, true>(
                                    proj, s0 + max_chunk_cols, s1, shared.activation, kHidden,
                                    tile_lds, lds_floats, split_q, inv.Q, inv.fa_gate);
                            }
                        }
                    }
                    else
                    {
                        if (has_mixed)
                            qsaPublishSingleQ8FourLds(mv4, tid, shared.activation);
                        llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                        qsaCompleteFlatQ6K<kThreads, true>(
                            proj, s0, s1, shared.activation, kHidden,
                            tile_lds, lds_floats, split_q, inv.Q, inv.fa_gate);
                    }
                }
                else
                {
                    const unsigned f_bid = bid - q_ctas;
                    const unsigned global_wave = f_bid * 16u + (tid >> 6);
                    const unsigned wave_stride = f_ctas * 16u;
                    const std::uint32_t lane_off = (tid & 63u) << 3;
                    auto make_row_view = [&](unsigned r) -> full_hc_native::SlcBufferView
                    {
                        const bool is_key = r < key_f_rows;
                        const void *fw = is_key ? inv.qsa_key.floating_weights : inv.qsa_query.floating_weights;
                        const unsigned row_idx = is_key ? r : (r - key_f_rows);
                        const auto *w = static_cast<const std::uint16_t *>(fw) + static_cast<std::size_t>(row_idx) * kHidden;
                        return full_hc_native::makeSlcBufferView(w);
                    };
                    std::uint64_t b0 = 0ull, b1 = 0ull;
                    full_hc_native::SlcBufferView cur_view{};
                    if (global_wave < total_f_rows)
                    {
                        cur_view = make_row_view(global_wave);
                        b0 = full_hc_native::slcBufLoadU64(cur_view, lane_off);
                        b1 = full_hc_native::slcBufLoadU64(cur_view, 512u + lane_off);
                    }
                    if (has_mixed)
                        reinterpret_cast<float4 *>(tile_lds)[tid] = mv4;
                    llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
#pragma unroll 1
                    for (unsigned r = global_wave; r < total_f_rows; r += wave_stride)
                    {
                        const bool is_key = r < key_f_rows;
                        const unsigned row_idx = is_key ? r : (r - key_f_rows);
                        float *fout = is_key ? inv.qsa_key.floating_output : inv.qsa_query.floating_output;
                        const unsigned nr = r + wave_stride;
                        const bool has_next = (nr < total_f_rows);
                        full_hc_native::SlcBufferView next_view{};
                        if (has_next)
                            next_view = make_row_view(nr);
                        std::uint64_t nb0 = 0ull, nb1 = 0ull;
                        qsaCompleteROCmBF16Wave64Prefetched<true>(
                            tile_lds, cur_view, lane_off, b0, b1, row_idx, fout,
                            has_next, &next_view, &nb0, &nb1);
                        cur_view = next_view;
                        b0 = nb0;
                        b1 = nb1;
                    }
                }
            }
            else
            {
            // Single coalesced float4 read of mixed: floating CTAs stage FP32 into tile_lds
            // while quantised CTAs publish Q8 directly into shared.activation (zero duplicate loads!).
            if (tid < (kHidden >> 2))
            {
                const float4 mv4 = qsaGlobalRead<float4>(mixed + 4u * tid);
                if (is_floating_cta)
                {
                    if (stage_mixed)
                        reinterpret_cast<float4 *>(tile_lds)[tid] = mv4;
                }
                else
                {
                    qsaPublishSingleQ8FourLds(mv4, tid, shared.activation);
                }
            }
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();

            if (!is_floating_cta)
            {
                unsigned wq_ctas = max(1u, min(q_ctas - 2u, (q_ctas * wq_n + (q_total >> 1)) / q_total));
                const unsigned kv_ctas = q_ctas - wq_ctas;
                unsigned wk_ctas = max(1u, min(kv_ctas - 1u, (kv_ctas * wk_n + ((wk_n + wv_n) >> 1)) / (wk_n + wv_n)));
                unsigned wv_ctas = kv_ctas - wk_ctas;
                // Zero-division minimax balance for odd kv_ctas: e.g. 57 CTAs -> (45,6,6) max 92 vs (46,6,5) max 103!
                if ((kv_ctas & 1u) != 0u && wk_n == wv_n && wq_ctas > 1u &&
                    wq_n * wv_ctas < wv_n * (wq_ctas - 1u))
                {
                    --wq_ctas;
                    ++wv_ctas;
                }
                ROCmRetainedQSAProjection proj = inv.wq;
                unsigned sb = bid, sc = wq_ctas, sn = wq_n;
                bool split_q = true;
                if (bid >= wq_ctas + wk_ctas)
                {
                    proj = inv.wv;
                    sb = bid - wq_ctas - wk_ctas;
                    sc = wv_ctas;
                    sn = wv_n;
                    split_q = false;
                }
                else if (bid >= wq_ctas)
                {
                    proj = inv.wk;
                    sb = bid - wq_ctas;
                    sc = wk_ctas;
                    sn = wk_n;
                    split_q = false;
                }
                const auto sc_div = full_hc_native::PrefixFastDiv32::make(sc);
                unsigned s0 = 0u, s1 = 0u, rem = 0u;
                sc_div.divmod(sb * sn, s0, rem);
                sc_div.divmod((sb + 1u) * sn, s1, rem);
                // Single unified call site keeps .text L1I-compact (<32 KB) with zero kernarg alloca!
                run_quant_proj(proj, s0, s1, split_q);
            }
            else
            {
                const unsigned f_bid = bid - q_ctas;
                const unsigned global_wave = f_bid * 16u + (tid >> 6);
                const unsigned wave_stride = f_ctas * 16u;
#pragma unroll 1
                for (unsigned r = global_wave; r < total_f_rows; r += wave_stride)
                {
                    const bool is_key = r < key_f_rows;
                    const void *fw = is_key ? inv.qsa_key.floating_weights : inv.qsa_query.floating_weights;
                    const auto fmt = is_key ? inv.qsa_key.format : inv.qsa_query.format;
                    const unsigned row_idx = is_key ? r : (r - key_f_rows);
                    float *fout = is_key ? inv.qsa_key.floating_output : inv.qsa_query.floating_output;
                    if constexpr (CompactPath)
                    {
                        qsaCompleteROCmFloatingWave64<true, true>(tile_lds, fw, fmt, row_idx, fout);
                    }
                    else
                    {
                        if (stage_mixed)
                            qsaCompleteROCmFloatingWave64<true, false>(tile_lds, fw, fmt, row_idx, fout);
                        else
                            qsaCompleteROCmFloatingWave64<false, false>(mixed, fw, fmt, row_idx, fout);
                    }
                }
            }
            }
        }
        else if constexpr (!CompactPath)
        {
            if (tid < (kHidden >> 2))
            {
                const float4 mv4 = qsaGlobalRead<float4>(mixed + 4u * tid);
                qsaPublishSingleQ8FourLds(mv4, tid, shared.activation);
            }
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            const unsigned total_cols = q_total + key_q_n + qry_q_n;
            const unsigned c_begin = static_cast<unsigned>((std::uint64_t(bid) * total_cols) / num_ctas);
            const unsigned c_end = static_cast<unsigned>((std::uint64_t(bid + 1u) * total_cols) / num_ctas);
            const unsigned lens[5]{wq_n, wk_n, wv_n, key_q_n, qry_q_n};
            unsigned off = 0u;
#pragma unroll 1
            for (unsigned idx = 0u; idx < 5u; ++idx)
            {
                const unsigned len = lens[idx];
                if (len > 0u && c_end > off && c_begin < off + len)
                {
                    const unsigned s0 = (c_begin > off) ? (c_begin - off) : 0u;
                    const unsigned s1 = (c_end < off + len) ? (c_end - off) : len;
                    ROCmRetainedQSAProjection p = inv.wq;
                    if (idx == 1u) p = inv.wk;
                    else if (idx == 2u) p = inv.wv;
                    else if (idx == 3u) p = inv.qsa_key.quantised;
                    else if (idx == 4u) p = inv.qsa_query.quantised;
                    run_quant_proj(p, s0, s1, idx == 0u);
                    if (c_end > off + len)
                        __syncthreads();
                }
                off += len;
            }
            if (total_f_rows > 0u)
            {
                const unsigned global_wave = bid * 16u + (tid >> 6);
                const unsigned wave_stride = num_ctas * 16u;
#pragma unroll 1
                for (unsigned r = global_wave; r < total_f_rows; r += wave_stride)
                {
                    const bool is_key = r < key_f_rows;
                    const void *fw = is_key ? inv.qsa_key.floating_weights : inv.qsa_query.floating_weights;
                    const auto fmt = is_key ? inv.qsa_key.format : inv.qsa_query.format;
                    const unsigned row_idx = is_key ? r : (r - key_f_rows);
                    float *fout = is_key ? inv.qsa_key.floating_output : inv.qsa_query.floating_output;
                    qsaCompleteROCmFloatingWave64<false, false>(mixed, fw, fmt, row_idx, fout);
                }
            }
        }

        qsa_grid.sync();

        // =====================================================================
        // Phase 2: 1 wave64 per head Q/K RMSNorm + 64-dim RoPE + FP16 KV append
        //          + canonical device ring_head/cached_tokens advance
        // =====================================================================
        const int pos = inv.position_ids_device[0];
        const int cap = inv.kv_token_capacity;
        const int old_head = (inv.row_params_out[0].ring_row_origin + prefix_tokens) % cap;
        const unsigned n_q = static_cast<unsigned>(inv.local_q_heads);
        const unsigned n_kv = static_cast<unsigned>(inv.local_kv_heads);
        const unsigned total_heads = n_q + n_kv;
        const unsigned lane = tid & 63u;
        const unsigned global_wave = bid * 16u + (tid >> 6);
        const unsigned wave_stride = num_ctas * 16u;

        if (bid == 0u && tid == 0u)
        {
            *inv.d_ring_head = (old_head + 1) % cap;
            const int next_count = prefix_tokens + 1;
            *inv.d_cached_tokens = (next_count > cap) ? cap : next_count;
        }

#pragma unroll 1
        for (unsigned h = global_wave; h < total_heads; h += wave_stride)
        {
            const bool is_q = (h < n_q);
            const unsigned head_idx = is_q ? h : (h - n_q);
            auto *qk4 = reinterpret_cast<float4 *>((is_q ? inv.Q : inv.wk.output) + static_cast<std::size_t>(head_idx) * 256u);
            const float4 out = qsaROCmWave64NormAndRoPE(
                qk4[lane], is_q ? inv.q_norm_gamma : inv.k_norm_gamma, inv.qk_norm_eps,
                is_q ? true : !inv.skip_k_rope, pos, static_cast<unsigned>(inv.rotary_dim), inv.rope_neg_log_theta, lane);
            qk4[lane] = out;
            if (!is_q)
            {
                const std::size_t byte_off =
                    static_cast<std::size_t>(old_head) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(head_idx) * inv.kv_head_stride_bytes;
                if (__builtin_expect(inv.kv_is_q8_1, 0))
                {
                    __threadfence_block();
                    const float *k_head = inv.wk.output + static_cast<std::size_t>(head_idx) * 256u;
                    const float *v_head = inv.wv.output + static_cast<std::size_t>(head_idx) * 256u;
                    qsaROCmAppendQ81Head256Wave64(
                        k_head, static_cast<unsigned char *>(inv.kv_keys_data) + byte_off,
                        inv.kv_k_hadamard_basis, inv.rotary_dim, lane);
                    qsaROCmAppendQ81Head256Wave64(
                        v_head, static_cast<unsigned char *>(inv.kv_values_data) + byte_off,
                        inv.kv_v_hadamard_basis, 0, lane);
                }
                else
                {
                    const auto *v4 = reinterpret_cast<const float4 *>(inv.wv.output + static_cast<std::size_t>(head_idx) * 256u);
                    const float4 vv = v4[lane];
                    using RawF16x4 = _Float16 __attribute__((ext_vector_type(4)));
                    auto *dst_k4 = reinterpret_cast<RawF16x4 *>(
                        static_cast<unsigned char *>(inv.kv_keys_data) + byte_off);
                    auto *dst_v4 = reinterpret_cast<RawF16x4 *>(
                        static_cast<unsigned char *>(inv.kv_values_data) + byte_off);
                    dst_k4[lane] = RawF16x4{
                        static_cast<_Float16>(out.x), static_cast<_Float16>(out.y),
                        static_cast<_Float16>(out.z), static_cast<_Float16>(out.w)};
                    dst_v4[lane] = RawF16x4{
                        static_cast<_Float16>(vv.x), static_cast<_Float16>(vv.y),
                        static_cast<_Float16>(vv.z), static_cast<_Float16>(vv.w)};
                }
            }
        }

        // Absorbed ProvenNoRanking indexer (preparePools + selectPools) in parallel on high CTAs.
        if (inv.has_no_ranking_indexer)
        {
            const unsigned pool_bid = (num_ctas > 2u) ? (num_ctas - 2u) : 0u;
            const unsigned sel_bid = (num_ctas > 1u) ? (num_ctas - 1u) : 0u;
            if (bid == pool_bid)
            {
                const auto r = *inv.replay_out;
                qsaROCmRequire(r.prefix_tokens >= 0 && r.live_rows == 1 &&
                               static_cast<long long>(r.prefix_tokens) + r.live_rows <=
                                   llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
                qsaROCmPreparePoolBlockIn1024(inv.indexer, r, tile_lds);
            }
            if (bid == sel_bid)
            {
                const int visible = prefix_tokens + 1;
                qsaROCmRequire(visible > 0 &&
                               visible <= llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
                auto *sel_out = inv.indexer.selected;
                for (int token = static_cast<int>(tid); token < visible; token += static_cast<int>(kThreads))
                    sel_out[token] = token;
                if (tid == 0u)
                {
                    inv.indexer.selected_count[0] = visible;
                    if (inv.indexer.selection_observations)
                        inv.indexer.selection_observations[0] = {0, 0, 0, 0};
                }
            }
        }
#else
        __builtin_trap();
#endif
    }

    /** @brief Resident ROCm cooperative QSA Post-Attention megakernel (1024t / 16 waves/CU, 0B spills). */
    constexpr std::size_t kPostDynamicBytes = 34816u; // 8704 floats: 33*256 Phase-0 LDS stage + Wo terms_lds (44 KB total <= 64 KB)
    template <int Parts, QSAPostCodebookMode Mode>
    __global__ __launch_bounds__(kThreads, 1)
    void rocmRetainedQSAPostAttentionKernel(
        ROCmRetainedQSAPostInvocation inv,
        NativeEmbeddingIQTables iq_tables)
    {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__GFX9__)
        static_assert(Parts == 8 || Parts == 33, "Closed ROCm FP16 QSA partition program");
        constexpr bool kIsQ8 = (Mode == QSAPostCodebookMode::Q8);
        constexpr bool kIsQ6K = (Mode == QSAPostCodebookMode::Q6K);
        constexpr bool kIsQ5K = (Mode == QSAPostCodebookMode::Q5K);
        // Run Phase 0 attention fold + commit uncontested (preventing 51-CTA Wo prefetch from flooding
        // HBM2/L2 queues during tiny 64 KB / 1.5 KB Phase-0 reductions), then execute Wo across all 60 CUs!
        constexpr bool kHasDedicatedPrefetch = false;
        constexpr unsigned kHalfPostThreads = kThreads >> 1; // 512 pairs
        constexpr unsigned kQ8Bursts = 4u; // 4 * 512 = 2,048 tasks prefetched in 16 waves (0B spills on gfx906!)
        constexpr unsigned kQ6Bursts = 2u; // 2 * 1024 = 2,048 tasks prefetched in 16 waves (reuses regs in tail -> 0B spills!)
        __shared__ ROCmQSAPostShared shared;
        extern __shared__ __align__(16) unsigned char dynamic_storage[];
        const unsigned tid = threadIdx.x;
        const unsigned bid = blockIdx.x;
        const unsigned num_ctas = gridDim.x;
        const unsigned n_q = static_cast<unsigned>(inv.attention.query_heads);

        auto *scratch_bytes = static_cast<unsigned char *>(inv.scratch);
        auto *wo_q8_global = reinterpret_cast<QSAQ8Block48 *>(scratch_bytes + kOutQ8Offset);
        QSAScalarGridBarrier<1> post_grid{
            reinterpret_cast<std::uint32_t *>(scratch_bytes + kPostBarrierOffset)};

        const unsigned wo_k = n_q * 256u;
        const unsigned wo_blocks = wo_k >> 5;
        const unsigned wo_n = static_cast<unsigned>(inv.wo.weights.n);
        const unsigned commit_ctas = inv.has_commit ? 1u : 0u;
        const bool quarter_phase0 = (num_ctas >= 4u * n_q + commit_ctas);
        const unsigned phase0_head_ctas = quarter_phase0 ? (4u * n_q) : n_q;
        const unsigned phase0_ctas = phase0_head_ctas + commit_ctas;
        const bool dedicated_wo_ctas = kHasDedicatedPrefetch && (num_ctas > phase0_ctas);
        const unsigned commit_bid = phase0_head_ctas % num_ctas;
        const bool did_phase0 = (bid < phase0_head_ctas) || (inv.has_commit && bid == commit_bid);
        const unsigned wo_workers = dedicated_wo_ctas ? (num_ctas - phase0_ctas) : num_ctas;
        const unsigned wo_rank = dedicated_wo_ctas ? (did_phase0 ? 0u : (bid - phase0_ctas)) : bid;
        const bool run_wo = !dedicated_wo_ctas || !did_phase0;
        const unsigned wo_c_begin = run_wo
            ? ((wo_n <= 65535u && wo_workers <= 65535u)
                ? ((wo_rank * wo_n) / wo_workers)
                : static_cast<unsigned>((std::uint64_t(wo_rank) * wo_n) / wo_workers))
            : 0u;
        const unsigned wo_c_end = run_wo
            ? ((wo_n <= 65535u && wo_workers <= 65535u)
                ? (((wo_rank + 1u) * wo_n) / wo_workers)
                : static_cast<unsigned>((std::uint64_t(wo_rank + 1u) * wo_n) / wo_workers))
            : 0u;
        const unsigned wo_cols = wo_c_end - wo_c_begin;
        const unsigned wo_tasks = wo_blocks * wo_cols;
        const bool prefetch_wo = kHasDedicatedPrefetch && dedicated_wo_ctas && run_wo && !did_phase0 && wo_cols > 0u &&
            (wo_tasks <= (kPostDynamicBytes >> 2));

        int4 wo_w0{}, wo_w1{}, wo_w2{}, wo_w3{};
        unsigned short wo_s0 = 0u, wo_s1 = 0u, wo_s2 = 0u, wo_s3 = 0u;
        int4 q6_ql_0{}, q6_ql_1{};
        uint2 q6_qh_0{}, q6_qh_1{};
        std::uint16_t q6_p0 = 0u, q6_s0 = 0u, q6_p1 = 0u, q6_s1 = 0u;

        // =====================================================================
        // Phase 0: Dedicated Wo CTAs issue Wo prefetch BEFORE Phase 0,
        //          overlapped with per-head fold + sigmoid gate + Q8 + commit!
        // =====================================================================
        if (prefetch_wo)
        {
            if constexpr (kIsQ8)
            {
                const unsigned pair_id = tid >> 1;
                const unsigned half_part = tid & 1u;
                const std::uint8_t *w_pay = inv.wo.weights.payload;
                const unsigned short *w_sc = static_cast<const unsigned short *>(inv.wo.weights.scales);
                const auto col_div = full_hc_native::PrefixFastDiv32::make(wo_cols);
                const auto w_pay_view = full_hc_native::makeSlcBufferView(w_pay);
                const auto w_sc_view = full_hc_native::makeSlcBufferView(w_sc);
                const auto ld_wo = [&](unsigned t, int4 &wv, unsigned short &sv)
                {
                    if (t < wo_tasks)
                    {
                        unsigned blk, lc;
                        col_div.divmod(t, blk, lc);
                        const std::uint32_t e = blk * wo_n + (wo_c_begin + lc);
                        wv = full_hc_native::slcBufLoadInt4(w_pay_view, (e << 5) | (half_part << 4));
                        sv = (half_part == 0u) ? full_hc_native::slcBufLoadU16(w_sc_view, e << 1) : 0u;
                    }
                };
                ld_wo(pair_id, wo_w0, wo_s0);
                ld_wo(pair_id + kHalfPostThreads, wo_w1, wo_s1);
                ld_wo(pair_id + 2u * kHalfPostThreads, wo_w2, wo_s2);
                ld_wo(pair_id + 3u * kHalfPostThreads, wo_w3, wo_s3);
            }
            else if constexpr (kIsQ6K)
            {
                const std::uint8_t *w_pay = inv.wo.weights.payload;
                const auto meta_planes = native_quantised_scale::metadataPlanes(inv.wo.weights);
                const bool q6_byte_coded = meta_planes.coded() && (meta_planes.code_bit_shift == 0u);
                const bool q6_fast_meta = q6_byte_coded || (!meta_planes.coded() && meta_planes.secondary != nullptr);
                const std::uint16_t *p_base = q6_byte_coded
                    ? static_cast<const std::uint16_t *>(meta_planes.secondary)
                    : static_cast<const std::uint16_t *>(meta_planes.primary);
                const std::uint16_t *s_base = q6_byte_coded
                    ? static_cast<const std::uint16_t *>(meta_planes.primary)
                    : static_cast<const std::uint16_t *>(meta_planes.secondary);
                const unsigned p_shift = q6_byte_coded ? 3u : 0u;
                const unsigned p_phase = q6_byte_coded ? static_cast<unsigned>(meta_planes.superblock_phase) : 0u;
                const auto col_div = full_hc_native::PrefixFastDiv32::make(wo_cols);
                const auto w_pay_view = full_hc_native::makeSlcBufferView(w_pay);
                const auto p_view = full_hc_native::makeSlcBufferView(p_base);
                const auto s_view = full_hc_native::makeSlcBufferView(s_base);
                const auto ld_q6_fast = [&](unsigned t, int4 &ql, uint2 &qh, std::uint16_t &p, std::uint16_t &s)
                {
                    if (t < wo_tasks)
                    {
                        unsigned blk, lc;
                        col_div.divmod(t, blk, lc);
                        const unsigned col = wo_c_begin + lc;
                        const std::uint32_t e = blk * wo_n + col;
                        const std::uint32_t pay_off = e * 24u;
                        ql = full_hc_native::slcBufLoadInt4(w_pay_view, pay_off);
                        const std::uint64_t qh64 = full_hc_native::slcBufLoadU64(w_pay_view, pay_off + 16u);
                        qh = make_uint2(static_cast<unsigned>(qh64), static_cast<unsigned>(qh64 >> 32));
                        const std::uint32_t p_idx = ((blk + p_phase) >> p_shift) * wo_n + col;
                        p = full_hc_native::slcBufLoadU16(p_view, p_idx << 1);
                        s = full_hc_native::slcBufLoadU16(s_view, e << 1);
                    }
                };
                if (__builtin_expect(q6_fast_meta, 1))
                {
                    // Zero arithmetic on p/s: BOTH bursts stay 100% in flight across post_grid.syncEx(false)!
                    ld_q6_fast(tid, q6_ql_0, q6_qh_0, q6_p0, q6_s0);
                    ld_q6_fast(tid + kThreads, q6_ql_1, q6_qh_1, q6_p1, q6_s1);
                }
                else
                {
                    const auto ld_q6_gen = [&](unsigned t, int4 &ql, uint2 &qh, std::uint16_t &p, std::uint16_t &s)
                    {
                        if (t < wo_tasks)
                        {
                            unsigned blk, lc;
                            col_div.divmod(t, blk, lc);
                            const unsigned col = wo_c_begin + lc;
                            const std::size_t e = static_cast<std::size_t>(blk) * wo_n + col;
                            const std::uint8_t *src = w_pay + e * 24u;
                            ql = qsaGlobalRead<int4>(src);
                            qh = qsaGlobalRead<uint2>(src + 16u);
                            const auto meta = rocm_native_metadata::blockMetadata<8u>(meta_planes, blk, col, wo_n);
                            p = meta.primary;
                            s = meta.secondary;
                        }
                    };
                    ld_q6_gen(tid, q6_ql_0, q6_qh_0, q6_p0, q6_s0);
                    ld_q6_gen(tid + kThreads, q6_ql_1, q6_qh_1, q6_p1, q6_s1);
                }
            }
            else if constexpr (kIsQ5K)
            {
                const std::uint8_t *w_pay = inv.wo.weights.payload;
                const auto meta_planes = native_quantised_scale::metadataPlanes(inv.wo.weights);
                const auto col_div = full_hc_native::PrefixFastDiv32::make(wo_cols);
                const auto ld_q5 = [&](unsigned t, int4 &ql, std::uint32_t &qh, std::uint16_t &p, std::uint16_t &s)
                {
                    if (t < wo_tasks)
                    {
                        unsigned blk, lc;
                        col_div.divmod(t, blk, lc);
                        const unsigned col = wo_c_begin + lc;
                        const std::size_t e = static_cast<std::size_t>(blk) * wo_n + col;
                        const std::uint8_t *src = w_pay + e * 20u;
                        ql = qsaGlobalRead<int4>(src);
                        qh = qsaGlobalRead<std::uint32_t>(src + 16u);
                        const auto meta = rocm_native_metadata::blockMetadata<7u>(meta_planes, blk, col, wo_n);
                        p = meta.primary;
                        s = meta.secondary;
                    }
                };
                ld_q5(tid, q6_ql_0, q6_qh_0.x, q6_p0, q6_s0);
                ld_q5(tid + kThreads, q6_ql_1, q6_qh_1.x, q6_p1, q6_s1);
            }
        }

        if (did_phase0)
        {
            const auto r = qsaROCmLoadReplay(
                inv.attention.replay, inv.attention.row_capacity, inv.attention.token_capacity);
            const int live_rows = r.live_rows;
            const bool is_q81_kv = (inv.attention.kv.values.codec == TensorType::Q8_1);

            if (quarter_phase0)
            {
                if (bid < phase0_head_ctas)
                {
                    const unsigned head = bid >> 2;
                    const unsigned quarter = bid & 3u;
                    if (live_rows <= 0)
                    {
                        if (!is_q81_kv && quarter == 0u && tid == 0u && inv.attention.observations)
                            inv.attention.observations[head] = {};
                    }
                    else
                    {
                        const unsigned elem_base = quarter << 6;
                        const unsigned elem = head * 256u + elem_base + tid;
                        const float fa_gate_val = (tid < 64u) ? qsaGlobalRead<float>(&inv.fa_gate[elem]) : 0.0f;
                        float2 folded{0.0f, 1.0f};
                        if (!is_q81_kv)
                        {
                            const auto *parts = inv.attention.gpu_partials + static_cast<std::size_t>(head) * Parts;
                            int fold_parts = 8;
                            if constexpr (Parts == 33)
                            {
                                const int selected = inv.attention.selected_count[0];
                                qsaROCmRequire(selected > 0 && selected <= llaminar2::qwen4exp::QwenSparseSelected);
                                if (selected <= 8 * 64)
                                    fold_parts = 8;
                                else if (selected <= 12 * 64)
                                    fold_parts = 12;
                                else if (selected <= 16 * 64)
                                    fold_parts = 16;
                                else if (selected <= 32 * 64)
                                    fold_parts = 32;
                                else
                                    fold_parts = 33;
                            }
                            folded = qsaFoldAttentionQuarterIn1024<Parts>(
                                inv.attention, parts, fold_parts, shared,
                                reinterpret_cast<float *>(dynamic_storage), 0, static_cast<int>(head), quarter, tid);
                        }

                        if (tid < 64u)
                        {
                            float result = is_q81_kv
                                ? qsaGlobalRead<float>(&inv.attention.output[elem])
                                : (folded.x / folded.y);
                            const float sig = 1.0f / (1.0f + expf(-fa_gate_val));
                            result = sig * result;
                            inv.attention.output[elem] = result;

                            float maximum = fabsf(result);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                            maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x108, 0xf, 0xf, false)));
                            maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x104, 0xf, 0xf, false)));
                            maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x102, 0xf, 0xf, false)));
                            maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x101, 0xf, 0xf, false)));
                            const float m0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 0));
                            const float m1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 16));
                            const float m2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 32));
                            const float m3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 48));
                            maximum = ((tid & 32u) == 0u) ? fmaxf(m0, m1) : fmaxf(m2, m3);
#else
#pragma unroll
                            for (int shift = 16; shift > 0; shift >>= 1)
                                maximum = fmaxf(maximum, __shfl_down(maximum, shift, 32));
                            maximum = __shfl(maximum, 0, 32);
#endif
                            const float scale = rocm::decode_equivalent::q8Scale(maximum);
                            const float inverse = 1.0f / scale;
                            const int q = rocm::decode_equivalent::quantizeQ8(result, inverse);
                            const unsigned sub = tid & 31u;
                            const unsigned blk = (quarter << 1) + (tid >> 5);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                            std::uint32_t packed = static_cast<std::uint8_t>(q);
                            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__builtin_amdgcn_mov_dpp(q, 0x55, 0xf, 0xf, true))) << 8;
                            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__builtin_amdgcn_mov_dpp(q, 0xaa, 0xf, 0xf, true))) << 16;
                            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__builtin_amdgcn_mov_dpp(q, 0xff, 0xf, 0xf, true))) << 24;
#else
                            const int base_sub = static_cast<int>(sub & ~3u);
                            std::uint32_t packed = static_cast<std::uint8_t>(q);
                            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 1, 32))) << 8;
                            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 2, 32))) << 16;
                            packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 3, 32))) << 24;
#endif
                            auto &dst = wo_q8_global[head * 8u + blk];
                            if ((sub & 3u) == 0u)
                                dst.qs[sub >> 2] = __builtin_bit_cast(std::int32_t, packed);
                            if (sub == 0u)
                                dst.scale = scale;
                        }
                    }
                }
            }
            else
            {
#pragma unroll 1
            for (unsigned head = bid; head < n_q; head += num_ctas)
            {
                if (live_rows <= 0)
                {
                    if (!is_q81_kv && tid == 0u && inv.attention.observations)
                        inv.attention.observations[head] = {};
                    continue;
                }
                // Prefetch fa_gate before the attention fold so it arrives concurrently with partial loads.
                const unsigned elem = head * 256u + tid;
                const float fa_gate_val = (tid < 256u) ? qsaGlobalRead<float>(&inv.fa_gate[elem]) : 0.0f;
                float2 folded{0.0f, 1.0f};
                if (!is_q81_kv)
                {
                    const auto *parts = inv.attention.gpu_partials + static_cast<std::size_t>(head) * Parts;
                    int fold_parts = 8;
                    if constexpr (Parts == 33)
                    {
                        const int selected = inv.attention.selected_count[0];
                        qsaROCmRequire(selected > 0 && selected <= llaminar2::qwen4exp::QwenSparseSelected);
                        if (selected <= 8 * 64)
                            fold_parts = 8;
                        else if (selected <= 12 * 64)
                            fold_parts = 12;
                        else if (selected <= 16 * 64)
                            fold_parts = 16;
                        else if (selected <= 32 * 64)
                            fold_parts = 32;
                        else
                            fold_parts = 33;
                    }
                    folded = qsaFoldAttentionPrefixIn1024<Parts>(
                        inv.attention, parts, fold_parts, shared,
                        reinterpret_cast<float *>(dynamic_storage), 0, static_cast<int>(head), tid);
                }

                if (tid < 256u)
                {
                    float result = is_q81_kv
                        ? qsaGlobalRead<float>(&inv.attention.output[elem])
                        : (folded.x / folded.y);
                    const float sig = 1.0f / (1.0f + expf(-fa_gate_val));
                    result = sig * result;
                    inv.attention.output[elem] = result;

                    // Exact width-32 Q8 quantization matching rocm_gdn_gated_norm_single_q8_kernel (0 ds_bpermute on gfx906!).
                    float maximum = fabsf(result);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                    maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x108, 0xf, 0xf, false)));
                    maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x104, 0xf, 0xf, false)));
                    maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x102, 0xf, 0xf, false)));
                    maximum = fmaxf(maximum, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, maximum), 0x101, 0xf, 0xf, false)));
                    const float m0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 0));
                    const float m1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 16));
                    const float m2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 32));
                    const float m3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, maximum), 48));
                    maximum = ((tid & 32u) == 0u) ? fmaxf(m0, m1) : fmaxf(m2, m3);
#else
#pragma unroll
                    for (int shift = 16; shift > 0; shift >>= 1)
                        maximum = fmaxf(maximum, __shfl_down(maximum, shift, 32));
                    maximum = __shfl(maximum, 0, 32);
#endif
                    const float scale = rocm::decode_equivalent::q8Scale(maximum);
                    const float inverse = 1.0f / scale;
                    const int q = rocm::decode_equivalent::quantizeQ8(result, inverse);
                    const unsigned sub = tid & 31u;
                    const unsigned blk = tid >> 5;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                    std::uint32_t packed = static_cast<std::uint8_t>(q);
                    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__builtin_amdgcn_mov_dpp(q, 0x55, 0xf, 0xf, true))) << 8;
                    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__builtin_amdgcn_mov_dpp(q, 0xaa, 0xf, 0xf, true))) << 16;
                    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__builtin_amdgcn_mov_dpp(q, 0xff, 0xf, 0xf, true))) << 24;
#else
                    const int base_sub = static_cast<int>(sub & ~3u);
                    std::uint32_t packed = static_cast<std::uint8_t>(q);
                    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 1, 32))) << 8;
                    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 2, 32))) << 16;
                    packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(__shfl(q, base_sub + 3, 32))) << 24;
#endif
                    auto &dst = wo_q8_global[head * 8u + blk];
                    if ((sub & 3u) == 0u)
                        dst.qs[sub >> 2] = __builtin_bit_cast(std::int32_t, packed);
                    if (sub == 0u)
                        dst.scale = scale;
                }
                if (head + num_ctas < n_q)
                    llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            }
            }

            if (inv.has_commit && bid == commit_bid)
            {
                const auto &cp = inv.commit;
                const auto cr = qsaROCmLoadReplay(
                    cp.replay, cp.acceptance.candidates().rowsPerRequest(),
                    cp.transaction_prior ? cp.token_capacity : 0x7fffffff);
                qsaROCmRequire(!cp.transaction_prior ||
                               cp.transaction_prior->row_capacity == cp.acceptance.candidates().rowsPerRequest());
                const int accepted = cp.acceptance.resolveNative(0);
                qsaROCmRequire(accepted >= 0 && accepted <= cr.live_rows);
                const bool active = !(cr.live_rows == 0 || (accepted == 0 && !cp.transaction_prior));
                const int total = cr.prefix_tokens + accepted;
                const int begin = (total / 4) * 4;
                const int rem = total % 4;
                float values[3];
                if (active && tid < 128u)
                {
                    for (int member = 0; member < rem; ++member)
                    {
                        const int token = begin + member;
                        values[member] = token < cr.prefix_tokens
                            ? cp.prior_partial[static_cast<std::size_t>(token - (cr.prefix_tokens / 4) * 4) * 128u + tid]
                            : cp.raw_keys[static_cast<std::size_t>(token - cr.prefix_tokens) * 128u + tid];
                    }
                }
                __syncthreads();
                if (active && tid < 128u)
                {
                    for (int member = 0; member < rem; ++member)
                        cp.partial_keys[static_cast<std::size_t>(member) * 128u + tid] = values[member];
                    if (tid == 0u && cp.work_counters.bound())
                        qsaROCmRequire(::llaminar2::addNativeCounter64(
                            cp.work_counters.metric(llaminar2::qwen4exp::QwenSparseWorkCounter::AcceptedPayload),
                            static_cast<std::uint64_t>(rem) * 128u * sizeof(float)));
                }
            }
        }
        unsigned drain_p0 = __builtin_amdgcn_readfirstlane(
            (did_phase0 && (quarter_phase0 ? ((tid >> 6) < 2u) : ((tid >> 6) < 4u))) ? 1u : 0u);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+s"(drain_p0));
#endif
        post_grid.syncEx(drain_p0 != 0u);
        if (!run_wo)
            return;

        // =====================================================================
        // Phase 1: Load Q8 attn_output into LDS overlapped with Wo prefetch!
        // =====================================================================
        float *wo_lds = reinterpret_cast<float *>(dynamic_storage);
        constexpr unsigned kPostLdsFloats = static_cast<unsigned>(kPostDynamicBytes >> 2);
        const auto *src_v4 = reinterpret_cast<const int4 *>(wo_q8_global);
        auto *dst_v4 = reinterpret_cast<int4 *>(shared.wo_act);
        const unsigned total_v4 = wo_blocks * (sizeof(QSAQ8Block48) / sizeof(int4));
        const bool stage_p1_q8_overlap = kIsQ8 && !prefetch_wo && wo_cols > 0u && wo_tasks <= kPostLdsFloats;
        if (!stage_p1_q8_overlap)
        {
            for (unsigned v = tid; v < total_v4; v += kThreads)
                dst_v4[v] = src_v4[v];
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
        }
        if constexpr (kIsQ8)
        {
            if (stage_p1_q8_overlap)
            {
                // Stage L2-hot wo_q8_global on upper waves (tid >= 768 when <= 256 int4s, disjoint from
                // Pass-4 tail wave 0) while ALL waves launch cold HBM2 Wo Pass 0 & Pass 1 BEFORE workgroupJoin!
                if (__builtin_expect(total_v4 <= 256u, 1))
                {
                    if (tid >= 768u && (tid - 768u) < total_v4)
                        dst_v4[tid - 768u] = src_v4[tid - 768u];
                }
                else
                {
                    for (unsigned v = tid; v < total_v4; v += kThreads)
                        dst_v4[v] = src_v4[v];
                }
                const unsigned pair_id = tid >> 1;
                const unsigned half_part = tid & 1u;
                const unsigned kb = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(inv.wo.k_partitions));
                const auto col_div = full_hc_native::PrefixFastDiv32::make(wo_cols);
                const unsigned q_step = kHalfPostThreads / wo_cols;
                const unsigned r_step = kHalfPostThreads - q_step * wo_cols;
                const auto step_blk_lc = [&](unsigned b, unsigned l, unsigned &bo, unsigned &lo)
                {
                    bo = b + q_step;
                    lo = l + r_step;
                    if (lo >= wo_cols)
                    {
                        lo -= wo_cols;
                        ++bo;
                    }
                };
                const auto w_pay_view = full_hc_native::makeSlcBufferView(inv.wo.weights.payload);
                const auto w_sc_view = full_hc_native::makeSlcBufferView(inv.wo.weights.scales);
                const auto ld_wo_at = [&](unsigned blk, unsigned lc, int4 &wv, unsigned short &sv)
                {
                    const std::uint32_t e = blk * wo_n + (wo_c_begin + lc);
                    wv = full_hc_native::slcBufLoadInt4(w_pay_view, (e << 5) | (half_part << 4));
                    sv = full_hc_native::slcBufLoadU16(w_sc_view, e << 1);
                };
                unsigned blk0 = 0u, lc0 = 0u, blk1 = 0u, lc1 = 0u;
                const bool has0 = (pair_id < wo_tasks);
                const bool has1 = (pair_id + kHalfPostThreads < wo_tasks);
                if (has0)
                {
                    col_div.divmod(pair_id, blk0, lc0);
                    ld_wo_at(blk0, lc0, wo_w0, wo_s0);
                    if (has1)
                    {
                        step_blk_lc(blk0, lc0, blk1, lc1);
                        ld_wo_at(blk1, lc1, wo_w1, wo_s1);
                    }
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
                const auto *act_lds = (const QSAQ8Block48 __attribute__((opencl_local)) *)(
                    (const unsigned char __attribute__((opencl_local)) *)shared.wo_act);
                auto *terms_lds = (float __attribute__((opencl_local)) *)(
                    (unsigned char __attribute__((opencl_local)) *)wo_lds);
                const auto cons_wo_at = [&](unsigned t, unsigned blk, int4 wv, unsigned short sv)
                {
                    const RawLdsInt4 aq = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local)) *>(
                        act_lds[blk].qs)[half_part];
                    int d = 0;
                    d = rocm_integer_contract::signedDot4(aq[0], wv.x, d);
                    d = rocm_integer_contract::signedDot4(aq[1], wv.y, d);
                    d = rocm_integer_contract::signedDot4(aq[2], wv.z, d);
                    d = rocm_integer_contract::signedDot4(aq[3], wv.w, d);
                    const int full = full_hc_native::prefixPairSumXor1(d);
                    if (half_part == 0u)
                    {
                        unsigned sv_u = sv;
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(sv_u));
#endif
                        const float ws = __half2float(__ushort_as_half(static_cast<unsigned short>(sv_u)));
                        terms_lds[t] =
                            device_native_quantised_contract::singleScaleBlock(full, ws, act_lds[blk].scale);
                    }
                };
                if (has0)
                {
                    if (!has1)
                    {
                        cons_wo_at(pair_id, blk0, wo_w0, wo_s0);
                    }
                    else
                    {
                        unsigned t = pair_id;
                        // Both Pass 0 (wo_w0) and Pass 1 (wo_w1) are ALREADY in flight across workgroupJoin!
#pragma unroll 1
                        for (; t + 3u * kHalfPostThreads < wo_tasks; t += 2u * kHalfPostThreads)
                        {
                            unsigned nb0, nl0, nb1, nl1;
                            step_blk_lc(blk1, lc1, nb0, nl0);
                            step_blk_lc(nb0, nl0, nb1, nl1);
                            int4 nw0{}, nw1{};
                            unsigned short ns0 = 0u, ns1 = 0u;
                            ld_wo_at(nb0, nl0, nw0, ns0);
                            cons_wo_at(t, blk0, wo_w0, wo_s0);
                            ld_wo_at(nb1, nl1, nw1, ns1);
                            cons_wo_at(t + kHalfPostThreads, blk1, wo_w1, wo_s1);
                            wo_w0 = nw0; wo_s0 = ns0; blk0 = nb0; lc0 = nl0;
                            wo_w1 = nw1; wo_s1 = ns1; blk1 = nb1; lc1 = nl1;
                        }
                        const bool has2 = (t + 2u * kHalfPostThreads < wo_tasks);
                        unsigned blk2 = 0u, lc2 = 0u;
                        if (has2)
                        {
                            step_blk_lc(blk1, lc1, blk2, lc2);
                            ld_wo_at(blk2, lc2, wo_w2, wo_s2);
                        }
                        cons_wo_at(t, blk0, wo_w0, wo_s0);
                        cons_wo_at(t + kHalfPostThreads, blk1, wo_w1, wo_s1);
                        if (has2)
                            cons_wo_at(t + 2u * kHalfPostThreads, blk2, wo_w2, wo_s2);
                    }
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                qsaFoldAndPublishChunk<kThreads, false>(
                    terms_lds, wo_blocks, kb, wo_cols, wo_c_begin, kPostLdsFloats,
                    col_div, false, inv.wo.output, nullptr, nullptr);
            }
            else if (prefetch_wo)
            {
                const unsigned pair_id = tid >> 1;
                const unsigned half_part = tid & 1u;
                const unsigned kb = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(inv.wo.k_partitions));
                using RawLdsInt4 = int __attribute__((ext_vector_type(4)));
                const auto *act_lds = (const QSAQ8Block48 __attribute__((opencl_local)) *)(
                    (const unsigned char __attribute__((opencl_local)) *)shared.wo_act);
                auto *terms_lds = (float __attribute__((opencl_local)) *)(
                    (unsigned char __attribute__((opencl_local)) *)wo_lds);
                const auto col_div = full_hc_native::PrefixFastDiv32::make(wo_cols);
                const auto cons_wo = [&](unsigned t, int4 wv, unsigned short sv)
                {
                    if (t < wo_tasks)
                    {
                        unsigned blk, lc;
                        col_div.divmod(t, blk, lc);
                        const RawLdsInt4 aq = reinterpret_cast<const RawLdsInt4 __attribute__((opencl_local)) *>(
                            act_lds[blk].qs)[half_part];
                        int d = 0;
                        d = rocm_integer_contract::signedDot4(aq[0], wv.x, d);
                        d = rocm_integer_contract::signedDot4(aq[1], wv.y, d);
                        d = rocm_integer_contract::signedDot4(aq[2], wv.z, d);
                        d = rocm_integer_contract::signedDot4(aq[3], wv.w, d);
                        const int full = full_hc_native::prefixPairSumXor1(d);
                        if (half_part == 0u)
                        {
                            unsigned sv_u = sv;
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(sv_u));
#endif
                            const float ws = __half2float(__ushort_as_half(static_cast<unsigned short>(sv_u)));
                            terms_lds[t] =
                                device_native_quantised_contract::singleScaleBlock(full, ws, act_lds[blk].scale);
                        }
                    }
                };
                const std::uint8_t *w_pay = inv.wo.weights.payload;
                const unsigned short *w_sc = static_cast<const unsigned short *>(inv.wo.weights.scales);
                const auto w_pay_view = full_hc_native::makeSlcBufferView(w_pay);
                const auto w_sc_view = full_hc_native::makeSlcBufferView(w_sc);
                const auto ld_tail = [&](unsigned t, int4 &wv, unsigned short &sv)
                {
                    unsigned blk, lc;
                    col_div.divmod(t, blk, lc);
                    const std::uint32_t e = blk * wo_n + (wo_c_begin + lc);
                    wv = full_hc_native::slcBufLoadInt4(w_pay_view, (e << 5) | (half_part << 4));
                    sv = (half_part == 0u) ? full_hc_native::slcBufLoadU16(w_sc_view, e << 1) : 0u;
                };
                // Immediately issue tail burst 0 (tasks 2048..2559) right after consuming burst 0 so HBM2
                // tail fetch overlaps completely with bursts 1, 2, 3!
                const unsigned tail0 = pair_id + kQ8Bursts * kHalfPostThreads;
                const bool has_tail0 = (tail0 < wo_tasks);
                cons_wo(pair_id, wo_w0, wo_s0);
                if (has_tail0)
                    ld_tail(tail0, wo_w0, wo_s0);
                cons_wo(pair_id + kHalfPostThreads, wo_w1, wo_s1);
                const unsigned tail1 = tail0 + kHalfPostThreads;
                const bool has_tail1 = (tail1 < wo_tasks);
                if (has_tail1)
                    ld_tail(tail1, wo_w1, wo_s1);
                cons_wo(pair_id + 2u * kHalfPostThreads, wo_w2, wo_s2);
                cons_wo(pair_id + 3u * kHalfPostThreads, wo_w3, wo_s3);
                if (has_tail0)
                {
                    cons_wo(tail0, wo_w0, wo_s0);
                    if (has_tail1)
                    {
                        cons_wo(tail1, wo_w1, wo_s1);
                        unsigned t = tail1 + kHalfPostThreads;
                        if (t < wo_tasks)
                        {
                            ld_tail(t, wo_w0, wo_s0);
#pragma unroll 1
                            for (; t < wo_tasks; t += 2u * kHalfPostThreads)
                            {
                                const bool h1 = (t + kHalfPostThreads < wo_tasks);
                                if (h1)
                                    ld_tail(t + kHalfPostThreads, wo_w1, wo_s1);
                                cons_wo(t, wo_w0, wo_s0);
                                if (t + 2u * kHalfPostThreads < wo_tasks)
                                    ld_tail(t + 2u * kHalfPostThreads, wo_w0, wo_s0);
                                if (h1)
                                    cons_wo(t + kHalfPostThreads, wo_w1, wo_s1);
                            }
                        }
                    }
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                qsaFoldAndPublishChunk<kThreads, false>(
                    terms_lds, wo_blocks, kb, wo_cols, wo_c_begin, kPostLdsFloats,
                    col_div, false, inv.wo.output, nullptr, nullptr);
            }
            else
            {
                qsaCompleteFlatQ8<kThreads, false, true>(
                    inv.wo, wo_c_begin, wo_c_end, shared.wo_act, wo_k, wo_lds,
                    kPostLdsFloats, false, nullptr, nullptr);
            }
        }
        else if constexpr (kIsQ6K)
        {
            if (prefetch_wo)
            {
                const unsigned kb = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(inv.wo.k_partitions));
                const auto *act_lds = (const QSAQ8Block48 __attribute__((opencl_local)) *)(
                    (const unsigned char __attribute__((opencl_local)) *)shared.wo_act);
                auto *terms_lds = (float __attribute__((opencl_local)) *)(
                    (unsigned char __attribute__((opencl_local)) *)wo_lds);
                const auto col_div = full_hc_native::PrefixFastDiv32::make(wo_cols);
                const auto cons_q6 = [&](unsigned t, int4 ql, uint2 qh, std::uint16_t p, std::uint16_t s)
                {
                    if (t < wo_tasks)
                    {
                        unsigned blk, lc;
                        col_div.divmod(t, blk, lc);
                        terms_lds[t] = qsaConsumeQ6KBlock(
                            act_lds, blk,
                            make_uint2(static_cast<unsigned>(ql.x), static_cast<unsigned>(ql.y)),
                            make_uint2(static_cast<unsigned>(ql.z), static_cast<unsigned>(ql.w)),
                            qh, p, s);
                    }
                };
                const std::uint8_t *w_pay = inv.wo.weights.payload;
                const auto meta_planes = native_quantised_scale::metadataPlanes(inv.wo.weights);
                const bool q6_byte_coded = meta_planes.coded() && (meta_planes.code_bit_shift == 0u);
                const bool q6_fast_meta = q6_byte_coded || (!meta_planes.coded() && meta_planes.secondary != nullptr);
                const std::uint16_t *p_base = q6_byte_coded
                    ? static_cast<const std::uint16_t *>(meta_planes.secondary)
                    : static_cast<const std::uint16_t *>(meta_planes.primary);
                const std::uint16_t *s_base = q6_byte_coded
                    ? static_cast<const std::uint16_t *>(meta_planes.primary)
                    : static_cast<const std::uint16_t *>(meta_planes.secondary);
                const unsigned p_shift = q6_byte_coded ? 3u : 0u;
                const unsigned p_phase = q6_byte_coded ? static_cast<unsigned>(meta_planes.superblock_phase) : 0u;
                const auto w_pay_view = full_hc_native::makeSlcBufferView(w_pay);
                const auto p_view = full_hc_native::makeSlcBufferView(p_base);
                const auto s_view = full_hc_native::makeSlcBufferView(s_base);
                const auto ld_q6_tail = [&](unsigned t, int4 &ql, uint2 &qh, std::uint16_t &p, std::uint16_t &s)
                {
                    unsigned blk, lc;
                    col_div.divmod(t, blk, lc);
                    const unsigned col = wo_c_begin + lc;
                    const std::uint32_t e = blk * wo_n + col;
                    const std::uint32_t pay_off = e * 24u;
                    ql = full_hc_native::slcBufLoadInt4(w_pay_view, pay_off);
                    const std::uint64_t qh64 = full_hc_native::slcBufLoadU64(w_pay_view, pay_off + 16u);
                    qh = make_uint2(static_cast<unsigned>(qh64), static_cast<unsigned>(qh64 >> 32));
                    if (__builtin_expect(q6_fast_meta, 1))
                    {
                        const std::uint32_t p_idx = ((blk + p_phase) >> p_shift) * wo_n + col;
                        p = full_hc_native::slcBufLoadU16(p_view, p_idx << 1);
                        s = full_hc_native::slcBufLoadU16(s_view, e << 1);
                    }
                    else
                    {
                        const auto meta = rocm_native_metadata::blockMetadata<8u>(meta_planes, blk, col, wo_n);
                        p = meta.primary;
                        s = meta.secondary;
                    }
                };
                // Immediately issue tail burst 0 (tasks 2048..3071) right after consuming burst 0 so HBM2
                // tail fetch overlaps completely with consuming burst 1!
                const unsigned q6_tail0 = tid + kQ6Bursts * kThreads;
                const bool has_q6_tail0 = (q6_tail0 < wo_tasks);
                cons_q6(tid, q6_ql_0, q6_qh_0, q6_p0, q6_s0);
                if (has_q6_tail0)
                    ld_q6_tail(q6_tail0, q6_ql_0, q6_qh_0, q6_p0, q6_s0);
                cons_q6(tid + kThreads, q6_ql_1, q6_qh_1, q6_p1, q6_s1);
                if (has_q6_tail0)
                {
                    cons_q6(q6_tail0, q6_ql_0, q6_qh_0, q6_p0, q6_s0);
#pragma unroll 1
                    for (unsigned t = q6_tail0 + kThreads; t < wo_tasks; t += kThreads)
                    {
                        ld_q6_tail(t, q6_ql_0, q6_qh_0, q6_p0, q6_s0);
                        cons_q6(t, q6_ql_0, q6_qh_0, q6_p0, q6_s0);
                    }
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                qsaFoldAndPublishChunk<kThreads, false>(
                    terms_lds, wo_blocks, kb, wo_cols, wo_c_begin, kPostLdsFloats,
                    col_div, false, inv.wo.output, nullptr, nullptr);
            }
            else
            {
                qsaCompleteFlatQ6K<kThreads, false, true>(
                    inv.wo, wo_c_begin, wo_c_end, shared.wo_act, wo_k, wo_lds,
                    kPostLdsFloats, false, nullptr, nullptr);
            }
        }
        else if constexpr (kIsQ5K)
        {
            if (prefetch_wo)
            {
                const unsigned kb = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(inv.wo.k_partitions));
                const auto *act_lds = (const QSAQ8Block48 __attribute__((opencl_local)) *)(
                    (const unsigned char __attribute__((opencl_local)) *)shared.wo_act);
                auto *terms_lds = (float __attribute__((opencl_local)) *)(
                    (unsigned char __attribute__((opencl_local)) *)wo_lds);
                const auto col_div = full_hc_native::PrefixFastDiv32::make(wo_cols);
                const auto cons_q5 = [&](unsigned t, int4 ql, std::uint32_t qh, std::uint16_t p, std::uint16_t s)
                {
                    if (t < wo_tasks)
                    {
                        unsigned blk, lc;
                        col_div.divmod(t, blk, lc);
                        terms_lds[t] = qsaConsumeQ5KBlock(
                            act_lds, blk,
                            make_uint2(static_cast<unsigned>(ql.x), static_cast<unsigned>(ql.y)),
                            make_uint2(static_cast<unsigned>(ql.z), static_cast<unsigned>(ql.w)),
                            qh, p, s);
                    }
                };
                cons_q5(tid, q6_ql_0, q6_qh_0.x, q6_p0, q6_s0);
                cons_q5(tid + kThreads, q6_ql_1, q6_qh_1.x, q6_p1, q6_s1);
                if (wo_tasks > kQ6Bursts * kThreads)
                {
                    const std::uint8_t *w_pay = inv.wo.weights.payload;
                    const auto meta_planes = native_quantised_scale::metadataPlanes(inv.wo.weights);
                    const auto ld_q5_tail = [&](unsigned t, int4 &ql, std::uint32_t &qh, std::uint16_t &p, std::uint16_t &s)
                    {
                        unsigned blk, lc;
                        col_div.divmod(t, blk, lc);
                        const unsigned col = wo_c_begin + lc;
                        const std::size_t e = static_cast<std::size_t>(blk) * wo_n + col;
                        const std::uint8_t *src = w_pay + e * 20u;
                        ql = qsaGlobalRead<int4>(src);
                        qh = qsaGlobalRead<std::uint32_t>(src + 16u);
                        const auto meta = rocm_native_metadata::blockMetadata<7u>(meta_planes, blk, col, wo_n);
                        p = meta.primary;
                        s = meta.secondary;
                    };
#pragma unroll 1
                    for (unsigned t = tid + kQ6Bursts * kThreads; t < wo_tasks; t += kThreads)
                    {
                        ld_q5_tail(t, q6_ql_0, q6_qh_0.x, q6_p0, q6_s0);
                        cons_q5(t, q6_ql_0, q6_qh_0.x, q6_p0, q6_s0);
                    }
                }
                llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
                qsaFoldAndPublishChunk<kThreads, false>(
                    terms_lds, wo_blocks, kb, wo_cols, wo_c_begin, kPostLdsFloats,
                    col_div, false, inv.wo.output, nullptr, nullptr);
            }
            else
            {
                qsaCompleteFlatQ5K<kThreads, false, true>(
                    inv.wo, wo_c_begin, wo_c_end, shared.wo_act, wo_k, wo_lds,
                    kPostLdsFloats, false, nullptr, nullptr);
            }
        }
        else
        {
            __shared__ QsaGeneralLds gen_lds;
            if (tid == 0u)
            {
                gen_lds.iq3s = iq_tables.iq3s;
                gen_lds.iq3xxs = iq_tables.iq3xxs;
                gen_lds.iq2s = iq_tables.iq2s;
                gen_lds.iq2xs = iq_tables.iq2xs;
                gen_lds.iq2xxs = iq_tables.iq2xxs;
                gen_lds.iq1s = iq_tables.iq1s;
                gen_lds.payload = inv.wo.weights.payload;
                gen_lds.scales = inv.wo.weights.scales;
                gen_lds.mins = inv.wo.weights.mins;
                gen_lds.emins = inv.wo.weights.emins;
                gen_lds.output = inv.wo.output;
                gen_lds.n = wo_n;
                gen_lds.k_partitions = static_cast<unsigned>(inv.wo.k_partitions);
                gen_lds.cb = static_cast<unsigned>(inv.wo.weights.codebook_id);
                gen_lds.metadata_layout = static_cast<unsigned>(inv.wo.weights.metadata_layout);
                gen_lds.split_q_gate = 0u;
            }
            llaminar2::rocm::workgroupJoin<llaminar2::rocm::WorkgroupJoinMemory::LDSOnly>();
            qsaCompleteGeneralFlat<kThreads, false>(
                gen_lds, wo_c_begin, wo_c_end, shared.wo_act, wo_k, wo_lds,
                kPostLdsFloats, nullptr, nullptr);
        }
#else
        __builtin_trap();
#endif
    }

    bool supportedROCmNativeCodebook(std::uint8_t cb) noexcept
    {
        switch (cb)
        {
        case 0u: case 4u: case 5u: case 6u: case 7u: case 8u: case 9u: case 10u:
        case 11u: case 12u: case 13u: case 14u: case 15u: case 16u: case 17u: case 19u:
        case kNativeQuantisedIQ4XSSourceScaleCodebook:
        case kNativeQuantisedMXFP4Codebook:
        case kNativeQuantisedQ2_0Codebook:
            return true;
        default:
            return false;
        }
    }

    bool validROCmHCMatrix(const DeviceNativeQuantisedMatrixDesc &w, int n, int k) noexcept
    {
        return w.valid() && w.n == n && w.k == k && w.blocks_per_row == static_cast<unsigned>(k / 32) &&
               w.source_identity_present && supportedROCmNativeCodebook(w.codebook_id);
    }

    bool validROCmProj(const ROCmRetainedQSAProjection &p, int expected_n, int expected_k, bool require_out) noexcept
    {
        return (!require_out || p.output != nullptr) &&
               p.weights.valid() && p.weights.n == expected_n && p.weights.k == expected_k &&
               p.weights.blocks_per_row == static_cast<unsigned>(expected_k / 32) &&
               p.weights.source_identity_present &&
               supportedROCmNativeCodebook(p.weights.codebook_id) &&
               p.k_partitions > 0 && p.k_partitions <= static_cast<int>(p.weights.blocks_per_row);
    }

    bool isQ8ROCmProj(const ROCmRetainedQSAProjection &p) noexcept
    {
        return p.weights.codebook_id == 19u && !p.weights.mins && !p.weights.emins;
    }

    bool isQ6KROCmProj(const ROCmRetainedQSAProjection &p) noexcept
    {
        return p.weights.codebook_id == 8u && p.weights.scales && p.weights.mins && !p.weights.emins;
    }

    bool isQ5KROCmProj(const ROCmRetainedQSAProjection &p) noexcept
    {
        return p.weights.codebook_id == 7u && p.weights.scales && p.weights.mins && !p.weights.emins;
    }

    bool validROCmIndexerProj(const ROCmRetainedQSAIndexerProj &p, int expected_n, bool optional) noexcept
    {
        if (p.format == ROCmRetainedQSAIndexerFormat::Absent)
            return optional;
        if (p.n != expected_n)
            return false;
        if (p.format == ROCmRetainedQSAIndexerFormat::NativeQuantised)
            return validROCmProj(p.quantised, expected_n, static_cast<int>(kHidden), true);
        return p.floating_weights != nullptr && p.floating_output != nullptr;
    }

    bool isQ8OrFloatingROCmIndexer(const ROCmRetainedQSAIndexerProj &p) noexcept
    {
        return p.format != ROCmRetainedQSAIndexerFormat::NativeQuantised || isQ8ROCmProj(p.quantised);
    }

    bool isQ6KOrFloatingROCmIndexer(const ROCmRetainedQSAIndexerProj &p) noexcept
    {
        return p.format != ROCmRetainedQSAIndexerFormat::NativeQuantised || isQ6KROCmProj(p.quantised);
    }

    const void *selectQSAPreFunction(QSACodebookMode mode, bool compact) noexcept
    {
        switch (mode)
        {
        case QSACodebookMode::AllQ8:
            return compact
                ? reinterpret_cast<const void *>(&rocmRetainedQSAPreAttentionKernel<QSACodebookMode::AllQ8, true>)
                : reinterpret_cast<const void *>(&rocmRetainedQSAPreAttentionKernel<QSACodebookMode::AllQ8, false>);
        case QSACodebookMode::AllQ6K:
            return compact
                ? reinterpret_cast<const void *>(&rocmRetainedQSAPreAttentionKernel<QSACodebookMode::AllQ6K, true>)
                : reinterpret_cast<const void *>(&rocmRetainedQSAPreAttentionKernel<QSACodebookMode::AllQ6K, false>);
        case QSACodebookMode::GeneralAll19:
            return compact
                ? reinterpret_cast<const void *>(&rocmRetainedQSAPreAttentionKernel<QSACodebookMode::GeneralAll19, true>)
                : reinterpret_cast<const void *>(&rocmRetainedQSAPreAttentionKernel<QSACodebookMode::GeneralAll19, false>);
        }
        return nullptr;
    }

    bool qualifiesCompactQSAPre(
        const ROCmRetainedQSAPreInvocation &resolved, unsigned grid, std::size_t prefix_bytes) noexcept
    {
        if (grid <= 4u)
            return false;
        const auto &hc = resolved.prefix.hc;
        if (hc.down_weights.codebook_id != 19u || hc.down_weights.mins || hc.down_weights.emins ||
            hc.up.weights.codebook_id != 19u || hc.up.weights.mins || hc.up.weights.emins)
            return false;
        const unsigned words = static_cast<unsigned>(prefix_bytes >> 2);
        const unsigned total_parts = static_cast<unsigned>(hc.partitions);
        constexpr unsigned down_blocks = (4u * kHidden) / 32u; // 320
        const unsigned down_per = (total_parts == 16u)
            ? (down_blocks >> 4)
            : ((total_parts == 1u) ? down_blocks : (total_parts > 0u ? (down_blocks / total_parts) : 0u));
        const unsigned dn_gdim = grid - 4u;
        const unsigned max_pc_count = (16u * kLowRank + dn_gdim - 1u) / dn_gdim;
        const unsigned max_part_span = (max_pc_count / kLowRank) + 2u;
        const unsigned max_blk_cnt = (max_part_span > 16u ? 16u : max_part_span) * down_per;
        const bool down_ok = (total_parts == 16u) && (hc.down_partials != nullptr) &&
            (down_per * total_parts == down_blocks) &&
            (down_per * max_pc_count <= 2048u) &&
            (max_blk_cnt * 9u + down_per * max_pc_count <= words);
        const unsigned max_up_n = (kHidden + dn_gdim - 1u) / dn_gdim;
        const auto pub_id = hc.publication.rows.captureIdentity();
        const auto up_id = hc.up.rows.captureIdentity();
        const bool unified_m1_rows =
            (hc.norm.extent.rows == 1) &&
            (pub_id.count == hc.norm.extent.liveRows) &&
            (pub_id.count_capacity == 1) && (pub_id.first_physical_row == 0) &&
            (pub_id.physical_rows == 1) && (pub_id.repeats_per_row == 1) &&
            (up_id == pub_id);
        const bool up_ok = unified_m1_rows && (max_up_n <= 256u) && (words >= 84u * max_up_n) && (40u * max_up_n <= 2048u);
        const bool bf16_or_absent =
            (resolved.qsa_key.format == ROCmRetainedQSAIndexerFormat::BF16 ||
             resolved.qsa_key.format == ROCmRetainedQSAIndexerFormat::Absent) &&
            (resolved.qsa_query.format == ROCmRetainedQSAIndexerFormat::BF16 ||
             resolved.qsa_query.format == ROCmRetainedQSAIndexerFormat::Absent);
        const int max_kb = std::max({resolved.wq.k_partitions, resolved.wk.k_partitions, resolved.wv.k_partitions});
        const bool kb_ok = resolved.wq.k_partitions > 1 && resolved.wq.k_partitions <= 16 &&
                           resolved.wk.k_partitions > 1 && resolved.wk.k_partitions <= 16 &&
                           resolved.wv.k_partitions > 1 && resolved.wv.k_partitions <= 16 &&
                           resolved.wq.weights.n > 0 && resolved.wk.weights.n > 0 && resolved.wv.weights.n > 0 &&
                           words >= (kHidden >> 5) + static_cast<unsigned>(max_kb);
        return down_ok && up_ok && bf16_or_absent && kb_ok && (words >= kHidden);
    }
} // namespace

std::size_t retainedROCmQSAScratchBytes() noexcept
{
    return kTotalScratchBytes;
}

hipError_t prepareROCmRetainedQSAPreAttention(
    const ROCmRetainedQSAPreInvocation &invocation,
    int device,
    ROCmRetainedQSAPreAdmission &admission)
{
    ROCmRetainedQSAPreInvocation resolved = invocation;
    auto &prefix = resolved.prefix;
    auto &hc = prefix.hc;
    if (!resolved.scratch || resolved.scratch_bytes < retainedROCmQSAScratchBytes() ||
        (reinterpret_cast<std::uintptr_t>(resolved.scratch) & 15u) != 0u ||
        hc.norm.hidden != kHidden || !hc.norm.gain || !hc.norm.output ||
        !hc.mixed || !hc.raw_down || !hc.down_partials || !hc.norm.input ||
        (static_cast<bool>(hc.injection.weights) != static_cast<bool>(hc.injection.output)) ||
        !validROCmHCMatrix(hc.down_weights, static_cast<int>(kLowRank), static_cast<int>(4u * kHidden)) ||
        !validROCmHCMatrix(hc.up.weights, static_cast<int>(4u * kHidden), static_cast<int>(kLowRank)) ||
        hc.norm.extent.rows != 1 || hc.up.rows.physicalRows() != 1 || hc.up.rows.capacity() != 1 ||
        hc.norm.extent.liveRows != hc.up.rows.countOwner() ||
        hc.up.quantizer != Q8ResidualQuantizerPolicy::ROCmFiniteHalfNativeReciprocal ||
        prefix.output_demand.bits())
        return hipErrorInvalidValue;

    if (resolved.local_q_heads < 1 ||
        static_cast<unsigned>(resolved.local_q_heads) > kMaxROCmRetainedQSAQHeads ||
        resolved.local_kv_heads < 1 ||
        static_cast<unsigned>(resolved.local_kv_heads) > kMaxROCmRetainedQSAKVHeads ||
        resolved.rotary_dim <= 0 || resolved.rotary_dim > 256 || (resolved.rotary_dim & 7) != 0 ||
        !resolved.Q || !resolved.fa_gate ||
        !resolved.position_ids_device || !resolved.d_ring_head || !resolved.d_cached_tokens ||
        resolved.kv_token_capacity <= 0 ||
        !resolved.kv_keys_data || !resolved.kv_values_data ||
        resolved.kv_token_stride_bytes == 0 || resolved.kv_head_stride_bytes == 0 ||
        (resolved.kv_is_q8_1 &&
         (!llaminar2::kv_hadamard::isValidKVHadamardBasisForGeometry(
              resolved.kv_k_hadamard_basis, 256, resolved.rotary_dim) ||
          !llaminar2::kv_hadamard::isValidKVHadamardBasisForGeometry(
              resolved.kv_v_hadamard_basis, 256, 0))) ||
        !resolved.replay_out || !resolved.row_params_out ||
        !validROCmProj(resolved.wq, resolved.local_q_heads * 512, static_cast<int>(kHidden), false) ||
        !validROCmProj(resolved.wk, resolved.local_kv_heads * 256, static_cast<int>(kHidden), true) ||
        !validROCmProj(resolved.wv, resolved.local_kv_heads * 256, static_cast<int>(kHidden), true) ||
        !validROCmIndexerProj(resolved.qsa_key, 128, false) ||
        !validROCmIndexerProj(resolved.qsa_query, 512, true))
        return hipErrorInvalidValue;
    if (resolved.has_no_ranking_indexer)
    {
        const auto &idx = resolved.indexer;
        if (idx.query_demand != llaminar2::qwen4exp::QwenSparseQueryDemand::ProvenNoRanking ||
            idx.row_capacity != 1 || idx.transaction_prior != nullptr ||
            !idx.replay || !idx.raw_keys || !idx.partial_keys || !idx.pooled_keys ||
            !idx.key_norm || !idx.selected || !idx.selected_count ||
            (idx.pooled_keys_q8 &&
             reinterpret_cast<std::uintptr_t>(idx.pooled_keys_q8) %
                 alignof(llaminar2::qwen4exp::QwenSparsePoolQ8Record) != 0) ||
            idx.block_capacity <= 0 || idx.rotary_dim <= 0 || idx.rotary_dim > 128 || (idx.rotary_dim & 1) != 0)
            return hipErrorInvalidValue;
    }

    const auto qsaProjSpec = [](const ROCmRetainedQSAProjection &p) noexcept -> std::uint8_t {
        if (isQ8ROCmProj(p)) return 19u;
        if (isQ6KROCmProj(p)) return 8u;
        return 0xFFu;
    };
    const QSACodebookMode cb_mode = selectQSAPreCodebookMode(
        qsaProjSpec(resolved.wq),
        qsaProjSpec(resolved.wk),
        qsaProjSpec(resolved.wv),
        isQ8OrFloatingROCmIndexer(resolved.qsa_key) && isQ8OrFloatingROCmIndexer(resolved.qsa_query),
        isQ6KOrFloatingROCmIndexer(resolved.qsa_key) && isQ6KOrFloatingROCmIndexer(resolved.qsa_query));
    if (isQSAPreCompatCodebookMode(cb_mode))
    {
        LOG_WARN("[ROCmRetainedQSA] Slow compatibility-layer Pre-Attention codebook dispatch on ROCm:"
                 << device << " (wq/wk/wv=" << int(resolved.wq.weights.codebook_id) << "/"
                 << int(resolved.wk.weights.codebook_id) << "/" << int(resolved.wv.weights.codebook_id)
                 << "). Add a specialized QSA Pre-Attention mode for production models.");
        PerfStatsCollector::Tags tags;
        tags.emplace("codebooks",
            std::to_string(int(resolved.wq.weights.codebook_id)) + "/" +
            std::to_string(int(resolved.wk.weights.codebook_id)) + "/" +
            std::to_string(int(resolved.wv.weights.codebook_id)));
        PerfStatsCollector::addCounter(
            "forward_graph", "rocm_qsa_compat_codebook_dispatches", 1.0, "prepare_pre",
            "ROCm:" + std::to_string(device), std::move(tags));
    }
    const void *fn = selectQSAPreFunction(cb_mode, false);
    if (!fn)
        return hipErrorInvalidValue;

    NativeEmbeddingIQTables iq_tables{};
    if (cb_mode == QSACodebookMode::GeneralAll19 && !rocmNativeEmbeddingIQTableView(device, &iq_tables))
        return hipErrorInvalidDevice;

    int current = -1;
    auto err = hipGetDevice(&current);
    if (err != hipSuccess)
        return err;
    if (current != device)
        return hipErrorInvalidDevice;
    const auto &hw = rocmHardwareMetadata().at(device);
    if (hw.compute_units <= 0 || hw.native_wave_width != 64 ||
        hw.lds_per_block <= sizeof(ROCmQSAPreShared))
        return hipErrorInvalidDevice;

    try
    {
        resolvePersistentHCReadPolicy(prefix.hc, prefix.output_demand);
    }
    catch (...)
    {
        return hipErrorInvalidValue;
    }
    prefix.barrier_state = reinterpret_cast<std::uint32_t *>(resolved.scratch);
    const std::size_t kMinPreDynBytes = 32768u;
    const std::size_t max_dyn = std::max<std::size_t>(
        fullNativeHCFFNPrefixDynamicBytes(prefix, 1),
        std::max<std::size_t>(kMaxKPartitions * 32u * sizeof(float), kMinPreDynBytes));
    if (!max_dyn || max_dyn > 32768u || (max_dyn & 15u) ||
        max_dyn + sizeof(ROCmQSAPreShared) > hw.lds_per_block)
        return hipErrorInvalidConfiguration;

    const unsigned cus = static_cast<unsigned>(hw.compute_units);
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        (resolved.reserve_coresidency && cus > 4u) ? 4u : 0u);
    std::optional<NativeCooperativeKernelAdmission> native;
    try
    {
        native.emplace(NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>::prepare(
            DeviceId::rocm(device), fn, kThreads, max_dyn, 1u,
            NativeResidentLaunchPolicy::Ordinary, co_residency));
    }
    catch (...)
    {
        return hipErrorInvalidConfiguration;
    }
    unsigned grid = std::max(1u, std::min(native->maximumGrid(), native->availableProcessors()));
    std::size_t prefix_bytes = std::max<std::size_t>(
        fullNativeHCFFNPrefixDynamicBytes(prefix, grid),
        std::max<std::size_t>(kMaxKPartitions * 32u * sizeof(float), kMinPreDynBytes));
    if (!prefix_bytes || prefix_bytes > max_dyn || (prefix_bytes & 15u))
        return hipErrorInvalidConfiguration;

    // Upgrade to geometry-qualified L1I-compact QSA Pre-Attention kernel (~32 KB .text).
    if (qualifiesCompactQSAPre(resolved, grid, prefix_bytes))
    {
        if (const void *compact_fn = selectQSAPreFunction(cb_mode, true))
        {
            try
            {
                auto compact_native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>::prepare(
                    DeviceId::rocm(device), compact_fn, kThreads, max_dyn, 1u,
                    NativeResidentLaunchPolicy::Ordinary, co_residency);
                const unsigned compact_grid =
                    std::max(1u, std::min(compact_native.maximumGrid(), compact_native.availableProcessors()));
                const std::size_t compact_bytes = std::max<std::size_t>(
                    fullNativeHCFFNPrefixDynamicBytes(prefix, compact_grid),
                    std::max<std::size_t>(kMaxKPartitions * 32u * sizeof(float), kMinPreDynBytes));
                if (compact_bytes && compact_bytes <= max_dyn && !(compact_bytes & 15u) &&
                    qualifiesCompactQSAPre(resolved, compact_grid, compact_bytes))
                {
                    fn = compact_fn;
                    grid = compact_grid;
                    prefix_bytes = compact_bytes;
                }
            }
            catch (...)
            {
                // Keep general entry point if compact admission declines.
            }
        }
    }
    prefix.hc.resident_grid = grid;

    admission = {resolved, fn, device, grid, static_cast<unsigned>(prefix_bytes), iq_tables};
    return hipSuccess;
}

hipError_t launchROCmRetainedQSAPreAttention(
    const ROCmRetainedQSAPreAdmission &admission,
    hipStream_t stream) noexcept
{
    if (reinterpret_cast<std::uintptr_t>(stream) <= 2u || !admission.function ||
        !admission.grid || !admission.dynamic_shared_bytes)
        return hipErrorInvalidValue;
    auto inv = admission.invocation;
    unsigned prefix_bytes = admission.dynamic_shared_bytes;
    auto iq_tables = admission.iq_tables;
    void *argv[] = {&inv, &prefix_bytes, &iq_tables};
    return hipLaunchKernel(admission.function, dim3(admission.grid), dim3(kThreads), argv, prefix_bytes, stream);
}

hipError_t prepareROCmRetainedQSAPostAttention(
    const ROCmRetainedQSAPostInvocation &invocation,
    int device,
    ROCmRetainedQSAPostAdmission &admission)
{
    const auto &a = invocation.attention;
    const bool valid_arith =
        (a.arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals ||
         a.arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33 ||
         (a.arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::FixedFP32 &&
          a.kv.keys.codec == TensorType::Q8_1 && a.kv.values.codec == TensorType::Q8_1));
    if (a.row_capacity != 1 || a.query_heads < 1 ||
        static_cast<unsigned>(a.query_heads) > kMaxROCmRetainedQSAQHeads ||
        !valid_arith ||
        !a.replay || !a.selected_count || !a.gpu_partials || !a.output ||
        !invocation.fa_gate ||
        !validROCmProj(invocation.wo, static_cast<int>(kHidden), a.query_heads * 256, true) ||
        !invocation.scratch || invocation.scratch_bytes < retainedROCmQSAScratchBytes() ||
        (reinterpret_cast<std::uintptr_t>(invocation.scratch) & 15u) != 0u)
        return hipErrorInvalidValue;
    const bool parts33 =
        a.arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33;
    const std::uint8_t wo_spec = isQ8ROCmProj(invocation.wo)
        ? 19u
        : (isQ6KROCmProj(invocation.wo) ? 8u : (isQ5KROCmProj(invocation.wo) ? 7u : 0xFFu));
    const QSAPostCodebookMode post_mode = selectQSAPostCodebookMode(wo_spec);
    if (isQSAPostCompatCodebookMode(post_mode))
    {
        LOG_WARN("[ROCmRetainedQSA] Slow compatibility-layer Post-Attention codebook dispatch on ROCm:"
                 << device << " (wo=" << int(invocation.wo.weights.codebook_id)
                 << "). Add a specialized QSA Post-Attention mode for production models.");
        PerfStatsCollector::Tags tags;
        tags.emplace("codebook", std::to_string(int(invocation.wo.weights.codebook_id)));
        PerfStatsCollector::addCounter(
            "forward_graph", "rocm_qsa_compat_codebook_dispatches", 1.0, "prepare_post",
            "ROCm:" + std::to_string(device), std::move(tags));
    }
    const void *fn = nullptr;
    if (parts33)
    {
        switch (post_mode)
        {
        case QSAPostCodebookMode::Q8:
            fn = reinterpret_cast<const void *>(&rocmRetainedQSAPostAttentionKernel<33, QSAPostCodebookMode::Q8>);
            break;
        case QSAPostCodebookMode::Q6K:
            fn = reinterpret_cast<const void *>(&rocmRetainedQSAPostAttentionKernel<33, QSAPostCodebookMode::Q6K>);
            break;
        case QSAPostCodebookMode::Q5K:
            fn = reinterpret_cast<const void *>(&rocmRetainedQSAPostAttentionKernel<33, QSAPostCodebookMode::Q5K>);
            break;
        case QSAPostCodebookMode::GeneralAll19:
            fn = reinterpret_cast<const void *>(&rocmRetainedQSAPostAttentionKernel<33, QSAPostCodebookMode::GeneralAll19>);
            break;
        }
    }
    else
    {
        switch (post_mode)
        {
        case QSAPostCodebookMode::Q8:
            fn = reinterpret_cast<const void *>(&rocmRetainedQSAPostAttentionKernel<8, QSAPostCodebookMode::Q8>);
            break;
        case QSAPostCodebookMode::Q6K:
            fn = reinterpret_cast<const void *>(&rocmRetainedQSAPostAttentionKernel<8, QSAPostCodebookMode::Q6K>);
            break;
        case QSAPostCodebookMode::Q5K:
            fn = reinterpret_cast<const void *>(&rocmRetainedQSAPostAttentionKernel<8, QSAPostCodebookMode::Q5K>);
            break;
        case QSAPostCodebookMode::GeneralAll19:
            fn = reinterpret_cast<const void *>(&rocmRetainedQSAPostAttentionKernel<8, QSAPostCodebookMode::GeneralAll19>);
            break;
        }
    }

    NativeEmbeddingIQTables iq_tables{};
    if (post_mode == QSAPostCodebookMode::GeneralAll19 && !rocmNativeEmbeddingIQTableView(device, &iq_tables))
        return hipErrorInvalidDevice;

    int current = -1;
    auto err = hipGetDevice(&current);
    if (err != hipSuccess)
        return err;
    if (current != device)
        return hipErrorInvalidDevice;
    const auto &hw = rocmHardwareMetadata().at(device);
    const std::size_t dyn_bytes = kPostDynamicBytes;
    if (hw.compute_units <= 0 || hw.native_wave_width != 64 ||
        hw.lds_per_block <= sizeof(ROCmQSAPostShared) + dyn_bytes)
        return hipErrorInvalidDevice;

    const unsigned cus = static_cast<unsigned>(hw.compute_units);
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        (invocation.reserve_coresidency && cus > 4u) ? 4u : 0u);
    std::optional<NativeCooperativeKernelAdmission> native;
    try
    {
        native.emplace(NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>::prepare(
            DeviceId::rocm(device), fn, kThreads, dyn_bytes, 1u,
            NativeResidentLaunchPolicy::Ordinary, co_residency));
    }
    catch (...)
    {
        return hipErrorInvalidConfiguration;
    }
    const unsigned grid = std::max(1u, std::min(native->maximumGrid(), native->availableProcessors()));
    admission = {invocation, fn, device, grid, static_cast<unsigned>(dyn_bytes), iq_tables};
    return hipSuccess;
}

hipError_t launchROCmRetainedQSAPostAttention(
    const ROCmRetainedQSAPostAdmission &admission,
    hipStream_t stream) noexcept
{
    if (reinterpret_cast<std::uintptr_t>(stream) <= 2u || !admission.function ||
        !admission.grid || !admission.dynamic_shared_bytes)
        return hipErrorInvalidValue;
    auto inv = admission.invocation;
    auto iq_tables = admission.iq_tables;
    void *argv[] = {&inv, &iq_tables};
    return hipLaunchKernel(
        admission.function, dim3(admission.grid), dim3(kThreads), argv,
        admission.dynamic_shared_bytes, stream);
}
} // namespace llaminar2::rocm::retained_qsa
