/**
 * @file ROCmGroupedVerifierCommon.cuh
 * @brief Shared 0-ULP serial-row-equivalent building blocks for ROCm grouped MTP
 *        verifier persistent megakernels (GDN, QSA, HCFFN).
 *
 * Every projection preserves exact serial-M1 ascending split-K partition counts
 * and round-to-nearest accumulation order (Rule #17) while delivering hardware-optimal
 * gfx906/gfx1100 throughput (0B memory register spills, 2-in-flight `address_space(1)`
 * software pipelining, CTA-parallel split-K HC_Down, 320-CTA HC_Up, multi-row weight
 * reuse across all floating projections, and complete 19-codebook coverage).
 */
#pragma once

#include <hip/hip_runtime_api.h>
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/NativeEmbeddingIQTables.h"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/common/ROCmWorkgroupJoin.h"
#include "kernels/rocm/gemm/ROCmSmallNFP32ProjectionBody.hip.inc"
#include "kernels/rocm/ops/ROCmSwiGLUDecodeEquivalentMath.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillUniversalCodebook.cuh"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierFastCodebook.cuh"
#endif

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier
{
    inline constexpr int kThreads = 256;
    inline constexpr int kMaxRows = 16;
    inline constexpr int kTileRows = 8;
    inline constexpr int kMaxSplitKDown = 32;
    inline constexpr unsigned kMaxBarrierPhases = 16u;
    inline constexpr std::size_t kBarrierWordsPerPhase = 4u;
    inline constexpr std::size_t kBarrierBytes = 512u;
    inline constexpr std::uint32_t kROCmGDNLeafSuppressedMagic = 0x4C535550u; ///< "LSUP": authenticated leaf-checkpoint suppression tag

    /**
     * @brief Compact parent-indexed prefix-tree metadata for unified chain & tree MTP verification.
     *
     * When `has_tree_metadata == 0` (or the invocation pointer is null), kernels execute the
     * default linear chain (`parent_row[r] = r - 1`, `logical_depth[r] = r`,
     * `ancestor_mask[r] = (1u << (r + 1)) - 1u`, `is_leaf_mask = 1u << (live - 1)`).
     * When `has_tree_metadata != 0`, rows `0..live-1` are ordered topologically (`parent_row[r] < r`)
     * with root children having `parent_row[r] == -1`.
     */
    struct VerifierPrefixTreeMetadata
    {
        std::int8_t parent_row[kMaxRows] = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
        std::uint8_t logical_depth[kMaxRows] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        std::uint16_t ancestor_mask[kMaxRows] = {
            0x0001u, 0x0003u, 0x0007u, 0x000Fu, 0x001Fu, 0x003Fu, 0x007Fu, 0x00FFu,
            0x01FFu, 0x03FFu, 0x07FFu, 0x0FFFu, 0x1FFFu, 0x3FFFu, 0x7FFFu, 0xFFFFu};
        std::uint16_t is_leaf_mask = 0u; ///< 0 => derive chain leaf `1u << (live - 1)`.
        std::uint8_t has_tree_metadata = 0u; ///< 0 => chain fast path; non-zero => general prefix tree.
        std::uint8_t reserved = 0u;
    };

    /** @brief Weight encoding for one grouped verifier projection operand. */
    enum class WeightEncoding : std::uint8_t
    {
        Absent = 0,
        NativeQuantised,
        FP16,
        BF16,
        FP32,
    };

    /** @brief Immutable prepared projection operand sealed before capture. */
    struct VerifierMatrixOperand
    {
        WeightEncoding encoding = WeightEncoding::Absent;
        DeviceNativeQuantisedMatrixDesc quantised{};
        const void *floating_weights = nullptr; ///< Row-major [n, k] for FP16/BF16/FP32.
        int n = 0;
        int k = 0;
        int k_partitions = 1; ///< Exact serial-M1 split-K partition count.
        bool fp16_rne_activation = false; ///< True for GDN alpha/beta FP16RNE projections.
    };

    /** @brief Align byte offset up to a 64-byte cacheline boundary. */
    inline constexpr std::size_t align64(std::size_t n) noexcept
    {
        return (n + 63u) & ~std::size_t(63u);
    }

    /** @brief Check whether a codebook ID is supported by the universal 19-codebook decoder. */
    inline constexpr bool isSupportedNativeCodebook(int cb) noexcept
    {
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 ||
               cb == kNativeQuantisedIQ4XSSourceScaleCodebook ||
               cb == kNativeQuantisedMXFP4Codebook ||
               cb == kNativeQuantisedQ2_0Codebook;
    }

    /** @brief Shared HC prefix invocation operands (common to GDN, QSA, and HCFFN). */
    struct VerifierHCPrefixArgs
    {
        bool has_previous_write = false;
        const float *prev_write_residual = nullptr; ///< [M, 4H]
        const float *prev_write_block = nullptr;    ///< [M, H]
        const float *prev_write_gates = nullptr;    ///< [M, 4]
        float *trunk_out = nullptr;                 ///< [M, 4H] (input when !has_previous_write)
        const float *norm_gain = nullptr;           ///< [4H]
        float *normalized_out = nullptr;            ///< [M, 4H]
        VerifierMatrixOperand injection{};          ///< Optional [4, 4H]
        float *injection_out = nullptr;             ///< [M, 4]
        VerifierMatrixOperand hc_down{};            ///< [R, 4H] NativeQuantised
        float *raw_down_out = nullptr;              ///< [M, R]
        float *activated_down_out = nullptr;        ///< [M, R]
        VerifierMatrixOperand hc_up{};              ///< [4H, R] NativeQuantised (TwoTermQ8)
        float *read_logits_out = nullptr;           ///< [M, 4H]
        float *mixed_out = nullptr;                 ///< [M, H]
        int hidden = 2560;
        int low_rank = 320;
        float hc_eps = 1e-6f;
        bool optional_read_logits_omittable = false;
        bool two_term_up = true;
    };

    /** @brief Compute scratch bytes for barrier + HC prefix + split-K HC_Down partials + mixed Q8 bank. */
    inline constexpr std::size_t hcPrefixScratchBytes(
        int row_cap, int hidden, int low_rank) noexcept
    {
        const std::size_t m = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t h = static_cast<std::size_t>(hidden);
        const std::size_t r = static_cast<std::size_t>(low_rank);
        std::size_t off = align64(kBarrierBytes);
        off += align64(m * 4u * h * sizeof(std::int8_t));         // norm_q8
        off += align64(m * ((4u * h) / 32u) * 8u);                // norm_meta (float2)
        off += align64(m * r * sizeof(std::int8_t));              // down_p
        off += align64(m * (r / 32u) * 8u);                       // down_p_meta
        off += align64(m * r * sizeof(std::int8_t));              // down_r
        off += align64(m * (r / 32u) * 8u);                       // down_r_meta
        off += align64(m * h * sizeof(std::int8_t));              // mixed_q8
        off += align64(m * (h / 32u) * 8u);                       // mixed_meta
        const std::size_t splitk_bytes = static_cast<std::size_t>(kMaxSplitKDown) * m * r * sizeof(float);
        const std::size_t mixed_h2_bytes = m * (h / 2u) * sizeof(std::uint32_t);
        off += align64(splitk_bytes > mixed_h2_bytes ? splitk_bytes : mixed_h2_bytes); // hc_down_partials / mixed_h2
        return off;
    }

#if defined(__HIPCC__)
    /**
     * @brief Compact HC scratch descriptor storing single base pointer + 32-bit geometry.
     *
     * Every HC scratch bank offset is bounded well below 16 MiB (max M=16, H<=8192, R<=1024),
     * so deriving offsets purely in 32-bit unsigned arithmetic keeps live SGPR count minimal
     * (0B spills even on IQ2_S) while completely avoiding 64-bit cross-phase SGPR live ranges.
     */
    struct VerifierHCScratch
    {
        std::uint8_t *raw = nullptr;
        std::uint32_t *bar = nullptr;
        std::int8_t *mixed_q8 = nullptr;
        float2 *mixed_meta = nullptr;
        std::uint32_t row_cap = 1u;
        std::uint32_t hidden = 2560u;
        std::uint32_t low_rank = 320u;

        __device__ __forceinline__ static std::uint32_t a64(std::uint32_t n) noexcept
        {
            return (n + 63u) & ~63u;
        }
        __device__ __forceinline__ std::int8_t *normQ8() const noexcept
        {
            return reinterpret_cast<std::int8_t *>(raw + static_cast<std::uint32_t>(align64(kBarrierBytes)));
        }
        __device__ __forceinline__ float2 *normMeta() const noexcept
        {
            return reinterpret_cast<float2 *>(
                raw + static_cast<std::uint32_t>(align64(kBarrierBytes)) + a64(row_cap * 4u * hidden));
        }
        __device__ __forceinline__ std::uint32_t downPBase() const noexcept
        {
            return static_cast<std::uint32_t>(align64(kBarrierBytes)) +
                   a64(row_cap * 4u * hidden) +
                   a64(row_cap * ((4u * hidden) >> 5u) * 8u);
        }
        __device__ __forceinline__ std::int8_t *downP() const noexcept
        {
            return reinterpret_cast<std::int8_t *>(raw + downPBase());
        }
        __device__ __forceinline__ float2 *downPMeta() const noexcept
        {
            return reinterpret_cast<float2 *>(raw + downPBase() + a64(row_cap * low_rank));
        }
        __device__ __forceinline__ std::int8_t *downR() const noexcept
        {
            return reinterpret_cast<std::int8_t *>(
                raw + downPBase() + a64(row_cap * low_rank) + a64(row_cap * (low_rank >> 5u) * 8u));
        }
        __device__ __forceinline__ float2 *downRMeta() const noexcept
        {
            return reinterpret_cast<float2 *>(
                raw + downPBase() + 2u * a64(row_cap * low_rank) + a64(row_cap * (low_rank >> 5u) * 8u));
        }
        __device__ __forceinline__ float *hcDownPartials() const noexcept
        {
            const std::uint32_t off =
                downPBase() +
                2u * a64(row_cap * low_rank) +
                2u * a64(row_cap * (low_rank >> 5u) * 8u) +
                a64(row_cap * hidden) +
                a64(row_cap * (hidden >> 5u) * 8u);
            return reinterpret_cast<float *>(raw + off);
        }
        /** @brief Overlaid half2-packed mixed activations (reuses dead hcDownPartials after Phase 2c). */
        __device__ __forceinline__ std::uint32_t *mixedHalf2() const noexcept
        {
            return reinterpret_cast<std::uint32_t *>(hcDownPartials());
        }
    };

    /** @brief Bind HC prefix scratch base inside a pre-bound workspace bank. */
    __device__ __forceinline__ VerifierHCScratch bindHCScratch(
        void *scratch_base, int row_cap, int hidden, int low_rank, std::size_t &tail_off) noexcept
    {
        auto *raw = static_cast<std::uint8_t *>(scratch_base);
        const std::uint32_t m = static_cast<std::uint32_t>(
            __builtin_amdgcn_readfirstlane(row_cap > 0 ? row_cap : 1));
        const std::uint32_t h = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(hidden));
        const std::uint32_t r = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(low_rank));
        VerifierHCScratch s{};
        s.raw = raw;
        s.row_cap = m;
        s.hidden = h;
        s.low_rank = r;
        s.bar = reinterpret_cast<std::uint32_t *>(raw);
        std::uint32_t off = static_cast<std::uint32_t>(align64(kBarrierBytes));
        off += VerifierHCScratch::a64(m * 4u * h);
        off += VerifierHCScratch::a64(m * ((4u * h) >> 5u) * 8u);
        off += 2u * VerifierHCScratch::a64(m * r) + 2u * VerifierHCScratch::a64(m * (r >> 5u) * 8u);
        s.mixed_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += VerifierHCScratch::a64(m * h);
        s.mixed_meta = reinterpret_cast<float2 *>(raw + off);
        off += VerifierHCScratch::a64(m * (h >> 5u) * 8u);
        const std::uint32_t splitk_bytes = static_cast<std::uint32_t>(kMaxSplitKDown) * m * r * 4u;
        const std::uint32_t mixed_h2_bytes = m * (h >> 1u) * 4u;
        off += VerifierHCScratch::a64(splitk_bytes > mixed_h2_bytes ? splitk_bytes : mixed_h2_bytes);
        tail_off = static_cast<std::size_t>(off);
        return s;
    }

    /**
     * @brief Persistent cooperative generation-counter grid barrier with optional VMEM drain.
     *
     * Exact kStride=65536 low-16-bit self-zeroing protocol shared with ROCmRetainedPrefillHCFFN.
     * Pass `drain_vm = false` only for CTAs that issued read-only prefetches and wrote zero
     * global memory since the previous barrier.
     */
    __device__ __forceinline__ void gridBarrierEx(
        std::uint32_t *bar, unsigned grid_size, unsigned &phase, bool drain_vm) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        static constexpr unsigned kStride = 65536u;
        static constexpr unsigned kMask = kStride - 1u;
        const unsigned members = __builtin_amdgcn_readfirstlane(grid_size);
        if (members <= 1u)
        {
            __syncthreads();
            ++phase;
            return;
        }
        const unsigned slot = __builtin_amdgcn_readfirstlane(phase & (kMaxBarrierPhases - 1u));
        const unsigned bid0 = __builtin_amdgcn_readfirstlane(blockIdx.x);
        auto *counter = bar + slot * kBarrierWordsPerPhase;
#if defined(__GFX9__)
        if (drain_vm)
            __asm__ volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        else
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (__builtin_amdgcn_readfirstlane(threadIdx.x) < 64u)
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
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#else
        (void)drain_vm;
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
        ++phase;
#else
        (void)bar;
        (void)grid_size;
        (void)drain_vm;
        ++phase;
#endif
    }

    __device__ __forceinline__ void gridBarrier(
        std::uint32_t *bar, unsigned grid_size, unsigned &phase) noexcept
    {
        gridBarrierEx(bar, grid_size, phase, true);
    }

    /** @brief Exact even/odd lane pair sum using 1-cycle GFX906 DPP quad_perm:[1,0,3,2]. */
    __device__ __forceinline__ int pairSumXor1(int x) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
        return x + __builtin_amdgcn_mov_dpp(x, 0xb1, 0xf, 0xf, true);
#else
        return x + __shfl_xor(x, 1, 64);
#endif
    }

    /** @brief Canonical 2-insn hardware half Q8 scale (0-ULP bit-identical to q8Scale on GFX9/11!). */
    __device__ __forceinline__ float fastCanonicalQ8Scale(float maximum) noexcept
    {
        return device_q8_activation_contract::publishPositiveFiniteHalfScale(
            device_q8_activation_contract::boundedScale(maximum));
    }

    /** @brief Exhaustively 0-ULP HC read branch update skipping v_div_scale on the hot path. */
    __device__ __forceinline__ float appendReadBranch0ULP(float sum, float logit, float normalized) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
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
#else
        return qwen4exp::branch_norm_native::appendReadBranch(sum, logit, normalized);
#endif
    }

    /** @brief Exact 0-ULP width-8 x 4-element (=32) SingleQ8 block quantizer with direct 4B store. */
    __device__ __forceinline__ void quantizeQuad8LaneExact(
        float4 v,
        std::int8_t *dst_q8_quad,
        float2 *dst_meta,
        std::size_t blk_off,
        int lane8) noexcept
    {
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.z)), fmaxf(fabsf(v.y), fabsf(v.w)));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
        float r;
        __asm__ volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
            "v_max_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
            : "=&v"(r) : "v"(m));
        m = r;
#else
        m = fmaxf(m, __shfl_xor(m, 4, 8));
        m = fmaxf(m, __shfl_xor(m, 2, 8));
        m = fmaxf(m, __shfl_xor(m, 1, 8));
#endif
        const float scale = fastCanonicalQ8Scale(m);
        const float inv = 1.0f / scale;
        const int q0 = rocm::decode_equivalent::quantizeQ8(v.x, inv);
        const int q1 = rocm::decode_equivalent::quantizeQ8(v.y, inv);
        const int q2 = rocm::decode_equivalent::quantizeQ8(v.z, inv);
        const int q3 = rocm::decode_equivalent::quantizeQ8(v.w, inv);
        const unsigned packed =
            (static_cast<unsigned>(q0) & 0xFFu) |
            ((static_cast<unsigned>(q1) & 0xFFu) << 8u) |
            ((static_cast<unsigned>(q2) & 0xFFu) << 16u) |
            ((static_cast<unsigned>(q3) & 0xFFu) << 24u);
        *reinterpret_cast<unsigned *>(dst_q8_quad) = packed;
        int sum = (q0 + q1) + (q2 + q3);
        sum += __shfl_xor(sum, 4, 8);
        sum += __shfl_xor(sum, 2, 8);
        sum += __shfl_xor(sum, 1, 8);
        if (lane8 == 0)
            dst_meta[blk_off] = make_float2(scale, static_cast<float>(sum));
    }

    /** @brief Read clamped live verifier row count uniformly into an SGPR. */
    __device__ __forceinline__ int readLiveRows(const std::int32_t *live_rows, int row_capacity) noexcept
    {
        int live = row_capacity;
        if (live_rows)
            live = __builtin_amdgcn_readfirstlane(*live_rows);
        if (live < 0 || live > row_capacity)
            __builtin_trap();
        return live;
    }

    /** @brief Exact 0-ULP width-32 SingleQ8 block quantizer producing codes, scale, and exact int32 sum32. */
    template <bool DeterministicMoEReciprocal = false>
    __device__ __forceinline__ void quantizeBlock32Exact(
        float val,
        std::int8_t *dst_q8,
        float2 *dst_meta,
        std::size_t elem_off,
        std::size_t blk_off) noexcept
    {
        float maximum = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            maximum = fmaxf(maximum, __shfl_xor(maximum, mask, 32));
        const float scale = fastCanonicalQ8Scale(maximum);
        int q;
        if constexpr (DeterministicMoEReciprocal)
        {
            q = rocm::decode_equivalent::quantizeQ8FromScale(val, scale);
        }
        else
        {
            const float inv = 1.0f / scale;
            q = rocm::decode_equivalent::quantizeQ8(val, inv);
        }
        // Coalesced 4-byte packed int8 store across consecutive lanes (elem_off is 32-byte aligned per subgroup).
        const unsigned q0 = static_cast<unsigned>(q) & 0xFFu;
        const unsigned q1 = static_cast<unsigned>(__shfl_xor(q, 1, 32)) & 0xFFu;
        const unsigned q2 = static_cast<unsigned>(__shfl_xor(q, 2, 32)) & 0xFFu;
        const unsigned q3 = static_cast<unsigned>(__shfl_xor(q, 3, 32)) & 0xFFu;
        if ((threadIdx.x & 3u) == 0u)
        {
            const unsigned packed = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
            *reinterpret_cast<unsigned *>(dst_q8 + elem_off) = packed;
        }
        int sum = q;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            sum += __shfl_xor(sum, mask, 32);
        if ((threadIdx.x & 31u) == 0u)
            dst_meta[blk_off] = make_float2(scale, static_cast<float>(sum));
    }

    /** @brief Universal 19-codebook decoder (used for FixedCB < 0 or non-fast codebooks). */
    template <int FixedCB = -1, bool NT = false, bool UniformDesc = true>
    __device__ __forceinline__ prefill_universal::UniversalDecodedBlock decodeVerifierBlock(
        rocm_q8_residual::NativeDecoder &decoder,
        const DeviceNativeQuantisedMatrixDesc &desc,
        std::uint32_t block,
        std::uint32_t col,
        std::uint32_t n) noexcept
    {
        if constexpr (FixedCB >= 0)
        {
            const std::uint32_t u_n = __builtin_amdgcn_readfirstlane(n);
            const std::size_t linear =
                static_cast<std::size_t>(block) * static_cast<std::size_t>(u_n) +
                static_cast<std::size_t>(col);
            const auto rmeta = prefill_universal::resolveUniversalMetadata<UniformDesc>(
                decoder, desc, linear, block, col, u_n);
            const std::uint8_t *pay_base =
                UniformDesc ? prefill_universal::readfirstlanePtrUniversal(desc.payload) : desc.payload;
            constexpr std::size_t pb =
                rocm_q8_residual::NativeDecoder::CodebookTraits<FixedCB>::payload_bytes;
            return prefill_universal::decodeUniversalPayload<FixedCB, NT>(
                decoder, pay_base + linear * pb, rmeta);
        }
        else
        {
            return prefill_universal::decodeUniversalWeightBlock<NT, UniformDesc>(
                decoder, desc, block, col, n);
        }
    }

    /** @brief Default row-major store epilogue for multi-row projections. */
    struct DirectRowMajorStore
    {
        float *out = nullptr;
        int stride = 0;
        __device__ __forceinline__ void operator()(int row, int col, float val) const noexcept
        {
            out[static_cast<std::size_t>(row) * static_cast<std::size_t>(stride) + static_cast<std::size_t>(col)] = val;
        }
    };

    /**
     * @brief Exact 0-ULP batch-loaded ascending `device_fp32_contract::add` fold.
     *
     * Issues up to 8 (or 4) memory/LDS loads in parallel before a compiler scheduling
     * barrier, eliminating serialized `vmcnt(0)`/`lgkmcnt(0)` stalls caused by the
     * `device_fp32_contract::add` barrier while preserving bit-identical ascending order.
     */
    __device__ __forceinline__ float foldOrderedAsc(
        float acc,
        const float *base,
        std::size_t stride,
        int count) noexcept
    {
        int i = 0;
#pragma unroll 1
        for (; i + 4 <= count; i += 4)
        {
            float v0 = base[static_cast<std::size_t>(i + 0) * stride];
            float v1 = base[static_cast<std::size_t>(i + 1) * stride];
            float v2 = base[static_cast<std::size_t>(i + 2) * stride];
            float v3 = base[static_cast<std::size_t>(i + 3) * stride];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
            acc = device_fp32_contract::add(acc, v0);
            acc = device_fp32_contract::add(acc, v1);
            acc = device_fp32_contract::add(acc, v2);
            acc = device_fp32_contract::add(acc, v3);
        }
        for (; i < count; ++i)
            acc = device_fp32_contract::add(acc, base[static_cast<std::size_t>(i) * stride]);
        return acc;
    }

    /**
     * @brief Exact 0-ULP, 1.00x-HBM2-weight-read, LDS-activation-staged 16-column tile projection.
     *
     * Executes one 16-column tile `[col_base .. min(col_base + 16, n_cols))` across all `live_rows`:
     *   - For `r_cnt > 4` (`M = 5..8`): 16 cols x 2 row-halves (4 rows each, lockstep L1D-shared
     *     weights = 1.00x HBM2 read!) x FULL 8 partitions = 256 active threads, only 4 FP32 accumulators.
     *   - For `r_cnt <= 4` (`M = 1..4`, incl. MTP DenseFA): 16 cols x FULL 16 partitions (1 single pass!).
     *   - Stages up to `MaxStageBlks` K32 blocks into LDS once per chunk (`MaxStageBlks = 512` for
     *     GDN/QSA-Pre -> `stride <= 8` contiguous; `MaxStageBlks = 384` for QSA-Post -> `stride <= 6`).
     *   - True peeled 2-in-flight `nxt = prefetch(b+1)` (`s_waitcnt vmcnt(2/3)`) + `HoistedSuperblock`
     *     (`SbMode = 2`, ZERO per-block `mins` loads!) on `__GFX9__` with `workgroupJoin<LDSOnly>()`.
     */
    template <int FixedCB, bool NT = false, int MaxStageBlks = 512, typename StoreFn = DirectRowMajorStore>
    __device__ __forceinline__ void orderedQuantisedProj1xWeight16Tile(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int live_rows,
        int col_base,
        int n_cols,
        int k_dim,
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_buf, // >= MaxStageBlks * 10 floats (20,480 B for 512; 15,360 B for 384)
        StoreFn store_fn) noexcept
    {
        static_assert(fast_cb::kHasFastPath<FixedCB>, "orderedQuantisedProj1xWeight16Tile requires fast codebook");
        constexpr int kMaxFastStride = MaxStageBlks / 64; // 8 for 512, 6 for 384
        const int blocks = k_dim >> 5;
        const int kb = (k_partitions > 0) ? ((k_partitions > blocks) ? blocks : k_partitions) : 1;
        const int stride = (blocks + kb - 1) / kb;
        const int actual_parts = (blocks + stride - 1) / stride;
        const int tid = static_cast<int>(threadIdx.x);
        const int lc = tid & 15;
        const int col = col_base + lc;
        const bool col_valid = (col < n_cols);
        const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(n_cols));

        // Rare fallback (`stride > kMaxFastStride`): completely disjoint from hot LDS-staged loop!
        if (__builtin_expect(stride > kMaxFastStride, 0))
        {
            if (col_valid && tid < 16)
            {
                for (int row = 0; row < live_rows; ++row)
                {
                    float tot = 0.0f;
                    for (int p = 0; p < actual_parts; ++p)
                    {
                        const int b0 = p * stride;
                        const int b1 = (b0 + stride < blocks) ? (b0 + stride) : blocks;
                        float part = 0.0f;
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            const std::size_t qoff =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(k_dim) +
                                static_cast<std::size_t>(b) * 32u;
                            const std::size_t moff =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks) +
                                static_cast<std::size_t>(b);
                            part = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                part, w, s_lo, s_hi,
                                fast_cb::loadActInt4(act_q8 + qoff),
                                fast_cb::loadActInt4(act_q8 + qoff + 16u),
                                act_meta[moff]);
                        }
                        tot = device_fp32_contract::add(tot, part);
                    }
                    store_fn(row, col, tot);
                }
            }
            return;
        }

#pragma unroll 1
        for (int r_base = 0; r_base < live_rows; r_base += 8)
        {
            const int r_cnt = (live_rows - r_base < 8) ? (live_rows - r_base) : 8;
            const bool dual_half = (r_cnt > 4);
            const int p_group = dual_half ? 8 : 16;
            const int pl = dual_half ? ((tid >> 4) & 7) : (tid >> 4);
            const int r_sub_base = __builtin_amdgcn_readfirstlane(dual_half ? ((tid >> 7) * 4) : 0);
            const int r_sub_cnt = __builtin_amdgcn_readfirstlane((r_cnt - r_sub_base < 4) ? (r_cnt - r_sub_base) : 4);
            float running_total = 0.0f;

#pragma unroll 1
            for (int p_base = 0; p_base < actual_parts; p_base += p_group)
            {
                const int p_chunk = (actual_parts - p_base < p_group) ? (actual_parts - p_base) : p_group;
                const int p = p_base + pl;
                const int b0 = p * stride;
                const int b1 = (b0 + stride < blocks) ? (b0 + stride) : blocks;
                float part[4]{};

                // Fast contiguous range [p_base * stride, blk_end): 16B loadG4 staging, ZERO div/mod, minimal VGPRs!
                const int blk_start = p_base * stride;
                const int blk_end = ((p_base + p_chunk) * stride < blocks)
                    ? ((p_base + p_chunk) * stride) : blocks;
                const int n_blks = blk_end - blk_start;
                auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_buf);
                const int i4_per_row = n_blks << 1;
                auto *lds_meta = reinterpret_cast<float2 *>(lds_q8_u4 + r_cnt * i4_per_row);
#pragma unroll 1
                for (int r = 0; r < r_cnt; ++r)
                {
                    const auto *g_row = reinterpret_cast<const uint4 *>(
                        act_q8 + static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(k_dim) +
                        static_cast<std::size_t>(blk_start) * 32u);
                    for (int j = tid; j < i4_per_row; j += kThreads)
                        lds_q8_u4[r * i4_per_row + j] = fast_cb::loadG4<false>(g_row + j);
                    if (tid < n_blks)
                    {
                        lds_meta[r * n_blks + tid] = act_meta[
                            static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(blocks) +
                            static_cast<std::size_t>(blk_start + tid)];
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8_u4);
                if (col_valid && pl < p_chunk && b0 < b1)
                {
                    auto accumBlk = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
                        const int lb = b - blk_start;
                        int lidx = r_sub_base * n_blks + lb;
                        part[0] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                            part[0], w, s_lo, s_hi,
                            lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                        if (r_sub_cnt > 1)
                        {
                            lidx += n_blks;
                            part[1] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                part[1], w, s_lo, s_hi,
                                lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                        }
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(w[0]), "+v"(w[4]));
#endif
                        if (r_sub_cnt > 2)
                        {
                            lidx += n_blks;
                            part[2] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                part[2], w, s_lo, s_hi,
                                lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                        }
                        if (r_sub_cnt > 3)
                        {
                            lidx += n_blks;
                            part[3] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                part[3], w, s_lo, s_hi,
                                lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                        }
                    };
                    if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                    {
                        if (__builtin_expect(up.is_sb != 0u, 1))
                        {
#if defined(__GFX9__)
                            const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                                static_cast<std::uint32_t>(col));
                            auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(
                                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                            for (int b = b0; b + 1 < b1; ++b)
                            {
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                fast_cb::decodeFastBlock<FixedCB, 2>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                                cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(
                                    up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                accumBlk(b, w, s_lo, s_hi);
                            }
                            {
                                const int b = b1 - 1;
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                fast_cb::decodeFastBlock<FixedCB, 2>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                                accumBlk(b, w, s_lo, s_hi);
                            }
#else
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                            {
                                const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, 1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                fast_cb::decodeFastBlock<FixedCB, 1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                                accumBlk(b, w, s_lo, s_hi);
                            }
#endif
                        }
                        else
                        {
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                            {
                                const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                                accumBlk(b, w, s_lo, s_hi);
                            }
                        }
                    }
                    else
                    {
#if defined(__GFX9__)
                        auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b + 1 < b1; ++b)
                        {
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(
                                up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            accumBlk(b, w, s_lo, s_hi);
                        }
                        {
                            const int b = b1 - 1;
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            accumBlk(b, w, s_lo, s_hi);
                        }
#else
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            accumBlk(b, w, s_lo, s_hi);
                        }
#endif
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

#pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (r < r_sub_cnt)
                        lds_buf[(pl * r_cnt + r_sub_base + r) * 16 + lc] = part[r];
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < r_cnt * 16 && col_valid)
                {
                    const int out_r = tid >> 4;
                    float acc = running_total;
                    const float *fp = lds_buf + out_r * 16 + lc;
                    const std::size_t fstride = static_cast<std::size_t>(r_cnt) * 16u;
                    int pi = 0;
                    for (; pi + 4 <= p_chunk; pi += 4)
                    {
                        float v0 = fp[static_cast<std::size_t>(pi + 0) * fstride];
                        float v1 = fp[static_cast<std::size_t>(pi + 1) * fstride];
                        float v2 = fp[static_cast<std::size_t>(pi + 2) * fstride];
                        float v3 = fp[static_cast<std::size_t>(pi + 3) * fstride];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
                        acc = device_fp32_contract::add(acc, v0);
                        acc = device_fp32_contract::add(acc, v1);
                        acc = device_fp32_contract::add(acc, v2);
                        acc = device_fp32_contract::add(acc, v3);
                    }
                    for (; pi < p_chunk; ++pi)
                        acc = device_fp32_contract::add(acc, fp[static_cast<std::size_t>(pi) * fstride]);
                    running_total = acc;
                    if (p_base + p_group >= actual_parts)
                        store_fn(r_base + out_r, col, running_total);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
    }

    /** @brief Grid-strided wrapper around `orderedQuantisedProj1xWeight16Tile` for standalone projections. */
    template <int FixedCB, bool NT = false, int MaxStageBlks = 512, typename StoreFn = DirectRowMajorStore>
    __device__ __forceinline__ void orderedQuantisedProj1xWeight16(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int live_rows,
        int n_cols,
        int k_dim,
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_buf,
        StoreFn store_fn) noexcept
    {
        if (live_rows <= 0 || n_cols <= 0 || k_dim <= 0)
            return;
        if constexpr (fast_cb::kHasFastPath<FixedCB>)
        {
            const int n_tiles = (n_cols + 15) >> 4;
            for (int tile = static_cast<int>(blockIdx.x); tile < n_tiles; tile += static_cast<int>(gridDim.x))
            {
                orderedQuantisedProj1xWeight16Tile<FixedCB, NT, MaxStageBlks>(
                    desc, k_partitions, live_rows, tile << 4, n_cols, k_dim,
                    act_q8, act_meta, decoder, lds_buf, store_fn);
            }
        }
        else
        {
            orderedQuantisedProjMultiRow<FixedCB, NT>(
                desc, k_partitions, live_rows, n_cols, k_dim,
                act_q8, act_meta, decoder, lds_buf, store_fn);
        }
    }

    /**
     * @brief Exact 0-ULP, true 1.00x-HBM2-weight-read 32-column tile projection across 1..16 live rows.
     *
     * Geometry: 32 contiguous columns (`lc = tid & 31`, exact 64B FP16-scale cacheline coalescing!)
     * x 8 K-partitions (`pl = tid >> 5`) = 256 active threads, `part[8]` accumulators across up to
     * 8 rows per pass (zero `dual_half` duplicate weight reads/decodes!), parallel 2D `loadG4` LDS
     * activation staging, peeled 2-in-flight prefetch, and `HoistedSuperblock` (`SbMode = 2`).
     * Halves GDN/QSA Phase-4 tile counts so the entire phase finishes in ONE single wave on 60 CUs!
     */
    template <int FixedCB, bool NT = false, int MaxStageBlks = 512, bool PipeSb = true, typename StoreFn = DirectRowMajorStore>
    __device__ __forceinline__ void orderedQuantisedProj1xWeight32TilePlanes(
        const fast_cb::UniformMatrixPlanes &up,
        int k_partitions,
        int live_rows,
        int col_base,
        int n_cols,
        int k_dim,
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_buf, // >= MaxStageBlks * 10 floats (20,480 B for 512)
        StoreFn store_fn) noexcept
    {
        static_assert(fast_cb::kHasFastPath<FixedCB>, "orderedQuantisedProj1xWeight32Tile requires fast codebook");
        constexpr int kMaxFastStride = MaxStageBlks / 64; // 8 for 512 (covers K=2560 kb=16 stride=5!)
        const int blocks = __builtin_amdgcn_readfirstlane(k_dim >> 5);
        const int kb = __builtin_amdgcn_readfirstlane(
            (k_partitions > 0) ? ((k_partitions > blocks) ? blocks : k_partitions) : 1);
        const int stride = __builtin_amdgcn_readfirstlane((blocks + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((blocks + stride - 1) / stride);
        const int tid = static_cast<int>(threadIdx.x);
        const int lc = tid & 31;
        const int pl = tid >> 5; // 0..7
        const int col = col_base + lc;
        const bool col_valid = (col < n_cols);

        if (__builtin_expect(stride > kMaxFastStride, 0))
        {
            if (col_valid && tid < 32)
            {
                for (int row = 0; row < live_rows; ++row)
                {
                    float tot = 0.0f;
                    for (int p = 0; p < actual_parts; ++p)
                    {
                        const int b0 = p * stride;
                        const int b1 = (b0 + stride < blocks) ? (b0 + stride) : blocks;
                        float part = 0.0f;
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            const std::size_t qoff =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(k_dim) +
                                static_cast<std::size_t>(b) * 32u;
                            const std::size_t moff =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks) +
                                static_cast<std::size_t>(b);
                            part = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                part, w, s_lo, s_hi,
                                fast_cb::loadActInt4(act_q8 + qoff),
                                fast_cb::loadActInt4(act_q8 + qoff + 16u),
                                act_meta[moff]);
                        }
                        tot = device_fp32_contract::add(tot, part);
                    }
                    store_fn(row, col, tot);
                }
            }
            return;
        }

#pragma unroll 1
        for (int r_base = 0; r_base < live_rows; r_base += 8)
        {
            const int r_cnt = __builtin_amdgcn_readfirstlane(
                (live_rows - r_base < 8) ? (live_rows - r_base) : 8);
            float running_total = 0.0f;

#pragma unroll 1
            for (int p_base = 0; p_base < actual_parts; p_base += 8)
            {
                const int p_chunk = __builtin_amdgcn_readfirstlane(
                    (actual_parts - p_base < 8) ? (actual_parts - p_base) : 8);
                const int p = p_base + pl;
                const int b0 = p * stride;
                const int b1 = (b0 + stride < blocks) ? (b0 + stride) : blocks;
                float part[8]{};

                const int blk_start = p_base * stride;
                const int blk_end = ((p_base + p_chunk) * stride < blocks)
                    ? ((p_base + p_chunk) * stride) : blocks;
                const int n_blks = blk_end - blk_start;
                auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_buf);
                const int i4_per_row = n_blks << 1;
                auto *lds_meta = reinterpret_cast<float2 *>(lds_q8_u4 + r_cnt * i4_per_row);
                // Parallel 2D 16B loadG4 staging (2 rows/iter for i4<=128, 4 rows/iter for meta<=64)!
                {
                    const int rq = tid >> 7;
                    const int jq = tid & 127;
                    if (jq < i4_per_row)
                    {
#pragma unroll 1
                        for (int rr = 0; rr < r_cnt; rr += 2)
                        {
                            const int r = rr + rq;
                            if (r < r_cnt)
                            {
                                const auto *g_row = reinterpret_cast<const uint4 *>(
                                    act_q8 + static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(k_dim) +
                                    static_cast<std::size_t>(blk_start) * 32u);
                                lds_q8_u4[r * i4_per_row + jq] = fast_cb::loadG4<false>(g_row + jq);
                            }
                        }
                    }
                    const int rm = tid >> 6;
                    const int bm = tid & 63;
                    if (bm < n_blks)
                    {
#pragma unroll 1
                        for (int rr = 0; rr < r_cnt; rr += 4)
                        {
                            const int r = rr + rm;
                            if (r < r_cnt)
                            {
                                lds_meta[r * n_blks + bm] = act_meta[
                                    static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(blocks) +
                                    static_cast<std::size_t>(blk_start + bm)];
                            }
                        }
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8_u4);
                if (col_valid && pl < p_chunk && b0 < b1)
                {
                    auto accumBlk = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
                        int lidx = b - blk_start;
#pragma unroll
                        for (int r = 0; r < 8; ++r)
                        {
                            if (r >= r_cnt)
                                break;
                            part[r] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                part[r], w, s_lo, s_hi,
                                lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                            lidx += n_blks;
#if defined(__HIP_DEVICE_COMPILE__)
                            if (r < 7)
                                asm volatile("" : "+v"(w[0]), "+v"(w[4]));
#endif
                        }
                    };
                    if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                    {
                        if (__builtin_expect(up.is_sb != 0u, 1))
                        {
#if defined(__GFX9__)
                            const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                                static_cast<std::uint32_t>(col));
                            if constexpr (PipeSb)
                            {
                                auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(
                                    up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                                for (int b = b0; b + 1 < b1; ++b)
                                {
                                    std::int32_t w[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                    fast_cb::decodeFastBlock<FixedCB, 2>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                                    cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(
                                        up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                    accumBlk(b, w, s_lo, s_hi);
                                }
                                {
                                    const int b = b1 - 1;
                                    std::int32_t w[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                    fast_cb::decodeFastBlock<FixedCB, 2>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                                    accumBlk(b, w, s_lo, s_hi);
                                }
                            }
                            else
                            {
#pragma unroll 1
                                for (int b = b0; b < b1; ++b)
                                {
                                    const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(
                                        up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                    std::int32_t w[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                    fast_cb::decodeFastBlock<FixedCB, 2>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                                    accumBlk(b, w, s_lo, s_hi);
                                }
                            }
#else
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                            {
                                const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, 1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                fast_cb::decodeFastBlock<FixedCB, 1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                                accumBlk(b, w, s_lo, s_hi);
                            }
#endif
                        }
                        else
                        {
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                            {
                                const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                                accumBlk(b, w, s_lo, s_hi);
                            }
                        }
                    }
                    else
                    {
#if defined(__GFX9__)
                        auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b + 1 < b1; ++b)
                        {
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(
                                up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            accumBlk(b, w, s_lo, s_hi);
                        }
                        {
                            const int b = b1 - 1;
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            accumBlk(b, w, s_lo, s_hi);
                        }
#else
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            accumBlk(b, w, s_lo, s_hi);
                        }
#endif
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

#pragma unroll
                for (int r = 0; r < 8; ++r)
                {
                    if (r >= r_cnt)
                        break;
                    lds_buf[(pl * r_cnt + r) * 32 + lc] = part[r];
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < r_cnt * 32 && col_valid)
                {
                    const int out_r = tid >> 5;
                    float acc = running_total;
                    const float *fp = lds_buf + out_r * 32 + lc;
                    const std::size_t fstride = static_cast<std::size_t>(r_cnt) * 32u;
                    int pi = 0;
                    for (; pi + 4 <= p_chunk; pi += 4)
                    {
                        float v0 = fp[static_cast<std::size_t>(pi + 0) * fstride];
                        float v1 = fp[static_cast<std::size_t>(pi + 1) * fstride];
                        float v2 = fp[static_cast<std::size_t>(pi + 2) * fstride];
                        float v3 = fp[static_cast<std::size_t>(pi + 3) * fstride];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
                        acc = device_fp32_contract::add(acc, v0);
                        acc = device_fp32_contract::add(acc, v1);
                        acc = device_fp32_contract::add(acc, v2);
                        acc = device_fp32_contract::add(acc, v3);
                    }
                    for (; pi < p_chunk; ++pi)
                        acc = device_fp32_contract::add(acc, fp[static_cast<std::size_t>(pi) * fstride]);
                    running_total = acc;
                    if (p_base + 8 >= actual_parts)
                        store_fn(r_base + out_r, col, running_total);
                }
                if (p_base + 8 < actual_parts || r_base + 8 < live_rows)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
    }

    template <int FixedCB, bool NT = false, int MaxStageBlks = 512, bool PipeSb = true, typename StoreFn = DirectRowMajorStore>
    __device__ __forceinline__ void orderedQuantisedProj1xWeight32Tile(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int live_rows,
        int col_base,
        int n_cols,
        int k_dim,
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_buf,
        StoreFn store_fn) noexcept
    {
        orderedQuantisedProj1xWeight32TilePlanes<FixedCB, NT, MaxStageBlks, PipeSb>(
            fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(n_cols)),
            k_partitions, live_rows, col_base, n_cols, k_dim,
            act_q8, act_meta, decoder, lds_buf, store_fn);
    }

    /**
     * @brief L2-paired 160-CTA (`80` 32-col tiles x `ceil(live/4)` row tiles), 1-shot full-K LDS
     *        staged standalone projection for `GDN_P7_Out` and `QSAPost Wo` (`K = 1536, blks = 48`).
     *
     * Adjacent CTAs process the exact same 32-col weight tile across disjoint 4-row halves in
     * lockstep (1.00x L2-broadcast HBM2!), staging all 48 K32 blocks ONCE before `p_base` with a
     * disjoint trailing `lds_fold` region so `p_base = 8` needs ZERO activation re-staging!
     */
    template <int FixedCB, bool NT = false, int MaxStageBlks = 384, typename StoreFn = DirectRowMajorStore>
    __device__ __forceinline__ void orderedQuantisedProj32L2Paired(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int live_rows,
        int n_cols,
        int k_dim,
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_buf, // >= 3968 floats (15,872 B): [0..2559] act (4*64 blks), [2560..3583] fold (8*4*32)
        StoreFn store_fn) noexcept
    {
        if (live_rows <= 0 || n_cols <= 0 || k_dim <= 0)
            return;
        if constexpr (!fast_cb::kHasFastPath<FixedCB>)
        {
            orderedQuantisedProjMultiRow<FixedCB, NT>(
                desc, k_partitions, live_rows, n_cols, k_dim,
                act_q8, act_meta, decoder, lds_buf, store_fn);
            return;
        }
        else
        {
            const int blocks = __builtin_amdgcn_readfirstlane(k_dim >> 5);
            if (__builtin_expect(blocks > 64, 0))
            {
                const int n_tiles = (n_cols + 31) >> 5;
                for (int tile = static_cast<int>(blockIdx.x); tile < n_tiles; tile += static_cast<int>(gridDim.x))
                {
                    orderedQuantisedProj1xWeight32Tile<FixedCB, NT, MaxStageBlks>(
                        desc, k_partitions, live_rows, tile << 5, n_cols, k_dim,
                        act_q8, act_meta, decoder, lds_buf, store_fn);
                }
                return;
            }
            const int kb = __builtin_amdgcn_readfirstlane(
                (k_partitions > 0) ? ((k_partitions > blocks) ? blocks : k_partitions) : 1);
            const int stride = __builtin_amdgcn_readfirstlane((blocks + kb - 1) / kb);
            const int actual_parts = __builtin_amdgcn_readfirstlane((blocks + stride - 1) / stride);
            const int tid = static_cast<int>(threadIdx.x);
            const int lc = tid & 31;
            const int pl = tid >> 5;
            const int n_tiles = __builtin_amdgcn_readfirstlane((n_cols + 31) >> 5);
            const int r_tiles = __builtin_amdgcn_readfirstlane((live_rows + 3) >> 2);
            const int total_tasks = n_tiles * r_tiles;
            const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(n_cols));

            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int n_tile = (r_tiles == 2) ? (task >> 1) : ((r_tiles == 1) ? task : (task / r_tiles));
                const int rt = task - n_tile * r_tiles;
                const int r_base = rt << 2;
                const int r_cnt = __builtin_amdgcn_readfirstlane(
                    (live_rows - r_base < 4) ? (live_rows - r_base) : 4);
                const int col = (n_tile << 5) + lc;
                const bool col_valid = (col < n_cols);

                // 1-shot full-K staging of all <= 4 rows x <= 64 blocks ONCE (never overwritten by fold!).
                auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_buf);
                const int i4_per_row = blocks << 1; // <= 128
                auto *lds_meta = reinterpret_cast<float2 *>(lds_q8_u4 + r_cnt * i4_per_row);
                float *lds_fold = lds_buf + r_cnt * blocks * 10; // disjoint [..+1024] <= 3584 floats!
                {
                    const int rq = tid >> 7;
                    const int jq = tid & 127;
                    if (jq < i4_per_row)
                    {
#pragma unroll 1
                        for (int rr = 0; rr < r_cnt; rr += 2)
                        {
                            const int r = rr + rq;
                            if (r < r_cnt)
                            {
                                const auto *g_row = reinterpret_cast<const uint4 *>(
                                    act_q8 + static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(k_dim));
                                lds_q8_u4[r * i4_per_row + jq] = fast_cb::loadG4<false>(g_row + jq);
                            }
                        }
                    }
                    const int rm = tid >> 6;
                    const int bm = tid & 63;
                    if (rm < r_cnt && bm < blocks)
                    {
                        lds_meta[rm * blocks + bm] = act_meta[
                            static_cast<std::size_t>(r_base + rm) * static_cast<std::size_t>(blocks) +
                            static_cast<std::size_t>(bm)];
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8_u4);
                float running_total = 0.0f;

#pragma unroll 1
                for (int p_base = 0; p_base < actual_parts; p_base += 8)
                {
                    const int p_chunk = __builtin_amdgcn_readfirstlane(
                        (actual_parts - p_base < 8) ? (actual_parts - p_base) : 8);
                    const int p = p_base + pl;
                    const int b0 = p * stride;
                    const int b1 = (b0 + stride < blocks) ? (b0 + stride) : blocks;
                    float part[4]{};

                    if (col_valid && pl < p_chunk && b0 < b1)
                    {
                        auto accumBlk = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
                            int lidx = b;
                            part[0] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                part[0], w, s_lo, s_hi, lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                            if (r_cnt > 1)
                            {
                                lidx += blocks;
                                part[1] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                    part[1], w, s_lo, s_hi, lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                            }
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(w[0]), "+v"(w[4]));
#endif
                            if (r_cnt > 2)
                            {
                                lidx += blocks;
                                part[2] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                    part[2], w, s_lo, s_hi, lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                            }
                            if (r_cnt > 3)
                            {
                                lidx += blocks;
                                part[3] = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                    part[3], w, s_lo, s_hi, lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                            }
                        };
                        if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                        {
                            if (__builtin_expect(up.is_sb != 0u, 1))
                            {
#if defined(__GFX9__)
                                const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                                    up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                                    static_cast<std::uint32_t>(col));
                                auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(
                                    up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                                for (int b = b0; b + 1 < b1; ++b)
                                {
                                    std::int32_t w[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                    fast_cb::decodeFastBlock<FixedCB, 2>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                                    cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(
                                        up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                    accumBlk(b, w, s_lo, s_hi);
                                }
                                {
                                    const int b = b1 - 1;
                                    std::int32_t w[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                    fast_cb::decodeFastBlock<FixedCB, 2>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                                    accumBlk(b, w, s_lo, s_hi);
                                }
#else
#pragma unroll 1
                                for (int b = b0; b < b1; ++b)
                                {
                                    const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, 1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                    std::int32_t w[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                    fast_cb::decodeFastBlock<FixedCB, 1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                                    accumBlk(b, w, s_lo, s_hi);
                                }
#endif
                            }
                            else
                            {
#pragma unroll 1
                                for (int b = b0; b < b1; ++b)
                                {
                                    const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                    std::int32_t w[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                    fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                                    accumBlk(b, w, s_lo, s_hi);
                                }
                            }
                        }
                        else
                        {
#if defined(__GFX9__)
                            auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(
                                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                            for (int b = b0; b + 1 < b1; ++b)
                            {
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                                cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(
                                    up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                accumBlk(b, w, s_lo, s_hi);
                            }
                            {
                                const int b = b1 - 1;
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                                accumBlk(b, w, s_lo, s_hi);
                            }
#else
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                            {
                                const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, -1>(
                                    up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                fast_cb::decodeFastBlock<FixedCB, -1>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                                accumBlk(b, w, s_lo, s_hi);
                            }
#endif
                        }
                    }

#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        if (r < r_cnt)
                            lds_fold[(pl * r_cnt + r) * 32 + lc] = part[r];
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    if (tid < r_cnt * 32 && col_valid)
                    {
                        const int out_r = tid >> 5;
                        float acc = running_total;
                        const float *fp = lds_fold + out_r * 32 + lc;
                        const std::size_t fstride = static_cast<std::size_t>(r_cnt) * 32u;
                        int pi = 0;
                        for (; pi + 4 <= p_chunk; pi += 4)
                        {
                            float v0 = fp[static_cast<std::size_t>(pi + 0) * fstride];
                            float v1 = fp[static_cast<std::size_t>(pi + 1) * fstride];
                            float v2 = fp[static_cast<std::size_t>(pi + 2) * fstride];
                            float v3 = fp[static_cast<std::size_t>(pi + 3) * fstride];
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#endif
                            acc = device_fp32_contract::add(acc, v0);
                            acc = device_fp32_contract::add(acc, v1);
                            acc = device_fp32_contract::add(acc, v2);
                            acc = device_fp32_contract::add(acc, v3);
                        }
                        for (; pi < p_chunk; ++pi)
                            acc = device_fp32_contract::add(acc, fp[static_cast<std::size_t>(pi) * fstride]);
                        running_total = acc;
                        if (p_base + 8 >= actual_parts)
                            store_fn(r_base + out_r, col, running_total);
                    }
                    if (p_base + 8 < actual_parts)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                if (task + static_cast<int>(gridDim.x) < total_tasks)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
    }

    /** @brief Ultra-compact 1-in-flight fallback for rare non-splitK HC_Down/Injection shapes (avoids 3000-line .text bloat). */
    template <int FixedCB>
    __device__ __forceinline__ void orderedQuantisedProjCompactFallback(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int live_rows,
        int n_cols,
        int k_dim,
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *out) noexcept
    {
        if (live_rows <= 0 || n_cols <= 0 || k_dim <= 0)
            return;
        const int blocks = k_dim >> 5;
        const int kb = (k_partitions > 0) ? ((k_partitions > blocks) ? blocks : k_partitions) : 1;
        const int stride = (blocks + kb - 1) / kb;
        const int tid = static_cast<int>(threadIdx.x);
        const int total = live_rows * n_cols;
        const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(n_cols));
        for (int idx = static_cast<int>(blockIdx.x) * kThreads + tid;
             idx < total;
             idx += static_cast<int>(gridDim.x) * kThreads)
        {
            const int row = idx / n_cols;
            const int col = idx - row * n_cols;
            float total_acc = 0.0f;
            for (int p = 0; p < kb; ++p)
            {
                const int b0 = p * stride;
                const int b1 = (b0 + stride < blocks) ? (b0 + stride) : blocks;
                float part = 0.0f;
                for (int b = b0; b < b1; ++b)
                {
                    const auto cur = fast_cb::prefetchFastBlock<FixedCB, false>(
                        up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                    std::int32_t w[8];
                    float s_lo = 0.0f, s_hi = 0.0f;
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                    const std::size_t qoff =
                        static_cast<std::size_t>(row) * static_cast<std::size_t>(k_dim) +
                        static_cast<std::size_t>(b) * 32u;
                    const std::size_t moff =
                        static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks) +
                        static_cast<std::size_t>(b);
                    part = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                        part, w, s_lo, s_hi,
                        fast_cb::loadActInt4(act_q8 + qoff),
                        fast_cb::loadActInt4(act_q8 + qoff + 16u),
                        act_meta[moff]);
                }
                total_acc = device_fp32_contract::add(total_acc, part);
            }
            out[idx] = total_acc;
        }
    }

    /**
     * @brief Compact, exact 0-ULP serial-M1 ordered NativeQuantised projection reusing decoded
     *        weight blocks across up to 4 live verifier rows with 2-in-flight software pipelining.
     *
     * Uses one unified 4-row tile body (`c_tile = 32, p_group = 8` for `kb > 4`; `c_tile = 64,
     * p_group = 4` for `2 <= kb <= 4`) to keep ISA footprint compact inside MI50's 32 KB L1
     * I-cache, halve VGPR accumulators (unlocking 3-4 CTAs/CU), and saturate all 60 CUs across
     * every GDN/QSA/MTP projection shape (`N = 256..12288`).
     */
    template <int FixedCB = -1, bool NT = false, typename StoreFn = DirectRowMajorStore>
    __device__ __forceinline__ void orderedQuantisedProjMultiRow(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int live_rows,
        int n_cols,
        int k_dim,
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_fold, // >= 2048 floats (8 KB)
        StoreFn store_fn) noexcept
    {
        if (live_rows <= 0 || n_cols <= 0 || k_dim <= 0)
            return;
        const int blocks = k_dim >> 5;
        const int kb = (k_partitions > 0) ? ((k_partitions > blocks) ? blocks : k_partitions) : 1;
        const int stride = (blocks + kb - 1) / kb;
        const int tid = static_cast<int>(threadIdx.x);

        if constexpr (fast_cb::kHasFastPath<FixedCB>)
        {
            const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(n_cols));
            constexpr int kFastRows = 4;

            if (kb == 1)
            {
                const int n_tiles = (n_cols + kThreads - 1) / kThreads;
                const int r_tiles = (live_rows + kFastRows - 1) / kFastRows;
                const int total_tiles = n_tiles * r_tiles;
                for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x))
                {
                    const int n_tile = tile_idx % n_tiles;
                    const int r_tile = tile_idx / n_tiles;
                    const int col = n_tile * kThreads + tid;
                    const int row_base = r_tile * kFastRows;
                    const int tile_rows = (live_rows - row_base < kFastRows) ? (live_rows - row_base) : kFastRows;
                    if (col >= n_cols)
                        continue;
                    float acc[kFastRows]{};
                    auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                    for (int b = 0; b < blocks; ++b)
                    {
                        fast_cb::FastBlockRaw<FixedCB> nxt{};
                        if (b + 1 < blocks)
                            nxt = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::size_t lin = static_cast<std::size_t>(b) * static_cast<std::size_t>(up.n) + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                        auto readA0 = [&](int r) __attribute__((always_inline)) {
                            return fast_cb::loadActInt4(act_q8 + static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) + static_cast<std::size_t>(b) * 32u);
                        };
                        auto readA1 = [&](int r) __attribute__((always_inline)) {
                            return fast_cb::loadActInt4(act_q8 + static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) + static_cast<std::size_t>(b) * 32u + 16u);
                        };
                        auto readMeta = [&](int r) __attribute__((always_inline)) {
                            return act_meta[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(blocks) + static_cast<std::size_t>(b)];
                        };
                        fast_cb::accumulateFastBlockRows<FixedCB, kFastRows>(acc, tile_rows, w, s_lo, s_hi, readA0, readA1, readMeta);
                        cur = nxt;
                    }
#pragma unroll
                    for (int r = 0; r < kFastRows; ++r)
                        if (r < tile_rows) store_fn(row_base + r, col, acc[r]);
                }
                return;
            }

            // General split-K (kb >= 2): compact single-body 4-row tile, c_tile=32/64, p_group=8/4.
            const int c_tile = (kb <= 4) ? 64 : 32;
            const int p_group = (kb <= 4) ? 4 : 8;
            const int lc = tid & (c_tile - 1);
            const int p_lane = tid / c_tile;
            const int n_tiles = (n_cols + c_tile - 1) / c_tile;
            const int r_tiles = (live_rows + kFastRows - 1) / kFastRows;
            const int total_tiles = n_tiles * r_tiles;

            for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x))
            {
                const int n_tile = tile_idx % n_tiles;
                const int r_tile = tile_idx / n_tiles;
                const int col = n_tile * c_tile + lc;
                const int row_base = r_tile * kFastRows;
                const int tile_rows = (live_rows - row_base < kFastRows) ? (live_rows - row_base) : kFastRows;
                const bool col_valid = (col < n_cols);
                const int out_items = tile_rows * c_tile; // <= 4 * 64 = 256 == kThreads!
                const int out_r = tid / c_tile;
                const int out_lc = tid - out_r * c_tile;
                const int out_col = n_tile * c_tile + out_lc;
                float running_total = 0.0f;

#pragma unroll 1
                for (int p_base = 0; p_base < kb; p_base += p_group)
                {
                    const int p = p_base + p_lane;
                    const int b_begin = p * stride;
                    const int b_end = (b_begin + stride < blocks) ? (b_begin + stride) : blocks;
                    float part[kFastRows]{};
                    if (col_valid && p < kb && b_begin < b_end)
                    {
                        auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(
                            up, static_cast<std::uint32_t>(b_begin), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b_begin; b < b_end; ++b)
                        {
                            fast_cb::FastBlockRaw<FixedCB> nxt{};
                            if (b + 1 < b_end)
                                nxt = fast_cb::prefetchFastBlock<FixedCB, NT>(
                                    up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::size_t lin =
                                static_cast<std::size_t>(b) * static_cast<std::size_t>(up.n) +
                                static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            auto readA0 = [&](int r) __attribute__((always_inline)) {
                                return fast_cb::loadActInt4(
                                    act_q8 + static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                                    static_cast<std::size_t>(b) * 32u);
                            };
                            auto readA1 = [&](int r) __attribute__((always_inline)) {
                                return fast_cb::loadActInt4(
                                    act_q8 + static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                                    static_cast<std::size_t>(b) * 32u + 16u);
                            };
                            auto readMeta = [&](int r) __attribute__((always_inline)) {
                                return act_meta[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(blocks) +
                                                static_cast<std::size_t>(b)];
                            };
                            fast_cb::accumulateFastBlockRows<FixedCB, kFastRows>(part, tile_rows, w, s_lo, s_hi, readA0, readA1, readMeta);
                            cur = nxt;
                        }
                    }
#pragma unroll
                    for (int r = 0; r < kFastRows; ++r)
                        if (r < tile_rows)
                            lds_fold[(p_lane * tile_rows + r) * c_tile + lc] = part[r];
                    __syncthreads();
                    const int p_chunk = (kb - p_base < p_group) ? (kb - p_base) : p_group;
                    if (tid < out_items && out_col < n_cols)
                    {
                        float acc = running_total;
                        for (int pi = 0; pi < p_chunk; ++pi)
                            acc = device_fp32_contract::add(acc, lds_fold[(pi * tile_rows + out_r) * c_tile + out_lc]);
                        running_total = acc;
                        if (p_base + p_group >= kb)
                            store_fn(row_base + out_r, out_col, acc);
                    }
                    __syncthreads();
                }
            }
            return;
        }

        // Universal all-19-codebook path (FixedCB < 0 or remaining codebooks)
        const std::uint32_t kind = prefill_universal::codebookContributionKind(
            FixedCB >= 0 ? FixedCB : static_cast<int>(__builtin_amdgcn_readfirstlane(desc.codebook_id)));
        int c_tile = 16;
        int p_group = 16;
        if (kb <= 1) { c_tile = 256; p_group = 1; }
        else if (kb <= 4) { c_tile = 64; p_group = 4; }
        else if (kb <= 8) { c_tile = 32; p_group = 8; }

        const int lc = tid & (c_tile - 1);
        const int p_lane = tid / c_tile;
        const int n_tiles = (n_cols + c_tile - 1) / c_tile;
        const int r_tiles = (live_rows + kTileRows - 1) / kTileRows;
        const int total_tiles = n_tiles * r_tiles;

        for (int tile_idx = static_cast<int>(blockIdx.x);
             tile_idx < total_tiles;
             tile_idx += static_cast<int>(gridDim.x))
        {
            const int n_tile = tile_idx % n_tiles;
            const int r_tile = tile_idx / n_tiles;
            const int col = n_tile * c_tile + lc;
            const int row_base = r_tile * kTileRows;
            const int tile_rows = (live_rows - row_base < kTileRows) ? (live_rows - row_base) : kTileRows;
            const bool col_valid = (col < n_cols);

            if (kb == 1)
            {
                if (col_valid)
                {
                    float acc[kTileRows]{};
#pragma unroll 1
                    for (int b = 0; b < blocks; ++b)
                    {
                        const auto wblk = decodeVerifierBlock<FixedCB, NT, true>(
                            decoder, desc, static_cast<std::uint32_t>(b),
                            static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(n_cols));
                        auto readA0 = [&](int r) __attribute__((always_inline)) {
                            const std::size_t off = (static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                                                     static_cast<std::size_t>(b) * 32u);
                            return *reinterpret_cast<const int4 *>(act_q8 + off);
                        };
                        auto readA1 = [&](int r) __attribute__((always_inline)) {
                            const std::size_t off = (static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                                                     static_cast<std::size_t>(b) * 32u + 16u);
                            return *reinterpret_cast<const int4 *>(act_q8 + off);
                        };
                        auto readMeta = [&](int r) __attribute__((always_inline)) {
                            return act_meta[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(blocks) +
                                            static_cast<std::size_t>(b)];
                        };
                        prefill_universal::universalAccumulateRows<kTileRows>(
                            acc, tile_rows, wblk, kind, readA0, readA1, readMeta);
                    }
#pragma unroll
                    for (int r = 0; r < kTileRows; ++r)
                        if (r < tile_rows) store_fn(row_base + r, col, acc[r]);
                }
                continue;
            }

            const int out_items = tile_rows * c_tile;
            float running_total = 0.0f;
            const int out_r = tid / c_tile;
            const int out_lc = tid - out_r * c_tile;
            const int out_col = n_tile * c_tile + out_lc;

#pragma unroll 1
            for (int p_base = 0; p_base < kb; p_base += p_group)
            {
                const int p = p_base + p_lane;
                float part[kTileRows]{};
                if (col_valid && p < kb)
                {
                    const int b_begin = p * stride;
                    const int b_end = (b_begin + stride < blocks) ? (b_begin + stride) : blocks;
#pragma unroll 1
                    for (int b = b_begin; b < b_end; ++b)
                    {
                        const auto wblk = decodeVerifierBlock<FixedCB, NT, true>(
                            decoder, desc, static_cast<std::uint32_t>(b),
                            static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(n_cols));
                        auto readA0 = [&](int r) __attribute__((always_inline)) {
                            const std::size_t off = (static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                                                     static_cast<std::size_t>(b) * 32u);
                            return *reinterpret_cast<const int4 *>(act_q8 + off);
                        };
                        auto readA1 = [&](int r) __attribute__((always_inline)) {
                            const std::size_t off = (static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                                                     static_cast<std::size_t>(b) * 32u + 16u);
                            return *reinterpret_cast<const int4 *>(act_q8 + off);
                        };
                        auto readMeta = [&](int r) __attribute__((always_inline)) {
                            return act_meta[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(blocks) +
                                            static_cast<std::size_t>(b)];
                        };
                        prefill_universal::universalAccumulateRows<kTileRows>(
                            part, tile_rows, wblk, kind, readA0, readA1, readMeta);
                    }
                }
#pragma unroll
                for (int r = 0; r < kTileRows; ++r)
                    if (r < tile_rows)
                        lds_fold[(p_lane * tile_rows + r) * c_tile + lc] = part[r];
                __syncthreads();
                const int p_chunk = (kb - p_base < p_group) ? (kb - p_base) : p_group;
                if (out_items <= kThreads)
                {
                    if (tid < out_items && out_col < n_cols)
                    {
                        float acc = running_total;
                        for (int pi = 0; pi < p_chunk; ++pi)
                            acc = device_fp32_contract::add(acc, lds_fold[(pi * tile_rows + out_r) * c_tile + out_lc]);
                        running_total = acc;
                        if (p_base + p_group >= kb)
                            store_fn(row_base + out_r, out_col, acc);
                    }
                }
                else
                {
                    for (int item = tid; item < out_items; item += kThreads)
                    {
                        const int ir = item / c_tile;
                        const int ilc = item - ir * c_tile;
                        const int icol = n_tile * c_tile + ilc;
                        if (icol < n_cols)
                        {
                            float acc = 0.0f;
                            for (int pi = 0; pi < p_chunk; ++pi)
                                acc = device_fp32_contract::add(acc, lds_fold[(pi * tile_rows + ir) * c_tile + ilc]);
                            store_fn(row_base + ir, icol, acc);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    /**
     * @brief Exact 0-ULP TwoTermQ8 ordered projection for HC_Up (`KB = 1`, separate primary &
     *        residual K-block chains summed once via `device_fp32_contract::add(p, r)`).
     *
     * Fast path uses 32-col x 8-row subgroup tiling (320 CTAs for 4H=10240 -> 8x more active
     * CUs than 256-col tiling, only 2 FP32 accumulators per thread instead of 16 -> saves 14 VGPRs,
     * with L1-coalesced weight sharing across all 8 subgroups and 2-in-flight prefetch).
     */
    template <int FixedCB = -1, bool NT = false>
    __device__ __forceinline__ void orderedTwoTermQ8ProjMultiRow(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int live_rows,
        int n_cols,
        int k_dim,
        const std::int8_t *p_q8,
        const float2 *p_meta,
        const std::int8_t *r_q8,
        const float2 *r_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *out) noexcept
    {
        if (live_rows <= 0 || n_cols <= 0 || k_dim <= 0)
            return;
        const int blocks = k_dim >> 5;
        const int tid = static_cast<int>(threadIdx.x);

        if constexpr (fast_cb::kHasFastPath<FixedCB>)
        {
            const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(n_cols));
            if (live_rows == 1)
            {
                const int n_tiles = (n_cols + kThreads - 1) / kThreads;
                for (int n_tile = static_cast<int>(blockIdx.x); n_tile < n_tiles; n_tile += static_cast<int>(gridDim.x))
                {
                    const int col = n_tile * kThreads + tid;
                    if (col >= n_cols)
                        continue;
                    float s0 = 0.0f, s1 = 0.0f;
                    auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                    for (int b = 0; b < blocks; ++b)
                    {
                        fast_cb::FastBlockRaw<FixedCB> nxt{};
                        if (b + 1 < blocks)
                            nxt = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::size_t lin = static_cast<std::size_t>(b) * static_cast<std::size_t>(up.n) + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                        const std::size_t boff = static_cast<std::size_t>(b) * 32u;
                        s0 = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                            s0, w, s_lo, s_hi, fast_cb::loadActInt4(p_q8 + boff), fast_cb::loadActInt4(p_q8 + boff + 16u), p_meta[b]);
                        s1 = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                            s1, w, s_lo, s_hi, fast_cb::loadActInt4(r_q8 + boff), fast_cb::loadActInt4(r_q8 + boff + 16u), r_meta[b]);
                        cur = nxt;
                    }
                    out[col] = device_fp32_contract::add(s0, s1);
                }
                return;
            }

            // Multi-row: 32 cols x 8 subgroups (each subgroup = 1 row, L1-shared weights across CTA!)
            const int sg = tid >> 5;   // 0..7
            const int lc = tid & 31;   // 0..31
            const int n_tiles = (n_cols + 31) >> 5;
            const int r_tiles = (live_rows + 7) >> 3;
            const int total_tiles = n_tiles * r_tiles;
            for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x))
            {
                const int n_tile = tile_idx % n_tiles;
                const int r_tile = tile_idx / n_tiles;
                const int col = (n_tile << 5) + lc;
                const int row = (r_tile << 3) + sg;
                if (col >= n_cols || row >= live_rows)
                    continue;
                const std::int8_t *rp_q8 = p_q8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(k_dim);
                const float2 *rp_meta = p_meta + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks);
                const std::int8_t *rr_q8 = r_q8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(k_dim);
                const float2 *rr_meta = r_meta + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks);
                float s0 = 0.0f, s1 = 0.0f;
                auto cur = fast_cb::prefetchFastBlock<FixedCB, false>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                for (int b = 0; b < blocks; ++b)
                {
                    fast_cb::FastBlockRaw<FixedCB> nxt{};
                    if (b + 1 < blocks)
                        nxt = fast_cb::prefetchFastBlock<FixedCB, false>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                    std::int32_t w[8];
                    float s_lo = 0.0f, s_hi = 0.0f;
                    const std::size_t lin = static_cast<std::size_t>(b) * static_cast<std::size_t>(up.n) + static_cast<std::uint32_t>(col);
                    fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                    const std::size_t boff = static_cast<std::size_t>(b) * 32u;
                    s0 = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                        s0, w, s_lo, s_hi, fast_cb::loadActInt4(rp_q8 + boff), fast_cb::loadActInt4(rp_q8 + boff + 16u), rp_meta[b]);
                    s1 = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                        s1, w, s_lo, s_hi, fast_cb::loadActInt4(rr_q8 + boff), fast_cb::loadActInt4(rr_q8 + boff + 16u), rr_meta[b]);
                    cur = nxt;
                }
                out[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_cols) + static_cast<std::size_t>(col)] =
                    device_fp32_contract::add(s0, s1);
            }
            return;
        }

        // Universal fallback (FixedCB < 0)
        const std::uint32_t kind = prefill_universal::codebookContributionKind(
            FixedCB >= 0 ? FixedCB : static_cast<int>(__builtin_amdgcn_readfirstlane(desc.codebook_id)));
        const int n_tiles = (n_cols + kThreads - 1) / kThreads;
        const int r_tiles = (live_rows + kTileRows - 1) / kTileRows;
        const int total_tiles = n_tiles * r_tiles;

        for (int tile_idx = static_cast<int>(blockIdx.x);
             tile_idx < total_tiles;
             tile_idx += static_cast<int>(gridDim.x))
        {
            const int n_tile = tile_idx % n_tiles;
            const int r_tile = tile_idx / n_tiles;
            const int col = n_tile * kThreads + tid;
            const int row_base = r_tile * kTileRows;
            const int tile_rows = (live_rows - row_base < kTileRows) ? (live_rows - row_base) : kTileRows;
            if (col >= n_cols)
                continue;

            float sum0[kTileRows]{};
            float sum1[kTileRows]{};
#pragma unroll 1
            for (int b = 0; b < blocks; ++b)
            {
                const auto wblk = decodeVerifierBlock<FixedCB, NT, true>(
                    decoder, desc, static_cast<std::uint32_t>(b),
                    static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(n_cols));
                auto readP0 = [&](int r) __attribute__((always_inline)) {
                    return *reinterpret_cast<const int4 *>(
                        p_q8 + static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                        static_cast<std::size_t>(b) * 32u);
                };
                auto readP1 = [&](int r) __attribute__((always_inline)) {
                    return *reinterpret_cast<const int4 *>(
                        p_q8 + static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                        static_cast<std::size_t>(b) * 32u + 16u);
                };
                auto readPM = [&](int r) __attribute__((always_inline)) {
                    return p_meta[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(blocks) +
                                  static_cast<std::size_t>(b)];
                };
                auto readR0 = [&](int r) __attribute__((always_inline)) {
                    return *reinterpret_cast<const int4 *>(
                        r_q8 + static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                        static_cast<std::size_t>(b) * 32u);
                };
                auto readR1 = [&](int r) __attribute__((always_inline)) {
                    return *reinterpret_cast<const int4 *>(
                        r_q8 + static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                        static_cast<std::size_t>(b) * 32u + 16u);
                };
                auto readRM = [&](int r) __attribute__((always_inline)) {
                    return r_meta[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(blocks) +
                                  static_cast<std::size_t>(b)];
                };
                prefill_universal::universalAccumulateRows<kTileRows>(sum0, tile_rows, wblk, kind, readP0, readP1, readPM);
                prefill_universal::universalAccumulateRows<kTileRows>(sum1, tile_rows, wblk, kind, readR0, readR1, readRM);
            }
#pragma unroll
            for (int r = 0; r < kTileRows; ++r)
            {
                if (r < tile_rows)
                {
                    out[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(n_cols) +
                        static_cast<std::size_t>(col)] = device_fp32_contract::add(sum0[r], sum1[r]);
                }
            }
        }
    }

    /** @brief Exact FP16 widening preserving NaN payloads (matches RetainedPreAttentionDevice). */
    __device__ __forceinline__ float exactHalfWiden(std::uint16_t bits) noexcept
    {
        const std::uint32_t native = __float_as_uint(__half2float(__ushort_as_half(bits)));
        const std::uint32_t nan = (static_cast<std::uint32_t>(bits & 0x8000u) << 16u) | 0x7f800000u |
                                  (static_cast<std::uint32_t>(bits & 0x03ffu) << 13u);
        const std::uint32_t mask = 0u - static_cast<std::uint32_t>((bits & 0x7fffu) > 0x7c00u);
        return __uint_as_float(native ^ ((native ^ nan) & mask));
    }

    /** @brief Shared 256->1 exact half/BF16 tree reduction matching completeHalfOutput bit-for-bit. */
    __device__ __forceinline__ float reduceHalfTree256(float partial, float *lds_red, int tid) noexcept
    {
        lds_red[tid] = partial;
        __syncthreads();
        if (tid < 64)
            lds_red[tid] = (lds_red[tid] + lds_red[tid + 128]) + (lds_red[tid + 64] + lds_red[tid + 192]);
        __syncthreads();
        if (tid < 32)
        {
            float v = lds_red[tid] + lds_red[tid + 32];
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
                v += __shfl_down(v, stride, 32);
            if (tid == 0) lds_red[0] = v;
        }
        __syncthreads();
        return lds_red[0];
    }

    /** @brief Exact packed half2 representation of two FP32 scalars matching router_fp16_pack_hidden_pair. */
    __device__ __forceinline__ std::uint32_t packHalf2BitsExact(float h0, float h1) noexcept
    {
        const __half2 h = make_half2(__float2half_rn(h0), __float2half_rn(h1));
        return *reinterpret_cast<const std::uint32_t *>(&h);
    }

    /** @brief Parallel 4-row wave64/LDS exact 256->1 half/BF16 tree reduction (1 sync for all 4 rows!). */
    __device__ __forceinline__ void reduceHalfTree256Parallel4(
        const float (&partial)[4],
        int tile_rows,
        int row_base,
        int col,
        int N,
        float *output,
        float *lds_red, // >= 1024 floats
        int tid) noexcept
    {
#pragma unroll
        for (int r = 0; r < 4; ++r)
            if (r < tile_rows)
                lds_red[r * 256 + tid] = partial[r];
        __syncthreads();
        const int r = tid >> 6;     // 0..3 (1 full wave64 per row!)
        const int lane = tid & 63;  // 0..63
        if (r < tile_rows)
        {
            const int base = r * 256;
            float v = (lds_red[base + lane] + lds_red[base + lane + 128]) +
                      (lds_red[base + lane + 64] + lds_red[base + lane + 192]);
#if defined(__GFX9__)
            v += __shfl_down(v, 32, 64);
            if (lane < 32)
            {
#pragma unroll
                for (int stride = 16; stride > 0; stride >>= 1)
                    v += __shfl_down(v, stride, 32);
                if (lane == 0)
                    output[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(N) + static_cast<std::size_t>(col)] = v;
            }
#else
            lds_red[base + lane] = v;
#endif
        }
#if !defined(__GFX9__)
        __syncthreads();
        if (r < tile_rows && lane < 32)
        {
            const int base = r * 256;
            float v = lds_red[base + lane] + lds_red[base + lane + 32];
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
                v += __shfl_down(v, stride, 32);
            if (lane == 0)
                output[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(N) + static_cast<std::size_t>(col)] = v;
        }
#endif
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

    /**
     * @brief Parallel 8-row exact 256->1 half/BF16 tree reduction (1 sync for all <= 8 rows!).
     *
     * Matches `reduceHalfTree256` bit-for-bit across both wave64 (gfx906) and wave32 (gfx1100):
     *   d=128: (v[l]+v[l+128]), (v[l+64]+v[l+192]), (v[l+32]+v[l+160]), (v[l+96]+v[l+224])
     *   d=64 : (a0+a1), (b0+b1)
     *   d=32 : (a0+a1) + (b0+b1)
     *   d=16..1: __shfl_down(..., stride, 32)
     */
    __device__ __forceinline__ void reduceHalfTree256Parallel8(
        const float (&partial)[8],
        int tile_rows,
        int row_base,
        int col,
        int N,
        float *output,
        float *lds_red, // >= 2048 floats (8192 B)
        int tid) noexcept
    {
#pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            if (r >= tile_rows)
                break;
            lds_red[r * 256 + tid] = partial[r];
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        const int r = tid >> 5;    // 0..7 (1 32-lane sub-group per row)
        const int lane = tid & 31; // 0..31
        if (r < tile_rows)
        {
            const int base = r * 256 + lane;
            float l0 = lds_red[base + 0];
            float l1 = lds_red[base + 128];
            float l2 = lds_red[base + 64];
            float l3 = lds_red[base + 192];
            float l4 = lds_red[base + 32];
            float l5 = lds_red[base + 160];
            float l6 = lds_red[base + 96];
            float l7 = lds_red[base + 224];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(l0), "+v"(l1), "+v"(l2), "+v"(l3), "+v"(l4), "+v"(l5), "+v"(l6), "+v"(l7));
#endif
            float v = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
                v += __shfl_down(v, stride, 32);
            if (lane == 0)
            {
                output[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(N) +
                       static_cast<std::size_t>(col)] = v;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

    /**
     * @brief Exact 0-ULP floating projection for 1 column across all `live_rows`
     *        in 4-row tiles reusing `reduceHalfTree256Parallel4` (zero extra VGPR pressure!).
     */
    __device__ __forceinline__ void floatingProj1ColAllRows(
        const VerifierMatrixOperand &op,
        int col,
        int live_rows,
        const float *input,
        float *output,
        float *lds_red, // >= 1024 floats
        int tid) noexcept
    {
        const int K = op.k;
        const int N = op.n;
        for (int r_base = 0; r_base < live_rows; r_base += 4)
        {
            const int r_cnt = (live_rows - r_base < 4) ? (live_rows - r_base) : 4;
            if (op.encoding == WeightEncoding::BF16)
            {
                const auto *w = static_cast<const std::uint16_t *>(op.floating_weights) +
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
                float partial[4]{};
#pragma unroll 1
                for (int idx = tid; idx < K; idx += kThreads)
                {
                    const float wf = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(w + idx)) << 16u);
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        if (r < r_cnt)
                            partial[r] += input[static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(K) + idx] * wf;
                }
                reduceHalfTree256Parallel4(partial, r_cnt, r_base, col, N, output, lds_red, tid);
            }
            else if (op.encoding == WeightEncoding::FP16 && op.fp16_rne_activation)
            {
                const auto *w = static_cast<const std::uint16_t *>(op.floating_weights) +
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
                float partial[4]{};
#pragma unroll 1
                for (int idx = tid; idx < K; idx += kThreads)
                {
                    const float wf = exactHalfWiden(fast_cb::loadG16<true>(w + idx));
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        if (r < r_cnt)
                        {
                            const float xv = input[static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(K) + idx];
                            partial[r] += exactHalfWiden(__half_as_ushort(__float2half_rn(xv))) * wf;
                        }
                    }
                }
                reduceHalfTree256Parallel4(partial, r_cnt, r_base, col, N, output, lds_red, tid);
            }
            else if (op.encoding == WeightEncoding::FP16)
            {
                const auto *w = static_cast<const std::uint16_t *>(op.floating_weights) +
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
                float partial[4]{};
#pragma unroll 1
                for (int idx = tid; idx < K; idx += kThreads)
                {
                    const float wf = __half2float(__ushort_as_half(fast_cb::loadG16<true>(w + idx)));
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        if (r < r_cnt)
                            partial[r] += input[static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(K) + idx] * wf;
                }
                reduceHalfTree256Parallel4(partial, r_cnt, r_base, col, N, output, lds_red, tid);
            }
            else if (op.encoding == WeightEncoding::FP32)
            {
                const float *w = static_cast<const float *>(op.floating_weights) +
                                 static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
                for (int r = 0; r < r_cnt; ++r)
                {
                    const float *xr = input + static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(K);
                    const float val = floating_projection_native::row<8>(xr, w, K, lds_red, static_cast<unsigned>(tid), true);
                    if (tid == 0)
                        output[static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(N) + static_cast<std::size_t>(col)] = val;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
    }

    /**
     * @brief High-throughput 4-col x 4-row x-reusing 0-ULP BF16 projection (K==2560, exact half-tree).
     *
     * Loads `x` ONCE per k_step across all 4 columns (4x fewer activation loads) and folds all
     * 4 cols x <=4 rows = 16 outputs simultaneously in a single LDS barrier using 16-lane subgroups
     * (100% bit-identical to `floating_projection_native::row<8>`).
     */
    __device__ __forceinline__ void floatingProj4ColsBF16Exact(
        const void *floating_weights,
        int N_in,
        int col_base,
        int live_rows,
        const float *input,
        float *output,
        float *lds_red, // >= 4096 floats (16,384 B)
        int tid) noexcept
    {
        const int N = __builtin_amdgcn_readfirstlane(N_in);
        const auto *w_all = fast_cb::uniformPtr(static_cast<const std::uint16_t *>(floating_weights));
        const std::uint16_t *wc0 = w_all + static_cast<std::size_t>(col_base) * 2560u + static_cast<std::size_t>(tid);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const auto w_rsrc = fast_cb::makeSlcBufferRsrc(w_all);
        const std::uint32_t w_base_b = (static_cast<std::uint32_t>(col_base) * 2560u + static_cast<std::uint32_t>(tid)) * 2u;
#endif
        const int slot = tid >> 4; // 0..15
        const int lane = tid & 15; // 0..15
        const int out_c = slot >> 2;
        const int out_r = slot & 3;

#pragma unroll 1
        for (int r_base = 0; r_base < live_rows; r_base += 4)
        {
            const int r_cnt = __builtin_amdgcn_readfirstlane(
                (live_rows - r_base < 4) ? (live_rows - r_base) : 4);
            const float *x_base = input + static_cast<std::size_t>(r_base) * 2560u + static_cast<std::size_t>(tid);
            float p0[4]{};
            float p1[4]{};
            float p2[4]{};
            float p3[4]{};
#pragma unroll 1
            for (int k_step = 0; k_step < 10; ++k_step)
            {
                const int koff = k_step * 256;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                const std::uint32_t kb_off = w_base_b + static_cast<std::uint32_t>(koff) * 2u;
                const float w0 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadBufSlc16(w_rsrc, kb_off + 0u * 5120u)) << 16u);
                const float w1 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadBufSlc16(w_rsrc, kb_off + 1u * 5120u)) << 16u);
                const float w2 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadBufSlc16(w_rsrc, kb_off + 2u * 5120u)) << 16u);
                const float w3 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadBufSlc16(w_rsrc, kb_off + 3u * 5120u)) << 16u);
#else
                const float w0 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(wc0 + 0u * 2560u + koff)) << 16u);
                const float w1 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(wc0 + 1u * 2560u + koff)) << 16u);
                const float w2 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(wc0 + 2u * 2560u + koff)) << 16u);
                const float w3 = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(wc0 + 3u * 2560u + koff)) << 16u);
#endif
                const float *xp = x_base + koff;
                const float x0 = __uint_as_float(fast_cb::loadG32<false>(xp + 0u * 2560u));
                const float x1 = (r_cnt > 1) ? __uint_as_float(fast_cb::loadG32<false>(xp + 1u * 2560u)) : 0.0f;
                const float x2 = (r_cnt > 2) ? __uint_as_float(fast_cb::loadG32<false>(xp + 2u * 2560u)) : 0.0f;
                const float x3 = (r_cnt > 3) ? __uint_as_float(fast_cb::loadG32<false>(xp + 3u * 2560u)) : 0.0f;
                p0[0] += x0 * w0; p1[0] += x0 * w1; p2[0] += x0 * w2; p3[0] += x0 * w3;
                if (r_cnt > 1) { p0[1] += x1 * w0; p1[1] += x1 * w1; p2[1] += x1 * w2; p3[1] += x1 * w3; }
                if (r_cnt > 2) { p0[2] += x2 * w0; p1[2] += x2 * w1; p2[2] += x2 * w2; p3[2] += x2 * w3; }
                if (r_cnt > 3) { p0[3] += x3 * w0; p1[3] += x3 * w1; p2[3] += x3 * w2; p3[3] += x3 * w3; }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                if (r < r_cnt)
                {
                    lds_red[(0 * 4 + r) * 256 + tid] = p0[r];
                    lds_red[(1 * 4 + r) * 256 + tid] = p1[r];
                    lds_red[(2 * 4 + r) * 256 + tid] = p2[r];
                    lds_red[(3 * 4 + r) * 256 + tid] = p3[r];
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (out_r < r_cnt)
            {
                const int b0 = slot * 256 + lane;
                float a0 = ((lds_red[b0 + 0] + lds_red[b0 + 128]) + (lds_red[b0 + 64] + lds_red[b0 + 192])) +
                           ((lds_red[b0 + 32] + lds_red[b0 + 160]) + (lds_red[b0 + 96] + lds_red[b0 + 224]));
                const int b1 = b0 + 16;
                float a1 = ((lds_red[b1 + 0] + lds_red[b1 + 128]) + (lds_red[b1 + 64] + lds_red[b1 + 192])) +
                           ((lds_red[b1 + 32] + lds_red[b1 + 160]) + (lds_red[b1 + 96] + lds_red[b1 + 224]));
                float v = a0 + a1;
#pragma unroll
                for (int stride = 8; stride > 0; stride >>= 1)
                    v += __shfl_down(v, stride, 16);
                if (lane == 0)
                {
                    output[static_cast<std::size_t>(r_base + out_r) * static_cast<std::size_t>(N) +
                           static_cast<std::size_t>(col_base + out_c)] = v;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
    }

    /**
     * @brief High-throughput 8-row-reusing 0-ULP floating projection over `[col_begin, col_end)`
     *        taking only scalar/pointer metadata (avoids copying `DeviceNativeQuantisedMatrixDesc` SGPRs!).
     */
    __device__ __forceinline__ void floatingProjColsAllRows8Raw(
        const void *floating_weights,
        WeightEncoding encoding,
        bool fp16_rne_activation,
        int K_in,
        int N_in,
        int col_begin,
        int col_end,
        int live_rows,
        const float *input,
        float *output,
        float *lds_red, // >= 2048 floats
        int tid) noexcept
    {
        const int K = __builtin_amdgcn_readfirstlane(K_in);
        const int N = __builtin_amdgcn_readfirstlane(N_in);
        if (__builtin_expect(encoding == WeightEncoding::FP32 || K != 2560, 0))
        {
            VerifierMatrixOperand tmp{};
            tmp.encoding = encoding;
            tmp.fp16_rne_activation = fp16_rne_activation;
            tmp.k = K;
            tmp.n = N;
            tmp.floating_weights = floating_weights;
            for (int c = col_begin; c < col_end; ++c)
                floatingProj1ColAllRows(tmp, c, live_rows, input, output, lds_red, tid);
            return;
        }
        const auto *w_all = fast_cb::uniformPtr(static_cast<const std::uint16_t *>(floating_weights));
        const bool is_bf16 = (encoding == WeightEncoding::BF16);
        const bool is_fp16_rne = (encoding == WeightEncoding::FP16 && fp16_rne_activation);

#pragma unroll 1
        for (int r_base = 0; r_base < live_rows; r_base += 8)
        {
            const int r_cnt = __builtin_amdgcn_readfirstlane(
                (live_rows - r_base < 8) ? (live_rows - r_base) : 8);
#pragma unroll 1
            for (int c = col_begin; c < col_end; ++c)
            {
                const std::uint16_t *wc = w_all + static_cast<std::size_t>(c) * 2560u + static_cast<std::size_t>(tid);
                float partial[8]{};
#pragma unroll 1
                for (int k_step = 0; k_step < 10; k_step += 2)
                {
                    const std::uint16_t w0 = fast_cb::loadG16<false>(wc + (k_step + 0) * 256);
                    const std::uint16_t w1 = fast_cb::loadG16<false>(wc + (k_step + 1) * 256);
                    const std::uint16_t wb[2] = {w0, w1};
#pragma unroll
                    for (int kk = 0; kk < 2; ++kk)
                    {
                        const int idx = tid + (k_step + kk) * 256;
                        const float wf = is_bf16
                            ? __uint_as_float(static_cast<std::uint32_t>(wb[kk]) << 16u)
                            : (is_fp16_rne ? exactHalfWiden(wb[kk]) : __half2float(__ushort_as_half(wb[kk])));
                        const float *xp = input + static_cast<std::size_t>(r_base) * 2560u + static_cast<std::size_t>(idx);
#pragma unroll
                        for (int r = 0; r < 8; ++r)
                        {
                            if (r >= r_cnt)
                                break;
                            const float xv = __uint_as_float(fast_cb::loadG32<false>(xp + static_cast<std::size_t>(r) * 2560u));
                            if (is_fp16_rne)
                                partial[r] += exactHalfWiden(__half_as_ushort(__float2half_rn(xv))) * wf;
                            else
                                partial[r] += xv * wf;
                        }
                    }
                }
                reduceHalfTree256Parallel8(partial, r_cnt, r_base, c, N, output, lds_red, tid);
            }
        }
    }

    /**
     * @brief High-throughput 8-row-reusing 0-ULP floating projection over `[col_begin, col_end)`.
     */
    __device__ __forceinline__ void floatingProjColsAllRows8(
        const VerifierMatrixOperand &op,
        int col_begin,
        int col_end,
        int live_rows,
        const float *input,
        float *output,
        float *lds_red, // >= 2048 floats
        int tid) noexcept
    {
        floatingProjColsAllRows8Raw(
            op.floating_weights, op.encoding, op.fp16_rne_activation, op.k, op.n,
            col_begin, col_end, live_rows, input, output, lds_red, tid);
    }

    /** @brief Exact 0-ULP single `(row, col)` floating-point dot-product across 256 threads. */
    __device__ __forceinline__ void floatingProjOneTask(
        const VerifierMatrixOperand &op,
        int row,
        int col,
        const float *input,
        float *output,
        float *lds_red,
        int tid) noexcept
    {
        const int K = op.k;
        const int N = op.n;
        const float *x = input + static_cast<std::size_t>(row) * static_cast<std::size_t>(K);
        float value = 0.0f;
        if (op.encoding == WeightEncoding::FP32)
        {
            const float *w = static_cast<const float *>(op.floating_weights) +
                             static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
            value = floating_projection_native::row<8>(x, w, K, lds_red, static_cast<unsigned>(tid), true);
        }
        else if (op.encoding == WeightEncoding::FP16 && op.fp16_rne_activation)
        {
            const std::uint16_t *w = static_cast<const std::uint16_t *>(op.floating_weights) +
                                     static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
            float partial = 0.0f;
            for (int idx = tid; idx < K; idx += kThreads)
            {
                const std::uint16_t hx = __half_as_ushort(__float2half_rn(x[idx]));
                partial += exactHalfWiden(hx) * exactHalfWiden(fast_cb::loadG16<false>(w + idx));
            }
            value = reduceHalfTree256(partial, lds_red, tid);
        }
        else if (op.encoding == WeightEncoding::FP16)
        {
            const std::uint16_t *w = static_cast<const std::uint16_t *>(op.floating_weights) +
                                     static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
            float partial = 0.0f;
            for (int idx = tid; idx < K; idx += kThreads)
                partial += x[idx] * __half2float(__ushort_as_half(fast_cb::loadG16<false>(w + idx)));
            value = reduceHalfTree256(partial, lds_red, tid);
        }
        else if (op.encoding == WeightEncoding::BF16)
        {
            const std::uint16_t *w = static_cast<const std::uint16_t *>(op.floating_weights) +
                                     static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
            float partial = 0.0f;
            for (int idx = tid; idx < K; idx += kThreads)
                partial += x[idx] * __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<false>(w + idx)) << 16u);
            value = reduceHalfTree256(partial, lds_red, tid);
        }
        if (tid == 0)
            output[static_cast<std::size_t>(row) * static_cast<std::size_t>(N) + static_cast<std::size_t>(col)] = value;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

    /**
     * @brief Exact 0-ULP floating-point [N, K] projection across `live_rows` matching serial-M1:
     *        - Small N (`N <= 16`: HC_Injection N=4, GDN w_a/w_b N=8): full `live * N` CTA parallelism
     *          (32-64 CTAs) preserving exact `floating_projection_native::row<8>` / `completeHalfOutput`.
     *        - Large N (`N > 16`: QSA qsa_key N=128, qsa_query N=512 BF16): 4-row weight reuse
     *          (`256-1024` CTAs saturating all 60 CUs) with 1-sync parallel wave64 reduction!
     */
    __device__ __forceinline__ void floatingProjMultiRow(
        const VerifierMatrixOperand &op,
        int live_rows,
        const float *input,
        float *output,
        float *lds_red,
        int cta_offset = 0,
        int cta_count = 0) noexcept // >= 1024 floats
    {
        if (live_rows <= 0 || op.encoding == WeightEncoding::Absent)
            return;
        const int bid = static_cast<int>(blockIdx.x) - cta_offset;
        const int stride_ctas = (cta_count > 0) ? cta_count : static_cast<int>(gridDim.x);
        if (bid < 0 || bid >= stride_ctas)
            return;
        const int tid = static_cast<int>(threadIdx.x);
        const int K = op.k;
        const int N = op.n;

        // Small-N fast parallel path (HC_Injection N=4 -> 32 tasks, GDN w_a/w_b N=8 -> 64 tasks!)
        if (N <= 16 || live_rows == 1)
        {
            const int total_tasks = live_rows * N;
            for (int task = bid; task < total_tasks; task += stride_ctas)
            {
                const int row = task / N;
                const int col = task - row * N;
                floatingProjOneTask(op, row, col, input, output, lds_red, tid);
            }
            return;
        }

        // Large-N multi-row weight-reusing path (4 rows/tile -> 256-1024 CTAs + 1-sync parallel reduction!)
        const int r_tiles = (live_rows + 3) >> 2;
        const int total_tasks = N * r_tiles;
        for (int task = bid; task < total_tasks; task += stride_ctas)
        {
            const int col = task % N;
            const int r_tile = task / N;
            const int row_base = r_tile << 2;
            const int tile_rows = (live_rows - row_base < 4) ? (live_rows - row_base) : 4;

            if (op.encoding == WeightEncoding::BF16)
            {
                const std::uint16_t *w = static_cast<const std::uint16_t *>(op.floating_weights) +
                                         static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
                float partial[4]{};
                for (int idx = tid; idx < K; idx += kThreads)
                {
                    const float wf = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<false>(w + idx)) << 16u);
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        if (r < tile_rows)
                            partial[r] += input[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(K) + idx] * wf;
                }
                reduceHalfTree256Parallel4(partial, tile_rows, row_base, col, N, output, lds_red, tid);
            }
            else if (op.encoding == WeightEncoding::FP16 && op.fp16_rne_activation)
            {
                const std::uint16_t *w = static_cast<const std::uint16_t *>(op.floating_weights) +
                                         static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
                float partial[4]{};
                for (int idx = tid; idx < K; idx += kThreads)
                {
                    const float wf = exactHalfWiden(fast_cb::loadG16<false>(w + idx));
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        if (r < tile_rows)
                        {
                            const float xv = input[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(K) + idx];
                            partial[r] += exactHalfWiden(__half_as_ushort(__float2half_rn(xv))) * wf;
                        }
                    }
                }
                reduceHalfTree256Parallel4(partial, tile_rows, row_base, col, N, output, lds_red, tid);
            }
            else if (op.encoding == WeightEncoding::FP16)
            {
                const std::uint16_t *w = static_cast<const std::uint16_t *>(op.floating_weights) +
                                         static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
                float partial[4]{};
                for (int idx = tid; idx < K; idx += kThreads)
                {
                    const float wf = __half2float(__ushort_as_half(fast_cb::loadG16<false>(w + idx)));
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        if (r < tile_rows)
                            partial[r] += input[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(K) + idx] * wf;
                }
                reduceHalfTree256Parallel4(partial, tile_rows, row_base, col, N, output, lds_red, tid);
            }
            else if (op.encoding == WeightEncoding::FP32)
            {
                const float *w = static_cast<const float *>(op.floating_weights) +
                                 static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
                for (int r = 0; r < tile_rows; ++r)
                {
                    const float *xr = input + static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(K);
                    const float val = floating_projection_native::row<8>(xr, w, K, lds_red, static_cast<unsigned>(tid), true);
                    if (tid == 0)
                        output[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(N) + static_cast<std::size_t>(col)] = val;
                    __syncthreads();
                }
            }
        }
    }

    /** @brief Fused BranchRMSNorm publication writing FP32 normalized_out + exact width-32 SingleQ8 in one pass. */
    struct ROCmQuantizedNormPublication
    {
        float *normalized;
        std::int8_t *norm_q8;
        float2 *norm_meta;
        __device__ __forceinline__ void publish(std::uint64_t index, float value) const noexcept
        {
            normalized[index] = value;
            quantizeBlock32Exact<false>(
                value, norm_q8, norm_meta,
                static_cast<std::size_t>(index),
                static_cast<std::size_t>(index >> 5));
        }
    };

    /**
     * @brief Execute the complete 0-ULP HyperConnection Prefix (Phases 1-3) for `live` rows:
     *        - Phase 1: Fused ResidualWrite + zero-stack register-cached BranchRMSNorm + SingleQ8
     *        - Phase 2a: Full-parallel HC Injection [4, 4H] (32 CTAs FP32 or fast Q8_0)
     *        - Phase 2b: CTA-parallel Split-K HC_Down [R, 4H] (160 CTAs!)
     *        - Phase 2c: Fused ascending HC_Down fold + exact /4-SiLU + TwoTermQ8
     *        - Phase 3: Fused TwoTermQ8 HC_Up + ResidualRead + mixed_q8 (+ mixedHalf2 for MoE FP16 router!)
     *          in one single 160-CTA pass with ZERO intermediate gridBarrier and ZERO read_logits HBM reload!
     */
    template <int DownCB = -1, int UpCB = -1, bool MoEMixedReciprocal = false>
    __device__ __forceinline__ void executeVerifierHCPrefix(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_buf,
        unsigned &barrier_phase) noexcept
    {
        const int H = __builtin_amdgcn_readfirstlane(hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(hc.low_rank);
        const int tid = static_cast<int>(threadIdx.x);
        const unsigned grid_size = gridDim.x;
        const int blocks4h = (4 * H) >> 5;
        const int down_kb = (hc.hc_down.k_partitions > 0)
            ? ((hc.hc_down.k_partitions > blocks4h) ? blocks4h : hc.hc_down.k_partitions)
            : 1;
        const int down_stride = (blocks4h + down_kb - 1) / down_kb;
        const bool use_cta_splitk_down =
            fast_cb::kHasFastPath<DownCB> && (down_kb > 1) && (down_kb <= kMaxSplitKDown) &&
            ((R & 15) == 0) && (down_stride <= 20);
        const int q8_down_ntiles = R >> 5;
        const int q8_down_tasks = down_kb * q8_down_ntiles;
        const bool use_fast_q8_down =
            (DownCB == 19) && use_cta_splitk_down && ((R & 31) == 0) &&
            ((down_stride & 3) == 0) && (down_stride <= 20) &&
            (blocks4h == down_kb * down_stride);
        const bool use_splitk_down_path = (DownCB == 19) ? use_fast_q8_down : use_cta_splitk_down;

        // Phase 1: Fused Optional ResidualWrite + 16B float4 Coalesced BranchRMSNorm + 8-Lane Quad Q8.
        const int total_branches = live * 4;
        {
            std::int8_t *norm_q8 = sc.normQ8();
            float2 *norm_meta = sc.normMeta();
            for (int task = static_cast<int>(blockIdx.x); task < total_branches; task += static_cast<int>(grid_size))
            {
                const int row = task >> 2;
                const int branch = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * static_cast<std::size_t>(H);
                const float *branch_gain = hc.norm_gain + static_cast<std::size_t>(branch) * static_cast<std::size_t>(H);
                if (__builtin_expect(H == 2560, 1))
                {
                    float *lds_vals = lds_buf + 256;
                    auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
                    if (hc.has_previous_write)
                    {
                        const float gate = qwen4exp::branch_norm_native::residualGate(hc.prev_write_gates[task]);
                        const float *res = hc.prev_write_residual + base;
                        const float *blk = hc.prev_write_block + static_cast<std::size_t>(row) * 2560u;
                        float *dst = hc.trunk_out + base;
#pragma unroll 1
                        for (int q = tid; q < 640; q += kThreads)
                        {
                            const uint4 rvu = fast_cb::loadG4<false>(res + (q << 2));
                            const uint4 bvu = fast_cb::loadG4<false>(blk + (q << 2));
                            float4 v4;
                            v4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                            v4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                            v4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                            v4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                            lds_vals4[q] = v4;
                            reinterpret_cast<float4 *>(dst)[q] = v4;
                        }
                    }
                    else
                    {
                        const float *src = hc.trunk_out + base;
#pragma unroll 1
                        for (int q = tid; q < 640; q += kThreads)
                        {
                            const uint4 svu = fast_cb::loadG4<false>(src + (q << 2));
                            lds_vals4[q] = make_float4(
                                __uint_as_float(svu.x), __uint_as_float(svu.y),
                                __uint_as_float(svu.z), __uint_as_float(svu.w));
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    float partial = 0.0f;
                    {
                        float v0 = lds_vals[tid + 0 * 256], v1 = lds_vals[tid + 1 * 256];
                        float v2 = lds_vals[tid + 2 * 256], v3 = lds_vals[tid + 3 * 256];
                        float v4 = lds_vals[tid + 4 * 256], v5 = lds_vals[tid + 5 * 256];
                        float v6 = lds_vals[tid + 6 * 256], v7 = lds_vals[tid + 7 * 256];
                        float v8 = lds_vals[tid + 8 * 256], v9 = lds_vals[tid + 9 * 256];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4),
                                          "+v"(v5), "+v"(v6), "+v"(v7), "+v"(v8), "+v"(v9));
#endif
                        partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                        partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                        partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                        partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
                        partial = fmaf(v8, v8, partial); partial = fmaf(v9, v9, partial);
                    }
                    const float sum = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        partial, lds_buf, static_cast<unsigned>(tid), true);
                    const float inv = qwen4exp::branch_norm_native::normalizationInverse(sum, 2560, hc.hc_eps);
#pragma unroll 1
                    for (int q = tid; q < 640; q += kThreads)
                    {
                        const float4 v4 = lds_vals4[q];
                        const uint4 gu = fast_cb::loadG4<false>(branch_gain + (q << 2));
                        float4 nv4;
                        nv4.x = qwen4exp::branch_norm_native::normalizedElement(v4.x, inv, __uint_as_float(gu.x));
                        nv4.y = qwen4exp::branch_norm_native::normalizedElement(v4.y, inv, __uint_as_float(gu.y));
                        nv4.z = qwen4exp::branch_norm_native::normalizedElement(v4.z, inv, __uint_as_float(gu.z));
                        nv4.w = qwen4exp::branch_norm_native::normalizedElement(v4.w, inv, __uint_as_float(gu.w));
                        reinterpret_cast<float4 *>(hc.normalized_out + base)[q] = nv4;
                        quantizeQuad8LaneExact(
                            nv4, norm_q8 + base + static_cast<std::size_t>(q << 2),
                            norm_meta, (base >> 5) + static_cast<std::size_t>(q >> 3), q & 7);
                    }
                    if (task + static_cast<int>(grid_size) < total_branches)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                else
                {
                    const ROCmQuantizedNormPublication norm_pub{hc.normalized_out, norm_q8, norm_meta};
                    if (hc.has_previous_write)
                    {
                        const float gate = qwen4exp::branch_norm_native::residualGate(hc.prev_write_gates[task]);
                        const qwen4exp::branch_norm_native::ResidualBranchInput input{
                            hc.prev_write_residual + base,
                            hc.prev_write_block + static_cast<std::size_t>(row) * static_cast<std::size_t>(H),
                            hc.trunk_out + base,
                            gate};
                        qwen4exp::branch_norm_native::taskFromBranchInput<
                            decltype(input), ROCmQuantizedNormPublication,
                            qwen4exp::branch_norm_native::Logical256NormalizedOutput,
                            qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                            input, branch_gain, norm_pub, H, hc.hc_eps,
                            static_cast<std::uint64_t>(task), lds_buf, static_cast<unsigned>(tid), true);
                    }
                    else
                    {
                        const qwen4exp::branch_norm_native::RetainedBranchInput input{hc.trunk_out + base};
                        qwen4exp::branch_norm_native::taskFromBranchInput<
                            decltype(input), ROCmQuantizedNormPublication,
                            qwen4exp::branch_norm_native::Logical256NormalizedOutput,
                            qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                            input, branch_gain, norm_pub, H, hc.hc_eps,
                            static_cast<std::uint64_t>(task), lds_buf, static_cast<unsigned>(tid), true);
                    }
                }
            }
        }
        gridBarrierEx(sc.bar, grid_size, barrier_phase, static_cast<int>(blockIdx.x) < total_branches);

        // Phase 2a + 2b: 1-Wave 160-CTA pair/hp 1024B-Coalesced 1.00x-HBM2 HC_Down (Q8_0) +
        // 20-CTA Overlapped P2a Injection (bid 160..grid-1), backed by general 16-col split-K for non-Q8!
        const int down_n_tiles = R >> 4;
        const int down_total_tasks = down_n_tiles * down_kb;

        const bool has_inj = (hc.injection.encoding != WeightEncoding::Absent && hc.injection_out != nullptr);
        const bool fast_q8_inj_m1 =
            has_inj && fast_cb::kHasFastPath<DownCB> &&
            (hc.injection.encoding == WeightEncoding::NativeQuantised) &&
            (live == 1) && (hc.injection.n == 4) &&
            (hc.injection.k_partitions >= 1) && (hc.injection.k_partitions <= 64);
        const bool overlap_inj =
            has_inj && use_splitk_down_path &&
            ((hc.injection.encoding != WeightEncoding::NativeQuantised && hc.injection.n == 4) || fast_q8_inj_m1);

        auto runFastQ8InjM1 = [&]() __attribute__((always_inline)) {
            if constexpr (fast_cb::kHasFastPath<DownCB>)
            {
                const int inj_kb = (hc.injection.k_partitions > blocks4h) ? blocks4h : hc.injection.k_partitions;
                const int inj_stride = (blocks4h + inj_kb - 1) / inj_kb;
                const int col = tid & 3;
                const int p = tid >> 2;
                float part = 0.0f;
                if (p < inj_kb)
                {
                    const auto up_i = fast_cb::hoistUniformPlanes(hc.injection.quantised, 4u);
                    const std::int8_t *nq = sc.normQ8();
                    const float2 *nm = sc.normMeta();
                    const int b0 = p * inj_stride;
                    const int b1 = (b0 + inj_stride < blocks4h) ? (b0 + inj_stride) : blocks4h;
                    if (b0 < b1)
                    {
                        auto cur = fast_cb::prefetchFastBlock<DownCB, false>(
                            up_i, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b + 1 < b1; ++b)
                        {
                            const auto nxt = fast_cb::prefetchFastBlock<DownCB, false>(
                                up_i, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::size_t lin = static_cast<std::size_t>(b) * 4u + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<DownCB>(cur, up_i, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            const std::size_t boff = static_cast<std::size_t>(b) * 32u;
                            part = fast_cb::accumulateFastBlockSingleRow<DownCB>(
                                part, w, s_lo, s_hi,
                                fast_cb::loadActInt4(nq + boff), fast_cb::loadActInt4(nq + boff + 16u), nm[b]);
                            cur = nxt;
                        }
                        {
                            const int b = b1 - 1;
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::size_t lin = static_cast<std::size_t>(b) * 4u + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<DownCB>(cur, up_i, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            const std::size_t boff = static_cast<std::size_t>(b) * 32u;
                            part = fast_cb::accumulateFastBlockSingleRow<DownCB>(
                                part, w, s_lo, s_hi,
                                fast_cb::loadActInt4(nq + boff), fast_cb::loadActInt4(nq + boff + 16u), nm[b]);
                        }
                    }
                    lds_buf[p * 4 + col] = part;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < 4)
                {
                    hc.injection_out[tid] = foldOrderedAsc(0.0f, lds_buf + tid, 4u, inj_kb);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        };

        if (has_inj && !overlap_inj)
        {
            if (fast_q8_inj_m1)
            {
                if (blockIdx.x == 0u)
                    runFastQ8InjM1();
            }
            else if (hc.injection.encoding == WeightEncoding::NativeQuantised)
            {
                if constexpr (fast_cb::kHasFastPath<DownCB>)
                {
                    orderedQuantisedProjCompactFallback<DownCB>(
                        hc.injection.quantised, hc.injection.k_partitions, live, 4, 4 * H,
                        sc.normQ8(), sc.normMeta(), decoder, hc.injection_out);
                }
                else
                {
                    orderedQuantisedProjMultiRow<DownCB, false>(
                        hc.injection.quantised, hc.injection.k_partitions, live, 4, 4 * H,
                        sc.normQ8(), sc.normMeta(), decoder, lds_buf,
                        DirectRowMajorStore{hc.injection_out, 4});
                }
            }
            else
            {
                floatingProjMultiRow(hc.injection, live, hc.normalized_out, hc.injection_out, lds_buf);
            }
        }

        if constexpr (DownCB == 19)
        {
            if (use_fast_q8_down)
            {
                {
                    const int bid = static_cast<int>(blockIdx.x);
                    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                    const int lc = (tid >> 1) & 31;
                    const int hp = tid & 1;
                    const int i4_per_row = down_stride << 1;
                    const std::uint8_t *wp = fast_cb::uniformPtr(hc.hc_down.quantised.payload);
                    const auto *ws = fast_cb::uniformPtr(
                        static_cast<const std::uint16_t *>(hc.hc_down.quantised.scales));
                    const std::int8_t *norm_q8 = sc.normQ8();
                    const float2 *norm_meta = sc.normMeta();
                    float *partials = sc.hcDownPartials();

                    auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_buf);       // [0..1279] floats (<= 8*20*32 B)
                    float *lds_scale = lds_buf + 1280;                           // [1280..1439] floats (<= 8*20*4 B)
                    float *lds_win = lds_buf + 1440;                             // [1440..2463] floats (4*8*32)
                    const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8_u4);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(wp);
#endif
#pragma unroll 1
                    for (int bid_task = bid; bid_task < q8_down_tasks; bid_task += static_cast<int>(grid_size))
                    {
                        const int p = bid_task / q8_down_ntiles;
                        const int n_tile = bid_task - p * q8_down_ntiles;
                        const int b_begin = p * down_stride;
                        const int col_base = n_tile << 5;
                        const int col = col_base + lc;

#pragma unroll 1
                        for (int r_base = 0; r_base < live; r_base += 8)
                        {
                            const int r_cnt = __builtin_amdgcn_readfirstlane(
                                (live - r_base < 8) ? (live - r_base) : 8);
                            {
                                const int jq = tid & 63;
                                const int rq = tid >> 6;
                                if (jq < i4_per_row)
                                {
#pragma unroll 1
                                    for (int rr = 0; rr < r_cnt; rr += 4)
                                    {
                                        const int r = rr + rq;
                                        if (r < r_cnt)
                                        {
                                            const auto *g_row = reinterpret_cast<const uint4 *>(
                                                norm_q8 + static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(4 * H) +
                                                static_cast<std::size_t>(b_begin) * 32u);
                                            lds_q8_u4[r * i4_per_row + jq] = fast_cb::loadG4<false>(g_row + jq);
                                        }
                                    }
                                }
                                const int rm = tid >> 5;
                                const int bm = tid & 31;
                                if (rm < r_cnt && bm < down_stride)
                                {
                                    lds_scale[rm * down_stride + bm] = norm_meta[
                                        static_cast<std::size_t>(r_base + rm) * static_cast<std::size_t>(blocks4h) +
                                        static_cast<std::size_t>(b_begin + bm)].x;
                                }
                            }
                            const std::uint32_t lin0 =
                                static_cast<std::uint32_t>(b_begin + wave) * static_cast<std::uint32_t>(R) +
                                static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            uint4 w_cur = fast_cb::loadBufSlc4(r_wp, lin0 * 32u + static_cast<std::uint32_t>(hp) * 16u);
#else
                            uint4 w_cur = fast_cb::loadG4<true>(wp + static_cast<std::size_t>(lin0) * 32u + static_cast<std::size_t>(hp) * 16u);
#endif
                            std::uint16_t s_cur = (hp == 0) ? fast_cb::loadG16<false>(ws + lin0) : 0u;
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                            float acc = 0.0f;
#pragma unroll 1
                            for (int kb_base = 0; kb_base < down_stride; kb_base += 4)
                            {
                                uint4 w_nxt{};
                                std::uint16_t s_nxt = 0u;
                                if (kb_base + 4 < down_stride)
                                {
                                    const std::uint32_t lin_nxt =
                                        static_cast<std::uint32_t>(b_begin + kb_base + 4 + wave) * static_cast<std::uint32_t>(R) +
                                        static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                    w_nxt = fast_cb::loadBufSlc4(r_wp, lin_nxt * 32u + static_cast<std::uint32_t>(hp) * 16u);
#else
                                    w_nxt = fast_cb::loadG4<true>(wp + static_cast<std::size_t>(lin_nxt) * 32u + static_cast<std::size_t>(hp) * 16u);
#endif
                                    if (hp == 0)
                                        s_nxt = fast_cb::loadG16<false>(ws + lin_nxt);
                                }
                                unsigned s_u = s_cur;
#if defined(__HIP_DEVICE_COMPILE__)
                                asm volatile("" : "+v"(s_u));
#endif
                                const float ws_f = (hp == 0)
                                    ? __half2float(__ushort_as_half(static_cast<std::uint16_t>(s_u))) : 0.0f;
                                const int wx = static_cast<int>(w_cur.x);
                                const int wy = static_cast<int>(w_cur.y);
                                const int wz = static_cast<int>(w_cur.z);
                                const int ww = static_cast<int>(w_cur.w);
                                const int kb = kb_base + wave;
#pragma unroll 1
                                for (int r = 0; r < r_cnt; ++r)
                                {
                                    const int lidx = r * down_stride + kb;
                                    const int4 av = lds_q8_i4[lidx * 2 + hp];
                                    const float as = (hp == 0) ? lds_scale[lidx] : 0.0f;
                                    int d = 0;
                                    d = rocm_integer_contract::signedDot4(av.x, wx, d);
                                    d = rocm_integer_contract::signedDot4(av.y, wy, d);
                                    d = rocm_integer_contract::signedDot4(av.z, wz, d);
                                    d = rocm_integer_contract::signedDot4(av.w, ww, d);
                                    const int full = pairSumXor1(d);
                                    if (hp == 0)
                                    {
                                        lds_win[(wave * 8 + r) * 32 + lc] =
                                            device_native_quantised_contract::singleScaleBlock(full, ws_f, as);
                                    }
                                }
                                w_cur = w_nxt;
                                s_cur = s_nxt;
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                                if (tid < r_cnt * 32)
                                {
                                    const int fr = tid >> 5;
                                    const int flc = tid & 31;
                                    float f0 = lds_win[(0 * 8 + fr) * 32 + flc];
                                    float f1 = lds_win[(1 * 8 + fr) * 32 + flc];
                                    float f2 = lds_win[(2 * 8 + fr) * 32 + flc];
                                    float f3 = lds_win[(3 * 8 + fr) * 32 + flc];
#if defined(__HIP_DEVICE_COMPILE__)
                                    asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3));
#endif
                                    acc = device_fp32_contract::add(acc, f0);
                                    acc = device_fp32_contract::add(acc, f1);
                                    acc = device_fp32_contract::add(acc, f2);
                                    acc = device_fp32_contract::add(acc, f3);
                                }
                                if (kb_base + 4 < down_stride)
                                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            }
                            if (tid < r_cnt * 32)
                            {
                                const int fr = tid >> 5;
                                const int flc = tid & 31;
                                // Contiguous-p layout: partials[(blk * down_kb + p) * 32 + flc] -> contiguous in P2c!
                                const std::size_t blk =
                                    static_cast<std::size_t>(r_base + fr) * static_cast<std::size_t>(q8_down_ntiles) +
                                    static_cast<std::size_t>(n_tile);
                                partials[(blk * static_cast<std::size_t>(down_kb) + static_cast<std::size_t>(p)) * 32u +
                                         static_cast<std::size_t>(flc)] = acc;
                            }
                            if (r_base + 8 < live)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                        if (bid_task + static_cast<int>(grid_size) < q8_down_tasks)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    if (overlap_inj)
                    {
                        if (static_cast<int>(grid_size) > q8_down_tasks)
                        {
                            if (bid >= q8_down_tasks)
                            {
                                const int inj_bid = bid - q8_down_tasks;
                                const int inj_gdim = static_cast<int>(grid_size) - q8_down_tasks;
                                if (fast_q8_inj_m1)
                                {
                                    if (inj_bid == 0)
                                        runFastQ8InjM1();
                                }
                                else
                                {
                                    const int inj_tasks = live * 4;
                                    for (int ti = inj_bid; ti < inj_tasks; ti += inj_gdim)
                                        floatingProjOneTask(hc.injection, ti >> 2, ti & 3, hc.normalized_out, hc.injection_out, lds_buf, tid);
                                }
                            }
                        }
                        else
                        {
                            if (bid < q8_down_tasks)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            const int rem = q8_down_tasks % static_cast<int>(grid_size);
                            const int bid_rot = (bid >= rem) ? (bid - rem) : (bid + static_cast<int>(grid_size) - rem);
                            if (fast_q8_inj_m1)
                            {
                                if (bid_rot == 0)
                                    runFastQ8InjM1();
                            }
                            else
                            {
                                const int inj_tasks = live * 4;
                                for (int ti = bid_rot; ti < inj_tasks; ti += static_cast<int>(grid_size))
                                    floatingProjOneTask(hc.injection, ti >> 2, ti & 3, hc.normalized_out, hc.injection_out, lds_buf, tid);
                            }
                        }
                    }
                }
            }
            else
            {
                orderedQuantisedProjCompactFallback<DownCB>(
                    hc.hc_down.quantised, hc.hc_down.k_partitions, live, R, 4 * H,
                    sc.normQ8(), sc.normMeta(), decoder, hc.raw_down_out);
            }
        }
        else if constexpr (fast_cb::kHasFastPath<DownCB>)
        {
            if (use_cta_splitk_down)
            {
                const auto up = fast_cb::hoistUniformPlanes(hc.hc_down.quantised, static_cast<std::uint32_t>(R));
                const std::int8_t *norm_q8 = sc.normQ8();
                const float2 *norm_meta = sc.normMeta();
                float *partials = sc.hcDownPartials();
                const int lc = tid & 15;
                const int g = tid >> 4;

                // Run all `down_total_tasks` (320) in a clean register-isolated loop FIRST;
                // idle Wave-2 CTAs (blockIdx.x >= down_total_tasks % grid_size) then immediately
                // absorb `P2a` injection right after their Wave-1 task with ZERO live-range overlap!
                for (int task = static_cast<int>(blockIdx.x); task < down_total_tasks; task += static_cast<int>(grid_size))
                {
                    const int n_tile = task % down_n_tiles;
                    const int p = task / down_n_tiles;
                    const int col = (n_tile << 4) + lc;
                    const int b_begin = p * down_stride;
                    const int b_end = (b_begin + down_stride < blocks4h) ? (b_begin + down_stride) : blocks4h;
                    const int n_b = b_end - b_begin;
                    if (n_b <= 0)
                        continue;

                    const bool has0 = (g < n_b);
                    const bool has1 = (g + 16 < n_b);
                    const int blk0 = b_begin + g;
                    const int blk1 = b_begin + 16 + g;
                    const int i4_per_row = n_b << 1;

#pragma unroll 1
                    for (int r_base = 0; r_base < live; r_base += 8)
                    {
                        const int r_cnt = (live - r_base < 8) ? (live - r_base) : 8;
                        // Stage all r_cnt * n_b (<= 160) norm_q8/norm_meta blocks into lds_buf[0..1599]
                        // via 256-thread 16B loadG4 (4 rows in parallel -> 2 iters, scoped so ZERO tid bitfields survive!).
                        auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_buf);
                        auto *lds_meta = reinterpret_cast<float2 *>(lds_q8_u4 + r_cnt * i4_per_row);
                        {
                            const int jq = tid & 63;
                            const int rq = tid >> 6;
                            if (jq < i4_per_row)
                            {
#pragma unroll 1
                                for (int rr = 0; rr < r_cnt; rr += 4)
                                {
                                    const int r = rr + rq;
                                    if (r < r_cnt)
                                    {
                                        const auto *g_row = reinterpret_cast<const uint4 *>(
                                            norm_q8 + static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(4 * H) +
                                            static_cast<std::size_t>(b_begin) * 32u);
                                        lds_q8_u4[r * i4_per_row + jq] = fast_cb::loadG4<false>(g_row + jq);
                                    }
                                }
                            }
                            const int rm = tid >> 5;
                            const int bm = tid & 31;
                            if (rm < r_cnt && bm < n_b)
                            {
                                lds_meta[rm * n_b + bm] = norm_meta[
                                    static_cast<std::size_t>(r_base + rm) * static_cast<std::size_t>(blocks4h) +
                                    static_cast<std::size_t>(b_begin + bm)];
                            }
                        }
                        // Issue weight prefetch for blk0 overlapped with LDS staging; keep raw1 in a disjoint scope!
                        fast_cb::FastBlockRaw<DownCB> raw0{};
                        if (has0)
                            raw0 = fast_cb::prefetchFastBlock<DownCB, false>(
                                up, static_cast<std::uint32_t>(blk0), static_cast<std::uint32_t>(col));
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8_u4);
                        float c0[8]{};
                        float c1[8]{};
                        if (has0)
                        {
                            std::int32_t w0[8];
                            float s0_lo = 0.0f, s0_hi = 0.0f;
                            const std::size_t lin0 =
                                static_cast<std::size_t>(blk0) * static_cast<std::size_t>(up.n) +
                                static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<DownCB>(raw0, up, lin0, decoder, nullptr, nullptr, w0, s0_lo, s0_hi);
#pragma unroll
                            for (int r = 0; r < 8; ++r)
                            {
                                if (r < r_cnt)
                                {
                                    const int lidx = r * n_b + g;
                                    c0[r] = fast_cb::fastBlockContributionSingleRow<DownCB>(
                                        w0, s0_lo, s0_hi,
                                        lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                                }
#if defined(__HIP_DEVICE_COMPILE__)
                                if (r == 1 || r == 3 || r == 5)
                                    asm volatile("" : "+v"(w0[0]), "+v"(w0[4]));
#endif
                            }
                        }
                        if (has1)
                        {
                            const auto raw1 = fast_cb::prefetchFastBlock<DownCB, false>(
                                up, static_cast<std::uint32_t>(blk1), static_cast<std::uint32_t>(col));
                            std::int32_t w1[8];
                            float s1_lo = 0.0f, s1_hi = 0.0f;
                            const std::size_t lin1 =
                                static_cast<std::size_t>(blk1) * static_cast<std::size_t>(up.n) +
                                static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<DownCB>(raw1, up, lin1, decoder, nullptr, nullptr, w1, s1_lo, s1_hi);
#pragma unroll
                            for (int r = 0; r < 8; ++r)
                            {
                                if (r < r_cnt)
                                {
                                    const int lidx = r * n_b + (16 + g);
                                    c1[r] = fast_cb::fastBlockContributionSingleRow<DownCB>(
                                        w1, s1_lo, s1_hi,
                                        lds_q8_i4[lidx * 2], lds_q8_i4[lidx * 2 + 1], lds_meta[lidx]);
                                }
#if defined(__HIP_DEVICE_COMPILE__)
                                if (r == 1 || r == 3 || r == 5)
                                    asm volatile("" : "+v"(w1[0]), "+v"(w1[4]));
#endif
                            }
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                        if (has0)
                        {
#pragma unroll
                            for (int r = 0; r < 8; ++r)
                                if (r < r_cnt)
                                    lds_buf[(r * 21 + g) * 16 + lc] = c0[r];
                        }
                        if (has1)
                        {
#pragma unroll
                            for (int r = 0; r < 8; ++r)
                                if (r < r_cnt)
                                    lds_buf[(r * 21 + 16 + g) * 16 + lc] = c1[r];
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                        if (tid < r_cnt * 16)
                        {
                            const int r = tid >> 4;
                            const int base = (r * 21) * 16 + lc;
                            const float acc = foldOrderedAsc(0.0f, lds_buf + base, 16u, n_b);
                            partials[(static_cast<std::size_t>(p) * static_cast<std::size_t>(live) +
                                      static_cast<std::size_t>(r_base + r)) * static_cast<std::size_t>(R) +
                                     static_cast<std::size_t>(col)] = acc;
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
                // Phase 2a overlapped in the Wave-2 shadow on the earliest-finishing CTAs (disjoint live range!).
                if (overlap_inj)
                {
                    const int rem = down_total_tasks % static_cast<int>(grid_size);
                    const int bid = static_cast<int>(blockIdx.x);
                    const int bid_rot = (bid >= rem) ? (bid - rem) : (bid + static_cast<int>(grid_size) - rem);
                    if (fast_q8_inj_m1)
                    {
                        if (bid_rot == 0)
                            runFastQ8InjM1();
                    }
                    else
                    {
                        const int inj_tasks = live * 4;
                        for (int ti = bid_rot; ti < inj_tasks; ti += static_cast<int>(grid_size))
                            floatingProjOneTask(hc.injection, ti >> 2, ti & 3, hc.normalized_out, hc.injection_out, lds_buf, tid);
                    }
                }
            }
            else
            {
                orderedQuantisedProjCompactFallback<DownCB>(
                    hc.hc_down.quantised, hc.hc_down.k_partitions, live, R, 4 * H,
                    sc.normQ8(), sc.normMeta(), decoder, hc.raw_down_out);
            }
        }
        else
        {
            orderedQuantisedProjMultiRow<DownCB, false>(
                hc.hc_down.quantised, hc.hc_down.k_partitions, live, R, 4 * H,
                sc.normQ8(), sc.normMeta(), decoder, lds_buf,
                DirectRowMajorStore{hc.raw_down_out, R});
        }
        gridBarrier(sc.bar, grid_size, barrier_phase);

        // Phase 2c (Single-Wave 4-Warp/CTA Contiguous-p Fold + /4-SiLU + TwoTermQ8 -> L2-hot down_p/down_r):
        // 4 warps/CTA (128 threads) -> 20 CTAs for M=8, 40 CTAs for M=16 (1 single wave on 60 CUs!),
        // reading 2 KB contiguous L2-hot partition blocks for fast Q8_0 HC_Down!
        const int blocks_r = __builtin_amdgcn_readfirstlane(R >> 5);
        const int total_r_blocks = live * blocks_r;
        const int p2c_ctas = (total_r_blocks + 3) >> 2;
        {
            std::int8_t *down_p = sc.downP();
            float2 *down_p_meta = sc.downPMeta();
            std::int8_t *down_r = sc.downR();
            float2 *down_r_meta = sc.downRMeta();
            const float *partials = sc.hcDownPartials();
            const std::size_t row_plane = static_cast<std::size_t>(live) * static_cast<std::size_t>(R);
            if (tid < 128)
            {
                const int wg = tid >> 5;
                const int wl = tid & 31;
                for (int grp = static_cast<int>(blockIdx.x); grp < p2c_ctas; grp += static_cast<int>(grid_size))
                {
                    const int blk = (grp << 2) + wg;
                    if (blk >= total_r_blocks)
                        continue;
                    const std::size_t off = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(wl);
                    float raw = 0.0f;
                    if (use_fast_q8_down)
                    {
                        raw = foldOrderedAsc(
                            0.0f,
                            partials + static_cast<std::size_t>(blk) * static_cast<std::size_t>(down_kb) * 32u +
                                static_cast<std::size_t>(wl),
                            32u, down_kb);
                    }
                    else if (use_splitk_down_path)
                    {
                        raw = foldOrderedAsc(0.0f, partials + off, row_plane, down_kb);
                    }
                    else
                    {
                        raw = hc.raw_down_out[off];
                    }
                    if (use_splitk_down_path && hc.raw_down_out)
                        hc.raw_down_out[off] = raw;
                    const float scaled = raw * 0.25f;
                    const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
                    if (hc.activated_down_out)
                        hc.activated_down_out[off] = value;
                    if (!isfinite(value))
                        __builtin_trap();
                    float maximum = fabsf(value);
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        maximum = fmaxf(maximum, __shfl_xor(maximum, mask, 32));
                    const float p_scale = fastCanonicalQ8Scale(maximum);
                    const int p_q = rocm::decode_equivalent::quantizeQ8(value, 1.0f / p_scale);
                    {
                        const unsigned b0 = static_cast<unsigned>(p_q) & 0xFFu;
                        const unsigned b1 = static_cast<unsigned>(__shfl_xor(p_q, 1, 32)) & 0xFFu;
                        const unsigned b2 = static_cast<unsigned>(__shfl_xor(p_q, 2, 32)) & 0xFFu;
                        const unsigned b3 = static_cast<unsigned>(__shfl_xor(p_q, 3, 32)) & 0xFFu;
                        if ((wl & 3) == 0)
                            *reinterpret_cast<unsigned *>(down_p + off) = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
                    }
                    int p_sum = p_q;
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        p_sum += __shfl_xor(p_sum, mask, 32);
                    if (wl == 0)
                        down_p_meta[blk] = make_float2(p_scale, static_cast<float>(p_sum));

                    const float residual = device_fp32_contract::add(
                        value, -device_fp32_contract::multiply(p_scale, static_cast<float>(p_q)));
                    if (!isfinite(residual))
                        __builtin_trap();
                    float r_max = fabsf(residual);
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        r_max = fmaxf(r_max, __shfl_xor(r_max, mask, 32));
                    const float r_scale = fastCanonicalQ8Scale(r_max);
                    const int r_q = rocm::decode_equivalent::quantizeQ8(residual, 1.0f / r_scale);
                    {
                        const unsigned b0 = static_cast<unsigned>(r_q) & 0xFFu;
                        const unsigned b1 = static_cast<unsigned>(__shfl_xor(r_q, 1, 32)) & 0xFFu;
                        const unsigned b2 = static_cast<unsigned>(__shfl_xor(r_q, 2, 32)) & 0xFFu;
                        const unsigned b3 = static_cast<unsigned>(__shfl_xor(r_q, 3, 32)) & 0xFFu;
                        if ((wl & 3) == 0)
                            *reinterpret_cast<unsigned *>(down_r + off) = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
                    }
                    int r_sum = r_q;
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        r_sum += __shfl_xor(r_sum, mask, 32);
                    if (wl == 0)
                        down_r_meta[blk] = make_float2(r_scale, static_cast<float>(r_sum));
                }
            }
        }
        gridBarrierEx(sc.bar, grid_size, barrier_phase, static_cast<int>(blockIdx.x) < p2c_ctas);

        // Phase 3: L2-Paired 160-CTA (r_tiles = ceil(live/4)) Zero-Divergence Fused HC_Up + ResidualRead + Q8!
        // For UpCB == 19 (Q8_0): pair = tid >> 1 (128 pairs = 4 branches x 32 contiguous channels), hp = tid & 1;
        // hp == 0 accumulates primary (down_p) in acc[4], hp == 1 accumulates residual (down_r) in acc[4] ->
        // ZERO hp-divergence, 4x fewer FP32 accumulators, 100% L2-paired 1.00x HBM2 across all 60 CUs,
        // overlapped ds_read scale prefetch, 1-cycle DPP combine, and parallel 4-load ResidualRead + Q8 + half2!
        const bool use_fused_hc_up = fast_cb::kHasFastPath<UpCB> && (blocks_r <= 10);
        if (use_fused_hc_up)
        {
            if constexpr (fast_cb::kHasFastPath<UpCB>)
            {
                const auto up = fast_cb::hoistUniformPlanes(hc.hc_up.quantised, static_cast<std::uint32_t>(4 * H));
                const std::int8_t *down_p = sc.downP();
                const float2 *down_p_meta = sc.downPMeta();
                const std::int8_t *down_r = sc.downR();
                const float2 *down_r_meta = sc.downRMeta();
                std::uint32_t *mixed_h2 = sc.mixedHalf2();
                const int h_blocks = H >> 5;
                const int r_tiles = __builtin_amdgcn_readfirstlane((live + 3) >> 2);
                const int total_tasks = h_blocks * r_tiles;
                const int sg = tid >> 5;
                const int lc_ep = tid & 31;

                auto *lds_p_u4 = reinterpret_cast<uint4 *>(lds_buf);               // [0..319] floats (1280 B = 4*10*32 B)
                auto *lds_r_u4 = reinterpret_cast<uint4 *>(lds_buf + 320);         // [320..639] floats (1280 B)
                const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_p_u4);
                const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_r_u4);
                auto *lds_pm = reinterpret_cast<float2 *>(lds_buf + 640);          // [640..719] floats (40*8 B)
                auto *lds_rm = reinterpret_cast<float2 *>(lds_buf + 720);          // [720..799] floats (40*8 B)
                float *lds_ps = lds_buf + 640;                                     // [640..679] floats (UpCB==19)
                float *lds_rs = lds_buf + 680;                                     // [680..719] floats (UpCB==19)
                float *lds_logits = lds_buf + 800;                                 // [800..1311] floats (4*4*32)

                for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(grid_size))
                {
                    const int blk = (r_tiles == 2) ? (task >> 1) : ((r_tiles == 1) ? task : (task / r_tiles));
                    const int rt = task - blk * r_tiles;
                    const int r_base = rt << 2;
                    const int r_cnt = __builtin_amdgcn_readfirstlane(
                        (live - r_base < 4) ? (live - r_base) : 4);
                    const int total_blks = r_cnt * blocks_r;
                    const int total_i4 = total_blks << 1;

                    // 1-shot contiguous 16B loadG4 staging of L2-hot down_p/down_r (<= 80 uint4s!).
                    if (tid < total_i4)
                    {
                        const auto *gp4 = reinterpret_cast<const uint4 *>(
                            down_p + static_cast<std::size_t>(r_base) * static_cast<std::size_t>(R));
                        const auto *gr4 = reinterpret_cast<const uint4 *>(
                            down_r + static_cast<std::size_t>(r_base) * static_cast<std::size_t>(R));
                        lds_p_u4[tid] = fast_cb::loadG4<false>(gp4 + tid);
                        lds_r_u4[tid] = fast_cb::loadG4<false>(gr4 + tid);
                    }
                    if (tid < total_blks)
                    {
                        const int moff = r_base * blocks_r + tid;
                        if constexpr (UpCB == 19)
                        {
                            lds_ps[tid] = down_p_meta[moff].x;
                            lds_rs[tid] = down_r_meta[moff].x;
                        }
                        else
                        {
                            lds_pm[tid] = down_p_meta[moff];
                            lds_rm[tid] = down_r_meta[moff];
                        }
                    }

                    if constexpr (UpCB == 19)
                    {
                        const int pair = tid >> 1;
                        const int hp = tid & 1;
                        const int branch = __builtin_amdgcn_readfirstlane(pair >> 5);
                        const int lc = pair & 31;
                        const int ch = (blk << 5) + lc;
                        const int col = branch * H + ch;
                        const std::uint8_t *wp = up.payload;
                        const auto *ws = static_cast<const std::uint16_t *>(up.scales);
                        const float *my_s = hp ? lds_rs : lds_ps;

                        uint4 w_cur{};
                        std::uint16_t s_cur = 0u;
                        if (blocks_r > 0)
                        {
                            const std::size_t lin0 = static_cast<std::size_t>(col);
                            w_cur = fast_cb::loadG4<false>(wp + lin0 * 32u + static_cast<std::size_t>(hp) * 16u);
                            s_cur = fast_cb::loadG16<false>(ws + lin0);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                        if (blocks_r > 0)
                        {
                            float acc[4]{};
#pragma unroll 1
                            for (int b = 0; b < blocks_r; ++b)
                            {
                                uint4 w_nxt{};
                                std::uint16_t s_nxt = 0u;
                                if (b + 1 < blocks_r)
                                {
                                    const std::size_t lin_n =
                                        static_cast<std::size_t>(b + 1) * static_cast<std::size_t>(up.n) +
                                        static_cast<std::size_t>(col);
                                    w_nxt = fast_cb::loadG4<false>(wp + lin_n * 32u + static_cast<std::size_t>(hp) * 16u);
                                    s_nxt = fast_cb::loadG16<false>(ws + lin_n);
                                }
                                const float ws_f = __half2float(__ushort_as_half(s_cur));
                                const int wx = static_cast<int>(w_cur.x);
                                const int wy = static_cast<int>(w_cur.y);
                                const int wz = static_cast<int>(w_cur.z);
                                const int ww = static_cast<int>(w_cur.w);

                                // Pre-issue all <= 4 LDS scale reads BEFORE dot loops so zero lgkmcnt stalls!
                                float ms0 = my_s[0 * blocks_r + b];
                                float ms1 = (r_cnt > 1) ? my_s[1 * blocks_r + b] : 0.0f;
                                float ms2 = (r_cnt > 2) ? my_s[2 * blocks_r + b] : 0.0f;
                                float ms3 = (r_cnt > 3) ? my_s[3 * blocks_r + b] : 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
                                asm volatile("" : "+v"(ms0), "+v"(ms1), "+v"(ms2), "+v"(ms3));
#endif
                                auto doRow = [&](int r, float ms) __attribute__((always_inline)) {
                                    const int lidx = r * blocks_r + b;
                                    const int4 pa = lds_p_i4[lidx * 2 + hp];
                                    const int4 ra = lds_r_i4[lidx * 2 + hp];
                                    int dp = 0, dq = 0;
                                    dp = rocm_integer_contract::signedDot4(pa.x, wx, dp);
                                    dq = rocm_integer_contract::signedDot4(ra.x, wx, dq);
                                    dp = rocm_integer_contract::signedDot4(pa.y, wy, dp);
                                    dq = rocm_integer_contract::signedDot4(ra.y, wy, dq);
                                    dp = rocm_integer_contract::signedDot4(pa.z, wz, dp);
                                    dq = rocm_integer_contract::signedDot4(ra.z, wz, dq);
                                    dp = rocm_integer_contract::signedDot4(pa.w, ww, dp);
                                    dq = rocm_integer_contract::signedDot4(ra.w, ww, dq);
                                    const int fdp = pairSumXor1(dp);
                                    const int fdq = pairSumXor1(dq);
                                    const int my_d = hp ? fdq : fdp;
                                    acc[r] = device_fp32_contract::add(
                                        acc[r], device_native_quantised_contract::singleScaleBlock(my_d, ws_f, ms));
                                };
                                doRow(0, ms0);
                                if (r_cnt > 1) doRow(1, ms1);
                                if (r_cnt > 2) doRow(2, ms2);
                                if (r_cnt > 3) doRow(3, ms3);

                                w_cur = w_nxt;
                                s_cur = s_nxt;
                            }
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                if (r >= r_cnt)
                                    break;
                                const float sr_v = __shfl_xor(acc[r], 1, 32);
                                if (hp == 0)
                                {
                                    const float v = device_fp32_contract::add(acc[r], sr_v);
                                    if (hc.read_logits_out)
                                    {
                                        const std::size_t row4 =
                                            static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(4 * H);
                                        hc.read_logits_out[row4 + static_cast<std::size_t>(col)] = v;
                                    }
                                    lds_logits[(r * 4 + branch) * 32 + lc] = v;
                                }
                            }
                        }
                    }
                    else
                    {
                        const int branch = (tid >> 5) & 3;
                        const bool active_up = (tid < 128) && (blocks_r > 0);
                        const int ch = (blk << 5) + lc_ep;
                        const int col = branch * H + ch;
                        fast_cb::FastBlockRaw<UpCB> cur{};
                        if (active_up)
                            cur = fast_cb::prefetchFastBlock<UpCB, false>(up, 0u, static_cast<std::uint32_t>(col));
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                        if (active_up)
                        {
                            float sp[4]{};
                            float sr[4]{};
                            auto accumUp = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
                                int lidx = b;
                                sp[0] = fast_cb::accumulateFastBlockSingleRow<UpCB>(
                                    sp[0], w, s_lo, s_hi, lds_p_i4[lidx * 2], lds_p_i4[lidx * 2 + 1], lds_pm[lidx]);
                                sr[0] = fast_cb::accumulateFastBlockSingleRow<UpCB>(
                                    sr[0], w, s_lo, s_hi, lds_r_i4[lidx * 2], lds_r_i4[lidx * 2 + 1], lds_rm[lidx]);
                                if (r_cnt > 1)
                                {
                                    lidx += blocks_r;
                                    sp[1] = fast_cb::accumulateFastBlockSingleRow<UpCB>(
                                        sp[1], w, s_lo, s_hi, lds_p_i4[lidx * 2], lds_p_i4[lidx * 2 + 1], lds_pm[lidx]);
                                    sr[1] = fast_cb::accumulateFastBlockSingleRow<UpCB>(
                                        sr[1], w, s_lo, s_hi, lds_r_i4[lidx * 2], lds_r_i4[lidx * 2 + 1], lds_rm[lidx]);
                                }
#if defined(__HIP_DEVICE_COMPILE__)
                                asm volatile("" : "+v"(w[0]), "+v"(w[4]));
#endif
                                if (r_cnt > 2)
                                {
                                    lidx += blocks_r;
                                    sp[2] = fast_cb::accumulateFastBlockSingleRow<UpCB>(
                                        sp[2], w, s_lo, s_hi, lds_p_i4[lidx * 2], lds_p_i4[lidx * 2 + 1], lds_pm[lidx]);
                                    sr[2] = fast_cb::accumulateFastBlockSingleRow<UpCB>(
                                        sr[2], w, s_lo, s_hi, lds_r_i4[lidx * 2], lds_r_i4[lidx * 2 + 1], lds_rm[lidx]);
                                }
                                if (r_cnt > 3)
                                {
                                    lidx += blocks_r;
                                    sp[3] = fast_cb::accumulateFastBlockSingleRow<UpCB>(
                                        sp[3], w, s_lo, s_hi, lds_p_i4[lidx * 2], lds_p_i4[lidx * 2 + 1], lds_pm[lidx]);
                                    sr[3] = fast_cb::accumulateFastBlockSingleRow<UpCB>(
                                        sr[3], w, s_lo, s_hi, lds_r_i4[lidx * 2], lds_r_i4[lidx * 2 + 1], lds_rm[lidx]);
                                }
                            };
#pragma unroll 1
                            for (int b = 0; b + 1 < blocks_r; ++b)
                            {
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                fast_cb::decodeFastBlock<UpCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                                cur = fast_cb::prefetchFastBlock<UpCB, false>(
                                    up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                accumUp(b, w, s_lo, s_hi);
                            }
                            {
                                const int b = blocks_r - 1;
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                fast_cb::decodeFastBlock<UpCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                                accumUp(b, w, s_lo, s_hi);
                            }
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                if (r < r_cnt)
                                {
                                    const float v = device_fp32_contract::add(sp[r], sr[r]);
                                    if (hc.read_logits_out)
                                    {
                                        const std::size_t row4 =
                                            static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(4 * H);
                                        hc.read_logits_out[row4 + static_cast<std::size_t>(col)] = v;
                                    }
                                    lds_logits[(r * 4 + branch) * 32 + lc_ep] = v;
                                }
                            }
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // All r_cnt <= 4 rows run parallel-load ResidualRead + SingleQ8 + half2 epilogue!
                    if (sg < r_cnt)
                    {
                        const int ch = (blk << 5) + lc_ep;
                        const int row = r_base + sg;
                        const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
                        float n0 = __uint_as_float(fast_cb::loadG32<false>(hc.normalized_out + row4 + static_cast<std::size_t>(ch)));
                        float n1 = __uint_as_float(fast_cb::loadG32<false>(hc.normalized_out + row4 + static_cast<std::size_t>(H) + static_cast<std::size_t>(ch)));
                        float n2 = __uint_as_float(fast_cb::loadG32<false>(hc.normalized_out + row4 + static_cast<std::size_t>(2 * H) + static_cast<std::size_t>(ch)));
                        float n3 = __uint_as_float(fast_cb::loadG32<false>(hc.normalized_out + row4 + static_cast<std::size_t>(3 * H) + static_cast<std::size_t>(ch)));
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
#endif
                        float mixed = 0.0f;
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, lds_logits[(sg * 4 + 0) * 32 + lc_ep], n0);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, lds_logits[(sg * 4 + 1) * 32 + lc_ep], n1);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, lds_logits[(sg * 4 + 2) * 32 + lc_ep], n2);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, lds_logits[(sg * 4 + 3) * 32 + lc_ep], n3);
                        mixed *= 0.25f;
                        const std::size_t out_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                                                    static_cast<std::size_t>(ch);
                        const std::size_t gblk = static_cast<std::size_t>(row) * static_cast<std::size_t>(h_blocks) +
                                                 static_cast<std::size_t>(blk);
                        hc.mixed_out[out_off] = mixed;
                        quantizeBlock32Exact<MoEMixedReciprocal>(mixed, sc.mixed_q8, sc.mixed_meta, out_off, gblk);
                        if constexpr (MoEMixedReciprocal)
                        {
                            const float partner = __shfl_xor(mixed, 1, 32);
                            if ((lc_ep & 1) == 0)
                                mixed_h2[out_off >> 1] = packHalf2BitsExact(mixed, partner);
                        }
                    }
                    if (task + static_cast<int>(grid_size) < total_tasks)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                gridBarrierEx(sc.bar, grid_size, barrier_phase, static_cast<int>(blockIdx.x) < total_tasks);
            }
        }
        else
        {
        // Universal fallback (UpCB < 0 or blocks_r > 10): general HC_Up + ResidualRead
        orderedTwoTermQ8ProjMultiRow<UpCB, false>(
            hc.hc_up.quantised, live, 4 * H, R,
            sc.downP(), sc.downPMeta(), sc.downR(), sc.downRMeta(),
            decoder, hc.read_logits_out);
        gridBarrier(sc.bar, grid_size, barrier_phase);

        {
            const int h_blocks = H >> 5;
            const int total_h_blocks = live * h_blocks;
            const int sg = tid >> 5;
            const int lane = tid & 31;
            const int sg_count = kThreads >> 5;
            std::uint32_t *mixed_h2 = sc.mixedHalf2();
            for (int blk_base = static_cast<int>(blockIdx.x) * sg_count;
                 blk_base < total_h_blocks;
                 blk_base += static_cast<int>(grid_size) * sg_count)
            {
                const int blk = blk_base + sg;
                if (blk < total_h_blocks)
                {
                    const int row = blk / h_blocks;
                    const int local_blk = blk - row * h_blocks;
                    const int ch = local_blk * 32 + lane;
                    const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
                    float mixed = 0.0f;
#pragma unroll
                    for (int b = 0; b < 4; ++b)
                    {
                        const std::size_t off4 = row4 + static_cast<std::size_t>(b) * static_cast<std::size_t>(H) +
                                                 static_cast<std::size_t>(ch);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(
                            mixed, hc.read_logits_out[off4], hc.normalized_out[off4]);
                    }
                    mixed *= 0.25f;
                    const std::size_t out_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                                                static_cast<std::size_t>(ch);
                    hc.mixed_out[out_off] = mixed;
                    quantizeBlock32Exact<MoEMixedReciprocal>(
                        mixed, sc.mixed_q8, sc.mixed_meta, out_off, static_cast<std::size_t>(blk));
                    if constexpr (MoEMixedReciprocal)
                    {
                        const float partner = __shfl_xor(mixed, 1, 32);
                        if ((lane & 1) == 0)
                            mixed_h2[out_off >> 1] = packHalf2BitsExact(mixed, partner);
                    }
                }
            }
        }
        gridBarrier(sc.bar, grid_size, barrier_phase);
        }
        barrier_phase = __builtin_amdgcn_readfirstlane(barrier_phase);
    }
#endif // defined(__HIPCC__)

} // namespace llaminar2::rocm::grouped_verifier
