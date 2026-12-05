/**
 * @file ROCmGroupedVerifierCommon.cuh
 * @brief Shared 0-ULP serial-row-equivalent building blocks for ROCm grouped MTP
 *        verifier persistent megakernels (GDN, QSA, HCFFN).
 *
 * Every projection preserves exact serial-M1 ascending split-K partition counts
 * and round-to-nearest accumulation order (Rule #17) while reusing each decoded
 * weight block across up to 8 live verifier rows in registers (0B spills on
 * gfx906 and gfx1100) and supporting all 19 NativeQuantised codebooks plus
 * FP16/BF16/FP32 floating weights.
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
#include "kernels/rocm/gemm/ROCmSmallNFP32ProjectionBody.hip.inc"
#include "kernels/rocm/ops/ROCmSwiGLUDecodeEquivalentMath.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillUniversalCodebook.cuh"
#endif

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier
{
    inline constexpr int kThreads = 256;
    inline constexpr int kMaxRows = 16;
    inline constexpr int kTileRows = 8;
    inline constexpr unsigned kMaxBarrierPhases = 16u;
    inline constexpr std::size_t kBarrierWordsPerPhase = 4u;
    inline constexpr std::size_t kBarrierBytes = 512u;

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
    };

    /** @brief Compute scratch bytes for barrier + HC prefix + mixed Q8 bank. */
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
        return off;
    }

#if defined(__HIPCC__)
    /** @brief Overlaid scratch bank offsets for the common HC prefix + mixed Q8 output. */
    struct VerifierHCScratch
    {
        std::uint32_t *bar = nullptr;
        std::int8_t *norm_q8 = nullptr;       ///< [M, 4H]
        float2 *norm_meta = nullptr;          ///< [M, 4H/32] {scale, float(sum32)}
        std::int8_t *down_p = nullptr;        ///< [M, R]
        float2 *down_p_meta = nullptr;        ///< [M, R/32]
        std::int8_t *down_r = nullptr;        ///< [M, R]
        float2 *down_r_meta = nullptr;        ///< [M, R/32]
        std::int8_t *mixed_q8 = nullptr;      ///< [M, H]
        float2 *mixed_meta = nullptr;         ///< [M, H/32] {scale, float(sum32)}
    };

    /** @brief Bind HC prefix scratch pointers inside a pre-bound workspace bank. */
    __device__ __forceinline__ VerifierHCScratch bindHCScratch(
        void *scratch_base, int row_cap, int hidden, int low_rank, std::size_t &tail_off) noexcept
    {
        auto *raw = static_cast<std::uint8_t *>(scratch_base);
        const std::size_t m = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t h = static_cast<std::size_t>(hidden);
        const std::size_t r = static_cast<std::size_t>(low_rank);
        VerifierHCScratch s{};
        std::size_t off = 0;
        s.bar = reinterpret_cast<std::uint32_t *>(raw + off);
        off += align64(kBarrierBytes);
        s.norm_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(m * 4u * h * sizeof(std::int8_t));
        s.norm_meta = reinterpret_cast<float2 *>(raw + off);
        off += align64(m * ((4u * h) / 32u) * sizeof(float2));
        s.down_p = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(m * r * sizeof(std::int8_t));
        s.down_p_meta = reinterpret_cast<float2 *>(raw + off);
        off += align64(m * (r / 32u) * sizeof(float2));
        s.down_r = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(m * r * sizeof(std::int8_t));
        s.down_r_meta = reinterpret_cast<float2 *>(raw + off);
        off += align64(m * (r / 32u) * sizeof(float2));
        s.mixed_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(m * h * sizeof(std::int8_t));
        s.mixed_meta = reinterpret_cast<float2 *>(raw + off);
        off += align64(m * (h / 32u) * sizeof(float2));
        tail_off = off;
        return s;
    }

    /**
     * @brief Persistent cooperative generation-counter grid barrier.
     *
     * Uses the exact kStride=65536 low-16-bit self-zeroing protocol shared with
     * ROCmRetainedPrefillHCFFN: CTA 0 adds (65536 - grid_size + 1) and all other
     * CTAs add 1, so the final arriver rolls the low 16 bits cleanly back to 0
     * while advancing the upper-16-bit generation epoch. This guarantees:
     *   - zero host/memset resets across infinite captured graph replays,
     *   - full compatibility across consecutive launches with different grid sizes,
     *   - safe coexistence on overlaid SerialGraphFamily scratch banks with
     *     ROCmRetainedPrefillHCFFN, and
     *   - scalar L2-coherent atomics + L1 volatile invalidation on gfx906.
     */
    __device__ __forceinline__ void gridBarrier(
        std::uint32_t *bar, unsigned grid_size, unsigned &phase) noexcept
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
        ++phase;
#else
        (void)bar;
        (void)grid_size;
        ++phase;
#endif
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
        const float scale = rocm::decode_equivalent::q8Scale(maximum);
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
        dst_q8[elem_off] = static_cast<std::int8_t>(q);
        int sum = q;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            sum += __shfl_xor(sum, mask, 32);
        if ((threadIdx.x & 31u) == 0u)
            dst_meta[blk_off] = make_float2(scale, static_cast<float>(sum));
    }

    /** @brief Quantize a contiguous FP32 [live, K] matrix into exact 0-ULP SingleQ8 + sum32. */
    __device__ __forceinline__ void quantizeMatrixSingleQ8(
        const float *src,
        std::int8_t *dst_q8,
        float2 *dst_meta,
        int live,
        int width) noexcept
    {
        const int blocks_per_row = width >> 5;
        const int total_blocks = live * blocks_per_row;
        const int tid = static_cast<int>(threadIdx.x);
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int blocks_per_cta = kThreads >> 5; // 8 blocks/CTA
        for (int blk_base = static_cast<int>(blockIdx.x) * blocks_per_cta;
             blk_base < total_blocks;
             blk_base += static_cast<int>(gridDim.x) * blocks_per_cta)
        {
            const int blk = blk_base + sg;
            if (blk < total_blocks)
            {
                const std::size_t elem = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
                quantizeBlock32Exact(src[elem], dst_q8, dst_meta, elem, static_cast<std::size_t>(blk));
            }
        }
    }

    /**
     * @brief Decode one K32 block either via compile-time specialized codebook (`FixedCB >= 0`)
     *        or universal all-19-codebook switch (`FixedCB < 0`).
     */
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
     * @brief Exact 0-ULP serial-M1 ordered NativeQuantised projection reusing decoded weight
     *        blocks across up to `kTileRows` (8) rows per register pass.
     *
     * Thread mapping guarantees 100% coalesced weight reads (`C_TILE` consecutive columns per
     * subgroup), exact serial-M1 `k_partitions` split boundaries, and strict ascending
     * round-to-nearest partition folding in `lds_fold` (requires 2048 floats = 8 KB LDS).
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
        const std::uint32_t kind = prefill_universal::codebookContributionKind(
            FixedCB >= 0 ? FixedCB : static_cast<int>(__builtin_amdgcn_readfirstlane(desc.codebook_id)));

        // Choose (c_tile, p_group) with c_tile * p_group == 256 so adjacent lanes read adjacent columns.
        int c_tile = 16;
        int p_group = 16;
        if (kb <= 1) { c_tile = 256; p_group = 1; }
        else if (kb <= 4) { c_tile = 64; p_group = 4; }
        else if (kb <= 8) { c_tile = 32; p_group = 8; }

        const int tid = static_cast<int>(threadIdx.x);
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
                    {
                        if (r < tile_rows)
                            store_fn(row_base + r, col, acc[r]);
                    }
                }
                continue;
            }

            // General split-K path (kb >= 2): handles arbitrary kb (including kb > 16 via chunked chunks of p_group).
            // Accumulate across p_base chunks in strict ascending order using LDS fold buffer [p_group][tile_rows][c_tile].
            // Note: c_tile * p_group == 256 and tile_rows <= 8, so p_group * tile_rows * c_tile <= 2048 floats (8 KB).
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
                // Store each partition's row partials into LDS: index = (p_lane * tile_rows + r) * c_tile + lc
#pragma unroll
                for (int r = 0; r < kTileRows; ++r)
                {
                    if (r < tile_rows)
                        lds_fold[(p_lane * tile_rows + r) * c_tile + lc] = part[r];
                }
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
                    // Only reachable when c_tile * tile_rows > 256 (e.g., c_tile=64, tile_rows=8 => 512 items, p_group=4).
                    // Note: when c_tile == 64, kb <= 4 so p_base == 0 is ALWAYS the sole iteration!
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
        const std::uint32_t kind = prefill_universal::codebookContributionKind(
            FixedCB >= 0 ? FixedCB : static_cast<int>(__builtin_amdgcn_readfirstlane(desc.codebook_id)));
        const int tid = static_cast<int>(threadIdx.x);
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
                    const std::size_t off = static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                                            static_cast<std::size_t>(b) * 32u;
                    return *reinterpret_cast<const int4 *>(p_q8 + off);
                };
                auto readP1 = [&](int r) __attribute__((always_inline)) {
                    const std::size_t off = static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                                            static_cast<std::size_t>(b) * 32u + 16u;
                    return *reinterpret_cast<const int4 *>(p_q8 + off);
                };
                auto readPM = [&](int r) __attribute__((always_inline)) {
                    return p_meta[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(blocks) +
                                  static_cast<std::size_t>(b)];
                };
                auto readR0 = [&](int r) __attribute__((always_inline)) {
                    const std::size_t off = static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                                            static_cast<std::size_t>(b) * 32u;
                    return *reinterpret_cast<const int4 *>(r_q8 + off);
                };
                auto readR1 = [&](int r) __attribute__((always_inline)) {
                    const std::size_t off = static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(k_dim) +
                                            static_cast<std::size_t>(b) * 32u + 16u;
                    return *reinterpret_cast<const int4 *>(r_q8 + off);
                };
                auto readRM = [&](int r) __attribute__((always_inline)) {
                    return r_meta[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(blocks) +
                                  static_cast<std::size_t>(b)];
                };
                prefill_universal::universalAccumulateRows<kTileRows>(
                    sum0, tile_rows, wblk, kind, readP0, readP1, readPM);
                prefill_universal::universalAccumulateRows<kTileRows>(
                    sum1, tile_rows, wblk, kind, readR0, readR1, readRM);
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

    /**
     * @brief Exact 0-ULP floating-point [N, K] projection across `live_rows` matching serial-M1:
     *        - FP32: `floating_projection_native::row<8>` (256-lane fixed tree)
     *        - FP16 with `fp16_rne_activation`: exact 256-lane `completeHalfOutput` order
     *        - FP16 / BF16 native: exact 256-lane reduction order.
     */
    __device__ __forceinline__ void floatingProjMultiRow(
        const VerifierMatrixOperand &op,
        int live_rows,
        const float *input,
        float *output,
        float *lds_red) noexcept // >= 256 floats
    {
        if (live_rows <= 0 || op.encoding == WeightEncoding::Absent)
            return;
        const int tid = static_cast<int>(threadIdx.x);
        const int total_tasks = live_rows * op.n;
        const int K = op.k;
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int row = task / op.n;
            const int col = task - row * op.n;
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
                    partial += exactHalfWiden(hx) * exactHalfWiden(w[idx]);
                }
                lds_red[tid] = partial;
                __syncthreads();
                if (tid < 64)
                {
                    float v = (lds_red[tid] + lds_red[tid + 128]) + (lds_red[tid + 64] + lds_red[tid + 192]);
                    lds_red[tid] = v;
                }
                __syncthreads();
                // Portable wave32/wave64 exact 64->1 binary tree fold matching completeHalfOutput
                if (tid < 32)
                {
                    float v = lds_red[tid] + lds_red[tid + 32];
#pragma unroll
                    for (int stride = 16; stride > 0; stride >>= 1)
                        v += __shfl_down(v, stride, 32);
                    if (tid == 0) lds_red[0] = v;
                }
                __syncthreads();
                value = lds_red[0];
            }
            else if (op.encoding == WeightEncoding::FP16)
            {
                const std::uint16_t *w = static_cast<const std::uint16_t *>(op.floating_weights) +
                                         static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
                float partial = 0.0f;
                for (int idx = tid; idx < K; idx += kThreads)
                    partial += x[idx] * __half2float(__ushort_as_half(w[idx]));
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
                value = lds_red[0];
            }
            else if (op.encoding == WeightEncoding::BF16)
            {
                const std::uint16_t *w = static_cast<const std::uint16_t *>(op.floating_weights) +
                                         static_cast<std::size_t>(col) * static_cast<std::size_t>(K);
                float partial = 0.0f;
                for (int idx = tid; idx < K; idx += kThreads)
                    partial += x[idx] * __uint_as_float(static_cast<std::uint32_t>(w[idx]) << 16u);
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
                value = lds_red[0];
            }
            if (tid == 0)
                output[static_cast<std::size_t>(row) * static_cast<std::size_t>(op.n) + static_cast<std::size_t>(col)] = value;
            __syncthreads();
        }
    }

    /**
     * @brief Execute the complete 0-ULP HyperConnection Prefix (Phases 1-3) for `live` rows:
     *        optional prev ResidualWrite -> BranchRMSNorm (+ norm_q8) -> optional Injection ->
     *        HC_Down -> /4-SiLU + TwoTermQ8 -> HC_Up -> ResidualRead (+ mixed_q8).
     *
     * @param lds_buf Shared scratch of at least 2048 floats (8 KB).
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
        const int H = hc.hidden;
        const int R = hc.low_rank;
        const int tid = static_cast<int>(threadIdx.x);
        const unsigned grid_size = gridDim.x;

        // Phase 1: Optional previous ResidualWrite + BranchRMSNorm -> normalized_out [live, 4H]
        const int total_branches = live * 4;
        for (int task = static_cast<int>(blockIdx.x); task < total_branches; task += static_cast<int>(grid_size))
        {
            const int row = task >> 2;
            const int branch = task & 3;
            const std::size_t base = static_cast<std::size_t>(task) * static_cast<std::size_t>(H);
            const float *branch_gain = hc.norm_gain + static_cast<std::size_t>(branch) * static_cast<std::size_t>(H);
            if (hc.has_previous_write)
            {
                const float gate = qwen4exp::branch_norm_native::residualGate(hc.prev_write_gates[task]);
                qwen4exp::branch_norm_native::ResidualBranchInput input{
                    hc.prev_write_residual + base,
                    hc.prev_write_block + static_cast<std::size_t>(row) * static_cast<std::size_t>(H),
                    hc.trunk_out + base,
                    gate};
                qwen4exp::branch_norm_native::taskFromBranchInput(
                    input, branch_gain, hc.normalized_out, H, hc.hc_eps,
                    static_cast<std::uint64_t>(task), lds_buf, static_cast<unsigned>(tid), true);
            }
            else
            {
                qwen4exp::branch_norm_native::RetainedBranchInput input{hc.trunk_out + base};
                qwen4exp::branch_norm_native::taskFromBranchInput(
                    input, branch_gain, hc.normalized_out, H, hc.hc_eps,
                    static_cast<std::uint64_t>(task), lds_buf, static_cast<unsigned>(tid), true);
            }
            __syncthreads();
            // Immediately quantize this branch's H floats into norm_q8 / norm_meta (H is a multiple of 32).
            const int blk_per_branch = H >> 5;
            const int sg = tid >> 5;
            const int lane = tid & 31;
            const int sg_count = kThreads >> 5;
            for (int b = sg; b < blk_per_branch; b += sg_count)
            {
                const std::size_t gblk = static_cast<std::size_t>(task) * static_cast<std::size_t>(blk_per_branch) +
                                         static_cast<std::size_t>(b);
                const std::size_t gelem = gblk * 32u + static_cast<std::size_t>(lane);
                quantizeBlock32Exact(hc.normalized_out[gelem], sc.norm_q8, sc.norm_meta, gelem, gblk);
            }
            __syncthreads();
        }
        gridBarrier(sc.bar, grid_size, barrier_phase);

        // Phase 2a: Optional HC injection projection [4, 4H]
        if (hc.injection.encoding != WeightEncoding::Absent && hc.injection_out)
        {
            if constexpr (DownCB < 0 || UpCB < 0)
            {
                if (hc.injection.encoding == WeightEncoding::NativeQuantised)
                {
                    orderedQuantisedProjMultiRow<-1, false>(
                        hc.injection.quantised, hc.injection.k_partitions, live, 4, 4 * H,
                        sc.norm_q8, sc.norm_meta, decoder, lds_buf,
                        DirectRowMajorStore{hc.injection_out, 4});
                }
                else
                {
                    floatingProjMultiRow(hc.injection, live, hc.normalized_out, hc.injection_out, lds_buf);
                }
            }
            else
            {
                floatingProjMultiRow(hc.injection, live, hc.normalized_out, hc.injection_out, lds_buf);
            }
        }

        // Phase 2b: HC Down [R, 4H] -> raw_down_out [live, R]
        orderedQuantisedProjMultiRow<DownCB, false>(
            hc.hc_down.quantised, hc.hc_down.k_partitions, live, R, 4 * H,
            sc.norm_q8, sc.norm_meta, decoder, lds_buf,
            DirectRowMajorStore{hc.raw_down_out, R});
        gridBarrier(sc.bar, grid_size, barrier_phase);

        // Phase 2c: Exact /4-SiLU + TwoTermQ8 publication -> down_p / down_r (+ sum32!)
        {
            const int r_blocks = R >> 5;
            const int total_r_blocks = live * r_blocks;
            const int sg = tid >> 5;
            const int lane = tid & 31;
            const int sg_count = kThreads >> 5;
            for (int blk_base = static_cast<int>(blockIdx.x) * sg_count;
                 blk_base < total_r_blocks;
                 blk_base += static_cast<int>(grid_size) * sg_count)
            {
                const int blk = blk_base + sg;
                if (blk < total_r_blocks)
                {
                    const std::size_t off = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
                    const float raw = hc.raw_down_out[off];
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
                    const float p_scale = rocm::decode_equivalent::q8Scale(maximum);
                    const int p_q = rocm::decode_equivalent::quantizeQ8(value, 1.0f / p_scale);
                    sc.down_p[off] = static_cast<std::int8_t>(p_q);
                    int p_sum = p_q;
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        p_sum += __shfl_xor(p_sum, mask, 32);
                    if (lane == 0)
                        sc.down_p_meta[blk] = make_float2(p_scale, static_cast<float>(p_sum));

                    const float residual = device_fp32_contract::add(
                        value, -device_fp32_contract::multiply(p_scale, static_cast<float>(p_q)));
                    if (!isfinite(residual))
                        __builtin_trap();
                    float r_max = fabsf(residual);
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        r_max = fmaxf(r_max, __shfl_xor(r_max, mask, 32));
                    const float r_scale = rocm::decode_equivalent::q8Scale(r_max);
                    const int r_q = rocm::decode_equivalent::quantizeQ8(residual, 1.0f / r_scale);
                    sc.down_r[off] = static_cast<std::int8_t>(r_q);
                    int r_sum = r_q;
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        r_sum += __shfl_xor(r_sum, mask, 32);
                    if (lane == 0)
                        sc.down_r_meta[blk] = make_float2(r_scale, static_cast<float>(r_sum));
                }
            }
        }
        gridBarrier(sc.bar, grid_size, barrier_phase);

        // Phase 3a: HC Up [4H, R] (TwoTermQ8) -> read_logits_out [live, 4H]
        orderedTwoTermQ8ProjMultiRow<UpCB, false>(
            hc.hc_up.quantised, live, 4 * H, R,
            sc.down_p, sc.down_p_meta, sc.down_r, sc.down_r_meta,
            decoder, hc.read_logits_out);
        gridBarrier(sc.bar, grid_size, barrier_phase);

        // Phase 3b: Exact ResidualRead -> mixed_out [live, H] + SingleQ8 (mixed_q8 / mixed_meta)
        {
            const int h_blocks = H >> 5;
            const int total_h_blocks = live * h_blocks;
            const int sg = tid >> 5;
            const int lane = tid & 31;
            const int sg_count = kThreads >> 5;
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
                }
            }
        }
        gridBarrier(sc.bar, grid_size, barrier_phase);
    }
#endif // defined(__HIPCC__)

} // namespace llaminar2::rocm::grouped_verifier
