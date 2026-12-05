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
     * @brief Compact HC scratch descriptor keeping SGPR pressure minimal.
     *
     * Stores only the single base pointer + integer geometry (4 SGPRs total instead of
     * 18 live SGPR pointers across all phases) and derives phase-local pointers on demand.
     */
    struct VerifierHCScratch
    {
        std::uint8_t *raw = nullptr;
        std::uint32_t *bar = nullptr;
        std::int8_t *mixed_q8 = nullptr;
        float2 *mixed_meta = nullptr;
        int row_cap = 1;
        int hidden = 2560;
        int low_rank = 320;

        __device__ __forceinline__ std::int8_t *normQ8() const noexcept
        {
            return reinterpret_cast<std::int8_t *>(raw + align64(kBarrierBytes));
        }
        __device__ __forceinline__ float2 *normMeta() const noexcept
        {
            const std::size_t m = static_cast<std::size_t>(row_cap);
            const std::size_t h = static_cast<std::size_t>(hidden);
            return reinterpret_cast<float2 *>(raw + align64(kBarrierBytes) + align64(m * 4u * h));
        }
        __device__ __forceinline__ std::size_t downPBase() const noexcept
        {
            const std::size_t m = static_cast<std::size_t>(row_cap);
            const std::size_t h = static_cast<std::size_t>(hidden);
            return align64(kBarrierBytes) + align64(m * 4u * h) + align64(m * ((4u * h) / 32u) * sizeof(float2));
        }
        __device__ __forceinline__ std::int8_t *downP() const noexcept
        {
            return reinterpret_cast<std::int8_t *>(raw + downPBase());
        }
        __device__ __forceinline__ float2 *downPMeta() const noexcept
        {
            const std::size_t m = static_cast<std::size_t>(row_cap);
            const std::size_t r = static_cast<std::size_t>(low_rank);
            return reinterpret_cast<float2 *>(raw + downPBase() + align64(m * r));
        }
        __device__ __forceinline__ std::int8_t *downR() const noexcept
        {
            const std::size_t m = static_cast<std::size_t>(row_cap);
            const std::size_t r = static_cast<std::size_t>(low_rank);
            return reinterpret_cast<std::int8_t *>(
                raw + downPBase() + align64(m * r) + align64(m * (r / 32u) * sizeof(float2)));
        }
        __device__ __forceinline__ float2 *downRMeta() const noexcept
        {
            const std::size_t m = static_cast<std::size_t>(row_cap);
            const std::size_t r = static_cast<std::size_t>(low_rank);
            return reinterpret_cast<float2 *>(
                raw + downPBase() + align64(m * r) + align64(m * (r / 32u) * sizeof(float2)) + align64(m * r));
        }
        __device__ __forceinline__ float *hcDownPartials() const noexcept
        {
            const std::size_t m = static_cast<std::size_t>(row_cap);
            const std::size_t h = static_cast<std::size_t>(hidden);
            const std::size_t r = static_cast<std::size_t>(low_rank);
            std::size_t off = downPBase();
            off += align64(m * r) + align64(m * (r / 32u) * sizeof(float2));
            off += align64(m * r) + align64(m * (r / 32u) * sizeof(float2));
            off += align64(m * h) + align64(m * (h / 32u) * sizeof(float2));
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
        const std::size_t m = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t h = static_cast<std::size_t>(hidden);
        const std::size_t r = static_cast<std::size_t>(low_rank);
        VerifierHCScratch s{};
        s.raw = raw;
        s.row_cap = row_cap > 0 ? row_cap : 1;
        s.hidden = hidden;
        s.low_rank = low_rank;
        s.bar = reinterpret_cast<std::uint32_t *>(raw);
        std::size_t off = align64(kBarrierBytes);
        off += align64(m * 4u * h);
        off += align64(m * ((4u * h) / 32u) * sizeof(float2));
        off += align64(m * r) + align64(m * (r / 32u) * sizeof(float2));
        off += align64(m * r) + align64(m * (r / 32u) * sizeof(float2));
        s.mixed_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(m * h);
        s.mixed_meta = reinterpret_cast<float2 *>(raw + off);
        off += align64(m * (h / 32u) * sizeof(float2));
        const std::size_t splitk_bytes = static_cast<std::size_t>(kMaxSplitKDown) * m * r * sizeof(float);
        const std::size_t mixed_h2_bytes = m * (h / 2u) * sizeof(std::uint32_t);
        off += align64(splitk_bytes > mixed_h2_bytes ? splitk_bytes : mixed_h2_bytes);
        tail_off = off;
        return s;
    }

    /**
     * @brief Persistent cooperative generation-counter grid barrier.
     *
     * Exact kStride=65536 low-16-bit self-zeroing protocol shared with ROCmRetainedPrefillHCFFN.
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
        __syncthreads();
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
        float *lds_red) noexcept // >= 1024 floats
    {
        if (live_rows <= 0 || op.encoding == WeightEncoding::Absent)
            return;
        const int tid = static_cast<int>(threadIdx.x);
        const int K = op.k;
        const int N = op.n;

        // Small-N fast parallel path (HC_Injection N=4 -> 32 CTAs, GDN w_a/w_b N=8 -> 64 CTAs!)
        if (N <= 16 || live_rows == 1)
        {
            const int total_tasks = live_rows * N;
            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int row = task / N;
                const int col = task - row * N;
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
                __syncthreads();
            }
            return;
        }

        // Large-N multi-row weight-reusing path (4 rows/tile -> 256-1024 CTAs + 1-sync parallel reduction!)
        const int r_tiles = (live_rows + 3) >> 2;
        const int total_tasks = N * r_tiles;
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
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

        // Phase 1: Fused Optional ResidualWrite + Zero-Stack Register-Cached BranchRMSNorm + SingleQ8
        {
            std::int8_t *norm_q8 = sc.normQ8();
            float2 *norm_meta = sc.normMeta();
            const int total_branches = live * 4;
            for (int task = static_cast<int>(blockIdx.x); task < total_branches; task += static_cast<int>(grid_size))
            {
                const int row = task >> 2;
                const int branch = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * static_cast<std::size_t>(H);
                const float *branch_gain = hc.norm_gain + static_cast<std::size_t>(branch) * static_cast<std::size_t>(H);
                if (H == 2560)
                {
                    float vals[10];
                    float partial = 0.0f;
                    if (hc.has_previous_write)
                    {
                        const float gate = qwen4exp::branch_norm_native::residualGate(hc.prev_write_gates[task]);
                        const float *res = hc.prev_write_residual + base;
                        const float *blk = hc.prev_write_block + static_cast<std::size_t>(row) * 2560u;
                        float *dst = hc.trunk_out + base;
#pragma unroll
                        for (int i = 0; i < 10; ++i)
                        {
                            const int ch = tid + i * 256;
                            const float v = qwen4exp::branch_norm_native::residualValue(res[ch], gate, blk[ch]);
                            dst[ch] = v;
                            vals[i] = v;
                            partial = fmaf(v, v, partial);
                        }
                    }
                    else
                    {
                        const float *src = hc.trunk_out + base;
#pragma unroll
                        for (int i = 0; i < 10; ++i)
                        {
                            const float v = src[tid + i * 256];
                            vals[i] = v;
                            partial = fmaf(v, v, partial);
                        }
                    }
                    const float sum = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        partial, lds_buf, static_cast<unsigned>(tid), true);
                    const float inv = qwen4exp::branch_norm_native::normalizationInverse(sum, 2560, hc.hc_eps);
#pragma unroll
                    for (int i = 0; i < 10; ++i)
                    {
                        const int ch = tid + i * 256;
                        const std::size_t idx = base + static_cast<std::size_t>(ch);
                        const float nv = qwen4exp::branch_norm_native::normalizedElement(vals[i], inv, branch_gain[ch]);
                        hc.normalized_out[idx] = nv;
                        quantizeBlock32Exact<false>(nv, norm_q8, norm_meta, idx, idx >> 5);
                    }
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
        gridBarrier(sc.bar, grid_size, barrier_phase);

        // Phase 2a: Optional HC injection projection [4, 4H] (FP32 or NativeQuantised DownCB)
        if (hc.injection.encoding != WeightEncoding::Absent && hc.injection_out)
        {
            if (hc.injection.encoding == WeightEncoding::NativeQuantised)
            {
                orderedQuantisedProjMultiRow<DownCB, false>(
                    hc.injection.quantised, hc.injection.k_partitions, live, 4, 4 * H,
                    sc.normQ8(), sc.normMeta(), decoder, lds_buf,
                    DirectRowMajorStore{hc.injection_out, 4});
            }
            else
            {
                floatingProjMultiRow(hc.injection, live, hc.normalized_out, hc.injection_out, lds_buf);
            }
        }

        // Phase 2b: CTA-Parallel Split-K HC Down [R, 4H] (160 CTAs at R=320, kb=16, live=8)
        const int blocks4h = (4 * H) >> 5;
        const int down_kb = (hc.hc_down.k_partitions > 0)
            ? ((hc.hc_down.k_partitions > blocks4h) ? blocks4h : hc.hc_down.k_partitions)
            : 1;
        const bool use_cta_splitk_down =
            fast_cb::kHasFastPath<DownCB> && (down_kb > 1) && (down_kb <= kMaxSplitKDown) && ((R & 31) == 0);

        if constexpr (fast_cb::kHasFastPath<DownCB>)
        {
            if (use_cta_splitk_down)
            {
                const auto up = fast_cb::hoistUniformPlanes(hc.hc_down.quantised, static_cast<std::uint32_t>(R));
                const std::int8_t *norm_q8 = sc.normQ8();
                const float2 *norm_meta = sc.normMeta();
                float *partials = sc.hcDownPartials();
                const int stride = (blocks4h + down_kb - 1) / down_kb;
                const int n_tiles = R >> 5;
                const int r_pow2 = (live <= 1) ? 1 : ((live <= 2) ? 2 : ((live <= 4) ? 4 : 8));
                const int p_per_cta = 8 / r_pow2;
                const int p_chunks = (down_kb + p_per_cta - 1) / p_per_cta;
                const int r_chunks = (live + r_pow2 - 1) / r_pow2;
                const int total_tasks = n_tiles * p_chunks * r_chunks;
                const int sg = tid >> 5;
                const int lc = tid & 31;
                const int r_local = sg & (r_pow2 - 1);
                const int p_local = sg / r_pow2;

                for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(grid_size))
                {
                    const int n_tile = task % n_tiles;
                    const int rem = task / n_tiles;
                    const int p_chunk = rem % p_chunks;
                    const int r_chunk = rem / p_chunks;
                    const int col = (n_tile << 5) + lc;
                    const int p = p_chunk * p_per_cta + p_local;
                    const int row = r_chunk * r_pow2 + r_local;
                    if (p >= down_kb || row >= live)
                        continue;
                    const int b_begin = p * stride;
                    const int b_end = (b_begin + stride < blocks4h) ? (b_begin + stride) : blocks4h;
                    float acc = 0.0f;
                    if (b_begin < b_end)
                    {
                        const std::int8_t *rx_q8 = norm_q8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
                        const float2 *rx_meta = norm_meta + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks4h);
                        auto cur = fast_cb::prefetchFastBlock<DownCB, false>(
                            up, static_cast<std::uint32_t>(b_begin), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b_begin; b < b_end; ++b)
                        {
                            fast_cb::FastBlockRaw<DownCB> nxt{};
                            if (b + 1 < b_end)
                                nxt = fast_cb::prefetchFastBlock<DownCB, false>(
                                    up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::size_t lin =
                                static_cast<std::size_t>(b) * static_cast<std::size_t>(up.n) +
                                static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<DownCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            const std::size_t boff = static_cast<std::size_t>(b) * 32u;
                            acc = fast_cb::accumulateFastBlockSingleRow<DownCB>(
                                acc, w, s_lo, s_hi,
                                fast_cb::loadActInt4(rx_q8 + boff),
                                fast_cb::loadActInt4(rx_q8 + boff + 16u),
                                rx_meta[b]);
                            cur = nxt;
                        }
                    }
                    partials[(static_cast<std::size_t>(p) * static_cast<std::size_t>(live) +
                              static_cast<std::size_t>(row)) * static_cast<std::size_t>(R) +
                             static_cast<std::size_t>(col)] = acc;
                }
            }
            else
            {
                orderedQuantisedProjMultiRow<DownCB, false>(
                    hc.hc_down.quantised, hc.hc_down.k_partitions, live, R, 4 * H,
                    sc.normQ8(), sc.normMeta(), decoder, lds_buf,
                    DirectRowMajorStore{hc.raw_down_out, R});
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

        // Phase 2c: Fused ascending HC_Down fold + exact /4-SiLU + TwoTermQ8
        {
            std::int8_t *down_p = sc.downP();
            float2 *down_p_meta = sc.downPMeta();
            std::int8_t *down_r = sc.downR();
            float2 *down_r_meta = sc.downRMeta();
            const float *partials = sc.hcDownPartials();
            const int r_blocks = R >> 5;
            const int total_r_blocks = live * r_blocks;
            const int sg = tid >> 5;
            const int lane = tid & 31;
            const int sg_count = kThreads >> 5;
            const std::size_t row_plane = static_cast<std::size_t>(live) * static_cast<std::size_t>(R);
            for (int blk_base = static_cast<int>(blockIdx.x) * sg_count;
                 blk_base < total_r_blocks;
                 blk_base += static_cast<int>(grid_size) * sg_count)
            {
                const int blk = blk_base + sg;
                if (blk < total_r_blocks)
                {
                    const std::size_t off = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
                    float raw = 0.0f;
                    if (use_cta_splitk_down)
                    {
                        for (int p = 0; p < down_kb; ++p)
                            raw = device_fp32_contract::add(raw, partials[static_cast<std::size_t>(p) * row_plane + off]);
                        if (hc.raw_down_out)
                            hc.raw_down_out[off] = raw;
                    }
                    else
                    {
                        raw = hc.raw_down_out[off];
                    }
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
                    down_p[off] = static_cast<std::int8_t>(p_q);
                    int p_sum = p_q;
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        p_sum += __shfl_xor(p_sum, mask, 32);
                    if (lane == 0)
                        down_p_meta[blk] = make_float2(p_scale, static_cast<float>(p_sum));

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
                    down_r[off] = static_cast<std::int8_t>(r_q);
                    int r_sum = r_q;
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        r_sum += __shfl_xor(r_sum, mask, 32);
                    if (lane == 0)
                        down_r_meta[blk] = make_float2(r_scale, static_cast<float>(r_sum));
                }
            }
        }
        gridBarrier(sc.bar, grid_size, barrier_phase);

        // Phase 3 (FUSED!): TwoTermQ8 HC_Up [4H, R] + ResidualRead + SingleQ8 (mixed_q8) + half2 pack
        // Zero intermediate gridBarrier and zero 320 KB read_logits_out HBM2 reload!
        if constexpr (fast_cb::kHasFastPath<UpCB>)
        {
            const auto up = fast_cb::hoistUniformPlanes(hc.hc_up.quantised, static_cast<std::uint32_t>(4 * H));
            const std::int8_t *down_p = sc.downP();
            const float2 *down_p_meta = sc.downPMeta();
            const std::int8_t *down_r = sc.downR();
            const float2 *down_r_meta = sc.downRMeta();
            std::uint32_t *mixed_h2 = sc.mixedHalf2();
            const int blocks_r = R >> 5;
            const int h_blocks = H >> 5;
            const int r_chunks = (live + 3) >> 2;
            const int total_tiles = h_blocks * r_chunks;
            const int lc = tid & 31;          // 0..31 channel within 32-col block
            const int r_loc = (tid >> 5) & 3; // 0..3 row within 4-row chunk
            const int bp = tid >> 7;          // 0 -> branches (0,1); 1 -> branches (2,3)

            for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(grid_size))
            {
                const int blk = tile % h_blocks;
                const int r_chunk = tile / h_blocks;
                const int ch = (blk << 5) + lc;
                const int row = (r_chunk << 2) + r_loc;
                const bool row_ok = (row < live);

                if (row_ok)
                {
                    const std::int8_t *rp_q8 = down_p + static_cast<std::size_t>(row) * static_cast<std::size_t>(R);
                    const float2 *rp_meta = down_p_meta + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_r);
                    const std::int8_t *rr_q8 = down_r + static_cast<std::size_t>(row) * static_cast<std::size_t>(R);
                    const float2 *rr_meta = down_r_meta + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_r);
                    const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);

#pragma unroll
                    for (int sub = 0; sub < 2; ++sub)
                    {
                        const int branch = bp * 2 + sub;
                        const int col = branch * H + ch;
                        float s0 = 0.0f, s1 = 0.0f;
                        auto cur = fast_cb::prefetchFastBlock<UpCB, false>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = 0; b < blocks_r; ++b)
                        {
                            fast_cb::FastBlockRaw<UpCB> nxt{};
                            if (b + 1 < blocks_r)
                                nxt = fast_cb::prefetchFastBlock<UpCB, false>(
                                    up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::size_t lin =
                                static_cast<std::size_t>(b) * static_cast<std::size_t>(up.n) +
                                static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<UpCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            const std::size_t boff = static_cast<std::size_t>(b) * 32u;
                            s0 = fast_cb::accumulateFastBlockSingleRow<UpCB>(
                                s0, w, s_lo, s_hi,
                                fast_cb::loadActInt4(rp_q8 + boff), fast_cb::loadActInt4(rp_q8 + boff + 16u), rp_meta[b]);
                            s1 = fast_cb::accumulateFastBlockSingleRow<UpCB>(
                                s1, w, s_lo, s_hi,
                                fast_cb::loadActInt4(rr_q8 + boff), fast_cb::loadActInt4(rr_q8 + boff + 16u), rr_meta[b]);
                            cur = nxt;
                        }
                        const float val = device_fp32_contract::add(s0, s1);
                        if (hc.read_logits_out)
                            hc.read_logits_out[row4 + static_cast<std::size_t>(col)] = val;
                        lds_buf[(r_loc * 4 + branch) * 32 + lc] = val;
                    }
                }
                __syncthreads();
                if (bp == 0 && row_ok)
                {
                    const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
                    float mixed = 0.0f;
#pragma unroll
                    for (int b = 0; b < 4; ++b)
                    {
                        const std::size_t off4 = row4 + static_cast<std::size_t>(b) * static_cast<std::size_t>(H) +
                                                 static_cast<std::size_t>(ch);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(
                            mixed, lds_buf[(r_loc * 4 + b) * 32 + lc], hc.normalized_out[off4]);
                    }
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
                        if ((lc & 1) == 0)
                            mixed_h2[out_off >> 1] = packHalf2BitsExact(mixed, partner);
                    }
                }
                __syncthreads();
            }
            gridBarrier(sc.bar, grid_size, barrier_phase);
            return;
        }

        // Universal fallback (UpCB < 0)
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
#endif // defined(__HIPCC__)

} // namespace llaminar2::rocm::grouped_verifier
