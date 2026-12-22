/**
 * @file CUDANativeQuantisedPrefillDevice.cuh
 * @brief Shared CUDA prefill device primitives and the canonical BK64 tile.
 *
 * Production launch bridges and focused candidate tests instantiate this same
 * arithmetic body. Staging changes only how immutable packed operands reach the
 * existing two shared-memory slots. It never changes persistent VRAM storage,
 * scales, MMA arithmetic, public-M1 partition boundaries or the ordered FP32 fold.
 *
 * An asynchronous slot has one copy/decode owner per packed block. That owner
 * waits for its own copies before expanding in place; the CTA publication
 * barrier then joins all decoded payload and metadata producers. Slot reuse
 * follows the same barrier after every old consumer is finished. No allocation,
 * host transfer, or stream/device synchronization occurs inside the kernel.
 * RegisterDecode remains the default until a complete resource/byte/economy
 * tournament authorizes another explicitly represented launch configuration.
 * IQ4_XS physical format 24 preserves the original half base and raw six-bit
 * coefficient in separate 16-bit planes. Its LUT payload and source4 reduction
 * schedule are unchanged; the coefficient is storage metadata, never a minimum.
 */
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include "CUDANativeQuantisedDecodeCommon.cuh"
#include "CUDANativeQuantisedPrefillSchedule.h"

namespace llaminar2::cuda::prefill
{
    using llaminar2::cuda_native_quantised::fp16_bits_to_float;

    /// Two adjacent native 32-value blocks form one INT8 MMA K tile.
    inline constexpr int BK64 = 64;
    /// Padding retains 16-byte alignment for shared ldmatrix row addresses.
    inline constexpr int SMEM_PAD_64 = 16;
    inline constexpr int SMEM_STRIDE_64 = BK64 + SMEM_PAD_64;

    /** @brief Map one MMA accumulator element to its logical output row.
     * @param lane_id Lane in the 32-thread warp.
     * @param elem Accumulator element, in the range [0,4).
     * @return Row offset within the 16-row MMA fragment.
     */
    [[maybe_unused]] __device__ __forceinline__ int frag_row(int lane_id, int elem)
    {
        return (elem >> 1) * 8 + (lane_id >> 2);
    }

    /** @brief Map one MMA accumulator element to its logical output column.
     * @param lane_id Lane in the 32-thread warp.
     * @param elem Accumulator element, in the range [0,4).
     * @return Column offset within the eight-column MMA fragment.
     */
    [[maybe_unused]] __device__ __forceinline__ int frag_col(int lane_id, int elem)
    {
        return (lane_id & 3) * 2 + (elem & 1);
    }

    /** @brief Queue one aligned global-to-shared copy in this thread's group.
     * @param smem_dst Sixteen-byte-aligned destination with unique copy ownership.
     * @param gmem_src Sixteen-byte-aligned persistent global source.
     * @param src_size Sixteen for a valid vector, zero for a zero-filled tail.
     * Callers must commit and wait, then join producers before another thread reads.
     */
    [[maybe_unused]] __device__ __forceinline__ void cp_async_cg_16_zfill_128(
        void *smem_dst, const void *gmem_src, int src_size)
    {
        const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(gmem_src), "r"(src_size) : "memory");
    }

    /** @brief Commit this thread's queued copies as one asynchronous group. */
    [[maybe_unused]] __device__ __forceinline__ void cp_async_commit()
    {
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    /** @brief Wait until at most N committed copy groups remain outstanding.
     * @tparam N Immediate hardware wait-group bound; zero joins all own copies.
     * This is thread-owned completion, not a CTA-wide publication barrier.
     */
    template <int N>
    __device__ __forceinline__ void cp_async_wait()
    {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
    }

    // Named barrier: sync a subset of threads within a CTA.
    // barrier_id: 0-15 (hardware barrier slot), thread_count: participating threads.
    // Has acquire/release memory ordering (like __syncthreads but scoped to participants).
    /** @brief Join the declared CTA participants with acquire/release ordering.
     * @param barrier_id Hardware barrier slot in [0,16).
     * @param thread_count Exact number of participating threads.
     */
    [[maybe_unused]] __device__ __forceinline__ void named_bar_sync(int barrier_id, int thread_count)
    {
        asm volatile("bar.sync %0, %1;" : : "r"(barrier_id), "r"(thread_count) : "memory");
    }

    /** @brief Read the activation fragment after shared-memory publication.
     * @param frag Receives four packed activation registers.
     * @param smem_base Published activation tile, addressed in 32-bit words.
     * @param stride_words Shared row stride, including layout padding.
     * @param lane_id Lane participating in the complete warp load.
     */
    [[maybe_unused]] __device__ __forceinline__ void load_ldmatrix_a_m16n8k32(
        uint32_t frag[4],
        const int *smem_base,
        int stride_words,
        int lane_id)
    {
#if __CUDA_ARCH__ >= 800
        const int *xs = smem_base + (lane_id % 16) * stride_words + (lane_id / 16) * 4;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
                     : "l"(xs));
#else
        (void)frag;
        (void)smem_base;
        (void)stride_words;
        (void)lane_id;
#endif
    }

    /** @brief Read the decoded weight fragment after producer publication.
     * @param frag Receives two packed weight registers.
     * @param smem_base Published decoded weight tile in 32-bit words.
     * @param stride_words Shared row stride, including layout padding.
     * @param lane_id Lane participating in the complete warp load.
     */
    [[maybe_unused]] __device__ __forceinline__ void load_ldmatrix_b_m16n8k32(
        uint32_t frag[2],
        const int *smem_base,
        int stride_words,
        int lane_id)
    {
#if __CUDA_ARCH__ >= 800
        const int *xs = smem_base + (lane_id % 8) * stride_words + ((lane_id / 8) * 4) % 8;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
                     : "=r"(frag[0]), "=r"(frag[1])
                     : "l"(xs));
#else
        (void)frag;
        (void)smem_base;
        (void)stride_words;
        (void)lane_id;
#endif
    }

    /** @brief Accumulate one exact signed-INT8 MMA fragment into INT32.
     * @param D Input/output integer accumulator registers.
     * @param A Four activation fragment registers from ldmatrix.
     * @param B Two weight fragment registers from ldmatrix.
     * Floating scaling and the canonical ordered fold remain separate operations.
     */
    [[maybe_unused]] __device__ __forceinline__ void mma_m16n8k32_s8(
        int32_t D[4],
        const uint32_t A[4],
        const uint32_t B[2])
    {
#if __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3},"
            "{%4, %5, %6, %7},"
            "{%8, %9},"
            "{%0, %1, %2, %3};\n"
            : "+r"(D[0]), "+r"(D[1]), "+r"(D[2]), "+r"(D[3])
            : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),
              "r"(B[0]), "r"(B[1]));
#else
        (void)D;
        (void)A;
        (void)B;
#endif
    }

    // =========================================================================
    // BK=64 kernel: processes 2 quantized blocks per K-tile iteration.
    // Halves the number of K-loop iterations, halving barrier and decode
    // overhead while doubling MMA work per iteration.
    // Templatized on CODEBOOK_ID for any single-scale or asymmetric format.
    // For 16-byte payloads (CB 0,4,5): vectorized int4 load + specialized decode.
    // Other payloads use their registered decode_groups<CB>() implementation.
    // Asymmetric formats (CB 5,7): adds min correction via sum_A.
    // B payload is decoded directly from global → registers → smem_B
    // (no staging buffer), saving 8KB smem and eliminating extra traffic.
    // =========================================================================
    /**
     * @brief Exclusive CTA-local storage of one original BK64 tensor-core tile.
     * @details Array shapes and element alignment agree with the standalone
     * launch. A resident owner can reuse the same storage after the old
     * consumers join; no per-projection or per-codebook allocation is implied.
     */
    template<uint8_t Codebook, int BM, int BN, int Stages> struct BK64TileScratch
    {
        using Traits = llaminar2::cuda_native_quantised::CodebookTraits<Codebook>;
        static constexpr bool NeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;
        static constexpr int CorrectionGroups = Traits::is_asymmetric ? 2 : (Traits::is_iq1_m ? 8 : 4);
        alignas(16) int8_t a[Stages][BM * SMEM_STRIDE_64];
        alignas(16) int8_t b[Stages][BN * SMEM_STRIDE_64];
        alignas(16) uint16_t scales[Stages][2 * BN];
        float activationScales[Stages][BM * 2];
        uint16_t mins[Stages][Traits::requires_secondary_metadata ? 2 * BN : 1];
        uint32_t emins[Stages][Traits::is_dual_scale_asym ? 2 * BN : 1];
        uint16_t iq1m[Stages][Traits::is_iq1_m ? 2 * BN : 1];
        volatile int16_t corrections[Stages][NeedsSums ? BM * CorrectionGroups : 1];
    };

    /** @brief Exact CTA tile coordinates in one already-admitted live projection. */
    struct BK64Tile
    {
        unsigned rows;
        unsigned columns;
        unsigned partition;
    };

    // Occupancy hint: BM=128 (8 warps) → target 2 blocks/SM (≤128 regs/thread).
    //                 BM=64  (4 warps) → target 3 blocks/SM (≤170 regs/thread).
    // STAGES_=1: single-buffered (half smem, no load/compute overlap, higher occupancy).
    // STAGES_=2: double-buffered (overlaps decode(next) with compute(current)).
    /**
     * @brief Execute one all-format BK64 tile with an explicit staging schedule.
     * @tparam CODEBOOK_ID Registered physical weight encoding.
     * @tparam BM Number of activation rows owned by the CTA.
     * @tparam BN Number of output columns owned by the CTA.
     * @tparam WARPS_M Warp partition along activation rows.
     * @tparam WARPS_N Warp partition along output columns.
     * @tparam STAGES_ Number of shared operand slots (one or two).
     * @tparam CANONICAL_KPART Whether this CTA publishes a private serial-K slice.
     * @tparam BLOCK_SIZE_ Compile-time CTA thread count.
     * @tparam MIN_BLOCKS_HINT Reviewed register/occupancy launch bound.
     * @tparam STAGING Compile-time operand publication policy; never arithmetic.
     * @param A Persistent quantized activations, row-major [M,K].
     * @param payload Native packed weights, block-major [K/32,N,payload_bytes].
     * @param meta_B Typed metadata planes (per-block words or superblock-coded) and phase.
     * @param C Disjoint output or persistent canonical-partition workspace.
     * @param scales_A Row-major activation scales [M,K/32].
     * @param sums_A Optional block-major activation sums [K/32,M].
     * @param C_existing Optional existing output for the beta epilogue.
     * @param bias Optional persistent output-column bias.
     * @param M Logical activation rows.
     * @param N Logical output columns.
     * @param K Positive reduction width divisible by 32.
     * @param alpha Partition scale, applied in the canonical arithmetic position.
     * @param beta Existing-output scale, applied only in the final epilogue.
     * @param serial_partitions Immutable public-M1 partition count and span.
     * @param serial_m1_uses_ordered_reducer Whether direct output must retain that fold.
     * @param tile Exact logical live tile coordinates, not resident grid coordinates.
     * @param storage Original CTA-owned arithmetic scratch; an outer caller joins before reuse.
     */
    template <uint8_t CODEBOOK_ID, int BM, int BN, int WARPS_M, int WARPS_N,
              int STAGES_ = 2,
              bool CANONICAL_KPART = false,
              int BLOCK_SIZE_ = WARPS_M * WARPS_N * 32,
              int MIN_BLOCKS_HINT = (STAGES_ == 1)
                                        ? ((BLOCK_SIZE_ >= 256) ? 3 : 4)
                                        : ((BLOCK_SIZE_ >= 256) ? 2 : 3),
              PrefillStagingSchedule STAGING = PrefillStagingSchedule::RegisterDecode,
              class IQGrids = llaminar2::cuda_native_quantised::SymbolBackedIQGrids>
    __device__ __forceinline__ void executeNativeQuantisedBK64Tile(
        const int8_t *__restrict__ A,
        const uint8_t *__restrict__ payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes meta_B,
        float *__restrict__ C,
        const float *__restrict__ scales_A,
        const int32_t *__restrict__ sums_A,
        const float *__restrict__ C_existing,
        const float *__restrict__ bias,
        int M,
        int N,
        int K,
        float alpha,
        float beta,
        CanonicalM1PartitionGeometry serial_partitions,
        int serial_m1_uses_ordered_reducer, BK64Tile tile,
        BK64TileScratch<CODEBOOK_ID, BM, BN, STAGES_> &storage, const IQGrids &iq = {})
    {
#define LLAMINAR_BK64_RESIDENT_TILE
#include "CUDANativeQuantisedBK64TileBody.inc"
#undef LLAMINAR_BK64_RESIDENT_TILE
    }

    /** @brief Original standalone projection entry with its original native CUDA resource geometry. */
    template <uint8_t CODEBOOK_ID, int BM, int BN, int WARPS_M, int WARPS_N,
              int STAGES_ = 2,
              bool CANONICAL_KPART = false,
              int BLOCK_SIZE_ = WARPS_M * WARPS_N * 32,
              int MIN_BLOCKS_HINT = (STAGES_ == 1)
                                        ? ((BLOCK_SIZE_ >= 256) ? 3 : 4)
                                        : ((BLOCK_SIZE_ >= 256) ? 2 : 3),
              PrefillStagingSchedule STAGING = PrefillStagingSchedule::RegisterDecode, class RowExtent = int>
    __global__ __launch_bounds__(BLOCK_SIZE_, MIN_BLOCKS_HINT) void nativeQuantisedTC_BK64(
        const int8_t *__restrict__ A,
        const uint8_t *__restrict__ payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes meta_B,
        float *__restrict__ C,
        const float *__restrict__ scales_A,
        const int32_t *__restrict__ sums_A,
        const float *__restrict__ C_existing,
        const float *__restrict__ bias,
        RowExtent rowExtent,
        int N,
        int K,
        float alpha,
        float beta,
        CanonicalM1PartitionGeometry serial_partitions,
        int serial_m1_uses_ordered_reducer)
    {
        constexpr bool FIXED_ROWS = std::is_same_v<RowExtent, int>;
        static_assert(FIXED_ROWS || CODEBOOK_ID == 19, "Only committed DSpark Q8_0 uses counted prefill extent");
        const int M = [&] {
            if constexpr (FIXED_ROWS) return rowExtent;
            else return rowExtent.liveRows();
        }();
        [[maybe_unused]] const int mPitch = [&] {
            if constexpr (FIXED_ROWS) return rowExtent;
            else return rowExtent.physicalRows();
        }();
        constexpr llaminar2::cuda_native_quantised::SymbolBackedIQGrids iq{};
#include "CUDANativeQuantisedBK64TileBody.inc"
    }

} // namespace llaminar2::cuda::prefill
