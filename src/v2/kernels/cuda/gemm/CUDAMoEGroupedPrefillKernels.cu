/**
 * @file CUDAMoEGroupedPrefillKernels.cu
 * @brief Device-planned, byte-invariant CUDA IMMA projections for grouped MoE prefill.
 *
 * Long MoE prefill has enough independent grouped rows to make integer tensor
 * cores economical, but route counts are replay-time device state. A compact
 * planner therefore scans the device-owned expert counts and publishes a fixed-
 * capacity directory of populated 16-row tiles. Projection CTAs consume that
 * directory directly and execute exact `mma.sync.m16n8k32` integer products.
 *
 * Integer equality alone is not the MTP contract. Every 32-value block is
 * converted through the shared NativeQuantised FP32 contribution helper, accumulated
 * inside the public serial-M1 K partitions, and then folded in ascending
 * partition order. Consequently row grouping, directory order, and CTA
 * scheduling cannot alter a result byte. There are no atomics, allocations,
 * transfers, default streams, host-authored replay metadata, or synchronization
 * calls in this path.
 * IQ4_XS physical format 24 preserves the original half base and raw six-bit
 * coefficient in separate 16-bit planes. Its LUT payload and source4 reduction
 * schedule are unchanged; the coefficient is storage metadata, never a minimum.
 */

#include "CUDAMoEGroupedPrefillKernels.h"
#include "CUDAGroupedSwiGLUEpilogue.cuh"

#include "CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace
{
    constexpr uint32_t kExpertBits = llaminar2::moe_grouped_directory::kExpertBits;
    constexpr uint32_t kExpertMask = (uint32_t{1} << kExpertBits) - 1u;
    constexpr uint32_t kUnusedDirectoryEntry = UINT32_MAX;
    constexpr int kRows = llaminar2::cuda::moe::kGroupedImmaTileRows;
    constexpr int kColumnsPerWarp = 8;
    constexpr int kQuantBlock = 32;



    /** Compile-time resources derived from one arithmetic-neutral CTA width. */
    template <int ColumnsPerBlock>
    struct GroupedImmaGeometry final
    {
        static_assert(ColumnsPerBlock >= 32);
        static_assert((ColumnsPerBlock % kColumnsPerWarp) == 0);
        static_assert((ColumnsPerBlock % kQuantBlock) == 0);

        static constexpr int projection_warps =
            ColumnsPerBlock / kColumnsPerWarp;
        static constexpr int projection_threads = projection_warps * 32;
        static constexpr int projection_minimum_blocks_per_sm =
            1024 / projection_threads > 0
                ? 1024 / projection_threads
                : 1;
    };

    /** Resources for the disjoint gate/up warp-bank schedule. */
    template <int ColumnsPerBlock>
    struct ParallelGateUpGeometry final
    {
        using Projection = GroupedImmaGeometry<ColumnsPerBlock>;
        static constexpr int gate_up_warps = 2 * Projection::projection_warps;
        static constexpr int gate_up_threads = gate_up_warps * 32;
        static constexpr int gate_up_minimum_blocks_per_sm =
            1024 / gate_up_threads > 0
                ? 1024 / gate_up_threads
                : 1;
        static constexpr int gate_up_operand_bytes =
            kRows * kQuantBlock +
            gate_up_warps * kColumnsPerWarp * kQuantBlock;
        static constexpr int gate_up_projection_bytes =
            2 * kRows * ColumnsPerBlock * static_cast<int>(sizeof(float));
        static constexpr int gate_up_shared_bytes =
            gate_up_projection_bytes > gate_up_operand_bytes
                ? gate_up_projection_bytes
                : gate_up_operand_bytes;
    };

    /** Resources for the register-resident paired-projection schedule. */
    template <int ColumnsPerBlock>
    struct PairedGateUpGeometry final
    {
        using Projection = GroupedImmaGeometry<ColumnsPerBlock>;
        static constexpr int gate_up_warps = Projection::projection_warps;
        static constexpr int gate_up_threads = Projection::projection_threads;
        static constexpr int gate_up_minimum_blocks_per_sm =
            Projection::projection_minimum_blocks_per_sm;
        static constexpr int gate_up_operand_bytes =
            kRows * kQuantBlock +
            2 * gate_up_warps * kColumnsPerWarp * kQuantBlock;
        static constexpr int gate_up_value_bytes =
            kRows * ColumnsPerBlock * static_cast<int>(sizeof(float));
        static constexpr int gate_up_shared_bytes =
            gate_up_value_bytes > gate_up_operand_bytes
                ? gate_up_value_bytes
                : gate_up_operand_bytes;
    };

    constexpr uint32_t kSupportedCodebookMask =
        (uint32_t{1} << 0) |
        (uint32_t{1} << 4) |
        (uint32_t{1} << llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook) |
        (uint32_t{1} << llaminar2::kNativeQuantisedMXFP4Codebook) |
        (uint32_t{1} << llaminar2::kNativeQuantisedQ2_0Codebook) |
        (uint32_t{1} << 5) |
        (uint32_t{1} << 6) |
        (uint32_t{1} << 7) |
        (uint32_t{1} << 8) |
        (uint32_t{1} << 9) |
        (uint32_t{1} << 10) |
        (uint32_t{1} << 11) |
        (uint32_t{1} << 12) |
        (uint32_t{1} << 13) |
        (uint32_t{1} << 14) |
        (uint32_t{1} << 15) |
        (uint32_t{1} << 16) |
        (uint32_t{1} << 17) |
        (uint32_t{1} << 19);

    /** Abort the captured graph when device-owned grouping metadata is invalid. */
    __device__ __forceinline__ void failFastInvalidGroupedImmaState()
    {
        __trap();
    }

    /** Return the semantic directory index encoded across CUDA grid Y/Z. */
    __device__ __forceinline__ int directoryIndexFromGrid()
    {
        return static_cast<int>(
            blockIdx.y + blockIdx.z * static_cast<unsigned int>(gridDim.y));
    }

    /** Return the row owned by one `m16n8k32` accumulator element. */
    __device__ __forceinline__ int mmaFragmentRow(int lane, int element)
    {
        return (element >> 1) * 8 + (lane >> 2);
    }

    /** Return the column owned by one `m16n8k32` accumulator element. */
    __device__ __forceinline__ int mmaFragmentColumn(int lane, int element)
    {
        return (lane & 3) * 2 + (element & 1);
    }

    /** Load one row-major 16x32 signed-INT8 A fragment from shared memory. */
    __device__ __forceinline__ void loadMmaA(
        uint32_t fragment[4],
        const int *shared_base,
        int lane)
    {
#if __CUDA_ARCH__ >= 800
        constexpr int kStrideWords = kQuantBlock / sizeof(int32_t);
        const int *address = shared_base +
                             (lane % 16) * kStrideWords +
                             (lane / 16) * 4;
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
            : "=r"(fragment[0]), "=r"(fragment[1]),
              "=r"(fragment[2]), "=r"(fragment[3])
            : "l"(address));
#else
        (void)fragment;
        (void)shared_base;
        (void)lane;
        failFastInvalidGroupedImmaState();
#endif
    }

    /** @brief Symmetric formats whose packed words map directly to one lane's K32 operands. */
    template<uint8_t CodebookId>
    inline constexpr bool kDirectGroupedFragments = CodebookId == llaminar2::kNativeQuantisedMXFP4Codebook ||
        CodebookId == llaminar2::kNativeQuantisedQ8ExecutionCodebook;

    /** @brief One lane's original K32 fragments from live Q8 or MXFP4 operands. */
    template<uint8_t CodebookId>
    __device__ __forceinline__ void loadDirectGroupedFragments(uint32_t (&a)[4], uint32_t (&b)[2],
        const int8_t *input, int k, int block, int row0, int row1,
        const uint8_t *payload, int n, int column, int lane)
    {
        using Traits = llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        static_assert(kDirectGroupedFragments<CodebookId> && !Traits::is_dual_scale && !Traits::is_asymmetric);
        const int sub = lane & 3;
        const auto x = [&](int row, int half) -> uint32_t {
            if (row < 0) return 0;
            const auto offset = static_cast<size_t>(row) * k + block * kQuantBlock + sub * 4 + half * 16;
            return *reinterpret_cast<const uint32_t *>(input + offset);
        };
        a[0] = x(row0, 0); a[1] = x(row1, 0); a[2] = x(row0, 1); a[3] = x(row1, 1);
        b[0] = b[1] = 0;
        if (column < n)
        {
            const auto *tile = payload + (static_cast<size_t>(block) * n + column) * Traits::payload_bytes;
            const auto *words = reinterpret_cast<const uint32_t *>(tile);
            if constexpr (Traits::is_nibble_lut)
                llaminar2::cuda_native_quantised::nibble_lut_decode_word<CodebookId>(words[sub], b[0], b[1]);
            else
            {
                static_assert(Traits::payload_bytes == 32);
                b[0] = words[sub];
                b[1] = words[sub + 4];
            }
        }
    }

    /** Load one column-major 32x8 signed-INT8 B fragment from shared memory. */
    __device__ __forceinline__ void loadMmaB(
        uint32_t fragment[2],
        const int *shared_base,
        int lane)
    {
#if __CUDA_ARCH__ >= 800
        constexpr int kStrideWords = kQuantBlock / sizeof(int32_t);
        const int *address = shared_base +
                             (lane % 8) * kStrideWords +
                             ((lane / 8) * 4) % 8;
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
            : "=r"(fragment[0]), "=r"(fragment[1])
            : "l"(address));
#else
        (void)fragment;
        (void)shared_base;
        (void)lane;
        failFastInvalidGroupedImmaState();
#endif
    }

    /** Execute one exact signed-INT8 `m16n8k32` integer MMA. */
    __device__ __forceinline__ void mmaM16N8K32(
        int32_t accumulator[4],
        const uint32_t a_fragment[4],
        const uint32_t b_fragment[2])
    {
#if __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3},"
            "{%4, %5, %6, %7},"
            "{%8, %9},"
            "{%0, %1, %2, %3};\n"
            : "+r"(accumulator[0]), "+r"(accumulator[1]),
              "+r"(accumulator[2]), "+r"(accumulator[3])
            : "r"(a_fragment[0]), "r"(a_fragment[1]),
              "r"(a_fragment[2]), "r"(a_fragment[3]),
              "r"(b_fragment[0]), "r"(b_fragment[1]));
#else
        (void)accumulator;
        (void)a_fragment;
        (void)b_fragment;
        failFastInvalidGroupedImmaState();
#endif
    }

    /**
     * @brief Validate one descriptor against a compile-time projection format.
     *
     * The check is block-uniform because every CTA owns one expert. A malformed
     * descriptor traps the graph instead of silently publishing zeros.
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ bool descriptorMatches(
        const llaminar2::DeviceNativeQuantisedMatrixDesc &desc,
        int N,
        int K)
    {
        using Traits =
            llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        return desc.payload && desc.scales &&
               desc.n == N && desc.k == K &&
               desc.blocks_per_row == static_cast<uint32_t>(K / kQuantBlock) &&
               llaminar2::cuda_native_quantised::native_quantised_descriptor_codebook_matches<CodebookId>(desc.codebook_id) &&
               ::llaminar2::nativeQuantisedLayoutValid(desc.codebook_id, desc.metadata_layout) &&
               // A coded matrix keeps its superblock plane in `mins` and has no emins plane.
               ((desc.metadata_layout & 0x80u) ? desc.mins != nullptr
                : ((!Traits::requires_secondary_metadata ||
                    (Traits::is_iq4_source_scale && desc.codebook_id == 4) || desc.mins) &&
                   (!Traits::is_dual_scale_asym || desc.emins)));
    }

    /**
     * @brief Validate an IQ4 peer operand while the exact gate id owns dispatch.
     * @tparam CodebookId Physical gate format of this specialization.
     * @param desc Operand whose physical metadata remains authoritative.
     * @param N Output columns.
     * @param K Input columns.
     * @return True only for the declared format or its explicit IQ4 LUT peer.
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ bool pairedDescriptorMatches(
        const llaminar2::DeviceNativeQuantisedMatrixDesc &desc, int N, int K)
    {
        if constexpr (llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::is_iq4_lut)
            return desc.codebook_id == 4 ? descriptorMatches<4>(desc, N, K)
                : desc.codebook_id == llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook &&
                  descriptorMatches<llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook>(desc, N, K);
        return descriptorMatches<CodebookId>(desc, N, K);
    }

    /**
     * @brief Publish one MMA dot through the shared byte-exact FP32 contract.
     *
     * MMA changes only how the exact integer terms are obtained. Activation
     * sums, scale/minimum metadata, IQ1 delta terms, and every FP32 rounding
     * boundary remain identical to serial DP4A decode.
     * @param physical_codebook Actual operand identity within the IQ4 payload family.
     * @tparam MetadataForm `void` reads the block metadata through the runtime
     *         representation branch; a NativeQuantisedMetadataReadFormTag reads
     *         it with that compile-time form (see loadBlockMetadataAs()).
     */

    /// A direct partition-parallel column group: NG n8 groups per lane, NG warps (concurrent partitions).
    template<int NG> inline constexpr int kDirectStageFloats = NG * kRows * NG * 8;

    /** @brief One lane's operands of one K32 block for four n8 column groups. */
    template<uint8_t CodebookId, int NG>
    struct DirectBlockOperands
    {
        uint32_t a[4];
        uint32_t b[NG][2];
        float activationScale[2];
        float weightScale[NG][2];
    };

    template<uint8_t CodebookId, int NG>
    __device__ __forceinline__ void loadDirectBlockOperands(DirectBlockOperands<CodebookId, NG> &o,
        const int8_t *input, const float *scales, int k, int blocksPerRow, int block, const int (&rows)[2],
        const uint8_t *payload, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes meta,
        int n, int colBase, int lane)
    {
        using Traits = llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        const int sub = lane & 3, r = lane >> 2;
        const auto x = [&](int row, int half) -> uint32_t {
            if (row < 0) return 0;
            return *reinterpret_cast<const uint32_t *>(
                input + static_cast<size_t>(row) * k + block * kQuantBlock + sub * 4 + half * 16);
        };
        o.a[0] = x(rows[0], 0); o.a[1] = x(rows[1], 0); o.a[2] = x(rows[0], 1); o.a[3] = x(rows[1], 1);
#pragma unroll
        for (int h = 0; h < 2; ++h)
            o.activationScale[h] = rows[h] >= 0 ? scales[static_cast<size_t>(rows[h]) * blocksPerRow + block] : 0.0f;
#pragma unroll
        for (int g = 0; g < NG; ++g)
        {
            o.b[g][0] = o.b[g][1] = 0u;
            const int column = colBase + g * 8 + r;
            if (column < n)
            {
                const auto *words = reinterpret_cast<const uint32_t *>(
                    payload + (static_cast<size_t>(block) * n + column) * Traits::payload_bytes);
                if constexpr (Traits::is_nibble_lut)
                    llaminar2::cuda_native_quantised::nibble_lut_decode_word<CodebookId>(words[sub], o.b[g][0], o.b[g][1]);
                else
                {
                    o.b[g][0] = words[sub];
                    o.b[g][1] = words[sub + 4];
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const int c = colBase + g * 8 + sub * 2 + h;
                o.weightScale[g][h] = 0.0f;
                if (c < n)
                {
                    const auto words = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(
                        meta, ::llaminar2::native_quantised_scale::blockMajorAddress(meta, block, c, n));
                    o.weightScale[g][h] = llaminar2::cuda_native_quantised::native_quantised_single_scale_rn<CodebookId>(
                        words.primary, words.secondary);
                }
            }
        }
    }

    /**
     * @brief Partition-parallel schedule of one 16x32 direct-fragment (Q8/MXFP4) grouped IMMA column group.
     *
     * Same arithmetic as the original per-warp loop for every output cell:
     * each ordered K partition p accumulates partial_p = fadd_rn chain of
     * singleScaleBlock(dot, weightScale, activationScale) over its blocks in
     * ascending order from +0; the cell total folds partial_0..partial_{P-1}
     * in order from +0. Only the owner changes: four warps of one column
     * group compute four consecutive partitions concurrently (each lane
     * carrying four n8 column groups, so every A fragment feeds four exact
     * IMMAs), then 128 fold threads add the staged partials in partition
     * order. CTA-uniform round count; every thread of the CTA must call it.
     * @param rows Source activation rows of local rows lane/4 and lane/4+8 (-1 when inactive).
     * @param total Out: running fold of this thread's four cells (groupThread*4 + i of the 16x32 block).
     */
    template<uint8_t CodebookId, int NG, bool Prefetch>
    __device__ __forceinline__ void directPartitionParallelGroup(float (&total)[4], float *stage,
        const int8_t *input, const float *scales, int k, int kPartitions, const int (&rows)[2],
        const uint8_t *payload, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes meta,
        int n, int colBase, int lane, int sub)
    {
        const int blocksPerRow = k / kQuantBlock;
        const int blocksPerPartition = (blocksPerRow + kPartitions - 1) / kPartitions;
        const int groupThread = sub * 32 + lane;
#pragma unroll
        for (int i = 0; i < 4; ++i) total[i] = 0.0f;
        constexpr int W = NG, C = NG * 8; // warps per group, columns per group
        static_assert(W * 32 * 4 == kRows * C);
        const int rounds = (kPartitions + W - 1) / W;
        for (int round = 0; round < rounds; ++round)
        {
            const int partition = round * W + sub;
            if (partition < kPartitions)
            {
                float partial[NG][4] = {};
                const int begin = partition * blocksPerPartition;
                const int end = min(blocksPerRow, begin + blocksPerPartition);
                DirectBlockOperands<CodebookId, NG> current, next;
                if (Prefetch && begin < end)
                    loadDirectBlockOperands<CodebookId, NG>(current, input, scales, k, blocksPerRow, begin, rows,
                        payload, meta, n, colBase, lane);
                for (int block = begin; block < end; ++block)
                {
                    if (!Prefetch)
                        loadDirectBlockOperands<CodebookId, NG>(current, input, scales, k, blocksPerRow, block, rows,
                            payload, meta, n, colBase, lane);
                    else if (block + 1 < end)
                        loadDirectBlockOperands<CodebookId, NG>(next, input, scales, k, blocksPerRow, block + 1, rows,
                            payload, meta, n, colBase, lane);
#pragma unroll
                    for (int g = 0; g < NG; ++g)
                    {
                        int32_t dot[4] = {0, 0, 0, 0};
                        mmaM16N8K32(dot, current.a, current.b[g]);
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                        {
                            const int h = e >> 1, column = colBase + g * 8 + (lane & 3) * 2 + (e & 1);
                            if (rows[h] < 0 || column >= n) continue;
                            partial[g][e] = __fadd_rn(partial[g][e],
                                llaminar2::device_native_quantised_contract::singleScaleBlock(
                                    dot[e], current.weightScale[g][e & 1], current.activationScale[h]));
                        }
                    }
                    if (Prefetch && block + 1 < end) current = next;
                }
                float *slab = stage + sub * kRows * C;
#pragma unroll
                for (int g = 0; g < NG; ++g)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        slab[mmaFragmentRow(lane, e) * C + g * 8 + mmaFragmentColumn(lane, e)] = partial[g][e];
            }
            __syncthreads();
#pragma unroll
            for (int q = 0; q < W; ++q)
            {
                if (round * W + q >= kPartitions) break;
                const float *slab = stage + q * kRows * C;
#pragma unroll
                for (int i = 0; i < 4; ++i) total[i] = __fadd_rn(total[i], slab[groupThread * 4 + i]);
            }
            __syncthreads(); // every fold read retires before the next round's slab writes
        }
    }


    /// Bytes of the CTA ring a streamed direct tile may use (the partition-parallel stage it replaces).
    inline constexpr int kStreamRingBytes = 2 * kDirectStageFloats<4> * static_cast<int>(sizeof(float));

    /** @brief 16- or 4-byte cp.async with zero fill when @p valid is false (the source is then never read). */
    template<int Bytes>
    __device__ __forceinline__ void streamCopy(void *smem, const void *gmem, bool valid)
    {
        const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(smem));
        if constexpr (Bytes == 16)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(address), "l"(gmem), "r"(valid ? 16 : 0));
        else
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(address), "l"(gmem), "r"(valid ? 4 : 0));
    }

    /**
     * @return Whether a direct tile's operands admit the 16-byte cp.async stream.
     * CTA-uniform (descriptor and pointer properties only): per-block planes
     * without a secondary plane, 16-byte aligned bases and 16-column multiples.
     */
    template<uint8_t CodebookId>
    __device__ __forceinline__ bool directStreamable(const ::llaminar2::DeviceNativeQuantisedMatrixDesc &d,
        const int8_t *input, int n, int k)
    {
        const auto meta = ::llaminar2::native_quantised_scale::metadataPlanes(d);
        return !meta.coded() && !meta.secondary && meta.primary &&
            reinterpret_cast<std::uintptr_t>(meta.primary) % 16u == 0u &&
            reinterpret_cast<std::uintptr_t>(d.payload) % 16u == 0u &&
            reinterpret_cast<std::uintptr_t>(input) % 16u == 0u && n % 16 == 0 && k % kQuantBlock == 0;
    }

    /**
     * @brief Streamed schedule of a 16-row direct-fragment (Q8/MXFP4) grouped IMMA tile.
     *
     * Same per-cell arithmetic as the original per-warp loop and the
     * partition-parallel schedule: for each ordered K partition p, partial_p
     * is the ascending-block fadd_rn chain from +0 of singleScaleBlock(dot,
     * weightScale, activationScale) over live cells, and the cell total folds
     * partial_0..partial_{P-1} in order from +0. Warp w owns n8 columns
     * (w % (8/NP)) * 8 of projection w / (8/NP) across all partitions.
     * Only the transport changes: the CTA streams each K32 block's activation
     * rows, weight payloads, weight scale words and activation scales through a
     * cp.async ring (zero fill for absent rows/columns), so the global latency
     * the register path exposed once per block overlaps Stages-1 blocks ahead.
     * Every thread of the CTA must call it; it ends with a CTA join after which
     * the ring may be reused.
     * @tparam NP Projections sharing the tile (2 Gate/Up, 1 Down); COLS columns each.
     * @param rowOf Local row -> global activation row, or -1 when the row is not live.
     * @param total Out: this lane's four m16n8 fragment cells.
     * @param pr Out: projection owned by this warp. @param local Out: first local column of its n8 group.
     */
    template<uint8_t CodebookId, int NP, class RowOf>
    __device__ __forceinline__ void streamDirectTile(float (&total)[4], int &pr, int &local, unsigned char *ring,
        const int8_t *input, const float *scales, int k, int kPartitions, RowOf rowOf,
        const uint8_t *payload0, const uint8_t *payload1, const uint8_t *scales0, const uint8_t *scales1, int n, int colBase)
    {
        using Traits = llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        constexpr int COLS = 64 / NP;
        constexpr int PB = Traits::payload_bytes, EB = ::llaminar2::nativeQuantisedScalePlaneBytes(CodebookId);
        static_assert(PB % 16 == 0 && (NP == 1 || NP == 2) && (EB == 1 || EB == 2));
        constexpr int A_BYTES = 16 * kQuantBlock, B_BYTES = COLS * PB, S_BYTES = COLS * EB;
        constexpr int OFF_B = A_BYTES, OFF_S = OFF_B + NP * B_BYTES, OFF_AS = OFF_S + NP * S_BYTES;
        constexpr int STAGE = (OFF_AS + 16 * 4 + 15) / 16 * 16;
        constexpr int STAGES = kStreamRingBytes / STAGE < 8 ? kStreamRingBytes / STAGE : 8;
        static_assert(STAGES >= 3 && S_BYTES % 16 == 0);
        constexpr int A_TASKS = 32, B_TASKS = NP * B_BYTES / 16, S_TASKS = NP * S_BYTES / 16, AS_TASKS = 16;
        constexpr int TASKS = A_TASKS + B_TASKS + S_TASKS + AS_TASKS;
        static_assert(TASKS <= 256); // resident grouped IMMA CTAs are 256 threads
        const int blocksPerRow = k / kQuantBlock;
        const int blocksPerPartition = (blocksPerRow + kPartitions - 1) / kPartitions;
        const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
        // Each copying thread owns one fixed task for the whole tile.
        int taskRow = -1;
        if (tid < A_TASKS) taskRow = rowOf(tid >> 1);
        else if (tid >= A_TASKS + B_TASKS + S_TASKS && tid < TASKS) taskRow = rowOf(tid - A_TASKS - B_TASKS - S_TASKS);
        const auto issue = [&](int block) {
            unsigned char *stage = ring + (block % STAGES) * STAGE;
            if (tid < A_TASKS)
            {
                const int half = tid & 1;
                streamCopy<16>(stage + (tid >> 1) * kQuantBlock + half * 16,
                    taskRow >= 0 ? input + static_cast<size_t>(taskRow) * k + block * kQuantBlock + half * 16 : input,
                    taskRow >= 0);
            }
            else if (tid < A_TASKS + B_TASKS)
            {
                const int u = tid - A_TASKS, q = u / (B_BYTES / 16), v = u % (B_BYTES / 16);
                const int column = v / (PB / 16), chunk = v % (PB / 16), c = colBase + column;
                // Scalar selection: a runtime-indexed pointer array would need a stack frame.
                const uint8_t *base = q == 0 ? payload0 : payload1;
                streamCopy<16>(stage + OFF_B + q * B_BYTES + column * PB + chunk * 16,
                    c < n ? base + (static_cast<size_t>(block) * n + c) * PB + chunk * 16 : base, c < n);
            }
            else if (tid < A_TASKS + B_TASKS + S_TASKS)
            {
                const int u = tid - A_TASKS - B_TASKS, q = u / (S_BYTES / 16), chunk = u % (S_BYTES / 16);
                const int c = colBase + chunk * (16 / EB);
                const uint8_t *base = q == 0 ? scales0 : scales1;
                streamCopy<16>(stage + OFF_S + q * S_BYTES + chunk * 16,
                    c < n ? base + (static_cast<size_t>(block) * n + c) * EB : base, c < n);
            }
            else if (tid < TASKS)
            {
                streamCopy<4>(stage + OFF_AS + (tid - A_TASKS - B_TASKS - S_TASKS) * 4,
                    taskRow >= 0 ? scales + static_cast<size_t>(taskRow) * blocksPerRow + block : scales, taskRow >= 0);
            }
        };
        constexpr int WARPS_PER_PROJ = 8 / NP;
        pr = warp / WARPS_PER_PROJ;
        local = (warp % WARPS_PER_PROJ) * 8;
        const int r = lane >> 2, sub = lane & 3;
        const bool live[2] = {rowOf(r) >= 0, rowOf(r + 8) >= 0};
        __syncthreads(); // the previous owner's readers of the ring retire before the first issue
#pragma unroll
        for (int i = 0; i + 1 < STAGES; ++i)
        {
            if (i < blocksPerRow) issue(i);
            asm volatile("cp.async.commit_group;");
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) total[e] = 0.0f;
        int block = 0;
        for (int partition = 0; partition < kPartitions; ++partition)
        {
            float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int end = min(blocksPerRow, (partition + 1) * blocksPerPartition);
            for (; block < end; ++block)
            {
                asm volatile("cp.async.wait_group %0;" :: "n"(STAGES - 2));
                __syncthreads(); // stage `block` landed for every thread; slot (block-1)%STAGES readers retired
                if (block + STAGES - 1 < blocksPerRow) issue(block + STAGES - 1);
                asm volatile("cp.async.commit_group;");
                const unsigned char *stage = ring + (block % STAGES) * STAGE;
                const auto word = [&](int row, int half) {
                    return *reinterpret_cast<const uint32_t *>(stage + row * kQuantBlock + sub * 4 + half * 16);
                };
                const uint32_t a[4] = {word(r, 0), word(r + 8, 0), word(r, 1), word(r + 8, 1)};
                uint32_t b[2];
                const auto *words = reinterpret_cast<const uint32_t *>(stage + OFF_B + pr * B_BYTES + (local + r) * PB);
                if constexpr (Traits::is_nibble_lut)
                    llaminar2::cuda_native_quantised::nibble_lut_decode_word<CodebookId>(words[sub], b[0], b[1]);
                else
                {
                    b[0] = words[sub];
                    b[1] = words[sub + 4];
                }
                int32_t dot[4] = {0, 0, 0, 0};
                mmaM16N8K32(dot, a, b);
                const auto *rowScales = reinterpret_cast<const float *>(stage + OFF_AS);
#pragma unroll
                for (int e = 0; e < 4; ++e)
                {
                    const int h = e >> 1, cl = local + sub * 2 + (e & 1);
                    if (!live[h] || colBase + cl >= n) continue;
                    std::uint16_t staged;
                    if constexpr (EB == 1)
                        staged = ::llaminar2::mxfp4::powerOfTwoBF16Word(stage[OFF_S + pr * S_BYTES + cl]);
                    else
                        staged = reinterpret_cast<const std::uint16_t *>(stage + OFF_S + pr * S_BYTES)[cl];
                    const float weightScale =
                        llaminar2::cuda_native_quantised::native_quantised_single_scale_rn<CodebookId>(staged, std::uint16_t{0});
                    partial[e] = __fadd_rn(partial[e], llaminar2::device_native_quantised_contract::singleScaleBlock(
                        dot[e], weightScale, rowScales[h * 8 + r]));
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) total[e] = __fadd_rn(total[e], partial[e]);
        }
        asm volatile("cp.async.wait_group 0;");
        __syncthreads(); // every ring read and copy retired; the caller may reuse the ring
    }

    template <uint8_t CodebookId, class MetadataForm = void>
    __device__ __forceinline__ float contributionFromMma(
        const int8_t *activation_values,
        int32_t dot_lo,
        int32_t dot_hi,
        const uint8_t *payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes meta,
        ::llaminar2::native_quantised_scale::BlockAddress address,
        float activation_scale,
        uint8_t physical_codebook = CodebookId)
    {
        using Traits =
            llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        // Per-block words for either metadata representation (one authority).
        const auto words = [&]
        {
            if constexpr (std::is_void_v<MetadataForm>)
                return ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(meta, address);
            else
                return ::llaminar2::native_quantised_scale::loadBlockMetadataAs<CodebookId, MetadataForm::value>(
                    meta, address);
        }();
        if constexpr (Traits::is_iq4_lut)
        {
            const float scale = physical_codebook == llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook
                ? llaminar2::cuda_native_quantised::native_quantised_single_scale_rn<llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook>(words.primary, words.secondary)
                : llaminar2::cuda_native_quantised::fp16_bits_to_float(words.primary);
            return llaminar2::device_native_quantised_contract::singleScaleBlock(
                dot_lo, scale, activation_scale);
        }
        if constexpr (kDirectGroupedFragments<CodebookId>)
        {
            // Symmetric Q8/MXFP4 contributions do not consume activation sums.
            const float scale = llaminar2::cuda_native_quantised::native_quantised_single_scale_rn<CodebookId>(
                words.primary, words.secondary);
            return llaminar2::device_native_quantised_contract::singleScaleBlock(dot_lo, scale, activation_scale);
        }
        const uint16_t secondary_bits = words.secondary;
        const uint32_t emin_bits = words.emin;
        const uint16_t iq1m_qh = Traits::is_iq1_m
            ? static_cast<uint16_t>(payload[4]) |
                  (static_cast<uint16_t>(payload[5]) << 8)
            : uint16_t{0};
        int subgroup_sum0 = 0;
        int subgroup_sum1 = 0;
        int subgroup_sum2 = 0;
        int subgroup_sum3 = 0;
        int activation_sum_lo = 0;
        int activation_sum_hi = 0;
        if constexpr (Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m)
        {
            const int4 *aw4 = reinterpret_cast<const int4 *>(activation_values);
            const int4 lo = aw4[0];
            const int4 hi = aw4[1];
            subgroup_sum0 = __dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0));
            subgroup_sum1 = __dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0));
            subgroup_sum2 = __dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0));
            subgroup_sum3 = __dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0));
            activation_sum_lo = subgroup_sum0 + subgroup_sum1;
            activation_sum_hi = subgroup_sum2 + subgroup_sum3;
        }

        return llaminar2::cuda_native_quantised::
            native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                dot_lo,
                dot_hi,
                activation_scale,
                words.primary,
                secondary_bits,
                emin_bits,
                activation_sum_lo + activation_sum_hi,
                activation_sum_lo,
                activation_sum_hi,
                iq1m_qh,
                subgroup_sum0,
                subgroup_sum1,
                subgroup_sum2,
                subgroup_sum3);
    }

    /**
     * @brief Publish a dual-scale MMA dot from staged raw metadata words.
     *
     * IQ2_S stages its original half base and raw scale-nibble byte; Q6_K
     * stages its half base and signed coefficient pair. Both reconstruct their
     * independent sixteen-value scales in the shared contribution resolver.
     * Other ordinary dual-scale formats stage two derived half words. The
     * paired gate/up kernel reuses those exact metadata words across sixteen
     * rows, and this helper enters the same
     * canonical contribution function as the generic path; shared-memory
     * placement changes where metadata is loaded, never its arithmetic.
     *
     * @tparam CodebookId NativeQuantised ordinary dual-scale codebook identifier.
     * @param dot_lo Exact low-half integer dot product from IMMA.
     * @param dot_hi Exact high-half integer dot product from IMMA.
     * @param activation_scale Exact FP32 activation scale for this row/block.
     * @param packed_scales Primary metadata in bits 0--15 and secondary
     *        metadata in bits16--31; original source factors are never half-converted.
     * @return Canonically rounded FP32 contribution for this quant block.
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ float contributionFromStagedDualScaleMma(
        int32_t dot_lo,
        int32_t dot_hi,
        float activation_scale,
        uint32_t packed_scales)
    {
        using Traits =
            llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        static_assert(Traits::is_dual_scale);
        static_assert(!Traits::is_dual_scale_asym);
        static_assert(!Traits::is_iq1_m);
        return llaminar2::cuda_native_quantised::
            native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                dot_lo,
                dot_hi,
                activation_scale,
                static_cast<uint16_t>(packed_scales),
                static_cast<uint16_t>(packed_scales >> 16),
                /*emin_bits=*/0,
                /*activation_sum=*/0,
                /*activation_sum_lo=*/0,
                /*activation_sum_hi=*/0,
                /*iq1m_qh=*/0,
                /*subgroup_sum0=*/0,
                /*subgroup_sum1=*/0,
                /*subgroup_sum2=*/0,
                /*subgroup_sum3=*/0);
    }

    /**
     * @brief Publish a symmetric MMA dot from staged original metadata words.
     *
     * One32-bit shared slot holds the raw primary word and, for tuple24, the
     * raw source coefficient. IQ4_NL retains only its original half scale.
     * Metadata loaded once per column is shared by all sixteen row owners. The call still
     * enters the canonical NativeQuantised FP32 publication contract and therefore
     * preserves every serial-row rounding boundary.
     *
     * @tparam CodebookId NativeQuantised symmetric codebook identifier.
     * @param dot Exact integer dot product from IMMA.
     * @param activation_scale Exact FP32 activation scale for this row/block.
     * @param scale_bits Primary word in low16, raw coefficient in high16 for24.
     * @param physical_codebook Actual descriptor identity;4 never reads a coefficient.
     * @return Canonically rounded FP32 contribution for this quant block.
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ float contributionFromStagedSymmetricMma(
        int32_t dot,
        float activation_scale,
        uint32_t scale_bits, uint8_t physical_codebook)
    {
        using Traits =
            llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        static_assert(!Traits::is_asymmetric);
        static_assert(!Traits::is_dual_scale);
        static_assert(!Traits::is_iq1_m);
        if constexpr (Traits::is_iq4_lut)
        {
            const float scale = physical_codebook == llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook
                ? llaminar2::cuda_native_quantised::native_quantised_single_scale_rn<llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook>(
                      static_cast<uint16_t>(scale_bits), static_cast<uint16_t>(scale_bits >> 16))
                : llaminar2::cuda_native_quantised::fp16_bits_to_float(static_cast<uint16_t>(scale_bits));
            return llaminar2::device_native_quantised_contract::singleScaleBlock(dot, scale, activation_scale);
        }
        return llaminar2::cuda_native_quantised::
            native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                dot,
                /*dot_hi=*/0,
                activation_scale,
                static_cast<uint16_t>(scale_bits),
                /*secondary_bits=*/static_cast<uint16_t>(scale_bits >> 16),
                /*emin_bits=*/0,
                /*activation_sum=*/0,
                /*activation_sum_lo=*/0,
                /*activation_sum_hi=*/0,
                /*iq1m_qh=*/0,
                /*subgroup_sum0=*/0,
                /*subgroup_sum1=*/0,
                /*subgroup_sum2=*/0,
                /*subgroup_sum3=*/0);
    }

    /**
     * @brief Decode paired IQ2_{S,XS,XXS} gate/up fragments with independent loads in flight.
     *
     * Gate and up payloads use unrelated immutable weight arrays, so issuing both
     * read-only grid lookups before applying sign masks gives the SM two independent
     * table requests to overlap across all 32 lanes (4 lanes/col x 8 cols).
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void decodePairedIQ2WeightFragments(
        const uint8_t *__restrict__ gate_payload_base,
        const uint8_t *__restrict__ up_payload_base,
        int8_t *__restrict__ shared_gate_weights,
        int8_t *__restrict__ shared_up_weights,
        int block,
        int N,
        int column_base,
        int lane)
    {
        static_assert(CodebookId == 13 || CodebookId == 14 || CodebookId == 15);
        constexpr int kPayloadBytes =
            llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::payload_bytes;
        constexpr int kSignBase = (CodebookId == 15) ? 4 : 5;
        const int local_column = lane >> 2;
        const int lookup = lane & 3;
        const int column = column_base + local_column;
        uint64_t signed_gate_grid = 0;
        uint64_t signed_up_grid = 0;
        if (column < N)
        {
            const size_t linear =
                static_cast<size_t>(block) * N + column;
            const uint8_t *gate_payload =
                gate_payload_base + linear * kPayloadBytes;
            const uint8_t *up_payload =
                up_payload_base + linear * kPayloadBytes;
            int gate_index = static_cast<int>(gate_payload[lookup]);
            int up_index = static_cast<int>(up_payload[lookup]);
            if constexpr (CodebookId == 13)
            {
                gate_index |= static_cast<int>((gate_payload[4] >> (2 * lookup)) & 0x3u) << 8;
                up_index |= static_cast<int>((up_payload[4] >> (2 * lookup)) & 0x3u) << 8;
            }
            else if constexpr (CodebookId == 14)
            {
                gate_index |= static_cast<int>((gate_payload[4] >> lookup) & 0x1u) << 8;
                up_index |= static_cast<int>((up_payload[4] >> lookup) & 0x1u) << 8;
            }

            const uint64_t gate_grid =
                llaminar2::cuda_native_quantised::iq2_grid_lookup<CodebookId>(gate_index);
            const uint64_t up_grid =
                llaminar2::cuda_native_quantised::iq2_grid_lookup<CodebookId>(up_index);
            uint8_t gate_signs = gate_payload[kSignBase + lookup];
            uint8_t up_signs = up_payload[kSignBase + lookup];
            if constexpr (CodebookId == 14 || CodebookId == 15)
            {
                gate_signs = static_cast<uint8_t>((gate_signs & 0x7Fu) | ((__popc(gate_signs & 0x7Fu) & 1u) << 7));
                up_signs = static_cast<uint8_t>((up_signs & 0x7Fu) | ((__popc(up_signs & 0x7Fu) & 1u) << 7));
            }

            const uint32_t gate_low =
                llaminar2::cuda_native_quantised::iq_apply_signs_4(
                    static_cast<uint32_t>(gate_grid),
                    gate_signs & 0x0Fu);
            const uint32_t gate_high =
                llaminar2::cuda_native_quantised::iq_apply_signs_4(
                    static_cast<uint32_t>(gate_grid >> 32),
                    gate_signs >> 4);
            const uint32_t up_low =
                llaminar2::cuda_native_quantised::iq_apply_signs_4(
                    static_cast<uint32_t>(up_grid),
                    up_signs & 0x0Fu);
            const uint32_t up_high =
                llaminar2::cuda_native_quantised::iq_apply_signs_4(
                    static_cast<uint32_t>(up_grid >> 32),
                    up_signs >> 4);
            signed_gate_grid =
                static_cast<uint64_t>(gate_low) |
                (static_cast<uint64_t>(gate_high) << 32);
            signed_up_grid =
                static_cast<uint64_t>(up_low) |
                (static_cast<uint64_t>(up_high) << 32);
        }

        const size_t fragment_offset =
            static_cast<size_t>(local_column) * kQuantBlock +
            lookup * sizeof(uint64_t);
        *reinterpret_cast<uint64_t *>(
            shared_gate_weights + fragment_offset) = signed_gate_grid;
        *reinterpret_cast<uint64_t *>(
            shared_up_weights + fragment_offset) = signed_up_grid;
    }

    /**
     * @brief Decode one warp's 32x8 signed-INT8 B fragment into shared memory cooperatively
     *        across all 32 lanes (4 lanes/column x 8 columns) for all 19 NativeQuantised codebooks.
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void decodeMmaWeightFragment(
        const llaminar2::DeviceNativeQuantisedMatrixDesc &descriptor,
        int8_t *__restrict__ shared_warp_weights,
        int block,
        int N,
        int column_base,
        int lane)
    {
        namespace cnq = llaminar2::cuda_native_quantised;
        constexpr int kPayloadBytes = cnq::CodebookTraits<CodebookId>::payload_bytes;
        const int local_column = lane >> 2;
        const int group = lane & 3;
        const int column = column_base + local_column;
        const bool valid_col = column < N;
        const uint8_t *payload = valid_col
            ? (descriptor.payload + (static_cast<size_t>(block) * N + column) * kPayloadBytes)
            : nullptr;

        if constexpr (CodebookId == 19)
        {
            const uint64_t word = valid_col
                ? reinterpret_cast<const uint64_t *>(payload)[group]
                : uint64_t{0};
            *reinterpret_cast<uint64_t *>(
                shared_warp_weights + local_column * kQuantBlock + group * sizeof(uint64_t)) = word;
        }
        else if constexpr (CodebookId == 0 || CodebookId == 5 || cnq::CodebookTraits<CodebookId>::is_nibble_lut)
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
                    cnq::nibble_lut_decode_word<CodebookId>(raw, low, high);
                }
            }
            uint32_t *column_groups = reinterpret_cast<uint32_t *>(
                shared_warp_weights + local_column * kQuantBlock);
            column_groups[group] = low;
            column_groups[group + 4] = high;
        }
        else if constexpr (CodebookId == 6 || CodebookId == 7)
        {
            uint32_t low = 0u, high = 0u;
            if (valid_col)
            {
                const auto *p32 = reinterpret_cast<const uint32_t *>(payload);
                const uint32_t raw = p32[group];
                const uint32_t qh = p32[4];
                const uint32_t hb_lo = llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (group * 4)) & 0xFu);
                const uint32_t hb_hi = llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (group * 4 + 16)) & 0xFu);
                low = (raw & 0x0F0F0F0Fu) | hb_lo;
                high = ((raw >> 4) & 0x0F0F0F0Fu) | hb_hi;
                if constexpr (CodebookId == 6)
                {
                    low = cnq::centered_sub_16(low);
                    high = cnq::centered_sub_16(high);
                }
            }
            uint32_t *column_groups = reinterpret_cast<uint32_t *>(
                shared_warp_weights + local_column * kQuantBlock);
            column_groups[group] = low;
            column_groups[group + 4] = high;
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
            uint32_t *column_groups = reinterpret_cast<uint32_t *>(
                shared_warp_weights + local_column * kQuantBlock);
            column_groups[group] = low;
            column_groups[group + 4] = high;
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
                low = cnq::centered_sub_4(((raw_lo >> (group * 2)) & 0x03030303u) |
                    cnq::q3k_highbit_pack((hbits >> (group * 4)) & 0xFu));
                high = cnq::centered_sub_4(((raw_hi >> (group * 2)) & 0x03030303u) |
                    cnq::q3k_highbit_pack((hbits >> (16 + group * 4)) & 0xFu));
            }
            uint32_t *column_groups = reinterpret_cast<uint32_t *>(
                shared_warp_weights + local_column * kQuantBlock);
            column_groups[group] = low;
            column_groups[group + 4] = high;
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
            uint32_t *column_groups = reinterpret_cast<uint32_t *>(
                shared_warp_weights + local_column * kQuantBlock);
            column_groups[group] = low;
            column_groups[group + 4] = high;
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
                const uint32_t grid0 = cnq::iq3_grid_lookup<CodebookId>(idx0);
                const uint32_t grid1 = cnq::iq3_grid_lookup<CodebookId>(idx1);
                uint8_t signs = payload[kSignBase + group];
                if constexpr (CodebookId == 12)
                    signs = static_cast<uint8_t>((signs & 0x7Fu) | ((__popc(signs & 0x7Fu) & 1u) << 7));
                const uint32_t w0 = cnq::iq_apply_signs_4(grid0, signs & 0x0Fu);
                const uint32_t w1 = cnq::iq_apply_signs_4(grid1, signs >> 4);
                packed = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
            }
            *reinterpret_cast<uint64_t *>(
                shared_warp_weights + local_column * kQuantBlock + group * sizeof(uint64_t)) = packed;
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
                const uint64_t grid = cnq::iq2_grid_lookup<CodebookId>(index);
                uint8_t signs = payload[kSignBase + group];
                if constexpr (CodebookId == 14 || CodebookId == 15)
                    signs = static_cast<uint8_t>((signs & 0x7Fu) | ((__popc(signs & 0x7Fu) & 1u) << 7));
                const uint32_t low = cnq::iq_apply_signs_4(static_cast<uint32_t>(grid), signs & 0x0Fu);
                const uint32_t high = cnq::iq_apply_signs_4(static_cast<uint32_t>(grid >> 32), signs >> 4);
                signed_grid = static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32);
            }
            *reinterpret_cast<uint64_t *>(
                shared_warp_weights + local_column * kQuantBlock + group * sizeof(uint64_t)) = signed_grid;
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
                grid8 = cnq::iq1_grid_lookup(idx);
            }
            *reinterpret_cast<uint64_t *>(
                shared_warp_weights + local_column * kQuantBlock + group * sizeof(uint64_t)) = grid8;
        }
        else if constexpr (CodebookId == llaminar2::kNativeQuantisedQ2_0Codebook)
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
            *reinterpret_cast<uint64_t *>(
                shared_warp_weights + local_column * kQuantBlock + group * sizeof(uint64_t)) = packed;
        }
        else if (lane < kColumnsPerWarp)
        {
            int32_t packed_groups[8] = {};
            const int col_s = column_base + lane;
            if (col_s < N)
            {
                const size_t linear = static_cast<size_t>(block) * N + col_s;
                cnq::decode_groups_vec<CodebookId>(descriptor.payload + linear * kPayloadBytes, packed_groups);
            }
            *reinterpret_cast<int4 *>(shared_warp_weights + lane * kQuantBlock) =
                make_int4(packed_groups[0], packed_groups[1], packed_groups[2], packed_groups[3]);
            *reinterpret_cast<int4 *>(shared_warp_weights + lane * kQuantBlock + sizeof(int4)) =
                make_int4(packed_groups[4], packed_groups[5], packed_groups[6], packed_groups[7]);
        }
    }

    /**
     * @brief Build a compact directory of populated 16-row expert tiles.
     *
     * One 1024-thread CTA performs a deterministic inclusive scan over expert
     * tile counts. The captured projection grid uses the conservative directory
     * capacity and exits on the explicit sentinel tail, so replay never needs a
     * host-visible live tile count.
     */
    template <int TileRows = llaminar2::cuda::moe::kGroupedImmaTileRows>
    __global__ __launch_bounds__(
        llaminar2::cuda::moe::kGroupedImmaMaximumExperts,
        1) void buildGroupedImmaDirectoryKernel(
        const int *__restrict__ group_counts,
        uint32_t *__restrict__ directory,
        int num_experts,
        int total_slots,
        int directory_entries)
    {
        constexpr int kMaximumExperts =
            llaminar2::cuda::moe::kGroupedImmaMaximumExperts;
        constexpr int kRows = TileRows;
        const int tid = static_cast<int>(threadIdx.x);
        if (num_experts <= 0 || num_experts > kMaximumExperts ||
            total_slots <= 0 || directory_entries <= 0)
        {
            if (tid == 0)
                failFastInvalidGroupedImmaState();
            return;
        }

        for (int entry = tid; entry < directory_entries;
             entry += static_cast<int>(blockDim.x))
        {
            directory[entry] = kUnusedDirectoryEntry;
        }

        __shared__ int inclusive_tile_counts[kMaximumExperts];
        const int count = tid < num_experts ? group_counts[tid] : 0;
        if (count < 0 || count > total_slots)
        {
            failFastInvalidGroupedImmaState();
            return;
        }
        inclusive_tile_counts[tid] =
            (count + kRows - 1) / kRows;
        __syncthreads();

        for (int stride = 1; stride < static_cast<int>(blockDim.x); stride <<= 1)
        {
            const int addend = tid >= stride
                                   ? inclusive_tile_counts[tid - stride]
                                   : 0;
            __syncthreads();
            inclusive_tile_counts[tid] += addend;
            __syncthreads();
        }

        const int total_tiles = inclusive_tile_counts[blockDim.x - 1];
        if (total_tiles > directory_entries)
        {
            if (tid == 0)
                failFastInvalidGroupedImmaState();
            return;
        }

        if (tid < num_experts && count > 0)
        {
            const int first_tile = tid == 0
                                       ? 0
                                       : inclusive_tile_counts[tid - 1];
            const int expert_tiles =
                (count + kRows - 1) / kRows;
            for (int tile = 0; tile < expert_tiles; ++tile)
            {
                const uint32_t first_row =
                    static_cast<uint32_t>(tile * kRows);
                directory[first_tile + tile] =
                    (first_row << kExpertBits) |
                    static_cast<uint32_t>(tid);
            }
        }
    }

    /**
     * @brief Project compact expert row tiles with exact INT8 tensor-core MMA.
     *
     * Four independent warps share each CTA's 16 activation rows and own 32
     * consecutive output columns. A weight block is decoded once per output
     * column and reused across all valid rows. K work is processed partition by
     * partition in one CTA; no global partial buffer or cross-CTA reduction is
     * required, and the final FP32 tree is exactly the public serial-M1 tree.
     * The narrow IQ4/IQ2S kernels target ten resident CTAs per SM; this
     * compiler scheduling bound limits live registers without changing storage
     * or the integer/FP contribution order.
     */
    template <uint8_t CodebookId, int ColumnsPerBlock,
              int TileRows = llaminar2::cuda::moe::kGroupedImmaTileRows>
    __global__ __launch_bounds__(
        GroupedImmaGeometry<ColumnsPerBlock>::projection_threads,
        (TileRows == llaminar2::cuda::moe::kGroupedImmaTileRows &&
         ColumnsPerBlock == 32 &&
         (llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::is_iq4_lut ||
          CodebookId == 13)) ? 10 :
        (TileRows == llaminar2::cuda::moe::kGroupedImmaTileRows
             ? GroupedImmaGeometry<ColumnsPerBlock>::
                   projection_minimum_blocks_per_sm
             : 1))
    void groupedImmaProjectionKernel(
        const int8_t *__restrict__ A_int8,
        const float *__restrict__ scales_A,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *__restrict__ descriptors,
        const int *__restrict__ group_counts,
        const int *__restrict__ group_offsets,
        const uint32_t *__restrict__ directory,
        const float *__restrict__ route_weights,
        float *__restrict__ output,
        int directory_entries,
        int num_experts,
        int total_slots,
        int N,
        int K,
        int k_partitions)
    {
        using Geometry = GroupedImmaGeometry<ColumnsPerBlock>;
        constexpr int kRows = TileRows;
        const int directory_index = directoryIndexFromGrid();
        if (directory_index >= directory_entries)
            return;

        const uint32_t packed_tile = directory[directory_index];
        if (packed_tile == kUnusedDirectoryEntry)
            return;

        const int expert = static_cast<int>(packed_tile & kExpertMask);
        const int local_first_row =
            static_cast<int>(packed_tile >> kExpertBits);
        if (expert < 0 || expert >= num_experts)
        {
            failFastInvalidGroupedImmaState();
            return;
        }

        const int count = group_counts[expert];
        const int group_offset = group_offsets[expert];
        if (count <= 0 || local_first_row < 0 || local_first_row >= count ||
            group_offset < 0 || group_offset + count > total_slots)
        {
            failFastInvalidGroupedImmaState();
            return;
        }

#define LLAMINAR_IMMA_COLUMN_TILE static_cast<int>(blockIdx.x)
#define LLAMINAR_IMMA_DOWN_SUMS __shared__ float streamed_sums[kStreamContributions ? 8 * kStreamThreads * kRowGroups : 1]
#define LLAMINAR_IMMA_DOWN_DOTS __shared__ int32_t streamed_dots[kStreamContributions ? kStreamDotPlanes * kStreamThreads * kRowGroups : 1]
#define LLAMINAR_IMMA_DOWN_STORAGE __shared__ __align__(16) uint32_t shared_storage[kOperandBytes / sizeof(uint32_t) + kStagedMetadataWords]
#include "CUDAMoEGroupedDownTileBody.inc"
#undef LLAMINAR_IMMA_DOWN_STORAGE
#undef LLAMINAR_IMMA_DOWN_DOTS
#undef LLAMINAR_IMMA_DOWN_SUMS
#undef LLAMINAR_IMMA_COLUMN_TILE
    }

    /**
     * @brief Fuse grouped gate/up IMMA and exact SwiGLU requantization.
     *
     * One CTA owns the same `(expert, 16 rows, 32 columns)` tile for both
     * projections. Warps 0--3 execute gate while warps 4--7 execute up, so the
     * two projections retain the proven four-warp MMA geometry and register
     * footprint. The CTA loads each activation fragment once for all eight
     * warps. After the canonical K-partition folds complete, the operand arena
     * is reused for FP32 gate/up fragments and each warp quantizes two rows with
     * the exact standalone SwiGLU reduction order.
     *
     * This is the sole production gate/up path for grouped IMMA. It removes the
     * second activation traversal, both FP32 global intermediates, and the
     * standalone SwiGLU launch. No arithmetic operation is fused across a
     * serial-decode rounding boundary: gate and up retain independent integer
     * MMA and FP32 partition trees before the canonical nonlinear epilogue.
     */
    template <uint8_t CodebookId, int ColumnsPerBlock>
    __global__ __launch_bounds__(
        ParallelGateUpGeometry<ColumnsPerBlock>::gate_up_threads,
        ParallelGateUpGeometry<ColumnsPerBlock>::gate_up_minimum_blocks_per_sm)
    void groupedImmaGateUpSwiGluKernel(
        const int8_t *__restrict__ A_int8,
        const float *__restrict__ scales_A,
        llaminar2::MoEGroupedSourceRows source_rows,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *__restrict__ gate_descriptors,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *__restrict__ up_descriptors,
        const int *__restrict__ group_counts,
        const int *__restrict__ group_offsets,
        const uint32_t *__restrict__ directory,
        int8_t *__restrict__ swiglu_int8,
        float *__restrict__ swiglu_scales,
        int directory_entries,
        int num_experts,
        int total_slots,
        int N,
        int K,
        int k_partitions,
        float swiglu_limit)
    {
        using Geometry = ParallelGateUpGeometry<ColumnsPerBlock>;
        const int directory_index = directoryIndexFromGrid();
        if (directory_index >= directory_entries)
            return;

        const uint32_t packed_tile = directory[directory_index];
        if (packed_tile == kUnusedDirectoryEntry)
            return;

        const int expert = static_cast<int>(packed_tile & kExpertMask);
        const int local_first_row =
            static_cast<int>(packed_tile >> kExpertBits);
        if (expert < 0 || expert >= num_experts)
        {
            failFastInvalidGroupedImmaState();
            return;
        }

        const int count = group_counts[expert];
        const int group_offset = group_offsets[expert];
        if (count <= 0 || local_first_row < 0 || local_first_row >= count ||
            group_offset < 0 || group_offset + count > total_slots)
        {
            failFastInvalidGroupedImmaState();
            return;
        }

#define LLAMINAR_IMMA_COLUMN_TILE static_cast<int>(blockIdx.x)
#define LLAMINAR_IMMA_ORIGINAL_ROWS __shared__ volatile int original_rows[kRows]
#define LLAMINAR_IMMA_PARALLEL_STORAGE __shared__ __align__(16) uint32_t shared_storage[Geometry::gate_up_shared_bytes / sizeof(uint32_t)]
#include "CUDAMoEGroupedParallelGateUpTileBody.inc"
#undef LLAMINAR_IMMA_PARALLEL_STORAGE
#undef LLAMINAR_IMMA_ORIGINAL_ROWS
#undef LLAMINAR_IMMA_COLUMN_TILE
    }

    /**
     * @brief Execute the proven sixteen-row paired gate/up schedule.
     *
     * A warp owns eight output columns for both projections. It decodes the two
     * B fragments into disjoint shared ranges, loads the common A fragment once,
     * and evaluates the fixed partition tree without an intervening
     * publication. The clamped epilogue stages both projections in shared memory
     * so its activation work does not extend the MMA register lifetimes.
     */
    template <uint8_t CodebookId, int ColumnsPerBlock, bool Clamp>
    __global__ __launch_bounds__(
        PairedGateUpGeometry<ColumnsPerBlock>::gate_up_threads,
        PairedGateUpGeometry<ColumnsPerBlock>::
            gate_up_minimum_blocks_per_sm)
    void groupedImmaPairedGateUpSwiGluKernel(
        const int8_t *__restrict__ A_int8,
        const float *__restrict__ scales_A,
        llaminar2::MoEGroupedSourceRows source_rows,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *__restrict__ gate_descriptors,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *__restrict__ up_descriptors,
        const int *__restrict__ group_counts,
        const int *__restrict__ group_offsets,
        const uint32_t *__restrict__ directory,
        int8_t *__restrict__ swiglu_int8,
        float *__restrict__ swiglu_scales,
        int directory_entries,
        int num_experts,
        int total_slots,
        int N,
        int K,
        int k_partitions,
        float swiglu_limit)
    {
        using Geometry = PairedGateUpGeometry<ColumnsPerBlock>;
        const int directory_index = directoryIndexFromGrid();
        if (directory_index >= directory_entries)
            return;

        const uint32_t packed_tile = directory[directory_index];
        if (packed_tile == kUnusedDirectoryEntry)
            return;

        const int expert = static_cast<int>(packed_tile & kExpertMask);
        const int local_first_row =
            static_cast<int>(packed_tile >> kExpertBits);
        if (expert < 0 || expert >= num_experts)
        {
            failFastInvalidGroupedImmaState();
            return;
        }

        const int count = group_counts[expert];
        const int group_offset = group_offsets[expert];
        if (count <= 0 || local_first_row < 0 || local_first_row >= count ||
            group_offset < 0 || group_offset + count > total_slots)
        {
            failFastInvalidGroupedImmaState();
            return;
        }
        if (!llaminar2::cuda_native_quantised::native_quantised_descriptor_codebook_matches<CodebookId>(gate_descriptors[expert].codebook_id))
            return;

        const auto &gate_descriptor = gate_descriptors[expert];
        const auto &up_descriptor = up_descriptors[expert];
        if (!descriptorMatches<CodebookId>(gate_descriptor, N, K) ||
            !pairedDescriptorMatches<CodebookId>(up_descriptor, N, K) ||
            k_partitions <= 0)
        {
            failFastInvalidGroupedImmaState();
            return;
        }

        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int active_rows = min(kRows, count - local_first_row);
        const int grouped_row_base = group_offset + local_first_row;
        // One shared integer map replaces the expanded global activation bank.
        // Short lookup lifetimes preserve the existing spill-free warp budget.
        __shared__ volatile int original_rows[kRows];
        if (int(threadIdx.x) < active_rows)
            original_rows[threadIdx.x] = source_rows.sourceRow(grouped_row_base + threadIdx.x);
        __syncthreads();
        const int column_base =
            (static_cast<int>(blockIdx.x) * Geometry::gate_up_warps + warp) *
            kColumnsPerWarp;

        static_assert(
            (Geometry::gate_up_shared_bytes % sizeof(uint32_t)) == 0);
        constexpr int kScaleColumns =
            Geometry::gate_up_warps * kColumnsPerWarp;
        constexpr bool kStageIQ2SMetadata =
            CodebookId == 13 && ColumnsPerBlock == 32;
        constexpr int kStagedMetadataWords =
            kStageIQ2SMetadata ? 2 * kScaleColumns + kRows : 0;
        constexpr int kProjectionWords = kRows * ColumnsPerBlock;
        constexpr int kSharedWords = Clamp ? 2 * kProjectionWords
                                           : Geometry::gate_up_shared_bytes / sizeof(uint32_t);
        static_assert(kSharedWords * sizeof(uint32_t) >= Geometry::gate_up_operand_bytes);
        __shared__ __align__(16) uint32_t shared_storage[kSharedWords + kStagedMetadataWords];
        auto *shared_bytes = reinterpret_cast<int8_t *>(shared_storage);
        int8_t *shared_a = shared_bytes;
        constexpr int kWarpWeightBytes = kColumnsPerWarp * kQuantBlock;
        int8_t *shared_gate_b =
            shared_bytes + kRows * kQuantBlock + warp * kWarpWeightBytes;
        int8_t *shared_up_b =
            shared_bytes + kRows * kQuantBlock +
            Geometry::gate_up_warps * kWarpWeightBytes +
            warp * kWarpWeightBytes;

        uint32_t *shared_gate_scale_pairs =
            shared_storage +
            kSharedWords;
        uint32_t *shared_up_scale_pairs =
            shared_gate_scale_pairs + kScaleColumns;
        float *shared_activation_scales = reinterpret_cast<float *>(
            shared_up_scale_pairs + kScaleColumns);

        constexpr int kPayloadBytes =
            llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::
                payload_bytes;
        const uint8_t *gate_payload_base = gate_descriptor.payload;
        const uint8_t *up_payload_base = up_descriptor.payload;
        const auto gate_meta = ::llaminar2::native_quantised_scale::metadataPlanes(gate_descriptor);
        const auto up_meta = ::llaminar2::native_quantised_scale::metadataPlanes(up_descriptor);
        const int blocks_per_row = K / kQuantBlock;
        const int blocks_per_partition =
            (blocks_per_row + k_partitions - 1) / k_partitions;
        float gate_total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float up_total[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int partition = 0; partition < k_partitions; ++partition)
        {
            float gate_partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float up_partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int block_begin = partition * blocks_per_partition;
            const int block_end = min(
                blocks_per_row,
                block_begin + blocks_per_partition);

            for (int block = block_begin; block < block_end; ++block)
            {
                if (threadIdx.x < 32)
                {
                    const int local_row =
                        static_cast<int>(threadIdx.x) >> 1;
                    const int half = static_cast<int>(threadIdx.x) & 1;
                    int4 activation = make_int4(0, 0, 0, 0);
                    if (local_row < active_rows)
                    {
                        activation = *reinterpret_cast<const int4 *>(
                            A_int8 +
                            static_cast<size_t>(original_rows[local_row]) * K +
                            block * kQuantBlock + half * sizeof(int4));
                    }
                    *reinterpret_cast<int4 *>(
                        shared_a + local_row * kQuantBlock +
                        half * sizeof(int4)) = activation;
                }

                if constexpr (CodebookId == 13 || CodebookId == 14 || CodebookId == 15)
                {
                    decodePairedIQ2WeightFragments<CodebookId>(
                        gate_payload_base,
                        up_payload_base,
                        shared_gate_b,
                        shared_up_b,
                        block,
                        N,
                        column_base,
                        lane);
                }
                else
                {
                    decodeMmaWeightFragment<CodebookId>(
                        gate_descriptor,
                        shared_gate_b,
                        block,
                        N,
                        column_base,
                        lane);
                    decodeMmaWeightFragment<CodebookId>(
                        up_descriptor,
                        shared_up_b,
                        block,
                        N,
                        column_base,
                        lane);
                }

                if constexpr (kStageIQ2SMetadata)
                {
                    if (lane < kColumnsPerWarp)
                    {
                        const int column = column_base + lane;
                        uint32_t gate_scale_pair = 0;
                        uint32_t up_scale_pair = 0;
                        if (column < N)
                        {
                            // Branch once per matrix representation, then read
                            // gate and up metadata in one straight-line block so
                            // their global loads overlap (loadBlockMetadataAs());
                            // a branch per read serialized two load latencies
                            // before this barrier (PR #73 GB10 prefill regression).
                            namespace nqs = ::llaminar2::native_quantised_scale;
                            nqs::withMetadataRepresentation<CodebookId>(gate_meta, [&](auto gate_form) {
                                nqs::withMetadataRepresentation<CodebookId>(up_meta, [&](auto up_form) {
                                    const auto gate_words =
                                        nqs::loadBlockMetadataAs<CodebookId, decltype(gate_form)::value>(
                                            gate_meta, nqs::blockMajorAddress(gate_meta, block, column, N));
                                    const auto up_words =
                                        nqs::loadBlockMetadataAs<CodebookId, decltype(up_form)::value>(
                                            up_meta, nqs::blockMajorAddress(up_meta, block, column, N));
                                    gate_scale_pair = static_cast<uint32_t>(gate_words.primary) |
                                                      (static_cast<uint32_t>(gate_words.secondary) << 16);
                                    up_scale_pair = static_cast<uint32_t>(up_words.primary) |
                                                    (static_cast<uint32_t>(up_words.secondary) << 16);
                                });
                            });
                        }
                        const int scale_index =
                            warp * kColumnsPerWarp + lane;
                        shared_gate_scale_pairs[scale_index] = gate_scale_pair;
                        shared_up_scale_pairs[scale_index] = up_scale_pair;
                    }
                    if (threadIdx.x < kRows)
                    {
                        const int local_row =
                            static_cast<int>(threadIdx.x);
                        float activation_scale = 0.0f;
                        if (local_row < active_rows)
                        {
                            activation_scale = scales_A[
                                static_cast<size_t>(original_rows[local_row]) *
                                    blocks_per_row +
                                block];
                        }
                        shared_activation_scales[local_row] = activation_scale;
                    }
                }
                __syncthreads();

                uint32_t a_fragment[4];
                uint32_t gate_b_fragment[2];
                uint32_t up_b_fragment[2];
                loadMmaA(
                    a_fragment,
                    reinterpret_cast<const int *>(shared_a),
                    lane);
                loadMmaB(
                    gate_b_fragment,
                    reinterpret_cast<const int *>(shared_gate_b),
                    lane);
                loadMmaB(
                    up_b_fragment,
                    reinterpret_cast<const int *>(shared_up_b),
                    lane);

                if constexpr (kStageIQ2SMetadata)
                {
                    // Staged metadata has a smaller shared-only contribution
                    // path. Keep the independent low-half MMAs overlapped and
                    // retire each high half before evaluating the next one.
                    int32_t gate_dot_lo[4] = {0, 0, 0, 0};
                    int32_t up_dot_lo[4] = {0, 0, 0, 0};
                    const uint32_t gate_b_lo[2] = {gate_b_fragment[0], 0u};
                    const uint32_t up_b_lo[2] = {up_b_fragment[0], 0u};
                    mmaM16N8K32(gate_dot_lo, a_fragment, gate_b_lo);
                    mmaM16N8K32(up_dot_lo, a_fragment, up_b_lo);

#pragma unroll
                    for (int projection = 0; projection < 2; ++projection)
                    {
                        const uint32_t *shared_scale_pairs = projection == 0
                            ? shared_gate_scale_pairs : shared_up_scale_pairs;
                        float *partial =
                            projection == 0 ? gate_partial : up_partial;
                        const int32_t *dot_lo =
                            projection == 0 ? gate_dot_lo : up_dot_lo;
                        int32_t dot_hi[4] = {0, 0, 0, 0};
                        const uint32_t b_hi[2] = {
                            0u, projection == 0
                                ? gate_b_fragment[1] : up_b_fragment[1]};
                        mmaM16N8K32(dot_hi, a_fragment, b_hi);

#pragma unroll
                        for (int element = 0; element < 4; ++element)
                        {
                            // Producers zero-pad row and column metadata, so the
                            // complete shared-only fragment is valid. Keep bounds
                            // checks at final output publication, not across MMA.
                            const int local_row = mmaFragmentRow(lane, element);
                            const int scale_index =
                                warp * kColumnsPerWarp +
                                mmaFragmentColumn(lane, element);
                            partial[element] = __fadd_rn(
                                partial[element],
                                contributionFromStagedDualScaleMma<CodebookId>(
                                    dot_lo[element],
                                    dot_hi[element],
                                    shared_activation_scales[local_row],
                                    shared_scale_pairs[scale_index]));
                        }
                    }
                }
                else
                {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                    // Narrow the live range below the 64-register paired
                    // budget: fold the complete gate dot pair and its
                    // per-element contributions before the up dots exist, so
                    // the kernel never holds both dot sets at once. Element
                    // indices stay compile-time constants, so all four
                    // accumulators remain registers.
                    int32_t gate_dot_lo[4] = {0, 0, 0, 0};
                    int32_t gate_dot_hi[4] = {0, 0, 0, 0};
                    if constexpr (llaminar2::cuda_native_quantised::
                                      CodebookTraits<CodebookId>::is_dual_scale)
                    {
                        const uint32_t gate_b_lo[2] = {
                            gate_b_fragment[0], 0u};
                        const uint32_t gate_b_hi[2] = {
                            0u, gate_b_fragment[1]};
                        mmaM16N8K32(gate_dot_lo, a_fragment, gate_b_lo);
                        mmaM16N8K32(gate_dot_hi, a_fragment, gate_b_hi);
                    }
                    else
                    {
                        mmaM16N8K32(gate_dot_lo, a_fragment, gate_b_fragment);
                    }
#pragma unroll
                    for (int element = 0; element < 4; ++element)
                    {
                        const int local_row = mmaFragmentRow(lane, element);
                        const int column =
                            column_base + mmaFragmentColumn(lane, element);
                        if (local_row >= active_rows || column >= N)
                            continue;
                        const size_t linear =
                            static_cast<size_t>(block) * N + column;
                        const float activation_scale = scales_A[
                            static_cast<size_t>(original_rows[local_row]) * blocks_per_row +
                            block];
                        gate_partial[element] = __fadd_rn(
                            gate_partial[element],
                            contributionFromMma<CodebookId>(
                                shared_a + local_row * kQuantBlock,
                                gate_dot_lo[element],
                                gate_dot_hi[element],
                                gate_payload_base + linear * kPayloadBytes,
                                gate_meta,
                                ::llaminar2::native_quantised_scale::blockMajorAddress(gate_meta, block, column, N),
                                activation_scale, gate_descriptor.codebook_id));
                    }
                    int32_t up_dot_lo[4] = {0, 0, 0, 0};
                    int32_t up_dot_hi[4] = {0, 0, 0, 0};
                    if constexpr (llaminar2::cuda_native_quantised::
                                      CodebookTraits<CodebookId>::is_dual_scale)
                    {
                        const uint32_t up_b_lo[2] = {
                            up_b_fragment[0], 0u};
                        const uint32_t up_b_hi[2] = {
                            0u, up_b_fragment[1]};
                        mmaM16N8K32(up_dot_lo, a_fragment, up_b_lo);
                        mmaM16N8K32(up_dot_hi, a_fragment, up_b_hi);
                    }
                    else
                    {
                        mmaM16N8K32(up_dot_lo, a_fragment, up_b_fragment);
                    }
#pragma unroll
                    for (int element = 0; element < 4; ++element)
                    {
                        const int local_row = mmaFragmentRow(lane, element);
                        const int column =
                            column_base + mmaFragmentColumn(lane, element);
                        if (local_row >= active_rows || column >= N)
                            continue;
                        const size_t linear =
                            static_cast<size_t>(block) * N + column;
                        const float activation_scale = scales_A[
                            static_cast<size_t>(original_rows[local_row]) * blocks_per_row +
                            block];
                        up_partial[element] = __fadd_rn(
                            up_partial[element],
                            contributionFromMma<CodebookId>(
                                shared_a + local_row * kQuantBlock,
                                up_dot_lo[element],
                                up_dot_hi[element],
                                up_payload_base + linear * kPayloadBytes,
                                up_meta,
                                ::llaminar2::native_quantised_scale::blockMajorAddress(up_meta, block, column, N),
                                activation_scale, up_descriptor.codebook_id));
                    }
#else
                    // Original element-interleaved fold: direct metadata loads
                    // reuse activation scales between gate and up.
                    int32_t gate_dot_lo[4] = {0, 0, 0, 0};
                    int32_t gate_dot_hi[4] = {0, 0, 0, 0};
                    int32_t up_dot_lo[4] = {0, 0, 0, 0};
                    int32_t up_dot_hi[4] = {0, 0, 0, 0};
                    if constexpr (llaminar2::cuda_native_quantised::
                                      CodebookTraits<CodebookId>::is_dual_scale)
                    {
                        const uint32_t gate_b_lo[2] = {
                            gate_b_fragment[0], 0u};
                        const uint32_t gate_b_hi[2] = {
                            0u, gate_b_fragment[1]};
                        const uint32_t up_b_lo[2] = {
                            up_b_fragment[0], 0u};
                        const uint32_t up_b_hi[2] = {
                            0u, up_b_fragment[1]};
                        mmaM16N8K32(gate_dot_lo, a_fragment, gate_b_lo);
                        mmaM16N8K32(gate_dot_hi, a_fragment, gate_b_hi);
                        mmaM16N8K32(up_dot_lo, a_fragment, up_b_lo);
                        mmaM16N8K32(up_dot_hi, a_fragment, up_b_hi);
                    }
                    else
                    {
                        mmaM16N8K32(
                            gate_dot_lo,
                            a_fragment,
                            gate_b_fragment);
                        mmaM16N8K32(
                            up_dot_lo,
                            a_fragment,
                            up_b_fragment);
                    }

#pragma unroll
                    for (int element = 0; element < 4; ++element)
                    {
                        const int local_row = mmaFragmentRow(lane, element);
                        const int column =
                            column_base + mmaFragmentColumn(lane, element);
                        if (local_row >= active_rows || column >= N)
                            continue;
                        const size_t linear =
                            static_cast<size_t>(block) * N + column;
                        const float activation_scale = scales_A[
                            static_cast<size_t>(original_rows[local_row]) * blocks_per_row +
                            block];
                        gate_partial[element] = __fadd_rn(
                            gate_partial[element],
                            contributionFromMma<CodebookId>(
                                shared_a + local_row * kQuantBlock,
                                gate_dot_lo[element],
                                gate_dot_hi[element],
                                gate_payload_base + linear * kPayloadBytes,
                                gate_meta,
                                ::llaminar2::native_quantised_scale::blockMajorAddress(gate_meta, block, column, N),
                                activation_scale, gate_descriptor.codebook_id));
                        up_partial[element] = __fadd_rn(
                            up_partial[element],
                            contributionFromMma<CodebookId>(
                                shared_a + local_row * kQuantBlock,
                                up_dot_lo[element],
                                up_dot_hi[element],
                                up_payload_base + linear * kPayloadBytes,
                                up_meta,
                                ::llaminar2::native_quantised_scale::blockMajorAddress(up_meta, block, column, N),
                                activation_scale, up_descriptor.codebook_id));
                    }
#endif
                }
                __syncthreads();
            }

#pragma unroll
            for (int element = 0; element < 4; ++element)
            {
                gate_total[element] = __fadd_rn(
                    gate_total[element],
                    gate_partial[element]);
                up_total[element] = __fadd_rn(
                    up_total[element],
                    up_partial[element]);
            }
        }

        float *shared_values = reinterpret_cast<float *>(shared_storage);
#pragma unroll
        for (int element = 0; element < 4; ++element)
        {
            const int local_row = mmaFragmentRow(lane, element);
            const int local_column =
                warp * kColumnsPerWarp +
                mmaFragmentColumn(lane, element);
            const int column =
                static_cast<int>(blockIdx.x) * ColumnsPerBlock + local_column;
            if (local_row < active_rows && column < N)
            {
                const int index = local_row * ColumnsPerBlock + local_column;
                if constexpr (Clamp)
                {
                    shared_values[index] = gate_total[element];
                    shared_values[kProjectionWords + index] = up_total[element];
                }
                else
                {
                    shared_values[index] = llaminar2::device_swiglu_contract::swigluValue(
                        gate_total[element], up_total[element]);
                }
            }
        }
        __syncthreads();

        constexpr int kQuantBlocksPerCta = ColumnsPerBlock / kQuantBlock;
        const int output_blocks_per_row =
            (N + kQuantBlock - 1) / kQuantBlock;
        const int quantization_tasks = active_rows * kQuantBlocksPerCta;
        for (int task = warp; task < quantization_tasks;
             task += Geometry::gate_up_warps)
        {
            const int local_row = task / kQuantBlocksPerCta;
            const int local_quant_block = task % kQuantBlocksPerCta;
            const int quant_column =
                static_cast<int>(blockIdx.x) * ColumnsPerBlock +
                local_quant_block * kQuantBlock + lane;
            const bool quant_column_active = quant_column < N;
            const int fragment_index =
                local_row * ColumnsPerBlock +
                local_quant_block * kQuantBlock + lane;
            float value = 0.0f;
            if (quant_column_active)
            {
                if constexpr (Clamp)
                    value = llaminar2::device_swiglu_contract::swigluValue(
                        shared_values[fragment_index],
                        shared_values[kProjectionWords + fragment_index], swiglu_limit);
                else
                    value = shared_values[fragment_index];
            }
            float abs_value =
                llaminar2::device_q8_activation_contract::maximumAbsoluteValue(
                    value, 0.0f);
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
            {
                abs_value = llaminar2::device_q8_activation_contract::maximumAbsoluteValue(
                    abs_value,
                    __shfl_xor_sync(0xffffffffu, abs_value, mask));
            }

            const float scale =
                llaminar2::device_q8_activation_contract::scale(abs_value);
            if (quant_column_active)
            {
                const int grouped_row = grouped_row_base + local_row;
                if (lane == 0)
                {
                    swiglu_scales[
                        static_cast<size_t>(grouped_row) *
                            output_blocks_per_row +
                        static_cast<int>(blockIdx.x) * kQuantBlocksPerCta +
                        local_quant_block] = scale;
                }
                swiglu_int8[
                    static_cast<size_t>(grouped_row) * N + quant_column] =
                    static_cast<int8_t>(
                        llaminar2::device_q8_activation_contract::quantize(
                            value,
                            scale));
            }
        }
    }

    /** Build a legal CUDA grid for an arbitrarily long compact directory. */
    bool makeProjectionGrid(
        int N,
        int directory_entries,
        int columns_per_block,
        dim3 &grid)
    {
        constexpr unsigned int kGridDimensionLimit = 65535u;
        if (N <= 0 || directory_entries <= 0 || columns_per_block <= 0)
            return false;
        const auto exact =
            llaminar2::cuda::moe::groupedImmaProjectionGrid(
                N, directory_entries, columns_per_block);
        if (exact.x == 0 || exact.y == 0 || exact.z == 0)
            return false;
        (void)kGridDimensionLimit;
        grid = dim3(exact.x, exact.y, exact.z);
        return true;
    }

    /** Launch one codebook specialization when its table mask bit is present. */
    template <uint8_t CodebookId, int ColumnsPerBlock,
              int TileRows = llaminar2::cuda::moe::kGroupedImmaTileRows>
    bool launchCodebookProjection(
        uint32_t codebook_mask,
        const dim3 &grid,
        cudaStream_t stream,
        const int8_t *A_int8,
        const float *scales_A,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *descriptors,
        const int *group_counts,
        const int *group_offsets,
        const uint32_t *directory,
        const float *route_weights,
        float *output,
        int directory_entries,
        int num_experts,
        int total_slots,
        int N,
        int K,
        int k_partitions,
        bool &launched)
    {
        if ((codebook_mask & (uint32_t{1} << CodebookId)) == 0)
            return true;
        groupedImmaProjectionKernel<CodebookId, ColumnsPerBlock, TileRows><<<
            grid,
            GroupedImmaGeometry<ColumnsPerBlock>::projection_threads,
            0,
            stream>>>(
            A_int8,
            scales_A,
            descriptors,
            group_counts,
            group_offsets,
            directory,
            route_weights,
            output,
            directory_entries,
            num_experts,
            total_slots,
            N,
            K,
            k_partitions);
        launched = true;
        return cudaGetLastError() == cudaSuccess;
    }

    /** Launch one fused gate/up/SwiGLU specialization when its mask bit exists. */
    template <uint8_t CodebookId, int ColumnsPerBlock>
    bool launchCodebookGateUpSwiGlu(
        uint32_t codebook_mask,
        const dim3 &grid,
        cudaStream_t stream,
        const int8_t *A_int8,
        const float *scales_A,
        llaminar2::MoEGroupedSourceRows source_rows,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *gate_descriptors,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *up_descriptors,
        const int *group_counts,
        const int *group_offsets,
        const uint32_t *directory,
        int8_t *swiglu_int8,
        float *swiglu_scales,
        int directory_entries,
        int num_experts,
        int total_slots,
        int N,
        int K,
        int k_partitions,
        float swiglu_limit,
        bool &launched)
    {
        if ((codebook_mask & (uint32_t{1} << CodebookId)) == 0)
            return true;
        groupedImmaGateUpSwiGluKernel<CodebookId, ColumnsPerBlock><<<
            grid,
            ParallelGateUpGeometry<ColumnsPerBlock>::gate_up_threads,
            0,
            stream>>>(
            A_int8,
            scales_A,
            source_rows,
            gate_descriptors,
            up_descriptors,
            group_counts,
            group_offsets,
            directory,
            swiglu_int8,
            swiglu_scales,
            directory_entries,
            num_experts,
            total_slots,
            N,
            K,
            k_partitions,
            swiglu_limit);
        launched = true;
        return cudaGetLastError() == cudaSuccess;
    }

    /** Launch one paired gate/up specialization when its mask bit exists.
     * @tparam Clamp Whether this codebook can carry DeepSeek-V4's operand clamp;
     *        non-clamped instantiation keeps the original register budget. */
    template <uint8_t CodebookId, int ColumnsPerBlock>
    bool launchCodebookPairedGateUpSwiGlu(
        uint32_t codebook_mask,
        const dim3 &grid,
        cudaStream_t stream,
        const int8_t *A_int8,
        const float *scales_A,
        llaminar2::MoEGroupedSourceRows source_rows,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *gate_descriptors,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *up_descriptors,
        const int *group_counts,
        const int *group_offsets,
        const uint32_t *directory,
        int8_t *swiglu_int8,
        float *swiglu_scales,
        int directory_entries,
        int num_experts,
        int total_slots,
        int N,
        int K,
        int k_partitions,
        float swiglu_limit,
        bool &launched)
    {
        if ((codebook_mask & (uint32_t{1} << CodebookId)) == 0)
            return true;
        if (swiglu_limit > 0.0f)
        {
            groupedImmaPairedGateUpSwiGluKernel<CodebookId, ColumnsPerBlock, true><<<
                grid,
                PairedGateUpGeometry<ColumnsPerBlock>::gate_up_threads,
                0,
                stream>>>(
                A_int8,
                scales_A,
                source_rows,
                gate_descriptors,
                up_descriptors,
                group_counts,
                group_offsets,
                directory,
                swiglu_int8,
                swiglu_scales,
                directory_entries,
                num_experts,
                total_slots,
                N,
                K,
                k_partitions,
                swiglu_limit);
            launched = true;
            return cudaGetLastError() == cudaSuccess;
        }
        groupedImmaPairedGateUpSwiGluKernel<CodebookId, ColumnsPerBlock, false><<<
            grid,
            PairedGateUpGeometry<ColumnsPerBlock>::gate_up_threads,
            0,
            stream>>>(
            A_int8,
            scales_A,
            source_rows,
            gate_descriptors,
            up_descriptors,
            group_counts,
            group_offsets,
            directory,
            swiglu_int8,
            swiglu_scales,
            directory_entries,
            num_experts,
            total_slots,
            N,
            K,
            k_partitions,
            swiglu_limit);
        launched = true;
        return cudaGetLastError() == cudaSuccess;
    }

    /** Dispatch every codebook in a mixed descriptor table at one CTA width. */
    template <int ColumnsPerBlock, int TileRows = llaminar2::cuda::moe::kGroupedImmaTileRows>
    bool launchGroupedImmaProjectionTable(
        uint32_t codebook_mask,
        cudaStream_t stream,
        const int8_t *A_int8,
        const float *scales_A,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *descriptors,
        const int *group_counts,
        const int *group_offsets,
        const uint32_t *directory,
        const float *route_weights,
        float *output,
        int directory_entries,
        int num_experts,
        int total_slots,
        int N,
        int K,
        int k_partitions)
    {
        static constexpr bool kAdmitted =
            llaminar2::cuda::moe::groupedImmaDownWideTileAdmitted(
                TileRows,
                static_cast<llaminar2::cuda::moe::GroupedImmaColumns>(
                    ColumnsPerBlock));
        if constexpr (kAdmitted)
        {
        dim3 grid;
        if (!makeProjectionGrid(N, directory_entries, ColumnsPerBlock, grid))
            return false;

        bool launched = false;
#define LAUNCH_CODEBOOK(CB)                                                     \
    do                                                                           \
    {                                                                            \
        if (!launchCodebookProjection<CB, ColumnsPerBlock, TileRows>(            \
                codebook_mask, grid, stream, A_int8, scales_A, descriptors,     \
                group_counts, group_offsets, directory, route_weights,          \
                output, directory_entries, num_experts, total_slots, N, K,      \
                k_partitions, launched))                                         \
        {                                                                        \
            return false;                                                        \
        }                                                                        \
    } while (0)

        LAUNCH_CODEBOOK(0);
        LAUNCH_CODEBOOK(4);
        LAUNCH_CODEBOOK(llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook);
        LAUNCH_CODEBOOK(llaminar2::kNativeQuantisedMXFP4Codebook);
        LAUNCH_CODEBOOK(llaminar2::kNativeQuantisedQ2_0Codebook);
        LAUNCH_CODEBOOK(5);
        LAUNCH_CODEBOOK(6);
        LAUNCH_CODEBOOK(7);
        LAUNCH_CODEBOOK(8);
        LAUNCH_CODEBOOK(9);
        LAUNCH_CODEBOOK(10);
        LAUNCH_CODEBOOK(11);
        LAUNCH_CODEBOOK(12);
        LAUNCH_CODEBOOK(13);
        LAUNCH_CODEBOOK(14);
        LAUNCH_CODEBOOK(15);
        LAUNCH_CODEBOOK(16);
        LAUNCH_CODEBOOK(17);
        LAUNCH_CODEBOOK(19);

#undef LAUNCH_CODEBOOK
        return launched;
        }
        // Not a compiled specialization: the caller's dispatch-time admission
        // rejects it before this launcher can be reached.
        return false;
    }

    /** Dispatch every fused gate/up codebook at one capture-time CTA width. */
    template <int ColumnsPerBlock>
    bool launchGroupedImmaGateUpTable(
        uint32_t codebook_mask,
        cudaStream_t stream,
        const int8_t *A_int8,
        const float *scales_A,
        llaminar2::MoEGroupedSourceRows source_rows,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *gate_descriptors,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *up_descriptors,
        const int *group_counts,
        const int *group_offsets,
        const uint32_t *directory,
        int8_t *swiglu_int8,
        float *swiglu_scales,
        int directory_entries,
        int num_experts,
        int total_slots,
        int N,
        int K,
        int k_partitions,
        float swiglu_limit)
    {
        dim3 grid;
        if (!makeProjectionGrid(N, directory_entries, ColumnsPerBlock, grid))
            return false;

        bool launched = false;
#define LAUNCH_GATE_UP_CODEBOOK(CB)                                             \
    do                                                                           \
    {                                                                            \
        if (!launchCodebookGateUpSwiGlu<CB, ColumnsPerBlock>(                    \
                codebook_mask, grid, stream, A_int8, scales_A, source_rows,     \
                gate_descriptors, up_descriptors, group_counts, group_offsets,  \
                directory, swiglu_int8, swiglu_scales, directory_entries,       \
                num_experts, total_slots, N, K, k_partitions, swiglu_limit, launched))         \
        {                                                                        \
            return false;                                                        \
        }                                                                        \
    } while (0)

        LAUNCH_GATE_UP_CODEBOOK(0);
        LAUNCH_GATE_UP_CODEBOOK(4);
        LAUNCH_GATE_UP_CODEBOOK(llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook);
        LAUNCH_GATE_UP_CODEBOOK(llaminar2::kNativeQuantisedMXFP4Codebook);
        LAUNCH_GATE_UP_CODEBOOK(llaminar2::kNativeQuantisedQ2_0Codebook);
        LAUNCH_GATE_UP_CODEBOOK(5);
        LAUNCH_GATE_UP_CODEBOOK(6);
        LAUNCH_GATE_UP_CODEBOOK(7);
        LAUNCH_GATE_UP_CODEBOOK(8);
        LAUNCH_GATE_UP_CODEBOOK(9);
        LAUNCH_GATE_UP_CODEBOOK(10);
        LAUNCH_GATE_UP_CODEBOOK(11);
        LAUNCH_GATE_UP_CODEBOOK(12);
        LAUNCH_GATE_UP_CODEBOOK(13);
        LAUNCH_GATE_UP_CODEBOOK(14);
        LAUNCH_GATE_UP_CODEBOOK(15);
        LAUNCH_GATE_UP_CODEBOOK(16);
        LAUNCH_GATE_UP_CODEBOOK(17);
        LAUNCH_GATE_UP_CODEBOOK(19);

#undef LAUNCH_GATE_UP_CODEBOOK
        return launched;
    }

    /** Dispatch every paired gate/up codebook at one capture-time CTA width. */
    template <int ColumnsPerBlock>
    bool launchGroupedImmaPairedGateUpTable(
        uint32_t codebook_mask,
        cudaStream_t stream,
        const int8_t *A_int8,
        const float *scales_A,
        llaminar2::MoEGroupedSourceRows source_rows,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *gate_descriptors,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *up_descriptors,
        const int *group_counts,
        const int *group_offsets,
        const uint32_t *directory,
        int8_t *swiglu_int8,
        float *swiglu_scales,
        int directory_entries,
        int num_experts,
        int total_slots,
        int N,
        int K,
        int k_partitions,
        float swiglu_limit)
    {
        dim3 grid;
        if (!makeProjectionGrid(N, directory_entries, ColumnsPerBlock, grid))
            return false;

        bool launched = false;
#define LAUNCH_PAIRED_GATE_UP_CODEBOOK(CB)                                      \
    do                                                                           \
    {                                                                            \
        if (!launchCodebookPairedGateUpSwiGlu<CB, ColumnsPerBlock>(               \
                codebook_mask, grid, stream, A_int8, scales_A, source_rows,     \
                gate_descriptors, up_descriptors, group_counts, group_offsets,  \
                directory, swiglu_int8, swiglu_scales, directory_entries,       \
                num_experts, total_slots, N, K, k_partitions, swiglu_limit, launched))         \
        {                                                                        \
            return false;                                                        \
        }                                                                        \
    } while (0)

        LAUNCH_PAIRED_GATE_UP_CODEBOOK(0);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(4);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(llaminar2::kNativeQuantisedMXFP4Codebook);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(llaminar2::kNativeQuantisedQ2_0Codebook);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(5);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(6);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(7);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(8);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(9);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(10);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(11);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(12);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(13);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(14);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(15);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(16);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(17);
        LAUNCH_PAIRED_GATE_UP_CODEBOOK(19);

#undef LAUNCH_PAIRED_GATE_UP_CODEBOOK
        return launched;
    }
} // namespace

#include "CUDAResidentGroupedExpertTiles.inc"

extern "C" bool cudaMoEGroupedImma_buildDirectory(
    const int *d_group_counts,
    uint32_t *d_directory,
    int num_experts,
    int total_slots,
    int directory_entries,
    int tile_rows,
    int device_idx,
    void *stream)
{
    if (!d_group_counts || !d_directory || !stream ||
        num_experts <= 0 ||
        num_experts > llaminar2::cuda::moe::kGroupedImmaMaximumExperts ||
        total_slots <= 0 ||
        static_cast<uint32_t>(total_slots) > llaminar2::moe_grouped_directory::kMaximumRows ||
        directory_entries <= 0 ||
        !llaminar2::cuda::moe::validGroupedImmaDownTileRows(tile_rows) ||
        static_cast<std::size_t>(directory_entries) <
            llaminar2::cuda::moe::groupedImmaDirectoryEntries(
                static_cast<std::size_t>(total_slots),
                static_cast<std::size_t>(num_experts),
                tile_rows))
    {
        return false;
    }
    if (cudaSetDevice(device_idx) != cudaSuccess)
        return false;

    switch (tile_rows)
    {
    case 16:
        buildGroupedImmaDirectoryKernel<16><<<
            1,
            llaminar2::moe_grouped_directory::directoryThreads(num_experts),
            0,
            static_cast<cudaStream_t>(stream)>>>(
            d_group_counts,
            d_directory,
            num_experts,
            total_slots,
            directory_entries);
        break;
    case 32:
        buildGroupedImmaDirectoryKernel<32><<<
            1,
            llaminar2::moe_grouped_directory::directoryThreads(num_experts),
            0,
            static_cast<cudaStream_t>(stream)>>>(
            d_group_counts,
            d_directory,
            num_experts,
            total_slots,
            directory_entries);
        break;
    case 64:
        buildGroupedImmaDirectoryKernel<64><<<
            1,
            llaminar2::moe_grouped_directory::directoryThreads(num_experts),
            0,
            static_cast<cudaStream_t>(stream)>>>(
            d_group_counts,
            d_directory,
            num_experts,
            total_slots,
            directory_entries);
        break;
    }
    return cudaGetLastError() == cudaSuccess;
}

extern "C" bool cudaMoEGroupedImma_project(
    const int8_t *d_A_int8,
    const float *d_scales_A,
    const llaminar2::DeviceNativeQuantisedMatrixDesc *d_desc_table,
    const int *d_group_counts,
    const int *d_group_offsets,
    const uint32_t *d_directory,
    const float *d_route_weights,
    float *d_output,
    int directory_entries,
    int num_experts,
    int total_slots,
    int N,
    int K,
    uint32_t codebook_mask,
    int k_partitions,
    llaminar2::cuda::moe::GroupedImmaColumns columns,
    int tile_rows,
    int device_idx,
    void *stream)
{
    codebook_mask = llaminar2::cuda_native_quantised::native_quantised_iq4_launch_mask(codebook_mask);
    if (!d_A_int8 || !d_scales_A || !d_desc_table ||
        !d_group_counts || !d_group_offsets || !d_directory || !d_output ||
        !stream || directory_entries <= 0 || num_experts <= 0 ||
        num_experts > llaminar2::cuda::moe::kGroupedImmaMaximumExperts ||
        total_slots <= 0 || N <= 0 || K <= 0 || (K % kQuantBlock) != 0 ||
        codebook_mask == 0 || (codebook_mask & ~kSupportedCodebookMask) != 0 ||
        k_partitions <= 0 ||
        !llaminar2::cuda::moe::validGroupedImmaDownColumns(columns) ||
        !llaminar2::cuda::moe::validGroupedImmaDownTileRows(tile_rows) ||
        !llaminar2::cuda::moe::groupedImmaDownWideTileAdmitted(
            tile_rows, columns))
    {
        return false;
    }
    if (cudaSetDevice(device_idx) != cudaSuccess)
        return false;

    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    using llaminar2::cuda::moe::GroupedImmaColumns;
#define LLAMINAR_PROJECT_COLUMNS(COLS)                                    \
    case GroupedImmaColumns::Columns##COLS:                              \
        switch (tile_rows)                                               \
        {                                                                \
        case 16:                                                         \
            return launchGroupedImmaProjectionTable<COLS, 16>(           \
                codebook_mask, cuda_stream, d_A_int8, d_scales_A,       \
                d_desc_table, d_group_counts, d_group_offsets,           \
                d_directory, d_route_weights, d_output,                  \
                directory_entries, num_experts, total_slots, N, K,       \
                k_partitions);                                           \
        case 32:                                                         \
            return launchGroupedImmaProjectionTable<COLS, 32>(           \
                codebook_mask, cuda_stream, d_A_int8, d_scales_A,       \
                d_desc_table, d_group_counts, d_group_offsets,           \
                d_directory, d_route_weights, d_output,                  \
                directory_entries, num_experts, total_slots, N, K,       \
                k_partitions);                                           \
        case 64:                                                         \
            return launchGroupedImmaProjectionTable<COLS, 64>(           \
                codebook_mask, cuda_stream, d_A_int8, d_scales_A,       \
                d_desc_table, d_group_counts, d_group_offsets,           \
                d_directory, d_route_weights, d_output,                  \
                directory_entries, num_experts, total_slots, N, K,       \
                k_partitions);                                           \
        }                                                                \
        return false;
    switch (columns)
    {
        LLAMINAR_PROJECT_COLUMNS(32)
        LLAMINAR_PROJECT_COLUMNS(64)
        LLAMINAR_PROJECT_COLUMNS(128)
        LLAMINAR_PROJECT_COLUMNS(256)
    }
    return false;
#undef LLAMINAR_PROJECT_COLUMNS
}

extern "C" bool cudaMoEGroupedImma_projectGateUpSwiGlu(
    const int8_t *d_A_int8,
    const float *d_scales_A,
    llaminar2::MoEGroupedSourceRows source_rows,
    const llaminar2::DeviceNativeQuantisedMatrixDesc *d_gate_desc_table,
    const llaminar2::DeviceNativeQuantisedMatrixDesc *d_up_desc_table,
    const int *d_group_counts,
    const int *d_group_offsets,
    const uint32_t *d_directory,
    int8_t *d_swiglu_int8,
    float *d_swiglu_scales,
    int directory_entries,
    int num_experts,
    int total_slots,
    int N,
    int K,
    uint32_t codebook_mask,
    int k_partitions,
    llaminar2::cuda::moe::GroupedImmaColumns columns,
    llaminar2::cuda::moe::GroupedImmaGateUpSchedule schedule,
    int device_idx,
    void *stream,
    float swiglu_limit)
{
    codebook_mask = llaminar2::cuda_native_quantised::native_quantised_iq4_launch_mask(codebook_mask);
    if (!d_A_int8 || !d_scales_A || !d_gate_desc_table ||
        !d_up_desc_table || !d_group_counts || !d_group_offsets ||
        !d_directory || !d_swiglu_int8 || !d_swiglu_scales || !stream ||
        directory_entries <= 0 || num_experts <= 0 ||
        num_experts > llaminar2::cuda::moe::kGroupedImmaMaximumExperts ||
        total_slots <= 0 || N <= 0 || K <= 0 ||
        (N % kQuantBlock) != 0 || (K % kQuantBlock) != 0 ||
        codebook_mask == 0 ||
        (codebook_mask & ~kSupportedCodebookMask) != 0 ||
        k_partitions <= 0 ||
        !llaminar2::cuda::moe::validGroupedImmaGateUpColumns(columns) ||
        !llaminar2::cuda::moe::validGroupedImmaGateUpSchedule(schedule))
    {
        return false;
    }
    if (cudaSetDevice(device_idx) != cudaSuccess)
        return false;

    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    using llaminar2::cuda::moe::GroupedImmaColumns;
    using llaminar2::cuda::moe::GroupedImmaGateUpSchedule;
    const bool paired =
        schedule == GroupedImmaGateUpSchedule::PairedProjections;
    switch (columns)
    {
    case GroupedImmaColumns::Columns32:
        return paired
                   ? launchGroupedImmaPairedGateUpTable<32>(
                         codebook_mask, cuda_stream, d_A_int8, d_scales_A, source_rows,
                         d_gate_desc_table, d_up_desc_table, d_group_counts,
                         d_group_offsets, d_directory, d_swiglu_int8,
                         d_swiglu_scales, directory_entries, num_experts,
                         total_slots, N, K, k_partitions, swiglu_limit)
                   : launchGroupedImmaGateUpTable<32>(
                         codebook_mask, cuda_stream, d_A_int8, d_scales_A, source_rows,
                         d_gate_desc_table, d_up_desc_table, d_group_counts,
                         d_group_offsets, d_directory, d_swiglu_int8,
                         d_swiglu_scales, directory_entries, num_experts,
                         total_slots, N, K, k_partitions, swiglu_limit);
    case GroupedImmaColumns::Columns64:
        return paired
                   ? launchGroupedImmaPairedGateUpTable<64>(
                         codebook_mask, cuda_stream, d_A_int8, d_scales_A, source_rows,
                         d_gate_desc_table, d_up_desc_table, d_group_counts,
                         d_group_offsets, d_directory, d_swiglu_int8,
                         d_swiglu_scales, directory_entries, num_experts,
                         total_slots, N, K, k_partitions, swiglu_limit)
                   : launchGroupedImmaGateUpTable<64>(
                         codebook_mask, cuda_stream, d_A_int8, d_scales_A, source_rows,
                         d_gate_desc_table, d_up_desc_table, d_group_counts,
                         d_group_offsets, d_directory, d_swiglu_int8,
                         d_swiglu_scales, directory_entries, num_experts,
                         total_slots, N, K, k_partitions, swiglu_limit);
    case GroupedImmaColumns::Columns128:
        return paired
                   ? launchGroupedImmaPairedGateUpTable<128>(
                         codebook_mask, cuda_stream, d_A_int8, d_scales_A, source_rows,
                         d_gate_desc_table, d_up_desc_table, d_group_counts,
                         d_group_offsets, d_directory, d_swiglu_int8,
                         d_swiglu_scales, directory_entries, num_experts,
                         total_slots, N, K, k_partitions, swiglu_limit)
                   : launchGroupedImmaGateUpTable<128>(
                         codebook_mask, cuda_stream, d_A_int8, d_scales_A, source_rows,
                         d_gate_desc_table, d_up_desc_table, d_group_counts,
                         d_group_offsets, d_directory, d_swiglu_int8,
                         d_swiglu_scales, directory_entries, num_experts,
                         total_slots, N, K, k_partitions, swiglu_limit);
    case GroupedImmaColumns::Columns256:
        return false;
    }
    return false;
}

namespace
{
    /** Query compiler resources for one exact IMMA specialization. */
    template <uint8_t CodebookId, int ColumnsPerBlock,
              int TileRows = llaminar2::cuda::moe::kGroupedImmaTileRows>
    bool queryGroupedImmaKernelResources(
        int *registers_per_thread,
        std::size_t *local_memory_bytes_per_thread,
        std::size_t *static_shared_memory_bytes,
        int *max_threads_per_block,
        int *max_active_blocks_per_sm)
    {
        cudaFuncAttributes attributes{};
        if (cudaFuncGetAttributes(
                &attributes,
                groupedImmaProjectionKernel<CodebookId, ColumnsPerBlock,
                                            TileRows>) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return false;
        }

        int active_blocks = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active_blocks,
                groupedImmaProjectionKernel<CodebookId, ColumnsPerBlock,
                                            TileRows>,
                GroupedImmaGeometry<ColumnsPerBlock>::projection_threads,
                0) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return false;
        }

        *registers_per_thread = attributes.numRegs;
        *local_memory_bytes_per_thread = attributes.localSizeBytes;
        *static_shared_memory_bytes = attributes.sharedSizeBytes;
        *max_threads_per_block = attributes.maxThreadsPerBlock;
        *max_active_blocks_per_sm = active_blocks;
        return active_blocks > 0;
    }

    /** Query compiler resources for one fused gate/up/SwiGLU specialization. */
    template <uint8_t CodebookId, int ColumnsPerBlock>
    bool queryGroupedImmaGateUpKernelResources(
        int *registers_per_thread,
        std::size_t *local_memory_bytes_per_thread,
        std::size_t *static_shared_memory_bytes,
        int *max_threads_per_block,
        int *max_active_blocks_per_sm)
    {
        cudaFuncAttributes attributes{};
        if (cudaFuncGetAttributes(
                &attributes,
                groupedImmaGateUpSwiGluKernel<CodebookId, ColumnsPerBlock>) !=
            cudaSuccess)
        {
            (void)cudaGetLastError();
            return false;
        }

        int active_blocks = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active_blocks,
                groupedImmaGateUpSwiGluKernel<CodebookId, ColumnsPerBlock>,
                ParallelGateUpGeometry<ColumnsPerBlock>::gate_up_threads,
                0) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return false;
        }

        *registers_per_thread = attributes.numRegs;
        *local_memory_bytes_per_thread = attributes.localSizeBytes;
        *static_shared_memory_bytes = attributes.sharedSizeBytes;
        *max_threads_per_block = attributes.maxThreadsPerBlock;
        *max_active_blocks_per_sm = active_blocks;
        return active_blocks > 0;
    }

    /** Query compiler resources for one paired gate/up specialization. */
    template <uint8_t CodebookId, int ColumnsPerBlock>
    bool queryGroupedImmaPairedGateUpKernelResources(
        int *registers_per_thread,
        std::size_t *local_memory_bytes_per_thread,
        std::size_t *static_shared_memory_bytes,
        int *max_threads_per_block,
        int *max_active_blocks_per_sm)
    {
        cudaFuncAttributes attributes{};
        if (cudaFuncGetAttributes(
                &attributes,
                groupedImmaPairedGateUpSwiGluKernel<
                    CodebookId,
                    ColumnsPerBlock,
                    false>) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return false;
        }

        int active_blocks = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active_blocks,
                groupedImmaPairedGateUpSwiGluKernel<
                    CodebookId,
                    ColumnsPerBlock,
                    false>,
                PairedGateUpGeometry<ColumnsPerBlock>::gate_up_threads,
                0) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return false;
        }

        *registers_per_thread = attributes.numRegs;
        *local_memory_bytes_per_thread = attributes.localSizeBytes;
        *static_shared_memory_bytes = attributes.sharedSizeBytes;
        *max_threads_per_block = attributes.maxThreadsPerBlock;
        *max_active_blocks_per_sm = active_blocks;
        return active_blocks > 0;
    }

    /** Resolve one down-projection codebook at a compile-time geometry. */
    template <int ColumnsPerBlock, int TileRows = llaminar2::cuda::moe::kGroupedImmaTileRows>
    bool queryGroupedImmaCodebookResources(
        uint8_t codebook_id,
        int *registers_per_thread,
        std::size_t *local_memory_bytes_per_thread,
        std::size_t *static_shared_memory_bytes,
        int *max_threads_per_block,
        int *max_active_blocks_per_sm)
    {
        static constexpr bool kAdmitted =
            llaminar2::cuda::moe::groupedImmaDownWideTileAdmitted(
                TileRows,
                static_cast<llaminar2::cuda::moe::GroupedImmaColumns>(
                    ColumnsPerBlock));
        if constexpr (kAdmitted)
        {
#define QUERY_CODEBOOK(CB)                                                      \
    case CB:                                                                    \
        return queryGroupedImmaKernelResources<CB, ColumnsPerBlock, TileRows>(   \
            registers_per_thread, local_memory_bytes_per_thread,                \
            static_shared_memory_bytes, max_threads_per_block,                  \
            max_active_blocks_per_sm)

        switch (codebook_id)
        {
            QUERY_CODEBOOK(0);
            QUERY_CODEBOOK(4);
            QUERY_CODEBOOK(llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook);
            QUERY_CODEBOOK(llaminar2::kNativeQuantisedMXFP4Codebook);
            QUERY_CODEBOOK(llaminar2::kNativeQuantisedQ2_0Codebook);
            QUERY_CODEBOOK(5);
            QUERY_CODEBOOK(6);
            QUERY_CODEBOOK(7);
            QUERY_CODEBOOK(8);
            QUERY_CODEBOOK(9);
            QUERY_CODEBOOK(10);
            QUERY_CODEBOOK(11);
            QUERY_CODEBOOK(12);
            QUERY_CODEBOOK(13);
            QUERY_CODEBOOK(14);
            QUERY_CODEBOOK(15);
            QUERY_CODEBOOK(16);
            QUERY_CODEBOOK(17);
            QUERY_CODEBOOK(19);
        default:
            return false;
        }

#undef QUERY_CODEBOOK
        }
        // Not compiled: wide tiles above 64 output columns are outside the
        // admitted benchmark specialization set.
        return false;
    }

    /** Resolve one fused gate/up codebook at a compile-time geometry. */
    template <int ColumnsPerBlock, bool Paired>
    bool queryGroupedImmaGateUpCodebookResources(
        uint8_t codebook_id,
        int *registers_per_thread,
        std::size_t *local_memory_bytes_per_thread,
        std::size_t *static_shared_memory_bytes,
        int *max_threads_per_block,
        int *max_active_blocks_per_sm)
    {
#define QUERY_GATE_UP_CODEBOOK(CB)                                               \
    case CB:                                                                     \
        if constexpr (Paired)                                                    \
            return queryGroupedImmaPairedGateUpKernelResources<                  \
                CB, ColumnsPerBlock>(                                            \
                registers_per_thread, local_memory_bytes_per_thread,             \
                static_shared_memory_bytes, max_threads_per_block,               \
                max_active_blocks_per_sm);                                       \
        else                                                                     \
            return queryGroupedImmaGateUpKernelResources<CB, ColumnsPerBlock>(   \
                registers_per_thread, local_memory_bytes_per_thread,             \
                static_shared_memory_bytes, max_threads_per_block,               \
                max_active_blocks_per_sm)

        switch (codebook_id)
        {
            QUERY_GATE_UP_CODEBOOK(0);
            QUERY_GATE_UP_CODEBOOK(4);
            QUERY_GATE_UP_CODEBOOK(llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook);
            QUERY_GATE_UP_CODEBOOK(llaminar2::kNativeQuantisedMXFP4Codebook);
            QUERY_GATE_UP_CODEBOOK(llaminar2::kNativeQuantisedQ2_0Codebook);
            QUERY_GATE_UP_CODEBOOK(5);
            QUERY_GATE_UP_CODEBOOK(6);
            QUERY_GATE_UP_CODEBOOK(7);
            QUERY_GATE_UP_CODEBOOK(8);
            QUERY_GATE_UP_CODEBOOK(9);
            QUERY_GATE_UP_CODEBOOK(10);
            QUERY_GATE_UP_CODEBOOK(11);
            QUERY_GATE_UP_CODEBOOK(12);
            QUERY_GATE_UP_CODEBOOK(13);
            QUERY_GATE_UP_CODEBOOK(14);
            QUERY_GATE_UP_CODEBOOK(15);
            QUERY_GATE_UP_CODEBOOK(16);
            QUERY_GATE_UP_CODEBOOK(17);
            QUERY_GATE_UP_CODEBOOK(19);
        default:
            return false;
        }

#undef QUERY_GATE_UP_CODEBOOK
    }
}

extern "C" bool cudaMoEGroupedImma_queryKernelResources(
    uint8_t codebook_id,
    llaminar2::cuda::moe::GroupedImmaColumns columns,
    int tile_rows,
    int *registers_per_thread,
    std::size_t *local_memory_bytes_per_thread,
    std::size_t *static_shared_memory_bytes,
    int *max_threads_per_block,
    int *max_active_blocks_per_sm)
{
    if (!registers_per_thread || !local_memory_bytes_per_thread ||
        !static_shared_memory_bytes || !max_threads_per_block ||
        !max_active_blocks_per_sm ||
        !llaminar2::cuda::moe::validGroupedImmaDownTileRows(tile_rows))
    {
        return false;
    }

    using llaminar2::cuda::moe::GroupedImmaColumns;
#define LLAMINAR_QUERY_COLUMNS(COLS)                                             \
    case GroupedImmaColumns::Columns##COLS:                                      \
        switch (tile_rows)                                                       \
        {                                                                        \
        case 16:                                                                 \
            return queryGroupedImmaCodebookResources<COLS, 16>(                  \
                codebook_id, registers_per_thread,                              \
                local_memory_bytes_per_thread, static_shared_memory_bytes,       \
                max_threads_per_block, max_active_blocks_per_sm);                \
        case 32:                                                                 \
            return queryGroupedImmaCodebookResources<COLS, 32>(                  \
                codebook_id, registers_per_thread,                              \
                local_memory_bytes_per_thread, static_shared_memory_bytes,       \
                max_threads_per_block, max_active_blocks_per_sm);                \
        case 64:                                                                 \
            return queryGroupedImmaCodebookResources<COLS, 64>(                  \
                codebook_id, registers_per_thread,                              \
                local_memory_bytes_per_thread, static_shared_memory_bytes,       \
                max_threads_per_block, max_active_blocks_per_sm);                \
        }                                                                        \
        return false;
    switch (columns)
    {
        LLAMINAR_QUERY_COLUMNS(32)
        LLAMINAR_QUERY_COLUMNS(64)
        LLAMINAR_QUERY_COLUMNS(128)
        LLAMINAR_QUERY_COLUMNS(256)
    }
    return false;
#undef LLAMINAR_QUERY_COLUMNS
}

extern "C" bool cudaMoEGroupedImma_queryGateUpKernelResources(
    uint8_t codebook_id,
    llaminar2::cuda::moe::GroupedImmaColumns columns,
    llaminar2::cuda::moe::GroupedImmaGateUpSchedule schedule,
    int *registers_per_thread,
    std::size_t *local_memory_bytes_per_thread,
    std::size_t *static_shared_memory_bytes,
    int *max_threads_per_block,
    int *max_active_blocks_per_sm)
{
    if (!registers_per_thread || !local_memory_bytes_per_thread ||
        !static_shared_memory_bytes || !max_threads_per_block ||
        !max_active_blocks_per_sm ||
        !llaminar2::cuda::moe::validGroupedImmaGateUpSchedule(schedule))
    {
        return false;
    }

    using llaminar2::cuda::moe::GroupedImmaColumns;
    using llaminar2::cuda::moe::GroupedImmaGateUpSchedule;
    const bool paired =
        schedule == GroupedImmaGateUpSchedule::PairedProjections;
    switch (columns)
    {
    case GroupedImmaColumns::Columns32:
        return paired
                   ? queryGroupedImmaGateUpCodebookResources<32, true>(
                         codebook_id, registers_per_thread,
                         local_memory_bytes_per_thread,
                         static_shared_memory_bytes, max_threads_per_block,
                         max_active_blocks_per_sm)
                   : queryGroupedImmaGateUpCodebookResources<32, false>(
                         codebook_id, registers_per_thread,
                         local_memory_bytes_per_thread,
                         static_shared_memory_bytes, max_threads_per_block,
                         max_active_blocks_per_sm);
    case GroupedImmaColumns::Columns64:
        return paired
                   ? queryGroupedImmaGateUpCodebookResources<64, true>(
                         codebook_id, registers_per_thread,
                         local_memory_bytes_per_thread,
                         static_shared_memory_bytes, max_threads_per_block,
                         max_active_blocks_per_sm)
                   : queryGroupedImmaGateUpCodebookResources<64, false>(
                         codebook_id, registers_per_thread,
                         local_memory_bytes_per_thread,
                         static_shared_memory_bytes, max_threads_per_block,
                         max_active_blocks_per_sm);
    case GroupedImmaColumns::Columns128:
        return paired
                   ? queryGroupedImmaGateUpCodebookResources<128, true>(
                         codebook_id, registers_per_thread,
                         local_memory_bytes_per_thread,
                         static_shared_memory_bytes, max_threads_per_block,
                         max_active_blocks_per_sm)
                   : queryGroupedImmaGateUpCodebookResources<128, false>(
                         codebook_id, registers_per_thread,
                         local_memory_bytes_per_thread,
                         static_shared_memory_bytes, max_threads_per_block,
                         max_active_blocks_per_sm);
    case GroupedImmaColumns::Columns256:
        return false;
    }
    return false;
}
