#include "CPUNativeQuantisedPackedWeightsSIMD.h"
/**
 * @file CPUNativeQuantisedGemv.h
 * @brief Architecture-dispatched CPU projections over canonical interleaved weights.
 *
 * AArch64 uses CPUNativeNEONGemv.h with the shared invocation contract and
 * original-coordinate native row tiles. The remaining implementation below is
 * the existing x86 AVX2/AVX512 backend; ISA selection never crosses architectures.
 *
 * ## Packed VNNI Path (all deferred formats: Q4_0, IQ4_NL, Q4_1, Q8_0, Q5_0, Q5_1)
 *
 * Activations are quantized FP32→Q8_1, weights are pre-packed into VNNI
 * interleaved order. Inner loop uses vpdpbusd (INT8 dot product).
 *
 * Entry points:
 *   - gemv_native_quantised()           — quantize FP32→Q8_1 + dispatch to packed VNNI GEMV
 *
 * ## Packed VNNI Architecture
 *
 * The weight packer stores native payload bytes (Q4_0 nibbles, IQ4_NL nibbles)
 * in VNNI-interleaved order at pack time:
 *   native_interleaved: [N_chunks][bpr][4 groups][4 ZMMs][64 bytes]
 *
 * Each 64-byte ZMM holds 16 columns × 4 consecutive native bytes.
 * Total weight memory = native payload size (zero expansion).
 *
 * At runtime, AVX-512 vpshufb decodes 4-bit nibbles to signed INT8 directly
 * in VNNI lane order. This gives native-size bandwidth (0.5 byte/element
 * for Q4_0) with vectorized VNNI accumulation — matching the GPU approach.
 *
 * ## Inner Loop (64 columns per N-chunk, 32 K-elements per block)
 *
 * Per K-block:
 *   4 groups × (4 ZMM loads + 8 vpshufb + 8 vpdpbusd) = 16 loads + 32 decode + 32 VNNI
 *   Memory traffic: 1024 bytes (native size — half of pre-decoded INT8)
 *
 * Post-K-block:
 *   4 comp loads + 4 mullo + 4 sub (bias correction)
 *   4 scale loads + 4 mul + 4 fmadd (FP32 accumulation)
 *
 * Nibble and compensation-free signed-Q8 VNNI dots consume unchanged signed activations and unsigned
 * weights. The weight zero point is removed from the completed integer dot
 * via the activation sum, without changing the FP contribution or partition tree.
 * Native five-bit ordered pairs with unsigned coefficients retain a zero point of zero.
 * Fused prefix/LUT stack storage initializes only admitted live descriptors;
 * inactive fixed-capacity slots never enter searches or microkernel arguments.
 * Execution plans likewise default-construct only live projections in caller-owned
 * stack backing; the public full-value plan retains its default/copy contract.
 * Ordinary-prefill ordered pair jobs may retain up to four adjacent row pairs on one
 * worker for the same prepared N panel, without changing either pair kernel.
 * GPU-aligned fused row pairs use the bounded ordered nibble kernel for all
 * eligible prepared nibble encodings. Decoder, original scale factors and
 * asymmetry remain tensor-owned; pair dots merge independent exact integer
 * half-block chains before integer centering and the FP contribution.
 * Fixed K partitions and their FP32 fold do not
 * depend on the physical row or column tile.
 * Resolved WideRows three-row nibble tiles retain two sixteen-column segments
 * and the ordered fold directly; policy selection and two-row kernels stay separate.
 *
 * ## Cache-Aware Tiling
 *
 * Uses NativeQuantisedTileConfig (from CPUNativeQuantisedTileConfig.h) to select
 * N-block size based on detected L1/L2/L3 and shape category.
 * Query work borrows original request intervals before OpenMP; inactive rows
 * never enter activation conversion, packed products, ordered reductions or
 * epilogues. Physical M and each original row address remain unchanged.
 * The scalar Q6 diagnostic also retains the production paths' explicit rounding
 * boundaries so it can check original source factors without introducing FMA drift.
 * Scalar diagnostics reconstruct one native block from that same storage;
 * they do not require a second persistent source-order payload matrix.
 */

#pragma once

#include "CPUNativeQuantisedTileConfig.h"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include "CPUNativeNEONGemv.h"
#else

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <compare>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <omp.h>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

#include "CPUNativeQuantisedDecode.h"
#include "kernels/common/ProjectionRowWork.h"
#include "CPUProjectionRowGrid.h"
#include "CPUProjectionQ8Publication.h"
#include "CPUProjectionStorageProof.h"
#include "CPUNativeQuantisedExecutionContract.h"
#include "CPUNativeQuantisedContributionContract.h"
#include "CPUNativeQuantisedFP16.h"
#include "CPUNativeOrderedKTile.h"
#include "CPUNativeQuantisedWeightPacker.h"
#include "CPUNativeQuantisedScalarReference.h"
#include "CPUNativeQuantisedPrefillSchedule.h"
#include "CPUNativeQuantisedExecutionExactPolicy.h"
#include "CPUNativeQuantisedExecutionExactGenerated.inc"
#include "execution/moe/DeviceMoERuntimeABI.h"
#include "kernels/cpu/CPUInvocationWorkspace.h"
#include "kernels/cpu/primitives/GPUAlignedExpertQ8Primitives.h"
#include "kernels/cpu/primitives/SwiGLUPrimitives.h"
#include "tensors/AlignedVector.h"
#include "tensors/BlockStructures.h"
#include "tensors/SIMDHelpers.h"
#include "utils/CPUFeatures.h"
#include "utils/OpenMPUtils.h"
#include "utils/PerfStatsCollector.h"

// AVX2 GEMV/GEMM kernels (same packed weight format, uses emulated VNNI)
#include "CPUNativeAVX2Gemv.h"
#include "CPUNativeQuantisedAVX512CachePlan.h"
#include "CPUNativeX86PackedPrefill.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedPolicyLookup.h"

namespace llaminar2::cpu::native_quantised
{

    // =========================================================================
    // ISA dispatch enum for runtime-selectable GEMV/GEMM paths
    // =========================================================================
    //
    // Both AVX512 and AVX2 paths are always compiled (no #ifdef gates around
    // the dispatch logic). Tests can force either path on AVX512 hardware for
    // parity comparison. AUTO selects the best available at runtime.
    // =========================================================================


    /**
     * @brief Test whether a grouped policy requires serial M=1 full-K arithmetic.
     *
     * The prefill-style candidates reuse packed weights across rows while each
     * row still traverses K in serial order. They are valid only when serial
     * M=1 itself owns one K tile. Long-K domains must retain the independently
     * reduced Pairwise/WideRows K-partition kernels.
     */
    inline bool verifierRowsPolicyRequiresFullK(VerifierRowsPolicy policy)
    {
        switch (policy)
        {
        case VerifierRowsPolicy::FullKRowChunkGrid:
        case VerifierRowsPolicy::FullKTwoRowNbc1:
        case VerifierRowsPolicy::FullKTwoRowNbc2:
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc1:
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc2:
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc4:
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc8:
            return true;
        case VerifierRowsPolicy::Auto:
        case VerifierRowsPolicy::Pairwise:
        case VerifierRowsPolicy::WideRows:
        case VerifierRowsPolicy::OrderedThreeRows:
            return false;
        }
        return false;
    }

    /** Return true for the N-major two-row full-K candidate family. */
    inline bool verifierRowsPolicyUsesFullKNMajor(VerifierRowsPolicy policy)
    {
        return policy == VerifierRowsPolicy::FullKTwoRowNbc1 ||
               policy == VerifierRowsPolicy::FullKTwoRowNbc2;
    }

    /** Return true for the Cartesian row-pair/N-block full-K family. */
    inline bool verifierRowsPolicyUsesFullKPairGrid(VerifierRowsPolicy policy)
    {
        switch (policy)
        {
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc1:
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc2:
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc4:
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc8:
            return true;
        case VerifierRowsPolicy::Auto:
        case VerifierRowsPolicy::Pairwise:
        case VerifierRowsPolicy::WideRows:
        case VerifierRowsPolicy::OrderedThreeRows:
        case VerifierRowsPolicy::FullKRowChunkGrid:
        case VerifierRowsPolicy::FullKTwoRowNbc1:
        case VerifierRowsPolicy::FullKTwoRowNbc2:
            return false;
        }
        return false;
    }

    /**
     * @brief Return an explicit full-K N-block width or the ambient width.
     */
    inline int verifierRowsPolicyNBlockChunks(
        VerifierRowsPolicy policy,
        int ambient_n_block_chunks)
    {
        switch (policy)
        {
        case VerifierRowsPolicy::FullKTwoRowNbc1:
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc1:
            return 1;
        case VerifierRowsPolicy::FullKTwoRowNbc2:
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc2:
            return 2;
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc4:
            return 4;
        case VerifierRowsPolicy::FullKTwoRowPairGridNbc8:
            return 8;
        case VerifierRowsPolicy::Auto:
        case VerifierRowsPolicy::Pairwise:
        case VerifierRowsPolicy::WideRows:
        case VerifierRowsPolicy::OrderedThreeRows:
        case VerifierRowsPolicy::FullKRowChunkGrid:
            return ambient_n_block_chunks;
        }
        return ambient_n_block_chunks;
    }

    /**
     * @brief Test whether a physical grouped policy supports this runtime.
     *
     * This is a launchability predicate, not a policy selector. An explicit
     * policy that returns false must be rejected before launch; substituting a
     * different grouped implementation would let timing evidence and runtime
     * dispatch claim an arithmetic schedule that did not execute.
     *
     * @param policy Physical grouped schedule selected by policy dispatch.
     * @param use_avx512 Whether the active runtime ISA is AVX-512.
     * @param M Number of grouped rows in this invocation.
     * @param serial_k_tiles K partitions selected by production serial M=1.
     * @return True exactly when @p policy can execute this runtime geometry.
     */
    inline bool verifierRowsPolicySupportsRuntime(
        VerifierRowsPolicy policy,
        bool use_avx512,
        int M,
        int serial_k_tiles)
    {
        if (policy == VerifierRowsPolicy::Auto)
            return false;
        if (policy == VerifierRowsPolicy::WideRows)
            return use_avx512 && M >= 3;
        if (policy == VerifierRowsPolicy::OrderedThreeRows)
            return use_avx512 && M >= 3 && serial_k_tiles > 1;
        if (verifierRowsPolicyRequiresFullK(policy))
            return serial_k_tiles <= 1;
        return true;
    }

    /**
     * @brief Select the certified grouped schedule for serial-K-part prefill.
     *
     * Serial-K-part prefill is a narrower policy surface than the general MTP
     * verifier selector: full-K candidates are structurally ineligible, and
     * every row must reproduce the independent M=1 K-part reduction tree. The
     * all-codebook production-shape sweep certifies the four-row AVX-512 tile
     * whenever at least three rows can share decoded weights. M=2 and AVX2 use
     * the two-row Pairwise tile, which is their only forceable implementation.
     * Keeping this rule typed prevents a general full-K policy table from being
     * consulted for an arithmetic regime it does not own.
     *
     * @param use_avx512 Whether the exact launch uses native AVX-512 VNNI.
     * @param rows Number of grouped rows in the prefill transaction.
     * @return The physical Pairwise or WideRows schedule to execute.
     */
    inline VerifierRowsPolicy selectSerialKPartPrefillRowsPolicy(
        bool use_avx512,
        int rows)
    {
        if (rows < 2)
        {
            throw std::invalid_argument(
                "Serial-K-part prefill policy requires at least two rows");
        }
        return use_avx512 && rows >= 3
                   ? VerifierRowsPolicy::WideRows
                   : VerifierRowsPolicy::Pairwise;
    }

    /**
     * @brief Canonicalize an N-grid policy to its unique physical route.
     *
     * A nominal N-block width wider than the complete N inventory produces the
     * same launch grid as a narrower width. Canonicalizing that geometry keeps
     * duplicate labels out of telemetry without changing the selected kernel,
     * row tile, K arithmetic, or output bytes. Unsupported ISA, M, and K-tile
     * combinations are rejected separately and are never canonicalized here.
     */
    inline VerifierRowsPolicy normalizeVerifierRowsPolicy(
        VerifierRowsPolicy policy,
        int n_chunks,
        bool use_avx512,
        int M)
    {
        (void)use_avx512;
        (void)M;
        if (policy == VerifierRowsPolicy::FullKTwoRowNbc2 && n_chunks <= 1)
            return VerifierRowsPolicy::FullKTwoRowNbc1;
        if (verifierRowsPolicyUsesFullKPairGrid(policy))
        {
            const int width = verifierRowsPolicyNBlockChunks(policy, 1);
            if (n_chunks <= 1)
                return VerifierRowsPolicy::FullKTwoRowPairGridNbc1;
            if (width >= n_chunks && n_chunks <= 2)
                return VerifierRowsPolicy::FullKTwoRowPairGridNbc2;
            if (width >= n_chunks && n_chunks <= 4)
                return VerifierRowsPolicy::FullKTwoRowPairGridNbc4;
            if (width >= n_chunks && n_chunks <= 8)
                return VerifierRowsPolicy::FullKTwoRowPairGridNbc8;
        }
        return policy;
    }

    /**
     * @brief Resolve the serial-row reduction tree for one prepared matrix.
     *
     * Backend-native matrices retain the cache/topology-derived CPU schedule.
     * GPU-aligned experts replace only its arithmetic K partition count with the
     * immutable CPU/CUDA/ROCm contract; N task width and ISA selection remain
     * CPU economy decisions and cannot change a dot-product parenthesization.
     *
     * @param packed Prepared matrix carrying its typed ownership policy.
     * @param policy_n Serial-equivalent output width used for task geometry.
     * @param K Logical reduction width.
     * @param num_threads Positive ambient OpenMP worker count.
     * @return Complete serial-row tile configuration.
     */
    inline NativeQuantisedTileConfig serialTileConfigForPackedMatrix(
        const CPUNativeQuantisedPackedWeights &packed,
        int policy_n,
        int K,
        int num_threads)
    {
        return serialTileConfigForPreparedProjection(packed.preparedFootprint(),
            packed.codebook_id, packed.numerical_policy, policy_n, K, num_threads,
            CPUExecutionGeometry::local().cache);
    }

    /** @brief Physical grouped-verifier implementation selected for execution. */
    enum class VerifierRowsExecutionRoute
    {
        DecodeFullKRow,
        DecodeKParallelRow,
        GroupedKParallelRowTiles,
        GroupedFullKRowChunkGrid,
        GroupedFullKTwoRowNMajor,
        GroupedFullKWideRows,
        GroupedFullKPairGrid,
    };

    /** @brief Stable telemetry name for a grouped-verifier execution route. */
    inline const char *verifierRowsExecutionRouteName(
        VerifierRowsExecutionRoute route)
    {
        switch (route)
        {
        case VerifierRowsExecutionRoute::DecodeFullKRow:
            return "decode_full_k_row";
        case VerifierRowsExecutionRoute::DecodeKParallelRow:
            return "decode_k_parallel_row";
        case VerifierRowsExecutionRoute::GroupedKParallelRowTiles:
            return "grouped_k_parallel_row_tiles";
        case VerifierRowsExecutionRoute::GroupedFullKRowChunkGrid:
            return "grouped_full_k_row_chunk_grid";
        case VerifierRowsExecutionRoute::GroupedFullKTwoRowNMajor:
            return "grouped_full_k_two_row_n_major";
        case VerifierRowsExecutionRoute::GroupedFullKWideRows:
            return "grouped_full_k_wide_rows";
        case VerifierRowsExecutionRoute::GroupedFullKPairGrid:
            return "grouped_full_k_pair_grid";
        }
        return "invalid";
    }

    /**
     * @brief Exact task-coordinate system used by one physical launch.
     *
     * Policy labels alone are not sufficient launch identity. In particular,
     * an N-major task owns every row tile while a pair-grid task owns only one
     * row tile, and K-partitioned rows add a third K-tile coordinate. Keeping
     * this distinction typed prevents a fused scheduler from flattening
     * unlike grids with the same `(M, N, K)` dimensions.
     */
    enum class VerifierRowsTaskGrid
    {
        NBlockKTile,
        RowNChunk,
        NBlockAllRows,
        RowTileNBlock,
        RowTileNChunkKTile,
    };

    /** @brief Stable telemetry name for a physical verifier task grid. */
    inline const char *verifierRowsTaskGridName(VerifierRowsTaskGrid grid)
    {
        switch (grid)
        {
        case VerifierRowsTaskGrid::NBlockKTile:
            return "n_block_k_tile";
        case VerifierRowsTaskGrid::RowNChunk:
            return "row_n_chunk";
        case VerifierRowsTaskGrid::NBlockAllRows:
            return "n_block_all_rows";
        case VerifierRowsTaskGrid::RowTileNBlock:
            return "row_tile_n_block";
        case VerifierRowsTaskGrid::RowTileNChunkKTile:
            return "row_tile_n_chunk_k_tile";
        }
        return "invalid";
    }

    /** @brief Actual immutable arithmetic/source domain, not a policy override. */
    enum class VerifierRowsScheduleDomain
    {
        General,
        GPUAlignedExpertNibblePrefill,
    };

    /**
     * @brief Complete geometry required to resolve a grouped verifier policy.
     *
     * `physical_n` controls actual task inventory and tail publication.
     * `policy_n` controls geometry aliasing because replicated terminal heads
     * can execute a physical shard while retaining the learned whole-policy
     * geometry. The ambient N-block width comes from the serial-M1 tile
     * configuration; a positive override is reserved for explicitly measured
     * full-K Pairwise/WideRows pair-grid candidates.
     */
    struct VerifierRowsScheduleGeometry
    {
        int rows = 0;
        int physical_n = 0;
        int policy_n = 0;
        int k_tiles = 0;
        int ambient_n_block_chunks = 0;
        bool use_avx512 = false;
        int full_k_n_block_chunks_override = 0;
        VerifierRowsScheduleDomain domain = VerifierRowsScheduleDomain::General;
    };

    /** @brief Fully resolved physical identity for one grouped launch. */
    struct VerifierRowsScheduleResolution
    {
        VerifierRowsPolicy requested = VerifierRowsPolicy::Auto;
        VerifierRowsPolicy effective = VerifierRowsPolicy::Pairwise;
        VerifierRowsExecutionRoute route =
            VerifierRowsExecutionRoute::GroupedFullKPairGrid;
        VerifierRowsTaskGrid task_grid =
            VerifierRowsTaskGrid::RowTileNBlock;
        int physical_row_tile = 0;
        int ambient_n_block_chunks = 0;
        int n_block_chunks = 0;
        int n_chunks = 0;
        int n_blocks = 0;
        int64_t producer_tasks = 0;
        int64_t reduction_tasks = 0;

        /** Return true when this launch owns independent K partials. */
        bool usesKPartitions() const
        {
            return route ==
                   VerifierRowsExecutionRoute::GroupedKParallelRowTiles;
        }
    };

    /**
     * @brief Resolve a nominal grouped policy to one exact physical schedule.
     *
     * This function is the authority for grouped launch identity. It rejects
     * unsupported ISA/M/K combinations and explicit aliases before any kernel
     * runs, then derives the same task counts used by the direct launcher,
     * layer-global fused scheduler, PerfStats, and corpus authentication.
     * There is no replacement policy or serial-row fallback on an invalid
     * request.
     *
     * @param requested Caller-visible policy (`Auto` for production dispatch).
     * @param selected Concrete generated or explicitly forced policy.
     * @param geometry Runtime geometry and serial-M1 schedule inputs.
     * @return Canonical physical route and task-grid identity.
     * @throws std::invalid_argument for every unsupported or aliased request.
     */
    inline VerifierRowsScheduleResolution resolveVerifierRowsSchedule(
        VerifierRowsPolicy requested,
        VerifierRowsPolicy selected,
        const VerifierRowsScheduleGeometry &geometry)
    {
        if (selected == VerifierRowsPolicy::Auto)
        {
            throw std::invalid_argument(
                "CPU grouped verifier schedule resolution requires a "
                "concrete selected policy");
        }
        if (requested != VerifierRowsPolicy::Auto && requested != selected)
        {
            throw std::invalid_argument(
                "CPU grouped verifier requested and selected policies differ");
        }
        if (geometry.rows < 2 || geometry.physical_n <= 0 ||
            geometry.policy_n <= 0 || geometry.k_tiles < 0 ||
            geometry.ambient_n_block_chunks <= 0 ||
            geometry.full_k_n_block_chunks_override < 0)
        {
            throw std::invalid_argument(
                "CPU grouped verifier schedule geometry is invalid");
        }
        if (!verifierRowsPolicySupportsRuntime(
                selected,
                geometry.use_avx512,
                geometry.rows,
                geometry.k_tiles))
        {
            throw std::invalid_argument(
                "CPU grouped verifier selected policy is unsupported for "
                "the runtime ISA/M/K geometry");
        }

        if (selected == VerifierRowsPolicy::OrderedThreeRows &&
            geometry.domain != VerifierRowsScheduleDomain::GPUAlignedExpertNibblePrefill)
            throw std::invalid_argument("OrderedThreeRows requires the original GPU-aligned nibble Prefill domain");

        const int policy_n_chunks = (geometry.policy_n + 63) / 64;
        const VerifierRowsPolicy effective = normalizeVerifierRowsPolicy(
            selected,
            policy_n_chunks,
            geometry.use_avx512,
            geometry.rows);
        if (requested != VerifierRowsPolicy::Auto && effective != selected)
        {
            throw std::invalid_argument(
                "Explicit CPU grouped verifier policy aliases a different "
                "physical N-grid for this geometry");
        }

        const bool k_partitioned =
            nativeQuantisedUsesKPartitions(geometry.k_tiles);
        if (geometry.full_k_n_block_chunks_override > 0)
        {
            if (k_partitioned)
            {
                throw std::invalid_argument(
                    "CPU grouped verifier full-K N-block override cannot "
                    "replace a serial-M1 K-partition schedule");
            }
            if (effective != VerifierRowsPolicy::Pairwise &&
                effective != VerifierRowsPolicy::WideRows)
            {
                throw std::invalid_argument(
                    "CPU grouped verifier N-block override is valid only for "
                    "full-K Pairwise/WideRows pair-grid schedules");
            }
        }

        VerifierRowsScheduleResolution result{
            .requested = requested,
            .effective = effective,
            .ambient_n_block_chunks = geometry.ambient_n_block_chunks,
            .n_chunks = (geometry.physical_n + 63) / 64,
        };
        const int physical_k_tiles = std::max(1, geometry.k_tiles);
        if (k_partitioned)
        {
            result.route =
                VerifierRowsExecutionRoute::GroupedKParallelRowTiles;
            result.task_grid =
                VerifierRowsTaskGrid::RowTileNChunkKTile;
            result.physical_row_tile = effective == VerifierRowsPolicy::OrderedThreeRows ? 3 :
                (effective == VerifierRowsPolicy::WideRows ? 4 : 2);
            result.n_block_chunks = 1;
            result.n_blocks = result.n_chunks;
            const int64_t row_tiles =
                (static_cast<int64_t>(geometry.rows) +
                 result.physical_row_tile - 1) /
                result.physical_row_tile;
            result.producer_tasks =
                row_tiles * result.n_chunks * physical_k_tiles;
            result.reduction_tasks =
                static_cast<int64_t>(geometry.rows) * result.n_chunks;
            return result;
        }

        if (effective == VerifierRowsPolicy::FullKRowChunkGrid)
        {
            result.route =
                VerifierRowsExecutionRoute::GroupedFullKRowChunkGrid;
            result.task_grid = VerifierRowsTaskGrid::RowNChunk;
            result.physical_row_tile = 1;
            result.n_block_chunks = 1;
            result.n_blocks = result.n_chunks;
            result.producer_tasks =
                static_cast<int64_t>(geometry.rows) * result.n_chunks;
            return result;
        }

        if (verifierRowsPolicyUsesFullKNMajor(effective))
        {
            result.route =
                VerifierRowsExecutionRoute::GroupedFullKTwoRowNMajor;
            result.task_grid = VerifierRowsTaskGrid::NBlockAllRows;
            result.physical_row_tile = 2;
            result.n_block_chunks = verifierRowsPolicyNBlockChunks(
                effective, geometry.ambient_n_block_chunks);
            result.n_blocks =
                (result.n_chunks + result.n_block_chunks - 1) /
                result.n_block_chunks;
            result.producer_tasks = result.n_blocks;
            return result;
        }

        result.route = effective == VerifierRowsPolicy::WideRows
                           ? VerifierRowsExecutionRoute::GroupedFullKWideRows
                           : VerifierRowsExecutionRoute::GroupedFullKPairGrid;
        result.task_grid = VerifierRowsTaskGrid::RowTileNBlock;
        result.physical_row_tile =
            effective == VerifierRowsPolicy::WideRows ? 4 : 2;
        result.n_block_chunks =
            geometry.full_k_n_block_chunks_override > 0
                ? geometry.full_k_n_block_chunks_override
                : verifierRowsPolicyNBlockChunks(
                      effective, geometry.ambient_n_block_chunks);
        result.n_blocks =
            (result.n_chunks + result.n_block_chunks - 1) /
            result.n_block_chunks;
        const int64_t row_tiles =
            (static_cast<int64_t>(geometry.rows) +
             result.physical_row_tile - 1) /
            result.physical_row_tile;
        result.producer_tasks = row_tiles * result.n_blocks;
        return result;
    }

    /**
     * @brief Convert the generated grouped-policy ABI to the runtime enum.
     *
     * The checked-in generated include may temporarily predate a newly
     * admitted candidate family while its replacement corpus is being
     * measured and certified. Decode the stable generated ordinal instead of
     * naming every generated enumerator here, allowing that transaction to
     * compile without weakening validation of unknown policy bytes.
     *
     * @param policy Policy byte returned by the generated selector.
     * @return The corresponding forceable runtime grouped schedule.
     * @throws std::runtime_error if generated data is outside the registered ABI.
     */
    inline VerifierRowsPolicy verifierRowsPolicyFromGenerated(
        generated::CPUNativeQuantisedVerifierRowsPolicy policy)
    {
        switch (static_cast<uint8_t>(policy))
        {
        case 0:
            return VerifierRowsPolicy::Pairwise;
        case 1:
            return VerifierRowsPolicy::WideRows;
        case 2:
            return VerifierRowsPolicy::FullKRowChunkGrid;
        case 3:
            return VerifierRowsPolicy::FullKTwoRowNbc1;
        case 4:
            return VerifierRowsPolicy::FullKTwoRowNbc2;
        case 5:
            return VerifierRowsPolicy::FullKTwoRowPairGridNbc1;
        case 6:
            return VerifierRowsPolicy::FullKTwoRowPairGridNbc2;
        case 7:
            return VerifierRowsPolicy::FullKTwoRowPairGridNbc4;
        case 8:
            return VerifierRowsPolicy::FullKTwoRowPairGridNbc8;
        default:
            throw std::runtime_error(
                "Generated CPU NativeQuantised verifier policy is outside the runtime ABI");
        }
    }


    /**
     * @brief Admitted x86 packed-panel quote of one prepared matrix.
     * @param packed Immutable prepared matrix and its arithmetic policy.
     * @param rows Physical invocation rows.
     * @param policy_n Logical serial output width that selects the K tree.
     * @param workers Admitted (or current) worker count.
     * @return The x86_panel::workspaceFloats quote, evaluating the serial K tree at every narrower width.
     */
    inline size_t nativeQuantisedPackedPanelFloats(
        const CPUNativeQuantisedPackedWeights &packed, int rows, int policy_n, int workers)
    {
        return x86_panel::workspaceFloats(x86_panel::formatFor(packed.encoding, packed.codebook_id),
            activeISALevel() >= ISALevel::AVX512 ? 16 : 8, rows, packed.N, packed.blocks_per_row, workers,
            [&](int width) { return serialTileConfigForPackedMatrix(packed, policy_n, packed.K, width).k_tiles; });
    }

    /**
     * @brief Admitted x86 pooled-panel quote of one prepared member of a batched launch.
     * @param packed Immutable prepared matrix and its arithmetic policy.
     * @param rows Physical member rows (or the declaring stage's row capacity).
     * @param policy_n Logical serial output width that selects the K tree.
     * @param workers Admitted (or current) worker count.
     * @return The x86_panel::pooledWorkspaceFloats quote at every team width up to @p workers.
     */
    inline size_t nativeQuantisedPooledPanelFloats(
        const CPUNativeQuantisedPackedWeights &packed, int rows, int policy_n, int workers)
    {
        return x86_panel::pooledWorkspaceFloats(x86_panel::formatFor(packed.encoding, packed.codebook_id),
            activeISALevel() >= ISALevel::AVX512 ? 16 : 8, rows, packed.blocks_per_row, workers,
            [&](int width) { return serialTileConfigForPackedMatrix(packed, policy_n, packed.K, width).k_tiles; });
    }

    /**
     * @brief Exact ordinary projection slab for the current participant geometry.
     * @param packed Immutable prepared matrix and its arithmetic policy.
     * @param rows Maximum simultaneously live rows.
     * @return Physical partial extent; worker count and logical TP width select
     * the same serial tree used by execution, while physical N sizes storage.
     */
    inline size_t nativeQuantisedProjectionPartialFloats(
        const CPUNativeQuantisedPackedWeights &packed, int rows)
    {
        const int workers = nativeQuantisedInvocationWorkerCount();
        const int policy_n = cpuNativeQuantisedSerialEquivalentPolicyN(packed.N);
        const auto config = serialTileConfigForPackedMatrix(packed, policy_n, packed.K, workers);
        return std::max(cpuProjectionPartialFloats(rows, packed.N, config.k_tiles),
            nativeQuantisedPackedPanelFloats(packed, rows, policy_n, workers));
    }

    /**
     * @brief This prepared member's contribution to the admitted serial/fused slab.
     * @param packed Immutable prepared matrix and its arithmetic policy.
     * @param rows Physical row capacity of the member (or of the declaring stage).
     * @return The maximum of the ordinary partial envelope, the dense packed-panel
     *         quote and the pooled packed-panel quote (from x86_panel::min_pooled_rows
     *         rows), matching CPUProjectionWorkspaceContract's declaration.
     */
    inline size_t nativeQuantisedProjectionPartialEnvelopeFloats(
        const CPUNativeQuantisedPackedWeights &packed, int rows)
    {
        const int workers = nativeQuantisedInvocationWorkerCount();
        const int policy_n = cpuNativeQuantisedSerialEquivalentPolicyN(packed.N);
        const auto config = serialTileConfigForPackedMatrix(packed, policy_n, packed.K, workers);
        const bool wide = activeISALevel() >= ISALevel::AVX512;
        const auto ordinary = cpuProjectionPartialEnvelopeFloats(rows, packed.N, config.k_tiles, workers, wide ? 4 : 2);
        return std::max({ordinary, nativeQuantisedPackedPanelFloats(packed, rows, policy_n, workers),
            nativeQuantisedPooledPanelFloats(packed, rows, policy_n, workers)});
    }

    /** Return the requested N-chunk count for one explicit decode policy. */

    /**
     * @brief Complete runtime geometry needed to resolve one M=1 schedule.
     *
     * `k_tiles` is the frozen serial-M1 K partition selected by
     * `computeTileConfig()`. A value of zero means full-K execution and is
     * therefore one producer tile for task-count purposes. Keeping this state
     * in one typed object prevents the trainer, fused launcher, and ordinary
     * launcher from applying subtly different candidate-identity rules.
     */
    struct DecodeScheduleGeometry
    {
        int n = 0;       ///< Logical output columns used by policy dispatch.
        int k = 0;       ///< Logical reduction width in scalar elements.
        int k_tiles = 0; ///< Frozen serial K tiles; zero denotes full K.
        int threads = 0; ///< Positive OpenMP team width for this invocation.
    };

    /**
     * @brief Result of resolving a nominal schedule against runtime geometry.
     */
    struct DecodeScheduleResolution
    {
        DecodeSchedulePolicy requested = DecodeSchedulePolicy::Nbc1;
        DecodeSchedulePolicy effective = DecodeSchedulePolicy::Nbc1;
        int n_chunks = 0;
        int n_block_chunks = 1;
        std::int64_t producer_tasks = 0;
        int target_tasks = 1;

        /**
         * @brief Return whether the request names this exact physical launch.
         *
         * Evidence gathering times only exact physical identities. A nominal
         * schedule that resolves to another width remains total for generated
         * dispatch, but must not be measured and labelled as a duplicate
         * candidate.
         */
        bool isExactPhysicalIdentity() const noexcept
        {
            return requested == effective;
        }
    };

    /**
     * @brief Largest matrix allowed to trade team coverage for task overhead.
     *
     * The sealed AVX2 and AVX-512 corpora found legitimate underfilled winners
     * only through 24,035,328 `N*K` elements. Rounding that measured crossover
     * upward to 32 Mi elements preserves those small/cache-resident wins while
     * making gross underfill impossible for long-running model projections.
     * This is a schedule-admissibility boundary, not a timing timeout.
     */
    inline constexpr std::int64_t
        kDecodeScheduleUnderfillCrossoverElements = 32LL * 1024LL * 1024LL;

    /** Return the next narrower explicit M=1 ownership schedule. */
    inline DecodeSchedulePolicy narrowerDecodeSchedulePolicy(
        DecodeSchedulePolicy policy)
    {
        switch (policy)
        {
        case DecodeSchedulePolicy::Nbc16:
            return DecodeSchedulePolicy::Nbc8;
        case DecodeSchedulePolicy::Nbc8:
            return DecodeSchedulePolicy::Nbc4;
        case DecodeSchedulePolicy::Nbc4:
            return DecodeSchedulePolicy::Nbc2;
        case DecodeSchedulePolicy::Nbc2:
        case DecodeSchedulePolicy::Nbc1:
            return DecodeSchedulePolicy::Nbc1;
        case DecodeSchedulePolicy::Auto:
        case DecodeSchedulePolicy::FrozenSerialOracle:
            break;
        }
        throw std::invalid_argument(
            "Only an explicit CPU NativeQuantised decode schedule can be narrowed");
    }

    /**
     * @brief Resolve one nominal policy to its unique economical physical grid.
     *
     * Resolution first removes widths that alias because the output has fewer
     * 64-column chunks than the request. For matrices above the measured
     * underfill crossover, it then narrows a coarse schedule until its
     * `(N block, K tile)` producer grid exposes every useful worker that NBC1
     * could expose. This preserves small-work scheduling wins, K-parallel
     * producer grids, and totality while preventing a generated or explicit
     * nominal policy from serializing a large projection onto a fraction of
     * the available cores.
     *
     * @param policy Explicit nominal schedule to resolve.
     * @param geometry Complete logical geometry and OpenMP team identity.
     * @return The physical schedule and task-count evidence.
     * @throws std::invalid_argument for Auto/oracle policies or non-positive
     *         geometry.
     */
    inline DecodeScheduleResolution resolveDecodeSchedulePolicy(
        DecodeSchedulePolicy policy,
        const DecodeScheduleGeometry &geometry)
    {
        if (policy == DecodeSchedulePolicy::Auto ||
            policy == DecodeSchedulePolicy::FrozenSerialOracle)
        {
            throw std::invalid_argument(
                "CPU NativeQuantised decode resolution requires an explicit schedule");
        }
        if (geometry.n <= 0 || geometry.k <= 0 || geometry.k_tiles < 0 ||
            geometry.threads <= 0)
        {
            throw std::invalid_argument(
                "CPU NativeQuantised decode schedule requires positive N, K, and "
                "threads plus a non-negative K-tile count");
        }

        const std::int64_t n_chunks =
            (static_cast<std::int64_t>(geometry.n) + 63) / 64;
        DecodeSchedulePolicy effective = policy;
        if (n_chunks <= 1)
            effective = DecodeSchedulePolicy::Nbc1;
        else if (decodeScheduleNBlockChunks(effective) >= n_chunks)
        {
            if (n_chunks <= 2)
                effective = DecodeSchedulePolicy::Nbc2;
            else if (n_chunks <= 4)
                effective = DecodeSchedulePolicy::Nbc4;
            else if (n_chunks <= 8)
                effective = DecodeSchedulePolicy::Nbc8;
            else
                effective = DecodeSchedulePolicy::Nbc16;
        }

        const std::int64_t physical_k_tiles =
            std::max<std::int64_t>(1, geometry.k_tiles);
        const std::int64_t maximum_tasks = n_chunks * physical_k_tiles;
        const int target_tasks = static_cast<int>(
            std::min<std::int64_t>(geometry.threads, maximum_tasks));
        const std::int64_t matrix_elements =
            static_cast<std::int64_t>(geometry.n) * geometry.k;

        auto producer_task_count = [&](DecodeSchedulePolicy candidate)
        {
            const std::int64_t width = decodeScheduleNBlockChunks(candidate);
            return ((n_chunks + width - 1) / width) * physical_k_tiles;
        };

        if (matrix_elements > kDecodeScheduleUnderfillCrossoverElements)
        {
            while (producer_task_count(effective) < target_tasks &&
                   effective != DecodeSchedulePolicy::Nbc1)
            {
                effective = narrowerDecodeSchedulePolicy(effective);
            }
        }

        return DecodeScheduleResolution{
            .requested = policy,
            .effective = effective,
            .n_chunks = static_cast<int>(n_chunks),
            .n_block_chunks = decodeScheduleNBlockChunks(effective),
            .producer_tasks = producer_task_count(effective),
            .target_tasks = target_tasks,
        };
    }

    /** Map one generated policy value to the forceable runtime enum. */
    inline DecodeSchedulePolicy decodeSchedulePolicyFromGenerated(
        generated::CPUNativeQuantisedDecodePolicy policy)
    {
        switch (policy)
        {
        case generated::CPUNativeQuantisedDecodePolicy::Nbc1:
            return DecodeSchedulePolicy::Nbc1;
        case generated::CPUNativeQuantisedDecodePolicy::Nbc2:
            return DecodeSchedulePolicy::Nbc2;
        case generated::CPUNativeQuantisedDecodePolicy::Nbc4:
            return DecodeSchedulePolicy::Nbc4;
        case generated::CPUNativeQuantisedDecodePolicy::Nbc8:
            return DecodeSchedulePolicy::Nbc8;
        case generated::CPUNativeQuantisedDecodePolicy::Nbc16:
            return DecodeSchedulePolicy::Nbc16;
        }
        throw std::runtime_error(
            "Generated CPU NativeQuantised decode policy is outside the runtime ABI");
    }

    /**
     * @brief Resolve one learned nominal width to its physical launch schedule.
     *
     * Generic trees learn candidate families from measured geometries.  A
     * family wider than a new geometry's complete N-chunk inventory aliases
     * the smallest power-of-two schedule that owns that inventory.  Resolve
     * that geometry-dependent identity at the generated-policy boundary so
     * every production `Auto` result is directly forceable by the kernel.
     *
     * @param policy Nominal candidate emitted by the generated generic tree.
     * @param geometry Complete runtime schedule geometry.
     * @return The unique physical schedule for this candidate and geometry.
     */
    inline DecodeSchedulePolicy resolveGeneratedDecodeSchedulePolicy(
        generated::CPUNativeQuantisedDecodePolicy policy,
        const DecodeScheduleGeometry &geometry)
    {
        return resolveDecodeSchedulePolicy(
                   decodeSchedulePolicyFromGenerated(policy), geometry)
            .effective;
    }

    /**
     * @brief Resolve the sealed CPU M=1 schedule for a physical launch.
     *
     * @param packed Prepared weights whose execution codebook owns the domain.
     * @param N Output width.
     * @param K Input width.
     * @param use_avx512 Whether this invocation selected AVX512 kernels.
     * @param use_avx2 Whether this invocation selected AVX2 kernels.
     * @param serial_kpart Whether frozen serial arithmetic has multiple K tiles.
     * @param serial_k_tiles Exact frozen K-tile count for producer-grid policy.
     * @return A forceable N-chunk schedule backed by certified evidence.
     * @throws std::runtime_error when no certified total policy is installed.
     */
    inline DecodeSchedulePolicy selectDecodeSchedulePolicy(
        const CPUNativeQuantisedPackedWeights &packed,
        int N,
        int K,
        bool use_avx512,
        bool use_avx2,
        bool serial_kpart,
        int serial_k_tiles)
    {
        if constexpr (!LLAMINAR_CPU_NATIVE_QUANTISED_DECODE_POLICY_CERTIFIED)
        {
            throw std::runtime_error(
                "CPU NativeQuantised M=1 Auto dispatch requires a sealed-certified "
                "generated decode policy");
        }

#if LLAMINAR_COMPILED_WITH_AVX512
        constexpr auto build_isa =
            generated::CPUNativeQuantisedDecodeBuildISA::AVX512;
#else
        constexpr auto build_isa =
            generated::CPUNativeQuantisedDecodeBuildISA::AVX2;
#endif
        generated::CPUNativeQuantisedDecodeRuntimeISA runtime_isa{};
        if (use_avx512)
            runtime_isa = generated::CPUNativeQuantisedDecodeRuntimeISA::AVX512;
        else if (use_avx2)
            runtime_isa = generated::CPUNativeQuantisedDecodeRuntimeISA::AVX2;
        else
            throw std::runtime_error(
                "CPU NativeQuantised M=1 decode requires AVX2 or AVX512");

        generated::CPUNativeQuantisedDecodePolicy generated_policy{};
        if (generated::selectCPUNativeQuantisedDecodeGeneratedPolicy(
                build_isa,
                runtime_isa,
                nativeQuantisedInvocationWorkerCount(),
                // MXFP4 shares IQ4_NL's nibble-LUT encoding and therefore its schedule evidence.
                nativeQuantisedPolicyCodebook(packed.codebook_id),
                N,
                K,
                serial_kpart,
                serial_k_tiles,
                generated_policy))
        {
            return resolveGeneratedDecodeSchedulePolicy(
                generated_policy,
                DecodeScheduleGeometry{
                    .n = N,
                    .k = K,
                    .k_tiles = serial_k_tiles,
                    .threads = nativeQuantisedInvocationWorkerCount(),
                });
        }
        throw std::runtime_error(
            std::string("No certified CPU NativeQuantised M=1 decode policy for build=") +
            compiledNativeQuantisedBuildISAName() +
            " runtime=" + (use_avx512 ? "AVX512" : "AVX2") +
            " threads=" + std::to_string(nativeQuantisedInvocationWorkerCount()) +
            " codebook=" + std::to_string(packed.codebook_id) +
            " N=" + std::to_string(N) +
            " K=" + std::to_string(K) +
            " serial_kpart=" + (serial_kpart ? "true" : "false"));
    }

    /**
     * @brief One immutable grouped-policy lookup cached by the caller thread.
     *
     * Generated policy publication is immutable for the lifetime of a binary,
     * but OpenMP thread count, effective runtime ISA, and serial K partition
     * remain part of the certified dispatch identity. Keeping those dimensions
     * beside the packed geometry key prevents tests or applications that
     * intentionally change a runtime regime from reusing a decision certified
     * for another regime.
     */
    struct VerifierRowsPolicyGeometryKey
    {
        uint8_t codebook = 0;
        int rows = 0;
        int n = 0;
        int k = 0;

        /** @brief Compare full runtime dimensions, never truncated overlay bits. */
        bool operator==(const VerifierRowsPolicyGeometryKey &) const = default;
    };

    /** @brief Thread-local decision authenticated against the complete geometry. */
    struct VerifierRowsPolicyCacheEntry
    {
        VerifierRowsPolicyGeometryKey geometry_key{};
        int threads = 0;
        int k_tiles = 0;
        generated::CPUNativeQuantisedRuntimeISA runtime_isa =
            generated::CPUNativeQuantisedRuntimeISA::AVX2;
        VerifierRowsPolicy policy = VerifierRowsPolicy::Pairwise;
        bool valid = false;

        /** Return true only for the complete certified runtime identity. */
        bool matches(
            const VerifierRowsPolicyGeometryKey &expected_geometry_key,
            int expected_threads,
            int expected_k_tiles,
            generated::CPUNativeQuantisedRuntimeISA expected_runtime_isa) const
        {
            return valid && geometry_key == expected_geometry_key &&
                   threads == expected_threads &&
                   k_tiles == expected_k_tiles &&
                   runtime_isa == expected_runtime_isa;
        }
    };

    /**
     * @brief Hash one grouped-policy identity into the allocation-free cache.
     */
    inline size_t verifierRowsPolicyCacheIndex(
        const VerifierRowsPolicyGeometryKey &geometry,
        int threads,
        int k_tiles,
        generated::CPUNativeQuantisedRuntimeISA runtime_isa)
    {
        /*
         * The generated overlay key is only a cheap hash here: its eight-bit
         * M field cannot authenticate runtime prefill rows. Full dimensions
         * above decide equality, so hash collisions only evict a cache entry.
         * Fold high row bits too, keeping neighboring large-prefill geometries
         * useful without allocation or a general-purpose hash table.
         */
        const uint64_t geometry_key =
            generated::packCPUNativeQuantisedVerifierRowsPolicyKey(
                geometry.codebook, geometry.rows, geometry.n, geometry.k);
        const uint64_t folded =
            geometry_key ^ (geometry_key >> 24) ^ (geometry_key >> 48) ^
            (geometry_key >> 56) ^
            (static_cast<uint64_t>(static_cast<uint32_t>(geometry.rows)) >> 8) ^
            (static_cast<uint64_t>(static_cast<uint32_t>(threads)) << 1) ^
            (static_cast<uint64_t>(static_cast<uint32_t>(k_tiles)) << 9) ^
            (static_cast<uint64_t>(runtime_isa) << 7);
        return static_cast<size_t>(folded & 255ULL);
    }

    /**
     * @brief Resolve grouped policy for an already-known runtime context.
     *
     * The grouped launcher has already resolved its effective ISA and OpenMP
     * team size before selecting a physical row schedule. Accepting that
     * context avoids repeating runtime probes in the hot path. A one-entry MRU
     * serves the normal graph-replay case in which the same tensor geometry and
     * M recur on every token. A 256-entry direct-mapped table retains nearby M,
     * codebook, and geometry variants without allocation, locking, or mutable
     * state in the shared packed-weight object.
     *
     * The cache is thread-local because multiple inference requests may read
     * one packed tensor concurrently. Generated policy data is immutable, so a
     * cache hit is exactly equivalent to rerunning the generated selector.
     */
    inline VerifierRowsPolicy selectVerifierRowsPolicy(
        const CPUNativeQuantisedPackedWeights &packed,
        int M,
        int N,
        int K,
        ISALevel effective_isa,
        int threads,
        int serial_k_tiles)
    {
        if (M < 2)
            throw std::invalid_argument(
                "CPU NativeQuantised grouped verifier policy requires M >= 2");
        if (threads <= 0)
            throw std::invalid_argument(
                "CPU NativeQuantised grouped verifier policy requires a positive thread count");
        if (serial_k_tiles < 0)
            throw std::invalid_argument(
                "CPU NativeQuantised grouped verifier policy requires non-negative K tiles");

        /*
         * The kernel inventory is physical-row-tile based, not speculative
         * depth specialized. Generated evidence chooses among K-partition and
         * full-K grouped schedules because task count, weight reuse, and tail
         * composition affect economy. Every result must still resolve to one
         * registered physical policy before the cache may publish it.
         */
        generated::CPUNativeQuantisedVerifierRowsPolicy generated_policy{};
#if LLAMINAR_COMPILED_WITH_AVX512
        constexpr auto build_isa =
            generated::CPUNativeQuantisedBuildISA::AVX512;
#else
        constexpr auto build_isa =
            generated::CPUNativeQuantisedBuildISA::AVX2;
#endif
        generated::CPUNativeQuantisedRuntimeISA runtime_isa{};
        switch (effective_isa)
        {
        case ISALevel::AVX512:
            runtime_isa = generated::CPUNativeQuantisedRuntimeISA::AVX512;
            break;
        case ISALevel::AVX2:
            runtime_isa = generated::CPUNativeQuantisedRuntimeISA::AVX2;
            break;
        case ISALevel::Scalar:
        default:
            throw std::runtime_error(
                "CPU NativeQuantised verifier rows require AVX2 or AVX512");
        }

        const VerifierRowsPolicyGeometryKey geometry_key{
            .codebook = packed.codebook_id, .rows = M, .n = N, .k = K};
        constexpr size_t cache_capacity = 256;
        static thread_local VerifierRowsPolicyCacheEntry most_recent;
        static thread_local std::array<
            VerifierRowsPolicyCacheEntry,
            cache_capacity>
            cache{};

        if (most_recent.matches(
                geometry_key, threads, serial_k_tiles, runtime_isa))
            return most_recent.policy;

        VerifierRowsPolicyCacheEntry &cache_entry = cache[
            verifierRowsPolicyCacheIndex(
                geometry_key, threads, serial_k_tiles, runtime_isa)];
        if (cache_entry.matches(
                geometry_key, threads, serial_k_tiles, runtime_isa))
        {
            most_recent = cache_entry;
            return cache_entry.policy;
        }

#if LLAMINAR_CPU_NATIVE_QUANTISED_VERIFIER_POLICY_ABI >= 3
        const bool selected_generated_policy =
            generated::selectCPUNativeQuantisedVerifierRowsGeneratedPolicy(
                build_isa,
                runtime_isa,
                threads,
                nativeQuantisedPolicyCodebook(packed.codebook_id),
                M,
                N,
                K,
                serial_k_tiles,
                generated_policy);
#else
        const bool selected_generated_policy =
            generated::selectCPUNativeQuantisedVerifierRowsGeneratedPolicy(
                build_isa,
                runtime_isa,
                threads,
                nativeQuantisedPolicyCodebook(packed.codebook_id),
                M,
                N,
                K,
                generated_policy);
#endif
        if (selected_generated_policy)
        {
            const VerifierRowsPolicy policy =
                verifierRowsPolicyFromGenerated(generated_policy);
            cache_entry = {
                .geometry_key = geometry_key,
                .threads = threads,
                .k_tiles = serial_k_tiles,
                .runtime_isa = runtime_isa,
                .policy = policy,
                .valid = true,
            };
            most_recent = cache_entry;
            return policy;
        }

        throw std::runtime_error(
            std::string("No certified CPU NativeQuantised verifier-row policy for build=") +
            compiledNativeQuantisedBuildISAName() +
            " runtime=" +
            (effective_isa == ISALevel::AVX512 ? "AVX512" : "AVX2") +
            " threads=" + std::to_string(threads) +
            " codebook=" + std::to_string(packed.codebook_id) +
            " M=" + std::to_string(M) +
            " N=" + std::to_string(N) +
            " K=" + std::to_string(K));
    }

    /**
     * @brief Resolve grouped policy from the ambient CPU runtime context.
     *
     * Diagnostic callers that have not already selected an ISA use this
     * convenience overload. Production grouped GEMM passes its pre-resolved
     * context to the overload above and therefore does not pay these probes a
     * second time.
     */
    inline VerifierRowsPolicy selectVerifierRowsPolicy(
        const CPUNativeQuantisedPackedWeights &packed,
        int M,
        int N,
        int K)
    {
        const int policy_n = cpuNativeQuantisedSerialEquivalentPolicyN(N);
        const int threads = nativeQuantisedInvocationWorkerCount();
        const NativeQuantisedTileConfig serial_geometry =
            serialTileConfigForPackedMatrix(
                packed, policy_n, K, threads);
        return selectVerifierRowsPolicy(
            packed,
            M,
            policy_n,
            K,
            activeISALevel(),
            threads,
            serial_geometry.k_tiles);
    }

    // The scalar correctness oracle gemv_native_quantised_scalar() lives in
    // CPUNativeQuantisedScalarReference.h and is shared with the ARM implementation.

    // =========================================================================
    // AVX-512 VNNI GEMV with native-interleaved weights (optimized hot path)
    // =========================================================================
    //
    // The weight packer stores native payload bytes in VNNI-interleaved order:
    //   native_interleaved: [N_chunks][bpr][4 groups][4 ZMMs][64 bytes]
    //
    // Each 64-byte ZMM holds 16 columns × 4 consecutive native bytes.
    // At runtime, vpshufb decodes nibbles→INT8 directly in VNNI lane order:
    //   - Low nibbles  → K-elements [group*4 .. group*4+3]
    //   - High nibbles → K-elements [group*4+16 .. group*4+19]
    //
    // Memory traffic per K-block per 64-col chunk: 1024 bytes (= native size!)
    // vs 2048 bytes for the old pre-decoded INT8 path.
    // =========================================================================

    // Decode LUT tables for nibble→INT8 conversion via vpshufb.
    // Each 16-entry table maps a 4-bit nibble to a signed INT8 value.
    // Q4_0: nibble → (nibble - 8) = [-8, -7, ..., +7]
    alignas(16) static constexpr int8_t Q4_0_DECODE_LUT[16] = {
        -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7};
    // IQ4_NL / IQ4_XS: nibble → kvalues_iq4nl[nibble]
    alignas(16) static constexpr int8_t IQ4_NL_DECODE_LUT[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    // Q4_1: nibble → nibble (unsigned identity [0..15])
    alignas(16) static constexpr int8_t Q4_1_DECODE_LUT[16] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    // MXFP4: nibble → doubled E2M1 value (mxfp4::kValues)
    alignas(16) static constexpr int8_t MXFP4_DECODE_LUT[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)

    /**
     * @brief Build the 512-bit decode LUT for a given codebook_id.
     *
     * Broadcasts a 16-byte LUT to all four 128-bit lanes of a ZMM register.
     * Used with vpshufb to decode 4-bit nibbles to signed INT8 in one instruction.
     * Only valid for nibble-LUT formats (Q4_0, IQ4_NL, Q4_1, IQ4_XS).
     */
    inline __m512i build_decode_lut(uint8_t codebook_id)
    {
        const int8_t *lut_data;
        switch (codebook_id)
        {
        case 4: // IQ4_NL / IQ4_XS (both use kvalues_iq4nl LUT)
            lut_data = IQ4_NL_DECODE_LUT;
            break;
        case kNativeQuantisedMXFP4Codebook:
            lut_data = MXFP4_DECODE_LUT;
            break;
        case 5: // Q4_1
            lut_data = Q4_1_DECODE_LUT;
            break;
        case 0: // Q4_0
            lut_data = Q4_0_DECODE_LUT;
            break;
        case kNativeQuantisedQ2_0Codebook:
            return _mm512_setzero_si512();
        default:
            throw std::invalid_argument("NativeQuantised nibble LUT requested for a non-nibble codebook");
        }
        __m128i lut_128 = _mm_load_si128(reinterpret_cast<const __m128i *>(lut_data));
        return _mm512_add_epi8(_mm512_broadcast_i32x4(lut_128),
            _mm512_set1_epi8(static_cast<int8_t>(nibbleWeightBias(codebook_id))));
    }

    /** @brief Unpack byte @p sub (0..3) of each 32-bit lane into 4 unsigned 2-bit Q2_0 codes [0..3]. */
    inline __m512i unpackQ2_0SubgroupAVX512(__m512i raw, int sub) noexcept
    {
        const __m512i b = _mm512_and_si512(
            sub == 0 ? raw : _mm512_srli_epi32(raw, sub * 8), _mm512_set1_epi32(0xFF));
        const __m512i q0 = _mm512_and_si512(b, _mm512_set1_epi32(0x03));
        const __m512i q1 = _mm512_and_si512(_mm512_slli_epi32(b, 6), _mm512_set1_epi32(0x0300));
        const __m512i q2 = _mm512_and_si512(_mm512_slli_epi32(b, 12), _mm512_set1_epi32(0x030000));
        const __m512i q3 = _mm512_and_si512(_mm512_slli_epi32(b, 18), _mm512_set1_epi32(0x03000000));
        return _mm512_or_si512(_mm512_or_si512(q0, q1), _mm512_or_si512(q2, q3));
    }

    /** @brief Dot one 16-column Q2_0 subchunk (8 bytes/col -> 32 weights) across @p Rows rows on AVX-512.
     *
     * Uses a 1-instruction 4x4 byte transpose (`_mm_shuffle_epi8`) on each 16-byte activation half
     * so every 2-bit pair `bp = 0..3` extracts directly via `(raw >> (bp*2)) & 0x03030303` (2 ops
     * instead of 12, 0-ULP identical integer sum).
     */
    template <int Rows>
    inline void dotQ2_0SubchunkAVX512(const uint8_t *unit, int z,
        const Q8_1Block *const (&acts)[Rows], __m512i *(&accs)[Rows]) noexcept
    {
        const __m128i tshuf = _mm_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        int32_t ta0[Rows][4], ta1[Rows][4];
#pragma GCC unroll 4
        for (int r = 0; r < Rows; ++r)
        {
            const __m128i a0 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(acts[r]->qs)), tshuf);
            const __m128i a1 = _mm_shuffle_epi8(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(acts[r]->qs + 16)), tshuf);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(ta0[r]), a0);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(ta1[r]), a1);
        }
        const __m512i mask03 = _mm512_set1_epi8(0x03);
        const __m512i raw0 = _mm512_loadu_si512(unit + 0 * 256 + z * 64);
        const __m512i raw1 = _mm512_loadu_si512(unit + 1 * 256 + z * 64);
        auto dot_bp = [&]<int BP>() noexcept {
            const __m512i w0 = (BP == 0)
                ? _mm512_and_si512(raw0, mask03)
                : _mm512_and_si512(_mm512_srli_epi32(raw0, BP * 2), mask03);
            const __m512i w1 = (BP == 0)
                ? _mm512_and_si512(raw1, mask03)
                : _mm512_and_si512(_mm512_srli_epi32(raw1, BP * 2), mask03);
#pragma GCC unroll 4
            for (int r = 0; r < Rows; ++r)
            {
                *accs[r] = _mm512_dpbusd_epi32(*accs[r], w0, _mm512_set1_epi32(ta0[r][BP]));
                *accs[r] = _mm512_dpbusd_epi32(*accs[r], w1, _mm512_set1_epi32(ta1[r][BP]));
            }
        };
        dot_bp.template operator()<0>();
        dot_bp.template operator()<1>();
        dot_bp.template operator()<2>();
        dot_bp.template operator()<3>();
    }

    /** @brief Store a terminal FP32 ZMM vector into its live output columns. */
    inline void storeNativeQuantisedLiveAVX512(float *destination, int columns, int offset, __m512 value)
    {
        const int live = columns - offset;
        if (live >= 16)
            _mm512_storeu_ps(destination + offset, value);
        else if (live > 0)
            _mm512_mask_storeu_ps(destination + offset, static_cast<__mmask16>((1u << live) - 1u), value);
    }

    /** @return Biased nibble dot minus z*sum(a): exactly sum(a*w) before FP conversion. */
    inline __m512i correctNibbleDot512(__m512i dot, const Q8_1Block &activation, int bias) noexcept
    {
        return _mm512_sub_epi32(dot, _mm512_set1_epi32(bias * activation.sum_qs));
    }

    /** @brief Dot signed Q8 activations with the recentered unsigned weight operand. */
    inline __m512i dotSignedQ8Weights512(__m512i dot, __m512i activation, __m512i weight) noexcept
    {
        const auto sign_bit = _mm512_set1_epi8(-128);
        return _mm512_dpbusd_epi32(dot, _mm512_xor_si512(weight, sign_bit), activation);
    }

    /** @return Recenter the unsigned Q8 weight operand using only the activation sum. */
    inline __m512i q8WeightBias512(const Q8_1Block &activation) noexcept
    { return _mm512_set1_epi32(128 * activation.sum_qs); }

    /**
     * @brief Decode low nibbles to unsigned VNNI weight lanes.
     */
    inline __m512i decode_low_nibbles_avx512(
        __m512i raw,
        __m512i decode_lut,
        NibbleDecodeKind kind,
        __m512i mask_0F)
    {
        const __m512i lo = _mm512_and_si512(raw, mask_0F);
        switch (kind)
        {
        case NibbleDecodeKind::Q4_0_LINEAR:
        case NibbleDecodeKind::Q4_1_IDENTITY:
            return lo;
        case NibbleDecodeKind::LUT:
        default:
            return _mm512_shuffle_epi8(decode_lut, lo);
        }
    }

    /**
     * @brief Decode high nibbles to unsigned VNNI weight lanes.
     */
    inline __m512i decode_high_nibbles_avx512(
        __m512i raw,
        __m512i decode_lut,
        NibbleDecodeKind kind,
        __m512i mask_0F)
    {
        const __m512i hi =
            _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_0F);
        switch (kind)
        {
        case NibbleDecodeKind::Q4_0_LINEAR:
        case NibbleDecodeKind::Q4_1_IDENTITY:
            return hi;
        case NibbleDecodeKind::LUT:
        default:
            return _mm512_shuffle_epi8(decode_lut, hi);
        }
    }

    /**
     * @brief Decode low nibbles with a compile-time format semantic.
     *
     * Grouped verifier microkernels reuse one packed-weight vector across
     * several activation rows. Their hottest loop used to branch on the
     * codebook once for every decoded vector, even though a packed tensor's
     * codebook cannot change during the launch. Specializing that invariant at
     * the microkernel boundary removes the branch while preserving the exact
     * instruction chosen for each format family.
     *
     * @tparam Kind Linear Q4_0, identity Q4_1, or non-linear LUT decoding.
     * @param raw Packed nibble payload in NativeQuantised lane order.
     * @param decode_lut Broadcast lookup table for non-linear codebooks.
     * @param mask_0F Byte mask selecting the low nibble.
     * @return Unsigned bytes in VNNI lane order.
     */
    template <NibbleDecodeKind Kind>
    inline __m512i decode_low_nibbles_avx512_static(
        __m512i raw,
        __m512i decode_lut,
        __m512i mask_0F)
    {
        const __m512i lo = _mm512_and_si512(raw, mask_0F);
        if constexpr (Kind == NibbleDecodeKind::Q4_0_LINEAR || Kind == NibbleDecodeKind::Q4_1_IDENTITY)
            return lo;
        else
            return _mm512_shuffle_epi8(decode_lut, lo);
    }

    /**
     * @brief Decode high nibbles with a compile-time format semantic.
     *
     * @tparam Kind Linear Q4_0, identity Q4_1, or non-linear LUT decoding.
     * @param raw Packed nibble payload in NativeQuantised lane order.
     * @param decode_lut Broadcast lookup table for non-linear codebooks.
     * @param mask_0F Byte mask selecting the shifted high nibble.
     * @return Unsigned bytes in VNNI lane order.
     */
    template <NibbleDecodeKind Kind>
    inline __m512i decode_high_nibbles_avx512_static(
        __m512i raw,
        __m512i decode_lut,
        __m512i mask_0F)
    {
        const __m512i hi =
            _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_0F);
        if constexpr (Kind == NibbleDecodeKind::Q4_0_LINEAR || Kind == NibbleDecodeKind::Q4_1_IDENTITY)
            return hi;
        else
            return _mm512_shuffle_epi8(decode_lut, hi);
    }

    /** @brief Primary and secondary 16-lane AVX-512 nibble scale factors. */
    struct NibbleFactors512
    {
        __m512 primary{};
        __m512 secondary{};
    };

    /** @brief Decode nibble factors in the caller's registers, without a hidden result buffer.
     * @param packed Prepared nibble matrix owning the source factor representation.
     * @param chunk Physical 64-column chunk.
     * @param block Logical 32-value reduction block.
     * @param column First of sixteen SIMD columns.
     * @return Exact primary and secondary factor lanes from the admitted representation.
     */
    [[gnu::always_inline]] inline NibbleFactors512 loadNibbleFactors512(
        const CPUNativeQuantisedPackedWeights &packed, int chunk, int block, int column)
    {
        if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded)
        {
            const auto f = loadQ4KCodedFactors<16>(packed, chunk, block, column);
            return {.primary = std::bit_cast<__m512>(f.primary),
                    .secondary = std::bit_cast<__m512>(f.secondary)};
        }
        if (packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0)
        {
            const auto e = _mm_loadu_si128(reinterpret_cast<const __m128i *>(
                packed.blockUnit(chunk, block) + packed.data_stride + column));
            const auto biased = _mm_subs_epu8(e, _mm_set1_epi8(1));
            return {.primary = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(biased), 23))};
        }
        return {.primary = loadScales512(packed, chunk, block, column),
                .secondary = packed.is_asymmetric ? _mm512_cvtph_ps(_mm256_load_si256(
                    reinterpret_cast<const __m256i *>(packed.chunkMins(chunk, block) + column))) : _mm512_setzero_ps()};
    }

        template <CPUProjectionNumericalPolicy Policy, bool IsAsymmetric>
        [[gnu::noinline]] inline void accumulateNonUniformNibbleFactors512(
            const CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int kb,
            const __m512i int_acc0,
            const __m512i int_acc1,
            const __m512i int_acc2,
            const __m512i int_acc3,
            int16_t a_sum,
            float a_scale,
            __m512 &fp_acc0,
            __m512 &fp_acc1,
            __m512 &fp_acc2,
            __m512 &fp_acc3) noexcept
        {
            const auto factors0 = loadNibbleFactors512(packed, chunk, kb, 0);
            const auto factors1 = loadNibbleFactors512(packed, chunk, kb, 16);
            const auto factors2 = loadNibbleFactors512(packed, chunk, kb, 32);
            const auto factors3 = loadNibbleFactors512(packed, chunk, kb, 48);
            if constexpr (IsAsymmetric)
            {
                fp_acc0 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc0, int_acc0, factors0.primary, a_sum, factors0.secondary, a_scale, Policy);
                fp_acc1 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc1, int_acc1, factors1.primary, a_sum, factors1.secondary, a_scale, Policy);
                fp_acc2 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc2, int_acc2, factors2.primary, a_sum, factors2.secondary, a_scale, Policy);
                fp_acc3 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc3, int_acc3, factors3.primary, a_sum, factors3.secondary, a_scale, Policy);
            }
            else
            {
                fp_acc0 = accumulateSingleScaleBlockAVX512(fp_acc0, int_acc0, factors0.primary, a_scale, Policy);
                fp_acc1 = accumulateSingleScaleBlockAVX512(fp_acc1, int_acc1, factors1.primary, a_scale, Policy);
                fp_acc2 = accumulateSingleScaleBlockAVX512(fp_acc2, int_acc2, factors2.primary, a_scale, Policy);
                fp_acc3 = accumulateSingleScaleBlockAVX512(fp_acc3, int_acc3, factors3.primary, a_scale, Policy);
            }
        }

        template <bool IsE8M0>
        [[nodiscard, gnu::always_inline]] inline __m512 loadUniformNibbleScale512(
            const uint8_t *meta, int z) noexcept
        {
            if constexpr (IsE8M0)
            {
                const __m128i e = _mm_loadu_si128(reinterpret_cast<const __m128i *>(meta + z * 16));
                const __m128i biased = _mm_subs_epu8(e, _mm_set1_epi8(1));
                return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(biased), 23));
            }
            else
            {
                return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(meta + z * 32)));
            }
        }

    /**
     * @brief Append one native-nibble K block to four 16-lane accumulators.
     *
     * The heterogeneous register-only ordered tree uses this block primitive.
     * The ordinary chunk below retains its separate FP-accumulator lifetime;
     * both entries specialize only the proven identity-nibble integer program,
     * preserving their original FP publication and partition boundaries.
     *
     * @tparam DecodeKind Immutable nibble decoder of the prepared tensor.
     * @tparam Policy Immutable FP publication policy of the prepared tensor.
     * @tparam IsAsymmetric Whether scale-and-min correction is present.
     * @param packed Prepared NativeQuantised weights and metadata.
     * @param a_blk One Q8_1 activation block.
     * @param chunk Sixty-four-column output chunk.
     * @param kb K-block index in the packed matrix.
     * @param decode_lut Broadcast decoder table for non-linear codebooks.
     * @param fp_acc0 Running columns 0..15.
     * @param fp_acc1 Running columns 16..31.
     * @param fp_acc2 Running columns 32..47.
     * @param fp_acc3 Running columns 48..63.
     */
    template <
        NibbleDecodeKind DecodeKind,
        CPUProjectionNumericalPolicy Policy,
        bool IsAsymmetric>
    __attribute__((always_inline)) inline void
    accumulate_native_avx512_nibble_block(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block &a_blk,
        int chunk,
        int kb,
        const __m512i decode_lut,
        __m512 &fp_acc0,
        __m512 &fp_acc1,
        __m512 &fp_acc2,
        __m512 &fp_acc3)
    {
        const auto *unit = packed.admittedBlockUnit(chunk, kb);
        const int weight_bias = DecodeKind == NibbleDecodeKind::Q4_0_LINEAR ? 8 : DecodeKind == NibbleDecodeKind::Q2_0 ? 1 : DecodeKind == NibbleDecodeKind::LUT ? 128 : 0;
        const __m512i mask_0F = _mm512_set1_epi8(0x0F);
        // Match ordinary M1: resolve this same scalar scale before vector
        // dots/scales become live across its finite/nonfinite conversion edge.
        const float a_scale = nativeQuantisedFP16ScaleToFP32(a_blk.d);
        __m512i int_acc0 = _mm512_setzero_si512();
        __m512i int_acc1 = _mm512_setzero_si512();
        __m512i int_acc2 = _mm512_setzero_si512();
        __m512i int_acc3 = _mm512_setzero_si512();

        if constexpr (DecodeKind == NibbleDecodeKind::Q2_0)
        {
            const __m128i q2_tshuf = _mm_setr_epi8(
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
            const __m512i mask_03 = _mm512_set1_epi8(0x03);
            int32_t ta0[4], ta1[4];
            _mm_storeu_si128(reinterpret_cast<__m128i *>(ta0),
                _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a_blk.qs)), q2_tshuf));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(ta1),
                _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a_blk.qs + 16)), q2_tshuf));
            const __m512i b0_0 = _mm512_set1_epi32(ta0[0]), b1_0 = _mm512_set1_epi32(ta1[0]);
            const __m512i b0_1 = _mm512_set1_epi32(ta0[1]), b1_1 = _mm512_set1_epi32(ta1[1]);
            const __m512i b0_2 = _mm512_set1_epi32(ta0[2]), b1_2 = _mm512_set1_epi32(ta1[2]);
            const __m512i b0_3 = _mm512_set1_epi32(ta0[3]), b1_3 = _mm512_set1_epi32(ta1[3]);
            auto q2_sub = [&](int z, __m512i &acc) noexcept {
                const __m512i r0 = _mm512_loadu_si512(unit + 0 * 256 + z * 64);
                const __m512i r1 = _mm512_loadu_si512(unit + 1 * 256 + z * 64);
                acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(r0, mask_03), b0_0);
                acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(r1, mask_03), b1_0);
                acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r0, 2), mask_03), b0_1);
                acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r1, 2), mask_03), b1_1);
                acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r0, 4), mask_03), b0_2);
                acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r1, 4), mask_03), b1_2);
                acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r0, 6), mask_03), b0_3);
                acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r1, 6), mask_03), b1_3);
            };
            q2_sub(0, int_acc0);
            q2_sub(1, int_acc1);
            q2_sub(2, int_acc2);
            q2_sub(3, int_acc3);
        }
        else
        {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (int group = 0; group < 4; ++group)
            {
                const __m512i a_low = _mm512_set1_epi32(
                    nativeActivationWord(a_blk, group * 4));
                const __m512i a_high = _mm512_set1_epi32(
                    nativeActivationWord(a_blk, group * 4 + 16));
                const uint8_t *const gp = unit + group * 256;
#define NIBBLE_BLOCK_SUBCHUNK(Z, ACC)                                          \
                {                                                              \
                    const __m512i raw = _mm512_loadu_si512(gp + (Z) * 64);     \
                    const __m512i low =                                        \
                        decode_low_nibbles_avx512_static<DecodeKind>(          \
                            raw, decode_lut, mask_0F);                         \
                    ACC = _mm512_dpbusd_epi32(ACC, low, a_low);                \
                    const __m512i high =                                       \
                        decode_high_nibbles_avx512_static<DecodeKind>(         \
                            raw, decode_lut, mask_0F);                         \
                    ACC = _mm512_dpbusd_epi32(ACC, high, a_high);              \
                }
                NIBBLE_BLOCK_SUBCHUNK(0, int_acc0)
                NIBBLE_BLOCK_SUBCHUNK(1, int_acc1)
                NIBBLE_BLOCK_SUBCHUNK(2, int_acc2)
                NIBBLE_BLOCK_SUBCHUNK(3, int_acc3)
#undef NIBBLE_BLOCK_SUBCHUNK
            }
        }

        int_acc0 = correctNibbleDot512(int_acc0, a_blk, weight_bias);
        int_acc1 = correctNibbleDot512(int_acc1, a_blk, weight_bias);
        int_acc2 = correctNibbleDot512(int_acc2, a_blk, weight_bias);
        int_acc3 = correctNibbleDot512(int_acc3, a_blk, weight_bias);

        const bool is_uniform = (packed.encoding != CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                                 packed.encoding != CPUNativeQuantisedEncoding::NibbleLUTSourceScale);
        if (__builtin_expect(is_uniform, 1))
        {
            const uint8_t *const meta = unit + static_cast<size_t>(packed.data_stride);
            if constexpr (IsAsymmetric)
            {
                const uint8_t *const mins = meta + 128u;
                fp_acc0 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc0, int_acc0, loadUniformNibbleScale512<false>(meta, 0), a_blk.sum_qs,
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + 0))), a_scale, Policy);
                fp_acc1 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc1, int_acc1, loadUniformNibbleScale512<false>(meta, 1), a_blk.sum_qs,
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + 32))), a_scale, Policy);
                fp_acc2 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc2, int_acc2, loadUniformNibbleScale512<false>(meta, 2), a_blk.sum_qs,
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + 64))), a_scale, Policy);
                fp_acc3 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc3, int_acc3, loadUniformNibbleScale512<false>(meta, 3), a_blk.sum_qs,
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + 96))), a_scale, Policy);
            }
            else if (packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0)
            {
                fp_acc0 = accumulateSingleScaleBlockAVX512(fp_acc0, int_acc0, loadUniformNibbleScale512<true>(meta, 0), a_scale, Policy);
                fp_acc1 = accumulateSingleScaleBlockAVX512(fp_acc1, int_acc1, loadUniformNibbleScale512<true>(meta, 1), a_scale, Policy);
                fp_acc2 = accumulateSingleScaleBlockAVX512(fp_acc2, int_acc2, loadUniformNibbleScale512<true>(meta, 2), a_scale, Policy);
                fp_acc3 = accumulateSingleScaleBlockAVX512(fp_acc3, int_acc3, loadUniformNibbleScale512<true>(meta, 3), a_scale, Policy);
            }
            else
            {
                fp_acc0 = accumulateSingleScaleBlockAVX512(fp_acc0, int_acc0, loadUniformNibbleScale512<false>(meta, 0), a_scale, Policy);
                fp_acc1 = accumulateSingleScaleBlockAVX512(fp_acc1, int_acc1, loadUniformNibbleScale512<false>(meta, 1), a_scale, Policy);
                fp_acc2 = accumulateSingleScaleBlockAVX512(fp_acc2, int_acc2, loadUniformNibbleScale512<false>(meta, 2), a_scale, Policy);
                fp_acc3 = accumulateSingleScaleBlockAVX512(fp_acc3, int_acc3, loadUniformNibbleScale512<false>(meta, 3), a_scale, Policy);
            }
        }
        else
        {
            accumulateNonUniformNibbleFactors512<Policy, IsAsymmetric>(
                packed, chunk, kb, int_acc0, int_acc1, int_acc2, int_acc3,
                a_blk.sum_qs, a_scale, fp_acc0, fp_acc1, fp_acc2, fp_acc3);
        }
    }

    template <
        NibbleDecodeKind DecodeKind,
        CPUProjectionNumericalPolicy Policy,
        bool IsAsymmetric,
        bool IsE8M0>
    [[gnu::noinline]] inline void gemv_native_quantised_avx512_chunk_uniform(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int kb_start,
        int kb_end,
        const __m512i decode_lut,
        bool accumulate,
        const uint8_t *next_chunk_data = nullptr) noexcept
    {
        __m512 fp_acc0 = accumulate ? _mm512_loadu_ps(C) : _mm512_setzero_ps();
        __m512 fp_acc1 = accumulate ? _mm512_loadu_ps(C + 16) : _mm512_setzero_ps();
        __m512 fp_acc2 = accumulate ? _mm512_loadu_ps(C + 32) : _mm512_setzero_ps();
        __m512 fp_acc3 = accumulate ? _mm512_loadu_ps(C + 48) : _mm512_setzero_ps();

        const int weight_bias = DecodeKind == NibbleDecodeKind::Q4_0_LINEAR ? 8 : DecodeKind == NibbleDecodeKind::Q2_0 ? 1 : DecodeKind == NibbleDecodeKind::LUT ? 128 : 0;
        const __m512i mask_0F = _mm512_set1_epi8(0x0F);
        const __m512i mask_03 = _mm512_set1_epi8(0x03);
        const __m128i q2_tshuf = _mm_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t data_off = static_cast<size_t>(packed.data_stride);
        const int bpr = packed.blocks_per_row;
        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        auto emit_pf = [&](const char *p1, const char *p0, size_t off) noexcept {
            if (use_t1)
            {
                if (p1 != nullptr) _mm_prefetch(p1 + off, _MM_HINT_T1);
                if (p0 != nullptr) _mm_prefetch(p0 + off, _MM_HINT_T0);
            }
            else if (p1 != nullptr)
            {
                _mm_prefetch(p1 + off, _MM_HINT_T0);
            }
        };

        for (int kb = kb_start; kb < kb_end; ++kb)
        {
            const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
            const char *const pf_t1 = avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                unit, next_chunk_data, kb, kb_end, bpr, pf_dist, block_stride);
            const char *const pf_t0 = use_t1
                ? avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                      unit, next_chunk_data, kb, kb_end, bpr, pf_l1, block_stride)
                : nullptr;

            const Q8_1Block &a_blk = A_q8[kb];
            const float a_scale = nativeQuantisedFP16ScaleToFP32(a_blk.d);
            const int16_t a_sum = a_blk.sum_qs;

            __m512i int_acc0 = _mm512_setzero_si512();
            __m512i int_acc1 = _mm512_setzero_si512();
            __m512i int_acc2 = _mm512_setzero_si512();
            __m512i int_acc3 = _mm512_setzero_si512();

            if constexpr (DecodeKind == NibbleDecodeKind::Q2_0)
            {
                int32_t ta0[4], ta1[4];
                _mm_storeu_si128(reinterpret_cast<__m128i *>(ta0),
                    _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a_blk.qs)), q2_tshuf));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(ta1),
                    _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a_blk.qs + 16)), q2_tshuf));
                const __m512i b0_0 = _mm512_set1_epi32(ta0[0]), b1_0 = _mm512_set1_epi32(ta1[0]);
                const __m512i b0_1 = _mm512_set1_epi32(ta0[1]), b1_1 = _mm512_set1_epi32(ta1[1]);
                const __m512i b0_2 = _mm512_set1_epi32(ta0[2]), b1_2 = _mm512_set1_epi32(ta1[2]);
                const __m512i b0_3 = _mm512_set1_epi32(ta0[3]), b1_3 = _mm512_set1_epi32(ta1[3]);
                auto q2_sub = [&](int z, __m512i &acc) noexcept {
                    const size_t zoff = static_cast<size_t>(z) * 64u;
                    emit_pf(pf_t1, pf_t0, zoff);
                    emit_pf(pf_t1, pf_t0, 256u + zoff);
                    const __m512i r0 = _mm512_loadu_si512(unit + 0 * 256 + z * 64);
                    const __m512i r1 = _mm512_loadu_si512(unit + 1 * 256 + z * 64);
                    acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(r0, mask_03), b0_0);
                    acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(r1, mask_03), b1_0);
                    acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r0, 2), mask_03), b0_1);
                    acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r1, 2), mask_03), b1_1);
                    acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r0, 4), mask_03), b0_2);
                    acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r1, 4), mask_03), b1_2);
                    acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r0, 6), mask_03), b0_3);
                    acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(r1, 6), mask_03), b1_3);
                };
                q2_sub(0, int_acc0);
                q2_sub(1, int_acc1);
                q2_sub(2, int_acc2);
                q2_sub(3, int_acc3);
                emit_pf(pf_t1, pf_t0, data_off);
                emit_pf(pf_t1, pf_t0, data_off + 64u);
            }
            else
            {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int group = 0; group < 4; ++group)
                {
                    const size_t goff = static_cast<size_t>(group) * 256u;
                    emit_pf(pf_t1, pf_t0, goff + 0u);
                    emit_pf(pf_t1, pf_t0, goff + 64u);
                    emit_pf(pf_t1, pf_t0, goff + 128u);
                    emit_pf(pf_t1, pf_t0, goff + 192u);
                    const __m512i a_low = _mm512_set1_epi32(
                        nativeActivationWord(a_blk, group * 4));
                    const __m512i a_high = _mm512_set1_epi32(
                        nativeActivationWord(a_blk, group * 4 + 16));
                    const uint8_t *const gp = unit + group * 256;
#define NIBBLE_UNIFORM_SUBCHUNK(Z, ACC)                                        \
                    {                                                          \
                        const __m512i raw = _mm512_loadu_si512(gp + (Z) * 64); \
                        const __m512i low =                                    \
                            decode_low_nibbles_avx512_static<DecodeKind>(      \
                                raw, decode_lut, mask_0F);                     \
                        ACC = _mm512_dpbusd_epi32(ACC, low, a_low);            \
                        const __m512i high =                                   \
                            decode_high_nibbles_avx512_static<DecodeKind>(     \
                                raw, decode_lut, mask_0F);                     \
                        ACC = _mm512_dpbusd_epi32(ACC, high, a_high);          \
                    }
                    NIBBLE_UNIFORM_SUBCHUNK(0, int_acc0)
                    NIBBLE_UNIFORM_SUBCHUNK(1, int_acc1)
                    NIBBLE_UNIFORM_SUBCHUNK(2, int_acc2)
                    NIBBLE_UNIFORM_SUBCHUNK(3, int_acc3)
#undef NIBBLE_UNIFORM_SUBCHUNK
                }
                emit_pf(pf_t1, pf_t0, data_off);
                if constexpr (!IsE8M0)
                    emit_pf(pf_t1, pf_t0, data_off + 64u);
                if constexpr (IsAsymmetric)
                {
                    emit_pf(pf_t1, pf_t0, data_off + 128u);
                    emit_pf(pf_t1, pf_t0, data_off + 192u);
                }
            }

            int_acc0 = correctNibbleDot512(int_acc0, a_blk, weight_bias);
            int_acc1 = correctNibbleDot512(int_acc1, a_blk, weight_bias);
            int_acc2 = correctNibbleDot512(int_acc2, a_blk, weight_bias);
            int_acc3 = correctNibbleDot512(int_acc3, a_blk, weight_bias);

            const uint8_t *const meta = unit + data_off;
            if constexpr (IsAsymmetric)
            {
                const uint8_t *const mins = meta + 128u;
                fp_acc0 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc0, int_acc0, loadUniformNibbleScale512<false>(meta, 0), a_sum,
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + 0))), a_scale, Policy);
                fp_acc1 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc1, int_acc1, loadUniformNibbleScale512<false>(meta, 1), a_sum,
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + 32))), a_scale, Policy);
                fp_acc2 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc2, int_acc2, loadUniformNibbleScale512<false>(meta, 2), a_sum,
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + 64))), a_scale, Policy);
                fp_acc3 = accumulateCorrectedSingleScaleBlockAVX512(
                    fp_acc3, int_acc3, loadUniformNibbleScale512<false>(meta, 3), a_sum,
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(mins + 96))), a_scale, Policy);
            }
            else
            {
                fp_acc0 = accumulateSingleScaleBlockAVX512(fp_acc0, int_acc0, loadUniformNibbleScale512<IsE8M0>(meta, 0), a_scale, Policy);
                fp_acc1 = accumulateSingleScaleBlockAVX512(fp_acc1, int_acc1, loadUniformNibbleScale512<IsE8M0>(meta, 1), a_scale, Policy);
                fp_acc2 = accumulateSingleScaleBlockAVX512(fp_acc2, int_acc2, loadUniformNibbleScale512<IsE8M0>(meta, 2), a_scale, Policy);
                fp_acc3 = accumulateSingleScaleBlockAVX512(fp_acc3, int_acc3, loadUniformNibbleScale512<IsE8M0>(meta, 3), a_scale, Policy);
            }
        }

        _mm512_storeu_ps(C, fp_acc0);
        _mm512_storeu_ps(C + 16, fp_acc1);
        _mm512_storeu_ps(C + 32, fp_acc2);
        _mm512_storeu_ps(C + 48, fp_acc3);
    }

    /**
     * @brief Specialized AVX-512 VNNI GEMV for one 64-column N-chunk.
     *
     * Reads native-interleaved bytes (1024 B/K-block = native payload size),
     * decodes nibbles to INT8 via vpshufb, and feeds directly into vpdpbusd.
     *
     * Per K-block inner loop (4 groups × 2 subs each = 8 sub-iterations):
     *   16 ZMM loads (native data) + 32 vpshufb (decode) + 32 vpdpbusd
     *   Memory traffic: 1024 bytes (native size — zero expansion)
     *
     * @param accumulate Load `C` as the initial FP32 accumulator. Cache-tiled
     *        prefill uses this mode so a materialized tile boundary preserves
     *        the serial per-K-block FMA sequence exactly.
     * @tparam DecodeKind Immutable nibble decoder of the prepared tensor.
     * @tparam Policy Immutable FP publication policy of the prepared tensor.
     * @tparam IsAsymmetric Whether scale-and-min correction is present.
     */
    template <
        NibbleDecodeKind DecodeKind,
        CPUProjectionNumericalPolicy Policy,
        bool IsAsymmetric>
    inline void gemv_native_quantised_avx512_chunk_native(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int kb_start,
        int kb_end,
        const __m512i decode_lut,
        bool accumulate = false,
        const uint8_t *next_chunk_data = nullptr)
    {
        const bool is_uniform = (packed.encoding != CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                                 packed.encoding != CPUNativeQuantisedEncoding::NibbleLUTSourceScale);
        if (__builtin_expect(is_uniform, 1))
        {
            if constexpr (!IsAsymmetric)
            {
                if (packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0)
                {
                    gemv_native_quantised_avx512_chunk_uniform<DecodeKind, Policy, false, true>(
                        packed, A_q8, C, chunk, kb_start, kb_end, decode_lut, accumulate, next_chunk_data);
                    return;
                }
            }
            gemv_native_quantised_avx512_chunk_uniform<DecodeKind, Policy, IsAsymmetric, false>(
                packed, A_q8, C, chunk, kb_start, kb_end, decode_lut, accumulate, next_chunk_data);
            return;
        }

        __m512 fp_acc0 = accumulate ? _mm512_loadu_ps(C) : _mm512_setzero_ps();
        __m512 fp_acc1 = accumulate ? _mm512_loadu_ps(C + 16) : _mm512_setzero_ps();
        __m512 fp_acc2 = accumulate ? _mm512_loadu_ps(C + 32) : _mm512_setzero_ps();
        __m512 fp_acc3 = accumulate ? _mm512_loadu_ps(C + 48) : _mm512_setzero_ps();

        const int weight_bias = DecodeKind == NibbleDecodeKind::Q4_0_LINEAR ? 8 : DecodeKind == NibbleDecodeKind::Q2_0 ? 1 : DecodeKind == NibbleDecodeKind::LUT ? 128 : 0;
        const __m512i mask_0F = _mm512_set1_epi8(0x0F);

        for (int kb = kb_start; kb < kb_end; ++kb)
        {
            const uint8_t *const unit = packed.admittedBlockUnit(chunk, kb);
            const Q8_1Block &a_blk = A_q8[kb];
            const float a_scale = nativeQuantisedFP16ScaleToFP32(a_blk.d);

            __m512i int_acc0 = _mm512_setzero_si512();
            __m512i int_acc1 = _mm512_setzero_si512();
            __m512i int_acc2 = _mm512_setzero_si512();
            __m512i int_acc3 = _mm512_setzero_si512();

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (int group = 0; group < 4; ++group)
            {
                const __m512i a_low = _mm512_set1_epi32(
                    nativeActivationWord(a_blk, group * 4));
                const __m512i a_high = _mm512_set1_epi32(
                    nativeActivationWord(a_blk, group * 4 + 16));
                const uint8_t *const gp = unit + group * 256;
#define NIBBLE_1ROW_SUBCHUNK(Z, ACC)                                           \
                {                                                              \
                    const __m512i raw = _mm512_loadu_si512(gp + (Z) * 64);     \
                    const __m512i low =                                        \
                        decode_low_nibbles_avx512_static<DecodeKind>(          \
                            raw, decode_lut, mask_0F);                         \
                    ACC = _mm512_dpbusd_epi32(ACC, low, a_low);                \
                    const __m512i high =                                       \
                        decode_high_nibbles_avx512_static<DecodeKind>(         \
                            raw, decode_lut, mask_0F);                         \
                    ACC = _mm512_dpbusd_epi32(ACC, high, a_high);              \
                }
                NIBBLE_1ROW_SUBCHUNK(0, int_acc0)
                NIBBLE_1ROW_SUBCHUNK(1, int_acc1)
                NIBBLE_1ROW_SUBCHUNK(2, int_acc2)
                NIBBLE_1ROW_SUBCHUNK(3, int_acc3)
#undef NIBBLE_1ROW_SUBCHUNK
            }

            int_acc0 = correctNibbleDot512(int_acc0, a_blk, weight_bias);
            int_acc1 = correctNibbleDot512(int_acc1, a_blk, weight_bias);
            int_acc2 = correctNibbleDot512(int_acc2, a_blk, weight_bias);
            int_acc3 = correctNibbleDot512(int_acc3, a_blk, weight_bias);

            accumulateNonUniformNibbleFactors512<Policy, IsAsymmetric>(
                packed, chunk, kb, int_acc0, int_acc1, int_acc2, int_acc3,
                a_blk.sum_qs, a_scale, fp_acc0, fp_acc1, fp_acc2, fp_acc3);
        }

        _mm512_storeu_ps(C, fp_acc0);
        _mm512_storeu_ps(C + 16, fp_acc1);
        _mm512_storeu_ps(C + 32, fp_acc2);
        _mm512_storeu_ps(C + 48, fp_acc3);
    }

    /**
     * @brief Route a superblock-coded nibble tile to its dedicated AVX-512 leaf.
     * @tparam Rows Rows sharing each decoded weight vector.
     * @tparam Tree Contiguous K, or the ordered GPU-aligned partition tree.
     * @param partitions,blocks_per_partition Exact ordered tree; ignored for Contiguous.
     * @return Whether @p packed is Q4_K or IQ4_XS coded and the tile was executed.
     *
     * Their layout, policy and decode are fixed before the K traversal in
     * multi_scale::x86::nibbleSingleScaleRows(); the same integer dots,
     * per-block FP32 program and partition fold as the generic nibble kernels.
     */
    template <std::size_t Rows, multi_scale::Reduction Tree = multi_scale::Reduction::Contiguous>
    inline bool projectCodedNibbleAVX512(const CPUNativeQuantisedPackedWeights &packed,
        const std::array<const Q8_1Block *, Rows> &activation, const std::array<float *, Rows> &output,
        int chunk, int kb_start, int kb_end, __m512i decode_lut, bool accumulate, int partitions = 1,
        int blocks_per_partition = 0, const uint8_t *next_chunk_data = nullptr)
    {
        if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded)
            multi_scale::x86::nibbleSingleScaleRows<5, Rows, Tree>(packed, activation, output, chunk, kb_start, kb_end,
                accumulate, decode_lut, nibbleWeightBias(packed.codebook_id), partitions, blocks_per_partition, next_chunk_data);
        else if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale)
            multi_scale::x86::nibbleSingleScaleRows<4, Rows, Tree>(packed, activation, output, chunk, kb_start, kb_end,
                accumulate, decode_lut, nibbleWeightBias(packed.codebook_id), partitions, blocks_per_partition, next_chunk_data);
        else
            return false;
        return true;
    }

    template <std::size_t Rows, multi_scale::Reduction Tree = multi_scale::Reduction::Contiguous>
    inline bool projectCodedNibbleSubchunk16AVX512(const CPUNativeQuantisedPackedWeights &packed,
        const std::array<const Q8_1Block *, Rows> &activation, const std::array<float *, Rows> &output,
        int chunk, int z_sub, int kb_start, int kb_end, __m512i decode_lut, bool accumulate, int partitions = 1,
        int blocks_per_partition = 0)
    {
        if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded)
            multi_scale::x86::nibbleSingleScaleSubchunk16<5, Rows, Tree>(packed, activation, output, chunk, z_sub,
                kb_start, kb_end, accumulate, decode_lut, nibbleWeightBias(packed.codebook_id), partitions,
                blocks_per_partition);
        else if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale)
            multi_scale::x86::nibbleSingleScaleSubchunk16<4, Rows, Tree>(packed, activation, output, chunk, z_sub,
                kb_start, kb_end, accumulate, decode_lut, nibbleWeightBias(packed.codebook_id), partitions,
                blocks_per_partition);
        else
            return false;
        return true;
    }

    /**
     * @brief Execute the fixed GPU-aligned K tree without materializing partials.
     *
     * One worker owns this output chunk, so all partition accumulators and the
     * ordered left-fold can remain in registers. Each partition starts from
     * positive zero and visits exactly its assigned consecutive K blocks; the
     * resulting partial is then added to the preceding result. This is byte
     * equivalent to materializing `[partition][64]` and calling
     * reduceNativeQuantisedKTilePartialsExact(), but avoids writing and rereading the
     * complete partial plane.
     *
     * @tparam DecodeKind Immutable nibble decoder of the prepared tensor.
     * @tparam IsAsymmetric Whether scale-and-min correction is present.
     * @param packed Prepared NativeQuantised weights and metadata.
     * @param A_q8 Q8_1 activation row.
     * @param C Destination for this 64-column chunk.
     * @param chunk Output chunk index.
     * @param K_blocks Number of source Q8_1 blocks.
     * @param k_tiles Fixed ordered partition count.
     * @param k_blocks_per_tile Consecutive blocks assigned to one partition.
     * @param decode_lut Broadcast decoder table for non-linear codebooks.
     */
    template <NibbleDecodeKind DecodeKind, bool IsAsymmetric>
    inline void gemv_native_avx512_ordered_partitions(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile,
        const __m512i decode_lut,
        const uint8_t *next_chunk_data = nullptr)
    {
        __m512 reduced0 = _mm512_setzero_ps();
        __m512 reduced1 = _mm512_setzero_ps();
        __m512 reduced2 = _mm512_setzero_ps();
        __m512 reduced3 = _mm512_setzero_ps();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t data_off = static_cast<size_t>(packed.data_stride);
        const int bpr = packed.blocks_per_row;
        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
        const bool is_uniform = (packed.encoding != CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                                 packed.encoding != CPUNativeQuantisedEncoding::NibbleLUTSourceScale);
        const uint8_t *const chunk_base = is_uniform ? (packed.interleavedBase() + packed.blockOffset(chunk, 0)) : nullptr;
        auto emit_pf = [&](const char *p1, const char *p0, size_t off) noexcept {
            if (use_t1)
            {
                if (p1 != nullptr) _mm_prefetch(p1 + off, _MM_HINT_T1);
                if (p0 != nullptr) _mm_prefetch(p0 + off, _MM_HINT_T0);
            }
            else if (p1 != nullptr)
            {
                _mm_prefetch(p1 + off, _MM_HINT_T0);
            }
        };

        for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
        {
            __m512 partial0 = _mm512_setzero_ps();
            __m512 partial1 = _mm512_setzero_ps();
            __m512 partial2 = _mm512_setzero_ps();
            __m512 partial3 = _mm512_setzero_ps();
            const int kb_start = k_tile * k_blocks_per_tile;
            const int kb_end = std::min(
                kb_start + k_blocks_per_tile, K_blocks);
            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const char *pf_t1 = nullptr;
                const char *pf_t0 = nullptr;
                if (is_uniform)
                {
                    const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                    pf_t1 = avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                        unit, next_chunk_data, kb, K_blocks, bpr, pf_dist, block_stride);
                    if (use_t1)
                        pf_t0 = avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                            unit, next_chunk_data, kb, K_blocks, bpr, pf_l1, block_stride);
                }
                else
                {
                    if (kb + pf_dist < K_blocks)
                        pf_t1 = reinterpret_cast<const char *>(packed.admittedBlockUnit(chunk, kb + pf_dist));
                    if (use_t1 && kb + pf_l1 < K_blocks)
                        pf_t0 = reinterpret_cast<const char *>(packed.admittedBlockUnit(chunk, kb + pf_l1));
                }
                constexpr size_t pf_span = (DecodeKind == NibbleDecodeKind::Q2_0) ? 512u : 1024u;
                for (size_t off = 0; off < pf_span; off += 64u)
                    emit_pf(pf_t1, pf_t0, off);
                emit_pf(pf_t1, pf_t0, data_off);
                emit_pf(pf_t1, pf_t0, data_off + 64u);
                if constexpr (IsAsymmetric)
                {
                    emit_pf(pf_t1, pf_t0, data_off + 128u);
                    emit_pf(pf_t1, pf_t0, data_off + 192u);
                }
                accumulate_native_avx512_nibble_block<
                    DecodeKind,
                    CPUProjectionNumericalPolicy::GPUAlignedExpert,
                    IsAsymmetric>(
                    packed,
                    A_q8[kb],
                    chunk,
                    kb,
                    decode_lut,
                    partial0,
                    partial1,
                    partial2,
                    partial3);
            }

            if (k_tile == 0)
            {
                reduced0 = partial0;
                reduced1 = partial1;
                reduced2 = partial2;
                reduced3 = partial3;
            }
            else
            {
                reduced0 = addOrderedAVX512(reduced0, partial0);
                reduced1 = addOrderedAVX512(reduced1, partial1);
                reduced2 = addOrderedAVX512(reduced2, partial2);
                reduced3 = addOrderedAVX512(reduced3, partial3);
            }
        }

        _mm512_storeu_ps(C, reduced0);
        _mm512_storeu_ps(C + 16, reduced1);
        _mm512_storeu_ps(C + 32, reduced2);
        _mm512_storeu_ps(C + 48, reduced3);
    }

    /**
     * @brief Dispatch the register-only ordered nibble tree once per chunk.
     */
    inline void dispatch_native_avx512_ordered_partitions(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile,
        const __m512i decode_lut,
        const uint8_t *next_chunk_data = nullptr)
    {
        if (projectCodedNibbleAVX512<1, multi_scale::Reduction::OrderedPartitions>(packed, std::array{A_q8},
                std::array{C}, chunk, 0, K_blocks, decode_lut, false, k_tiles, k_blocks_per_tile, next_chunk_data))
            return;
#define DISPATCH_ORDERED_NIBBLE(DECODE_KIND)                                   \
        if (packed.is_asymmetric)                                              \
            return gemv_native_avx512_ordered_partitions<                      \
                DECODE_KIND, true>(                                            \
                packed, A_q8, C, chunk, K_blocks, k_tiles,                    \
                k_blocks_per_tile, decode_lut, next_chunk_data);               \
        return gemv_native_avx512_ordered_partitions<                          \
            DECODE_KIND, false>(                                               \
            packed, A_q8, C, chunk, K_blocks, k_tiles,                        \
            k_blocks_per_tile, decode_lut, next_chunk_data)

        switch (nibbleDecodeKind(packed.codebook_id))
        {
        case NibbleDecodeKind::LUT:
            DISPATCH_ORDERED_NIBBLE(NibbleDecodeKind::LUT);
        case NibbleDecodeKind::Q4_0_LINEAR:
            DISPATCH_ORDERED_NIBBLE(NibbleDecodeKind::Q4_0_LINEAR);
        case NibbleDecodeKind::Q4_1_IDENTITY:
            DISPATCH_ORDERED_NIBBLE(NibbleDecodeKind::Q4_1_IDENTITY);
        case NibbleDecodeKind::Q2_0:
            DISPATCH_ORDERED_NIBBLE(NibbleDecodeKind::Q2_0);
        }
#undef DISPATCH_ORDERED_NIBBLE
        throw std::logic_error("Unknown NativeQuantised nibble decode kind");
    }

    /**
     * @brief Execute two GPU-aligned rows with shared decode and no partial plane.
     *
     * Two 32-column halves bound live state to four running reductions, four
     * partition accumulators, and eight low/high integer dot accumulators.
     * Each decoded weight vector feeds both rows. Integer halves merge before
     * the original compensation/FP contribution, without moving any FP boundary.
     * Partition boundaries and the increasing left-fold exactly match the
     * heterogeneous projection contract.
     *
     * @tparam DecodeKind Immutable nibble decoder of the prepared tensor.
     * @tparam IsAsymmetric Whether scale-and-min correction is present.
     * @param packed Original prepared layout and scale/minimum authority.
     * @param A_q8_row0 First row's original signed Q8 blocks.
     * @param A_q8_row1 Second row's original signed Q8 blocks.
     * @param C_row0 First64-column output, or caller-owned physical tail scratch.
     * @param C_row1 Second64-column output, or caller-owned physical tail scratch.
     * @param chunk Original64-column prepared panel index.
     * @param K_blocks Complete32-value K block count.
     * @param k_tiles Original fixed partition count, including empty partitions.
     * @param k_blocks_per_tile Original consecutive blocks in each partition.
     * @param decode_lut Original nonlinear decoder; identity does not consume it.
     */
    template <NibbleDecodeKind DecodeKind, bool IsAsymmetric>
    inline void gemm_2row_native_avx512_ordered_partitions(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile,
        const __m512i decode_lut)
    {
        const int weight_bias = DecodeKind == NibbleDecodeKind::Q4_0_LINEAR ? 8 : DecodeKind == NibbleDecodeKind::Q2_0 ? 1 : DecodeKind == NibbleDecodeKind::LUT ? 128 : 0;
        const __m512i mask_0F = _mm512_set1_epi8(0x0F);


        for (int zbase = 0; zbase < 4; zbase += 2)
        {
            __m512 reduced0_0 = _mm512_setzero_ps();
            __m512 reduced0_1 = _mm512_setzero_ps();
            __m512 reduced1_0 = _mm512_setzero_ps();
            __m512 reduced1_1 = _mm512_setzero_ps();

            /*
             * Two adjacent 16-column segments bound live state so both rows
             * share every decoded vector without spilling. Keep the ordered
             * reduction in registers across all K partitions for this half.
             */
            for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
            {
                __m512 partial0_0 = _mm512_setzero_ps();
                __m512 partial0_1 = _mm512_setzero_ps();
                __m512 partial1_0 = _mm512_setzero_ps();
                __m512 partial1_1 = _mm512_setzero_ps();
                const int kb_start = k_tile * k_blocks_per_tile;
                const int kb_end = std::min(
                    kb_start + k_blocks_per_tile, K_blocks);

                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const auto *unit = packed.admittedBlockUnit(chunk, kb);
                    const Q8_1Block &a0 = A_q8_row0[kb];
                    const Q8_1Block &a1 = A_q8_row1[kb];
                    __m512i int0_0 = _mm512_setzero_si512();
                    __m512i int0_1 = _mm512_setzero_si512();
                    __m512i int1_0 = _mm512_setzero_si512();
                    __m512i int1_1 = _mm512_setzero_si512();

                    // Consume both halves in the same integer chain to keep
                    // the live dot bank small. The 32*255*128 bound fits INT32;
                    // compensation and FP32 accumulation remain block-ordered.
                    if constexpr (DecodeKind == NibbleDecodeKind::Q2_0)
                    {
                        const Q8_1Block *const acts[2] = {&a0, &a1};
                        __m512i *acc0[2] = {&int0_0, &int1_0}, *acc1[2] = {&int0_1, &int1_1};
                        dotQ2_0SubchunkAVX512<2>(unit, zbase, acts, acc0);
                        dotQ2_0SubchunkAVX512<2>(unit, zbase + 1, acts, acc1);
                    }
                    else
                    {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (int group = 0; group < 4; ++group)
                        {
                            const __m512i raw0 = _mm512_loadu_si512(
                                unit + group * 256 + zbase * 64);
                            const __m512i raw1 = _mm512_loadu_si512(
                                unit + group * 256 + (zbase + 1) * 64);
                            const __m512i low0 =
                                decode_low_nibbles_avx512_static<DecodeKind>(
                                    raw0,
                                    decode_lut,
                                    mask_0F);
                            const __m512i low1 =
                                decode_low_nibbles_avx512_static<DecodeKind>(
                                    raw1,
                                    decode_lut,
                                    mask_0F);
                            const __m512i high0 =
                                decode_high_nibbles_avx512_static<DecodeKind>(
                                    raw0,
                                    decode_lut,
                                    mask_0F);
                            const __m512i high1 =
                                decode_high_nibbles_avx512_static<DecodeKind>(
                                    raw1,
                                    decode_lut,
                                    mask_0F);

#define ORDERED_2ROW_DOT_HALF(INT0, INT1, A, B0, B1)                           \
                            INT0 = _mm512_dpbusd_epi32(INT0, B0, A);               \
                            INT1 = _mm512_dpbusd_epi32(INT1, B1, A);
#define ORDERED_2ROW_DOT(ROW, BLOCK)                                           \
                            {                                                      \
                                const __m512i a_low = _mm512_set1_epi32(           \
                                    nativeActivationWord(BLOCK, group * 4));            \
                                ORDERED_2ROW_DOT_HALF(int##ROW##_0, int##ROW##_1,  \
                                    a_low, low0, low1)                             \
                                const __m512i a_high = _mm512_set1_epi32(          \
                                    nativeActivationWord(BLOCK, group * 4 + 16));       \
                                ORDERED_2ROW_DOT_HALF(int##ROW##_0, int##ROW##_1,  \
                                    a_high, high0, high1)                          \
                            }
                            ORDERED_2ROW_DOT(0, a0)
                            ORDERED_2ROW_DOT(1, a1)
#undef ORDERED_2ROW_DOT
#undef ORDERED_2ROW_DOT_HALF
                        }
                    }

                    int0_0 = correctNibbleDot512(int0_0, a0, weight_bias);
                    int0_1 = correctNibbleDot512(int0_1, a0, weight_bias);
                    int1_0 = correctNibbleDot512(int1_0, a1, weight_bias);
                    int1_1 = correctNibbleDot512(int1_1, a1, weight_bias);
                    // The original decoder-specialized M1 helper already
                    // proves ordinary halves for linear/identity metadata.
                    // Reuse it here so impossible IQ3_S/IQ4_XS factor masks
                    // need not stay live across eight integer dot chains.
                    // LUT keeps the original source-factor loader/equation.
                    const auto factors0 = loadNibbleFactors512(packed, chunk, kb, (zbase + 0) * 16);
                    const auto factors1 = loadNibbleFactors512(packed, chunk, kb, (zbase + 1) * 16);
                    const float a0_scale =
                        nativeQuantisedFP16ScaleToFP32(a0.d);
                    const float a1_scale =
                        nativeQuantisedFP16ScaleToFP32(a1.d);

                    if constexpr (IsAsymmetric)
                    {
                        partial0_0 =
                            accumulateCorrectedSingleScaleBlockAVX512(
                                partial0_0,
                                int0_0,
                                factors0.primary,
                                a0.sum_qs,
                                factors0.secondary,
                                a0_scale,
                                CPUProjectionNumericalPolicy::
                                    GPUAlignedExpert);
                        partial0_1 =
                            accumulateCorrectedSingleScaleBlockAVX512(
                                partial0_1,
                                int0_1,
                                factors1.primary,
                                a0.sum_qs,
                                factors1.secondary,
                                a0_scale,
                                CPUProjectionNumericalPolicy::
                                    GPUAlignedExpert);
                        partial1_0 =
                            accumulateCorrectedSingleScaleBlockAVX512(
                                partial1_0,
                                int1_0,
                                factors0.primary,
                                a1.sum_qs,
                                factors0.secondary,
                                a1_scale,
                                CPUProjectionNumericalPolicy::
                                    GPUAlignedExpert);
                        partial1_1 =
                            accumulateCorrectedSingleScaleBlockAVX512(
                                partial1_1,
                                int1_1,
                                factors1.primary,
                                a1.sum_qs,
                                factors1.secondary,
                                a1_scale,
                                CPUProjectionNumericalPolicy::
                                    GPUAlignedExpert);
                    }
                    else
                    {
                        partial0_0 = accumulateSingleScaleBlockAVX512(
                            partial0_0,
                            int0_0,
                            factors0.primary,
                            a0_scale,
                            CPUProjectionNumericalPolicy::GPUAlignedExpert);
                        partial0_1 = accumulateSingleScaleBlockAVX512(
                            partial0_1,
                            int0_1,
                            factors1.primary,
                            a0_scale,
                            CPUProjectionNumericalPolicy::GPUAlignedExpert);
                        partial1_0 = accumulateSingleScaleBlockAVX512(
                            partial1_0,
                            int1_0,
                            factors0.primary,
                            a1_scale,
                            CPUProjectionNumericalPolicy::GPUAlignedExpert);
                        partial1_1 = accumulateSingleScaleBlockAVX512(
                            partial1_1,
                            int1_1,
                            factors1.primary,
                            a1_scale,
                            CPUProjectionNumericalPolicy::GPUAlignedExpert);
                    }
                }

                if (k_tile == 0)
                {
                    reduced0_0 = partial0_0;
                    reduced0_1 = partial0_1;
                    reduced1_0 = partial1_0;
                    reduced1_1 = partial1_1;
                }
                else
                {
                    reduced0_0 = addOrderedAVX512(reduced0_0, partial0_0);
                    reduced0_1 = addOrderedAVX512(reduced0_1, partial0_1);
                    reduced1_0 = addOrderedAVX512(reduced1_0, partial1_0);
                    reduced1_1 = addOrderedAVX512(reduced1_1, partial1_1);
                }
            }

            _mm512_storeu_ps(C_row0 + zbase * 16, reduced0_0);
            _mm512_storeu_ps(C_row0 + (zbase + 1) * 16, reduced0_1);
            _mm512_storeu_ps(C_row1 + zbase * 16, reduced1_0);
            _mm512_storeu_ps(C_row1 + (zbase + 1) * 16, reduced1_1);
        }
    }

    /** @brief Dispatch the two-row ordered nibble tree once per chunk. */
    inline void dispatch_2row_native_avx512_ordered_partitions(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile,
        const __m512i decode_lut)
    {
        if (projectCodedNibbleAVX512<2, multi_scale::Reduction::OrderedPartitions>(packed,
                std::array{A_q8_row0, A_q8_row1}, std::array{C_row0, C_row1}, chunk, 0, K_blocks, decode_lut, false,
                k_tiles, k_blocks_per_tile))
            return;
#define DISPATCH_ORDERED_2ROW(DECODE_KIND)                                     \
        if (packed.is_asymmetric)                                              \
            return gemm_2row_native_avx512_ordered_partitions<                 \
                DECODE_KIND, true>(                                            \
                packed, A_q8_row0, A_q8_row1, C_row0, C_row1, chunk,          \
                K_blocks, k_tiles, k_blocks_per_tile, decode_lut);             \
        return gemm_2row_native_avx512_ordered_partitions<                     \
            DECODE_KIND, false>(                                               \
            packed, A_q8_row0, A_q8_row1, C_row0, C_row1, chunk,              \
            K_blocks, k_tiles, k_blocks_per_tile, decode_lut)

        switch (nibbleDecodeKind(packed.codebook_id))
        {
        case NibbleDecodeKind::LUT:
            DISPATCH_ORDERED_2ROW(NibbleDecodeKind::LUT);
        case NibbleDecodeKind::Q4_0_LINEAR:
            DISPATCH_ORDERED_2ROW(NibbleDecodeKind::Q4_0_LINEAR);
        case NibbleDecodeKind::Q4_1_IDENTITY:
            DISPATCH_ORDERED_2ROW(NibbleDecodeKind::Q4_1_IDENTITY);
        case NibbleDecodeKind::Q2_0:
            DISPATCH_ORDERED_2ROW(NibbleDecodeKind::Q2_0);
        }
#undef DISPATCH_ORDERED_2ROW
        throw std::logic_error("Unknown NativeQuantised nibble decode kind");
    }

    /**
     * @brief Resolved WideRows tile retaining three rows and two segments.
     * @tparam DecodeKind Original prepared nibble decoder.
     * @tparam IsAsymmetric Original scale/min correction policy.
     * @param packed Original owned or workspace-bound prepared weights.
     * @param A_q8_row0 First immutable Q8 row.
     * @param A_q8_row1 Second immutable Q8 row.
     * @param A_q8_row2 Third immutable Q8 row; no fourth row is read.
     * @param C_row0 First complete output chunk.
     * @param C_row1 Second complete output chunk.
     * @param C_row2 Third complete output chunk.
     * @param chunk Original N64 panel.
     * @param K_blocks Original logical K-block extent.
     * @param k_tiles Original fixed ordered partition count.
     * @param k_blocks_per_tile Original consecutive block extent per partition.
     * @param decode_lut Original nonlinear nibble decoder table.
     *
     * Six independent dot chains preserve the generic three-row column width.
     * Each partition still begins at positive zero; the first partial is assigned
     * and later partials left-fold in increasing order. The two-row body is not
     * generalized or rewritten. Keep this per-decoder/asymmetry specialization
     * as a normal optimization unit rather than forcing all variants into one
     * giant dispatcher. Zero hot spills remains a compiled qualification gate.
     */
    template <NibbleDecodeKind DecodeKind, bool IsAsymmetric>
    inline void gemm_3row_native_avx512_ordered_partitions(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        const Q8_1Block *A_q8_row2,
        float *C_row0,
        float *C_row1,
        float *C_row2,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile,
        const __m512i decode_lut)
    {
        const int weight_bias = DecodeKind == NibbleDecodeKind::Q4_0_LINEAR ? 8 : DecodeKind == NibbleDecodeKind::Q2_0 ? 1 : DecodeKind == NibbleDecodeKind::LUT ? 128 : 0;
        const __m512i mask_0F = _mm512_set1_epi8(0x0F);


        for (int zbase = 0; zbase < 4; zbase += 2)
        {
            __m512 reduced0_0 = _mm512_setzero_ps();
            __m512 reduced0_1 = _mm512_setzero_ps();
            __m512 reduced1_0 = _mm512_setzero_ps();
            __m512 reduced1_1 = _mm512_setzero_ps();
            __m512 reduced2_0 = _mm512_setzero_ps();
            __m512 reduced2_1 = _mm512_setzero_ps();

            /*
             * Preserve six independent dot chains: three rows share each
             * decoded vector across two adjacent sixteen-column segments.
             * Keep each original ordered reduction local to this half chunk.
             * Compiler allocation must be qualified in both actual owners.
             */
            for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
            {
                __m512 partial0_0 = _mm512_setzero_ps();
                __m512 partial0_1 = _mm512_setzero_ps();
                __m512 partial1_0 = _mm512_setzero_ps();
                __m512 partial1_1 = _mm512_setzero_ps();
                __m512 partial2_0 = _mm512_setzero_ps();
                __m512 partial2_1 = _mm512_setzero_ps();
                const int kb_start = k_tile * k_blocks_per_tile;
                const int kb_end = std::min(
                    kb_start + k_blocks_per_tile, K_blocks);

                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const auto *unit = packed.admittedBlockUnit(chunk, kb);
                    const Q8_1Block &a0 = A_q8_row0[kb];
                    const Q8_1Block &a1 = A_q8_row1[kb];
                    const Q8_1Block &a2 = A_q8_row2[kb];
                    __m512i int0_0 = _mm512_setzero_si512();
                    __m512i int0_1 = _mm512_setzero_si512();
                    __m512i int1_0 = _mm512_setzero_si512();
                    __m512i int1_1 = _mm512_setzero_si512();
                    __m512i int2_0 = _mm512_setzero_si512();
                    __m512i int2_1 = _mm512_setzero_si512();

                    if constexpr (DecodeKind == NibbleDecodeKind::Q2_0)
                    {
                        const Q8_1Block *const acts[3] = {&a0, &a1, &a2};
                        __m512i *acc0[3] = {&int0_0, &int1_0, &int2_0};
                        __m512i *acc1[3] = {&int0_1, &int1_1, &int2_1};
                        dotQ2_0SubchunkAVX512<3>(unit, zbase, acts, acc0);
                        dotQ2_0SubchunkAVX512<3>(unit, zbase + 1, acts, acc1);
                    }
                    else
                    {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (int group = 0; group < 4; ++group)
                        {
                            const __m512i raw0 = _mm512_loadu_si512(
                                unit + group * 256 + zbase * 64);
                            const __m512i raw1 = _mm512_loadu_si512(
                                unit + group * 256 + (zbase + 1) * 64);
                            const __m512i low0 =
                                decode_low_nibbles_avx512_static<DecodeKind>(
                                    raw0,
                                    decode_lut,
                                    mask_0F);
                            const __m512i low1 =
                                decode_low_nibbles_avx512_static<DecodeKind>(
                                    raw1,
                                    decode_lut,
                                    mask_0F);
                            const __m512i high0 =
                                decode_high_nibbles_avx512_static<DecodeKind>(
                                    raw0,
                                    decode_lut,
                                    mask_0F);
                            const __m512i high1 =
                                decode_high_nibbles_avx512_static<DecodeKind>(
                                    raw1,
                                    decode_lut,
                                    mask_0F);

#define ORDERED_3ROW_DOT(ROW, BLOCK)                                           \
                            {                                                      \
                                const __m512i a_low = _mm512_set1_epi32(           \
                                    nativeActivationWord(BLOCK, group * 4));    \
                                int##ROW##_0 = _mm512_dpbusd_epi32(                \
                                    int##ROW##_0, low0, a_low);                    \
                                int##ROW##_1 = _mm512_dpbusd_epi32(                \
                                    int##ROW##_1, low1, a_low);                    \
                                const __m512i a_high = _mm512_set1_epi32(          \
                                    nativeActivationWord(                       \
                                        BLOCK, group * 4 + 16));                   \
                                int##ROW##_0 = _mm512_dpbusd_epi32(                \
                                    int##ROW##_0, high0, a_high);                  \
                                int##ROW##_1 = _mm512_dpbusd_epi32(                \
                                    int##ROW##_1, high1, a_high);                  \
                            }
                            ORDERED_3ROW_DOT(0, a0)
                            ORDERED_3ROW_DOT(1, a1)
                            ORDERED_3ROW_DOT(2, a2)
#undef ORDERED_3ROW_DOT
                        }
                    }

                    // Retire one segment's INT values before loading the next
                    // segment's correction metadata. The original source-factor
                    // scale loader and exact contribution helpers remain sole
                    // arithmetic authority; no combined scale/min expression.
#define ORDERED_3ROW_FOLD_SEGMENT(SEGMENT)                                    \
                    {                                                        \
                        int0_##SEGMENT = correctNibbleDot512(int0_##SEGMENT, a0, weight_bias); \
                        int1_##SEGMENT = correctNibbleDot512(int1_##SEGMENT, a1, weight_bias); \
                        int2_##SEGMENT = correctNibbleDot512(int2_##SEGMENT, a2, weight_bias); \
                        const auto factors = loadNibbleFactors512(packed, chunk, kb, (zbase + SEGMENT) * 16); \
                        const float a0_scale = nativeQuantisedFP16ScaleToFP32(a0.d); \
                        const float a1_scale = nativeQuantisedFP16ScaleToFP32(a1.d); \
                        const float a2_scale = nativeQuantisedFP16ScaleToFP32(a2.d); \
                        if constexpr (IsAsymmetric)                         \
                        {                                                    \
                            partial0_##SEGMENT = accumulateCorrectedSingleScaleBlockAVX512( \
                                partial0_##SEGMENT, int0_##SEGMENT, factors.primary,  \
                                a0.sum_qs, factors.secondary, a0_scale,                \
                                CPUProjectionNumericalPolicy::GPUAlignedExpert); \
                            partial1_##SEGMENT = accumulateCorrectedSingleScaleBlockAVX512( \
                                partial1_##SEGMENT, int1_##SEGMENT, factors.primary,  \
                                a1.sum_qs, factors.secondary, a1_scale,                \
                                CPUProjectionNumericalPolicy::GPUAlignedExpert); \
                            partial2_##SEGMENT = accumulateCorrectedSingleScaleBlockAVX512( \
                                partial2_##SEGMENT, int2_##SEGMENT, factors.primary,  \
                                a2.sum_qs, factors.secondary, a2_scale,                \
                                CPUProjectionNumericalPolicy::GPUAlignedExpert); \
                        }                                                    \
                        else                                                 \
                        {                                                    \
                            partial0_##SEGMENT = accumulateSingleScaleBlockAVX512( \
                                partial0_##SEGMENT, int0_##SEGMENT, factors.primary, a0_scale, \
                                CPUProjectionNumericalPolicy::GPUAlignedExpert); \
                            partial1_##SEGMENT = accumulateSingleScaleBlockAVX512( \
                                partial1_##SEGMENT, int1_##SEGMENT, factors.primary, a1_scale, \
                                CPUProjectionNumericalPolicy::GPUAlignedExpert); \
                            partial2_##SEGMENT = accumulateSingleScaleBlockAVX512( \
                                partial2_##SEGMENT, int2_##SEGMENT, factors.primary, a2_scale, \
                                CPUProjectionNumericalPolicy::GPUAlignedExpert); \
                        }                                                    \
                    }
                    ORDERED_3ROW_FOLD_SEGMENT(0)
                    ORDERED_3ROW_FOLD_SEGMENT(1)
#undef ORDERED_3ROW_FOLD_SEGMENT
                }

                if (k_tile == 0)
                {
                    reduced0_0 = partial0_0;
                    reduced0_1 = partial0_1;
                    reduced1_0 = partial1_0;
                    reduced1_1 = partial1_1;
                    reduced2_0 = partial2_0;
                    reduced2_1 = partial2_1;
                }
                else
                {
                    reduced0_0 = addOrderedAVX512(reduced0_0, partial0_0);
                    reduced0_1 = addOrderedAVX512(reduced0_1, partial0_1);
                    reduced1_0 = addOrderedAVX512(reduced1_0, partial1_0);
                    reduced1_1 = addOrderedAVX512(reduced1_1, partial1_1);
                    reduced2_0 = addOrderedAVX512(reduced2_0, partial2_0);
                    reduced2_1 = addOrderedAVX512(reduced2_1, partial2_1);
                }
            }

            _mm512_storeu_ps(C_row0 + zbase * 16, reduced0_0);
            _mm512_storeu_ps(C_row0 + (zbase + 1) * 16, reduced0_1);
            _mm512_storeu_ps(C_row1 + zbase * 16, reduced1_0);
            _mm512_storeu_ps(C_row1 + (zbase + 1) * 16, reduced1_1);
            _mm512_storeu_ps(C_row2 + zbase * 16, reduced2_0);
            _mm512_storeu_ps(C_row2 + (zbase + 1) * 16, reduced2_1);
        }
    }

    /**
     * @brief Select the immutable decoder/asymmetry specialization once per panel.
     * @param packed Original prepared layout and source-factor authority.
     * @param A_q8_row0 First Q8 row in the tile.
     * @param A_q8_row1 Second Q8 row in the tile.
     * @param A_q8_row2 Third Q8 row in the tile.
     * @param C_row0 First complete N64 destination or caller-owned tail scratch.
     * @param C_row1 Second complete N64 destination or caller-owned tail scratch.
     * @param C_row2 Third complete N64 destination or caller-owned tail scratch.
     * @param chunk Original N64 panel index.
     * @param K_blocks Original live activation block count.
     * @param k_tiles Fixed ordered partition count from the admitted plan.
     * @param k_blocks_per_tile Original consecutive blocks per partition.
     * @param decode_lut Original prepared codebook decode table.
     * @throws std::logic_error For conflicting source/encoding/asymmetry metadata.
     */
    inline void dispatch_3row_native_avx512_ordered_partitions(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        const Q8_1Block *A_q8_row2,
        float *C_row0,
        float *C_row1,
        float *C_row2,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile,
        const __m512i decode_lut)
    {
        // These are prepared-format consistency checks, not a numerical
        // alternative. The existing source/codebook authority admits exactly
        // the canonical nibble families; source aliases retain their original
        // factor loader and bank. No unsupported Cartesian product is created.
        if (!packed.usesNibbleLUT() || !is_nibble_lut_format(packed.codebook_id))
            throw std::logic_error(
                "CPU ordered three-row dispatch requires canonical nibble prepared encoding");
        if (projectCodedNibbleAVX512<3, multi_scale::Reduction::OrderedPartitions>(packed,
                std::array{A_q8_row0, A_q8_row1, A_q8_row2}, std::array{C_row0, C_row1, C_row2}, chunk, 0, K_blocks,
                decode_lut, false, k_tiles, k_blocks_per_tile))
            return;
        static_assert(native_quantised_formats::IQ4_XS.is_asymmetric ==
                      native_quantised_formats::IQ4_NL.is_asymmetric);
        static_assert(native_quantised_formats::Q4_K.is_asymmetric ==
                      native_quantised_formats::Q4_1.is_asymmetric);
#define DISPATCH_ORDERED_3ROW(DECODE_KIND, FORMAT)                              \
        if (packed.is_asymmetric != native_quantised_formats::FORMAT.is_asymmetric) \
            throw std::logic_error(                                           \
                "CPU ordered three-row nibble decoder/asymmetry metadata mismatch: " #FORMAT); \
        return gemm_3row_native_avx512_ordered_partitions<                      \
            DECODE_KIND, native_quantised_formats::FORMAT.is_asymmetric>(      \
            packed, A_q8_row0, A_q8_row1, A_q8_row2,                            \
            C_row0, C_row1, C_row2, chunk,                                     \
            K_blocks, k_tiles, k_blocks_per_tile, decode_lut)

        switch (nibbleDecodeKind(packed.codebook_id))
        {
        case NibbleDecodeKind::LUT:
            DISPATCH_ORDERED_3ROW(NibbleDecodeKind::LUT, IQ4_NL);
        case NibbleDecodeKind::Q4_0_LINEAR:
            DISPATCH_ORDERED_3ROW(NibbleDecodeKind::Q4_0_LINEAR, Q4_0);
        case NibbleDecodeKind::Q4_1_IDENTITY:
            DISPATCH_ORDERED_3ROW(NibbleDecodeKind::Q4_1_IDENTITY, Q4_1);
        case NibbleDecodeKind::Q2_0:
            DISPATCH_ORDERED_3ROW(NibbleDecodeKind::Q2_0, Q2_0);
        }
#undef DISPATCH_ORDERED_3ROW
        throw std::logic_error("Unknown NativeQuantised nibble decode kind");
    }

    /**
     * @brief Dispatch one immutable policy/decode pair by tensor layout.
     * @tparam DecodeKind Compile-time nibble decoder.
     * @tparam Policy Compile-time FP publication policy.
     */
    template <
        NibbleDecodeKind DecodeKind,
        CPUProjectionNumericalPolicy Policy>
    inline void dispatch_native_avx512_chunk_layout(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int kb_start,
        int kb_end,
        const __m512i decode_lut,
        bool accumulate,
        const uint8_t *next_chunk_data = nullptr)
    {
        if (packed.is_asymmetric)
        {
            return gemv_native_quantised_avx512_chunk_native<
                DecodeKind, Policy, true>(
                packed,
                A_q8,
                C,
                chunk,
                kb_start,
                kb_end,
                decode_lut,
                accumulate,
                next_chunk_data);
        }
        return gemv_native_quantised_avx512_chunk_native<
            DecodeKind, Policy, false>(
            packed,
            A_q8,
            C,
            chunk,
            kb_start,
            kb_end,
            decode_lut,
            accumulate,
            next_chunk_data);
    }

    /**
     * @brief Dispatch one compile-time decoder by immutable FP policy.
     * @tparam DecodeKind Compile-time nibble decoder.
     */
    template <NibbleDecodeKind DecodeKind>
    inline void dispatch_native_avx512_chunk_policy(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int kb_start,
        int kb_end,
        const __m512i decode_lut,
        bool accumulate,
        const uint8_t *next_chunk_data = nullptr)
    {
        switch (packed.numerical_policy)
        {
        case CPUProjectionNumericalPolicy::BackendNative:
            return dispatch_native_avx512_chunk_layout<
                DecodeKind, CPUProjectionNumericalPolicy::BackendNative>(
                packed,
                A_q8,
                C,
                chunk,
                kb_start,
                kb_end,
                decode_lut,
                accumulate,
                next_chunk_data);
        case CPUProjectionNumericalPolicy::GPUAlignedExpert:
            return dispatch_native_avx512_chunk_layout<
                DecodeKind, CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed,
                A_q8,
                C,
                chunk,
                kb_start,
                kb_end,
                decode_lut,
                accumulate,
                next_chunk_data);
        }
        throw std::logic_error("Unknown CPU projection numerical policy");
    }

    /**
     * @brief Dispatch immutable prepared-tensor properties outside the K loop.
     *
     * Decode semantics, numerical policy, and asymmetric layout cannot change
     * after weight preparation. Specializing them once here prevents their
     * mutually exclusive decode and scale/min programs from adding branches or
     * competing for vector registers in every block of the regular and
     * ExpertOverlay kernels.
     */
    template<bool Bounded = false>
    inline void gemv_native_quantised_avx512_chunk_native(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int kb_start,
        int kb_end,
        const __m512i decode_lut,
        bool accumulate = false,
        int columns = 64,
        const uint8_t *next_chunk_data = nullptr)
    {
        if constexpr (Bounded)
        {
            if (columns < 64)
            {
                alignas(64) float tmp[64]{};
                if (accumulate)
                    std::memcpy(tmp, C, static_cast<std::size_t>(columns) * sizeof(float));
                gemv_native_quantised_avx512_chunk_native<false>(
                    packed, A_q8, tmp, chunk, kb_start, kb_end, decode_lut, accumulate, 64, next_chunk_data);
                std::memcpy(C, tmp, static_cast<std::size_t>(columns) * sizeof(float));
                return;
            }
        }
        (void)columns;
        if (projectCodedNibbleAVX512(packed, std::array{A_q8}, std::array{C}, chunk, kb_start, kb_end,
                                     decode_lut, accumulate, 1, 0, next_chunk_data))
            return;
        switch (nibbleDecodeKind(packed.codebook_id))
        {
        case NibbleDecodeKind::LUT:
            return dispatch_native_avx512_chunk_policy<
                NibbleDecodeKind::LUT>(
                packed,
                A_q8,
                C,
                chunk,
                kb_start,
                kb_end,
                decode_lut,
                accumulate,
                next_chunk_data);
        case NibbleDecodeKind::Q4_0_LINEAR:
            return dispatch_native_avx512_chunk_policy<
                NibbleDecodeKind::Q4_0_LINEAR>(
                packed,
                A_q8,
                C,
                chunk,
                kb_start,
                kb_end,
                decode_lut,
                accumulate,
                next_chunk_data);
        case NibbleDecodeKind::Q4_1_IDENTITY:
            return dispatch_native_avx512_chunk_policy<
                NibbleDecodeKind::Q4_1_IDENTITY>(
                packed,
                A_q8,
                C,
                chunk,
                kb_start,
                kb_end,
                decode_lut,
                accumulate,
                next_chunk_data);
        case NibbleDecodeKind::Q2_0:
            return dispatch_native_avx512_chunk_policy<
                NibbleDecodeKind::Q2_0>(
                packed,
                A_q8,
                C,
                chunk,
                kb_start,
                kb_end,
                decode_lut,
                accumulate,
                next_chunk_data);
        }
        throw std::logic_error("Unknown NativeQuantised nibble decode kind");
    }

    // =========================================================================
    // AVX-512 non-nibble GEMV: Q8 uses its native signed byte interleave.
    // Q5 and the coded source formats dispatch to their own native leaves.

    /**
     * @brief Dispatch one non-nibble AVX-512 chunk by prepared encoding.
     *
     * Loads the native signed Q8 bytes directly from the interleaved buffer.
     * 8 groups × 4 K-elements per group = 32 K-elements per block.
     *
     * @param accumulate Load `C` as the initial FP32 accumulator. This contract
     *        is shared by signed Q8 and native Q6 prepared encodings.
     */
    template<bool Bounded = false>
    inline void gemv_native_quantised_avx512_chunk_non_nibble(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate = false,
        int columns = 64,
        int next_chunk = -1,
        const uint8_t *next_chunk_data = nullptr,
        int stream_end = -1)
    {
        if constexpr (Bounded)
        {
            if (columns < 64)
            {
                alignas(64) float tmp[64]{};
                if (accumulate)
                    std::memcpy(tmp, C, static_cast<size_t>(columns) * sizeof(float));
                gemv_native_quantised_avx512_chunk_non_nibble<false>(
                    packed, A_q8, tmp, chunk, kb_start, kb_end, accumulate, 64, next_chunk, next_chunk_data, stream_end);
                std::memcpy(C, tmp, static_cast<size_t>(columns) * sizeof(float));
                return;
            }
        }
        (void)columns;
        const int pf_end = (stream_end > kb_end) ? stream_end : kb_end;
        const uint8_t *const next_chunk_base = (next_chunk_data != nullptr)
            ? next_chunk_data
            : ((next_chunk >= 0) ? (packed.interleavedBase() + packed.blockOffset(next_chunk, 0)) : nullptr);
        if (packed.usesCompactMultiScale())
        {
            if (next_chunk_base != nullptr)
            {
                if (packed.codebook_id >= 9 && packed.codebook_id <= 17 &&
                    multi_scale::avx512_compact::dispatchCompactM1AVX512WithPrefetch<multi_scale::Reduction::Contiguous>(
                        packed, A_q8, C, chunk, kb_start, kb_end, accumulate, 1, 0, next_chunk_base))
                    return;
#if defined(__AVX2__)
                if (packed.codebook_id == 7)
                {
                    multi_scale::x86::singleScaleRowsWithPrefetch<7, 16, 1, multi_scale::Reduction::Contiguous>(
                        packed, std::array{A_q8}, std::array{C}, chunk, kb_start, kb_end, accumulate, 1, 0, next_chunk_base);
                    return;
                }
#endif
            }
            multi_scale::dispatch<16>(packed, std::array{A_q8}, std::array{C},
                                      chunk, kb_start, kb_end, accumulate, 64);
            return;
        }
        if (packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale)
            return q5::dispatch<16>(packed, std::array{A_q8},
                std::array{C}, chunk, kb_start, kb_end, accumulate, 0, next_chunk_base, stream_end);
        if (packed.usesQ6KNativeDualScale())
        {
            gemvQ6KNativeAVX512Chunk(
                packed, A_q8, C, chunk, kb_start, kb_end, accumulate, next_chunk_base, stream_end);
            return;
        }
        if (!packed.usesSignedInt8SingleScale())
            throw std::invalid_argument(
                "AVX-512 non-nibble GEMV received an unsupported packed encoding");

        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
        const int bpr = packed.blocks_per_row;
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        auto run_loop = [&]<bool GPUAligned, bool UseT1>() noexcept {
            __m512 fp_acc0 = accumulate ? _mm512_loadu_ps(C) : _mm512_setzero_ps();
            __m512 fp_acc1 = accumulate ? _mm512_loadu_ps(C + 16) : _mm512_setzero_ps();
            __m512 fp_acc2 = accumulate ? _mm512_loadu_ps(C + 32) : _mm512_setzero_ps();
            __m512 fp_acc3 = accumulate ? _mm512_loadu_ps(C + 48) : _mm512_setzero_ps();

            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const Q8_1Block &a_blk = A_q8[kb];
                const float a_scale = nativeQuantisedFP16ScaleToFP32(a_blk.d);
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const char *const pf_t1 = avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                    unit, next_chunk_base, kb, pf_end, bpr, pf_dist, block_stride);
                const char *const pf_t0 = UseT1
                    ? avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                          unit, next_chunk_base, kb, pf_end, bpr, pf_l1, block_stride)
                    : nullptr;

                __m512i int_acc0 = _mm512_setzero_si512();
                __m512i int_acc1 = _mm512_setzero_si512();
                __m512i int_acc2 = _mm512_setzero_si512();
                __m512i int_acc3 = _mm512_setzero_si512();

                // 8 groups × 4 K-elements each = 32 K-elements per block.
                // Each group loads pre-decoded signed INT8 in VNNI-interleaved order.
                // On large-L2 cores (>= 1.5 MiB), dual-level T1 (~34 KiB ahead into L2) +
                // T0 (~4 KiB ahead into L1d) eliminates 4 KiB page-crossing and L2->L1 latency;
                // on smaller L2 cores, issue 256B-stride _MM_HINT_T0 prefetches.
#pragma GCC unroll 8
                for (int group = 0; group < 8; ++group)
                {
                    const size_t goff = static_cast<size_t>(group) * 256u;
                    const uint8_t *const gp = unit + goff;
                    if constexpr (UseT1)
                    {
                        if (pf_t1 != nullptr)
                        {
                            const char *const pfg = pf_t1 + goff;
                            _mm_prefetch(pfg + 0, _MM_HINT_T1);
                            _mm_prefetch(pfg + 64, _MM_HINT_T1);
                            _mm_prefetch(pfg + 128, _MM_HINT_T1);
                            _mm_prefetch(pfg + 192, _MM_HINT_T1);
                        }
                        if (pf_t0 != nullptr && (group & 1) == 0)
                        {
                            const char *const pfg0 = pf_t0 + goff;
                            _mm_prefetch(pfg0 + 0, _MM_HINT_T0);
                            _mm_prefetch(pfg0 + 128, _MM_HINT_T0);
                        }
                    }
                    else if (pf_t1 != nullptr)
                    {
                        _mm_prefetch(pf_t1 + goff, _MM_HINT_T0);
                    }
                    const __m512i a_bcast = _mm512_set1_epi32(nativeActivationWord(a_blk, group * 4));
                    int_acc0 = _mm512_dpbusd_epi32(int_acc0, _mm512_xor_si512(_mm512_load_si512(gp + 0), sign_bit), a_bcast);
                    int_acc1 = _mm512_dpbusd_epi32(int_acc1, _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit), a_bcast);
                    int_acc2 = _mm512_dpbusd_epi32(int_acc2, _mm512_xor_si512(_mm512_load_si512(gp + 128), sign_bit), a_bcast);
                    int_acc3 = _mm512_dpbusd_epi32(int_acc3, _mm512_xor_si512(_mm512_load_si512(gp + 192), sign_bit), a_bcast);
                }
                if constexpr (UseT1)
                {
                    if (pf_t1 != nullptr)
                    {
                        _mm_prefetch(pf_t1 + scale_off, _MM_HINT_T1);
                        _mm_prefetch(pf_t1 + scale_off + 64, _MM_HINT_T1);
                    }
                    if (pf_t0 != nullptr)
                    {
                        _mm_prefetch(pf_t0 + scale_off, _MM_HINT_T0);
                        _mm_prefetch(pf_t0 + scale_off + 64, _MM_HINT_T0);
                    }
                }
                else if (pf_t1 != nullptr)
                {
                    _mm_prefetch(pf_t1 + scale_off, _MM_HINT_T0);
                }

                const __m512i bias = q8WeightBias512(a_blk);
                int_acc0 = _mm512_sub_epi32(int_acc0, bias);
                int_acc1 = _mm512_sub_epi32(int_acc1, bias);
                int_acc2 = _mm512_sub_epi32(int_acc2, bias);
                int_acc3 = _mm512_sub_epi32(int_acc3, bias);
                const uint16_t *const b_scales = reinterpret_cast<const uint16_t *>(unit + scale_off);
                const __m512 scale0 = loadScales512(packed, b_scales);
                const __m512 scale1 = loadScales512(packed, b_scales + 16);
                const __m512 scale2 = loadScales512(packed, b_scales + 32);
                const __m512 scale3 = loadScales512(packed, b_scales + 48);

                fp_acc0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp_acc0, int_acc0, scale0, a_scale);
                fp_acc1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp_acc1, int_acc1, scale1, a_scale);
                fp_acc2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp_acc2, int_acc2, scale2, a_scale);
                fp_acc3 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp_acc3, int_acc3, scale3, a_scale);
            }

            _mm512_storeu_ps(C, fp_acc0);
            _mm512_storeu_ps(C + 16, fp_acc1);
            _mm512_storeu_ps(C + 32, fp_acc2);
            _mm512_storeu_ps(C + 48, fp_acc3);
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            if (use_t1)
                run_loop.template operator()<true, true>();
            else
                run_loop.template operator()<true, false>();
        }
        else
        {
            if (use_t1)
                run_loop.template operator()<false, true>();
            else
                run_loop.template operator()<false, false>();
        }
    }

    /**
     * @brief Multi-chunk GEMV processing a block of consecutive N-chunks.
     *
     * Processes n_block_chunks consecutive 64-column chunks with L2 prefetch.
     */
    inline void gemv_native_quantised_avx512_block(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk_start,
        int chunk_count,
        int K_blocks,
        int N,
        const __m512i decode_lut)
    {
        const bool use_nibble_lut = packed.usesNibbleLUT();

        for (int ci = 0; ci < chunk_count; ++ci)
        {
            int chunk = chunk_start + ci;
            int n_start = chunk * 64;
            int n_cols = std::min(64, N - n_start);

            const int next_chunk = (ci + 1 < chunk_count) ? (chunk + 1) : -1;
            const uint8_t *const next_chunk_data = (next_chunk >= 0)
                ? (packed.interleavedBase() + packed.blockOffset(next_chunk, 0))
                : nullptr;

            // Prefetch next chunk's first group data into L2
            if (next_chunk >= 0)
            {
                _mm_prefetch(reinterpret_cast<const char *>(packed.interleavedB(next_chunk, 0, 0, 0)),
                             _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(packed.blockUnit(next_chunk, 0) + packed.data_stride),
                             _MM_HINT_T1);
            }

            if (n_cols < 64)
            {
                // Tail chunk: kernel writes 64 floats, but only n_cols are valid.
                // Use a temp buffer to avoid overflowing the caller's C buffer.
                alignas(64) float tmp[64];
                if (use_nibble_lut)
                    gemv_native_quantised_avx512_chunk_native(packed, A_q8, tmp, chunk, 0, K_blocks, decode_lut, false, 64, next_chunk_data);
                else
                    gemv_native_quantised_avx512_chunk_non_nibble(packed, A_q8, tmp, chunk, 0, K_blocks, false, 64, next_chunk, next_chunk_data);
                std::memcpy(C + n_start, tmp, n_cols * sizeof(float));
            }
            else
            {
                if (use_nibble_lut)
                    gemv_native_quantised_avx512_chunk_native(packed, A_q8, C + n_start, chunk, 0, K_blocks, decode_lut, false, 64, next_chunk_data);
                else
                    gemv_native_quantised_avx512_chunk_non_nibble(packed, A_q8, C + n_start, chunk, 0, K_blocks, false, 64, next_chunk, next_chunk_data);
            }
        }
    }

#endif // __AVX512F__ && __AVX512VNNI__ && __AVX512BW__

    /**
     * @brief Reduce one 64-column K-tile partial stream in decode order.
     *
     * @tparam Policy Prepared arithmetic; only GPUAligned pins NaN operands.
     * @param base          Address of tile zero. Consecutive tiles are 64
     *                      floats apart.
     * @param destination   Final output address for this N chunk.
     * @param valid_columns Number of valid columns in the chunk, in [1, 64].
     * @param k_tiles       Number of K partials to combine, at least two.
     * @param use_avx512    True only when runtime dispatch selected AVX512.
     *
     * Serial decode and grouped verifier kernels both partition long K in the
     * same way. Batch invariance therefore depends on adding tile 0, tile 1,
     * and so on in exactly this order for every FP32 lane. Keeping the reduction
     * here gives all callers one implementation of that contract.
     *
     * The runtime ISA branch is intentional. An AVX512 build can be launched
     * with AVX2 runtime dispatch for training or deployment, and that regime
     * must execute AVX2 instructions throughout the kernel rather than quietly
     * using an AVX512 reduction compiled into the binary.
     */
    template <CPUProjectionNumericalPolicy Policy>
    inline void reduceNativeQuantisedKTilePartialsExactImpl(
        const float *base,
        float *destination,
        int valid_columns,
        int k_tiles,
        bool use_avx512)
    {
#if defined(__AVX512F__)
        if (use_avx512)
        {
            __m512 sum0 = _mm512_loadu_ps(base);
            __m512 sum1 = _mm512_loadu_ps(base + 16);
            __m512 sum2 = _mm512_loadu_ps(base + 32);
            __m512 sum3 = _mm512_loadu_ps(base + 48);
            for (int kt = 1; kt < k_tiles; ++kt)
            {
                if (kt + 2 < k_tiles)
                {
                    const char *pf = reinterpret_cast<const char *>(base + static_cast<size_t>(kt + 2) * 64);
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf + 64, _MM_HINT_T0);
                    _mm_prefetch(pf + 128, _MM_HINT_T0);
                    _mm_prefetch(pf + 192, _MM_HINT_T0);
                }
                const float *src = base + static_cast<size_t>(kt) * 64;
                sum0 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX512(sum0, _mm512_loadu_ps(src))
                    : _mm512_add_ps(sum0, _mm512_loadu_ps(src)));
                sum1 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX512(sum1, _mm512_loadu_ps(src + 16))
                    : _mm512_add_ps(sum1, _mm512_loadu_ps(src + 16)));
                sum2 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX512(sum2, _mm512_loadu_ps(src + 32))
                    : _mm512_add_ps(sum2, _mm512_loadu_ps(src + 32)));
                sum3 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX512(sum3, _mm512_loadu_ps(src + 48))
                    : _mm512_add_ps(sum3, _mm512_loadu_ps(src + 48)));
            }

            if (valid_columns < 64)
            {
                alignas(64) float temporary[64];
                _mm512_store_ps(temporary, sum0);
                _mm512_store_ps(temporary + 16, sum1);
                _mm512_store_ps(temporary + 32, sum2);
                _mm512_store_ps(temporary + 48, sum3);
                std::memcpy(
                    destination,
                    temporary,
                    static_cast<size_t>(valid_columns) * sizeof(float));
            }
            else
            {
                _mm512_storeu_ps(destination, sum0);
                _mm512_storeu_ps(destination + 16, sum1);
                _mm512_storeu_ps(destination + 32, sum2);
                _mm512_storeu_ps(destination + 48, sum3);
            }
            return;
        }
#else
        (void)use_avx512;
#endif

        __m256 sum0 = _mm256_loadu_ps(base);
        __m256 sum1 = _mm256_loadu_ps(base + 8);
        __m256 sum2 = _mm256_loadu_ps(base + 16);
        __m256 sum3 = _mm256_loadu_ps(base + 24);
        __m256 sum4 = _mm256_loadu_ps(base + 32);
        __m256 sum5 = _mm256_loadu_ps(base + 40);
        __m256 sum6 = _mm256_loadu_ps(base + 48);
        __m256 sum7 = _mm256_loadu_ps(base + 56);
        for (int kt = 1; kt < k_tiles; ++kt)
        {
            const float *src = base + static_cast<size_t>(kt) * 64;
            sum0 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX2(sum0, _mm256_loadu_ps(src))
                    : _mm256_add_ps(sum0, _mm256_loadu_ps(src)));
            sum1 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX2(sum1, _mm256_loadu_ps(src + 8))
                    : _mm256_add_ps(sum1, _mm256_loadu_ps(src + 8)));
            sum2 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX2(sum2, _mm256_loadu_ps(src + 16))
                    : _mm256_add_ps(sum2, _mm256_loadu_ps(src + 16)));
            sum3 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX2(sum3, _mm256_loadu_ps(src + 24))
                    : _mm256_add_ps(sum3, _mm256_loadu_ps(src + 24)));
            sum4 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX2(sum4, _mm256_loadu_ps(src + 32))
                    : _mm256_add_ps(sum4, _mm256_loadu_ps(src + 32)));
            sum5 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX2(sum5, _mm256_loadu_ps(src + 40))
                    : _mm256_add_ps(sum5, _mm256_loadu_ps(src + 40)));
            sum6 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX2(sum6, _mm256_loadu_ps(src + 48))
                    : _mm256_add_ps(sum6, _mm256_loadu_ps(src + 48)));
            sum7 = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? addOrderedAVX2(sum7, _mm256_loadu_ps(src + 56))
                    : _mm256_add_ps(sum7, _mm256_loadu_ps(src + 56)));
        }

        if (valid_columns < 64)
        {
            alignas(64) float temporary[64];
            _mm256_store_ps(temporary, sum0);
            _mm256_store_ps(temporary + 8, sum1);
            _mm256_store_ps(temporary + 16, sum2);
            _mm256_store_ps(temporary + 24, sum3);
            _mm256_store_ps(temporary + 32, sum4);
            _mm256_store_ps(temporary + 40, sum5);
            _mm256_store_ps(temporary + 48, sum6);
            _mm256_store_ps(temporary + 56, sum7);
            std::memcpy(
                destination,
                temporary,
                static_cast<size_t>(valid_columns) * sizeof(float));
        }
        else
        {
            _mm256_storeu_ps(destination, sum0);
            _mm256_storeu_ps(destination + 8, sum1);
            _mm256_storeu_ps(destination + 16, sum2);
            _mm256_storeu_ps(destination + 24, sum3);
            _mm256_storeu_ps(destination + 32, sum4);
            _mm256_storeu_ps(destination + 40, sum5);
            _mm256_storeu_ps(destination + 48, sum6);
            _mm256_storeu_ps(destination + 56, sum7);
        }
    }

    /**
     * @brief Select the original native or serial-operand expert K fold once.
     * @param base Address of the first 64-column partition.
     * @param destination Final output row slice.
     * @param valid_columns Live columns in [1,64].
     * @param k_tiles Positive ordered partition count.
     * @param use_avx512 Actual runtime SIMD selection.
     * @param policy Original prepared matrix arithmetic policy.
     */
    inline void reduceNativeQuantisedKTilePartialsExact(
        const float *base, float *destination, int valid_columns,
        int k_tiles, bool use_avx512,
        CPUProjectionNumericalPolicy policy)
    {
        if (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            reduceNativeQuantisedKTilePartialsExactImpl<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                base, destination, valid_columns, k_tiles, use_avx512);
        else
            reduceNativeQuantisedKTilePartialsExactImpl<CPUProjectionNumericalPolicy::BackendNative>(
                base, destination, valid_columns, k_tiles, use_avx512);
    }

    // requireAdmittedNativeQuantisedWeights() is defined in CPUNativeQuantisedPackedWeights.h
    // so both x86 and AArch64 NEON entrypoints share one admission gate.

    /**
     * @brief Add one projection bias row using the selected runtime ISA.
     *
     * Fused verifier projection bundles apply bias after every grouped GEMV
     * row is complete. The operation is elementwise and therefore has no
     * cross-lane reduction order, but it still belongs to the runtime dispatch
     * contract: forcing AVX2 in an AVX512 build must not execute AVX512
     * instructions in this epilogue.
     */
    inline void addNativeQuantisedBiasRow(
        float *row,
        const float *bias,
        int columns,
        bool use_avx512)
    {
        int column = 0;
#if defined(__AVX512F__)
        if (use_avx512)
        {
            for (; column + 15 < columns; column += 16)
            {
                const __m512 value = _mm512_add_ps(
                    _mm512_loadu_ps(row + column),
                    _mm512_loadu_ps(bias + column));
                _mm512_storeu_ps(row + column, value);
            }
        }
#else
        (void)use_avx512;
#endif
        for (; column + 7 < columns; column += 8)
        {
            const __m256 value = _mm256_add_ps(
                _mm256_loadu_ps(row + column),
                _mm256_loadu_ps(bias + column));
            _mm256_storeu_ps(row + column, value);
        }
        for (; column < columns; ++column)
            row[column] += bias[column];
    }

    /** @brief Weight bytes from which one row is worth a team, even with fewer tasks than workers. */
    inline constexpr std::size_t kNativeQuantisedRowTeamBytes = std::size_t{1} << 20;

    /**
     * @brief Whether the calling thread computes one row alone.
     * @param tasks Independent output blocks of the row's schedule.
     * @param workers Threads that a team would have.
     * @param weight_bytes Prepared bytes that the row reads.
     * @details Ownership only, the arithmetic is the same either way. A team costs about nine microseconds on 32 cores,
     * more than a small product takes. A larger one is limited by how fast one core reads its weights. Cached weights
     * break even at the threshold. Weights that come from memory, as in any large model, gain a factor of three there
     * and of seven at 4 MiB.
     */
    [[nodiscard]] inline constexpr bool nativeQuantisedRowStaysSerial(int tasks, int workers, std::size_t weight_bytes) noexcept
    {
        return tasks < workers && (tasks < 2 || weight_bytes < kNativeQuantisedRowTeamBytes);
    }

    // =========================================================================
    // Pre-quantized GEMV (M=1) — compute only, skips quantization
    // =========================================================================
    //
    // Caller is responsible for providing pre-quantized Q8_1 blocks.
    // Used by multiply_fused() to avoid redundant quantization when
    // the same input is projected through multiple weight matrices.
    // =========================================================================

    inline void gemv_native_quantised_preq(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        std::span<float> partial_storage,
        ISAPath isa_path = ISAPath::AUTO,
        DecodeSchedulePolicy schedule_override = DecodeSchedulePolicy::Auto)
    {
        requireNativeQuantisedISAPath(isa_path);
        const int N = packed.N;
        const int K = packed.K;
        const int K_blocks = packed.blocks_per_row;
        const int N_chunks = (N + 63) / 64;
        const int policy_n = cpuNativeQuantisedSerialEquivalentPolicyN(N);

        // Runtime ISA selection
        const ISALevel active_isa = activeISALevel();
        bool use_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        use_avx512 = (isa_path == ISAPath::AUTO) ? (active_isa >= ISALevel::AVX512)
                                                 : (isa_path == ISAPath::AVX512);
#endif
        const bool use_avx2 =
            !use_avx512 &&
            ((isa_path == ISAPath::AUTO && active_isa >= ISALevel::AVX2) ||
             isa_path == ISAPath::AVX2);

        // Compute tile configuration
        int num_threads = nativeQuantisedInvocationWorkerCount();
        NativeQuantisedTileConfig cfg = serialTileConfigForPackedMatrix(
            packed, policy_n, K, num_threads);

        // Initialize decode LUTs for selected ISA
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i decode_lut_512 = _mm512_setzero_si512();
        if (use_avx512 && packed.usesNibbleLUT())
            decode_lut_512 = build_decode_lut(packed.codebook_id);
#endif
        // A rejected schedule fails as such before the publication is examined;
        // every path that reads the bytes is admitted first.
        if (!use_avx512 && !use_avx2 &&
            (isa_path != ISAPath::SCALAR ||
             schedule_override != DecodeSchedulePolicy::FrozenSerialOracle))
        {
            throw std::runtime_error(
                "CPU NativeQuantised production decode requires an AVX2 or "
                "AVX512 grouped implementation; scalar execution is an "
                "explicit frozen diagnostic oracle only");
        }
        requireAdmittedNativeQuantisedWeights(packed);

        __m256i decode_lut_256 = _mm256_setzero_si256();
        if (use_avx2 && packed.usesNibbleLUT())
            decode_lut_256 = build_decode_lut_avx2_for_codebook(packed.codebook_id);

        if (!use_avx512 && !use_avx2)
        {
            gemv_native_quantised_scalar(packed, A_q8, C, N, K_blocks);
            return;
        }

        /*
         * K partition boundaries remain the frozen serial arithmetic contract.
         * The learned policy owns task granularity only, so changing a table
         * can improve OpenMP economy without changing any FP32 parenthesization
         * inherited by grouped verifier execution.
         */
        const bool serial_kpart = nativeQuantisedUsesKPartitions(cfg.k_tiles);
        const DecodeSchedulePolicy requested_schedule = schedule_override;
        DecodeSchedulePolicy selected_schedule = schedule_override;
        int n_block_chunks = cfg.n_block_chunks;
        if (selected_schedule == DecodeSchedulePolicy::Auto)
        {
            selected_schedule = selectDecodeSchedulePolicy(
                packed,
                policy_n,
                K,
                use_avx512,
                use_avx2,
                serial_kpart,
                cfg.k_tiles);
        }
        if (selected_schedule != DecodeSchedulePolicy::FrozenSerialOracle)
        {
            const DecodeScheduleResolution resolution =
                resolveDecodeSchedulePolicy(
                    selected_schedule,
                    DecodeScheduleGeometry{
                        .n = policy_n,
                        .k = K,
                        .k_tiles = cfg.k_tiles,
                        .threads = num_threads,
                    });
            selected_schedule = resolution.effective;
            n_block_chunks = resolution.n_block_chunks;
        }

        if ((!omp_in_parallel() || omp_get_thread_num() == 0) &&
            PerfStatsCollector::isDomainEnabled("kernel"))
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_decode_launch",
                1.0,
                "gemv",
                {},
                PerfStatsCollector::Tags{
                    {"n", std::to_string(N)},
                    {"policy_n", std::to_string(policy_n)},
                    {"k", std::to_string(K)},
                    {"codebook", std::to_string(packed.codebook_id)},
                    {"build_isa", compiledNativeQuantisedBuildISAName()},
                    {"isa", use_avx512 ? "AVX512" : "AVX2"},
                    {"requested_policy",
                     decodeSchedulePolicyName(requested_schedule)},
                    {"effective_policy",
                     decodeSchedulePolicyName(selected_schedule)},
                    {"n_block_chunks", std::to_string(n_block_chunks)},
                    {"k_tiles", std::to_string(cfg.k_tiles)},
                    {"serial_kpart", serial_kpart ? "1" : "0"},
                    {"threads", std::to_string(num_threads)}});
        }

        // K-parallel GEMV when N-parallelism is insufficient
        if (nativeQuantisedUsesKPartitions(cfg.k_tiles))
        {
            int k_tiles = cfg.k_tiles;
            int k_blocks_per_tile = (K_blocks + k_tiles - 1) / k_tiles;
            /*
             * Each [N chunk, K tile] partial is fully overwritten before the
             * reduction pass.  Use default-initialized storage so long-K decode
             * verifier rows do not pay a redundant memset on every GEMV call.
             */
            const size_t partial_sum_floats = cpuProjectionPartialFloats(1, N, k_tiles);
            if (partial_storage.size() < partial_sum_floats)
                throw std::runtime_error("CPU NativeQuantised GEMV requires admitted ordered-partial storage");
            // All retained-team workers receive the same invocation address.
            // The producer workshare barrier publishes every disjoint partial
            // before the reduction workshare reads the common bank.
            float *partial_sums = partial_storage.data();

            auto do_gemv_kpar = [&]()
            {
                const int n_blocks =
                    (N_chunks + n_block_chunks - 1) / n_block_chunks;
                const int total_2d = n_blocks * k_tiles;
#pragma omp for schedule(static)
                for (int task = 0; task < total_2d; ++task)
                {
                    const int block_idx = task / k_tiles;
                    const int kt = task % k_tiles;
                    const int chunk_start = block_idx * n_block_chunks;
                    const int chunk_count =
                        std::min(n_block_chunks, N_chunks - chunk_start);
                    const int kb_start = orderedKTileBegin(kt, k_blocks_per_tile, K_blocks);
                    const int kb_end =
                        std::min(kb_start + k_blocks_per_tile, K_blocks);
                    for (int offset = 0; offset < chunk_count; ++offset)
                    {
                        const int chunk_idx = chunk_start + offset;
                        float *dest = partial_sums +
                                      (static_cast<size_t>(chunk_idx) * k_tiles + kt) * 64;
                        if (use_avx512)
                        {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                            if (packed.usesNibbleLUT())
                                gemv_native_quantised_avx512_chunk_native(
                                    packed, A_q8, dest, chunk_idx, kb_start,
                                    kb_end, decode_lut_512);
                            else
                                gemv_native_quantised_avx512_chunk_non_nibble(
                                    packed, A_q8, dest, chunk_idx, kb_start,
                                    kb_end);
#endif
                        }
                        else if (packed.usesNibbleLUT())
                        {
                            gemv_avx2_chunk_native(
                                packed, A_q8, dest, chunk_idx, kb_start, kb_end,
                                decode_lut_256);
                        }
                        else
                        {
                            gemv_avx2_chunk_non_nibble(
                                packed, A_q8, dest, chunk_idx, kb_start, kb_end);
                        }
                    }
                }

                // Reduce partial sums across K-tiles
#pragma omp for schedule(static)
                for (int chunk_idx = 0; chunk_idx < N_chunks; ++chunk_idx)
                {
                    int n_start = chunk_idx * 64;
                    int n_cols = std::min(64, N - n_start);
                    const float *base = partial_sums +
                                        static_cast<size_t>(chunk_idx) * k_tiles * 64;
                    reduceNativeQuantisedKTilePartialsExact(
                        base, C + n_start, n_cols, k_tiles, use_avx512, packed.numerical_policy);
                }
            };

            OMP_WORKSHARE_REGION(do_gemv_kpar);
            return;
        }

        // Standard N-parallel GEMV
        int total_blocks = (N_chunks + n_block_chunks - 1) / n_block_chunks;

        // Serial fast path for small products outside a team: the fork and
        // join would take longer than the row itself.
        const bool serialize = !omp_in_parallel() &&
            nativeQuantisedRowStaysSerial(total_blocks, num_threads, packed.native_interleaved.size());
        if (serialize)
        {
            for (int block_idx = 0; block_idx < total_blocks; ++block_idx)
            {
                int chunk_start = block_idx * n_block_chunks;
                int chunk_count = std::min(n_block_chunks, N_chunks - chunk_start);

                if (use_avx512)
                {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    gemv_native_quantised_avx512_block(packed, A_q8, C,
                                                  chunk_start, chunk_count, K_blocks, N,
                                                  decode_lut_512);
#endif
                }
                else
                {
                    gemv_avx2_block(packed, A_q8, C,
                                    chunk_start, chunk_count, K_blocks, N,
                                    decode_lut_256);
                }
            }
            return;
        }

        auto do_gemv = [&]()
        {
            // Stage compact activation rows into thread-private L1d stack memory in staggered
            // order to avoid multi-core L3 HitM snoop stalls when streaming large weight matrices
            // (e.g. QFN LMHead/QKV/GDN K=2560 -> 80 Q8_1 blocks = 2.88 KiB). Bound dynamically
            // against runtime-detected L1d size (<= L1d/4) for cache-adaptive portability.
            constexpr int kMaxLocalQ8Blocks = 128;
            static const size_t l1d_bytes = []() noexcept -> size_t {
                const auto &obs = cpu_cache_observation();
                const size_t l1 = obs.private_l1d_bytes ? static_cast<size_t>(obs.private_l1d_bytes)
                                                        : static_cast<size_t>(cpu_l1_cache_size());
                return std::max<size_t>(16u * 1024u, l1 > 0 ? l1 : size_t{32u * 1024u});
            }();
            const int l1_block_cap = std::min(
                kMaxLocalQ8Blocks,
                static_cast<int>((l1d_bytes / 4u) / sizeof(Q8_1Block)));
            alignas(64) Q8_1Block local_q8[kMaxLocalQ8Blocks];
            const Q8_1Block *a_ptr = A_q8;
            const int nt = omp_get_num_threads();
            if (nt > 1 && K_blocks > 0 && K_blocks <= l1_block_cap)
            {
                const int tid = omp_get_thread_num();
                const int start = (tid * K_blocks) / nt;
                const int tail = K_blocks - start;
                if (tail > 0)
                    std::memcpy(local_q8 + start, A_q8 + start, static_cast<size_t>(tail) * sizeof(Q8_1Block));
                if (start > 0)
                    std::memcpy(local_q8, A_q8, static_cast<size_t>(start) * sizeof(Q8_1Block));
                a_ptr = local_q8;
            }
            const int tid = omp_get_thread_num();
            const int b_base = total_blocks / nt;
            const int b_rem = total_blocks % nt;
            const int b_begin = tid * b_base + std::min(tid, b_rem);
            const int b_end = b_begin + b_base + (tid < b_rem ? 1 : 0);
            if (b_begin < b_end)
            {
                const int c_begin = b_begin * n_block_chunks;
                const int c_end = std::min(N_chunks, b_end * n_block_chunks);
                const int c_count = c_end - c_begin;
                if (c_count > 0)
                {
                    if (use_avx512)
                    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        gemv_native_quantised_avx512_block(packed, a_ptr, C,
                                                      c_begin, c_count, K_blocks, N,
                                                      decode_lut_512);
#endif
                    }
                    else
                    {
                        gemv_avx2_block(packed, a_ptr, C,
                                        c_begin, c_count, K_blocks, N,
                                        decode_lut_256);
                    }
                }
            }
        };

        OMP_WORKSHARE_REGION_SYNC(do_gemv);
    }

    // =========================================================================
    // Full GEMV dispatcher (M=1) — unified eager-interleaved entrypoint
    // =========================================================================


    /**
     * @brief Quantize and execute one row using its prepared arithmetic policy.
     * @param packed Immutable weight layout and numerical policy.
     * @param A_fp32 One row of K FP32 activation values.
     * @param C Destination for N FP32 projection values.
     * @param activation_storage Invocation-owned Q8 bank; never retained or grown here.
     *
     * Serial and grouped callers share block publication helpers. Selecting
     * backend-native quantization here for a GPU-aligned expert would change
     * its input bytes solely because M became one. Quantization stays serial
     * and uses caller-owned storage; this adds no team launch or row replay.
     */
    inline void gemv_native_quantised(
        const CPUNativeQuantisedPackedWeights &packed,
        const float *A_fp32,
        float *C,
        std::span<float> partial_storage,
        std::span<Q8_1Block> activation_storage)
    {
        requireAdmittedNativeQuantisedWeights(packed);
        const int K = packed.K;
        const int K_blocks = packed.blocks_per_row;

        // Validate the invocation's bank before publishing any activation bytes.
        if (activation_storage.size() < static_cast<size_t>(K_blocks))
            throw std::runtime_error("CPU NativeQuantised GEMV requires admitted Q8 input storage");
        Q8_1Block *A_q8 = activation_storage.data();

        // A retained team has one shared input bank. Publish it once before
        // any worker consumes it; standalone decode pays no extra team launch.
        auto quantize_input = [&]() {
            // Process blocks in pairs for 2-way ILP (AVX-512)
            const bool k_aligned = (K % 32 == 0);
            int kb = 0;
#if defined(__AVX512F__)
            if (k_aligned)
            {
                for (; kb + 1 < K_blocks; kb += 2)
                {
                    quantizeTwoActivationBlocks(
                        A_fp32 + kb * 32, A_q8[kb], A_q8[kb + 1],
                        packed.numerical_policy);
                }
            }
#endif
            for (; kb < K_blocks; ++kb)
            {
                int block_start = kb * 32;
                int block_len = std::min(32, K - block_start);
                quantizeActivationBlock(
                    A_fp32 + block_start, A_q8[kb], block_len,
                    packed.numerical_policy);
            }

        };
        if (omp_in_parallel())
        {
#pragma omp single
            { quantize_input(); }
        }
        else
            quantize_input();

        // Step 2+: Delegate to pre-quantized compute path
        gemv_native_quantised_preq(packed, A_q8, C, partial_storage);
    }

    // =========================================================================
    // 2-Row GEMM Microkernels (share B loads across 2 M rows)
    // =========================================================================
    //
    // The key optimization for M>1 GEMM: load each B weight block once and
    // compute dot products for 2 rows simultaneously. This doubles the
    // compute-to-load ratio vs row-by-row GEMV.
    //
    // Register layout per 64-col chunk (2 rows):
    //   Row 0: fp_acc0..fp_acc3 (4 × __m512, 64 FP32 accumulators)
    //   Row 1: fp_acc4..fp_acc7 (4 × __m512, 64 FP32 accumulators)
    //   B data: loaded once, used for both rows
    //   A broadcasts: separate per row (different activation values)
    // =========================================================================

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)

    /**
     * @brief 2-row nibble-LUT GEMM microkernel for one 64-col chunk.
     *
     * Processes rows m0 and m1 simultaneously, sharing B loads.
     * Accumulates partial results for a K-block range [kb_start, kb_end).
     * Caller must add results to existing C values when K-tiling.
     *
     * @tparam StaticLUTDecode When true, compile the non-linear IQ4 decoder
     *         without per-vector codebook branches. Linear Q4 formats retain
     *         the measured runtime-shaped body, which is faster on Cascade
     *         Lake despite retiring more predictable branches.
     */
    template <bool StaticLUTDecode>
    inline void gemm_2row_native_chunk_impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int kb_start,
        int kb_end,
        const __m512i decode_lut,
        bool accumulate)
    {
        __m512 fp0_0 = accumulate ? _mm512_loadu_ps(C_row0) : _mm512_setzero_ps();
        __m512 fp0_1 = accumulate ? _mm512_loadu_ps(C_row0 + 16) : _mm512_setzero_ps();
        __m512 fp0_2 = accumulate ? _mm512_loadu_ps(C_row0 + 32) : _mm512_setzero_ps();
        __m512 fp0_3 = accumulate ? _mm512_loadu_ps(C_row0 + 48) : _mm512_setzero_ps();
        __m512 fp1_0 = accumulate ? _mm512_loadu_ps(C_row1) : _mm512_setzero_ps();
        __m512 fp1_1 = accumulate ? _mm512_loadu_ps(C_row1 + 16) : _mm512_setzero_ps();
        __m512 fp1_2 = accumulate ? _mm512_loadu_ps(C_row1 + 32) : _mm512_setzero_ps();
        __m512 fp1_3 = accumulate ? _mm512_loadu_ps(C_row1 + 48) : _mm512_setzero_ps();


        const NibbleDecodeKind decode_kind = nibbleDecodeKind(packed.codebook_id);
        const int weight_bias = nibbleWeightBias(packed.codebook_id);
        const __m512i mask_0F = _mm512_set1_epi8(0x0F);

        for (int kb = kb_start; kb < kb_end; ++kb)
        {
            const auto *unit = packed.admittedBlockUnit(chunk, kb);
            const Q8_1Block &a0 = A_q8_row0[kb];
            const Q8_1Block &a1 = A_q8_row1[kb];
            __m512i ia0_0 = _mm512_setzero_si512(), ia0_1 = _mm512_setzero_si512();
            __m512i ia0_2 = _mm512_setzero_si512(), ia0_3 = _mm512_setzero_si512();
            __m512i ia1_0 = _mm512_setzero_si512(), ia1_1 = _mm512_setzero_si512();
            __m512i ia1_2 = _mm512_setzero_si512(), ia1_3 = _mm512_setzero_si512();

            if (decode_kind == NibbleDecodeKind::Q2_0)
            {
                const Q8_1Block *const acts[2] = {&a0, &a1};
                __m512i *acc0[2] = {&ia0_0, &ia1_0}, *acc1[2] = {&ia0_1, &ia1_1};
                __m512i *acc2[2] = {&ia0_2, &ia1_2}, *acc3[2] = {&ia0_3, &ia1_3};
                dotQ2_0SubchunkAVX512<2>(unit, 0, acts, acc0);
                dotQ2_0SubchunkAVX512<2>(unit, 1, acts, acc1);
                dotQ2_0SubchunkAVX512<2>(unit, 2, acts, acc2);
                dotQ2_0SubchunkAVX512<2>(unit, 3, acts, acc3);
            }
            else
            {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int group = 0; group < 4; ++group)
                {
                    // A full four-subchunk decode keeps eight decoded vectors alive
                    // beside eight INT32 and eight FP32 accumulators.  GCC then
                    // carries one decoded vector through the stack in the hottest
                    // loop.  Decode, consume, and discard one subchunk instead.
                    // Each row still updates a given accumulator low-nibble first
                    // and high-nibble second, exactly matching serial GEMV.
#define NIBBLE_2ROW_SUBCHUNK(Z, IA0, IA1)                                        \
                    {                                                                \
                        const __m512i raw = _mm512_loadu_si512(                       \
                            unit + group * 256 + (Z) * 64);                        \
                        {                                                            \
                            const __m512i decoded = [&]()                            \
                            {                                                        \
                                if constexpr (StaticLUTDecode)                      \
                                    return decode_low_nibbles_avx512_static<         \
                                        NibbleDecodeKind::LUT>(                     \
                                        raw, decode_lut, mask_0F);   \
                                else                                                 \
                                    return decode_low_nibbles_avx512(               \
                                        raw, decode_lut, decode_kind, mask_0F);                             \
                            }();                                                     \
                            IA0 = _mm512_dpbusd_epi32(                                \
                                IA0,                                                  \
                                decoded,                                             \
                                _mm512_set1_epi32(                                    \
                                    nativeActivationWord(a0, group * 4)));                                             \
                            IA1 = _mm512_dpbusd_epi32(                                \
                                IA1,                                                  \
                                decoded,                                             \
                                _mm512_set1_epi32(                                    \
                                    nativeActivationWord(a1, group * 4)));                                             \
                        }                                                            \
                        {                                                            \
                            const __m512i decoded = [&]()                            \
                            {                                                        \
                                if constexpr (StaticLUTDecode)                      \
                                    return decode_high_nibbles_avx512_static<        \
                                        NibbleDecodeKind::LUT>(                     \
                                        raw, decode_lut, mask_0F);   \
                                else                                                 \
                                    return decode_high_nibbles_avx512(              \
                                        raw, decode_lut, decode_kind, mask_0F);                             \
                            }();                                                     \
                            IA0 = _mm512_dpbusd_epi32(                                \
                                IA0,                                                  \
                                decoded,                                             \
                                _mm512_set1_epi32(                                    \
                                    nativeActivationWord(a0, group * 4 + 16)));                                             \
                            IA1 = _mm512_dpbusd_epi32(                                \
                                IA1,                                                  \
                                decoded,                                             \
                                _mm512_set1_epi32(                                    \
                                    nativeActivationWord(a1, group * 4 + 16)));                                             \
                        }                                                            \
                    }
                    NIBBLE_2ROW_SUBCHUNK(0, ia0_0, ia1_0)
                    NIBBLE_2ROW_SUBCHUNK(1, ia0_1, ia1_1)
                    NIBBLE_2ROW_SUBCHUNK(2, ia0_2, ia1_2)
                    NIBBLE_2ROW_SUBCHUNK(3, ia0_3, ia1_3)
#undef NIBBLE_2ROW_SUBCHUNK
                }
            }

            ia0_0 = correctNibbleDot512(ia0_0, a0, weight_bias);
            ia0_1 = correctNibbleDot512(ia0_1, a0, weight_bias);
            ia0_2 = correctNibbleDot512(ia0_2, a0, weight_bias);
            ia0_3 = correctNibbleDot512(ia0_3, a0, weight_bias);
            ia1_0 = correctNibbleDot512(ia1_0, a1, weight_bias);
            ia1_1 = correctNibbleDot512(ia1_1, a1, weight_bias);
            ia1_2 = correctNibbleDot512(ia1_2, a1, weight_bias);
            ia1_3 = correctNibbleDot512(ia1_3, a1, weight_bias);
            const auto factors0 = loadNibbleFactors512(packed, chunk, kb, 0);
            const auto factors1 = loadNibbleFactors512(packed, chunk, kb, 16);
            const auto factors2 = loadNibbleFactors512(packed, chunk, kb, 32);
            const auto factors3 = loadNibbleFactors512(packed, chunk, kb, 48);

            const float a0_scale = nativeQuantisedFP16ScaleToFP32(a0.d);
            const float a1_scale = nativeQuantisedFP16ScaleToFP32(a1.d);
            if (packed.is_asymmetric)
            {

                fp0_0 = accumulateCorrectedSingleScaleBlockAVX512(fp0_0, ia0_0, factors0.primary, a0.sum_qs, factors0.secondary, a0_scale, packed.numerical_policy);
                fp0_1 = accumulateCorrectedSingleScaleBlockAVX512(fp0_1, ia0_1, factors1.primary, a0.sum_qs, factors1.secondary, a0_scale, packed.numerical_policy);
                fp0_2 = accumulateCorrectedSingleScaleBlockAVX512(fp0_2, ia0_2, factors2.primary, a0.sum_qs, factors2.secondary, a0_scale, packed.numerical_policy);
                fp0_3 = accumulateCorrectedSingleScaleBlockAVX512(fp0_3, ia0_3, factors3.primary, a0.sum_qs, factors3.secondary, a0_scale, packed.numerical_policy);
                fp1_0 = accumulateCorrectedSingleScaleBlockAVX512(fp1_0, ia1_0, factors0.primary, a1.sum_qs, factors0.secondary, a1_scale, packed.numerical_policy);
                fp1_1 = accumulateCorrectedSingleScaleBlockAVX512(fp1_1, ia1_1, factors1.primary, a1.sum_qs, factors1.secondary, a1_scale, packed.numerical_policy);
                fp1_2 = accumulateCorrectedSingleScaleBlockAVX512(fp1_2, ia1_2, factors2.primary, a1.sum_qs, factors2.secondary, a1_scale, packed.numerical_policy);
                fp1_3 = accumulateCorrectedSingleScaleBlockAVX512(fp1_3, ia1_3, factors3.primary, a1.sum_qs, factors3.secondary, a1_scale, packed.numerical_policy);
            }
            else
            {
                fp0_0 = accumulateSingleScaleBlockAVX512(fp0_0, ia0_0, factors0.primary, a0_scale, packed.numerical_policy);
                fp0_1 = accumulateSingleScaleBlockAVX512(fp0_1, ia0_1, factors1.primary, a0_scale, packed.numerical_policy);
                fp0_2 = accumulateSingleScaleBlockAVX512(fp0_2, ia0_2, factors2.primary, a0_scale, packed.numerical_policy);
                fp0_3 = accumulateSingleScaleBlockAVX512(fp0_3, ia0_3, factors3.primary, a0_scale, packed.numerical_policy);
                fp1_0 = accumulateSingleScaleBlockAVX512(fp1_0, ia1_0, factors0.primary, a1_scale, packed.numerical_policy);
                fp1_1 = accumulateSingleScaleBlockAVX512(fp1_1, ia1_1, factors1.primary, a1_scale, packed.numerical_policy);
                fp1_2 = accumulateSingleScaleBlockAVX512(fp1_2, ia1_2, factors2.primary, a1_scale, packed.numerical_policy);
                fp1_3 = accumulateSingleScaleBlockAVX512(fp1_3, ia1_3, factors3.primary, a1_scale, packed.numerical_policy);
            }
        }

        _mm512_storeu_ps(C_row0, fp0_0);
        _mm512_storeu_ps(C_row0 + 16, fp0_1);
        _mm512_storeu_ps(C_row0 + 32, fp0_2);
        _mm512_storeu_ps(C_row0 + 48, fp0_3);
        _mm512_storeu_ps(C_row1, fp1_0);
        _mm512_storeu_ps(C_row1 + 16, fp1_1);
        _mm512_storeu_ps(C_row1 + 32, fp1_2);
        _mm512_storeu_ps(C_row1 + 48, fp1_3);
    }

    /**
     * @brief Dispatch the measured two-row native verifier microkernel.
     *
     * The codebook is immutable for the lifetime of `packed`, so selecting one
     * body once per 64-column chunk is sufficient. Non-linear IQ4 formats use
     * a branch-free LUT specialization; linear Q4 formats retain the faster
     * shared runtime-shaped body. No arithmetic, K traversal, compensation, or
     * FP32 accumulation order differs from the serial decode kernel.
     */
    template<bool Bounded = false>
    inline void gemm_2row_native_chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int kb_start,
        int kb_end,
        const __m512i decode_lut,
        bool accumulate,
        int columns = 64)
    {
        if constexpr (Bounded)
        {
            if (columns < 64)
            {
                alignas(64) float tmp0[64]{};
                alignas(64) float tmp1[64]{};
                if (accumulate)
                {
                    std::memcpy(tmp0, C_row0, static_cast<std::size_t>(columns) * sizeof(float));
                    std::memcpy(tmp1, C_row1, static_cast<std::size_t>(columns) * sizeof(float));
                }
                gemm_2row_native_chunk<false>(
                    packed, A_q8_row0, A_q8_row1, tmp0, tmp1, chunk, kb_start, kb_end, decode_lut, accumulate, 64);
                std::memcpy(C_row0, tmp0, static_cast<std::size_t>(columns) * sizeof(float));
                std::memcpy(C_row1, tmp1, static_cast<std::size_t>(columns) * sizeof(float));
                return;
            }
        }
        (void)columns;
        if (projectCodedNibbleAVX512(packed, std::array{A_q8_row0, A_q8_row1}, std::array{C_row0, C_row1},
                                     chunk, kb_start, kb_end, decode_lut, accumulate))
            return;
        switch (nibbleDecodeKind(packed.codebook_id))
        {
        case NibbleDecodeKind::Q4_0_LINEAR:
        case NibbleDecodeKind::Q4_1_IDENTITY:
        case NibbleDecodeKind::Q2_0:
            return gemm_2row_native_chunk_impl<false>(
                packed,
                A_q8_row0,
                A_q8_row1,
                C_row0,
                C_row1,
                chunk,
                kb_start,
                kb_end,
                decode_lut,
                accumulate);
        case NibbleDecodeKind::LUT:
            return gemm_2row_native_chunk_impl<true>(
                packed,
                A_q8_row0,
                A_q8_row1,
                C_row0,
                C_row1,
                chunk,
                kb_start,
                kb_end,
                decode_lut,
                accumulate);
        }
        throw std::logic_error("Unknown NativeQuantised nibble decode kind");
    }

    /** @brief Execute one 16-column sub-chunk (`z` in `[0, 3]`) of a two-row Q8_0 tile on AVX-512. */
    template <bool SumPairs = false>
    inline void gemm_2row_q8_subchunk_avx512(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int z,
        int kb_start,
        int kb_end,
        bool accumulate,
        int next_chunk = -1) noexcept
    {
        const int chunk_cols = std::min(64, packed.N - chunk * 64);
        const int col_offset = z * 16;
        const size_t z_byte_off = static_cast<size_t>(z) * 64u;
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const uint8_t *const next_chunk_base = (next_chunk >= 0)
            ? (packed.interleavedBase() + packed.blockOffset(next_chunk, 0)) : nullptr;
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        auto run_loop = [&]<bool GPUAligned>() noexcept {
            __m512 fp0 = accumulate ? _mm512_loadu_ps(C_row0 + col_offset) : _mm512_setzero_ps();
            __m512 fp1 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + col_offset) : _mm512_setzero_ps();
            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const uint8_t *pf_unit = unit;
                if (kb + 2 < kb_end)
                    pf_unit = unit + 2u * block_stride;
                else if (next_chunk_base != nullptr)
                    pf_unit = next_chunk_base + static_cast<size_t>(std::min(kb + 2 - kb_end, packed.blocks_per_row - 1)) * block_stride;
                else if (kb + 1 < kb_end)
                    pf_unit = unit + block_stride;
                _mm_prefetch(reinterpret_cast<const char *>(pf_unit + scale_off + static_cast<size_t>(col_offset) * 2u), _MM_HINT_T0);
                const Q8_1Block &a0 = A_q8_row0[kb];
                const Q8_1Block &a1 = A_q8_row1[kb];
                __m512i ia0 = _mm512_setzero_si512();
                __m512i ia1 = _mm512_setzero_si512();
                for (int group = 0; group < 8; ++group)
                {
                    const size_t goff = static_cast<size_t>(group) * 256u + z_byte_off;
                    _mm_prefetch(reinterpret_cast<const char *>(pf_unit + goff), _MM_HINT_T0);
                    const __m512i w = _mm512_xor_si512(_mm512_load_si512(unit + goff), sign_bit);
                    ia0 = _mm512_dpbusd_epi32(ia0, w, _mm512_set1_epi32(nativeActivationWord(a0, group * 4)));
                    ia1 = _mm512_dpbusd_epi32(ia1, w, _mm512_set1_epi32(nativeActivationWord(a1, group * 4)));
                }
                const __m512i c0 = _mm512_sub_epi32(ia0, q8WeightBias512(a0));
                const __m512i c1 = _mm512_sub_epi32(ia1, q8WeightBias512(a1));
                const __m512 w_scale = loadScales512(packed, reinterpret_cast<const uint16_t *>(unit + scale_off) + col_offset);
                fp0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0, c0, w_scale,
                    nativeQuantisedFP16ScaleToFP32(a0.d));
                fp1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1, c1, w_scale,
                    nativeQuantisedFP16ScaleToFP32(a1.d));
            }
            if constexpr (SumPairs)
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col_offset, _mm512_add_ps(fp0, fp1));
            else
            {
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col_offset, fp0);
                storeNativeQuantisedLiveAVX512(C_row1, chunk_cols, col_offset, fp1);
            }
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            run_loop.template operator()<true>();
        else
            run_loop.template operator()<false>();
    }

    /**
     * @brief Execute one 16-column sub-chunk (`z` in `[0, 3]`) of a 4-row Q8_0 tile on AVX-512.
     *
     * Shares every 64-byte weight load and sign-XOR across 4 Q8_1 rows (2 real `TwoTermQ8` rows
     * when `SumPairs=true`) using only 12 live ZMMs (zero spills), halving DRAM reads on tail
     * sub-chunks for M=2..3 grouped verifier projections (`gdn_qkv`, `hc_up`).
     */
    template <bool SumPairs = false>
    inline void gemm_4row_q8_subchunk_avx512(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        const Q8_1Block *A_q8_row2,
        const Q8_1Block *A_q8_row3,
        float *C_row0,
        float *C_row1,
        float *C_row2,
        float *C_row3,
        int chunk,
        int z,
        int kb_start,
        int kb_end,
        bool accumulate) noexcept
    {
        const int chunk_cols = std::min(64, packed.N - chunk * 64);
        const int col_offset = z * 16;
        const size_t z_byte_off = static_cast<size_t>(z) * 64u;
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        auto run_loop = [&]<bool GPUAligned>() noexcept {
            __m512 fp0 = accumulate ? _mm512_loadu_ps(C_row0 + col_offset) : _mm512_setzero_ps();
            __m512 fp1 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + col_offset) : _mm512_setzero_ps();
            __m512 fp2 = accumulate ? _mm512_loadu_ps(C_row2 + col_offset) : _mm512_setzero_ps();
            __m512 fp3 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row3 + col_offset) : _mm512_setzero_ps();
            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const uint8_t *const pf_unit = (kb + 2 < kb_end) ? (unit + 2u * block_stride) : unit;
                _mm_prefetch(reinterpret_cast<const char *>(pf_unit + scale_off + static_cast<size_t>(col_offset) * 2u), _MM_HINT_T0);
                const Q8_1Block &a0 = A_q8_row0[kb];
                const Q8_1Block &a1 = A_q8_row1[kb];
                const Q8_1Block &a2 = A_q8_row2[kb];
                const Q8_1Block &a3 = A_q8_row3[kb];
                __m512i ia0 = _mm512_setzero_si512();
                __m512i ia1 = _mm512_setzero_si512();
                __m512i ia2 = _mm512_setzero_si512();
                __m512i ia3 = _mm512_setzero_si512();
                for (int group = 0; group < 8; ++group)
                {
                    const size_t goff = static_cast<size_t>(group) * 256u + z_byte_off;
                    _mm_prefetch(reinterpret_cast<const char *>(pf_unit + goff), _MM_HINT_T0);
                    const __m512i w = _mm512_xor_si512(_mm512_load_si512(unit + goff), sign_bit);
                    ia0 = _mm512_dpbusd_epi32(ia0, w, _mm512_set1_epi32(nativeActivationWord(a0, group * 4)));
                    ia1 = _mm512_dpbusd_epi32(ia1, w, _mm512_set1_epi32(nativeActivationWord(a1, group * 4)));
                    ia2 = _mm512_dpbusd_epi32(ia2, w, _mm512_set1_epi32(nativeActivationWord(a2, group * 4)));
                    ia3 = _mm512_dpbusd_epi32(ia3, w, _mm512_set1_epi32(nativeActivationWord(a3, group * 4)));
                }
                const __m512 w_scale = loadScales512(packed, reinterpret_cast<const uint16_t *>(unit + scale_off) + col_offset);
                fp0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0, _mm512_sub_epi32(ia0, q8WeightBias512(a0)), w_scale,
                    nativeQuantisedFP16ScaleToFP32(a0.d));
                fp1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1, _mm512_sub_epi32(ia1, q8WeightBias512(a1)), w_scale,
                    nativeQuantisedFP16ScaleToFP32(a1.d));
                fp2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp2, _mm512_sub_epi32(ia2, q8WeightBias512(a2)), w_scale,
                    nativeQuantisedFP16ScaleToFP32(a2.d));
                fp3 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp3, _mm512_sub_epi32(ia3, q8WeightBias512(a3)), w_scale,
                    nativeQuantisedFP16ScaleToFP32(a3.d));
            }
            if constexpr (SumPairs)
            {
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col_offset, _mm512_add_ps(fp0, fp1));
                storeNativeQuantisedLiveAVX512(C_row2, chunk_cols, col_offset, _mm512_add_ps(fp2, fp3));
            }
            else
            {
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col_offset, fp0);
                storeNativeQuantisedLiveAVX512(C_row1, chunk_cols, col_offset, fp1);
                storeNativeQuantisedLiveAVX512(C_row2, chunk_cols, col_offset, fp2);
                storeNativeQuantisedLiveAVX512(C_row3, chunk_cols, col_offset, fp3);
            }
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            run_loop.template operator()<true>();
        else
            run_loop.template operator()<false>();
    }

    /** @brief Execute one 16-column sub-chunk (`z` in `[0, 3]`) of a single-row Q8_0 tile on AVX-512. */
    inline void gemv_native_quantised_avx512_subchunk_q8(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int z,
        int kb_start,
        int kb_end,
        int next_chunk = -1,
        const uint8_t *next_chunk_data = nullptr,
        int next_z = 0) noexcept
    {
        const int chunk_cols = std::min(64, packed.N - chunk * 64);
        const int col_offset = z * 16;
        const size_t z_byte_off = static_cast<size_t>(z) * 64u;
        const size_t nz_byte_off = static_cast<size_t>(next_z) * 64u;
        const size_t nz_col_off = static_cast<size_t>(next_z) * 16u;
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const uint8_t *const next_chunk_base = (next_chunk_data != nullptr)
            ? next_chunk_data
            : ((next_chunk >= 0) ? (packed.interleavedBase() + packed.blockOffset(next_chunk, 0)) : nullptr);
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const int bpr = packed.blocks_per_row;
        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        auto run_loop = [&]<bool GPUAligned, bool UseT1>() noexcept {
            __m512 fp = _mm512_setzero_ps();
            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const bool t1_in = (kb + pf_dist < kb_end);
                const bool t0_in = (kb + pf_l1 < kb_end);
                const char *const pf_t1 = avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                    unit, next_chunk_base, kb, kb_end, bpr, pf_dist, block_stride);
                const char *const pf_t0 = UseT1
                    ? avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                          unit, next_chunk_base, kb, kb_end, bpr, pf_l1, block_stride)
                    : nullptr;
                const size_t t1_zoff = t1_in ? z_byte_off : nz_byte_off;
                const size_t t0_zoff = t0_in ? z_byte_off : nz_byte_off;
                const size_t t1_soff = scale_off + (t1_in ? static_cast<size_t>(col_offset) : nz_col_off) * 2u;
                const size_t t0_soff = scale_off + (t0_in ? static_cast<size_t>(col_offset) : nz_col_off) * 2u;
                if constexpr (UseT1)
                {
                    if (pf_t1 != nullptr) _mm_prefetch(pf_t1 + t1_soff, _MM_HINT_T1);
                    if (pf_t0 != nullptr) _mm_prefetch(pf_t0 + t0_soff, _MM_HINT_T0);
                }
                else if (pf_t1 != nullptr)
                {
                    _mm_prefetch(pf_t1 + t1_soff, _MM_HINT_T0);
                }
                const Q8_1Block &a = A_q8[kb];
                __m512i ia = _mm512_setzero_si512();
                for (int group = 0; group < 8; ++group)
                {
                    const size_t gbase = static_cast<size_t>(group) * 256u;
                    if constexpr (UseT1)
                    {
                        if (pf_t1 != nullptr) _mm_prefetch(pf_t1 + gbase + t1_zoff, _MM_HINT_T1);
                        if (pf_t0 != nullptr) _mm_prefetch(pf_t0 + gbase + t0_zoff, _MM_HINT_T0);
                    }
                    else if (pf_t1 != nullptr)
                    {
                        _mm_prefetch(pf_t1 + gbase + t1_zoff, _MM_HINT_T0);
                    }
                    const __m512i w = _mm512_xor_si512(_mm512_load_si512(unit + gbase + z_byte_off), sign_bit);
                    ia = _mm512_dpbusd_epi32(ia, w, _mm512_set1_epi32(nativeActivationWord(a, group * 4)));
                }
                const __m512i c = _mm512_sub_epi32(ia, q8WeightBias512(a));
                const __m512 w_scale = loadScales512(packed, reinterpret_cast<const uint16_t *>(unit + scale_off) + col_offset);
                fp = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp, c, w_scale,
                    nativeQuantisedFP16ScaleToFP32(a.d));
            }
            storeNativeQuantisedLiveAVX512(C, chunk_cols, col_offset, fp);
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            if (use_t1)
                run_loop.template operator()<true, true>();
            else
                run_loop.template operator()<true, false>();
        }
        else
        {
            if (use_t1)
                run_loop.template operator()<false, true>();
            else
                run_loop.template operator()<false, false>();
        }
    }

    /** @brief Execute one contiguous 32-column half-chunk (`half` in `{0, 1}`) of a two-row Q8_0 tile on AVX-512. */
    template <bool SumPairs = false>
    inline void gemm_2row_q8_halfchunk_avx512(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int half,
        int kb_start,
        int kb_end,
        bool accumulate,
        int next_chunk = -1) noexcept
    {
        const int chunk_cols = std::min(64, packed.N - chunk * 64);
        const int z0 = half * 2;
        const int col0 = z0 * 16;
        const int col1 = (z0 + 1) * 16;
        const size_t z0_byte_off = static_cast<size_t>(z0) * 64u;
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const uint8_t *const next_chunk_base = (next_chunk >= 0)
            ? (packed.interleavedBase() + packed.blockOffset(next_chunk, 0)) : nullptr;
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        auto run_loop = [&]<bool GPUAligned>() noexcept {
            __m512 fp0_0 = accumulate ? _mm512_loadu_ps(C_row0 + col0) : _mm512_setzero_ps();
            __m512 fp0_1 = accumulate ? _mm512_loadu_ps(C_row0 + col1) : _mm512_setzero_ps();
            __m512 fp1_0 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + col0) : _mm512_setzero_ps();
            __m512 fp1_1 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + col1) : _mm512_setzero_ps();
            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const uint8_t *const pf_unit =
                    (kb + 1 < kb_end) ? (unit + block_stride)
                    : (next_chunk_base != nullptr ? next_chunk_base : unit);
                _mm_prefetch(reinterpret_cast<const char *>(pf_unit + scale_off + static_cast<size_t>(col0) * 2u), _MM_HINT_T0);
                const Q8_1Block &a0 = A_q8_row0[kb];
                const Q8_1Block &a1 = A_q8_row1[kb];
                __m512i ia0_0 = _mm512_setzero_si512(), ia0_1 = _mm512_setzero_si512();
                __m512i ia1_0 = _mm512_setzero_si512(), ia1_1 = _mm512_setzero_si512();
                for (int group = 0; group < 8; ++group)
                {
                    const size_t goff = static_cast<size_t>(group) * 256u + z0_byte_off;
                    if ((group & 1) == 0)
                        _mm_prefetch(reinterpret_cast<const char *>(pf_unit + goff), _MM_HINT_T0);
                    const __m512i a0_bc = _mm512_set1_epi32(nativeActivationWord(a0, group * 4));
                    const __m512i a1_bc = _mm512_set1_epi32(nativeActivationWord(a1, group * 4));
                    const __m512i w0 = _mm512_xor_si512(_mm512_load_si512(unit + goff), sign_bit);
                    const __m512i w1 = _mm512_xor_si512(_mm512_load_si512(unit + goff + 64u), sign_bit);
                    ia0_0 = _mm512_dpbusd_epi32(ia0_0, w0, a0_bc);
                    ia0_1 = _mm512_dpbusd_epi32(ia0_1, w1, a0_bc);
                    ia1_0 = _mm512_dpbusd_epi32(ia1_0, w0, a1_bc);
                    ia1_1 = _mm512_dpbusd_epi32(ia1_1, w1, a1_bc);
                }
                const __m512i b0 = q8WeightBias512(a0);
                const __m512i b1 = q8WeightBias512(a1);
                const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + scale_off) + col0;
                const __m512 sc0 = loadScales512(packed, sc_ptr);
                const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
                const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                const float d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                fp0_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_0, _mm512_sub_epi32(ia0_0, b0), sc0, d0);
                fp0_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_1, _mm512_sub_epi32(ia0_1, b0), sc1, d0);
                fp1_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_0, _mm512_sub_epi32(ia1_0, b1), sc0, d1);
                fp1_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_1, _mm512_sub_epi32(ia1_1, b1), sc1, d1);
            }
            if constexpr (SumPairs)
            {
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col0, _mm512_add_ps(fp0_0, fp1_0));
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col1, _mm512_add_ps(fp0_1, fp1_1));
            }
            else
            {
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col0, fp0_0);
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col1, fp0_1);
                storeNativeQuantisedLiveAVX512(C_row1, chunk_cols, col0, fp1_0);
                storeNativeQuantisedLiveAVX512(C_row1, chunk_cols, col1, fp1_1);
            }
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            run_loop.template operator()<true>();
        else
            run_loop.template operator()<false>();
    }

    /** @brief Execute three contiguous 16-column ZMM strips (`z0` in `{0, 1}` -> 48 cols) of a two-row Q8_0 tile on AVX-512. */
    template <bool SumPairs = false>
    inline void gemm_2row_q8_three_z_avx512(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int z0,
        int kb_start,
        int kb_end,
        bool accumulate,
        int next_chunk = -1) noexcept
    {
        const int chunk_cols = std::min(64, packed.N - chunk * 64);
        const int col0 = z0 * 16;
        const int col1 = (z0 + 1) * 16;
        const int col2 = (z0 + 2) * 16;
        const size_t z0_byte_off = static_cast<size_t>(z0) * 64u;
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const uint8_t *const next_chunk_base = (next_chunk >= 0)
            ? (packed.interleavedBase() + packed.blockOffset(next_chunk, 0)) : nullptr;
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        auto run_loop = [&]<bool GPUAligned>() noexcept {
            __m512 fp0_0 = accumulate ? _mm512_loadu_ps(C_row0 + col0) : _mm512_setzero_ps();
            __m512 fp0_1 = accumulate ? _mm512_loadu_ps(C_row0 + col1) : _mm512_setzero_ps();
            __m512 fp0_2 = accumulate ? _mm512_loadu_ps(C_row0 + col2) : _mm512_setzero_ps();
            __m512 fp1_0 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + col0) : _mm512_setzero_ps();
            __m512 fp1_1 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + col1) : _mm512_setzero_ps();
            __m512 fp1_2 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + col2) : _mm512_setzero_ps();
            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const uint8_t *const pf_unit =
                    (kb + 1 < kb_end) ? (unit + block_stride)
                    : (next_chunk_base != nullptr ? next_chunk_base : unit);
                _mm_prefetch(reinterpret_cast<const char *>(pf_unit + scale_off + static_cast<size_t>(col0) * 2u), _MM_HINT_T0);
                const Q8_1Block &a0 = A_q8_row0[kb];
                const Q8_1Block &a1 = A_q8_row1[kb];
                __m512i ia0_0 = _mm512_setzero_si512(), ia0_1 = _mm512_setzero_si512(), ia0_2 = _mm512_setzero_si512();
                __m512i ia1_0 = _mm512_setzero_si512(), ia1_1 = _mm512_setzero_si512(), ia1_2 = _mm512_setzero_si512();
                for (int group = 0; group < 8; ++group)
                {
                    const size_t goff = static_cast<size_t>(group) * 256u + z0_byte_off;
                    if ((group & 1) == 0)
                        _mm_prefetch(reinterpret_cast<const char *>(pf_unit + goff), _MM_HINT_T0);
                    const __m512i a0_bc = _mm512_set1_epi32(nativeActivationWord(a0, group * 4));
                    const __m512i a1_bc = _mm512_set1_epi32(nativeActivationWord(a1, group * 4));
                    const __m512i w0 = _mm512_xor_si512(_mm512_load_si512(unit + goff), sign_bit);
                    const __m512i w1 = _mm512_xor_si512(_mm512_load_si512(unit + goff + 64u), sign_bit);
                    const __m512i w2 = _mm512_xor_si512(_mm512_load_si512(unit + goff + 128u), sign_bit);
                    ia0_0 = _mm512_dpbusd_epi32(ia0_0, w0, a0_bc);
                    ia0_1 = _mm512_dpbusd_epi32(ia0_1, w1, a0_bc);
                    ia0_2 = _mm512_dpbusd_epi32(ia0_2, w2, a0_bc);
                    ia1_0 = _mm512_dpbusd_epi32(ia1_0, w0, a1_bc);
                    ia1_1 = _mm512_dpbusd_epi32(ia1_1, w1, a1_bc);
                    ia1_2 = _mm512_dpbusd_epi32(ia1_2, w2, a1_bc);
                }
                const __m512i b0 = q8WeightBias512(a0);
                const __m512i b1 = q8WeightBias512(a1);
                const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + scale_off) + col0;
                const __m512 sc0 = loadScales512(packed, sc_ptr);
                const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
                const __m512 sc2 = loadScales512(packed, sc_ptr + 32);
                const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                const float d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                fp0_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_0, _mm512_sub_epi32(ia0_0, b0), sc0, d0);
                fp0_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_1, _mm512_sub_epi32(ia0_1, b0), sc1, d0);
                fp0_2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_2, _mm512_sub_epi32(ia0_2, b0), sc2, d0);
                fp1_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_0, _mm512_sub_epi32(ia1_0, b1), sc0, d1);
                fp1_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_1, _mm512_sub_epi32(ia1_1, b1), sc1, d1);
                fp1_2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_2, _mm512_sub_epi32(ia1_2, b1), sc2, d1);
            }
            if constexpr (SumPairs)
            {
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col0, _mm512_add_ps(fp0_0, fp1_0));
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col1, _mm512_add_ps(fp0_1, fp1_1));
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col2, _mm512_add_ps(fp0_2, fp1_2));
            }
            else
            {
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col0, fp0_0);
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col1, fp0_1);
                storeNativeQuantisedLiveAVX512(C_row0, chunk_cols, col2, fp0_2);
                storeNativeQuantisedLiveAVX512(C_row1, chunk_cols, col0, fp1_0);
                storeNativeQuantisedLiveAVX512(C_row1, chunk_cols, col1, fp1_1);
                storeNativeQuantisedLiveAVX512(C_row1, chunk_cols, col2, fp1_2);
            }
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            run_loop.template operator()<true>();
        else
            run_loop.template operator()<false>();
    }

    /** @brief Execute one contiguous 32-column half-chunk (`half` in `{0, 1}`) of a single-row Q8_0 tile on AVX-512. */
    inline void gemv_native_quantised_avx512_halfchunk_q8(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int half,
        int kb_start,
        int kb_end,
        int next_chunk = -1) noexcept
    {
        const int chunk_cols = std::min(64, packed.N - chunk * 64);
        const int z0 = half * 2;
        const int col0 = z0 * 16;
        const int col1 = (z0 + 1) * 16;
        const size_t z0_byte_off = static_cast<size_t>(z0) * 64u;
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const uint8_t *const next_chunk_base = (next_chunk >= 0)
            ? (packed.interleavedBase() + packed.blockOffset(next_chunk, 0)) : nullptr;
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        auto run_loop = [&]<bool GPUAligned>() noexcept {
            __m512 fp0 = _mm512_setzero_ps();
            __m512 fp1 = _mm512_setzero_ps();
            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const uint8_t *const pf_unit =
                    (kb + 1 < kb_end) ? (unit + block_stride)
                    : (next_chunk_base != nullptr ? next_chunk_base : unit);
                _mm_prefetch(reinterpret_cast<const char *>(pf_unit + scale_off + static_cast<size_t>(col0) * 2u), _MM_HINT_T0);
                const Q8_1Block &a = A_q8[kb];
                __m512i ia0 = _mm512_setzero_si512();
                __m512i ia1 = _mm512_setzero_si512();
                for (int group = 0; group < 8; ++group)
                {
                    const size_t goff = static_cast<size_t>(group) * 256u + z0_byte_off;
                    if ((group & 1) == 0)
                        _mm_prefetch(reinterpret_cast<const char *>(pf_unit + goff), _MM_HINT_T0);
                    const __m512i a_bc = _mm512_set1_epi32(nativeActivationWord(a, group * 4));
                    const __m512i w0 = _mm512_xor_si512(_mm512_load_si512(unit + goff), sign_bit);
                    const __m512i w1 = _mm512_xor_si512(_mm512_load_si512(unit + goff + 64u), sign_bit);
                    ia0 = _mm512_dpbusd_epi32(ia0, w0, a_bc);
                    ia1 = _mm512_dpbusd_epi32(ia1, w1, a_bc);
                }
                const __m512i b = q8WeightBias512(a);
                const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + scale_off) + col0;
                const __m512 sc0 = loadScales512(packed, sc_ptr);
                const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
                const float d = nativeQuantisedFP16ScaleToFP32(a.d);
                fp0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0, _mm512_sub_epi32(ia0, b), sc0, d);
                fp1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1, _mm512_sub_epi32(ia1, b), sc1, d);
            }
            storeNativeQuantisedLiveAVX512(C, chunk_cols, col0, fp0);
            storeNativeQuantisedLiveAVX512(C, chunk_cols, col1, fp1);
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            run_loop.template operator()<true>();
        else
            run_loop.template operator()<false>();
    }

    /** @brief Execute three contiguous 16-column ZMM strips (`z0` in `{0, 1}` -> 48 cols) of a single-row Q8_0 tile on AVX-512. */
    inline void gemv_native_quantised_avx512_three_z_q8(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int z0,
        int kb_start,
        int kb_end,
        int next_chunk = -1) noexcept
    {
        const int chunk_cols = std::min(64, packed.N - chunk * 64);
        const int col0 = z0 * 16;
        const int col1 = (z0 + 1) * 16;
        const int col2 = (z0 + 2) * 16;
        const size_t z0_byte_off = static_cast<size_t>(z0) * 64u;
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const uint8_t *const next_chunk_base = (next_chunk >= 0)
            ? (packed.interleavedBase() + packed.blockOffset(next_chunk, 0)) : nullptr;
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        auto run_loop = [&]<bool GPUAligned>() noexcept {
            __m512 fp0 = _mm512_setzero_ps();
            __m512 fp1 = _mm512_setzero_ps();
            __m512 fp2 = _mm512_setzero_ps();
            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const uint8_t *const pf_unit =
                    (kb + 1 < kb_end) ? (unit + block_stride)
                    : (next_chunk_base != nullptr ? next_chunk_base : unit);
                _mm_prefetch(reinterpret_cast<const char *>(pf_unit + scale_off + static_cast<size_t>(col0) * 2u), _MM_HINT_T0);
                const Q8_1Block &a = A_q8[kb];
                __m512i ia0 = _mm512_setzero_si512(), ia1 = _mm512_setzero_si512(), ia2 = _mm512_setzero_si512();
                for (int group = 0; group < 8; ++group)
                {
                    const size_t goff = static_cast<size_t>(group) * 256u + z0_byte_off;
                    if ((group & 1) == 0)
                        _mm_prefetch(reinterpret_cast<const char *>(pf_unit + goff), _MM_HINT_T0);
                    const __m512i a_bc = _mm512_set1_epi32(nativeActivationWord(a, group * 4));
                    const __m512i w0 = _mm512_xor_si512(_mm512_load_si512(unit + goff), sign_bit);
                    const __m512i w1 = _mm512_xor_si512(_mm512_load_si512(unit + goff + 64u), sign_bit);
                    const __m512i w2 = _mm512_xor_si512(_mm512_load_si512(unit + goff + 128u), sign_bit);
                    ia0 = _mm512_dpbusd_epi32(ia0, w0, a_bc);
                    ia1 = _mm512_dpbusd_epi32(ia1, w1, a_bc);
                    ia2 = _mm512_dpbusd_epi32(ia2, w2, a_bc);
                }
                const __m512i b = q8WeightBias512(a);
                const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + scale_off) + col0;
                const __m512 sc0 = loadScales512(packed, sc_ptr);
                const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
                const __m512 sc2 = loadScales512(packed, sc_ptr + 32);
                const float d = nativeQuantisedFP16ScaleToFP32(a.d);
                fp0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0, _mm512_sub_epi32(ia0, b), sc0, d);
                fp1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1, _mm512_sub_epi32(ia1, b), sc1, d);
                fp2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp2, _mm512_sub_epi32(ia2, b), sc2, d);
            }
            storeNativeQuantisedLiveAVX512(C, chunk_cols, col0, fp0);
            storeNativeQuantisedLiveAVX512(C, chunk_cols, col1, fp1);
            storeNativeQuantisedLiveAVX512(C, chunk_cols, col2, fp2);
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            run_loop.template operator()<true>();
        else
            run_loop.template operator()<false>();
    }

    template<bool SumPairs=false, bool Bounded=false>
    inline void gemm_2row_non_nibble_chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate,
        int columns = 64,
        int next_chunk = -1)
    {
        (void)columns;
        // A paired publication (row0 + row1 into C_row0, C_row1 untouched)
        // exists only in the Q5 single-scale and signed-Q8 programs. Compact
        // multi-scale and native Q6 tiles publish each row; they fail closed
        // before any write rather than silently writing the wrong rows.
        if constexpr (SumPairs)
            if (packed.usesCompactMultiScale() || packed.usesQ6KNativeDualScale())
                throw std::invalid_argument(
                    "Paired NativeQuantised publication requires a Q5 single-scale or signed-Q8 prepared encoding");
        if (packed.usesCompactMultiScale())
        {
            multi_scale::dispatch<16>(packed, std::array{A_q8_row0, A_q8_row1},
                                      std::array{C_row0, C_row1}, chunk, kb_start, kb_end, accumulate);
            return;
        }
        if (packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale)
            return q5::dispatch<16, SumPairs>(packed, std::array{A_q8_row0, A_q8_row1},
                std::array{C_row0, C_row1}, chunk, kb_start, kb_end, accumulate);
        if (packed.usesQ6KNativeDualScale())
        {
            gemmQ6KNativeTwoRowsAVX512Chunk(
                packed,
                A_q8_row0,
                A_q8_row1,
                C_row0,
                C_row1,
                chunk,
                kb_start,
                kb_end,
                accumulate);
            return;
        }
        if (!packed.usesSignedInt8SingleScale())
            throw std::invalid_argument(
                "AVX-512 non-nibble two-row kernel received an unsupported packed encoding");

        const int total_chunks = (packed.N + 63) / 64;
        const int eff_next = (next_chunk >= 0) ? next_chunk : ((chunk + 1 < total_chunks) ? (chunk + 1) : -1);
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const uint8_t *const next_chunk_base = (eff_next >= 0)
            ? (packed.interleavedBase() + packed.blockOffset(eff_next, 0)) : nullptr;
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
        const int bpr = packed.blocks_per_row;
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        auto run_loop = [&]<bool GPUAligned, bool UseT1>() noexcept {
            __m512 fp0_0 = accumulate ? _mm512_loadu_ps(C_row0) : _mm512_setzero_ps();
            __m512 fp0_1 = accumulate ? _mm512_loadu_ps(C_row0 + 16) : _mm512_setzero_ps();
            __m512 fp0_2 = accumulate ? _mm512_loadu_ps(C_row0 + 32) : _mm512_setzero_ps();
            __m512 fp0_3 = accumulate ? _mm512_loadu_ps(C_row0 + 48) : _mm512_setzero_ps();
            __m512 fp1_0 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1) : _mm512_setzero_ps();
            __m512 fp1_1 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + 16) : _mm512_setzero_ps();
            __m512 fp1_2 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + 32) : _mm512_setzero_ps();
            __m512 fp1_3 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + 48) : _mm512_setzero_ps();

            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const Q8_1Block &a0 = A_q8_row0[kb];
                const Q8_1Block &a1 = A_q8_row1[kb];
                const float a0_scale = nativeQuantisedFP16ScaleToFP32(a0.d);
                const float a1_scale = nativeQuantisedFP16ScaleToFP32(a1.d);
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const char *const pf_t1 = avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                    unit, next_chunk_base, kb, kb_end, bpr, pf_dist, block_stride);
                const char *const pf_t0 = UseT1
                    ? avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                          unit, next_chunk_base, kb, kb_end, bpr, pf_l1, block_stride)
                    : nullptr;

                __m512i ia0_0 = _mm512_setzero_si512(), ia0_1 = _mm512_setzero_si512();
                __m512i ia0_2 = _mm512_setzero_si512(), ia0_3 = _mm512_setzero_si512();
                __m512i ia1_0 = _mm512_setzero_si512(), ia1_1 = _mm512_setzero_si512();
                __m512i ia1_2 = _mm512_setzero_si512(), ia1_3 = _mm512_setzero_si512();

#pragma GCC unroll 8
                for (int group = 0; group < 8; ++group)
                {
                    const size_t goff = static_cast<size_t>(group) * 256u;
                    const uint8_t *const gp = unit + goff;
                    if constexpr (UseT1)
                    {
                        if (pf_t1 != nullptr)
                        {
                            const char *const pfg = pf_t1 + goff;
                            _mm_prefetch(pfg + 0, _MM_HINT_T1);
                            _mm_prefetch(pfg + 64, _MM_HINT_T1);
                            _mm_prefetch(pfg + 128, _MM_HINT_T1);
                            _mm_prefetch(pfg + 192, _MM_HINT_T1);
                        }
                        if (pf_t0 != nullptr && (group & 1) == 0)
                        {
                            const char *const pfg0 = pf_t0 + goff;
                            _mm_prefetch(pfg0 + 0, _MM_HINT_T0);
                            _mm_prefetch(pfg0 + 128, _MM_HINT_T0);
                        }
                    }
                    else if (pf_t1 != nullptr)
                    {
                        _mm_prefetch(pf_t1 + goff, _MM_HINT_T0);
                    }
                    const __m512i a0_bc =
                        _mm512_set1_epi32(nativeActivationWord(a0, group * 4));
                    const __m512i a1_bc =
                        _mm512_set1_epi32(nativeActivationWord(a1, group * 4));

// Load-use-discard: 1 B register live at a time (not 4), XOR sign bit once for both rows.
// Peak: 8 INT32 + 8 FP32 + 2 A + 1 B + 1 const = 20 ZMMs.
#define INT8_SUBCHUNK(Z, IA0, IA1)                                               \
    {                                                                            \
        const __m512i b = _mm512_xor_si512(                                      \
            _mm512_load_si512(gp + static_cast<size_t>(Z) * 64u),                \
            sign_bit);                                                           \
        IA0 = _mm512_dpbusd_epi32(IA0, b, a0_bc);                                \
        IA1 = _mm512_dpbusd_epi32(IA1, b, a1_bc);                                \
    }
                    INT8_SUBCHUNK(0, ia0_0, ia1_0)
                    INT8_SUBCHUNK(1, ia0_1, ia1_1)
                    INT8_SUBCHUNK(2, ia0_2, ia1_2)
                    INT8_SUBCHUNK(3, ia0_3, ia1_3)
#undef INT8_SUBCHUNK
                }
                if constexpr (UseT1)
                {
                    if (pf_t1 != nullptr)
                    {
                        _mm_prefetch(pf_t1 + scale_off, _MM_HINT_T1);
                        _mm_prefetch(pf_t1 + scale_off + 64, _MM_HINT_T1);
                    }
                    if (pf_t0 != nullptr)
                    {
                        _mm_prefetch(pf_t0 + scale_off, _MM_HINT_T0);
                        _mm_prefetch(pf_t0 + scale_off + 64, _MM_HINT_T0);
                    }
                }
                else if (pf_t1 != nullptr)
                {
                    _mm_prefetch(pf_t1 + scale_off, _MM_HINT_T0);
                }

                const __m512i bias0 = q8WeightBias512(a0);
                const __m512i bias1 = q8WeightBias512(a1);
                ia0_0 = _mm512_sub_epi32(ia0_0, bias0);
                ia1_0 = _mm512_sub_epi32(ia1_0, bias1);
                ia0_1 = _mm512_sub_epi32(ia0_1, bias0);
                ia1_1 = _mm512_sub_epi32(ia1_1, bias1);
                ia0_2 = _mm512_sub_epi32(ia0_2, bias0);
                ia1_2 = _mm512_sub_epi32(ia1_2, bias1);
                ia0_3 = _mm512_sub_epi32(ia0_3, bias0);
                ia1_3 = _mm512_sub_epi32(ia1_3, bias1);

                // Scale (shared b_scales loads)
                const uint16_t *const b_scales = reinterpret_cast<const uint16_t *>(unit + scale_off);
                const __m512 bs0 = loadScales512(packed, b_scales);
                const __m512 bs1 = loadScales512(packed, b_scales + 16);
                const __m512 bs2 = loadScales512(packed, b_scales + 32);
                const __m512 bs3 = loadScales512(packed, b_scales + 48);

                // Admission binds signed Q8 to its symmetric catalogued source, so
                // there is no minimum plane (as in the 1-, 3- and 4-row kernels).
                fp0_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_0, ia0_0, bs0, a0_scale);
                fp0_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_1, ia0_1, bs1, a0_scale);
                fp0_2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_2, ia0_2, bs2, a0_scale);
                fp0_3 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_3, ia0_3, bs3, a0_scale);
                fp1_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_0, ia1_0, bs0, a1_scale);
                fp1_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_1, ia1_1, bs1, a1_scale);
                fp1_2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_2, ia1_2, bs2, a1_scale);
                fp1_3 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_3, ia1_3, bs3, a1_scale);
            }

            if constexpr(SumPairs) _mm512_storeu_ps(C_row0,_mm512_add_ps(fp0_0,fp1_0)); else _mm512_storeu_ps(C_row0,fp0_0);
            if constexpr(SumPairs) _mm512_storeu_ps(C_row0 + 16,_mm512_add_ps(fp0_1,fp1_1)); else _mm512_storeu_ps(C_row0 + 16,fp0_1);
            if constexpr(SumPairs) _mm512_storeu_ps(C_row0 + 32,_mm512_add_ps(fp0_2,fp1_2)); else _mm512_storeu_ps(C_row0 + 32,fp0_2);
            if constexpr(SumPairs) _mm512_storeu_ps(C_row0 + 48,_mm512_add_ps(fp0_3,fp1_3)); else _mm512_storeu_ps(C_row0 + 48,fp0_3);
            if constexpr(!SumPairs) _mm512_storeu_ps(C_row1,fp1_0);
            if constexpr(!SumPairs) _mm512_storeu_ps(C_row1 + 16,fp1_1);
            if constexpr(!SumPairs) _mm512_storeu_ps(C_row1 + 32,fp1_2);
            if constexpr(!SumPairs) _mm512_storeu_ps(C_row1 + 48,fp1_3);
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            if (use_t1)
                run_loop.template operator()<true, true>();
            else
                run_loop.template operator()<true, false>();
        }
        else
        {
            if (use_t1)
                run_loop.template operator()<false, true>();
            else
                run_loop.template operator()<false, false>();
        }
    }

    /**
     * @brief Execute two signed Q8 rows with an ordered register K tree.
     *
     * Two adjacent 16-column segments keep both row partials and reductions in
     * registers while every prepared weight vector feeds both activation rows.
     * A K partition begins at positive zero and is folded only after all of its
     * blocks complete, exactly matching the cross-device projection contract.
     * Splitting the 64-column chunk in half stays below the AVX-512 register
     * budget and avoids the staged microkernel's repeated call/spill prologue.
     *
     * @param packed Prepared signed Q8 matrix.
     * @param row0 First Q8_1 activation row.
     * @param row1 Second Q8_1 activation row.
     * @param output0 First FP32 destination row.
     * @param output1 Second FP32 destination row.
     * @param chunk Sixty-four-column output chunk.
     * @param K_blocks Number of source Q8_1 blocks.
     * @param k_tiles Ordered K-partition count.
     * @param k_blocks_per_tile Consecutive blocks in one partition.
     */
    inline void gemmTwoRowsSignedQ8AVX512OrderedPartitionsImpl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *row0,
        const Q8_1Block *row1,
        float *output0,
        float *output1,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile)
    {

        for (int zbase = 0; zbase < 4; zbase += 2)
        {
            __m512 reduced0_0 = _mm512_setzero_ps();
            __m512 reduced0_1 = _mm512_setzero_ps();
            __m512 reduced1_0 = _mm512_setzero_ps();
            __m512 reduced1_1 = _mm512_setzero_ps();

            for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
            {
                __m512 partial0_0 = _mm512_setzero_ps();
                __m512 partial0_1 = _mm512_setzero_ps();
                __m512 partial1_0 = _mm512_setzero_ps();
                __m512 partial1_1 = _mm512_setzero_ps();
                const int kb_start = k_tile * k_blocks_per_tile;
                const int kb_end = std::min(
                    kb_start + k_blocks_per_tile, K_blocks);

                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const Q8_1Block &activation0 = row0[kb];
                    const Q8_1Block &activation1 = row1[kb];
                    __m512i dot0_0 = _mm512_setzero_si512();
                    __m512i dot0_1 = _mm512_setzero_si512();
                    __m512i dot1_0 = _mm512_setzero_si512();
                    __m512i dot1_1 = _mm512_setzero_si512();

                    for (int group = 0; group < 8; ++group)
                    {
                        const __m512i weight0 = _mm512_load_si512(
                            packed.interleavedB(
                                chunk, kb, group, zbase));
                        const __m512i weight1 = _mm512_load_si512(
                            packed.interleavedB(
                                chunk, kb, group, zbase + 1));
                        const __m512i a0 = _mm512_set1_epi32(
                            nativeActivationWord(
                                activation0, group * 4));
                        const __m512i a1 = _mm512_set1_epi32(
                            nativeActivationWord(
                                activation1, group * 4));
                        dot0_0 = dotSignedQ8Weights512(dot0_0, a0, weight0);
                        dot0_1 = dotSignedQ8Weights512(dot0_1, a0, weight1);
                        dot1_0 = dotSignedQ8Weights512(dot1_0, a1, weight0);
                        dot1_1 = dotSignedQ8Weights512(dot1_1, a1, weight1);
                    }

                    dot0_0 = _mm512_sub_epi32(dot0_0, q8WeightBias512(activation0));
                    dot1_0 = _mm512_sub_epi32(dot1_0, q8WeightBias512(activation1));
                    dot0_1 = _mm512_sub_epi32(dot0_1, q8WeightBias512(activation0));
                    dot1_1 = _mm512_sub_epi32(dot1_1, q8WeightBias512(activation1));
                    const uint16_t *scales =
                        packed.admittedChunkScales(chunk, kb) + zbase * 16;
                    const __m512 scale0 = loadScales512(packed, scales);
                    const __m512 scale1 = loadScales512(packed, scales + 16);
                    const float activation_scale0 =
                        nativeQuantisedFP16ScaleToFP32(activation0.d);
                    const float activation_scale1 =
                        nativeQuantisedFP16ScaleToFP32(activation1.d);

                    partial0_0 = accumulateSingleScaleBlockAVX512(
                        partial0_0,
                        dot0_0,
                        scale0,
                        activation_scale0,
                        CPUProjectionNumericalPolicy::GPUAlignedExpert);
                    partial0_1 = accumulateSingleScaleBlockAVX512(
                        partial0_1,
                        dot0_1,
                        scale1,
                        activation_scale0,
                        CPUProjectionNumericalPolicy::GPUAlignedExpert);
                    partial1_0 = accumulateSingleScaleBlockAVX512(
                        partial1_0,
                        dot1_0,
                        scale0,
                        activation_scale1,
                        CPUProjectionNumericalPolicy::GPUAlignedExpert);
                    partial1_1 = accumulateSingleScaleBlockAVX512(
                        partial1_1,
                        dot1_1,
                        scale1,
                        activation_scale1,
                        CPUProjectionNumericalPolicy::GPUAlignedExpert);
                }

                if (k_tile == 0)
                {
                    reduced0_0 = partial0_0;
                    reduced0_1 = partial0_1;
                    reduced1_0 = partial1_0;
                    reduced1_1 = partial1_1;
                }
                else
                {
                    reduced0_0 = addOrderedAVX512(reduced0_0, partial0_0);
                    reduced0_1 = addOrderedAVX512(reduced0_1, partial0_1);
                    reduced1_0 = addOrderedAVX512(reduced1_0, partial1_0);
                    reduced1_1 = addOrderedAVX512(reduced1_1, partial1_1);
                }
            }

            _mm512_storeu_ps(output0 + zbase * 16, reduced0_0);
            _mm512_storeu_ps(output0 + (zbase + 1) * 16, reduced0_1);
            _mm512_storeu_ps(output1 + zbase * 16, reduced1_0);
            _mm512_storeu_ps(output1 + (zbase + 1) * 16, reduced1_1);
        }
    }

    /**
     * @brief Dispatch the signed Q8 two-row ordered tree by layout.
     *
     * @throws std::invalid_argument When the matrix is not encoded as
     *         SignedInt8SingleScale.
     */
    inline void gemmTwoRowsSignedQ8AVX512OrderedPartitions(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *row0,
        const Q8_1Block *row1,
        float *output0,
        float *output1,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile)
    {
        if (!packed.usesSignedInt8SingleScale())
        {
            throw std::invalid_argument(
                "Ordered signed Q8 tree received another encoding");
        }
        return gemmTwoRowsSignedQ8AVX512OrderedPartitionsImpl(
            packed,
            row0,
            row1,
            output0,
            output1,
            chunk,
            K_blocks,
            k_tiles,
            k_blocks_per_tile);
    }

    /**
     * @brief Fold one 64-column AVX-512 partition into an ordered reduction.
     *
     * The first partition publishes its value directly. Later partitions are
     * added strictly in increasing partition order, reproducing the device
     * projection tree without retaining all partition planes in memory.
     *
     * @param destination Running 64-column reduction.
     * @param partial Newly completed 64-column K-partition.
     * @param first_partition Whether @p partial initializes the reduction.
     */
    template <bool Bounded = false>
    inline void foldOrderedAVX512Partition(
        float *destination,
        const float *partial,
        bool first_partition,
        int columns = 64)
    {
        for (int segment = 0; segment < (Bounded ? (columns + 15) / 16 : 4); ++segment)
        {
            const __m512 value = _mm512_load_ps(partial + segment * 16);
            const int offset = segment * 16;
            const auto sum = first_partition ? value : addOrderedAVX512(
                readProjectionOutputVector<Bounded, 16, __m512>(destination, columns, offset, true), value);
            publishProjectionOutputVector<Bounded, 16>(destination, columns, offset, sum);
        }
    }

    /**
     * @brief Execute a two-row device-ordered tree with the tuned native tile.
     *
     * The ordinary two-row microkernel is the measured weight-sharing unit for
     * every prepared encoding. It computes one K partition from positive zero
     * into a small task-local plane; this wrapper immediately folds that plane
     * into the destination before proceeding. Consequently the kernel retains
     * contiguous packed-weight traversal and shared decode while the FP32 tree
     * remains byte-identical to CUDA and ROCm. Only one 512-byte partition is
     * live, rather than the former complete 16-partition plane.
     *
     * @param packed Prepared matrix carrying its typed physical encoding.
     * @param row0 First Q8_1 activation row.
     * @param row1 Second Q8_1 activation row.
     * @param output0 First FP32 destination row.
     * @param output1 Second FP32 destination row.
     * @param chunk Sixty-four-column output chunk.
     * @param K_blocks Number of source Q8_1 blocks.
     * @param k_tiles Ordered K-partition count.
     * @param k_blocks_per_tile Consecutive blocks in one partition.
     * @param decode_lut Broadcast nibble decoder for nibble encodings.
     */
    inline void gemmTwoRowsAVX512OrderedPartitions(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *row0,
        const Q8_1Block *row1,
        float *output0,
        float *output1,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile,
        const __m512i decode_lut)
    {
        if (packed.usesCompactMultiScale())
        {
            // Compact lookup/decode setup is shared by the entire exact tree,
            // not repeated sixteen times through a temporary partial buffer.
            return multi_scale::dispatchOrdered<16, 2>(
                packed, {row0, row1}, {output0, output1}, chunk,
                K_blocks, k_tiles, k_blocks_per_tile);
        }
        if (MoEProjectionNumericalContract::
                oneNativeQuantisedBlockPerOrderedPartition(
                    K_blocks *
                    MoEProjectionNumericalContract::
                        native_quantised_values_per_block))
        {
            if (packed.usesNibbleLUT())
            {
                gemm_2row_native_chunk(
                    packed,
                    row0,
                    row1,
                    output0,
                    output1,
                    chunk,
                    0,
                    K_blocks,
                    decode_lut,
                    /*accumulate=*/false);
            }
            else
            {
                gemm_2row_non_nibble_chunk(
                    packed,
                    row0,
                    row1,
                    output0,
                    output1,
                    chunk,
                    0,
                    K_blocks,
                    /*accumulate=*/false);
            }
            return;
        }

        alignas(64) float partial0[64];
        alignas(64) float partial1[64];
        for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
        {
            const int kb_start = orderedKTileBegin(k_tile, k_blocks_per_tile, K_blocks);
            const int kb_end = std::min(
                kb_start + k_blocks_per_tile, K_blocks);
            if (packed.usesNibbleLUT())
            {
                gemm_2row_native_chunk(
                    packed,
                    row0,
                    row1,
                    partial0,
                    partial1,
                    chunk,
                    kb_start,
                    kb_end,
                    decode_lut,
                    /*accumulate=*/false);
            }
            else
            {
                gemm_2row_non_nibble_chunk(
                    packed,
                    row0,
                    row1,
                    partial0,
                    partial1,
                    chunk,
                    kb_start,
                    kb_end,
                    /*accumulate=*/false);
            }
            foldOrderedAVX512Partition(
                output0, partial0, k_tile == 0);
            foldOrderedAVX512Partition(
                output1, partial1, k_tile == 0);
        }
    }

    /**
     * @brief Execute a one-row non-nibble device-ordered AVX-512 tree.
     *
     * Signed Q8 and native Q6 use their established serial microkernel for
     * each exact device partition. Immediate ordered folding eliminates the
     * large partial plane while preserving the one implementation of each
     * physical encoding's dot and scale program.
     *
     * @param packed Prepared signed Q8 or native-Q6 matrix.
     * @param row Q8_1 activation row.
     * @param output FP32 destination row.
     * @param chunk Sixty-four-column output chunk.
     * @param K_blocks Number of source Q8_1 blocks.
     * @param k_tiles Ordered K-partition count.
     * @param k_blocks_per_tile Consecutive blocks in one partition.
     */
    inline void gemvNonNibbleAVX512OrderedPartitions(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *row,
        float *output,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile,
        const uint8_t *next_chunk_data = nullptr)
    {
        if (packed.usesCompactMultiScale())
        {
            if (next_chunk_data != nullptr && K_blocks > 0 && K_blocks == packed.blocks_per_row &&
                k_tiles > 0 && k_blocks_per_tile > 0 &&
                static_cast<int64_t>(k_tiles) * k_blocks_per_tile >= K_blocks)
            {
                if (packed.codebook_id >= 9 && packed.codebook_id <= 17 &&
                    multi_scale::avx512_compact::dispatchCompactM1AVX512WithPrefetch<multi_scale::Reduction::OrderedPartitions>(
                        packed, row, output, chunk, 0, K_blocks, false, k_tiles, k_blocks_per_tile, next_chunk_data))
                    return;
#if defined(__AVX2__)
                if (packed.codebook_id == 7)
                {
                    multi_scale::x86::singleScaleRowsWithPrefetch<7, 16, 1, multi_scale::Reduction::OrderedPartitions>(
                        packed, {row}, {output}, chunk, 0, K_blocks, false, k_tiles, k_blocks_per_tile, next_chunk_data);
                    return;
                }
#endif
            }
            return multi_scale::dispatchOrdered<16, 1>(
                packed, {row}, {output}, chunk,
                K_blocks, k_tiles, k_blocks_per_tile, 64);
        }
        // Register-resident continuous-prefetch fast path for Q8_0 ordered partitions:
        // keeps all 4 ZMM partition accumulators in registers across k_tiles (zero stack
        // partial/output roundtrips) and streams cache-adaptive dual-level T1+T0 prefetches
        // continuously across k_tile and chunk boundaries. Bitwise 0-ULP identical.
        if (packed.usesSignedInt8SingleScale() && !packed.is_superblock && !packed.is_asymmetric)
        {
            const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t scale_off = static_cast<size_t>(packed.data_stride);
            const int bpr = packed.blocks_per_row;
            const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
            const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
            const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
            const __m512i sign_bit = _mm512_set1_epi8(-128);
            auto run_ordered = [&]<bool GPUAligned, bool UseT1>() noexcept {
                __m512 tot0 = _mm512_setzero_ps();
                __m512 tot1 = _mm512_setzero_ps();
                __m512 tot2 = _mm512_setzero_ps();
                __m512 tot3 = _mm512_setzero_ps();
                for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
                {
                    const int kb_start = orderedKTileBegin(k_tile, k_blocks_per_tile, K_blocks);
                    const int kb_end = std::min(kb_start + k_blocks_per_tile, K_blocks);
                    __m512 fp0 = _mm512_setzero_ps();
                    __m512 fp1 = _mm512_setzero_ps();
                    __m512 fp2 = _mm512_setzero_ps();
                    __m512 fp3 = _mm512_setzero_ps();
                    for (int kb = kb_start; kb < kb_end; ++kb)
                    {
                        const Q8_1Block &a_blk = row[kb];
                        const float a_scale = nativeQuantisedFP16ScaleToFP32(a_blk.d);
                        const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                        const char *const pf_t1 = avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                            unit, next_chunk_data, kb, K_blocks, bpr, pf_dist, block_stride);
                        const char *const pf_t0 = UseT1
                            ? avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                                  unit, next_chunk_data, kb, K_blocks, bpr, pf_l1, block_stride)
                            : nullptr;
                        __m512i ia0 = _mm512_setzero_si512();
                        __m512i ia1 = _mm512_setzero_si512();
                        __m512i ia2 = _mm512_setzero_si512();
                        __m512i ia3 = _mm512_setzero_si512();
                        for (int group = 0; group < 8; ++group)
                        {
                            const size_t goff = static_cast<size_t>(group) * 256u;
                            const uint8_t *const gp = unit + goff;
                            if constexpr (UseT1)
                            {
                                if (pf_t1 != nullptr)
                                {
                                    const char *const pfg = pf_t1 + goff;
                                    _mm_prefetch(pfg + 0, _MM_HINT_T1);
                                    _mm_prefetch(pfg + 64, _MM_HINT_T1);
                                    _mm_prefetch(pfg + 128, _MM_HINT_T1);
                                    _mm_prefetch(pfg + 192, _MM_HINT_T1);
                                }
                                if (pf_t0 != nullptr)
                                {
                                    const char *const pfg0 = pf_t0 + goff;
                                    _mm_prefetch(pfg0 + 0, _MM_HINT_T0);
                                    _mm_prefetch(pfg0 + 64, _MM_HINT_T0);
                                    _mm_prefetch(pfg0 + 128, _MM_HINT_T0);
                                    _mm_prefetch(pfg0 + 192, _MM_HINT_T0);
                                }
                            }
                            else if (pf_t1 != nullptr)
                            {
                                _mm_prefetch(pf_t1 + goff, _MM_HINT_T0);
                            }
                            const __m512i a_bcast = _mm512_set1_epi32(nativeActivationWord(a_blk, group * 4));
                            ia0 = _mm512_dpbusd_epi32(ia0, _mm512_xor_si512(_mm512_load_si512(gp + 0), sign_bit), a_bcast);
                            ia1 = _mm512_dpbusd_epi32(ia1, _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit), a_bcast);
                            ia2 = _mm512_dpbusd_epi32(ia2, _mm512_xor_si512(_mm512_load_si512(gp + 128), sign_bit), a_bcast);
                            ia3 = _mm512_dpbusd_epi32(ia3, _mm512_xor_si512(_mm512_load_si512(gp + 192), sign_bit), a_bcast);
                        }
                        if constexpr (UseT1)
                        {
                            if (pf_t1 != nullptr)
                            {
                                _mm_prefetch(pf_t1 + scale_off, _MM_HINT_T1);
                                _mm_prefetch(pf_t1 + scale_off + 64, _MM_HINT_T1);
                            }
                            if (pf_t0 != nullptr)
                            {
                                _mm_prefetch(pf_t0 + scale_off, _MM_HINT_T0);
                                _mm_prefetch(pf_t0 + scale_off + 64, _MM_HINT_T0);
                            }
                        }
                        else if (pf_t1 != nullptr)
                        {
                            _mm_prefetch(pf_t1 + scale_off, _MM_HINT_T0);
                        }
                        const __m512i bias = q8WeightBias512(a_blk);
                        const uint16_t *const b_scales = reinterpret_cast<const uint16_t *>(unit + scale_off);
                        fp0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0, _mm512_sub_epi32(ia0, bias), loadScales512(packed, b_scales), a_scale);
                        fp1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1, _mm512_sub_epi32(ia1, bias), loadScales512(packed, b_scales + 16), a_scale);
                        fp2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp2, _mm512_sub_epi32(ia2, bias), loadScales512(packed, b_scales + 32), a_scale);
                        fp3 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp3, _mm512_sub_epi32(ia3, bias), loadScales512(packed, b_scales + 48), a_scale);
                    }
                    if (k_tile == 0)
                    {
                        tot0 = fp0; tot1 = fp1; tot2 = fp2; tot3 = fp3;
                    }
                    else if constexpr (GPUAligned)
                    {
                        tot0 = addOrderedAVX512(tot0, fp0);
                        tot1 = addOrderedAVX512(tot1, fp1);
                        tot2 = addOrderedAVX512(tot2, fp2);
                        tot3 = addOrderedAVX512(tot3, fp3);
                    }
                    else
                    {
                        tot0 = _mm512_add_ps(tot0, fp0);
                        tot1 = _mm512_add_ps(tot1, fp1);
                        tot2 = _mm512_add_ps(tot2, fp2);
                        tot3 = _mm512_add_ps(tot3, fp3);
                    }
                }
                _mm512_storeu_ps(output, tot0);
                _mm512_storeu_ps(output + 16, tot1);
                _mm512_storeu_ps(output + 32, tot2);
                _mm512_storeu_ps(output + 48, tot3);
            };
            if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            {
                if (use_t1) run_ordered.template operator()<true, true>();
                else run_ordered.template operator()<true, false>();
            }
            else
            {
                if (use_t1) run_ordered.template operator()<false, true>();
                else run_ordered.template operator()<false, false>();
            }
            return;
        }
        alignas(64) float partial[64];
        for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
        {
            const int kb_start = orderedKTileBegin(k_tile, k_blocks_per_tile, K_blocks);
            const int kb_end = std::min(
                kb_start + k_blocks_per_tile, K_blocks);
            gemv_native_quantised_avx512_chunk_non_nibble(
                packed,
                row,
                partial,
                chunk,
                kb_start,
                kb_end,
                /*accumulate=*/false,
                64,
                -1,
                next_chunk_data,
                K_blocks);
            foldOrderedAVX512Partition(
                output, partial, k_tile == 0);
        }
    }

    /**
     * @brief Continuous-prefetch AVX-512 Q8_0 unfolded partition range (`split == 1..k_split-1`).
     *
     * Prefetches uninterrupted across partition edges `[p_start, p_end)` and writes each
     * partition `p` directly to `dst + (p - p_start) * 64` with 0-ULP bit identity.
     */
    inline void gemvQ8NativeAVX512PartitionRangeUnfolded(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *row,
        float *dst,
        int chunk,
        int blocks,
        int p_start,
        int p_end,
        int bpt,
        const uint8_t *next_chunk_data = nullptr)
    {
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const int bpr = packed.blocks_per_row;
        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
        const __m512i sign_bit = _mm512_set1_epi8(-128);
        const int kb_limit = std::min(p_end * bpt, blocks);
        auto run_unfolded = [&]<bool GPUAligned, bool UseT1>() noexcept {
            for (int p = p_start; p < p_end; ++p)
            {
                const int kb_start = p * bpt;
                const int kb_end = std::min(kb_start + bpt, blocks);
                float *out_p = dst + static_cast<size_t>(p - p_start) * 64u;
                if (kb_start >= kb_end)
                {
                    std::fill_n(out_p, 64, 0.0f);
                    continue;
                }
                __m512 fp0 = _mm512_setzero_ps();
                __m512 fp1 = _mm512_setzero_ps();
                __m512 fp2 = _mm512_setzero_ps();
                __m512 fp3 = _mm512_setzero_ps();
                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const Q8_1Block &a_blk = row[kb];
                    const float a_scale = nativeQuantisedFP16ScaleToFP32(a_blk.d);
                    const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                    const char *const pf_t1 = avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                        unit, next_chunk_data, kb, kb_limit, bpr, pf_dist, block_stride);
                    const char *const pf_t0 = UseT1
                        ? avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                              unit, next_chunk_data, kb, kb_limit, bpr, pf_l1, block_stride)
                        : nullptr;
                    __m512i ia0 = _mm512_setzero_si512();
                    __m512i ia1 = _mm512_setzero_si512();
                    __m512i ia2 = _mm512_setzero_si512();
                    __m512i ia3 = _mm512_setzero_si512();
                    for (int group = 0; group < 8; ++group)
                    {
                        const size_t goff = static_cast<size_t>(group) * 256u;
                        const uint8_t *const gp = unit + goff;
                        if constexpr (UseT1)
                        {
                            if (pf_t1 != nullptr)
                            {
                                const char *const pfg = pf_t1 + goff;
                                _mm_prefetch(pfg + 0, _MM_HINT_T1);
                                _mm_prefetch(pfg + 64, _MM_HINT_T1);
                                _mm_prefetch(pfg + 128, _MM_HINT_T1);
                                _mm_prefetch(pfg + 192, _MM_HINT_T1);
                            }
                            if (pf_t0 != nullptr)
                            {
                                const char *const pfg0 = pf_t0 + goff;
                                _mm_prefetch(pfg0 + 0, _MM_HINT_T0);
                                _mm_prefetch(pfg0 + 64, _MM_HINT_T0);
                                _mm_prefetch(pfg0 + 128, _MM_HINT_T0);
                                _mm_prefetch(pfg0 + 192, _MM_HINT_T0);
                            }
                        }
                        else if (pf_t1 != nullptr)
                        {
                            _mm_prefetch(pf_t1 + goff, _MM_HINT_T0);
                        }
                        const __m512i a_bcast = _mm512_set1_epi32(nativeActivationWord(a_blk, group * 4));
                        ia0 = _mm512_dpbusd_epi32(ia0, _mm512_xor_si512(_mm512_load_si512(gp + 0), sign_bit), a_bcast);
                        ia1 = _mm512_dpbusd_epi32(ia1, _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit), a_bcast);
                        ia2 = _mm512_dpbusd_epi32(ia2, _mm512_xor_si512(_mm512_load_si512(gp + 128), sign_bit), a_bcast);
                        ia3 = _mm512_dpbusd_epi32(ia3, _mm512_xor_si512(_mm512_load_si512(gp + 192), sign_bit), a_bcast);
                    }
                    if constexpr (UseT1)
                    {
                        if (pf_t1 != nullptr)
                        {
                            _mm_prefetch(pf_t1 + scale_off, _MM_HINT_T1);
                            _mm_prefetch(pf_t1 + scale_off + 64, _MM_HINT_T1);
                        }
                        if (pf_t0 != nullptr)
                        {
                            _mm_prefetch(pf_t0 + scale_off, _MM_HINT_T0);
                            _mm_prefetch(pf_t0 + scale_off + 64, _MM_HINT_T0);
                        }
                    }
                    else if (pf_t1 != nullptr)
                    {
                        _mm_prefetch(pf_t1 + scale_off, _MM_HINT_T0);
                    }
                    const __m512i bias = q8WeightBias512(a_blk);
                    const uint16_t *const b_scales = reinterpret_cast<const uint16_t *>(unit + scale_off);
                    fp0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0, _mm512_sub_epi32(ia0, bias), loadScales512(packed, b_scales), a_scale);
                    fp1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1, _mm512_sub_epi32(ia1, bias), loadScales512(packed, b_scales + 16), a_scale);
                    fp2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp2, _mm512_sub_epi32(ia2, bias), loadScales512(packed, b_scales + 32), a_scale);
                    fp3 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp3, _mm512_sub_epi32(ia3, bias), loadScales512(packed, b_scales + 48), a_scale);
                }
                _mm512_storeu_ps(out_p, fp0);
                _mm512_storeu_ps(out_p + 16, fp1);
                _mm512_storeu_ps(out_p + 32, fp2);
                _mm512_storeu_ps(out_p + 48, fp3);
            }
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            if (use_t1) run_unfolded.template operator()<true, true>();
            else run_unfolded.template operator()<true, false>();
        }
        else
        {
            if (use_t1) run_unfolded.template operator()<false, true>();
            else run_unfolded.template operator()<false, false>();
        }
    }

    /**
     * @brief Three-row AVX512 verifier microkernel for nibble-LUT formats.
     *
     * MTP commonly verifies `draft_count + 1` rows.  For draft depth two, that
     * means M=3 target rows.  The older safe path ran one 2-row verifier chunk
     * plus one serial GEMV tail, which preserved decode equivalence but loaded
     * and decoded the same packed B chunk twice.  This kernel shares each
     * decoded B vector across three independent row accumulators while keeping
     * the per-row K-block, compensation, scale, and min-correction order
     * identical to serial decode GEMV.
     */
    template<bool Bounded = false>
    inline void gemm_3row_native_2z_chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        const Q8_1Block *A_q8_row2,
        float *C_row0,
        float *C_row1,
        float *C_row2,
        int chunk,
        int kb_start,
        int kb_end,
        const __m512i decode_lut,
        bool accumulate,
        int columns = 64)
    {
        if constexpr (Bounded)
        {
            if (columns < 64)
            {
                alignas(64) float tmp0[64]{};
                alignas(64) float tmp1[64]{};
                alignas(64) float tmp2[64]{};
                if (accumulate)
                {
                    std::memcpy(tmp0, C_row0, static_cast<std::size_t>(columns) * sizeof(float));
                    std::memcpy(tmp1, C_row1, static_cast<std::size_t>(columns) * sizeof(float));
                    std::memcpy(tmp2, C_row2, static_cast<std::size_t>(columns) * sizeof(float));
                }
                gemm_3row_native_2z_chunk<false>(
                    packed, A_q8_row0, A_q8_row1, A_q8_row2, tmp0, tmp1, tmp2,
                    chunk, kb_start, kb_end, decode_lut, accumulate, 64);
                std::memcpy(C_row0, tmp0, static_cast<std::size_t>(columns) * sizeof(float));
                std::memcpy(C_row1, tmp1, static_cast<std::size_t>(columns) * sizeof(float));
                std::memcpy(C_row2, tmp2, static_cast<std::size_t>(columns) * sizeof(float));
                return;
            }
        }
        (void)columns;
        if (projectCodedNibbleAVX512(packed, std::array{A_q8_row0, A_q8_row1, A_q8_row2},
                                     std::array{C_row0, C_row1, C_row2}, chunk, kb_start, kb_end, decode_lut, accumulate))
            return;

        const NibbleDecodeKind decode_kind = nibbleDecodeKind(packed.codebook_id);
        const int weight_bias = nibbleWeightBias(packed.codebook_id);
        const __m512i mask_0F = _mm512_set1_epi8(0x0F);

        for (int zbase = 0; zbase < 4; zbase += 2)
        {
            if (zbase * 16 >= columns)
                break;
            __m512 fp0_0 = accumulate ? _mm512_loadu_ps(C_row0 + zbase * 16) : _mm512_setzero_ps();
            __m512 fp0_1 = accumulate ? _mm512_loadu_ps(C_row0 + (zbase + 1) * 16) : _mm512_setzero_ps();
            __m512 fp1_0 = accumulate ? _mm512_loadu_ps(C_row1 + zbase * 16) : _mm512_setzero_ps();
            __m512 fp1_1 = accumulate ? _mm512_loadu_ps(C_row1 + (zbase + 1) * 16) : _mm512_setzero_ps();
            __m512 fp2_0 = accumulate ? _mm512_loadu_ps(C_row2 + zbase * 16) : _mm512_setzero_ps();
            __m512 fp2_1 = accumulate ? _mm512_loadu_ps(C_row2 + (zbase + 1) * 16) : _mm512_setzero_ps();

            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const auto *unit = packed.admittedBlockUnit(chunk, kb);
                const Q8_1Block &a0 = A_q8_row0[kb];
                const Q8_1Block &a1 = A_q8_row1[kb];
                const Q8_1Block &a2 = A_q8_row2[kb];

                __m512i ia0_0 = _mm512_setzero_si512(), ia0_1 = _mm512_setzero_si512();
                __m512i ia1_0 = _mm512_setzero_si512(), ia1_1 = _mm512_setzero_si512();
                __m512i ia2_0 = _mm512_setzero_si512(), ia2_1 = _mm512_setzero_si512();

                if (decode_kind == NibbleDecodeKind::Q2_0)
                {
                    const Q8_1Block *const acts[3] = {&a0, &a1, &a2};
                    __m512i *acc0[3] = {&ia0_0, &ia1_0, &ia2_0};
                    __m512i *acc1[3] = {&ia0_1, &ia1_1, &ia2_1};
                    dotQ2_0SubchunkAVX512<3>(unit, zbase, acts, acc0);
                    dotQ2_0SubchunkAVX512<3>(unit, zbase + 1, acts, acc1);
                }
                else
                {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                    for (int group = 0; group < 4; ++group)
                    {
                        const __m512i raw0 =
                            _mm512_loadu_si512(unit + group * 256 + zbase * 64);
                        const __m512i raw1 =
                            _mm512_loadu_si512(unit + group * 256 + (zbase + 1) * 64);
                        const __m512i lo0 = decode_low_nibbles_avx512(
                            raw0, decode_lut, decode_kind, mask_0F);
                        const __m512i lo1 = decode_low_nibbles_avx512(
                            raw1, decode_lut, decode_kind, mask_0F);
                        const __m512i hi0 = decode_high_nibbles_avx512(
                            raw0, decode_lut, decode_kind, mask_0F);
                        const __m512i hi1 = decode_high_nibbles_avx512(
                            raw1, decode_lut, decode_kind, mask_0F);

#define NIBBLE_3ROW_ACCUM(ROW, ABLK)                                             \
                        {                                                            \
                            const __m512i a_lo = _mm512_set1_epi32(                  \
                                nativeActivationWord(ABLK, group * 4));           \
                            ia##ROW##_0 = _mm512_dpbusd_epi32(ia##ROW##_0, lo0, a_lo); \
                            ia##ROW##_1 = _mm512_dpbusd_epi32(ia##ROW##_1, lo1, a_lo); \
                            const __m512i a_hi = _mm512_set1_epi32(                  \
                                nativeActivationWord(ABLK, group * 4 + 16));      \
                            ia##ROW##_0 = _mm512_dpbusd_epi32(ia##ROW##_0, hi0, a_hi); \
                            ia##ROW##_1 = _mm512_dpbusd_epi32(ia##ROW##_1, hi1, a_hi); \
                        }
                        NIBBLE_3ROW_ACCUM(0, a0)
                        NIBBLE_3ROW_ACCUM(1, a1)
                        NIBBLE_3ROW_ACCUM(2, a2)
#undef NIBBLE_3ROW_ACCUM
                    }
                }

                ia0_0 = correctNibbleDot512(ia0_0, a0, weight_bias);
                ia0_1 = correctNibbleDot512(ia0_1, a0, weight_bias);
                ia1_0 = correctNibbleDot512(ia1_0, a1, weight_bias);
                ia1_1 = correctNibbleDot512(ia1_1, a1, weight_bias);
                ia2_0 = correctNibbleDot512(ia2_0, a2, weight_bias);
                ia2_1 = correctNibbleDot512(ia2_1, a2, weight_bias);
                const auto factors0 = loadNibbleFactors512(packed, chunk, kb, (zbase + 0) * 16);
                const auto factors1 = loadNibbleFactors512(packed, chunk, kb, (zbase + 1) * 16);
                const float a0_scale = nativeQuantisedFP16ScaleToFP32(a0.d);
                const float a1_scale = nativeQuantisedFP16ScaleToFP32(a1.d);
                const float a2_scale = nativeQuantisedFP16ScaleToFP32(a2.d);

                if (packed.is_asymmetric)
                {

#define CORRECTED_3ROW_NATIVE(ROW, ABLK, ASCALE)                               \
                    fp##ROW##_0 = accumulateCorrectedSingleScaleBlockAVX512(   \
                        fp##ROW##_0, ia##ROW##_0, factors0.primary, ABLK.sum_qs,        \
                        factors0.secondary, ASCALE, packed.numerical_policy);                \
                    fp##ROW##_1 = accumulateCorrectedSingleScaleBlockAVX512(   \
                        fp##ROW##_1, ia##ROW##_1, factors1.primary, ABLK.sum_qs,        \
                        factors1.secondary, ASCALE, packed.numerical_policy)
                    CORRECTED_3ROW_NATIVE(0, a0, a0_scale);
                    CORRECTED_3ROW_NATIVE(1, a1, a1_scale);
                    CORRECTED_3ROW_NATIVE(2, a2, a2_scale);
#undef CORRECTED_3ROW_NATIVE
                }
                else
                {
#define SYMMETRIC_3ROW_NATIVE(ROW, ASCALE)                                     \
                    fp##ROW##_0 = accumulateSingleScaleBlockAVX512(            \
                        fp##ROW##_0, ia##ROW##_0, factors0.primary, ASCALE,              \
                        packed.numerical_policy);                               \
                    fp##ROW##_1 = accumulateSingleScaleBlockAVX512(            \
                        fp##ROW##_1, ia##ROW##_1, factors1.primary, ASCALE,              \
                        packed.numerical_policy)
                    SYMMETRIC_3ROW_NATIVE(0, a0_scale);
                    SYMMETRIC_3ROW_NATIVE(1, a1_scale);
                    SYMMETRIC_3ROW_NATIVE(2, a2_scale);
#undef SYMMETRIC_3ROW_NATIVE
                }
            }

            _mm512_storeu_ps(C_row0 + zbase * 16, fp0_0);
            _mm512_storeu_ps(C_row0 + (zbase + 1) * 16, fp0_1);
            _mm512_storeu_ps(C_row1 + zbase * 16, fp1_0);
            _mm512_storeu_ps(C_row1 + (zbase + 1) * 16, fp1_1);
            _mm512_storeu_ps(C_row2 + zbase * 16, fp2_0);
            _mm512_storeu_ps(C_row2 + (zbase + 1) * 16, fp2_1);
        }
    }

    /**
     * @brief Dispatch a three-row non-nibble AVX-512 verifier chunk.
     *
     * This is the INT8-layout sibling of gemm_3row_native_2z_chunk().  It is
     * decode-equivalent to three serial M=1 NativeQuantised GEMVs and shares each
     * interleaved B vector across all three verifier rows.
     */
    inline void gemm_3row_non_nibble_2z_chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        const Q8_1Block *A_q8_row2,
        float *C_row0,
        float *C_row1,
        float *C_row2,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate,
        int next_chunk = -1)
    {
        if (packed.usesCompactMultiScale())
        {
            multi_scale::dispatch<16>(packed, std::array{A_q8_row0, A_q8_row1, A_q8_row2},
                                      std::array{C_row0, C_row1, C_row2}, chunk, kb_start, kb_end, accumulate);
            return;
        }
        if (packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale)
            return q5::dispatch<16>(packed, std::array{A_q8_row0, A_q8_row1, A_q8_row2},
                std::array{C_row0, C_row1, C_row2}, chunk, kb_start, kb_end, accumulate);
        if (packed.usesQ6KNativeDualScale())
        {
            gemmQ6KNativeThreeRowsAVX512Chunk(
                packed,
                A_q8_row0,
                A_q8_row1,
                A_q8_row2,
                C_row0,
                C_row1,
                C_row2,
                chunk,
                kb_start,
                kb_end,
                accumulate);
            return;
        }
        if (!packed.usesSignedInt8SingleScale())
            throw std::invalid_argument(
                "AVX-512 non-nibble three-row kernel received an unsupported packed encoding");

        const int total_chunks = (packed.N + 63) / 64;
        const int eff_next = (next_chunk >= 0) ? next_chunk : ((chunk + 1 < total_chunks) ? (chunk + 1) : -1);
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const uint8_t *const next_chunk_base = (eff_next >= 0)
            ? (packed.interleavedBase() + packed.blockOffset(eff_next, 0)) : nullptr;
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
        const int bpr = packed.blocks_per_row;
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        // Single-pass 4Z streaming (reads every Q8_0 block exactly once instead of 2 passes).
        // Peak ZMM live set: 12 FP32 + 12 INT32 + 3 A + 1 B + 1 sign_bit = 29 ZMMs <= 32.
        auto run_3row_q8 = [&]<bool GPUAligned, bool UseT1>() noexcept {
            __m512 fp0_0 = accumulate ? _mm512_loadu_ps(C_row0 + 0)  : _mm512_setzero_ps();
            __m512 fp0_1 = accumulate ? _mm512_loadu_ps(C_row0 + 16) : _mm512_setzero_ps();
            __m512 fp0_2 = accumulate ? _mm512_loadu_ps(C_row0 + 32) : _mm512_setzero_ps();
            __m512 fp0_3 = accumulate ? _mm512_loadu_ps(C_row0 + 48) : _mm512_setzero_ps();
            __m512 fp1_0 = accumulate ? _mm512_loadu_ps(C_row1 + 0)  : _mm512_setzero_ps();
            __m512 fp1_1 = accumulate ? _mm512_loadu_ps(C_row1 + 16) : _mm512_setzero_ps();
            __m512 fp1_2 = accumulate ? _mm512_loadu_ps(C_row1 + 32) : _mm512_setzero_ps();
            __m512 fp1_3 = accumulate ? _mm512_loadu_ps(C_row1 + 48) : _mm512_setzero_ps();
            __m512 fp2_0 = accumulate ? _mm512_loadu_ps(C_row2 + 0)  : _mm512_setzero_ps();
            __m512 fp2_1 = accumulate ? _mm512_loadu_ps(C_row2 + 16) : _mm512_setzero_ps();
            __m512 fp2_2 = accumulate ? _mm512_loadu_ps(C_row2 + 32) : _mm512_setzero_ps();
            __m512 fp2_3 = accumulate ? _mm512_loadu_ps(C_row2 + 48) : _mm512_setzero_ps();

            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const Q8_1Block &a0 = A_q8_row0[kb];
                const Q8_1Block &a1 = A_q8_row1[kb];
                const Q8_1Block &a2 = A_q8_row2[kb];
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const char *const pf_t1 = avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                    unit, next_chunk_base, kb, kb_end, bpr, pf_dist, block_stride);
                const char *const pf_t0 = UseT1
                    ? avx512_cache_plan::resolveFixedStreamPrefetchPtrAVX512(
                          unit, next_chunk_base, kb, kb_end, bpr, pf_l1, block_stride)
                    : nullptr;

                __m512i ia0_0 = _mm512_setzero_si512(), ia0_1 = _mm512_setzero_si512();
                __m512i ia0_2 = _mm512_setzero_si512(), ia0_3 = _mm512_setzero_si512();
                __m512i ia1_0 = _mm512_setzero_si512(), ia1_1 = _mm512_setzero_si512();
                __m512i ia1_2 = _mm512_setzero_si512(), ia1_3 = _mm512_setzero_si512();
                __m512i ia2_0 = _mm512_setzero_si512(), ia2_1 = _mm512_setzero_si512();
                __m512i ia2_2 = _mm512_setzero_si512(), ia2_3 = _mm512_setzero_si512();

#pragma GCC unroll 8
                for (int group = 0; group < 8; ++group)
                {
                    const size_t goff = static_cast<size_t>(group) * 256u;
                    const uint8_t *const gp = unit + goff;
                    if constexpr (UseT1)
                    {
                        if (pf_t1 != nullptr)
                        {
                            const char *const pfg = pf_t1 + goff;
                            _mm_prefetch(pfg + 0, _MM_HINT_T1);
                            _mm_prefetch(pfg + 64, _MM_HINT_T1);
                            _mm_prefetch(pfg + 128, _MM_HINT_T1);
                            _mm_prefetch(pfg + 192, _MM_HINT_T1);
                        }
                        if (pf_t0 != nullptr && (group & 1) == 0)
                        {
                            const char *const pfg0 = pf_t0 + goff;
                            _mm_prefetch(pfg0 + 0, _MM_HINT_T0);
                            _mm_prefetch(pfg0 + 128, _MM_HINT_T0);
                        }
                    }
                    else if (pf_t1 != nullptr)
                    {
                        _mm_prefetch(pf_t1 + goff, _MM_HINT_T0);
                    }
                    const __m512i a0_bc = _mm512_set1_epi32(nativeActivationWord(a0, group * 4));
                    const __m512i a1_bc = _mm512_set1_epi32(nativeActivationWord(a1, group * 4));
                    const __m512i a2_bc = _mm512_set1_epi32(nativeActivationWord(a2, group * 4));

#define INT8_3ROW_SUBCHUNK(Z, IA0, IA1, IA2)                                     \
    {                                                                            \
        const __m512i b = _mm512_xor_si512(                                      \
            _mm512_load_si512(gp + static_cast<size_t>(Z) * 64u),                \
            sign_bit);                                                           \
        IA0 = _mm512_dpbusd_epi32(IA0, b, a0_bc);                                \
        IA1 = _mm512_dpbusd_epi32(IA1, b, a1_bc);                                \
        IA2 = _mm512_dpbusd_epi32(IA2, b, a2_bc);                                \
    }
                    INT8_3ROW_SUBCHUNK(0, ia0_0, ia1_0, ia2_0)
                    INT8_3ROW_SUBCHUNK(1, ia0_1, ia1_1, ia2_1)
                    INT8_3ROW_SUBCHUNK(2, ia0_2, ia1_2, ia2_2)
                    INT8_3ROW_SUBCHUNK(3, ia0_3, ia1_3, ia2_3)
#undef INT8_3ROW_SUBCHUNK
                }
                if constexpr (UseT1)
                {
                    if (pf_t1 != nullptr)
                    {
                        _mm_prefetch(pf_t1 + scale_off, _MM_HINT_T1);
                        _mm_prefetch(pf_t1 + scale_off + 64, _MM_HINT_T1);
                    }
                    if (pf_t0 != nullptr)
                    {
                        _mm_prefetch(pf_t0 + scale_off, _MM_HINT_T0);
                        _mm_prefetch(pf_t0 + scale_off + 64, _MM_HINT_T0);
                    }
                }
                else if (pf_t1 != nullptr)
                {
                    _mm_prefetch(pf_t1 + scale_off, _MM_HINT_T0);
                }

                const uint16_t *const b_scales = reinterpret_cast<const uint16_t *>(unit + scale_off);
                const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                const float d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                const float d2 = nativeQuantisedFP16ScaleToFP32(a2.d);
                const __m512i u0 = q8WeightBias512(a0);
                const __m512i u1 = q8WeightBias512(a1);
                const __m512i u2 = q8WeightBias512(a2);

                // Stream 1 scale vector at a time across the 3 rows to avoid ZMM pressure in epilogue.
                {
                    const __m512 bs0 = loadScales512(packed, b_scales);
                    fp0_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_0, _mm512_sub_epi32(ia0_0, u0), bs0, d0);
                    fp1_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_0, _mm512_sub_epi32(ia1_0, u1), bs0, d1);
                    fp2_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp2_0, _mm512_sub_epi32(ia2_0, u2), bs0, d2);
                }
                {
                    const __m512 bs1 = loadScales512(packed, b_scales + 16);
                    fp0_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_1, _mm512_sub_epi32(ia0_1, u0), bs1, d0);
                    fp1_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_1, _mm512_sub_epi32(ia1_1, u1), bs1, d1);
                    fp2_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp2_1, _mm512_sub_epi32(ia2_1, u2), bs1, d2);
                }
                {
                    const __m512 bs2 = loadScales512(packed, b_scales + 32);
                    fp0_2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_2, _mm512_sub_epi32(ia0_2, u0), bs2, d0);
                    fp1_2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_2, _mm512_sub_epi32(ia1_2, u1), bs2, d1);
                    fp2_2 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp2_2, _mm512_sub_epi32(ia2_2, u2), bs2, d2);
                }
                {
                    const __m512 bs3 = loadScales512(packed, b_scales + 48);
                    fp0_3 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_3, _mm512_sub_epi32(ia0_3, u0), bs3, d0);
                    fp1_3 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_3, _mm512_sub_epi32(ia1_3, u1), bs3, d1);
                    fp2_3 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp2_3, _mm512_sub_epi32(ia2_3, u2), bs3, d2);
                }
            }

            _mm512_storeu_ps(C_row0 + 0,  fp0_0);
            _mm512_storeu_ps(C_row0 + 16, fp0_1);
            _mm512_storeu_ps(C_row0 + 32, fp0_2);
            _mm512_storeu_ps(C_row0 + 48, fp0_3);
            _mm512_storeu_ps(C_row1 + 0,  fp1_0);
            _mm512_storeu_ps(C_row1 + 16, fp1_1);
            _mm512_storeu_ps(C_row1 + 32, fp1_2);
            _mm512_storeu_ps(C_row1 + 48, fp1_3);
            _mm512_storeu_ps(C_row2 + 0,  fp2_0);
            _mm512_storeu_ps(C_row2 + 16, fp2_1);
            _mm512_storeu_ps(C_row2 + 32, fp2_2);
            _mm512_storeu_ps(C_row2 + 48, fp2_3);
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            if (use_t1)
                run_3row_q8.template operator()<true, true>();
            else
                run_3row_q8.template operator()<true, false>();
        }
        else if (use_t1)
        {
            run_3row_q8.template operator()<false, true>();
        }
        else
        {
            run_3row_q8.template operator()<false, false>();
        }
    }

    /**
     * @brief Four-row AVX512 verifier microkernel for nibble-LUT formats.
     *
     * Q4_0, Q4_1/Q4_K, IQ4_NL/IQ4_XS and their aliases decode packed nibbles
     * through the same semantic helper as the M=1 GEMV path: linear Q4
     * codebooks use byte arithmetic, while non-linear IQ4 codebooks use the
     * per-codebook LUT.  The verifier-specialized kernel keeps the exact M=1
     * accumulation order: each K block first builds the INT32 dot-product
     * accumulators, then applies compensation, scale and optional min
     * correction once.  It simply shares the decoded B vectors across four
     * independent verifier rows.
     *
     * The implementation processes one 16-column z-lane at a time.  Four rows
     * still reuse every decoded B vector, while the bounded tile leaves enough
     * registers for all INT32 and FP32 chains.  The former two-lane geometry
     * spilled one live FP32 accumulator on every K block in compute-bound M=4
     * verification.
     */
    template<bool Bounded = false>
    inline void gemm_4row_native_1z_chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        const Q8_1Block *A_q8_row2,
        const Q8_1Block *A_q8_row3,
        float *C_row0,
        float *C_row1,
        float *C_row2,
        float *C_row3,
        int chunk,
        int kb_start,
        int kb_end,
        const __m512i decode_lut,
        bool accumulate,
        int columns = 64)
    {
        if constexpr (Bounded)
        {
            if (columns < 64)
            {
                alignas(64) float tmp0[64]{};
                alignas(64) float tmp1[64]{};
                alignas(64) float tmp2[64]{};
                alignas(64) float tmp3[64]{};
                if (accumulate)
                {
                    std::memcpy(tmp0, C_row0, static_cast<std::size_t>(columns) * sizeof(float));
                    std::memcpy(tmp1, C_row1, static_cast<std::size_t>(columns) * sizeof(float));
                    std::memcpy(tmp2, C_row2, static_cast<std::size_t>(columns) * sizeof(float));
                    std::memcpy(tmp3, C_row3, static_cast<std::size_t>(columns) * sizeof(float));
                }
                gemm_4row_native_1z_chunk<false>(
                    packed, A_q8_row0, A_q8_row1, A_q8_row2, A_q8_row3, tmp0, tmp1, tmp2, tmp3,
                    chunk, kb_start, kb_end, decode_lut, accumulate, 64);
                std::memcpy(C_row0, tmp0, static_cast<std::size_t>(columns) * sizeof(float));
                std::memcpy(C_row1, tmp1, static_cast<std::size_t>(columns) * sizeof(float));
                std::memcpy(C_row2, tmp2, static_cast<std::size_t>(columns) * sizeof(float));
                std::memcpy(C_row3, tmp3, static_cast<std::size_t>(columns) * sizeof(float));
                return;
            }
        }
        (void)columns;
        if (projectCodedNibbleAVX512(packed, std::array{A_q8_row0, A_q8_row1, A_q8_row2, A_q8_row3},
                                     std::array{C_row0, C_row1, C_row2, C_row3}, chunk, kb_start, kb_end,
                                     decode_lut, accumulate))
            return;

        const NibbleDecodeKind decode_kind = nibbleDecodeKind(packed.codebook_id);
        const int weight_bias = nibbleWeightBias(packed.codebook_id);
        const __m512i mask_0F = _mm512_set1_epi8(0x0F);

        for (int z = 0; z < 4; ++z)
        {
            __m512 fp0 = accumulate ? _mm512_loadu_ps(C_row0 + z * 16) : _mm512_setzero_ps();
            __m512 fp1 = accumulate ? _mm512_loadu_ps(C_row1 + z * 16) : _mm512_setzero_ps();
            __m512 fp2 = accumulate ? _mm512_loadu_ps(C_row2 + z * 16) : _mm512_setzero_ps();
            __m512 fp3 = accumulate ? _mm512_loadu_ps(C_row3 + z * 16) : _mm512_setzero_ps();

            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const auto *unit = packed.admittedBlockUnit(chunk, kb);
                const Q8_1Block &a0 = A_q8_row0[kb];
                const Q8_1Block &a1 = A_q8_row1[kb];
                const Q8_1Block &a2 = A_q8_row2[kb];
                const Q8_1Block &a3 = A_q8_row3[kb];

                __m512i ia0 = _mm512_setzero_si512();
                __m512i ia1 = _mm512_setzero_si512();
                __m512i ia2 = _mm512_setzero_si512();
                __m512i ia3 = _mm512_setzero_si512();

                if (decode_kind == NibbleDecodeKind::Q2_0)
                {
                    const Q8_1Block *const acts[4] = {&a0, &a1, &a2, &a3};
                    __m512i *accs[4] = {&ia0, &ia1, &ia2, &ia3};
                    dotQ2_0SubchunkAVX512<4>(unit, z, acts, accs);
                }
                else
                {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                    for (int group = 0; group < 4; ++group)
                    {
                        const __m512i raw =
                            _mm512_loadu_si512(unit + group * 256 + z * 64);
                        const __m512i lo = decode_low_nibbles_avx512(
                            raw, decode_lut, decode_kind, mask_0F);
                        const __m512i hi = decode_high_nibbles_avx512(
                            raw, decode_lut, decode_kind, mask_0F);

#define NIBBLE_4ROW_ACCUM(ROW, ABLK)                                             \
                        {                                                            \
                            const __m512i a_lo = _mm512_set1_epi32(                  \
                                nativeActivationWord(ABLK, group * 4));           \
                            ia##ROW = _mm512_dpbusd_epi32(ia##ROW, lo, a_lo);          \
                            const __m512i a_hi = _mm512_set1_epi32(                  \
                                nativeActivationWord(ABLK, group * 4 + 16));      \
                            ia##ROW = _mm512_dpbusd_epi32(ia##ROW, hi, a_hi);          \
                        }
                        NIBBLE_4ROW_ACCUM(0, a0)
                        NIBBLE_4ROW_ACCUM(1, a1)
                        NIBBLE_4ROW_ACCUM(2, a2)
                        NIBBLE_4ROW_ACCUM(3, a3)
#undef NIBBLE_4ROW_ACCUM
                    }
                }

                ia0 = correctNibbleDot512(ia0, a0, weight_bias);
                ia1 = correctNibbleDot512(ia1, a1, weight_bias);
                ia2 = correctNibbleDot512(ia2, a2, weight_bias);
                ia3 = correctNibbleDot512(ia3, a3, weight_bias);
                const auto factors = loadNibbleFactors512(packed, chunk, kb, z * 16);

                const float a0_scale = nativeQuantisedFP16ScaleToFP32(a0.d);
                const float a1_scale = nativeQuantisedFP16ScaleToFP32(a1.d);
                const float a2_scale = nativeQuantisedFP16ScaleToFP32(a2.d);
                const float a3_scale = nativeQuantisedFP16ScaleToFP32(a3.d);
                if (packed.is_asymmetric)
                {

#define CORRECTED_4ROW_NATIVE(ROW, ABLK, ASCALE)                               \
                    fp##ROW = accumulateCorrectedSingleScaleBlockAVX512(       \
                        fp##ROW, ia##ROW, factors.primary, ABLK.sum_qs, factors.secondary, ASCALE,   \
                        packed.numerical_policy)
                    CORRECTED_4ROW_NATIVE(0, a0, a0_scale);
                    CORRECTED_4ROW_NATIVE(1, a1, a1_scale);
                    CORRECTED_4ROW_NATIVE(2, a2, a2_scale);
                    CORRECTED_4ROW_NATIVE(3, a3, a3_scale);
#undef CORRECTED_4ROW_NATIVE
                }
                else
                {
#define SYMMETRIC_4ROW_NATIVE(ROW, ASCALE)                                     \
                    fp##ROW = accumulateSingleScaleBlockAVX512(                \
                        fp##ROW, ia##ROW, factors.primary, ASCALE,                       \
                        packed.numerical_policy)
                    SYMMETRIC_4ROW_NATIVE(0, a0_scale);
                    SYMMETRIC_4ROW_NATIVE(1, a1_scale);
                    SYMMETRIC_4ROW_NATIVE(2, a2_scale);
                    SYMMETRIC_4ROW_NATIVE(3, a3_scale);
#undef SYMMETRIC_4ROW_NATIVE
                }
            }

            _mm512_storeu_ps(C_row0 + z * 16, fp0);
            _mm512_storeu_ps(C_row1 + z * 16, fp1);
            _mm512_storeu_ps(C_row2 + z * 16, fp2);
            _mm512_storeu_ps(C_row3 + z * 16, fp3);
        }
    }

    /**
     * @brief Dispatch a four-row non-nibble AVX-512 verifier chunk.
     *
     * This is the first real M=4 CPU verifier candidate.  It keeps the same
     * decode-equivalent order as four independent one-token GEMVs:
     * for each K block, compute the INT32 dot for a column group, apply the
     * same compensation/scales/mins, then accumulate into FP32.  The economy
     * comes from loading each interleaved B vector once and applying it to four
     * independent activation rows.
     *
     * The kernel works on two 16-column subchunks at a time.  That gives useful
     * B reuse without the register pressure of a full 4-row x 64-column kernel.
     */
    template<bool SumPairs=false, bool Bounded=false>
    inline void gemm_4row_non_nibble_2z_chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        const Q8_1Block *A_q8_row2,
        const Q8_1Block *A_q8_row3,
        float *C_row0,
        float *C_row1,
        float *C_row2,
        float *C_row3,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate,
        int columns = 64)
    {
        (void)columns;
        // A paired publication (row0 + row1 into C_row0, C_row1 untouched)
        // exists only in the Q5 single-scale and signed-Q8 programs. Compact
        // multi-scale and native Q6 tiles publish each row; they fail closed
        // before any write rather than silently writing the wrong rows.
        if constexpr (SumPairs)
            if (packed.usesCompactMultiScale() || packed.usesQ6KNativeDualScale())
                throw std::invalid_argument(
                    "Paired NativeQuantised publication requires a Q5 single-scale or signed-Q8 prepared encoding");
        if (packed.usesCompactMultiScale())
        {
            multi_scale::dispatch<16>(packed, std::array{A_q8_row0, A_q8_row1, A_q8_row2, A_q8_row3},
                                      std::array{C_row0, C_row1, C_row2, C_row3}, chunk, kb_start, kb_end, accumulate);
            return;
        }
        if (packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale)
            return q5::dispatch<16, SumPairs>(packed, std::array{A_q8_row0, A_q8_row1, A_q8_row2, A_q8_row3},
                std::array{C_row0, C_row1, C_row2, C_row3}, chunk, kb_start, kb_end, accumulate);
        if (packed.usesQ6KNativeDualScale())
        {
            gemmQ6KNativeFourRowsAVX512Chunk(
                packed,
                A_q8_row0,
                A_q8_row1,
                A_q8_row2,
                A_q8_row3,
                C_row0,
                C_row1,
                C_row2,
                C_row3,
                chunk,
                kb_start,
                kb_end,
                accumulate);
            return;
        }
        if (!packed.usesSignedInt8SingleScale())
            throw std::invalid_argument(
                "AVX-512 non-nibble four-row kernel received an unsupported packed encoding");



        // Zero-spill register-resident 4-row x 2-ZMM SignedInt8 kernel (<= 22 live ZMMs):
        // hoists numerical policy out of the inner K-block loop, precomputes base/stride,
        // applies sign-bit XOR once per loaded B vector, and prefetches 1 K-block ahead.
        const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t scale_off = static_cast<size_t>(packed.data_stride);
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        auto run_4row_q8 = [&]<bool GPUAligned>() noexcept {
            for (int zbase = 0; zbase < 4; zbase += 2)
            {
                const int col0 = zbase * 16;
                if (col0 >= columns)
                    break;
                __m512 fp0_0 = accumulate ? _mm512_loadu_ps(C_row0 + col0) : _mm512_setzero_ps();
                __m512 fp0_1 = accumulate ? _mm512_loadu_ps(C_row0 + col0 + 16) : _mm512_setzero_ps();
                __m512 fp1_0 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + col0) : _mm512_setzero_ps();
                __m512 fp1_1 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row1 + col0 + 16) : _mm512_setzero_ps();
                __m512 fp2_0 = accumulate ? _mm512_loadu_ps(C_row2 + col0) : _mm512_setzero_ps();
                __m512 fp2_1 = accumulate ? _mm512_loadu_ps(C_row2 + col0 + 16) : _mm512_setzero_ps();
                __m512 fp3_0 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row3 + col0) : _mm512_setzero_ps();
                __m512 fp3_1 = (accumulate && !SumPairs) ? _mm512_loadu_ps(C_row3 + col0 + 16) : _mm512_setzero_ps();
                const size_t z_byte_off = static_cast<size_t>(zbase) * 64u;

                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                    const uint8_t *const pf = (kb + 1 < kb_end) ? (unit + block_stride) : unit;
                    _mm_prefetch(reinterpret_cast<const char *>(pf + scale_off + static_cast<size_t>(col0) * 2u), _MM_HINT_T0);
                    const Q8_1Block &a0 = A_q8_row0[kb];
                    const Q8_1Block &a1 = A_q8_row1[kb];
                    const Q8_1Block &a2 = A_q8_row2[kb];
                    const Q8_1Block &a3 = A_q8_row3[kb];

                    __m512i ia0_0 = _mm512_setzero_si512(), ia0_1 = _mm512_setzero_si512();
                    __m512i ia1_0 = _mm512_setzero_si512(), ia1_1 = _mm512_setzero_si512();
                    __m512i ia2_0 = _mm512_setzero_si512(), ia2_1 = _mm512_setzero_si512();
                    __m512i ia3_0 = _mm512_setzero_si512(), ia3_1 = _mm512_setzero_si512();

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
                    for (int group = 0; group < 8; ++group)
                    {
                        const uint8_t *const gp = unit + static_cast<size_t>(group) * 256u + z_byte_off;
                        if ((group & 1) == 0)
                        {
                            _mm_prefetch(reinterpret_cast<const char *>(pf + static_cast<size_t>(group) * 256u + z_byte_off), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char *>(pf + static_cast<size_t>(group) * 256u + z_byte_off + 64u), _MM_HINT_T0);
                        }
                        const __m512i b0 = _mm512_xor_si512(_mm512_load_si512(gp), sign_bit);
                        const __m512i b1 = _mm512_xor_si512(_mm512_load_si512(gp + 64u), sign_bit);
                        const __m512i a0_bc = _mm512_set1_epi32(nativeActivationWord(a0, group * 4));
                        ia0_0 = _mm512_dpbusd_epi32(ia0_0, b0, a0_bc);
                        ia0_1 = _mm512_dpbusd_epi32(ia0_1, b1, a0_bc);
                        const __m512i a1_bc = _mm512_set1_epi32(nativeActivationWord(a1, group * 4));
                        ia1_0 = _mm512_dpbusd_epi32(ia1_0, b0, a1_bc);
                        ia1_1 = _mm512_dpbusd_epi32(ia1_1, b1, a1_bc);
                        const __m512i a2_bc = _mm512_set1_epi32(nativeActivationWord(a2, group * 4));
                        ia2_0 = _mm512_dpbusd_epi32(ia2_0, b0, a2_bc);
                        ia2_1 = _mm512_dpbusd_epi32(ia2_1, b1, a2_bc);
                        const __m512i a3_bc = _mm512_set1_epi32(nativeActivationWord(a3, group * 4));
                        ia3_0 = _mm512_dpbusd_epi32(ia3_0, b0, a3_bc);
                        ia3_1 = _mm512_dpbusd_epi32(ia3_1, b1, a3_bc);
                    }

                    const uint16_t *const scale_ptr = reinterpret_cast<const uint16_t *>(unit + scale_off) + col0;
                    const __m512 bscale0 = loadScales512(packed, scale_ptr);
                    const __m512 bscale1 = loadScales512(packed, scale_ptr + 16);

                    const __m512i u0 = q8WeightBias512(a0);
                    const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                    fp0_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_0, _mm512_sub_epi32(ia0_0, u0), bscale0, d0);
                    fp0_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp0_1, _mm512_sub_epi32(ia0_1, u0), bscale1, d0);

                    const __m512i u1 = q8WeightBias512(a1);
                    const float d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                    fp1_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_0, _mm512_sub_epi32(ia1_0, u1), bscale0, d1);
                    fp1_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp1_1, _mm512_sub_epi32(ia1_1, u1), bscale1, d1);

                    const __m512i u2 = q8WeightBias512(a2);
                    const float d2 = nativeQuantisedFP16ScaleToFP32(a2.d);
                    fp2_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp2_0, _mm512_sub_epi32(ia2_0, u2), bscale0, d2);
                    fp2_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp2_1, _mm512_sub_epi32(ia2_1, u2), bscale1, d2);

                    const __m512i u3 = q8WeightBias512(a3);
                    const float d3 = nativeQuantisedFP16ScaleToFP32(a3.d);
                    fp3_0 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp3_0, _mm512_sub_epi32(ia3_0, u3), bscale0, d3);
                    fp3_1 = accumulateSingleScaleBlockAVX512Static<GPUAligned>(fp3_1, _mm512_sub_epi32(ia3_1, u3), bscale1, d3);
                }

                if constexpr (SumPairs)
                {
                    _mm512_storeu_ps(C_row0 + col0, _mm512_add_ps(fp0_0, fp1_0));
                    _mm512_storeu_ps(C_row0 + col0 + 16, _mm512_add_ps(fp0_1, fp1_1));
                    _mm512_storeu_ps(C_row2 + col0, _mm512_add_ps(fp2_0, fp3_0));
                    _mm512_storeu_ps(C_row2 + col0 + 16, _mm512_add_ps(fp2_1, fp3_1));
                }
                else
                {
                    _mm512_storeu_ps(C_row0 + col0, fp0_0);
                    _mm512_storeu_ps(C_row0 + col0 + 16, fp0_1);
                    _mm512_storeu_ps(C_row1 + col0, fp1_0);
                    _mm512_storeu_ps(C_row1 + col0 + 16, fp1_1);
                    _mm512_storeu_ps(C_row2 + col0, fp2_0);
                    _mm512_storeu_ps(C_row2 + col0 + 16, fp2_1);
                    _mm512_storeu_ps(C_row3 + col0, fp3_0);
                    _mm512_storeu_ps(C_row3 + col0 + 16, fp3_1);
                }
            }
        };
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            run_4row_q8.template operator()<true>();
        else
            run_4row_q8.template operator()<false>();
    }

#endif // __AVX512F__ && __AVX512VNNI__ && __AVX512BW__

    // =========================================================================
    // Full GEMM dispatcher (M>1) — dual-strategy
    // =========================================================================
    //
    // Strategy 1 — Small-N (N-tasks <= threads/4):
    //   M×N 2D task grid. Tasks ordered (chunk, m-row) so consecutive
    //   M rows for the same chunk land on the same thread (B stays in L2).
    //   Each task calls the GEMV chunk kernel directly — no new SIMD code.
    //   Activates when N-only parallelism fills <25% of threads.
    //
    // Strategy 2 — Tiled GEMM (N-tasks > threads/4):
    //   Outer loop: parallel over N-block chunks
    //   Middle loop: K-tiles (each fits in L2, reused across all M rows)
    //   Inner loop: M rows (2 at a time via 2-row microkernel)
    //   B-tile reuse: each N-chunk × K-tile loaded once, scanned M times.
    // =========================================================================

    // =========================================================================
    // Shared activation quantization (for multiply_fused quantize-once)
    // =========================================================================






    // =========================================================================
    // Pre-quantized GEMM (M>1) — compute only, skips quantization
    // =========================================================================
    //
    // A_q8_all: Pre-quantized Q8_1 blocks, [M * K_blocks] contiguous layout.
    //           Row m starts at A_q8_all + m * K_blocks.
    // =========================================================================

    /**
     * @brief Publish two full-K or cache-tiled native rows into bounded output slices.
     */
    inline void publishNativeQuantisedTwoRows(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *first_input, const Q8_1Block *second_input,
        float *first_output, float *second_output, int chunk,
        int first, int end, bool accumulate, int columns, bool use_avx512,
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i decode_lut_512,
#endif
        __m256i decode_lut_256)
    {
        const auto dispatch_pair = [&]<bool Bounded>(float *out0, float *out1, int cols) {
            if (use_avx512)
            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (packed.usesNibbleLUT())
                    gemm_2row_native_chunk<Bounded>(packed, first_input, second_input,
                        out0, out1, chunk, first, end, decode_lut_512, accumulate, cols);
                else
                    gemm_2row_non_nibble_chunk<false, Bounded>(packed, first_input, second_input,
                        out0, out1, chunk, first, end, accumulate, cols);
#endif
            }
            else if (packed.usesNibbleLUT())
            {
                gemm_2row_native_chunk_avx2<Bounded>(packed, first_input, second_input,
                    out0, out1, chunk, first, end, decode_lut_256, accumulate, cols);
            }
            else
            {
                gemm_2row_non_nibble_chunk_avx2<false, Bounded>(packed, first_input, second_input,
                    out0, out1, chunk, first, end, accumulate, cols);
            }
        };
        if (columns == 64)
        {
            dispatch_pair.template operator()<false>(first_output, second_output, 64);
            return;
        }
        if (!packed.usesNibbleLUT())
        {
            alignas(64) float tmp0[64]{};
            alignas(64) float tmp1[64]{};
            if (accumulate)
            {
                std::memcpy(tmp0, first_output, static_cast<std::size_t>(columns) * sizeof(float));
                std::memcpy(tmp1, second_output, static_cast<std::size_t>(columns) * sizeof(float));
            }
            dispatch_pair.template operator()<false>(tmp0, tmp1, 64);
            std::memcpy(first_output, tmp0, static_cast<std::size_t>(columns) * sizeof(float));
            std::memcpy(second_output, tmp1, static_cast<std::size_t>(columns) * sizeof(float));
            return;
        }
        dispatch_pair.template operator()<true>(first_output, second_output, columns);
    }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    /**
     * @brief Publish three or four AVX-512 shared-weight rows into bounded output slices.
     */
    inline void publishNativeQuantisedAVX512WideRows(
        const CPUNativeQuantisedPackedWeights &packed, const Q8_1Block *const *input, float *const *output,
        int rows, int chunk, int first, int end, bool accumulate, int columns, __m512i decode_lut)
    {
        const auto dispatch_wide = [&]<bool Bounded>(float *const *dst, int cols) {
            if (rows == 4)
            {
                if (packed.usesNibbleLUT())
                    gemm_4row_native_1z_chunk<Bounded>(packed, input[0], input[1], input[2], input[3],
                        dst[0], dst[1], dst[2], dst[3], chunk, first, end, decode_lut, accumulate, cols);
                else
                    gemm_4row_non_nibble_2z_chunk<false, Bounded>(packed, input[0], input[1], input[2], input[3],
                        dst[0], dst[1], dst[2], dst[3], chunk, first, end, accumulate, cols);
            }
            else if (packed.usesNibbleLUT())
            {
                gemm_3row_native_2z_chunk<Bounded>(packed, input[0], input[1], input[2],
                    dst[0], dst[1], dst[2], chunk, first, end, decode_lut, accumulate, cols);
            }
            else
            {
                gemm_3row_non_nibble_2z_chunk(packed, input[0], input[1], input[2],
                    dst[0], dst[1], dst[2], chunk, first, end, accumulate);
            }
        };
        if (columns == 64)
        {
            dispatch_wide.template operator()<false>(output, 64);
            return;
        }
        const bool needs_stage = !packed.usesNibbleLUT();
        if (needs_stage)
        {
            alignas(64) float tmp[4][64]{};
            float *ptrs[4] = {tmp[0], tmp[1], tmp[2], tmp[3]};
            if (accumulate)
            {
                for (int r = 0; r < rows; ++r)
                    std::memcpy(tmp[r], output[r], static_cast<std::size_t>(columns) * sizeof(float));
            }
            dispatch_wide.template operator()<false>(ptrs, 64);
            for (int r = 0; r < rows; ++r)
                std::memcpy(output[r], tmp[r], static_cast<std::size_t>(columns) * sizeof(float));
            return;
        }
        dispatch_wide.template operator()<true>(output, columns);
    }
#endif

    inline void gemm_native_quantised_preq_decode_equivalent_rows(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_all,
        float *C,
        std::span<float> partial_storage,
        int M,
        int ldc,
        ISAPath isa_path,
        VerifierRowsPolicy verifier_policy_override,
        bool publish_verifier_route,
        int full_k_n_block_chunks_override = 0,
        const ProjectionRowWork *work = nullptr);

    /**
     * @brief Six-row (3 primary + 3 residual pair-sum) AVX-512 unsigned INT8 single-scale GEMM chunk.
     */
    void gemm_6row_unsigned_int8_2z_sum_pairs(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *p0, const Q8_1Block *r0,
        const Q8_1Block *p1, const Q8_1Block *r1,
        const Q8_1Block *p2, const Q8_1Block *r2,
        float *out0, float *out1, float *out2,
        int chunk, int kb_start, int kb_end) noexcept;

    /**
     * @brief Six-row single-term Q8_0 AVX-512 2-ZMM kernel (0-ULP bit-exact with 1/2/4-row Q8_0).
     *
     * Computes six independent output rows across `[kb_start, kb_end)` in two 32-column passes
     * (`zbase = 0, 2`, skipping `zbase = 2` when `columns <= 32`), raising VNNI-to-weight density
     * by 50% over 4-row while staying strictly within 32 ZMMs (0 spills).
     */
    void gemm_6row_unsigned_int8_2z_direct(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *r0, const Q8_1Block *r1, const Q8_1Block *r2,
        const Q8_1Block *r3, const Q8_1Block *r4, const Q8_1Block *r5,
        float *out0, float *out1, float *out2,
        float *out3, float *out4, float *out5,
        int chunk, int kb_start, int kb_end, int columns = 64) noexcept;

    /**
     * @brief Execute ordinary prefill with serial-row-exact K arithmetic.
     * @param packed Immutable backend-native prepared weights.
     * @param A_q8_all Already quantized, contiguous activation rows.
     * @param C Caller-owned output with at least M * ldc floats.
     * @param partial_storage Persistent scratch for the inherited serial K tree.
     * @param M Positive active row count, independent of bucket capacity.
     * @param ldc Output row stride, at least the logical column count.
     * @param isa_path Runtime ISA request; Auto respects the process ISA policy.
     * @param verifier_policy_override Diagnostic schedule for serial K-part work.
     * @param schedule_override Diagnostic full-K output-task schedule.
     * @param n_block_chunks_override Zero for automatic or exact positive N tile.
     * @param work Optional original-row admission inherited from explicit grouped decode.
     * @throws std::invalid_argument For unsupported forced schedules or geometry.
     *
     * Output ownership and row reuse are economy choices only. K partitions
     * remain those of independent decode; neither wider row tiles nor a new
     * worker count may change the order of any output's FP32 accumulation.
     */
    inline void gemm_native_quantised_preq(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_all,
        float *C,
        std::span<float> partial_storage,
        int M,
        int ldc,
        ISAPath isa_path = ISAPath::AUTO,
        VerifierRowsPolicy verifier_policy_override = VerifierRowsPolicy::Auto,
        PrefillSchedulePolicy schedule_override = PrefillSchedulePolicy::Auto,
        int n_block_chunks_override = 0,
        const ProjectionRowWork *work = nullptr)
    {
        requireNativeQuantisedISAPath(isa_path);
        requireAdmittedNativeQuantisedWeights(packed);
        const CPUProjectionRowGrid row_grid(M,work);
        if(!row_grid.beginWorkshare())return;
        const int N = packed.N;
        const int K_blocks = packed.blocks_per_row;
        const int N_chunks = (N + 63) / 64;
        const int policy_n = cpuNativeQuantisedSerialEquivalentPolicyN(N);

        // Runtime ISA selection
        const ISALevel active_isa = activeISALevel();
        bool use_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        use_avx512 = (isa_path == ISAPath::AUTO) ? (active_isa >= ISALevel::AVX512)
                                                 : (isa_path == ISAPath::AVX512);
#endif
        const bool use_avx2 =
            !use_avx512 &&
            ((isa_path == ISAPath::AUTO && active_isa >= ISALevel::AVX2) ||
             isa_path == ISAPath::AVX2);

        int num_threads = nativeQuantisedInvocationWorkerCount();
        NativeQuantisedTileConfig cfg = computeTileConfig(
            policy_n, packed.K, M, packed.preparedFootprint(), num_threads);
        int k_tile_blocks = cfg.k_tile_blocks > 0 ? cfg.k_tile_blocks : K_blocks;
        int num_k_tiles = (K_blocks + k_tile_blocks - 1) / k_tile_blocks;
        const NativeQuantisedTileConfig serial_cfg =
            serialTileConfigForPackedMatrix(
                packed, policy_n, packed.K, num_threads);
        const bool use_decode_equivalent_kpart =
            nativeQuantisedUsesKPartitions(serial_cfg.k_tiles);

        // A packed panel is an ordinary prefill route, not a verifier replay.
        // Keep explicit diagnostic policies and their physical tile overrides
        // on the original resolvers. Each worker needs at least one N strip.
        // The planner and the runtime borrow admit the panel slab for the
        // physical capacity M (its carry is addressed by original row), but
        // the route itself follows the authored rows: a short live prefix in a
        // large bucket would pack every panel for a few row pairs. Both routes
        // reproduce the serial M=1 K tree, so this choice never changes bytes.
        const auto panel_format = x86_panel::formatFor(packed.encoding, packed.codebook_id);
        const int panel_lanes = use_avx512 ? 16 : 8;
        const auto &tile_override = debugEnv().cpu_vnni;
        const bool use_packed_panel = isa_path == ISAPath::AUTO && (use_avx512 || use_avx2) &&
            x86_panel::supportsGeometry(panel_format, panel_lanes, M, N, num_threads) &&
            row_grid.liveRows() >= x86_panel::min_rows && n_block_chunks_override == 0 &&
            tile_override.n_block_chunks <= 0 && tile_override.k_tile_blocks <= 0 && tile_override.m_unroll <= 0 &&
            schedule_override == PrefillSchedulePolicy::Auto && verifier_policy_override == VerifierRowsPolicy::Auto;
        if (use_packed_panel)
        {
            const int partitions = std::max(1, serial_cfg.k_tiles);
            const int panel_strip = x86_panel::stripColumns(panel_lanes, N, num_threads);
            if ((!omp_in_parallel() || omp_get_thread_num() == 0) && PerfStatsCollector::isDomainEnabled("kernel"))
                PerfStatsCollector::addCounter("kernel", "cpu_native_quantised_prefill_gemm_launch", 1.0, "gemm", {},
                    {{"m", std::to_string(M)}, {"n", std::to_string(N)}, {"policy_n", std::to_string(policy_n)},
                     {"k", std::to_string(packed.K)}, {"codebook", std::to_string(packed.codebook_id)},
                     {"build_isa", compiledNativeQuantisedBuildISAName()}, {"isa", use_avx512 ? "AVX512" : "AVX2"},
                     {"route", "packed_panel"},
                     {"row_tile", std::to_string(x86_panel::panelRowTile(panel_format, panel_strip, N,
                         packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert, K_blocks, partitions))},
                     {"strip_columns", std::to_string(panel_strip)}, {"requested_policy", "Auto"},
                     {"effective_policy", "PackedPanel"}, {"n_block_chunks", "1"}, {"task_grid", "n_strip_all_rows"},
                     {"k_tile_blocks", std::to_string(std::min(x86_panel::depth, (K_blocks - 1) / partitions + 1))},
                     {"k_tiles", std::to_string(partitions)},
                     {"parallel_tasks", std::to_string(x86_panel::columnStrips(N, panel_strip))},
                     {"reduction_tasks", "0"}, {"threads", std::to_string(num_threads)}});
            return x86_panel::project(packed.readView(), panel_format, A_q8_all, C, M, ldc,
                partitions, num_threads, panel_lanes, row_grid, work, partial_storage);
        }

        int n_block_chunks = cfg.n_block_chunks;
        if (n_block_chunks_override < 0)
        {
            throw std::invalid_argument(
                "CPU NativeQuantised prefill N-block override must be non-negative");
        }
        if (n_block_chunks_override > 0)
        {
            n_block_chunks = n_block_chunks_override;
        }
        /*
         * Ordinary prefill intentionally remains on the total geometry
         * heuristic. Learned dispatch is installed only for serial M=1 and the
         * grouped-verifier surface; absence of a prefill corpus must never make
         * an otherwise valid M>1 projection fail closed. Explicit overrides are
         * retained solely for the offline candidate sweeper and regressions.
         */
        const PrefillSchedulePolicy schedule = resolvePrefillSchedule(
            schedule_override,
            {.rows = M,
             .columns = N,
             .row_stride = ldc,
             .n_block_chunks = n_block_chunks,
             .workers = num_threads,
             .encoding = packed.encoding,
             .row_kernels = use_avx512 ? PrefillRowKernelSet::WideRows
                                       : PrefillRowKernelSet::Pairwise});
        const bool use_row_chunk_grid =
            schedule == PrefillSchedulePolicy::RowChunkGrid;
        const bool use_two_row_pair_grid =
            schedule == PrefillSchedulePolicy::TwoRowPairGrid;
        const bool use_four_row_grid =
            schedule == PrefillSchedulePolicy::FourRowGrid;
        const int total_n_blocks =
            (N_chunks + n_block_chunks - 1) / n_block_chunks;
        VerifierRowsPolicy selected_kpart_policy =
            VerifierRowsPolicy::Pairwise;
        VerifierRowsScheduleResolution kpart_schedule{};
        if (use_decode_equivalent_kpart)
        {
            selected_kpart_policy =
                verifier_policy_override == VerifierRowsPolicy::Auto
                    ? selectSerialKPartPrefillRowsPolicy(use_avx512, M)
                    : verifier_policy_override;

            // Auto is a policy request, not an alias for Pairwise. Resolve the
            // dedicated serial-K-part policy once here, then pass that exact
            // typed schedule to the worker below without a second lookup.
            kpart_schedule = resolveVerifierRowsSchedule(
                verifier_policy_override,
                selected_kpart_policy,
                VerifierRowsScheduleGeometry{
                    .rows = M,
                    .physical_n = N,
                    .policy_n = policy_n,
                    .k_tiles = serial_cfg.k_tiles,
                    .ambient_n_block_chunks =
                        std::max(1, serial_cfg.n_block_chunks),
                    .use_avx512 = use_avx512,
                });
        }
        const bool effective_wide_kpart =
            use_decode_equivalent_kpart &&
            kpart_schedule.effective == VerifierRowsPolicy::WideRows;
        const int effective_k_tiles = use_decode_equivalent_kpart
                                          ? serial_cfg.k_tiles
                                          : num_k_tiles;
        const int effective_k_tile_blocks = use_decode_equivalent_kpart
                                                ? (K_blocks + serial_cfg.k_tiles - 1) /
                                                      serial_cfg.k_tiles
                                                : k_tile_blocks;
        const int64_t parallel_tasks = use_decode_equivalent_kpart
                                       ? kpart_schedule.producer_tasks
                                   : use_row_chunk_grid
                                       ? M * N_chunks
                                   : use_two_row_pair_grid
                                       ? ((M + 1) / 2) * total_n_blocks
                                   : use_four_row_grid
                                       ? ((M + 3) / 4) * total_n_blocks
                                       : total_n_blocks;

        /*
         * Ordinary prefill and the dedicated verifier-row kernel are distinct
         * policy surfaces. Publish the exact production M>1 route here so an
         * all-format trainer can prove that a requested N-task granularity and
         * full-K arithmetic schedule really reached the launcher. Without this
         * record, an override normalized by the small-N branch could be
         * mislabeled as an independently measured candidate.
         */
        if ((!omp_in_parallel() || omp_get_thread_num() == 0) &&
            PerfStatsCollector::isDomainEnabled("kernel"))
        {
            const char *effective_isa =
                use_avx512 ? "AVX512" : (use_avx2 ? "AVX2" : "Scalar");
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_prefill_gemm_launch",
                1.0,
                "gemm",
                {},
                PerfStatsCollector::Tags{
                    {"m", std::to_string(M)},
                    {"n", std::to_string(N)},
                    {"policy_n", std::to_string(policy_n)},
                    {"k", std::to_string(packed.K)},
                    {"codebook", std::to_string(packed.codebook_id)},
                    {"build_isa", compiledNativeQuantisedBuildISAName()},
                    {"isa", effective_isa},
                    {"route", use_decode_equivalent_kpart
                                  ? "decode_equivalent_kpart_rows"
                                  : (use_row_chunk_grid
                                         ? "row_chunk_grid"
                                     : use_two_row_pair_grid
                                         ? "two_row_pair_grid"
                                     : use_four_row_grid
                                         ? "four_row_grid"
                                         : "two_row_n_major")},
                    {"row_tile",
                     std::to_string(
                         use_decode_equivalent_kpart
                             ? kpart_schedule.physical_row_tile
                             : (use_row_chunk_grid ? 1 : use_four_row_grid ? 4 : 2))},
                    {"requested_policy",
                     verifierRowsPolicyName(verifier_policy_override)},
                    {"effective_policy",
                     effective_wide_kpart || (!use_decode_equivalent_kpart && use_four_row_grid)
                         ? "WideRows" : "Pairwise"},
                    {"n_block_chunks",
                     std::to_string(use_decode_equivalent_kpart
                                        ? kpart_schedule.n_block_chunks
                                    : use_row_chunk_grid
                                        ? 1
                                        : n_block_chunks)},
                    {"task_grid",
                     use_decode_equivalent_kpart
                         ? verifierRowsTaskGridName(kpart_schedule.task_grid)
                     : use_row_chunk_grid
                         ? "row_n_chunk"
                     : use_two_row_pair_grid || use_four_row_grid
                         ? "row_tile_n_block"
                         : "n_block_all_rows"},
                    {"k_tile_blocks", std::to_string(effective_k_tile_blocks)},
                    {"k_tiles", std::to_string(effective_k_tiles)},
                    {"parallel_tasks", std::to_string(parallel_tasks)},
                    {"reduction_tasks",
                     std::to_string(
                         use_decode_equivalent_kpart
                             ? kpart_schedule.reduction_tasks
                             : 0)},
                    {"threads", std::to_string(num_threads)}});
        }

        if (use_decode_equivalent_kpart)
        {
#if defined(__AVX2__)
            if (use_avx2 && !use_avx512 &&
                verifier_policy_override == VerifierRowsPolicy::Auto &&
                packed.usesSignedInt8SingleScale() && !packed.is_superblock && !packed.is_asymmetric &&
                M >= 8 && serial_cfg.k_tiles > 1 && N_chunks > 0 &&
                N_chunks * serial_cfg.k_tiles >= num_threads)
            {
                const int k_tiles = serial_cfg.k_tiles;
                const int bpt = (K_blocks + k_tiles - 1) / k_tiles;
                const size_t needed_partials =
                    static_cast<size_t>(N_chunks) * static_cast<size_t>(k_tiles) *
                    static_cast<size_t>(M) * 64u;
                if (partial_storage.size() >= needed_partials)
                {
                    // 32-row L1d-tiled Q8_0 K-partitioned AVX2 prefill (e.g. hc_down M=576 N=256 K=8192):
                    // each (chunk, kt) task streams one K-tile of weights once across all M rows using
                    // projectSignedQ8PrefillChunkTileToBaseAVX2 (320+ GMAC/s vs 168 GMAC/s pairwise),
                    // then reduces kt=0..k_tiles-1 in exact ascending order (0-ULP bit-identical!).
                    const int total_prod = N_chunks * k_tiles;
                    const bool ordered =
                        packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert;
                    auto run_kpart_q8 = [&]() {
#pragma omp for schedule(static)
                        for (int task = 0; task < total_prod; ++task)
                        {
                            const int chunk = task / k_tiles;
                            const int kt = task % k_tiles;
                            const int kb0 = kt * bpt;
                            const int kb1 = std::min(kb0 + bpt, K_blocks);
                            const int cols = std::min(64, N - chunk * 64);
                            float *pbase = partial_storage.data() +
                                static_cast<size_t>(task) * static_cast<size_t>(M) * 64u;
                            projectSignedQ8PrefillChunkTileToBaseAVX2(
                                packed, A_q8_all, pbase, chunk, kb0, kb1, 64u, cols, false, row_grid);
                        }
                        const int total_red = M * N_chunks;
#pragma omp for schedule(static)
                        for (int rtask = 0; rtask < total_red; ++rtask)
                        {
                            const int m = rtask / N_chunks;
                            if (!row_grid.active(m))
                                continue;
                            const int chunk = rtask % N_chunks;
                            const int cols = std::min(64, N - chunk * 64);
                            float *dst = C + static_cast<size_t>(m) * static_cast<size_t>(ldc) +
                                         static_cast<size_t>(chunk) * 64u;
                            for (int c = 0; c < cols; c += 8)
                            {
                                const int rem = cols - c;
                                auto load_p = [&](int kt) noexcept -> __m256 {
                                    const float *src = partial_storage.data() +
                                        (static_cast<size_t>(chunk * k_tiles + kt) * static_cast<size_t>(M) +
                                         static_cast<size_t>(m)) * 64u + c;
                                    return _mm256_loadu_ps(src);
                                };
                                __m256 acc = load_p(0);
                                for (int kt = 1; kt < k_tiles; ++kt)
                                    acc = ordered ? addOrderedAVX2(acc, load_p(kt)) : _mm256_add_ps(acc, load_p(kt));
                                if (rem >= 8)
                                    _mm256_storeu_ps(dst + c, acc);
                                else
                                {
                                    alignas(32) float tail[8];
                                    _mm256_store_ps(tail, acc);
                                    std::memcpy(dst + c, tail, static_cast<size_t>(rem) * sizeof(float));
                                }
                            }
                        }
                    };
                    OMP_WORKSHARE_REGION(run_kpart_q8);
                    return;
                }
            }
#endif
            gemm_native_quantised_preq_decode_equivalent_rows(
                packed,
                A_q8_all,
                C,
                partial_storage,
                M,
                ldc,
                isa_path,
                selected_kpart_policy,
                /*publish_verifier_route=*/false,
                0,work);
            return;
        }

        /*
         * The grouped verifier helper owns the economical full-K Cartesian
         * row-tile grid. Calling it with an explicit physical row policy
         * policy bypasses verifier-policy lookup while retaining the selected
         * physical row width. Every task writes a disjoint row tile and N
         * block, so scheduling cannot alter an output row's K accumulation.
         */
        if (use_two_row_pair_grid || use_four_row_grid)
        {
            gemm_native_quantised_preq_decode_equivalent_rows(
                packed,
                A_q8_all,
                C,
                partial_storage,
                M,
                ldc,
                isa_path,
                use_four_row_grid ? VerifierRowsPolicy::WideRows
                                  : VerifierRowsPolicy::Pairwise,
                /*publish_verifier_route=*/false,
                n_block_chunks,work);
            return;
        }

        // Initialize decode LUTs for selected ISA
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i decode_lut_512 = _mm512_setzero_si512();
        if (use_avx512 && packed.usesNibbleLUT())
            decode_lut_512 = build_decode_lut(packed.codebook_id);
#endif
        __m256i decode_lut_256 = _mm256_setzero_si256();
        if (!use_avx512 && packed.usesNibbleLUT())
            decode_lut_256 = build_decode_lut_avx2_for_codebook(packed.codebook_id);

        // Small-N dispatch: M×N 2D parallel grid
        // Also forced when ldc < 64: the 2-row tiled microkernel always stores
        // 64 floats per row via _mm512_storeu_ps, which overflows into adjacent
        // rows when the output stride is narrower than one VNNI chunk.
        if (use_row_chunk_grid)
        {
            auto do_compute = [&]()
            {
                int total_tasks = N_chunks * M;
#pragma omp for schedule(static)
                for (int task = 0; task < total_tasks; ++task)
                {
                    int chunk = task / M;
                    int m = task % M;
                    if(!row_grid.active(m))continue;
                    const Q8_1Block *aq = A_q8_all + static_cast<size_t>(m) * K_blocks;
                    float *c_out = C + m * ldc + chunk * 64;

                    int n_cols_actual = std::min(64, N - chunk * 64);
                    if (n_cols_actual < 64)
                    {
                        alignas(64) float tmp[64];
                        if (use_avx512)
                        {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                            if (packed.usesNibbleLUT())
                                gemv_native_quantised_avx512_chunk_native(packed, aq, tmp, chunk, 0, K_blocks, decode_lut_512);
                            else
                                gemv_native_quantised_avx512_chunk_non_nibble(packed, aq, tmp, chunk, 0, K_blocks);
#endif
                        }
                        else
                        {
                            if (packed.usesNibbleLUT())
                                gemv_avx2_chunk_native(packed, aq, tmp, chunk, 0, K_blocks, decode_lut_256);
                            else
                                gemv_avx2_chunk_non_nibble(packed, aq, tmp, chunk, 0, K_blocks);
                        }
                        std::memcpy(c_out, tmp, n_cols_actual * sizeof(float));
                    }
                    else
                    {
                        if (use_avx512)
                        {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                            if (packed.usesNibbleLUT())
                                gemv_native_quantised_avx512_chunk_native(packed, aq, c_out, chunk, 0, K_blocks, decode_lut_512);
                            else
                                gemv_native_quantised_avx512_chunk_non_nibble(packed, aq, c_out, chunk, 0, K_blocks);
#endif
                        }
                        else
                        {
                            if (packed.usesNibbleLUT())
                                gemv_avx2_chunk_native(packed, aq, c_out, chunk, 0, K_blocks, decode_lut_256);
                            else
                                gemv_avx2_chunk_non_nibble(packed, aq, c_out, chunk, 0, K_blocks);
                        }
                    }
                }
            };
            OMP_WORKSHARE_REGION(do_compute);
            return;
        }

        // N-major GEMM path: each N block owns all row tiles.
        const bool use_avx2_q8_4row_ktiled =
            !use_avx512 && use_avx2 && M >= 4 &&
            !packed.is_asymmetric &&
            packed.usesSignedInt8SingleScale();
        const bool use_avx2_plain_nibble_ktiled =
            !use_avx512 && use_avx2 && M >= 4 &&
            packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT;
        const bool use_avx2_q6k_ktiled =
            !use_avx512 && use_avx2 && M >= 4 &&
            packed.usesQ6KNativeDualScale();
        const bool use_avx2_q5_ktiled =
            !use_avx512 && use_avx2 && M >= 4 &&
            packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale;
        const bool use_avx2_compact_ktiled =
            !use_avx512 && use_avx2 && M >= 4 &&
            packed.usesCompactMultiScale() &&
            packed.codebook_id >= 9 && packed.codebook_id <= 17;
        auto do_compute = [&]()
        {
#pragma omp for schedule(static)
            for (int block_idx = 0; block_idx < total_n_blocks; ++block_idx)
            {
                int chunk_start = block_idx * n_block_chunks;
                int chunk_count = std::min(n_block_chunks, N_chunks - chunk_start);

                if (use_avx2_q8_4row_ktiled)
                {
                    for (int ci = 0; ci < chunk_count; ++ci)
                    {
                        const int chunk = chunk_start + ci;
                        const int n_cols_actual = std::min(64, N - chunk * 64);
                        projectSignedQ8PrefillChunkTileAVX2(
                            packed, A_q8_all, C, chunk, 0, K_blocks, ldc,
                            n_cols_actual, /*accumulate_initial=*/false, row_grid);
                    }
                    continue;
                }
                if (use_avx2_plain_nibble_ktiled)
                {
                    for (int ci = 0; ci < chunk_count; ++ci)
                    {
                        const int chunk = chunk_start + ci;
                        const int n_cols_actual = std::min(64, N - chunk * 64);
                        projectPlainNibblePrefillChunkTileToBaseAVX2(
                            packed, A_q8_all, C + static_cast<std::size_t>(chunk) * 64u, chunk,
                            0, K_blocks, static_cast<std::size_t>(ldc), n_cols_actual,
                            /*accumulate_initial=*/false, row_grid, decode_lut_256);
                    }
                    continue;
                }
                if (use_avx2_q6k_ktiled)
                {
                    for (int ci = 0; ci < chunk_count; ++ci)
                    {
                        const int chunk = chunk_start + ci;
                        const int n_cols_actual = std::min(64, N - chunk * 64);
                        projectQ6KPrefillChunkTileToBaseAVX2(
                            packed, A_q8_all, C + static_cast<std::size_t>(chunk) * 64u, chunk,
                            0, K_blocks, static_cast<std::size_t>(ldc), n_cols_actual,
                            /*accumulate_initial=*/false, row_grid);
                    }
                    continue;
                }
                if (use_avx2_q5_ktiled)
                {
                    for (int ci = 0; ci < chunk_count; ++ci)
                    {
                        const int chunk = chunk_start + ci;
                        const int n_cols_actual = std::min(64, N - chunk * 64);
                        projectQ5PrefillChunkTileToBaseAVX2(
                            packed, A_q8_all, C + static_cast<std::size_t>(chunk) * 64u, chunk,
                            0, K_blocks, static_cast<std::size_t>(ldc), n_cols_actual,
                            /*accumulate_initial=*/false, row_grid);
                    }
                    continue;
                }
                if (use_avx2_compact_ktiled)
                {
                    for (int ci = 0; ci < chunk_count; ++ci)
                    {
                        const int chunk = chunk_start + ci;
                        const int n_cols_actual = std::min(64, N - chunk * 64);
                        multi_scale::avx2_compact::projectCompactMultiScalePrefillChunkTileToBaseAVX2(
                            packed, A_q8_all, C + static_cast<std::size_t>(chunk) * 64u, chunk,
                            0, K_blocks, static_cast<std::size_t>(ldc), n_cols_actual,
                            /*accumulate_initial=*/false, row_grid);
                    }
                    continue;
                }

                for (int kt = 0; kt < num_k_tiles; ++kt)
                {
                    int kb_start = orderedKTileBegin(kt, k_tile_blocks, K_blocks);
                    int kb_end = std::min(kb_start + k_tile_blocks, K_blocks);
                    bool accum = (kt > 0);

                    for(int row_tile=0;row_tile<row_grid.tiles(2);++row_tile)
                    {
                        const auto span=row_grid.tileSpan(row_tile,2);
                        if(span.size()==0)continue;
                        const int m=span.first;
                        if(span.size()==2)
                        {
                            const Q8_1Block *aq0 = A_q8_all + static_cast<size_t>(m) * K_blocks;
                            const Q8_1Block *aq1 = A_q8_all + static_cast<size_t>(m + 1) * K_blocks;

                            for (int ci = 0; ci < chunk_count; ++ci)
                            {
                                int chunk = chunk_start + ci;
                                int n_start = chunk * 64;
                                float *c0 = C + m * ldc + n_start;
                                float *c1 = C + (m + 1) * ldc + n_start;

                                /*
                                 * The physical microkernel always publishes one
                                 * complete 64-column chunk. A logical tensor row,
                                 * however, is allowed to end partway through that
                                 * chunk. Publishing the last chunk directly would
                                 * overwrite the beginning of the following row and
                                 * would run past the allocation for the final row.
                                 *
                                 * Keep the weight-sharing two-row microkernel for
                                 * the tail, but point it at stack-owned full chunks
                                 * and copy only the logical columns back. For a
                                 * K-tiled call, seed the valid prefix with the
                                 * previously accumulated output; zero padding is
                                 * private scratch and never becomes tensor state.
                                 */
                                const int n_cols_actual =
                                    std::min(64, N - n_start);
                                const auto compute_two_rows =
                                    [&](float *output0, float *output1)
                                {
                                    if (use_avx512)
                                    {
    #if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                        if (packed.usesNibbleLUT())
                                            gemm_2row_native_chunk(
                                                packed, aq0, aq1, output0, output1,
                                                chunk, kb_start, kb_end,
                                                decode_lut_512, accum);
                                        else
                                            gemm_2row_non_nibble_chunk(
                                                packed, aq0, aq1, output0, output1,
                                                chunk, kb_start, kb_end, accum);
    #endif
                                    }
                                    else
                                    {
                                        if (packed.usesNibbleLUT())
                                            gemm_2row_native_chunk_avx2(
                                                packed, aq0, aq1, output0, output1,
                                                chunk, kb_start, kb_end,
                                                decode_lut_256, accum);
                                        else
                                            gemm_2row_non_nibble_chunk_avx2(
                                                packed, aq0, aq1, output0, output1,
                                                chunk, kb_start, kb_end,
                                                accum);
                                    }
                                };

                                if (n_cols_actual == 64)
                                {
                                    compute_two_rows(c0, c1);
                                }
                                else
                                {
                                    /*
                                     * Keep scratch construction out of the common
                                     * full-chunk path. This route is selected for
                                     * throughput, so complete chunks must not pay
                                     * for 128 unnecessary stores per K tile.
                                     */
                                    alignas(64) float tail0[64] = {};
                                    alignas(64) float tail1[64] = {};
                                    if (accum)
                                    {
                                        std::copy_n(c0, n_cols_actual, tail0);
                                        std::copy_n(c1, n_cols_actual, tail1);
                                    }
                                    compute_two_rows(tail0, tail1);
                                    std::copy_n(tail0, n_cols_actual, c0);
                                    std::copy_n(tail1, n_cols_actual, c1);
                                }
                            }

                        }
                        else
                        {
                            const Q8_1Block *aq = A_q8_all + static_cast<size_t>(m) * K_blocks;
                            for (int ci = 0; ci < chunk_count; ++ci)
                            {
                                int chunk = chunk_start + ci;
                                int n_start = chunk * 64;
                                float *c_row = C + m * ldc + n_start;

                                /*
                                 * An odd final M row uses the serial-shaped chunk
                                 * kernel, which also writes 64 columns. Give a
                                 * partial N tail the same bounded publication
                                 * contract as the paired-row path above.
                                 */
                                const int n_cols_actual =
                                    std::min(64, N - n_start);
                                const auto compute_one_row = [&](float *output)
                                {
                                    if (use_avx512)
                                    {
    #if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                        if (packed.usesNibbleLUT())
                                            gemv_native_quantised_avx512_chunk_native(
                                                packed, aq, output, chunk,
                                                kb_start, kb_end, decode_lut_512,
                                                accum);
                                        else
                                            gemv_native_quantised_avx512_chunk_non_nibble(
                                                packed, aq, output, chunk,
                                                kb_start, kb_end, accum);
    #endif
                                    }
                                    else
                                    {
                                        if (packed.usesNibbleLUT())
                                            gemv_avx2_chunk_native(
                                                packed, aq, output, chunk,
                                                kb_start, kb_end, decode_lut_256,
                                                accum);
                                        else
                                            gemv_avx2_chunk_non_nibble(
                                                packed, aq, output, chunk,
                                                kb_start, kb_end, accum);
                                    }
                                };

                                if (n_cols_actual == 64)
                                {
                                    compute_one_row(c_row);
                                }
                                else
                                {
                                    alignas(64) float tail[64] = {};
                                    if (accum)
                                        std::copy_n(c_row, n_cols_actual, tail);
                                    compute_one_row(tail);
                                    std::copy_n(tail, n_cols_actual, c_row);
                                }
                            }

                        }
                    }
                }
            }
        };

        OMP_WORKSHARE_REGION(do_compute);
    }

    /**
     * @brief Grouped runtime-M verifier GEMM with M=1 decode-equivalent row math.
     *
     * Grouped rows must preserve the production M1 reduction tree whenever
     * their results can feed speculative or recurrent state. Ordinary full-K
     * prefill uses its economical multi-row kernels directly; when serial M1
     * selects K partitioning, the ordinary dispatcher enters this same helper.
     * Work remains grouped across `(row, N-block[, K-tile])` tasks while every
     * row preserves the exact GEMV chunk and reduction order used by
     * gemv_native_quantised_preq().
     *
     * @param packed Immutable prepared matrix and numerical contract.
     * @param A_q8_all Prequantized rows, each containing blocks_per_row blocks.
     * @param C Caller-owned destination with M rows and ldc row stride.
     * @param partial_storage Admitted scratch for the serial arithmetic K tree.
     * @param M Positive grouped row count, at least two.
     * @param ldc Physical destination stride, at least packed.N floats.
     * @param isa_path Explicit diagnostic ISA or production runtime selection.
     * @param verifier_policy_override Explicit candidate or generated Auto policy.
     * @param publish_verifier_route Enable observational schedule/worker counters.
     * @param full_k_n_block_chunks_override Exact N-chunk granularity for an
     *        explicitly selected full-K pair-grid prefill candidate. Zero
     *        retains the serial-decode-derived verifier geometry. A nonzero
     *        value is invalid for K-partitioned decode-equivalent execution.
     * @param work Optional request-major authored intervals; physical M remains unchanged.
     */
    inline void gemm_native_quantised_preq_decode_equivalent_rows(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_all,
        float *C,
        std::span<float> partial_storage,
        int M,
        int ldc,
        ISAPath isa_path = ISAPath::AUTO,
        VerifierRowsPolicy verifier_policy_override = VerifierRowsPolicy::Auto,
        bool publish_verifier_route = true,
        int full_k_n_block_chunks_override,
        const ProjectionRowWork *work)
    {
        requireNativeQuantisedISAPath(isa_path);
        requireAdmittedNativeQuantisedWeights(packed);
        const CPUProjectionRowGrid row_grid(M,work);
        if(!row_grid.beginWorkshare())return;
        const int N = packed.N;
        const int K = packed.K;
        const int K_blocks = packed.blocks_per_row;
        const int N_chunks = (N + 63) / 64;
        const int policy_n = cpuNativeQuantisedSerialEquivalentPolicyN(N);

        const ISALevel active_isa = activeISALevel();
        bool use_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        use_avx512 = (isa_path == ISAPath::AUTO) ? (active_isa >= ISALevel::AVX512)
                                                 : (isa_path == ISAPath::AVX512);
#endif
        const bool use_avx2 =
            !use_avx512 &&
            ((isa_path == ISAPath::AUTO && active_isa >= ISALevel::AVX2) ||
             isa_path == ISAPath::AVX2);
        const ISALevel effective_isa =
            use_avx512
                ? ISALevel::AVX512
                : (use_avx2 ? ISALevel::AVX2 : ISALevel::Scalar);
        const int num_threads = nativeQuantisedInvocationWorkerCount();
        NativeQuantisedTileConfig cfg = serialTileConfigForPackedMatrix(
            packed, policy_n, K, num_threads);
        const VerifierRowsPolicy selected_policy =
            verifier_policy_override == VerifierRowsPolicy::Auto
                ? selectVerifierRowsPolicy(
                      packed,
                      M,
                      policy_n,
                      K,
                      effective_isa,
                      num_threads,
                      cfg.k_tiles)
                : verifier_policy_override;
        const VerifierRowsScheduleResolution schedule =
            resolveVerifierRowsSchedule(
                verifier_policy_override,
                selected_policy,
                VerifierRowsScheduleGeometry{
                    .rows = M,
                    .physical_n = N,
                    .policy_n = policy_n,
                    .k_tiles = cfg.k_tiles,
                    .ambient_n_block_chunks =
                        std::max(1, cfg.n_block_chunks),
                    .use_avx512 = use_avx512,
                    .full_k_n_block_chunks_override =
                        full_k_n_block_chunks_override,
                });
        const VerifierRowsPolicy verifier_policy = schedule.effective;

        /*
         * Route identity is part of the grouped verifier contract. Unsupported
         * ISA/M/K combinations and explicit N-grid aliases have already failed
         * above, so an explicit request must publish the exact implementation
         * it named. Auto dispatch may still publish a canonicalized N-grid when
         * a generic rule names a width wider than the physical N inventory.
         */
        if (publish_verifier_route &&
            PerfStatsCollector::isDomainEnabled("kernel"))
        {
            const char *requested_policy = verifierRowsPolicyName(
                verifier_policy_override);
            const char *effective_policy = verifierRowsPolicyName(
                verifier_policy);
            const char *effective_isa =
                use_avx512 ? "AVX512" : (use_avx2 ? "AVX2" : "Scalar");
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_verifier_rows_launch",
                1.0,
                "gemm",
                {},
                PerfStatsCollector::Tags{
                    {"m", std::to_string(M)},
                    {"n", std::to_string(N)},
                    {"policy_n", std::to_string(policy_n)},
                    {"k", std::to_string(K)},
                    {"codebook", std::to_string(packed.codebook_id)},
                    {"build_isa", compiledNativeQuantisedBuildISAName()},
                    {"requested_policy", requested_policy},
                    {"effective_policy", effective_policy},
                    {"isa", effective_isa},
                    {"k_tiles", std::to_string(cfg.k_tiles)},
                    {"ambient_n_block_chunks",
                     std::to_string(schedule.ambient_n_block_chunks)},
                    {"n_block_chunks",
                     std::to_string(schedule.n_block_chunks)},
                    {"physical_row_tile",
                     std::to_string(schedule.physical_row_tile)},
                    {"route",
                     verifierRowsExecutionRouteName(schedule.route)},
                    {"task_grid",
                     verifierRowsTaskGridName(schedule.task_grid)},
                    {"producer_tasks",
                     std::to_string(schedule.producer_tasks)},
                    {"reduction_tasks",
                     std::to_string(schedule.reduction_tasks)},
                    {"threads", std::to_string(num_threads)}});
        }

        if (full_k_n_block_chunks_override > 0 &&
            PerfStatsCollector::isDomainEnabled("kernel"))
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_pair_grid_execution",
                1.0,
                "gemm",
                {},
                PerfStatsCollector::Tags{
                    {"m", std::to_string(M)},
                    {"n", std::to_string(N)},
                    {"k", std::to_string(K)},
                    {"codebook", std::to_string(packed.codebook_id)},
                    {"row_tile", std::to_string(schedule.physical_row_tile)},
                    {"n_block_chunks",
                     std::to_string(schedule.n_block_chunks)},
                    {"parallel_tasks",
                     std::to_string(schedule.producer_tasks)},
                    {"threads", std::to_string(num_threads)}});
        }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i decode_lut_512 = _mm512_setzero_si512();
        if (use_avx512 && packed.usesNibbleLUT())
            decode_lut_512 = build_decode_lut(packed.codebook_id);
#endif
        __m256i decode_lut_256 = _mm256_setzero_si256();
        if (use_avx2 && packed.usesNibbleLUT())
            decode_lut_256 = build_decode_lut_avx2_for_codebook(packed.codebook_id);

        if (!use_avx512 && !use_avx2)
        {
            throw std::runtime_error(
                "CPU NativeQuantised grouped verifier execution requires an "
                "economical AVX2 or AVX512 grouped implementation");
        }

        if (schedule.route ==
                VerifierRowsExecutionRoute::GroupedFullKRowChunkGrid ||
            schedule.route ==
                VerifierRowsExecutionRoute::GroupedFullKTwoRowNMajor)
        {
            /*
             * These two schedules already have one audited implementation in
             * the ordinary prefill engine. Enter it with explicit policy and
             * width controls after the grouped route has been published. This
             * is direct grouped execution over the complete M-by-N tensor; it
             * never replays serial rows and never consults the prefill table.
             */
            gemm_native_quantised_preq(
                packed,
                A_q8_all,
                C,
                partial_storage,
                M,
                ldc,
                isa_path,
                VerifierRowsPolicy::Pairwise,
                schedule.route ==
                        VerifierRowsExecutionRoute::GroupedFullKRowChunkGrid
                    ? PrefillSchedulePolicy::RowChunkGrid
                    : PrefillSchedulePolicy::TwoRowNMajor,
                schedule.n_block_chunks,work);
            return;
        }

        if (schedule.usesKPartitions())
        {
            const int k_tiles = cfg.k_tiles;
            const int k_blocks_per_tile = (K_blocks + k_tiles - 1) / k_tiles;

            const size_t partial_sum_floats = cpuProjectionPartialFloats(M, N, k_tiles);
            /*
             * Tile kernels write every partial slot before reduction. Reuse
             * participant-owned aligned storage so tiny verifier rows do not
             * allocate, zero-fill or privately split their reduction bank.
             */
            if (partial_storage.size() < partial_sum_floats)
                throw std::runtime_error("CPU NativeQuantised GEMM requires admitted ordered-partial storage");
            float *partial_sums = partial_storage.data();

            auto do_kpar_partial_rows = [&]()
            {
                /*
                 * Preserve the exact serial decode K-parallel contract:
                 *
                 *   1. compute one independent partial for every
                 *      [row, N-chunk, K-tile]
                 *   2. reduce tile0 + tile1 + ... in increasing tile order
                 *
                 * A task shares the decoded B tile across two AVX2 rows or up
                 * to four AVX512 rows. The shared microkernels still write one
                 * independent partial per row, so increasing runtime M changes
                 * scheduling and weight reuse but never FP32 parenthesization.
                 */
                const bool use_q8_six_row =
                    !publish_verifier_route &&
                    use_avx512 &&
                    M >= 6 &&
                    packed.usesSignedInt8SingleScale() &&
                    !packed.is_asymmetric;
                const bool use_q8_four_row_avx2 =
                    !publish_verifier_route &&
                    !use_avx512 &&
                    use_avx2 &&
                    M >= 4 &&
                    !packed.is_asymmetric &&
                    packed.usesSignedInt8SingleScale();
                const bool use_avx2_kpart_ktiled =
                    !publish_verifier_route &&
                    !use_avx512 &&
                    use_avx2 &&
                    row_grid.liveRows() >= 8 &&
                    N_chunks * k_tiles >= std::max(1, omp_get_num_threads()) &&
                    (use_q8_four_row_avx2 ||
                     packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT ||
                     packed.usesQ6KNativeDualScale() ||
                     packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale ||
                     (packed.usesCompactMultiScale() && packed.codebook_id >= 9 && packed.codebook_id <= 17));
                if (use_avx2_kpart_ktiled)
                {
                    // K-tiled L1d-resident prefill per (chunk, kt) task: reads/decodes each weight
                    // block once across all live rows instead of re-reading per 2/4-row tile,
                    // then falls through to the exact ordered K-tile reduction below.
                    const int total_ck = N_chunks * k_tiles;
                    const std::size_t row_stride =
                        static_cast<std::size_t>(N_chunks) * static_cast<std::size_t>(k_tiles) * 64u;
#pragma omp for schedule(static)
                    for (int ck = 0; ck < total_ck; ++ck)
                    {
                        const int chunk = ck / k_tiles;
                        const int kt = ck % k_tiles;
                        const int kb_start = orderedKTileBegin(kt, k_blocks_per_tile, K_blocks);
                        const int kb_end = std::min(kb_start + k_blocks_per_tile, K_blocks);
                        float *chunk_base = partial_sums +
                            (static_cast<std::size_t>(chunk) * static_cast<std::size_t>(k_tiles) +
                             static_cast<std::size_t>(kt)) * 64u;
                        if (use_q8_four_row_avx2)
                            projectSignedQ8PrefillChunkTileToBaseAVX2(
                                packed, A_q8_all, chunk_base, chunk, kb_start, kb_end,
                                row_stride, 64, /*accumulate_initial=*/false, row_grid);
                        else if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT)
                            projectPlainNibblePrefillChunkTileToBaseAVX2(
                                packed, A_q8_all, chunk_base, chunk, kb_start, kb_end,
                                row_stride, 64, /*accumulate_initial=*/false, row_grid, decode_lut_256);
                        else if (packed.usesQ6KNativeDualScale())
                            projectQ6KPrefillChunkTileToBaseAVX2(
                                packed, A_q8_all, chunk_base, chunk, kb_start, kb_end,
                                row_stride, 64, /*accumulate_initial=*/false, row_grid);
                        else if (packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale)
                            projectQ5PrefillChunkTileToBaseAVX2(
                                packed, A_q8_all, chunk_base, chunk, kb_start, kb_end,
                                row_stride, 64, /*accumulate_initial=*/false, row_grid);
                        else
                            multi_scale::avx2_compact::projectCompactMultiScalePrefillChunkTileToBaseAVX2(
                                packed, A_q8_all, chunk_base, chunk, kb_start, kb_end,
                                row_stride, 64, /*accumulate_initial=*/false, row_grid);
                    }
                }
                else
                {
                const int row_tile_width = use_q8_six_row ? 6
                    : (use_q8_four_row_avx2 ? 4 : schedule.physical_row_tile);
                const int row_tile_count =
                    row_grid.tiles(row_tile_width);
                const int total_shared_tile_tasks =
                    row_tile_count * N_chunks * k_tiles;
#pragma omp for schedule(static)
                for (int task = 0; task < total_shared_tile_tasks; ++task)
                {
                    // Chunk-and-K-tile outer, row_tile inner so each worker keeps
                    // one (chunk, kt) weight slice L2-resident across all row tiles
                    // (eliminates L2 thrashing on narrow-N high-K projections like
                    // hc_down N=260 K=8192 while keeping exact partial slots).
                    const int row_tile = task % row_tile_count;
                    const int chunk_and_kt = task / row_tile_count;
                    const int kt = chunk_and_kt % k_tiles;
                    const int chunk = chunk_and_kt / k_tiles;
                    const auto span=row_grid.tileSpan(row_tile,row_tile_width);
                    if(span.size()==0)continue;
                    const int row0=span.first,tile_rows=span.size();
                    const int n_cols = std::min(64, N - chunk * 64);
                    const int kb_start = orderedKTileBegin(kt, k_blocks_per_tile, K_blocks);
                    const int kb_end =
                        std::min(kb_start + k_blocks_per_tile, K_blocks);
                    auto partial_for_row = [&](int row)
                    {
                        return partial_sums +
                               (((static_cast<size_t>(row) * N_chunks + chunk) *
                                 k_tiles) +
                                kt) *
                                   64;
                    };

                    const Q8_1Block *row0_q8 =
                        A_q8_all + static_cast<size_t>(row0) * K_blocks;
                    float *dst0 = partial_for_row(row0);

                    if (use_q8_four_row_avx2 && tile_rows == 4)
                    {
                        projectSignedQ8AVX2<4>(
                            packed,
                            std::array{row0_q8, row0_q8 + K_blocks, row0_q8 + 2 * K_blocks, row0_q8 + 3 * K_blocks},
                            std::array{dst0, partial_for_row(row0 + 1), partial_for_row(row0 + 2), partial_for_row(row0 + 3)},
                            chunk, kb_start, kb_end, /*accumulate=*/false);
                        continue;
                    }
                    if (use_q8_four_row_avx2 && tile_rows == 3)
                    {
                        projectSignedQ8AVX2<3>(
                            packed,
                            std::array{row0_q8, row0_q8 + K_blocks, row0_q8 + 2 * K_blocks},
                            std::array{dst0, partial_for_row(row0 + 1), partial_for_row(row0 + 2)},
                            chunk, kb_start, kb_end, /*accumulate=*/false);
                        continue;
                    }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    if (use_q8_six_row && tile_rows == 6)
                    {
                        gemm_6row_unsigned_int8_2z_direct(
                            packed,
                            row0_q8, row0_q8 + K_blocks, row0_q8 + 2 * K_blocks,
                            row0_q8 + 3 * K_blocks, row0_q8 + 4 * K_blocks, row0_q8 + 5 * K_blocks,
                            dst0, partial_for_row(row0 + 1), partial_for_row(row0 + 2),
                            partial_for_row(row0 + 3), partial_for_row(row0 + 4), partial_for_row(row0 + 5),
                            chunk, kb_start, kb_end, n_cols);
                        continue;
                    }
                    if (use_q8_six_row && tile_rows == 5)
                    {
                        gemm_4row_non_nibble_2z_chunk(
                            packed, row0_q8, row0_q8 + K_blocks, row0_q8 + 2 * K_blocks,
                            row0_q8 + 3 * K_blocks, dst0, partial_for_row(row0 + 1),
                            partial_for_row(row0 + 2), partial_for_row(row0 + 3),
                            chunk, kb_start, kb_end, /*accumulate=*/false, n_cols);
                        gemv_native_quantised_avx512_chunk_non_nibble(
                            packed, row0_q8 + 4 * K_blocks, partial_for_row(row0 + 4),
                            chunk, kb_start, kb_end);
                        continue;
                    }
#endif

                    if (tile_rows >= 2)
                    {
                        const Q8_1Block *row1_q8 = row0_q8 + K_blocks;
                        float *dst1 = partial_for_row(row0 + 1);

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        if (use_avx512 && tile_rows == 4)
                        {
                            const Q8_1Block *row2_q8 = row1_q8 + K_blocks;
                            const Q8_1Block *row3_q8 = row2_q8 + K_blocks;
                            float *dst2 = partial_for_row(row0 + 2);
                            float *dst3 = partial_for_row(row0 + 3);
                            if (packed.usesNibbleLUT())
                                gemm_4row_native_1z_chunk(
                                    packed, row0_q8, row1_q8, row2_q8,
                                    row3_q8, dst0, dst1, dst2, dst3, chunk,
                                    kb_start, kb_end, decode_lut_512,
                                    /*accumulate=*/false, n_cols);
                            else
                                gemm_4row_non_nibble_2z_chunk(
                                    packed, row0_q8, row1_q8, row2_q8,
                                    row3_q8, dst0, dst1, dst2, dst3, chunk,
                                    kb_start, kb_end, /*accumulate=*/false, n_cols);
                            continue;
                        }
                        if (use_avx512 && tile_rows == 3)
                        {
                            const Q8_1Block *row2_q8 = row1_q8 + K_blocks;
                            float *dst2 = partial_for_row(row0 + 2);
                            if (packed.usesNibbleLUT())
                                gemm_3row_native_2z_chunk(
                                    packed, row0_q8, row1_q8, row2_q8, dst0,
                                    dst1, dst2, chunk, kb_start, kb_end,
                                    decode_lut_512, /*accumulate=*/false);
                            else
                                gemm_3row_non_nibble_2z_chunk(
                                    packed, row0_q8, row1_q8, row2_q8, dst0,
                                    dst1, dst2, chunk, kb_start, kb_end,
                                    /*accumulate=*/false);
                            continue;
                        }
                        if (use_avx512)
                        {
                            if (packed.usesNibbleLUT())
                                gemm_2row_native_chunk(
                                    packed, row0_q8, row1_q8, dst0, dst1,
                                    chunk, kb_start, kb_end, decode_lut_512,
                                    /*accumulate=*/false);
                            else
                                gemm_2row_non_nibble_chunk(
                                    packed, row0_q8, row1_q8, dst0, dst1,
                                    chunk, kb_start, kb_end,
                                    /*accumulate=*/false);
                            continue;
                        }
#endif
                        if (packed.usesNibbleLUT())
                            gemm_2row_native_chunk_avx2(
                                packed, row0_q8, row1_q8, dst0, dst1,
                                chunk, kb_start, kb_end, decode_lut_256,
                                /*accumulate=*/false);
                        else
                            gemm_2row_non_nibble_chunk_avx2(
                                packed, row0_q8, row1_q8, dst0, dst1,
                                chunk, kb_start, kb_end,
                                /*accumulate=*/false);
                        continue;
                    }

                    if (use_avx512)
                    {
#if defined(__AVX512F__)
                        if (packed.usesNibbleLUT())
                            gemv_native_quantised_avx512_chunk_native(
                                packed, row0_q8, dst0, chunk, kb_start, kb_end,
                                decode_lut_512);
                        else
                            gemv_native_quantised_avx512_chunk_non_nibble(
                                packed, row0_q8, dst0, chunk, kb_start, kb_end);
#endif
                    }
                    else if (packed.usesNibbleLUT())
                    {
                        gemv_avx2_chunk_native(
                            packed, row0_q8, dst0, chunk, kb_start, kb_end,
                            decode_lut_256);
                    }
                    else
                    {
                        gemv_avx2_chunk_non_nibble(
                            packed, row0_q8, dst0, chunk, kb_start, kb_end);
                    }
                }
                }

#pragma omp for schedule(static)
                for (int task = 0; task < M * N_chunks; ++task)
                {
                    const int chunk = task % N_chunks;
                    const int row = task / N_chunks;
                    if(!row_grid.active(row))continue;
                    const int n_start = chunk * 64;
                    const int n_cols = std::min(64, N - n_start);
                    const float *base =
                        partial_sums +
                        (static_cast<size_t>(row) * N_chunks + chunk) *
                            k_tiles * 64;
                    float *dst = C + static_cast<size_t>(row) * ldc + n_start;
                    reduceNativeQuantisedKTilePartialsExact(
                        base, dst, n_cols, k_tiles, use_avx512, packed.numerical_policy);
                }
            };
            OMP_WORKSHARE_REGION(do_kpar_partial_rows);
            return;
        }

        const int n_block_chunks = schedule.n_block_chunks;
        const int total_blocks = schedule.n_blocks;

        if (schedule.route ==
            VerifierRowsExecutionRoute::GroupedFullKWideRows)
        {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            // 6-row x 2-ZMM Q8_0 fast path raises VNNI-to-weight density by 50% over 4-row
            // while keeping exact 0-ULP serial K accumulation (M >= 6 for both prefill and verifier).
            if (use_avx512 && M >= 6 &&
                packed.usesSignedInt8SingleScale() && !packed.is_asymmetric)
            {
                const int row_tile_count = row_grid.tiles(6);
                const int total_six_row_tasks = row_tile_count * total_blocks;
                auto do_six_rows = [&]()
                {
#pragma omp for schedule(static)
                    for (int task = 0; task < total_six_row_tasks; ++task)
                    {
                        const int block_idx = task / row_tile_count;
                        const int row_tile = task % row_tile_count;
                        const auto span = row_grid.tileSpan(row_tile, 6);
                        if (span.size() == 0) continue;
                        const int first_row = span.first, tile_rows = span.size();
                        const int chunk_start = block_idx * n_block_chunks;
                        const int chunk_count = std::min(n_block_chunks, N_chunks - chunk_start);

                        const Q8_1Block *row_q8[6] = {};
                        float *row_output[6] = {};
                        for (int row = 0; row < tile_rows; ++row)
                        {
                            row_q8[row] = A_q8_all + static_cast<size_t>(first_row + row) * K_blocks;
                            row_output[row] = C + static_cast<size_t>(first_row + row) * ldc;
                        }
                        for (int ci = 0; ci < chunk_count; ++ci)
                        {
                            const int chunk = chunk_start + ci;
                            const int n_start = chunk * 64;
                            const int n_cols = std::min(64, N - n_start);
                            float *compact_output[6] = {};
                            float *kernel_output[6] = {};
                            alignas(64) float tail_output[6][64];
                            for (int row = 0; row < tile_rows; ++row)
                            {
                                compact_output[row] = row_output[row] + n_start;
                                kernel_output[row] = (n_cols == 64) ? compact_output[row] : tail_output[row];
                            }
                            if (tile_rows == 6)
                            {
                                gemm_6row_unsigned_int8_2z_direct(
                                    packed, row_q8[0], row_q8[1], row_q8[2], row_q8[3], row_q8[4], row_q8[5],
                                    kernel_output[0], kernel_output[1], kernel_output[2],
                                    kernel_output[3], kernel_output[4], kernel_output[5],
                                    chunk, 0, K_blocks, n_cols);
                            }
                            else if (tile_rows == 5)
                            {
                                gemm_4row_non_nibble_2z_chunk(
                                    packed, row_q8[0], row_q8[1], row_q8[2], row_q8[3],
                                    kernel_output[0], kernel_output[1], kernel_output[2], kernel_output[3],
                                    chunk, 0, K_blocks, false, n_cols);
                                gemv_native_quantised_avx512_chunk_non_nibble(
                                    packed, row_q8[4], kernel_output[4], chunk, 0, K_blocks);
                            }
                            else if (tile_rows == 4)
                            {
                                gemm_4row_non_nibble_2z_chunk(
                                    packed, row_q8[0], row_q8[1], row_q8[2], row_q8[3],
                                    kernel_output[0], kernel_output[1], kernel_output[2], kernel_output[3],
                                    chunk, 0, K_blocks, false, n_cols);
                            }
                            else if (tile_rows == 3)
                            {
                                gemm_3row_non_nibble_2z_chunk(
                                    packed, row_q8[0], row_q8[1], row_q8[2],
                                    kernel_output[0], kernel_output[1], kernel_output[2],
                                    chunk, 0, K_blocks, false);
                            }
                            else if (tile_rows == 2)
                            {
                                gemm_2row_non_nibble_chunk(
                                    packed, row_q8[0], row_q8[1],
                                    kernel_output[0], kernel_output[1],
                                    chunk, 0, K_blocks, false);
                            }
                            else
                            {
                                gemv_native_quantised_avx512_chunk_non_nibble(
                                    packed, row_q8[0], kernel_output[0], chunk, 0, K_blocks);
                            }
                            if (n_cols < 64)
                            {
                                for (int row = 0; row < tile_rows; ++row)
                                    std::memcpy(compact_output[row], tail_output[row],
                                                static_cast<size_t>(n_cols) * sizeof(float));
                            }
                        }
                    }
                };
                OMP_WORKSHARE_REGION(do_six_rows);
                return;
            }
#endif
            /*
             * Compose arbitrary runtime M from bounded four-row physical tiles.
             * AVX512 has native three/four-row kernels. Every tail still owns
             * disjoint output rows and increasing-K arithmetic.
             */
            const int row_tile_count = row_grid.tiles(4);
            const int total_four_row_tasks = row_tile_count * total_blocks;
            auto do_four_rows = [&]()
            {
#pragma omp for schedule(static)
                for (int task = 0; task < total_four_row_tasks; ++task)
                {
                    const int block_idx = task / row_tile_count;
                    const int row_tile = task % row_tile_count;
                    const auto span=row_grid.tileSpan(row_tile,4);
                    if(span.size()==0)continue;
                    const int first_row=span.first,tile_rows=span.size();
                    const int chunk_start = block_idx * n_block_chunks;
                    const int chunk_count =
                        std::min(n_block_chunks, N_chunks - chunk_start);

                    const Q8_1Block *row_q8[4] = {};
                    float *row_output[4] = {};
                    for (int row = 0; row < tile_rows; ++row)
                    {
                        row_q8[row] =
                            A_q8_all +
                            static_cast<size_t>(first_row + row) * K_blocks;
                        row_output[row] =
                            C + static_cast<size_t>(first_row + row) * ldc;
                    }

                    for (int ci = 0; ci < chunk_count; ++ci)
                    {
                        const int chunk = chunk_start + ci;
                        const int n_start = chunk * 64;
                        const int n_cols = std::min(64, N - n_start);
                        float *compact_output[4] = {};
                        float *kernel_output[4] = {};
                        alignas(64) float tail_output[4][64];
                        for (int row = 0; row < tile_rows; ++row)
                        {
                            compact_output[row] = row_output[row] + n_start;
                            kernel_output[row] =
                                n_cols == 64 ? compact_output[row]
                                             : tail_output[row];
                        }

                        if (use_avx512)
                        {
                            /*
                             * Keep all AVX512-only symbols inside the compile
                             * guard so the AVX2-only trainer builds the same
                             * runtime launcher without dead declarations.
                             */
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                            if (tile_rows == 4)
                            {
                                if (packed.usesNibbleLUT())
                                    gemm_4row_native_1z_chunk(
                                        packed, row_q8[0], row_q8[1], row_q8[2],
                                        row_q8[3], kernel_output[0], kernel_output[1],
                                        kernel_output[2], kernel_output[3], chunk, 0,
                                        K_blocks, decode_lut_512,
                                        /*accumulate=*/false, n_cols);
                                else
                                    gemm_4row_non_nibble_2z_chunk(
                                        packed, row_q8[0], row_q8[1], row_q8[2],
                                        row_q8[3], kernel_output[0], kernel_output[1],
                                        kernel_output[2], kernel_output[3], chunk, 0,
                                        K_blocks, /*accumulate=*/false, n_cols);
                            }
                            else if (tile_rows == 3)
                            {
                                if (packed.usesNibbleLUT())
                                    gemm_3row_native_2z_chunk(
                                        packed, row_q8[0], row_q8[1], row_q8[2],
                                        kernel_output[0], kernel_output[1],
                                        kernel_output[2], chunk, 0, K_blocks,
                                        decode_lut_512, /*accumulate=*/false);
                                else
                                    gemm_3row_non_nibble_2z_chunk(
                                        packed, row_q8[0], row_q8[1], row_q8[2],
                                        kernel_output[0], kernel_output[1],
                                        kernel_output[2], chunk, 0, K_blocks,
                                        /*accumulate=*/false);
                            }
                            else if (tile_rows == 2)
                            {
                                if (packed.usesNibbleLUT())
                                    gemm_2row_native_chunk(
                                        packed, row_q8[0], row_q8[1],
                                        kernel_output[0], kernel_output[1], chunk,
                                        0, K_blocks, decode_lut_512,
                                        /*accumulate=*/false);
                                else
                                    gemm_2row_non_nibble_chunk(
                                        packed, row_q8[0], row_q8[1],
                                        kernel_output[0], kernel_output[1], chunk,
                                        0, K_blocks, /*accumulate=*/false);
                            }
                            else if (packed.usesNibbleLUT())
                            {
                                gemv_native_quantised_avx512_chunk_native(
                                    packed, row_q8[0], kernel_output[0], chunk, 0,
                                    K_blocks, decode_lut_512);
                            }
                            else
                            {
                                gemv_native_quantised_avx512_chunk_non_nibble(
                                    packed, row_q8[0], kernel_output[0], chunk, 0,
                                    K_blocks);
                            }
#endif
                        }
                        if (n_cols < 64)
                        {
                            for (int row = 0; row < tile_rows; ++row)
                            {
                                std::memcpy(
                                    compact_output[row],
                                    tail_output[row],
                                    static_cast<size_t>(n_cols) * sizeof(float));
                            }
                        }
                    }
                }
            };
            OMP_WORKSHARE_REGION(do_four_rows);
            return;
        }

        /*
         * Pair verifier rows for AVX2 and AVX512.
         *
         * Each pair task still visits K blocks in the exact serial decode
         * order for each row.  The only difference from row-by-row GEMV is
         * that the 2-row chunk microkernel loads and decodes the packed B
         * chunk once, then applies it to two independent row accumulators.
         * Tail chunks use temporary 64-float rows so the microkernel never
         * writes past a compact verifier output buffer.
         */
        const int row_pairs = row_grid.tiles(2);
        const int total_tasks = row_pairs * total_blocks;

        auto process_pair_task = [&](int task)
        {
            /*
             * Keep block as the outer scheduling dimension so odd-M cases
             * such as M=3 interleave pair work and tail-row work across the
             * OpenMP team.  A pair task is heavier than a one-row tail task;
             * grouping all pairs first leaves half the team waiting at the
             * barrier on realistic verifier shapes.
             */
            const int block_idx = task / row_pairs;
            const int pair = task % row_pairs;
            const auto span=row_grid.tileSpan(pair,2);
            if(span.size()==0)return;
            const int row0=span.first;
            const int row1 = row0 + 1;
            const int chunk_start = block_idx * n_block_chunks;
            const int chunk_count = std::min(n_block_chunks, N_chunks - chunk_start);

            if (row1 < span.end)
            {
                const Q8_1Block *row0_q8 =
                    A_q8_all + static_cast<size_t>(row0) * K_blocks;
                const Q8_1Block *row1_q8 =
                    A_q8_all + static_cast<size_t>(row1) * K_blocks;
                float *row0_out = C + static_cast<size_t>(row0) * ldc;
                float *row1_out = C + static_cast<size_t>(row1) * ldc;

                for (int ci = 0; ci < chunk_count; ++ci)
                {
                    const int chunk = chunk_start + ci;
                    const int n_start = chunk * 64;
                    const int n_cols = std::min(64, N - n_start);
                    float *c0 = row0_out + n_start;
                    float *c1 = row1_out + n_start;
                    float *dst0 = c0;
                    float *dst1 = c1;
                    alignas(64) float tmp0[64];
                    alignas(64) float tmp1[64];
                    if (n_cols < 64)
                    {
                        dst0 = tmp0;
                        dst1 = tmp1;
                    }

                    if (use_avx512)
                    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        if (packed.usesNibbleLUT())
                            gemm_2row_native_chunk(
                                packed, row0_q8, row1_q8, dst0, dst1,
                                chunk, 0, K_blocks, decode_lut_512,
                                /*accumulate=*/false);
                        else
                            gemm_2row_non_nibble_chunk(
                                packed, row0_q8, row1_q8, dst0, dst1,
                                chunk, 0, K_blocks,
                                /*accumulate=*/false);
#endif
                    }
                    else
                    {
                        if (packed.usesNibbleLUT())
                            gemm_2row_native_chunk_avx2(
                                packed, row0_q8, row1_q8, dst0, dst1,
                                chunk, 0, K_blocks, decode_lut_256,
                                /*accumulate=*/false);
                        else
                            gemm_2row_non_nibble_chunk_avx2(
                                packed, row0_q8, row1_q8, dst0, dst1,
                                chunk, 0, K_blocks,
                                /*accumulate=*/false);
                    }

                    if (n_cols < 64)
                    {
                        std::memcpy(c0, tmp0, static_cast<size_t>(n_cols) * sizeof(float));
                        std::memcpy(c1, tmp1, static_cast<size_t>(n_cols) * sizeof(float));
                    }
                }
                return;
            }

            const Q8_1Block *row_q8 =
                A_q8_all + static_cast<size_t>(row0) * K_blocks;
            float *row_out = C + static_cast<size_t>(row0) * ldc;
            if (use_avx512)
            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                gemv_native_quantised_avx512_block(
                    packed, row_q8, row_out,
                    chunk_start, chunk_count, K_blocks, N,
                    decode_lut_512);
#endif
            }
            else
            {
                gemv_avx2_block(
                    packed, row_q8, row_out,
                    chunk_start, chunk_count, K_blocks, N,
                    decode_lut_256);
            }
        };

        // The resolved row/N task grid is also the execution contract. A
        // second shape test must not turn an advertised multi-worker launch
        // into one-thread work (the former M=2 shortcut did exactly that).
        // Reuse an existing team or enter the admitted team once; each output
        // tile still owns the complete, unchanged serial K arithmetic.
        // Observe actual task ownership, not merely the requested team width.
        // Thread ids are bounded by the admitted CPU worker geometry; no token,
        // request, or pointer identity enters the diagnostic aggregation key.
        const bool observe_workers = publish_verifier_route &&
            PerfStatsCollector::isDomainEnabled("kernel");
        auto do_rows = [&]()
        {
            int completed_tasks = 0;
#pragma omp for schedule(static)
            for (int task = 0; task < total_tasks; ++task)
            {
                process_pair_task(task);
                ++completed_tasks;
            }
            if (observe_workers && completed_tasks > 0)
            {
                PerfStatsCollector::addCounter(
                    "kernel", "cpu_native_quantised_verifier_worker_tasks",
                    completed_tasks, "gemm", "cpu",
                    {{"m", std::to_string(M)},
                     {"n", std::to_string(N)},
                     {"k", std::to_string(K)},
                     {"codebook", std::to_string(packed.codebook_id)},
                     {"worker", std::to_string(omp_get_thread_num())},
                     {"workers", std::to_string(omp_get_num_threads())},
                     {"route", verifierRowsExecutionRouteName(schedule.route)}});
            }
        };
        OMP_WORKSHARE_REGION(do_rows);
    }



    /** @brief One projection's unchanged serial arithmetic and fused task geometry. */
    struct FusedVerifierRowsPlan
    {
        int rows = 0;
        int policy_n = 0;
        int n_chunks = 0;
        int n_block_chunks = 1;
        int total_blocks = 0;
        int k_tiles = 0;
        /** K extent of one arithmetic partition or full-K continuation panel. */
        int k_blocks_per_tile = 0;
        size_t partial_sums_offset = 0;
        size_t partial_sums_size = 0;
        DecodeSchedulePolicy requested_decode_schedule =
            DecodeSchedulePolicy::Auto;
        DecodeSchedulePolicy effective_decode_schedule =
            DecodeSchedulePolicy::Auto;
        VerifierRowsPolicy requested_verifier_schedule =
            VerifierRowsPolicy::Auto;
        VerifierRowsPolicy effective_verifier_schedule =
            VerifierRowsPolicy::Pairwise;
        VerifierRowsScheduleResolution verifier_resolution{};
        bool execution_exact_hit = false; ///< One full-key installed observation selected this row policy.
        /**
         * Ordinary-prefill member streamed as pooled x86 packed-panel chunk
         * tasks (x86_panel::projectPooledChunk): each 64-column chunk decodes
         * every weight strip once for all of the member's rows. Its row/tile
         * schedule fields above stay resolved but are not executed.
         */
        bool packed_panel = false;
    };


    /**
     * @brief Exact numeric projection evidence dimensions, with no descriptor ordinal.
     *
     * This value exists only while the original enabled instrumentation runs.
     * It owns no payload, collector record, epoch or retained cache. Sorting
     * descriptor indices by these dimensions permits one original tag map and
     * one collector update for each semantically identical group.
     */
    struct FusedProjectionEvidenceDimensions
    {
        int rows, n, policy_n, k, codebook;
        ProjectionRowsPurpose purpose;
        ISAPath isa;
        int k_tiles, k_tile_blocks, ambient_n_block_chunks, n_block_chunks;
        DecodeSchedulePolicy requested_decode, effective_decode;
        VerifierRowsPolicy requested_verifier, effective_verifier;
        int physical_row_tile;
        VerifierRowsExecutionRoute route;
        VerifierRowsTaskGrid task_grid;
        int64_t producer_tasks, reduction_tasks;
        bool layer_global_full_k;
        bool packed_panel; ///< Pooled x86 packed-panel chunk tasks replace the row tiles.
        int panel_row_tile; ///< x86_panel::panelRowTile() of a pooled member's complete strips; zero otherwise.

        /** @brief Compare every emitted semantic dimension using its native type.
         * @param other Another projection's complete immutable dimensions.
         * @return Lexicographic order; equality requires every field to match.
         */
        auto operator<=>(const FusedProjectionEvidenceDimensions &other) const = default;

        /** @brief Project the original recorder's dimensions from an admitted plan.
         * @param descriptor Actual live prepared projection; payload pointers are not read.
         * @param plan Original resolved serial arithmetic and task geometry.
         * @param isa Resolved native ISA shared by this invocation.
         * @param full_k Original bundle-wide scheduler identity.
         * @return All dimensions that determine the retained record key; a pooled
         *         panel member reports its chunk tasks and panel row tile.
         */
        static FusedProjectionEvidenceDimensions from(
            const FusedVerifierRowsDesc &descriptor, const FusedVerifierRowsPlan &plan,
            ISAPath isa, bool full_k)
        {
            const bool grouped_k_parallel = nativeQuantisedUsesKPartitions(plan.k_tiles);
            return {
                .rows = plan.rows, .n = descriptor.N, .policy_n = plan.policy_n,
                .k = descriptor.packed->K, .codebook = descriptor.packed->codebook_id,
                .purpose = descriptor.purpose, .isa = isa,
                .k_tiles = plan.k_tiles, .k_tile_blocks = plan.k_blocks_per_tile,
                .ambient_n_block_chunks = plan.rows == 1 ? plan.n_block_chunks
                    : plan.verifier_resolution.ambient_n_block_chunks,
                .n_block_chunks = plan.n_block_chunks,
                .requested_decode = plan.requested_decode_schedule,
                .effective_decode = plan.effective_decode_schedule,
                .requested_verifier = plan.requested_verifier_schedule,
                .effective_verifier = plan.effective_verifier_schedule,
                .physical_row_tile = plan.rows == 1 ? 1 : plan.verifier_resolution.physical_row_tile,
                .route = plan.rows == 1
                    ? (grouped_k_parallel ? VerifierRowsExecutionRoute::DecodeKParallelRow
                                          : VerifierRowsExecutionRoute::DecodeFullKRow)
                    : plan.verifier_resolution.route,
                .task_grid = plan.rows == 1 ? VerifierRowsTaskGrid::NBlockKTile
                                           : plan.verifier_resolution.task_grid,
                .producer_tasks = plan.rows == 1
                    ? static_cast<int64_t>(plan.total_blocks) * std::max(1, plan.k_tiles)
                    : plan.verifier_resolution.producer_tasks,
                .reduction_tasks = plan.rows == 1
                    ? (grouped_k_parallel ? plan.n_chunks : 0)
                    : plan.verifier_resolution.reduction_tasks,
                .layer_global_full_k = full_k,
                .packed_panel = plan.packed_panel,
                .panel_row_tile = plan.packed_panel
                    ? x86_panel::panelRowTile(x86_panel::formatFor(descriptor.packed->encoding, descriptor.packed->codebook_id),
                          x86_panel::pooledStrip(isa == ISAPath::AVX512 ? 16 : 8), descriptor.packed->N,
                          descriptor.packed->numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert,
                          descriptor.packed->blocks_per_row, std::max(1, plan.k_tiles))
                    : 0};
        }

        /** @brief Construct the public schema once per distinct numeric group.
         * @return Complete 21-tag map; no observation is dropped or filtered. A
         *         pooled panel member reports route prefill_x86_packed_panel_rows,
         *         task grid n_chunk_all_rows, one producer task per 64-column chunk
         *         and the row tile its complete strips execute (panelRowTile(): two,
         *         or one for wide multi-block GPU-aligned Q4_K/Q5_K/Q5_0 folds; an
         *         N-tail strip runs two, and N < 64 has only that strip, so two).
         *         Its verifier tile fields are not executed.
         */
        PerfStatsCollector::Tags tags() const
        {
            return {
                {"m", std::to_string(rows)}, {"n", std::to_string(n)},
                {"policy_n", std::to_string(policy_n)}, {"k", std::to_string(k)},
                {"codebook", std::to_string(codebook)},
                {"purpose", projectionRowsPurposeName(purpose)},
                {"isa", isa == ISAPath::AVX512 ? "AVX512" : (isa == ISAPath::AVX2 ? "AVX2" : "Scalar")},
                {"k_tiles", std::to_string(k_tiles)}, {"k_tile_blocks", std::to_string(k_tile_blocks)},
                {"ambient_n_block_chunks", std::to_string(ambient_n_block_chunks)},
                {"n_block_chunks", std::to_string(n_block_chunks)},
                {"requested_decode_policy", decodeSchedulePolicyName(requested_decode)},
                {"effective_decode_policy", decodeSchedulePolicyName(effective_decode)},
                {"requested_verifier_policy", verifierRowsPolicyName(requested_verifier)},
                {"effective_verifier_policy", verifierRowsPolicyName(effective_verifier)},
                {"physical_row_tile", std::to_string(packed_panel ? panel_row_tile : physical_row_tile)},
                {"route", packed_panel ? "prefill_x86_packed_panel_rows" : verifierRowsExecutionRouteName(route)},
                {"task_grid", packed_panel ? "n_chunk_all_rows" : verifierRowsTaskGridName(task_grid)},
                {"producer_tasks", std::to_string(packed_panel ? (n + 63) / 64 : producer_tasks)},
                {"reduction_tasks", packed_panel ? "0" : std::to_string(reduction_tasks)},
                {"bundle_scheduler", layer_global_full_k ? "layer_global_full_k" : "projection_ordered"}};
        }
    };

    /** @brief Physical ownership of ordered partials for one fused invocation. */
    enum class NativeQuantisedFusedPartialRoute
    {
        FullK, ///< No ordered partials: every output owner traverses all K.
        OutputTileLocal, ///< Each output owner keeps its fixed tree on its stack.
        SharedBank, ///< Independent K producers require one admitted shared bank.
        OutputTileWorkspace, ///< Larger trees use exclusive worker-owned slab tiles.
    };

    /**
     * @brief Allocation-free bundle plan shared by execution and scratch declaration.
     *
     * All geometry is invocation-local. No tensor payload, workspace pointer or
     * prepared engine is mutated, and no heap/TLS storage is retained.
     */
    struct NativeQuantisedFusedRowsPlan
    {
        /** Gate/up pairs for every admitted routed expert and the shared expert. */
        static constexpr int capacity = 2 * (moe_runtime_abi::kMaxExperts + 1);
        std::array<FusedVerifierRowsPlan, capacity> projections{}; ///< Ordered per-member plans.
        NativeQuantisedFusedPartialRoute partial_route = NativeQuantisedFusedPartialRoute::FullK;
        size_t partial_floats = 0; ///< Exact bank extent for the selected ownership route.
        size_t worker_partial_stride = 0; ///< Exclusive FP32 tile for one worker, when required.
        bool use_avx512 = false; ///< Resolved hardware ISA, not a lifecycle flag.
        bool use_avx2 = false; ///< Resolved hardware ISA, not a lifecycle flag.
        bool all_k_partitioned = false; ///< Every member owns an ordered reduction tree.
        CPUExecutionExactBundleClass execution_exact_class = CPUExecutionExactBundleClass::None;
        size_t panel_slot_floats = 0; ///< Uniform pooled-panel worker slot over every panel member; zero without panels.
        int panel_workers = 0; ///< Admitted pooled-panel slots (the planned team width); zero without panels.

        /**
         * @return Exact shared arena demand: the shared/worker partial bank, or
         * the pooled panel slots. Panels are planned only for bundles whose
         * route borrows no bank, so the two demands never coexist.
         */
        size_t sharedPartialFloats() const noexcept
        {
            const size_t bank = partial_route == NativeQuantisedFusedPartialRoute::SharedBank ||
                partial_route == NativeQuantisedFusedPartialRoute::OutputTileWorkspace ? partial_floats : 0;
            return std::max(bank, static_cast<size_t>(panel_workers) * panel_slot_floats);
        }
    };

    namespace detail
    {
        /** @brief Invocation-local scalar result of the one common fused planner fill. */
        struct NativeQuantisedFusedRowsPlanSummary
        {
            NativeQuantisedFusedPartialRoute partial_route = NativeQuantisedFusedPartialRoute::FullK;
            size_t partial_floats = 0;
            size_t worker_partial_stride = 0;
            bool use_avx512 = false;
            bool use_avx2 = false;
            bool all_k_partitioned = false;
            CPUExecutionExactBundleClass execution_exact_class = CPUExecutionExactBundleClass::None;
            size_t panel_slot_floats = 0; ///< Pooled-panel worker slot, as the public plan.
            int panel_workers = 0; ///< Pooled-panel slots, as the public plan.

            /** @return Same exact shared demand as the public value API (bank or pooled panel slots). */
            size_t sharedPartialFloats() const noexcept
            {
                const size_t bank = partial_route == NativeQuantisedFusedPartialRoute::SharedBank ||
                    partial_route == NativeQuantisedFusedPartialRoute::OutputTileWorkspace ? partial_floats : 0;
                return std::max(bank, static_cast<size_t>(panel_workers) * panel_slot_floats);
            }
        };

        /**
         * @brief One nonmoving borrow of live plans in original invocation stack backing.
         *
         * Standard non-allocating placement array-new starts exactly the live
         * contiguous objects, preserving every default including unused live
         * decoder/schedule fields. Inactive bytes stay raw backing. No view may
         * outlive its caller-owned backing, which remains fixed maximum capacity.
         */
        class NativeQuantisedFusedRowsLiveView final
        {
        public:
            /**
             * @brief Start the exact live object prefix without heap allocation.
             * @param backing Original aligned fixed-capacity invocation storage, which outlives this view.
             * @param count Positive original descriptor count, never capacity padding.
             * @throws std::invalid_argument Before construction for invalid count/alignment/extent.
             */
            NativeQuantisedFusedRowsLiveView(std::span<std::byte> backing, size_t count)
            {
                static_assert(std::is_trivially_destructible_v<FusedVerifierRowsPlan>);
                static_assert(std::is_nothrow_default_constructible_v<FusedVerifierRowsPlan>);
                if(count == 0 || count > NativeQuantisedFusedRowsPlan::capacity ||
                   backing.size() != sizeof(FusedVerifierRowsPlan) * NativeQuantisedFusedRowsPlan::capacity ||
                   !backing.data() || reinterpret_cast<std::uintptr_t>(backing.data()) % alignof(FusedVerifierRowsPlan))
                    throw std::invalid_argument("CPU live fused plan requires its exact aligned capacity and positive prefix");
                auto* live = ::new (static_cast<void*>(backing.data())) FusedVerifierRowsPlan[count];
                projections_ = {live,count};
            }
            /** @brief End the live object prefix before backing may be reused; destruction is trivial. */
            ~NativeQuantisedFusedRowsLiveView() { std::destroy_n(projections_.data(),projections_.size()); }
            NativeQuantisedFusedRowsLiveView(const NativeQuantisedFusedRowsLiveView&) = delete;
            NativeQuantisedFusedRowsLiveView& operator=(const NativeQuantisedFusedRowsLiveView&) = delete;
            NativeQuantisedFusedRowsLiveView(NativeQuantisedFusedRowsLiveView&&) = delete;
            NativeQuantisedFusedRowsLiveView& operator=(NativeQuantisedFusedRowsLiveView&&) = delete;
            /** @return Exact mutable prefix, borrowed only while the common planner fills it. */
            std::span<FusedVerifierRowsPlan> mutableProjections() noexcept { return projections_; }
            /** @return Complete read-only prefix for this invocation's execution. */
            std::span<const FusedVerifierRowsPlan> projections() const noexcept { return projections_; }
        private:
            std::span<FusedVerifierRowsPlan> projections_; ///< Non-owning view; trivial objects end with backing lifetime.
        };

        /** @brief Validate the common public/private planner entry before any plan construction.
         * @param descriptors Original prepared projection metadata.
         * @param rows Positive inherited row count.
         * @param workers Actual positive invocation worker count.
         * @throws std::invalid_argument For the original incomplete invocation geometry.
         */
        inline void requireNativeQuantisedFusedRowsPlanInput(std::span<const FusedVerifierRowsDesc> descriptors,
            int rows,int workers)
        {
            if(descriptors.empty() || descriptors.size() > NativeQuantisedFusedRowsPlan::capacity ||
               rows <= 0 || workers <= 0 || !descriptors.front().packed ||
               descriptors.front().packed->blocks_per_row <= 0)
                throw std::invalid_argument("CPU fused plan requires positive rows, workers and matrix descriptors");
        }
    }

    /**
     * @brief Project admitted output metadata without reading any tensor payload.
     * @param descriptor Actual output binding and its immutable prepared matrix.
     * @return The explicitly measured contiguous64-byte-aligned layout or Other.
     */
    inline CPUExecutionExactLayout cpuExecutionExactLayout(const FusedVerifierRowsDesc &descriptor) noexcept
    {
        return descriptor.packed && descriptor.output && !descriptor.output_rows && descriptor.N == descriptor.packed->N &&
                descriptor.ldc == descriptor.N && descriptor.N > 0 && descriptor.N % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(descriptor.output) % 64u == 0u
            ? CPUExecutionExactLayout::ContiguousFP32Aligned64 : CPUExecutionExactLayout::Other;
    }

    /**
     * @brief Build one full-width measured key from the original resolved geometry.
     * @param descriptor Actual prepared identity, purpose and admitted output binding.
     * @param plan Geometry before the row-policy choice; ambient N blocking is retained.
     * @param workers Real positive invocation worker count.
     * @param use_avx512 Actual selected ISA, independently of the compiled ISA.
     * @param bundle_class Policy-invariant filled local-tree class, or None.
     * @return Complete scalar ABI v1; no role labels, pointer hashes or live probes.
     */
    inline CPUExecutionExactKey cpuExecutionExactKey(const FusedVerifierRowsDesc &descriptor,
        const FusedVerifierRowsPlan &plan, int workers, bool use_avx512,
        CPUExecutionExactBundleClass bundle_class)
    {
        CPUExecutionExactOperation operation;
        switch (descriptor.purpose)
        {
        case ProjectionRowsPurpose::Decode: operation = CPUExecutionExactOperation::GPUAlignedExpertFusedDecode; break;
        case ProjectionRowsPurpose::MTPVerifier: operation = CPUExecutionExactOperation::GPUAlignedExpertFusedMTPVerifier; break;
        case ProjectionRowsPurpose::Prefill: operation = CPUExecutionExactOperation::GPUAlignedExpertFusedPrefill; break;
        default: throw std::invalid_argument("CPU execution-exact key has an unknown purpose");
        }
#if LLAMINAR_COMPILED_WITH_AVX512
        constexpr auto build_isa = CPUExecutionExactISA::AVX512;
#else
        constexpr auto build_isa = CPUExecutionExactISA::AVX2;
#endif
        const auto &packed = *descriptor.packed;
        return {.operation = operation, .numerical_policy = packed.numerical_policy,
            .source_codebook = packed.codebook_id, .source_superblock = packed.is_superblock ? 1u : 0u,
            .prepared_encoding = static_cast<std::uint32_t>(packed.encoding), .asymmetric = packed.is_asymmetric ? 1u : 0u,
            .build_isa = build_isa, .runtime_isa = use_avx512 ? CPUExecutionExactISA::AVX512 : CPUExecutionExactISA::AVX2,
            .workers = static_cast<std::uint32_t>(workers), .rows = static_cast<std::uint32_t>(plan.rows),
            .physical_n = static_cast<std::uint32_t>(packed.N), .policy_n = static_cast<std::uint32_t>(plan.policy_n),
            .k = static_cast<std::uint32_t>(packed.K), .k_tiles = static_cast<std::uint32_t>(plan.k_tiles),
            .ambient_n_block_chunks = static_cast<std::uint32_t>(
                plan.verifier_resolution.ambient_n_block_chunks > 0
                    ? plan.verifier_resolution.ambient_n_block_chunks : plan.n_block_chunks),
            .layout = cpuExecutionExactLayout(descriptor),
            .team_entry = omp_get_level() > 0 ? CPUExecutionExactTeamEntry::ExistingRegion : CPUExecutionExactTeamEntry::Standalone,
            .bundle_class = bundle_class};
    }

    namespace detail
    {
    /**
     * @brief Fill an exactly sized initialized prefix through the one original planner.
     * @param plans Original live plan objects, each already default-initialized by its owner.
     * @param descriptors Each member's real prepared format, shape and schedule.
     *        Payloads are never read. Exact evidence additionally checks immutable
     *        output addresses/strides; null metadata-only bindings retain the
     *        complete existing policy and unchanged physical-bank admission.
     * @param M Default positive row count when a descriptor inherits its rows.
     * @param num_threads Actual workers that will execute this invocation.
     * @param isa_path Runtime ISA policy; shared with execution and diagnostics.
     * @param job_ownership Requested bundle ownership; explicit ownership keeps every member on its tiles.
     * @tparam ExactPolicyLookup Immutable generated lookup; tests may instantiate
     *         the same planner with a frozen observation, never mutate live policy.
     * @return Small scalar summary; projection geometry remains in the borrowed prefix.
     * @throws std::invalid_argument for incomplete or inconsistent geometry.
     * @throws std::overflow_error when the physical partial bank cannot be represented.
     *
     * Cache-derived arithmetic and schedule selection are the existing kernel
     * policy. This extraction makes their storage decision reusable; it does
     * not invent another estimator, change K order, or charge stack-local trees
     * as heap arenas. Remote planning must supply participant geometry rather
     * than invoke this local prepared-weight boundary on the discovery root.
     */
    template <auto ExactPolicyLookup = generated::selectCPUExecutionExactPolicy>
    inline NativeQuantisedFusedRowsPlanSummary fillNativeQuantisedFusedRowsPlans(
        std::span<FusedVerifierRowsPlan> plans,
        std::span<const FusedVerifierRowsDesc> descriptors,
        int M, int num_threads, ISAPath isa_path = ISAPath::AUTO,
        FusedOutputJobOwnership job_ownership = FusedOutputJobOwnership::Auto)
    {
        requireNativeQuantisedISAPath(isa_path);
        requireNativeQuantisedFusedRowsPlanInput(descriptors,M,num_threads);
        if(plans.size() != descriptors.size())
            throw std::invalid_argument("CPU fused planner fill requires exactly its live projection prefix");
        const auto *descs = descriptors.data();
        const int num_descs = static_cast<int>(descriptors.size());
        const int K_blocks = descriptors.front().packed->blocks_per_row;
        const ISALevel active_isa = activeISALevel();
        bool use_avx512 = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        use_avx512 = (isa_path == ISAPath::AUTO) ? (active_isa >= ISALevel::AVX512)
                                                 : (isa_path == ISAPath::AVX512);
#endif
        const bool use_avx2 =
            !use_avx512 &&
            ((isa_path == ISAPath::AUTO && active_isa >= ISALevel::AVX2) ||
             isa_path == ISAPath::AVX2);
        if (!use_avx512 && !use_avx2)
        {
            throw std::runtime_error(
                "CPU NativeQuantised fused decode/verifier execution requires an "
                "AVX2 or AVX512 grouped implementation");
        }

        NativeQuantisedFusedRowsPlanSummary result;
        size_t fused_partial_sum_floats = 0;
        for (int p = 0; p < num_descs; ++p)
        {
            const auto &d = descs[p];
            const int projection_rows = d.rows > 0 ? d.rows : M;
            if (!d.packed || d.packed->N <= 0 || d.packed->K <= 0 ||
                d.packed->blocks_per_row != K_blocks || d.rows < 0 || d.policy_n < 0)
                throw std::invalid_argument("CPU fused plan requires complete, common-K matrix geometry");
            if ((projection_rows > 1 && d.decode_schedule != DecodeSchedulePolicy::Auto) ||
                (projection_rows == 1 && d.verifier_schedule != VerifierRowsPolicy::Auto))
                throw std::invalid_argument("CPU fused schedule must match its decode/verifier row regime");
            if (d.purpose != ProjectionRowsPurpose::Decode &&
                d.purpose != ProjectionRowsPurpose::Prefill && d.purpose != ProjectionRowsPurpose::MTPVerifier)
                throw std::invalid_argument("CPU fused projection has an unknown scheduling purpose");
            const int policy_n = d.policy_n > 0 ? d.policy_n
                : cpuNativeQuantisedSerialEquivalentPolicyN(d.packed->N);
            const NativeQuantisedTileConfig cfg =
                serialTileConfigForPackedMatrix(
                    *d.packed,
                    policy_n,
                    d.packed->K,
                    num_threads);
            auto &plan = plans[static_cast<size_t>(p)];
            plan.rows = d.rows > 0 ? d.rows : M;
            plan.policy_n = policy_n;
            plan.n_chunks = (d.packed->N + 63) / 64;
            plan.n_block_chunks = std::max(1, cfg.n_block_chunks);
            plan.k_tiles = cfg.k_tiles;
        }
        bool filled_local_class = true;
        size_t minimum_output_owners = 0;
        for (int p = 0; p < num_descs; ++p)
        {
            const auto &descriptor = descs[p];
            const auto &plan = plans[static_cast<size_t>(p)];
            filled_local_class = filled_local_class && nativeQuantisedUsesKPartitions(plan.k_tiles) &&
                descriptor.packed->numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert &&
                cpuExecutionExactLayout(descriptor) == CPUExecutionExactLayout::ContiguousFP32Aligned64;
            const size_t owners = ((static_cast<size_t>(plan.rows) + 3u) / 4u) *
                static_cast<size_t>(plan.n_chunks);
            if (owners > std::numeric_limits<size_t>::max() - minimum_output_owners)
                throw std::overflow_error("CPU execution-exact output-owner extent overflow");
            minimum_output_owners += owners;
        }
        if (filled_local_class && minimum_output_owners >= static_cast<size_t>(num_threads))
            result.execution_exact_class = CPUExecutionExactBundleClass::FilledKPartOutputTileLocal;

        for (int p = 0; p < num_descs; ++p)
        {
            const auto &d = descs[p];
            auto &plan = plans[static_cast<size_t>(p)];
            const int policy_n = plan.policy_n;
            if (plan.rows == 1)
            {
                plan.requested_decode_schedule = d.decode_schedule;
                plan.effective_decode_schedule = d.decode_schedule;
                if (plan.effective_decode_schedule ==
                    DecodeSchedulePolicy::Auto)
                {
                    plan.effective_decode_schedule = selectDecodeSchedulePolicy(
                        *d.packed,
                        plan.policy_n,
                        d.packed->K,
                        use_avx512,
                        use_avx2,
                        nativeQuantisedUsesKPartitions(plan.k_tiles),
                        plan.k_tiles);
                }
                if (plan.effective_decode_schedule !=
                    DecodeSchedulePolicy::FrozenSerialOracle)
                {
                    const DecodeScheduleResolution resolution =
                        resolveDecodeSchedulePolicy(
                            plan.effective_decode_schedule,
                            DecodeScheduleGeometry{
                                .n = plan.policy_n,
                                .k = d.packed->K,
                                .k_tiles = plan.k_tiles,
                                .threads = num_threads,
                            });
                    plan.effective_decode_schedule = resolution.effective;
                    plan.n_block_chunks = resolution.n_block_chunks;
                }
            }
            else
            {
                plan.requested_verifier_schedule = d.verifier_schedule;
                // Compact codebooks spend substantial work decoding each weight
                // tile. Ordinary expert prefill can share that work across four
                // rows using the existing exact K-part prefill policy. Keep MTP
                // on its learned selector even when its runtime M is equally
                // large, and leave explicit diagnostic candidates untouched.
                const bool compact_prefill =
                    d.purpose == ProjectionRowsPurpose::Prefill &&
                    d.packed->usesCompactMultiScale() &&
                    nativeQuantisedUsesKPartitions(plan.k_tiles);
                VerifierRowsPolicy selected = d.verifier_schedule;
                if (selected == VerifierRowsPolicy::Auto)
                {
                    CPUExecutionExactChoice exact_choice{};
                    const bool exact_hit = result.execution_exact_class != CPUExecutionExactBundleClass::None &&
                        ExactPolicyLookup(cpuExecutionExactKey(d, plan, num_threads, use_avx512,
                            result.execution_exact_class), exact_choice);
                    if (exact_hit)
                    {
                        switch (exact_choice)
                        {
                        case CPUExecutionExactChoice::Pairwise: selected = VerifierRowsPolicy::Pairwise; break;
                        case CPUExecutionExactChoice::WideRows: selected = VerifierRowsPolicy::WideRows; break;
                        case CPUExecutionExactChoice::OrderedThreeRows: selected = VerifierRowsPolicy::OrderedThreeRows; break;
                        default: throw std::runtime_error("CPU execution-exact artifact returned an unknown row policy");
                        }
                        plan.execution_exact_hit = true;
                    }
                    else
                        selected = compact_prefill
                            ? selectSerialKPartPrefillRowsPolicy(use_avx512, plan.rows)
                            : selectVerifierRowsPolicy(*d.packed, plan.rows, plan.policy_n,
                                d.packed->K, use_avx512 ? ISALevel::AVX512 : ISALevel::AVX2,
                                num_threads, plan.k_tiles);
                }
                VerifierRowsScheduleDomain schedule_domain=VerifierRowsScheduleDomain::General;
                if(selected==VerifierRowsPolicy::OrderedThreeRows) {
                    const auto* source=native_quantised_formats::forSourceIdentity(
                        d.packed->codebook_id,d.packed->is_superblock);
                    if(d.purpose!=ProjectionRowsPurpose::Prefill ||
                       d.packed->numerical_policy!=CPUProjectionNumericalPolicy::GPUAlignedExpert ||
                       !d.packed->usesNibbleLUT() || !is_nibble_lut_format(d.packed->codebook_id) ||
                       !source || source->is_asymmetric!=d.packed->is_asymmetric)
                        throw std::invalid_argument("OrderedThreeRows requires canonical prepared nibble GPU-aligned Prefill metadata");
                    schedule_domain=VerifierRowsScheduleDomain::GPUAlignedExpertNibblePrefill;
                }
                plan.verifier_resolution = resolveVerifierRowsSchedule(
                    d.verifier_schedule,
                    selected,
                    VerifierRowsScheduleGeometry{
                        .rows = plan.rows,
                        .physical_n = d.packed->N,
                        .policy_n = plan.policy_n,
                        .k_tiles = plan.k_tiles,
                        .ambient_n_block_chunks = plan.n_block_chunks,
                        .use_avx512 = use_avx512,
                        .domain = schedule_domain,
                    });
                plan.effective_verifier_schedule =
                    plan.verifier_resolution.effective;
                plan.n_block_chunks =
                    plan.verifier_resolution.n_block_chunks;
            }
            plan.total_blocks =
                (plan.n_chunks + plan.n_block_chunks - 1) /
                plan.n_block_chunks;
            plan.k_blocks_per_tile =
                nativeQuantisedUsesKPartitions(plan.k_tiles)
                    ? (K_blocks + plan.k_tiles - 1) / plan.k_tiles
                    : K_blocks;
            if (plan.rows > 1 && plan.verifier_resolution.route ==
                    VerifierRowsExecutionRoute::GroupedFullKTwoRowNMajor)
            {
                // The standalone N-major entry point uses this same cache
                // authority. Fusion must retain its K panels as well as its
                // row/N grid: streaming all K for every row pair discards the
                // private-L2 reuse that made the selected route economical.
                // These are continuation segments, NOT arithmetic partitions:
                // later segments load the exact preceding FP32 accumulator.
                const auto cache_plan = computeTileConfig(
                    policy_n, d.packed->K, plan.rows,
                    d.packed->preparedFootprint(), num_threads);
                if (cache_plan.k_tile_blocks > 0)
                    plan.k_blocks_per_tile = cache_plan.k_tile_blocks;
            }
            if (nativeQuantisedUsesKPartitions(plan.k_tiles))
            {
                // Independent projection producers coexist until their reducers
                // finish. Each member contributes its own codebook-selected tree,
                // physical N tail and actual row count, never the anchor's shape.
                plan.partial_sums_offset = fused_partial_sum_floats;
                plan.partial_sums_size = cpuProjectionPartialFloats(
                    plan.rows, d.packed->N, plan.k_tiles);
                if (plan.partial_sums_size > std::numeric_limits<size_t>::max() / sizeof(float) -
                        fused_partial_sum_floats)
                    throw std::overflow_error("CPU fused partial bank extent overflow");
                fused_partial_sum_floats += plan.partial_sums_size;
            }

        }

        const bool all_full_k = std::all_of(
            plans.begin(),
            plans.begin() + num_descs,
            [](const FusedVerifierRowsPlan &plan)
            {
                return !nativeQuantisedUsesKPartitions(plan.k_tiles);
            });
        const bool all_k_partitioned = std::all_of(
            plans.begin(),
            plans.begin() + num_descs,
            [](const FusedVerifierRowsPlan &plan)
            {
                return nativeQuantisedUsesKPartitions(plan.k_tiles);
            });
        size_t layer_local_ordered_tree_tasks = 0;
        int maximum_partitions = 0;
        if (all_k_partitioned)
        {
            for (int projection = 0; projection < num_descs; ++projection)
            {
                const auto &plan = plans[static_cast<size_t>(projection)];
                maximum_partitions = std::max(maximum_partitions, plan.k_tiles);
                const int row_tile_width =
                    plan.rows == 1 ? 1 : plan.verifier_resolution.physical_row_tile;
                layer_local_ordered_tree_tasks +=
                    static_cast<size_t>(
                        (plan.rows - 1) / row_tile_width + 1) *
                    static_cast<size_t>(plan.n_chunks);
                result.worker_partial_stride = std::max(result.worker_partial_stride,
                    cpuProjectionPartialFloats(std::min(plan.rows, row_tile_width), 64, plan.k_tiles));
            }
        }
        const bool use_layer_local_ordered_tree =
            all_k_partitioned &&
            layer_local_ordered_tree_tasks >=
                static_cast<size_t>(std::max(1, num_threads));


        result.partial_route = all_full_k ? NativeQuantisedFusedPartialRoute::FullK :
            (use_layer_local_ordered_tree ? NativeQuantisedFusedPartialRoute::OutputTileLocal :
                NativeQuantisedFusedPartialRoute::SharedBank);
        result.partial_floats = fused_partial_sum_floats;
        if (!all_k_partitioned)
        {
            // Mixed modes already finish each partial reduction before advancing.
            // Reuse its bank without adding a barrier or serializing full-K work.
            result.partial_floats = 0;
            for (int p = 0; p < num_descs; ++p)
            {
                auto &plan = plans[static_cast<size_t>(p)];
                plan.partial_sums_offset = 0;
                result.partial_floats = std::max(result.partial_floats, plan.partial_sums_size);
            }
        }
        else if (use_layer_local_ordered_tree &&
                 maximum_partitions > MoEProjectionNumericalContract::ordered_k_partitions)
        {
            result.partial_route = NativeQuantisedFusedPartialRoute::OutputTileWorkspace;
            result.partial_floats = CPUInvocationWorkspace::multiply(
                result.worker_partial_stride, static_cast<size_t>(num_threads));
            if (result.partial_floats > std::numeric_limits<size_t>::max() / sizeof(float))
                throw std::overflow_error("CPU worker-private partial bank extent overflow");
        }
        result.use_avx512 = use_avx512;
        result.use_avx2 = use_avx2;
        result.all_k_partitioned = all_k_partitioned;

        /*
         * Pooled packed panels. An ordinary-prefill member with automatic
         * schedules whose source has an x86 panel program and at least
         * x86_panel::min_pooled_rows rows contributes one task per 64-column
         * chunk instead of its row tiles: the task decodes each K panel of a
         * strip once into the worker's slot and consumes it for all of the
         * member's rows. A register row tile re-decodes every weight once per
         * tile, so with file-density IQ3_S an expert of M routed prefill rows
         * decoded each weight ceil(M/4) times. Panel slots borrow the
         * invocation's projection slab, so only bundles whose route borrows
         * no partial bank (full K, or task-local ordered trees) take panels;
         * the tiles stay for shared/worker partial banks. Decode/MTP members,
         * explicit schedules, explicit ISA or ownership candidates and CPU tile
         * overrides keep their tiles. Both routes reproduce the serial M=1 tree
         * of the member's own partition count, so this choice changes no byte.
         */
        const auto &tile_override = debugEnv().cpu_vnni;
        if (isa_path == ISAPath::AUTO && job_ownership == FusedOutputJobOwnership::Auto &&
            result.sharedPartialFloats() == 0 && tile_override.n_block_chunks <= 0 &&
            tile_override.k_tile_blocks <= 0 && tile_override.m_unroll <= 0)
        {
            const int strip = x86_panel::pooledStrip(use_avx512 ? 16 : 8);
            size_t slot = 0;
            for (int p = 0; p < num_descs; ++p)
            {
                const auto &d = descs[p];
                auto &plan = plans[static_cast<size_t>(p)];
                const auto format = x86_panel::formatFor(d.packed->encoding, d.packed->codebook_id);
                if (d.output_rows || d.purpose != ProjectionRowsPurpose::Prefill || d.verifier_schedule != VerifierRowsPolicy::Auto ||
                    d.decode_schedule != DecodeSchedulePolicy::Auto || plan.rows < x86_panel::min_pooled_rows ||
                    format == x86_panel::Format::None)
                    continue;
                plan.packed_panel = true;
                slot = std::max(slot, x86_panel::workerFloats(format, strip, plan.rows, K_blocks,
                    std::max(1, plan.k_tiles)));
            }
            if (slot)
            {
                if (slot > std::numeric_limits<size_t>::max() / sizeof(float) / static_cast<size_t>(num_threads))
                    throw std::overflow_error("CPU fused pooled panel workspace exceeds addressable storage");
                result.panel_slot_floats = slot;
                result.panel_workers = num_threads;
            }
        }
        return result;
    }

    } // namespace detail

    /**
     * @brief Preserve the complete public value plan while sharing the original fill logic.
     * @param descriptors Original prepared projection metadata; only this live prefix is planned.
     * @param M Positive inherited rows.
     * @param num_threads Actual positive invocation workers, including existing-team identity.
     * @param isa_path Original runtime ISA policy.
     * @param job_ownership Requested bundle ownership (explicit ownership plans no pooled panels).
     * @tparam ExactPolicyLookup Same immutable generated policy used by execution.
     * @return Original capacity/default/copy-safe value with exact scratch/task geometry.
     * @throws std::invalid_argument For incomplete geometry or incompatible scheduling.
     * @throws std::runtime_error For unsupported vector execution.
     * @throws std::overflow_error For unrepresentable original bank geometry.
     */
    template <auto ExactPolicyLookup = generated::selectCPUExecutionExactPolicy>
    inline NativeQuantisedFusedRowsPlan planNativeQuantisedFusedRows(
        std::span<const FusedVerifierRowsDesc> descriptors,
        int M,int num_threads,ISAPath isa_path = ISAPath::AUTO,
        FusedOutputJobOwnership job_ownership = FusedOutputJobOwnership::Auto)
    {
        detail::requireNativeQuantisedFusedRowsPlanInput(descriptors,M,num_threads);
        NativeQuantisedFusedRowsPlan result;
        const auto summary = detail::fillNativeQuantisedFusedRowsPlans<ExactPolicyLookup>(
            std::span(result.projections).first(descriptors.size()),descriptors,M,num_threads,isa_path,job_ownership);
        result.partial_route = summary.partial_route;
        result.partial_floats = summary.partial_floats;
        result.worker_partial_stride = summary.worker_partial_stride;
        result.use_avx512 = summary.use_avx512;
        result.use_avx2 = summary.use_avx2;
        result.all_k_partitioned = summary.all_k_partitioned;
        result.execution_exact_class = summary.execution_exact_class;
        result.panel_slot_floats = summary.panel_slot_floats;
        result.panel_workers = summary.panel_workers;
        return result;
    }

    namespace detail
    {
        /**
         * @brief Select one bounded same-panel ownership width without execution state.
         * @param eligible Whether this bundle contains ordinary-prefill pair runs.
         * @param two_pair_jobs Complete grid at a maximum of two pairs per job.
         * @param four_pair_jobs Complete grid at a maximum of four pairs per job.
         * @param workers Positive actual invocation worker count.
         * @return Four, two, or one pairs while retaining four jobs per worker.
         * @throws std::invalid_argument For inconsistent grids or worker geometry.
         *
         * This internal scalar decision owns no plan, payload or retained policy.
         * It preserves the qualified two-pair mode when a wider grid is too small;
         * division avoids overflow when checking the four-wave threshold.
         */
        [[nodiscard]] constexpr size_t selectSamePanelPrefillPairRunWidth(
            bool eligible, size_t two_pair_jobs, size_t four_pair_jobs, int workers)
        {
            if (workers <= 0 || four_pair_jobs > two_pair_jobs)
                throw std::invalid_argument("CPU same-panel ownership requires consistent job grids and positive workers");
            if (!eligible || two_pair_jobs / static_cast<size_t>(workers) < 4u)
                return 1u;
            return four_pair_jobs / static_cast<size_t>(workers) >= 4u ? 4u : 2u;
        }

        /** @brief One actual worker's deterministic whole-job block sequence. */
        struct FusedOutputWorkerRange {
            size_t first, end, block_width, block_stride;
        };

        /**
         * @brief Reproduce OpenMP schedule(static,chunk) for one actual worker.
         * @param jobs Original total job count.
         * @param chunk Positive original static chunk, unchanged by this mapping.
         * @param worker Actual active-team ordinal in [0,workers).
         * @param workers Positive active team width, never omp_get_max_threads.
         * @return Round-robin blocks with capped products; first==end means empty.
         * @throws std::invalid_argument For an invalid team/worker/chunk.
         * @details A stride capped to jobs cannot skip a second owned chunk:
         * when workers*chunk >= jobs no worker has two chunks. Remaining-distance
         * loop guards avoid overflow without changing the original assignment.
         */
        [[nodiscard]] inline FusedOutputWorkerRange staticFusedOutputWorkerRange(
            size_t jobs,size_t chunk,int worker,int workers)
        {
            if(!chunk || workers<=0 || worker<0 || worker>=workers)
                throw std::invalid_argument("CPU output job range requires a positive chunk and actual worker");
            const auto capped_product=[jobs](size_t left,size_t right) {
                return left && right>jobs/left?jobs:left*right;
            };
            return {capped_product(static_cast<size_t>(worker),chunk),jobs,chunk,
                capped_product(static_cast<size_t>(workers),chunk)};
        }

        /**
         * @brief Bound explicit panel-major cyclic blocks by the original four-wave floor.
         * @param jobs Unchanged physical job count, including tails.
         * @param workers Positive actual active team width.
         * @return min(4,max(1,floor(jobs/(4*workers)))) without product overflow.
         * @throws std::invalid_argument For a nonpositive actual team width.
         */
        [[nodiscard]] inline size_t panelBlockJobChunk(size_t jobs,int workers)
        {
            if(workers<=0)throw std::invalid_argument("Panel-block jobs require a positive actual team");
            return std::min<size_t>(4u,std::max<size_t>(1u,(jobs/static_cast<size_t>(workers))/4u));
        }

        /** @brief Typed reason why Auto selects measured blocks or preserves Current. */
        enum class AutoOutputJobDomain { Eligible, OtherISA, OtherRoute, OtherPurpose, OtherNumerical, OtherRowPolicy, InsufficientWork, InsufficientCache, InvalidMetadata };

        /** @brief Stable diagnostic name; never a string-selected execution policy. */
        [[nodiscard]] constexpr const char* autoOutputJobDomainName(AutoOutputJobDomain domain)
        {
            switch(domain) {
            case AutoOutputJobDomain::Eligible:return "avx512_gpu_aligned_prefill_local";
            case AutoOutputJobDomain::OtherISA:return "current_other_isa";
            case AutoOutputJobDomain::OtherRoute:return "current_other_route";
            case AutoOutputJobDomain::OtherPurpose:return "current_other_purpose";
            case AutoOutputJobDomain::OtherNumerical:return "current_other_numerical";
            case AutoOutputJobDomain::OtherRowPolicy:return "current_other_row_policy";
            case AutoOutputJobDomain::InsufficientWork:return "current_insufficient_block_work";
            case AutoOutputJobDomain::InsufficientCache:return "current_insufficient_block_cache";
            case AutoOutputJobDomain::InvalidMetadata:return "invalid_metadata";
            }
            throw std::invalid_argument("Unknown CPU Auto output ownership domain");
        }

        /**
         * @brief Classify immutable admitted members without changing their plans.
         * @param descriptors Original prepared sources and typed purposes.
         * @param plans Validated live row plans, one per descriptor.
         * @param route Original partial-storage route, unchanged by ownership.
         * @param avx512 Actual resolved runtime ISA, not a build advertisement.
         * @return Qualified panel domain or the first-class Current domain.
         */
        [[nodiscard]] inline AutoOutputJobDomain autoOutputJobDomain(
            std::span<const FusedVerifierRowsDesc> descriptors,std::span<const FusedVerifierRowsPlan> plans,
            NativeQuantisedFusedPartialRoute route,bool avx512)
        {
            if(descriptors.empty() || descriptors.size()!=plans.size())return AutoOutputJobDomain::InvalidMetadata;
            for(size_t p=0;p<descriptors.size();++p) {
                if(!descriptors[p].packed || plans[p].rows<=0)return AutoOutputJobDomain::InvalidMetadata;
                const auto purpose=descriptors[p].purpose;
                const auto numerical=descriptors[p].packed->numerical_policy;
                if((purpose!=ProjectionRowsPurpose::Decode && purpose!=ProjectionRowsPurpose::MTPVerifier && purpose!=ProjectionRowsPurpose::Prefill) ||
                   (numerical!=CPUProjectionNumericalPolicy::BackendNative && numerical!=CPUProjectionNumericalPolicy::GPUAlignedExpert))
                    return AutoOutputJobDomain::InvalidMetadata;
            }
            if(!avx512)return AutoOutputJobDomain::OtherISA;
            if(route!=NativeQuantisedFusedPartialRoute::OutputTileLocal)return AutoOutputJobDomain::OtherRoute;
            for(const auto& descriptor:descriptors)
                if(descriptor.purpose!=ProjectionRowsPurpose::Prefill)return AutoOutputJobDomain::OtherPurpose;
            for(const auto& descriptor:descriptors)
                if(descriptor.packed->numerical_policy!=CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    return AutoOutputJobDomain::OtherNumerical;
            for(const auto& plan:plans)
                if(plan.rows>1 && plan.effective_verifier_schedule==VerifierRowsPolicy::OrderedThreeRows)
                    return AutoOutputJobDomain::OtherRowPolicy;
            return AutoOutputJobDomain::Eligible;
        }

        /** @brief Cache/work bounds for unchanged panel jobs; not allocation accounting. */
        struct AutoPanelBlockChoice {
            size_t chunk=1,work_cap=1,cache_cap=1;
            uint64_t job_working_set=0,l2_budget=0;
        };

        /**
         * @brief Estimate the dominant cache working set of one unchanged physical job.
         * @param footprint Canonical prepared weight/activation/output byte geometry.
         * @param rows Positive live descriptor M.
         * @param physical_rows Original selected row tile (one for M1).
         * @param run_width Original selected4/2/1 same-panel grouping.
         * @param blocks Original K32 block count.
         * @param partitions Original fixed arithmetic tree count, including empty leaves.
         * @return Prepared panel + live activation/output rows + generic partial-plane estimate.
         * @details This is an explicit cache estimate, not exact capacity/all bytes:
         * small ordered-helper temporaries and caller frames/metadata also exist.
         * The source-aware direct nibble3 path does not materialize a full plane.
         */
        [[nodiscard]] inline uint64_t outputJobWorkingSetEstimate(const NativeQuantisedPreparedFootprint& footprint,
            size_t rows,size_t physical_rows,size_t run_width,size_t blocks,size_t partitions)
        {
            if(!footprint.isValid() || !rows || !physical_rows || physical_rows>4 || !run_width || run_width>4 || !blocks || !partitions)
                throw std::invalid_argument("Auto output job cache estimate requires valid original geometry");
            const auto multiply=[](uint64_t left,uint64_t right) {
                if(right && left>std::numeric_limits<uint64_t>::max()/right)
                    throw std::overflow_error("Auto output job cache estimate overflows");
                return left*right;
            };
            const auto add=[](uint64_t left,uint64_t right) {
                if(right>std::numeric_limits<uint64_t>::max()-left)
                    throw std::overflow_error("Auto output job cache estimate overflows");
                return left+right;
            };
            const auto job_rows=std::min<uint64_t>(rows,multiply(physical_rows,run_width));
            const auto tile_rows=std::min<uint64_t>(rows,physical_rows);
            const bool nibble=footprint.encoding==CPUNativeQuantisedEncoding::NibbleLUT ||
                footprint.encoding==CPUNativeQuantisedEncoding::NibbleLUTSourceScale;
            const auto plane=tile_rows>2 && !(tile_rows==3 && nibble)
                ?multiply(multiply(tile_rows,partitions),64u*sizeof(float)):0u;
            return add(add(multiply(blocks,footprint.weight_bytes_per_n_chunk_k_block),
                multiply(multiply(job_rows,blocks),footprint.activation_bytes_per_row_k_block)),
                add(multiply(job_rows,footprint.output_bytes_per_row_n_chunk),plane));
        }

        /**
         * @brief Bound measured panel blocks by actual work and immutable private-L2 facts.
         * @param jobs Unchanged original job count.
         * @param workers Positive actual active-team width.
         * @param job_working_set Conservative maximum member estimate, never source compression.
         * @param cache Original immutable process cache authority.
         * @return min(measured4, originalfour-waveworkcap, cachecap), at least one.
         * @details An indivisible oversized job streams with C1. No capacity is
         * allocated/subtracted here; no PMA requirement or OOM behavior changes.
         */
        [[nodiscard]] inline AutoPanelBlockChoice autoPanelBlockChoice(size_t jobs,int workers,
            uint64_t job_working_set,const CPUCacheGeometry& cache)
        {
            if(!job_working_set || !cache.isValid())throw std::invalid_argument("Auto panel blocks require published cache geometry");
            const auto budget=associativitySafeBytes(cache.private_l2_bytes,cache.private_l2_ways);
            const auto cache_cap=std::max<uint64_t>(1u,budget/job_working_set);
            if(workers<=0)throw std::invalid_argument("Auto panel blocks require a positive actual team");
            const auto work_cap=std::max<size_t>(1u,(jobs/static_cast<size_t>(workers))/4u);
            return {static_cast<size_t>(std::min<uint64_t>(4u,std::min<uint64_t>(work_cap,cache_cap))),work_cap,
                static_cast<size_t>(std::min<uint64_t>(cache_cap,std::numeric_limits<size_t>::max())),job_working_set,budget};
        }

        /**
         * @brief Authenticate explicit ownership before any output or partial write.
         * @param ownership Requested schedule; Auto/Current add no explicit-domain restriction.
         * @param descriptors Original immutable prepared members, not inferred aliases.
         * @param plans Those members resolved by the original arithmetic planner.
         * @param route Original admitted storage/ownership route.
         * @throws std::invalid_argument Unless every explicit member is ordinary
         *         GPU-aligned Prefill in the original local-output route.
         *
         * Each member retains its already validated decode/grouped arithmetic,
         * including singleton, Pairwise, WideRows and ordered-three tiles.
         * Phase, numerical contract and nonlocal storage are never substituted.
         */
        inline void requireFusedOutputJobOwnership(FusedOutputJobOwnership ownership,
            std::span<const FusedVerifierRowsDesc> descriptors,
            std::span<const FusedVerifierRowsPlan> plans,
            NativeQuantisedFusedPartialRoute route)
        {
            (void)fusedOutputJobOwnershipName(ownership);
            if (ownership == FusedOutputJobOwnership::Current || ownership == FusedOutputJobOwnership::Auto) return;
            if (descriptors.empty() || descriptors.size() != plans.size() ||
                route != NativeQuantisedFusedPartialRoute::OutputTileLocal)
                throw std::invalid_argument("CPU explicit contiguous ownership requires the original OutputTileLocal bundle");
            for (size_t member = 0; member < descriptors.size(); ++member) {
                const auto &descriptor = descriptors[member];
                const auto &plan = plans[member];
                if (!descriptor.packed || descriptor.purpose != ProjectionRowsPurpose::Prefill ||
                    descriptor.packed->numerical_policy != CPUProjectionNumericalPolicy::GPUAlignedExpert ||
                    plan.rows <= 0)
                    throw std::invalid_argument("CPU explicit contiguous ownership requires every member's validated GPU-aligned ordinary Prefill");
            }
        }

        /**
         * @brief Give an explicit three-row bundle contiguous independent job chunks.
         * @param has_ordered_three Whether an actual effective new three-row member executes.
         * @param jobs Original flattened local-tree job count after same-panel grouping.
         * @param workers Actual invocation team width, not the configured thread maximum.
         * @return One for every legacy bundle, otherwise ceil(jobs/workers), always positive.
         * @throws std::invalid_argument For an empty new grid or invalid team width.
         * @throws std::overflow_error When a new grid cannot fit the existing signed loop index.
         *
         * Cyclic stride28 aliases four row-runs at M38/39: seven workers receive
         * only short last runs. Contiguous chunks break that fixed ownership
         * without changing a job, panel, arithmetic operation or output writer.
         * Division/remainder avoids overflow in jobs+workers-1. A final chunk
         * may be shorter; this is not a claim of universal weighted load balance.
         */
        [[nodiscard]] constexpr long long selectOrderedThreeRowStaticChunk(
            bool has_ordered_three, size_t jobs, int workers)
        {
            if (!has_ordered_three) return 1;
            if (workers <= 0 || jobs == 0)
                throw std::invalid_argument("CPU ordered-three job ownership requires positive jobs and actual workers");
            if (jobs > static_cast<size_t>(std::numeric_limits<long long>::max()))
                throw std::overflow_error("CPU ordered-three job count exceeds its signed workshare index");
            const auto team = static_cast<size_t>(workers);
            return static_cast<long long>(jobs / team + (jobs % team != 0));
        }
    }

    /**
     * @brief Fused multi-projection runtime-M verifier rows.
     * @param A_q8_all Common immutable activation rows, unless a descriptor supplies its own.
     * @param descs Complete output/weight descriptors, shared by the invoking team.
     * @param partial_storage Invocation-owned admitted bank, shared by every team member.
     * @param num_descs Number of populated descriptors, at most the bundle capacity.
     * @param M Default row count for descriptors without an explicit count.
     * @param K_blocks Common activation/weight width in 32-element blocks.
     * @param isa_path Explicit or automatically resolved physical microkernel ISA.
     * @param job_ownership Auto resource/work selection by default, or an explicit original/control schedule.
     * @return False for incomplete descriptors; true after every output is published.
     * @throws std::invalid_argument Before writes for unsupported explicit ownership.
     * @throws std::runtime_error Before any output write if the declared bank is undersized.
     *
     * This is the projection-bundle analogue of
     * gemm_native_quantised_preq_decode_equivalent_rows(). Full-K projections use
     * two-row physical tiles, while long-K projections use two-row AVX2 or
     * four-row AVX512 tiles. Each tile shares packed-weight decode work across
     * independent row accumulators without changing any row's K traversal.
     * K-parallel partials are reduced through
     * reduceNativeQuantisedKTilePartialsExact(), so grouped and serial decode add
     * tile partials in identical order.
     *
     * All descriptors execute under one OpenMP team. This avoids per-projection
     * fork/join overhead while preserving each projection's own codebook,
     * output stride, bias, and tail-column handling.
     */
    inline bool gemm_native_quantised_fused_verifier_rows_preq(
        const Q8_1Block *A_q8_all,
        const FusedVerifierRowsDesc *descs,
        std::span<float> partial_storage,
        int num_descs,
        int M,
        int K_blocks,
        ISAPath isa_path = ISAPath::AUTO,
        FusedOutputJobOwnership job_ownership = FusedOutputJobOwnership::Auto)
    {
        requireNativeQuantisedISAPath(isa_path);
        for (int p = 0; descs && p < num_descs; ++p)
            if (descs[p].packed)
                requireAdmittedNativeQuantisedWeights(*descs[p].packed);
        constexpr int kMaxFusedVerifierProjections = NativeQuantisedFusedRowsPlan::capacity;
        if (!descs || num_descs <= 0 ||
            num_descs > kMaxFusedVerifierProjections ||
            M <= 0 || K_blocks <= 0)
            return false;

        const int num_threads = nativeQuantisedInvocationWorkerCount();
        for (int p = 0; p < num_descs; ++p)
        {
            const auto &d = descs[p];
            const int projection_rows = d.rows > 0 ? d.rows : M;
            if (!d.packed || !d.output || (!A_q8_all && !d.input) ||
                d.N <= 0 || d.ldc < d.N ||
                !d.output_rows.matches(d.output, d.ldc, d.N, projection_rows) ||
                d.packed->blocks_per_row != K_blocks ||
                projection_rows <= 0)
            {
                return false;
            }
            if (projection_rows > 1 &&
                d.decode_schedule != DecodeSchedulePolicy::Auto)
            {
                throw std::invalid_argument(
                    "CPU NativeQuantised grouped verifier bundles cannot override "
                    "the M=1 decode schedule");
            }
            if (projection_rows == 1 &&
                d.verifier_schedule != VerifierRowsPolicy::Auto)
            {
                throw std::invalid_argument(
                    "CPU NativeQuantised fused M=1 bundles cannot override the "
                    "grouped verifier schedule");
            }
        }

        // Each actual caller/worker keeps its original fixed stack capacity.
        // Only live plans begin lifetimes; the public full-value API is unchanged.
        alignas(FusedVerifierRowsPlan) std::array<std::byte,
            sizeof(FusedVerifierRowsPlan) * kMaxFusedVerifierProjections> plan_storage;
        detail::NativeQuantisedFusedRowsLiveView live_plan(plan_storage,static_cast<size_t>(num_descs));
        const auto bundle = detail::fillNativeQuantisedFusedRowsPlans(
            live_plan.mutableProjections(),{descs,static_cast<size_t>(num_descs)},M,num_threads,isa_path,job_ownership);
        const auto plans = live_plan.projections();
        detail::requireFusedOutputJobOwnership(job_ownership,
            {descs, static_cast<size_t>(num_descs)}, plans, bundle.partial_route);
        const bool use_avx512 = bundle.use_avx512;
        const bool use_avx2 = bundle.use_avx2;
        const auto auto_domain=job_ownership==FusedOutputJobOwnership::Auto
            ?detail::autoOutputJobDomain({descs,static_cast<size_t>(num_descs)},plans,bundle.partial_route,use_avx512)
            :detail::AutoOutputJobDomain::Eligible;
        if(auto_domain==detail::AutoOutputJobDomain::InvalidMetadata)
            throw std::invalid_argument("Auto CPU output ownership received invalid admitted metadata");
        const auto effective_ownership=job_ownership==FusedOutputJobOwnership::Auto
            ?(auto_domain==detail::AutoOutputJobDomain::Eligible?FusedOutputJobOwnership::PanelBlocks:FusedOutputJobOwnership::Current)
            :job_ownership;
        const bool all_full_k = bundle.partial_route == NativeQuantisedFusedPartialRoute::FullK;
        const bool all_k_partitioned = bundle.all_k_partitioned;
        const bool use_layer_local_ordered_tree =
            bundle.partial_route == NativeQuantisedFusedPartialRoute::OutputTileLocal ||
            bundle.partial_route == NativeQuantisedFusedPartialRoute::OutputTileWorkspace;
        const size_t fused_partial_sum_floats = bundle.sharedPartialFloats();
        /*
         * Pooled packed-panel members (see fillNativeQuantisedFusedRowsPlans)
         * borrow one uniformly strided worker slot each of the invocation's
         * slab. Tile members run concurrently with panel tasks, so the slab
         * may alias no member's publication. Everything is checked before the
         * team writes anything; the team is never wider than num_threads. The
         * slot stride is a whole number of 64-byte lines relative to the slab
         * base; no base alignment is required (all slot accesses are
         * unaligned-safe; production slabs are 64-byte aligned).
         */
        const bool has_pooled_panels = bundle.panel_workers > 0;
        if (has_pooled_panels)
        {
            if (bundle.panel_workers != num_threads || partial_storage.size() < fused_partial_sum_floats)
                throw std::invalid_argument(
                    "CPU fused pooled prefill panels require their admitted per-worker projection slab: runtime_workers=" +
                    std::to_string(num_threads) + " bundle_workers=" + std::to_string(bundle.panel_workers) +
                    " required_floats=" + std::to_string(fused_partial_sum_floats) +
                    " actual_floats=" + std::to_string(partial_storage.size()) +
                    " panel_slot_floats=" + std::to_string(bundle.panel_slot_floats) +
                    " projections=" + std::to_string(num_descs));
            const storage_proof::Bytes writes{partial_storage.data(), fused_partial_sum_floats * sizeof(float)};
            storage_proof::requireDisjoint(writes, {descs, static_cast<size_t>(num_descs) * sizeof(FusedVerifierRowsDesc)});
            for (int projection = 0; projection < num_descs; ++projection)
            {
                const auto &d = descs[projection];
                const auto &plan = plans[static_cast<size_t>(projection)];
                const auto view = d.packed->readView();
                storage_proof::requireDisjoint(writes, {d.packed, sizeof(*d.packed)});
                storage_proof::requireDisjoint(writes, {view.interleavedBase(), view.bytes().size()});
                storage_proof::requireDisjoint(writes, {d.input ? d.input : A_q8_all,
                    static_cast<size_t>(plan.rows) * static_cast<size_t>(K_blocks) * sizeof(Q8_1Block)});
                storage_proof::requireDisjoint(writes, d.outputEnvelope(plan.rows));
                if (d.bias)
                    storage_proof::requireDisjoint(writes, {d.bias, static_cast<size_t>(d.N) * sizeof(float)});
            }
        }
        if (partial_storage.size() < fused_partial_sum_floats)
            throw std::runtime_error("CPU fused projection requires admitted ordered-partial storage");
        if (has_pooled_panels && bundle.partial_route != NativeQuantisedFusedPartialRoute::FullK &&
            bundle.partial_route != NativeQuantisedFusedPartialRoute::OutputTileLocal)
            throw std::logic_error("CPU fused pooled panels were planned for a partial-bank route");
        // One task per 64-column chunk of every panel member, member-major.
        std::array<size_t, kMaxFusedVerifierProjections> panel_task_ends;
        size_t total_panel_tasks = 0;
        for (int projection = 0; projection < num_descs; ++projection)
        {
            const auto &plan = plans[static_cast<size_t>(projection)];
            total_panel_tasks += plan.packed_panel ? static_cast<size_t>(plan.n_chunks) : 0u;
            panel_task_ends[static_cast<size_t>(projection)] = total_panel_tasks;
        }
        /*
         * Pooled panel workshare, entered by every team member after its share
         * of the tile tasks (nowait on both sides): dynamic chunk tasks absorb
         * the static tile imbalance. Each task decodes its chunk's strips once
         * into the calling worker's slot and writes only that chunk of the
         * member's rows; no task synchronizes. A bias consumer still waits at
         * the layer epilogue's barrier.
         */
        const auto execute_pooled_panels = [&]()
        {
            if (!has_pooled_panels)
                return;
            float *slot = partial_storage.data() +
                static_cast<size_t>(omp_get_thread_num()) * bundle.panel_slot_floats;
            const int lanes = use_avx512 ? 16 : 8;
            int bound = -1; // Member whose admitted view this worker holds.
            std::optional<CPUNativeQuantisedWeightView> view;
#pragma omp for schedule(dynamic, 1) nowait
            for (long long global_task = 0; global_task < static_cast<long long>(total_panel_tasks); ++global_task)
            {
                const size_t task = static_cast<size_t>(global_task);
                const int projection = static_cast<int>(std::upper_bound(panel_task_ends.begin(),
                    panel_task_ends.begin() + num_descs, task) - panel_task_ends.begin());
                const auto &d = descs[projection];
                const auto &plan = plans[static_cast<size_t>(projection)];
                if (projection != bound)
                {
                    // Already admitted above; the same sealed generation cannot fail here.
                    view.emplace(d.packed->readView());
                    bound = projection;
                }
                const size_t prior = projection == 0 ? 0u : panel_task_ends[static_cast<size_t>(projection - 1)];
                x86_panel::projectPooledChunk(*view, x86_panel::formatFor(view->encoding, view->codebook_id),
                    d.input ? d.input : A_q8_all, d.output, plan.rows, d.ldc, std::max(1, plan.k_tiles), lanes,
                    static_cast<int>(task - prior), slot);
            }
        };

        if(job_ownership==FusedOutputJobOwnership::Auto && effective_ownership==FusedOutputJobOwnership::Current &&
            (!omp_in_parallel() || omp_get_thread_num()==0) &&
            PerfStatsCollector::isRecordFamilyEnabled("kernel","cpu_native_quantised_fused_job_ownership"))
            PerfStatsCollector::addCounter("kernel","cpu_native_quantised_fused_job_ownership",1.0,"gemm","cpu",
                {{"requested_ownership","Auto"},{"effective_ownership","Current"},
                 {"selection_reason",detail::autoOutputJobDomainName(auto_domain)},
                 {"partition_rule","current"},{"descriptors",std::to_string(num_descs)},
                 {"k",std::to_string(K_blocks*Q8_1Block::BLOCK_SIZE)},
                 {"workers",std::to_string(num_threads)}});

        if ((!omp_in_parallel() || omp_get_thread_num() == 0) &&
            PerfStatsCollector::isDomainEnabled("kernel"))
        {
            const ISAPath effective_isa = use_avx512 ? ISAPath::AVX512
                : (use_avx2 ? ISAPath::AVX2 : ISAPath::SCALAR);
            // Sort only bounded indices into the already admitted plans. No
            // per-descriptor tag maps or retained metadata cache are built.
            std::array<int, kMaxFusedVerifierProjections> order;
            for (int p = 0; p < num_descs; ++p)
                order[static_cast<size_t>(p)] = p;
            const auto dimensions = [&](int p) {
                return FusedProjectionEvidenceDimensions::from(descs[p],
                    plans[static_cast<size_t>(p)], effective_isa, all_full_k);
            };
            std::sort(order.begin(), order.begin() + num_descs,
                [&](int a, int b) { return dimensions(a) < dimensions(b); });
            for (int first = 0; first < num_descs;)
            {
                const auto key = dimensions(order[static_cast<size_t>(first)]);
                int end = first + 1;
                while (end < num_descs && dimensions(order[static_cast<size_t>(end)]) == key)
                    ++end;
                const auto observations = static_cast<uint64_t>(end - first);
                // Multiplicity remains actual descriptor observations, rather
                // than one synthetic event with a larger numeric value. The
                // existing collector owns filtering, reset and accumulation.
                PerfStatsCollector::addCounter("kernel",
                    "cpu_native_quantised_fused_verifier_rows_projection_launch",
                    PerfStatsCollector::CounterObservationBatch{
                        .observations = observations, .value = static_cast<double>(observations)},
                    "gemm", "cpu", key.tags());
                uint64_t exact_hits = 0;
                for (int index = first; index < end; ++index)
                    exact_hits += plans[static_cast<size_t>(order[static_cast<size_t>(index)])].execution_exact_hit ? 1u : 0u;
                if (exact_hits > 0)
                    PerfStatsCollector::addCounter("kernel", "cpu_native_quantised_execution_exact_policy_hits",
                        PerfStatsCollector::CounterObservationBatch{.observations = exact_hits,
                            .value = static_cast<double>(exact_hits)}, "gemm", "cpu", key.tags());
                first = end;
            }
        }

        /*
         * Full-K MoE projections have no cross-task dependency. Flatten every
         * descriptor's `(row tile, N block)` grid into one workshare so socket
         * scaling depends on useful VNNI work rather than one OpenMP barrier
         * per routed expert. Physical multi-row kernels share weight decode,
         * while each row retains the exact increasing-K accumulation used by
         * serial decode.
         */
        // Every live prefix entry is assigned below and every search ends at
        // num_descs. The inactive fixed-capacity tail is deliberately untouched.
        // When a multi-projection full-K M=1 bundle uses Auto decode schedules,
        // flatten every projection to 1-chunk tasks so the contiguous static
        // workshare divides total 64-col chunks evenly across threads instead of
        // mixing Nbc1 (1-chunk) and Nbc16 (16-chunk) task weights in one loop.
        bool flatten_auto_m1_full_k = all_full_k && num_descs > 1;
        for (int projection = 0; projection < num_descs && flatten_auto_m1_full_k; ++projection)
        {
            const auto &plan = plans[static_cast<size_t>(projection)];
            if (plan.rows != 1 || plan.packed_panel ||
                descs[projection].decode_schedule != DecodeSchedulePolicy::Auto)
            {
                flatten_auto_m1_full_k = false;
            }
        }
        size_t total_full_k_tasks = 0;
        size_t total_output_rows = 0;
        size_t shared_weight_task_run = std::numeric_limits<size_t>::max();
        std::array<size_t, kMaxFusedVerifierProjections>
            full_k_task_ends;
        std::array<size_t, kMaxFusedVerifierProjections>
            output_row_ends;
        std::array<int, kMaxFusedVerifierProjections>
            physical_row_widths;
        for (int projection = 0; projection < num_descs; ++projection)
        {
            const auto &plan = plans[static_cast<size_t>(projection)];
            const int row_width = plan.rows == 1
                ? 1
                : plan.verifier_resolution.physical_row_tile;
            physical_row_widths[static_cast<size_t>(projection)] = row_width;
            // Pair/wide-row grids put the row tiles of one N block next to
            // each other. Preserve that locality when distributing a bundle:
            // cyclic single-task assignment otherwise makes every core fetch
            // the same B panel and loses reuse between successive row tiles.
            // Other grids already own all rows or have no shared row tiles.
            const size_t adjacent_weight_users = plan.rows > 1 &&
                    plan.verifier_resolution.task_grid == VerifierRowsTaskGrid::RowTileNBlock
                ? static_cast<size_t>((plan.rows - 1) / row_width + 1)
                : 1u;
            // Pooled panel members own no tile task; their chunk tasks run in
            // execute_pooled_panels().
            if (!plan.packed_panel)
                shared_weight_task_run = std::min(shared_weight_task_run, adjacent_weight_users);
            total_full_k_tasks += plan.packed_panel ? 0u : static_cast<size_t>(
                plan.rows == 1
                    ? (flatten_auto_m1_full_k ? plan.n_chunks : plan.total_blocks)
                    : plan.verifier_resolution.producer_tasks);
            full_k_task_ends[static_cast<size_t>(projection)] =
                total_full_k_tasks;
            total_output_rows += static_cast<size_t>(plan.rows);
            output_row_ends[static_cast<size_t>(projection)] =
                total_output_rows;
        }

        const bool has_bias = std::any_of(
            descs, descs + num_descs,
            [](const FusedVerifierRowsDesc &descriptor)
            {
                return descriptor.bias != nullptr;
            });
        /*
         * A bias consumer needs the complete projection row, which may have
         * several column owners. Only that consumer requires a separate
         * producer barrier. Bias-free bundles have no epilogue work at all.
         * Each layer-wide scheduler below ends its last workshare with
         * nowait; OMP_WORKSHARE_REGION_SYNC owns the single completion edge
         * both inside an existing team and at a standalone team's join.
         */
        const auto publish_layer_bias = [&]()
        {
            if (!has_bias)
                return;
#pragma omp barrier
#pragma omp for schedule(static) nowait
            for (long long global_row = 0;
                 global_row < static_cast<long long>(total_output_rows);
                 ++global_row)
            {
                const size_t row_index = static_cast<size_t>(global_row);
                const auto projection_it = std::lower_bound(
                    output_row_ends.begin(),
                    output_row_ends.begin() + num_descs,
                    row_index + 1u);
                const int projection = static_cast<int>(
                    projection_it - output_row_ends.begin());
                const auto &descriptor = descs[projection];
                if (!descriptor.bias)
                    continue;
                const size_t prior_rows = projection == 0
                    ? 0u
                    : output_row_ends[static_cast<size_t>(projection - 1)];
                addNativeQuantisedBiasRow(
                    descriptor.outputRow(row_index - prior_rows),
                    descriptor.bias, descriptor.N, use_avx512);
            }
        };

        if (all_full_k)
        {
            // Keep at least one workshare chunk per available worker. Sparse
            // mixed-M expert bundles retain one-task cyclic load balancing;
            // dense row bundles keep cache-sharing tiles on the same core.
            // This changes only ownership of disjoint outputs, never their
            // arithmetic policy, physical kernels, or increasing-K order.
            bool all_rows_one = true;
            for (int p = 0; p < num_descs; ++p)
            {
                if (plans[static_cast<size_t>(p)].rows != 1)
                {
                    all_rows_one = false;
                    break;
                }
            }
            const size_t workshare_chunk = (all_rows_one &&
                    total_full_k_tasks >= static_cast<size_t>(num_threads) * 2u)
                ? std::max<size_t>(1, (total_full_k_tasks + static_cast<size_t>(num_threads) - 1u) /
                                          static_cast<size_t>(num_threads))
                : std::max<size_t>(1,
                    std::min(shared_weight_task_run,
                             total_full_k_tasks / static_cast<size_t>(num_threads)));
            if ((!omp_in_parallel() || omp_get_thread_num() == 0) &&
                PerfStatsCollector::isDomainEnabled("kernel"))
                PerfStatsCollector::addCounter("kernel",
                    "cpu_native_quantised_fused_full_k_workshare", 1.0, "gemm", "cpu",
                    {{"task_chunk", std::to_string(workshare_chunk)},
                     {"shared_weight_tasks", std::to_string(shared_weight_task_run)},
                     {"parallel_tasks", std::to_string(total_full_k_tasks)},
                     {"threads", std::to_string(num_threads)}});
            /*
             * Reject a planner/scheduler contract mismatch before entering
             * OpenMP. A worker-thread terminate would obscure which policy
             * produced an impossible coordinate system and could strand the
             * rest of the team at a barrier. The resolver is intended to make
             * this state unreachable; this guard turns any future drift into
             * one deterministic, actionable failure at the API boundary.
             */
            for (int projection = 0; projection < num_descs; ++projection)
            {
                const auto &plan = plans[static_cast<size_t>(projection)];
                if (plan.rows == 1 || plan.packed_panel)
                    continue;
                switch (plan.verifier_resolution.task_grid)
                {
                case VerifierRowsTaskGrid::RowNChunk:
                case VerifierRowsTaskGrid::NBlockAllRows:
                case VerifierRowsTaskGrid::RowTileNBlock:
                    break;
                case VerifierRowsTaskGrid::NBlockKTile:
                case VerifierRowsTaskGrid::RowTileNChunkKTile:
                    throw std::logic_error(
                        "CPU NativeQuantised full-K fused verifier resolved a "
                        "K-partitioned task grid");
                }
            }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            struct alignas(64) AVX512DecodeLut
            {
                __m512i value;
            };
            std::array<AVX512DecodeLut, kMaxFusedVerifierProjections>
                decode_luts_512;
#endif
            struct alignas(32) AVX2DecodeLut
            {
                __m256i value;
            };
            std::array<AVX2DecodeLut, kMaxFusedVerifierProjections>
                decode_luts_256;
            for (int projection = 0; projection < num_descs; ++projection)
            {
                const auto &packed = *descs[projection].packed;
                // Some non-nibble helpers borrow a zero LUT argument. Give
                // every live slot an initialized value, but never clear the
                // unused capacity or change the immutable decoder selection.
                decode_luts_256[static_cast<size_t>(projection)].value = _mm256_setzero_si256();
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                decode_luts_512[static_cast<size_t>(projection)].value = _mm512_setzero_si512();
                if (use_avx512 && packed.usesNibbleLUT())
                {
                    decode_luts_512[static_cast<size_t>(projection)].value =
                        build_decode_lut(packed.codebook_id);
                }
#endif
                if (use_avx2 && packed.usesNibbleLUT())
                {
                    decode_luts_256[static_cast<size_t>(projection)].value =
                        build_decode_lut_avx2_for_codebook(
                            packed.codebook_id);
                }
            }

            const avx2_cache_plan::Activation4BitLutAVX2 *shared_lut_ptr = nullptr;
#if defined(__AVX2__)
            const Q8_1Block *const lut_src = A_q8_all ? A_q8_all : (num_descs > 0 ? descs[0].input : nullptr);
            if (!use_avx512 && lut_src != nullptr && K_blocks > 0 &&
                K_blocks <= avx2_cache_plan::Activation4BitLutAVX2::kMaxBlocks)
            {
                bool any_q6 = false, any_q5k = false;
                for (int p_idx = 0; p_idx < num_descs; ++p_idx)
                {
                    if (plans[static_cast<size_t>(p_idx)].rows != 1)
                        continue;
                    const auto *pk = descs[p_idx].packed;
                    if (!pk)
                        continue;
                    if (pk->usesQ6KNativeDualScale())
                        any_q6 = true;
                    else if (pk->usesCompactMultiScale() && (pk->codebook_id == 7 || pk->codebook_id == 9))
                        any_q5k = true;
                }
                if (any_q6 || any_q5k)
                {
                    thread_local std::unique_ptr<avx2_cache_plan::Activation4BitLutAVX2> tl_shared_lut;
                    if (!tl_shared_lut)
                        tl_shared_lut = std::make_unique<avx2_cache_plan::Activation4BitLutAVX2>();
                    avx2_cache_plan::buildActivation4BitLutAVX2(
                        lut_src, K_blocks, any_q6, *tl_shared_lut,
                        [](uint16_t d) noexcept { return nativeQuantisedFP16ScaleToFP32(d); });
                    shared_lut_ptr = tl_shared_lut.get();
                }
            }
#endif

            auto execute_layer_full_k = [&]()
            {
                /*
                 * Sparse MoE routing makes adjacent descriptors different
                 * sizes: a small prefix commonly contains the few two-row
                 * experts, followed by many one-row experts.  A contiguous
                 * static partition therefore concentrates the expensive
                 * two-row tiles on the first workers and leaves the rest of
                 * the team spinning at the implicit barrier.  Cyclic static
                 * assignment spreads those heavier tiles over the physical
                 * cores while retaining deterministic ownership and avoiding
                 * the queue/locking cost of OpenMP dynamic scheduling.  Task
                 * order cannot affect arithmetic because every task owns a
                 * disjoint output row and N chunk. Dense row bundles use the
                 * cache-sharing chunk computed above, not one-task striping.
                 */
#pragma omp for schedule(static, workshare_chunk) nowait
                for (long long global_task = 0;
                     global_task <
                         static_cast<long long>(total_full_k_tasks);
                     ++global_task)
                {
                    const size_t task = static_cast<size_t>(global_task);
                    const auto projection_it = std::lower_bound(
                        full_k_task_ends.begin(),
                        full_k_task_ends.begin() + num_descs,
                        task + 1u);
                    const int projection = static_cast<int>(
                        projection_it - full_k_task_ends.begin());
                    const size_t prior_tasks = projection == 0
                        ? 0u
                        : full_k_task_ends[
                              static_cast<size_t>(projection - 1)];
                    const size_t local_task = task - prior_tasks;
                    const auto &descriptor = descs[projection];
                    const auto &packed = *descriptor.packed;
                    const auto &plan =
                        plans[static_cast<size_t>(projection)];
                    const int row_width =
                        physical_row_widths[
                            static_cast<size_t>(projection)];
                    const Q8_1Block *projection_input =
                        descriptor.input ? descriptor.input : A_q8_all;
                    const auto execute_row_tile =
                        [&](int first_row,
                            int tile_rows,
                            int chunk_start,
                            int chunk_count,
                            int kb_start,
                            int kb_end)
                    {
                        const Q8_1Block *row_input[4] = {};
                        float *row_output[4] = {};
                        for (int row = 0; row < tile_rows; ++row)
                        {
                            row_input[row] = projection_input +
                                static_cast<size_t>(first_row + row) *
                                    K_blocks;
                            row_output[row] = descriptor.outputRow(first_row + row);
                        }

                        for (int chunk_offset = 0;
                             chunk_offset < chunk_count;
                             ++chunk_offset)
                        {
                            const int chunk = chunk_start + chunk_offset;
                            const int n_start = chunk * 64;
                            const int valid_columns =
                                std::min(64, packed.N - n_start);
                            alignas(64) float tails[4][64];
                            float *destination[4] = {};
                            for (int row = 0; row < tile_rows; ++row)
                            {
                                destination[row] = valid_columns == 64
                                    ? row_output[row] + n_start
                                    : tails[row];
                                if (valid_columns < 64)
                                {
                                    // A later cache segment continues the same
                                    // row. Only its logical columns are public;
                                    // padding stays initialized private scratch.
                                    std::fill_n(tails[row], 64, 0.0f);
                                    if (kb_start > 0)
                                        std::copy_n(row_output[row] + n_start,
                                                    valid_columns, tails[row]);
                                }
                            }

                            if (use_avx512)
                            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                const __m512i decode_lut =
                                    decode_luts_512[
                                        static_cast<size_t>(projection)].value;
                                if (tile_rows == 4)
                                {
                                    if (packed.usesNibbleLUT())
                                        gemm_4row_native_1z_chunk(
                                            packed,
                                            row_input[0], row_input[1],
                                            row_input[2], row_input[3],
                                            destination[0], destination[1],
                                            destination[2], destination[3],
                                            chunk, kb_start, kb_end, decode_lut,
                                            /*accumulate=*/kb_start > 0);
                                    else
                                        gemm_4row_non_nibble_2z_chunk(
                                            packed,
                                            row_input[0], row_input[1],
                                            row_input[2], row_input[3],
                                            destination[0], destination[1],
                                            destination[2], destination[3],
                                            chunk, kb_start, kb_end,
                                            /*accumulate=*/kb_start > 0);
                                }
                                else if (tile_rows == 3)
                                {
                                    if (packed.usesNibbleLUT())
                                        gemm_3row_native_2z_chunk(
                                            packed,
                                            row_input[0], row_input[1],
                                            row_input[2],
                                            destination[0], destination[1],
                                            destination[2],
                                            chunk, kb_start, kb_end, decode_lut,
                                            /*accumulate=*/kb_start > 0);
                                    else
                                        gemm_3row_non_nibble_2z_chunk(
                                            packed,
                                            row_input[0], row_input[1],
                                            row_input[2],
                                            destination[0], destination[1],
                                            destination[2],
                                            chunk, kb_start, kb_end,
                                            /*accumulate=*/kb_start > 0);
                                }
                                else if (tile_rows == 2)
                                {
                                    if (packed.usesNibbleLUT())
                                        gemm_2row_native_chunk(
                                            packed,
                                            row_input[0], row_input[1],
                                            destination[0], destination[1],
                                            chunk, kb_start, kb_end, decode_lut,
                                            /*accumulate=*/kb_start > 0);
                                    else
                                        gemm_2row_non_nibble_chunk(
                                            packed,
                                            row_input[0], row_input[1],
                                            destination[0], destination[1],
                                            chunk, kb_start, kb_end,
                                            /*accumulate=*/kb_start > 0);
                                }
                                else
                                {
                                    const uint8_t *next_chunk_data = nullptr;
                                    if (chunk_offset + 1 < chunk_count)
                                    {
                                        next_chunk_data = packed.interleavedBase() + packed.blockOffset(chunk + 1, 0);
                                    }
                                    else if (plan.rows == 1 && (task + 1u) < total_full_k_tasks &&
                                             ((task + 1u) % workshare_chunk) != 0u)
                                    {
                                        const size_t next_task = task + 1u;
                                        int np = projection;
                                        while (np + 1 < num_descs && next_task >= full_k_task_ends[static_cast<size_t>(np)])
                                            ++np;
                                        const auto &nplan = plans[static_cast<size_t>(np)];
                                        const auto *npk = descs[np].packed;
                                        if (nplan.rows == 1 && npk &&
                                            npk->encoding == packed.encoding &&
                                            npk->codebook_id == packed.codebook_id &&
                                            npk->interleaved_block_stride == packed.interleaved_block_stride &&
                                            npk->blocks_per_row == packed.blocks_per_row)
                                        {
                                            const size_t nprior = np == 0 ? 0u : full_k_task_ends[static_cast<size_t>(np - 1)];
                                            const int nstride = flatten_auto_m1_full_k ? 1 : nplan.n_block_chunks;
                                            const int nchunk = static_cast<int>(next_task - nprior) * nstride;
                                            if (nchunk < nplan.n_chunks)
                                                next_chunk_data = npk->interleavedBase() + npk->blockOffset(nchunk, 0);
                                        }
                                    }
                                    if (packed.usesNibbleLUT())
                                        gemv_native_quantised_avx512_chunk_native(
                                            packed,
                                            row_input[0],
                                            destination[0],
                                            chunk,
                                            kb_start,
                                            kb_end,
                                            decode_lut,
                                            /*accumulate=*/kb_start > 0,
                                            64,
                                            next_chunk_data);
                                    else
                                        gemv_native_quantised_avx512_chunk_non_nibble(
                                            packed,
                                            row_input[0],
                                            destination[0],
                                            chunk,
                                            kb_start,
                                            kb_end,
                                            /*accumulate=*/kb_start > 0,
                                            64,
                                            -1,
                                            next_chunk_data);
                                }
#endif
                            }
                            else if (tile_rows == 2)
                            {
                                const __m256i decode_lut =
                                    decode_luts_256[
                                        static_cast<size_t>(projection)].value;
                                if (packed.usesNibbleLUT())
                                    gemm_2row_native_chunk_avx2(
                                        packed,
                                        row_input[0], row_input[1],
                                        destination[0], destination[1],
                                        chunk, kb_start, kb_end, decode_lut,
                                        /*accumulate=*/kb_start > 0);
                                else
                                    gemm_2row_non_nibble_chunk_avx2(
                                        packed,
                                        row_input[0], row_input[1],
                                        destination[0], destination[1],
                                        chunk, kb_start, kb_end,
                                        /*accumulate=*/kb_start > 0);
                            }
                            else
                            {
                                const __m256i decode_lut =
                                    decode_luts_256[
                                        static_cast<size_t>(projection)].value;
                                const uint8_t *next_chunk_data = nullptr;
                                if (chunk_offset + 1 < chunk_count)
                                {
                                    next_chunk_data = packed.interleavedBase() + packed.blockOffset(chunk + 1, 0);
                                }
                                else if (plan.rows == 1 && (task + 1u) < total_full_k_tasks &&
                                         ((task + 1u) % workshare_chunk) != 0u)
                                {
                                    const size_t next_task = task + 1u;
                                    int np = projection;
                                    while (np + 1 < num_descs && next_task >= full_k_task_ends[static_cast<size_t>(np)])
                                        ++np;
                                    const auto &nplan = plans[static_cast<size_t>(np)];
                                    const auto *npk = descs[np].packed;
                                    if (nplan.rows == 1 && npk &&
                                        npk->encoding == packed.encoding &&
                                        npk->codebook_id == packed.codebook_id &&
                                        npk->interleaved_block_stride == packed.interleaved_block_stride &&
                                        npk->blocks_per_row == packed.blocks_per_row)
                                    {
                                        const size_t nprior = np == 0 ? 0u : full_k_task_ends[static_cast<size_t>(np - 1)];
                                        const int nstride = flatten_auto_m1_full_k ? 1 : nplan.n_block_chunks;
                                        const int nchunk = static_cast<int>(next_task - nprior) * nstride;
                                        if (nchunk < nplan.n_chunks)
                                            next_chunk_data = npk->interleavedBase() + npk->blockOffset(nchunk, 0);
                                    }
                                }
                                if (packed.usesNibbleLUT())
                                    gemv_avx2_chunk_native(
                                        packed,
                                        row_input[0],
                                        destination[0],
                                        chunk,
                                        kb_start,
                                        kb_end,
                                        decode_lut,
                                        /*accumulate=*/kb_start > 0,
                                        64,
                                        next_chunk_data);
                                else
                                    gemv_avx2_chunk_non_nibble(
                                        packed,
                                        row_input[0],
                                        destination[0],
                                        chunk,
                                        kb_start,
                                        kb_end,
                                        /*accumulate=*/kb_start > 0,
                                        64,
                                        next_chunk_data,
                                        (shared_lut_ptr && row_input[0] == shared_lut_ptr->source) ? shared_lut_ptr : nullptr);
                            }

                            if (valid_columns < 64)
                            {
                                const size_t valid_bytes =
                                    static_cast<size_t>(valid_columns) *
                                    sizeof(float);
                                for (int row = 0; row < tile_rows; ++row)
                                {
                                    std::memcpy(
                                        row_output[row] + n_start,
                                        tails[row],
                                        valid_bytes);
                                }
                            }
                        }
                    };

                    if (plan.rows == 1)
                    {
                        const int block_idx =
                            static_cast<int>(local_task);
                        const int eff_nbc =
                            flatten_auto_m1_full_k ? 1 : plan.n_block_chunks;
                        const int chunk_start =
                            block_idx * eff_nbc;
                        execute_row_tile(
                            0,
                            1,
                            chunk_start,
                            std::min(
                                eff_nbc,
                                plan.n_chunks - chunk_start),
                            0, K_blocks);
                        continue;
                    }

                    switch (plan.verifier_resolution.task_grid)
                    {
                    case VerifierRowsTaskGrid::RowNChunk:
                    {
                        const int chunk = static_cast<int>(
                            local_task / static_cast<size_t>(plan.rows));
                        const int row = static_cast<int>(
                            local_task % static_cast<size_t>(plan.rows));
                        execute_row_tile(row, 1, chunk, 1, 0, K_blocks);
                        break;
                    }
                    case VerifierRowsTaskGrid::NBlockAllRows:
                    {
                        const int block_idx =
                            static_cast<int>(local_task);
                        const int chunk_start =
                            block_idx * plan.n_block_chunks;
                        const int chunk_count = std::min(
                            plan.n_block_chunks,
                            plan.n_chunks - chunk_start);
                        for (int kb_start = 0; kb_start < K_blocks;
                             kb_start += plan.k_blocks_per_tile)
                        {
                            const int kb_end = std::min(
                                kb_start + plan.k_blocks_per_tile, K_blocks);
                            // Complete this cache-resident panel for every row
                            // before advancing K. Each row keeps increasing-K
                            // arithmetic and one N-block owner throughout.
                            for (int first_row = 0;
                                 first_row < plan.rows;
                                 first_row += row_width)
                            {
                                execute_row_tile(
                                    first_row,
                                    std::min(row_width, plan.rows - first_row),
                                    chunk_start, chunk_count, kb_start, kb_end);
                            }
                        }
                        break;
                    }
                    case VerifierRowsTaskGrid::RowTileNBlock:
                    {
                        const int row_tiles =
                            (plan.rows - 1) / row_width + 1;
                        const int block_idx = static_cast<int>(
                            local_task / static_cast<size_t>(row_tiles));
                        const int row_tile = static_cast<int>(
                            local_task % static_cast<size_t>(row_tiles));
                        const int first_row = row_tile * row_width;
                        const int chunk_start =
                            block_idx * plan.n_block_chunks;
                        execute_row_tile(
                            first_row,
                            std::min(row_width, plan.rows - first_row),
                            chunk_start,
                            std::min(
                                plan.n_block_chunks,
                                plan.n_chunks - chunk_start),
                            0, K_blocks);
                        break;
                    }
                    case VerifierRowsTaskGrid::NBlockKTile:
                    case VerifierRowsTaskGrid::RowTileNChunkKTile:
                        /* Validated before the OpenMP region. */
                        __builtin_unreachable();
                    }
                }

                execute_pooled_panels();
                publish_layer_bias();
            };

            OMP_WORKSHARE_REGION_SYNC(execute_layer_full_k);
            return true;
        }

        // The caller publishes one already-admitted bank to every worker.
        // No allocation, TLS owner election, or pointer-publication barrier.
        float *fused_partial_sums_base = partial_storage.data();

        if (all_k_partitioned)
        {
            /*
             * A GPU-aligned expert fixes every projection to the same ordered
             * K-partial arithmetic contract.  The former implementation still
             * scheduled each projection independently, imposing one producer
             * and one reducer barrier per routed matrix.  A layer routinely
             * contains tens of such matrices, so libgomp coordination could
             * cost more than the NativeQuantised work itself.
             *
             * Flatten only independent task ownership here.  Producers retain
             * the exact `[row][N chunk][K tile][64 columns]` layout and the
             * second wave reduces every row in increasing K-tile order through
             * reduceNativeQuantisedKTilePartialsExact().  Consequently the bytes are
             * identical while the complete layer pays two workshare barriers,
             * irrespective of its expert count.
             */
            std::array<size_t, kMaxFusedVerifierProjections>
                producer_task_ends;
            std::array<size_t, kMaxFusedVerifierProjections>
                reduction_task_ends;
            std::array<size_t, kMaxFusedVerifierProjections>
                local_tree_task_ends;
            size_t total_producer_tasks = 0;
            size_t total_reduction_tasks = 0;
            size_t total_local_tree_tasks = 0;
            size_t total_pair_run_tasks = 0;
            size_t total_four_pair_run_tasks = 0;
            bool has_prefill_pair_runs = false;
            bool has_ordered_three_rows = false;
            // A bounded ownership experiment, not a four-row microkernel:
            // Each job repeats at most four adjacent calls of one exact row
            // tile on the same descriptor/N64 panel. The explicit three-row
            // Prefill candidate reuses this same existing occupancy floor;
            // legacy WideRows, Decode/verifier and nonlocal banks are unchanged.
            const auto pair_run_width = [&](int projection, size_t maximum_pairs = 2u) -> size_t
            {
                const auto &descriptor = descs[projection];
                const auto &plan = plans[static_cast<size_t>(projection)];
                return bundle.partial_route == NativeQuantisedFusedPartialRoute::OutputTileLocal &&
                        descriptor.purpose == ProjectionRowsPurpose::Prefill &&
                        descriptor.packed->numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert &&
                        (plan.effective_verifier_schedule == VerifierRowsPolicy::Pairwise ||
                         plan.effective_verifier_schedule == VerifierRowsPolicy::OrderedThreeRows) && plan.rows > 2
                    ? maximum_pairs : 1u;
            };
            for (int projection = 0; projection < num_descs; ++projection)
            {
                const auto &plan = plans[static_cast<size_t>(projection)];
                if (plan.packed_panel)
                {
                    // Pooled panel members (OutputTileLocal bundles only) own
                    // no producer, reducer or local-tree job; their chunk
                    // tasks run in execute_pooled_panels().
                    producer_task_ends[static_cast<size_t>(projection)] = total_producer_tasks;
                    reduction_task_ends[static_cast<size_t>(projection)] = total_reduction_tasks;
                    local_tree_task_ends[static_cast<size_t>(projection)] = total_local_tree_tasks;
                    continue;
                }
                const int row_tile_width =
                    plan.rows == 1 ? 1 : plan.verifier_resolution.physical_row_tile;
                const int row_tiles =
                    (plan.rows - 1) / row_tile_width + 1;
                const size_t projection_producers = plan.rows == 1
                    ? static_cast<size_t>(plan.total_blocks) *
                          static_cast<size_t>(plan.k_tiles)
                    : static_cast<size_t>(row_tiles) *
                          static_cast<size_t>(plan.n_chunks) *
                          static_cast<size_t>(plan.k_tiles);
                total_producer_tasks += projection_producers;
                producer_task_ends[static_cast<size_t>(projection)] =
                    total_producer_tasks;
                total_reduction_tasks +=
                    static_cast<size_t>(plan.rows) *
                    static_cast<size_t>(plan.n_chunks);
                reduction_task_ends[static_cast<size_t>(projection)] =
                    total_reduction_tasks;
                total_local_tree_tasks +=
                    static_cast<size_t>(row_tiles) *
                    static_cast<size_t>(plan.n_chunks);
                local_tree_task_ends[static_cast<size_t>(projection)] =
                    total_local_tree_tasks;
                has_ordered_three_rows = has_ordered_three_rows ||
                    plan.effective_verifier_schedule == VerifierRowsPolicy::OrderedThreeRows;
                const auto run_width = pair_run_width(projection);
                has_prefill_pair_runs = has_prefill_pair_runs || run_width > 1u;
                total_pair_run_tasks +=
                    ((static_cast<size_t>(row_tiles) + run_width - 1u) / run_width) *
                    static_cast<size_t>(plan.n_chunks);
                const size_t four_width = run_width > 1u ? 4u : 1u;
                total_four_pair_run_tasks +=
                    ((static_cast<size_t>(row_tiles) + four_width - 1u) / four_width) *
                    static_cast<size_t>(plan.n_chunks);
            }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            struct alignas(64) AVX512DecodeLut
            {
                __m512i value;
            };
            std::array<AVX512DecodeLut, kMaxFusedVerifierProjections>
                decode_luts_512;
#endif
            struct alignas(32) AVX2DecodeLut
            {
                __m256i value;
            };
            std::array<AVX2DecodeLut, kMaxFusedVerifierProjections>
                decode_luts_256;
            for (int projection = 0; projection < num_descs; ++projection)
            {
                const auto &packed = *descs[projection].packed;
                // Some non-nibble helpers borrow a zero LUT argument. Give
                // every live slot an initialized value, but never clear the
                // unused capacity or change the immutable decoder selection.
                decode_luts_256[static_cast<size_t>(projection)].value = _mm256_setzero_si256();
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                decode_luts_512[static_cast<size_t>(projection)].value = _mm512_setzero_si512();
                if (use_avx512 && packed.usesNibbleLUT())
                {
                    decode_luts_512[static_cast<size_t>(projection)].value =
                        build_decode_lut(packed.codebook_id);
                }
#endif
                if (use_avx2 && packed.usesNibbleLUT())
                {
                    decode_luts_256[static_cast<size_t>(projection)].value =
                        build_decode_lut_avx2_for_codebook(
                            packed.codebook_id);
                }
            }

            const auto execute_partial_tile =
                [&](int projection,
                    int first_row,
                    int tile_rows,
                    int chunk,
                    int k_tile,
                    float *local_partial_sums)
            {
                const auto &descriptor = descs[projection];
                const auto &packed = *descriptor.packed;
                const auto &plan = plans[static_cast<size_t>(projection)];
                const Q8_1Block *projection_input =
                    descriptor.input ? descriptor.input : A_q8_all;
                const int kb_start = orderedKTileBegin(k_tile, plan.k_blocks_per_tile, K_blocks);
                const int kb_end = std::min(
                    kb_start + plan.k_blocks_per_tile,
                    K_blocks);
                float *partial_sums = local_partial_sums
                    ? nullptr
                    : fused_partial_sums_base + plan.partial_sums_offset;
                const auto partial_for_row = [&](int row)
                {
                    if (local_partial_sums)
                    {
                        return local_partial_sums +
                               ((static_cast<size_t>(row - first_row) *
                                     plan.k_tiles +
                                 static_cast<size_t>(k_tile)) *
                                64u);
                    }
                    return partial_sums +
                           (((static_cast<size_t>(row) * plan.n_chunks +
                              static_cast<size_t>(chunk)) *
                                 plan.k_tiles +
                             static_cast<size_t>(k_tile)) *
                            64u);
                };
                const Q8_1Block *row0_q8 = projection_input +
                    static_cast<size_t>(first_row) * K_blocks;
                float *dst0 = partial_for_row(first_row);

                if (tile_rows >= 2)
                {
                    const Q8_1Block *row1_q8 = row0_q8 + K_blocks;
                    float *dst1 = partial_for_row(first_row + 1);
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    if (use_avx512 && tile_rows == 4)
                    {
                        const Q8_1Block *row2_q8 = row1_q8 + K_blocks;
                        const Q8_1Block *row3_q8 = row2_q8 + K_blocks;
                        float *dst2 = partial_for_row(first_row + 2);
                        float *dst3 = partial_for_row(first_row + 3);
                        if (packed.usesNibbleLUT())
                        {
                            gemm_4row_native_1z_chunk(
                                packed,
                                row0_q8,
                                row1_q8,
                                row2_q8,
                                row3_q8,
                                dst0,
                                dst1,
                                dst2,
                                dst3,
                                chunk,
                                kb_start,
                                kb_end,
                                decode_luts_512[
                                    static_cast<size_t>(projection)].value,
                                /*accumulate=*/false);
                        }
                        else
                        {
                            gemm_4row_non_nibble_2z_chunk(
                                packed,
                                row0_q8,
                                row1_q8,
                                row2_q8,
                                row3_q8,
                                dst0,
                                dst1,
                                dst2,
                                dst3,
                                chunk,
                                kb_start,
                                kb_end,
                                /*accumulate=*/false);
                        }
                        return;
                    }
                    if (use_avx512 && tile_rows == 3)
                    {
                        const Q8_1Block *row2_q8 = row1_q8 + K_blocks;
                        float *dst2 = partial_for_row(first_row + 2);
                        if (packed.usesNibbleLUT())
                        {
                            gemm_3row_native_2z_chunk(
                                packed,
                                row0_q8,
                                row1_q8,
                                row2_q8,
                                dst0,
                                dst1,
                                dst2,
                                chunk,
                                kb_start,
                                kb_end,
                                decode_luts_512[
                                    static_cast<size_t>(projection)].value,
                                /*accumulate=*/false);
                        }
                        else
                        {
                            gemm_3row_non_nibble_2z_chunk(
                                packed,
                                row0_q8,
                                row1_q8,
                                row2_q8,
                                dst0,
                                dst1,
                                dst2,
                                chunk,
                                kb_start,
                                kb_end,
                                /*accumulate=*/false);
                        }
                        return;
                    }
                    if (use_avx512)
                    {
                        if (packed.usesNibbleLUT())
                        {
                            gemm_2row_native_chunk(
                                packed,
                                row0_q8,
                                row1_q8,
                                dst0,
                                dst1,
                                chunk,
                                kb_start,
                                kb_end,
                                decode_luts_512[
                                    static_cast<size_t>(projection)].value,
                                /*accumulate=*/false);
                        }
                        else
                        {
                            gemm_2row_non_nibble_chunk(
                                packed,
                                row0_q8,
                                row1_q8,
                                dst0,
                                dst1,
                                chunk,
                                kb_start,
                                kb_end,
                                /*accumulate=*/false);
                        }
                        return;
                    }
#endif
                    if (packed.usesNibbleLUT())
                    {
                        gemm_2row_native_chunk_avx2(
                            packed,
                            row0_q8,
                            row1_q8,
                            dst0,
                            dst1,
                            chunk,
                            kb_start,
                            kb_end,
                            decode_luts_256[
                                static_cast<size_t>(projection)].value,
                            /*accumulate=*/false);
                    }
                    else
                    {
                        gemm_2row_non_nibble_chunk_avx2(
                            packed,
                            row0_q8,
                            row1_q8,
                            dst0,
                            dst1,
                            chunk,
                            kb_start,
                            kb_end,
                            /*accumulate=*/false);
                    }
                    return;
                }

                if (use_avx512)
                {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    if (packed.usesNibbleLUT())
                    {
                        gemv_native_quantised_avx512_chunk_native(
                            packed,
                            row0_q8,
                            dst0,
                            chunk,
                            kb_start,
                            kb_end,
                            decode_luts_512[
                                static_cast<size_t>(projection)].value);
                    }
                    else
                    {
                        gemv_native_quantised_avx512_chunk_non_nibble(
                            packed,
                            row0_q8,
                            dst0,
                            chunk,
                            kb_start,
                            kb_end);
                    }
#endif
                }
                else if (packed.usesNibbleLUT())
                {
                    gemv_avx2_chunk_native(
                        packed,
                        row0_q8,
                        dst0,
                        chunk,
                        kb_start,
                        kb_end,
                        decode_luts_256[
                            static_cast<size_t>(projection)].value);
                }
                else
                {
                    gemv_avx2_chunk_non_nibble(
                        packed,
                        row0_q8,
                        dst0,
                        chunk,
                        kb_start,
                        kb_end);
                }
            };

            if (use_layer_local_ordered_tree)
            {
                /*
                 * Once the layer exposes at least one independent output tile
                 * per worker, K-parallel producer tasks no longer buy useful
                 * occupancy.  Let one worker produce all fixed K partitions
                 * for its output tile and reduce them immediately.  Partials
                 * retain the exact global layout and increasing reduction
                 * order, but remain cache-hot and require no producer/reducer
                 * barrier or cross-core ownership transfer.
                 */
                // Keep at least four jobs per actual worker before grouping;
                // a single wave is too fragile for skewed experts and odd tails.
                // The original plan and all K-partition arithmetic stay
                // intact; only this invocation's independent job ownership changes.
                const size_t maximum_pair_run = detail::selectSamePanelPrefillPairRunWidth(
                    has_prefill_pair_runs, total_pair_run_tasks, total_four_pair_run_tasks, num_threads);
                const bool use_pair_runs = maximum_pair_run > 1u;
                if (use_pair_runs)
                {
                    total_local_tree_tasks = 0;
                    for (int projection = 0; projection < num_descs; ++projection)
                    {
                        const auto &plan = plans[static_cast<size_t>(projection)];
                        if (plan.packed_panel)
                        {
                            local_tree_task_ends[static_cast<size_t>(projection)] = total_local_tree_tasks;
                            continue;
                        }
                        const int row_width = plan.rows == 1 ? 1 : plan.verifier_resolution.physical_row_tile;
                        const auto row_tiles = static_cast<size_t>((plan.rows - 1) / row_width + 1);
                        const auto run_width = pair_run_width(projection, maximum_pair_run);
                        total_local_tree_tasks += ((row_tiles + run_width - 1u) / run_width) *
                            static_cast<size_t>(plan.n_chunks);
                        local_tree_task_ends[static_cast<size_t>(projection)] = total_local_tree_tasks;
                    }
                }
                const bool panel_blocks=effective_ownership==FusedOutputJobOwnership::PanelBlocks;
                uint64_t maximum_job_working_set=0;
                if(job_ownership==FusedOutputJobOwnership::Auto && panel_blocks)
                    for(int projection=0;projection<num_descs;++projection) {
                        const auto& plan=plans[static_cast<size_t>(projection)];
                        if(plan.packed_panel)continue; // No tile job; its panel tasks are not block-owned.
                        const auto run_width=use_pair_runs?pair_run_width(projection,maximum_pair_run):1u;
                        maximum_job_working_set=std::max(maximum_job_working_set,detail::outputJobWorkingSetEstimate(
                            descs[projection].packed->preparedFootprint(),static_cast<size_t>(plan.rows),
                            static_cast<size_t>(plan.rows==1?1:plan.verifier_resolution.physical_row_tile),run_width,
                            static_cast<size_t>(K_blocks),static_cast<size_t>(plan.k_tiles)));
                    }
                // Current retains balanced OrderedThreeRows and original cyclic
                // Pairwise IDs. An independently validated diagnostic may assign
                // these SAME jobs contiguously without altering any row policy.
                if(total_local_tree_tasks>static_cast<size_t>(std::numeric_limits<long long>::max()))
                    throw std::overflow_error("CPU local output job count exceeds its original signed workshare index");
                bool all_m1_local_decode = (total_local_tree_tasks > 0u);
                for (int projection = 0; projection < num_descs && all_m1_local_decode; ++projection)
                {
                    const auto &plan = plans[static_cast<size_t>(projection)];
                    if (!plan.packed_panel && plan.rows != 1)
                        all_m1_local_decode = false;
                }
                const bool contiguous_m1_decode =
                    all_m1_local_decode && job_ownership == FusedOutputJobOwnership::Auto && !panel_blocks;
                const long long static_chunk = detail::selectOrderedThreeRowStaticChunk(
                    has_ordered_three_rows || contiguous_m1_decode ||
                        (job_ownership!=FusedOutputJobOwnership::Auto && effective_ownership!=FusedOutputJobOwnership::Current),
                    total_local_tree_tasks, num_threads);
                const auto publish_ownership=[&](int actual_workers,size_t actual_chunk,const detail::AutoPanelBlockChoice& cache_choice,
                    FusedOutputJobOwnership actual_effective,detail::AutoOutputJobDomain actual_reason) {
                if ((actual_effective != FusedOutputJobOwnership::Current ||
                     (job_ownership==FusedOutputJobOwnership::Auto && auto_domain==detail::AutoOutputJobDomain::Eligible)) &&
                    (!omp_in_parallel() || omp_get_thread_num() == 0) &&
                    PerfStatsCollector::isRecordFamilyEnabled("kernel","cpu_native_quantised_fused_job_ownership"))
                {
                    // Bundle ownership is independent of per-member arithmetic.
                    // Preserve original labels only when they really are uniform;
                    // the existing projection records own mixed/decode policy proof.
                    const auto& first=plans.front();
                    bool uniform_grouped=first.rows>1;
                    for(const auto& member:plans)
                        uniform_grouped=uniform_grouped && member.rows>1 &&
                            member.effective_verifier_schedule==first.effective_verifier_schedule &&
                            member.verifier_resolution.physical_row_tile==first.verifier_resolution.physical_row_tile;
                    PerfStatsCollector::Tags tags{{"requested_ownership",fusedOutputJobOwnershipName(job_ownership)},
                        {"effective_ownership",fusedOutputJobOwnershipName(actual_effective)},{"purpose","prefill"},
                        {"single_tile_order",actual_effective==FusedOutputJobOwnership::PanelBlocks?"panel_major":"row_major"},
                        {"grouped_tile_order","panel_major"},
                        {"row_policy_scope",uniform_grouped?"uniform_grouped":"preserved_per_descriptor"},
                        {"jobs",std::to_string(total_local_tree_tasks)},
                        {"partition_rule",actual_effective==FusedOutputJobOwnership::PanelBlocks?"block_cyclic":
                            actual_effective==FusedOutputJobOwnership::Current?"current":"equal_job_chunks"},
                        {"selection_reason",job_ownership==FusedOutputJobOwnership::Auto?detail::autoOutputJobDomainName(actual_reason):"explicit"},
                        {"workers",std::to_string(actual_workers)},{"descriptors",std::to_string(num_descs)},
                        {"k",std::to_string(K_blocks*Q8_1Block::BLOCK_SIZE)}};
                    tags.emplace("static_chunk",std::to_string(actual_chunk));
                    if(job_ownership==FusedOutputJobOwnership::Auto) {
                        tags.emplace("job_working_set_estimate",std::to_string(cache_choice.job_working_set));
                        tags.emplace("l2_budget",std::to_string(cache_choice.l2_budget));
                        tags.emplace("measured_cap","4");
                        tags.emplace("work_cap",std::to_string(cache_choice.work_cap));
                        tags.emplace("cache_cap",std::to_string(cache_choice.cache_cap));
                    }
                    if(uniform_grouped) {
                        tags.emplace("effective_verifier_policy",verifierRowsPolicyName(first.effective_verifier_schedule));
                        tags.emplace("physical_row_tile",std::to_string(first.verifier_resolution.physical_row_tile));
                    }
                    PerfStatsCollector::addCounter("kernel","cpu_native_quantised_fused_job_ownership",
                        1.0,"gemm","cpu",std::move(tags));
                }
                };
                if(!panel_blocks)publish_ownership(num_threads,static_cast<size_t>(static_chunk),{},effective_ownership,auto_domain);
                const avx2_cache_plan::Activation4BitLutAVX2 *shared_lut_ptr = nullptr;
#if defined(__AVX2__)
                const Q8_1Block *const lut_src = A_q8_all ? A_q8_all : (num_descs > 0 ? descs[0].input : nullptr);
                if (!use_avx512 && lut_src != nullptr && K_blocks > 0 &&
                    K_blocks <= avx2_cache_plan::Activation4BitLutAVX2::kMaxBlocks)
                {
                    bool any_q6 = false, any_q5k = false;
                    for (int p_idx = 0; p_idx < num_descs; ++p_idx)
                    {
                        if (plans[static_cast<size_t>(p_idx)].rows != 1)
                            continue;
                        const auto *pk = descs[p_idx].packed;
                        if (!pk)
                            continue;
                        if (pk->usesQ6KNativeDualScale())
                            any_q6 = true;
                        else if (pk->usesCompactMultiScale() && (pk->codebook_id == 7 || pk->codebook_id == 9))
                            any_q5k = true;
                    }
                    if (any_q6 || any_q5k)
                    {
                        thread_local std::unique_ptr<avx2_cache_plan::Activation4BitLutAVX2> tl_shared_lut;
                        if (!tl_shared_lut)
                            tl_shared_lut = std::make_unique<avx2_cache_plan::Activation4BitLutAVX2>();
                        avx2_cache_plan::buildActivation4BitLutAVX2(
                            lut_src, K_blocks, any_q6, *tl_shared_lut,
                            [](uint16_t d) noexcept { return nativeQuantisedFP16ScaleToFP32(d); });
                        shared_lut_ptr = tl_shared_lut.get();
                    }
                }
#endif
                // One worker invocation owns the large task-local frame. Keep
                // the physical job body directly in this loop: a per-job lambda
                // was outlined with repeated stack probes/frame setup.
                auto execute_layer_local_ordered_tree = [&]()
                {
                    const int worker=omp_get_thread_num(),workers=omp_get_num_threads();
                    auto actual_chunk=static_cast<size_t>(static_chunk);
                    auto worker_effective=effective_ownership;
                    auto worker_reason=auto_domain;
                    detail::AutoPanelBlockChoice cache_choice{};
                    if(panel_blocks && total_local_tree_tasks>0) {
                        if(job_ownership==FusedOutputJobOwnership::Auto) {
                            cache_choice=detail::autoPanelBlockChoice(total_local_tree_tasks,workers,
                                maximum_job_working_set,CPUExecutionGeometry::local().cache);
                            if(cache_choice.chunk>=2)actual_chunk=cache_choice.chunk;
                            else {
                                worker_effective=FusedOutputJobOwnership::Current;
                                worker_reason=cache_choice.work_cap<2?detail::AutoOutputJobDomain::InsufficientWork:
                                    detail::AutoOutputJobDomain::InsufficientCache;
                            }
                        } else actual_chunk=detail::panelBlockJobChunk(total_local_tree_tasks,workers);
                        publish_ownership(workers,actual_chunk,cache_choice,worker_effective,worker_reason);
                    } else if (contiguous_m1_decode && workers > 0) {
                        const auto team = static_cast<size_t>(workers);
                        actual_chunk = total_local_tree_tasks / team + (total_local_tree_tasks % team != 0u);
                    }
                    const bool worker_panel_blocks=worker_effective==FusedOutputJobOwnership::PanelBlocks;
                    const auto range=detail::staticFusedOutputWorkerRange(total_local_tree_tasks,actual_chunk,worker,workers);
                    for(size_t block_begin=range.first;block_begin<range.end;) {
                        const size_t block_end=block_begin+std::min(range.block_width,range.end-block_begin);
                        for(size_t task=block_begin;task<block_end;++task) {
                        const auto projection_it = std::lower_bound(
                            local_tree_task_ends.begin(),
                            local_tree_task_ends.begin() + num_descs,
                            task + 1u);
                        const int projection = static_cast<int>(
                            projection_it - local_tree_task_ends.begin());
                        const size_t prior_tasks = projection == 0
                            ? 0u
                            : local_tree_task_ends[
                                  static_cast<size_t>(projection - 1)];
                        const size_t local_task = task - prior_tasks;
                        const auto &descriptor = descs[projection];
                        const auto &plan =
                            plans[static_cast<size_t>(projection)];
                        const int row_tile_width =
                            plan.rows == 1 ? 1 : plan.verifier_resolution.physical_row_tile;
                        const size_t run_width = use_pair_runs ? pair_run_width(projection, maximum_pair_run) : 1u;
                        const int row_tiles = (plan.rows - 1) / row_tile_width + 1;
                        const auto row_runs = (static_cast<size_t>(row_tiles) + run_width - 1u) / run_width;
                        // PanelBlocks permutes only the existing 2D job enumeration.
                        // Current/Contiguous retain the original single-tile order;
                        // no tile, grouping or fixed K operation changes.
                        const bool panel_major = run_width > 1u || worker_panel_blocks;
                        const int chunk = static_cast<int>(panel_major
                            ? local_task / row_runs
                            : local_task % static_cast<size_t>(plan.n_chunks));
                        const int first_tile = static_cast<int>(panel_major
                            ? (local_task % row_runs) * run_width
                            : local_task / static_cast<size_t>(plan.n_chunks));
                        const int last_tile = std::min(row_tiles, first_tile + static_cast<int>(run_width));
                        const auto resolve_next_chunk_data =
                            [&](const CPUNativeQuantisedPackedWeights &cur_packed) noexcept -> const uint8_t * {
                            if (plan.rows != 1)
                                return nullptr;
                            size_t next_task = total_local_tree_tasks;
                            if (task + 1u < block_end)
                                next_task = task + 1u;
                            else if (range.block_stride < range.end - block_begin)
                                next_task = block_begin + range.block_stride;
                            if (next_task >= total_local_tree_tasks)
                                return nullptr;
                            int next_proj = projection;
                            while (next_proj + 1 < num_descs &&
                                   next_task >= local_tree_task_ends[static_cast<size_t>(next_proj)])
                                ++next_proj;
                            const auto &nplan = plans[static_cast<size_t>(next_proj)];
                            const auto *npk = descs[next_proj].packed;
                            if (nplan.packed_panel || nplan.rows != 1 || !npk ||
                                npk->encoding != cur_packed.encoding ||
                                npk->codebook_id != cur_packed.codebook_id ||
                                npk->interleaved_block_stride != cur_packed.interleaved_block_stride ||
                                npk->blocks_per_row != cur_packed.blocks_per_row)
                                return nullptr;
                            const size_t nprior =
                                next_proj == 0 ? 0u : local_tree_task_ends[static_cast<size_t>(next_proj - 1)];
                            const int nchunk = static_cast<int>(next_task - nprior);
                            if (nchunk < 0 || nchunk >= nplan.n_chunks)
                                return nullptr;
                            return npk->interleavedBase() + npk->blockOffset(nchunk, 0);
                        };
                        for (int row_tile = first_tile; row_tile < last_tile; ++row_tile)
                        {
                            const int first_row = row_tile * row_tile_width;
                            const int tile_rows = std::min(
                                row_tile_width, plan.rows - first_row);

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                            /*
                             * Sparse routes overwhelmingly own one or two rows.
                             * Each complete ordered K tree fits in AVX-512
                             * registers, or in one task-local partition consumed
                             * immediately, so avoid materializing sixteen partial
                             * planes. Two-row kernels retain shared weight decode;
                             * Three-row WideRows has its own six-chain
                             * kernel below; other wider tiles retain the common
                             * partial path until independent economy admission.
                             */
                            const auto &packed = *descriptor.packed;
                            // Dispatch from the resolved physical policy so explicit
                            // and measured Auto choices execute the same kernel.
                            // A true three-row tail owns exactly these same original
                            // addresses, partitions and N64 panel, with no row replay.
                            if (tile_rows == 3 && use_avx512 && packed.usesNibbleLUT() &&
                                packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert &&
                                (plan.effective_verifier_schedule == VerifierRowsPolicy::WideRows ||
                                 plan.effective_verifier_schedule == VerifierRowsPolicy::OrderedThreeRows))
                            {
                                const Q8_1Block *input = descriptor.input ? descriptor.input : A_q8_all;
                                const int n_start = chunk * 64;
                                const int columns = std::min(64, descriptor.N - n_start);
                                alignas(64) float tails[3][64];
                                const auto destination = [&](int row_offset) {
                                    return columns == 64 ? descriptor.outputRow(first_row + row_offset) + n_start
                                        : tails[row_offset];
                                };
                                dispatch_3row_native_avx512_ordered_partitions(packed,
                                    input + static_cast<size_t>(first_row) * K_blocks,
                                    input + static_cast<size_t>(first_row + 1) * K_blocks,
                                    input + static_cast<size_t>(first_row + 2) * K_blocks,
                                    destination(0), destination(1), destination(2), chunk,
                                    K_blocks, plan.k_tiles, plan.k_blocks_per_tile,
                                    decode_luts_512[static_cast<size_t>(projection)].value);
                                if (columns != 64)
                                    for (int row_offset = 0; row_offset < 3; ++row_offset)
                                        std::memcpy(descriptor.outputRow(first_row + row_offset) + n_start,
                                            tails[row_offset], static_cast<size_t>(columns) * sizeof(float));
                                continue;
                            }
                            if (tile_rows <= 2 && use_avx512 &&
                                packed.numerical_policy ==
                                    CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            {
                                const Q8_1Block *projection_input =
                                    descriptor.input
                                        ? descriptor.input
                                        : A_q8_all;
                                const int n_start = chunk * 64;
                                const int n_columns = std::min(
                                    64, descriptor.N - n_start);
                                alignas(64) float tails[2][64];
                                const auto destination_for = [&](int row_offset)
                                {
                                    const int row = first_row + row_offset;
                                    return n_columns == 64
                                        ? descriptor.outputRow(row) + n_start
                                        : tails[row_offset];
                                };
                                if (tile_rows == 2)
                                {
                                    const Q8_1Block *row0 = projection_input +
                                        static_cast<size_t>(first_row) * K_blocks;
                                    const Q8_1Block *row1 = projection_input +
                                        static_cast<size_t>(first_row + 1) *
                                            K_blocks;
                                    const bool one_block_partitions =
                                        MoEProjectionNumericalContract::
                                            oneNativeQuantisedBlockPerOrderedPartition(
                                                K_blocks *
                                                MoEProjectionNumericalContract::
                                                    native_quantised_values_per_block);
                                    if (one_block_partitions)
                                    {
                                        gemmTwoRowsAVX512OrderedPartitions(
                                            packed,
                                            row0,
                                            row1,
                                            destination_for(0),
                                            destination_for(1),
                                            chunk,
                                            K_blocks,
                                            plan.k_tiles,
                                            plan.k_blocks_per_tile,
                                            decode_luts_512[
                                                static_cast<size_t>(projection)]
                                                    .value);
                                    }
                                    else if (packed.usesNibbleLUT())
                                    {
                                        // Decoder and asymmetry are immutable prepared
                                        // policy. The existing bounded two-row kernel
                                        // owns their exact per-block publication and
                                        // ordered K fold for every nibble encoding,
                                        // including Q4_K/Q4_1 and non-linear IQ4.
                                        // The generic 64-column kernel keeps enough
                                        // simultaneous FP/INT vectors to spill live
                                        // accumulators in optimized builds. The
                                        // existing two-segment tile bounds that live
                                        // state without changing any arithmetic.
                                        dispatch_2row_native_avx512_ordered_partitions(
                                            packed,
                                            row0,
                                            row1,
                                            destination_for(0),
                                            destination_for(1),
                                            chunk,
                                            K_blocks,
                                            plan.k_tiles,
                                            plan.k_blocks_per_tile,
                                            decode_luts_512[
                                                static_cast<size_t>(projection)]
                                                    .value);
                                    }
                                    else if (packed.usesSignedInt8SingleScale())
                                    {
                                        gemmTwoRowsSignedQ8AVX512OrderedPartitions(
                                            packed,
                                            row0,
                                            row1,
                                            destination_for(0),
                                            destination_for(1),
                                            chunk,
                                            K_blocks,
                                            plan.k_tiles,
                                            plan.k_blocks_per_tile);
                                    }
                                    else
                                    {
                                        gemmTwoRowsAVX512OrderedPartitions(
                                            packed,
                                            row0,
                                            row1,
                                            destination_for(0),
                                            destination_for(1),
                                            chunk,
                                            K_blocks,
                                            plan.k_tiles,
                                            plan.k_blocks_per_tile,
                                            decode_luts_512[
                                                static_cast<size_t>(projection)]
                                                    .value);
                                    }
                                }
                                else
                                {
                                    const uint8_t *const next_chunk_data = resolve_next_chunk_data(packed);
                                    const bool one_block_partitions =
                                        MoEProjectionNumericalContract::
                                            oneNativeQuantisedBlockPerOrderedPartition(
                                                K_blocks *
                                                MoEProjectionNumericalContract::
                                                    native_quantised_values_per_block);
                                    if (one_block_partitions)
                                    {
                                        if (packed.usesNibbleLUT())
                                        {
                                            gemv_native_quantised_avx512_chunk_native(
                                                packed,
                                                projection_input +
                                                    static_cast<size_t>(first_row) *
                                                        K_blocks,
                                                destination_for(0),
                                                chunk,
                                                0,
                                                K_blocks,
                                                decode_luts_512[
                                                    static_cast<size_t>(projection)]
                                                        .value,
                                                /*accumulate=*/false,
                                                64,
                                                next_chunk_data);
                                        }
                                        else
                                        {
                                            gemv_native_quantised_avx512_chunk_non_nibble(
                                                packed,
                                                projection_input +
                                                    static_cast<size_t>(first_row) *
                                                        K_blocks,
                                                destination_for(0),
                                                chunk,
                                                0,
                                                K_blocks,
                                                /*accumulate=*/false,
                                                64,
                                                -1,
                                                next_chunk_data);
                                        }
                                    }
                                    else if (packed.usesNibbleLUT())
                                    {
                                        dispatch_native_avx512_ordered_partitions(
                                            packed,
                                            projection_input +
                                                static_cast<size_t>(first_row) *
                                                    K_blocks,
                                            destination_for(0),
                                            chunk,
                                            K_blocks,
                                            plan.k_tiles,
                                            plan.k_blocks_per_tile,
                                            decode_luts_512[
                                                static_cast<size_t>(projection)]
                                                    .value,
                                            next_chunk_data);
                                    }
                                    else
                                    {
                                        gemvNonNibbleAVX512OrderedPartitions(
                                            packed,
                                            projection_input +
                                                static_cast<size_t>(first_row) *
                                                    K_blocks,
                                            destination_for(0),
                                            chunk,
                                            K_blocks,
                                            plan.k_tiles,
                                            plan.k_blocks_per_tile,
                                            next_chunk_data);
                                    }
                                }
                                if (n_columns != 64)
                                {
                                    for (int row_offset = 0;
                                         row_offset < tile_rows;
                                         ++row_offset)
                                    {
                                        const int row = first_row + row_offset;
                                        std::memcpy(
                                            descriptor.outputRow(row) + n_start,
                                            tails[row_offset],
                                            static_cast<size_t>(n_columns) *
                                                sizeof(float));
                                    }
                                }
                                continue;
                            }
#endif

                            /*
                             * AVX2 has only sixteen vector registers, so its exact
                             * tree uses one short task-local partition at a time.
                             * The partition is folded immediately and never crosses
                             * a worker boundary; both rows still share weight decode.
                             */
                            const auto &packed_avx2 = *descriptor.packed;
                            if (tile_rows <= 2 && use_avx2 &&
                                packed_avx2.numerical_policy ==
                                    CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            {
                                const Q8_1Block *projection_input =
                                    descriptor.input
                                        ? descriptor.input
                                        : A_q8_all;
                                const int n_start = chunk * 64;
                                const int n_columns = std::min(
                                    64, descriptor.N - n_start);
                                alignas(32) float tails[2][64];
                                const auto destination_for = [&](int row_offset)
                                {
                                    const int row = first_row + row_offset;
                                    return n_columns == 64
                                        ? descriptor.outputRow(row) + n_start
                                        : tails[row_offset];
                                };
                                const Q8_1Block *row0 = projection_input +
                                    static_cast<size_t>(first_row) * K_blocks;
                                if (tile_rows == 2)
                                {
                                    gemmTwoRowsAVX2OrderedPartitions(
                                        packed_avx2,
                                        row0,
                                        row0 + K_blocks,
                                        destination_for(0),
                                        destination_for(1),
                                        chunk,
                                        K_blocks,
                                        plan.k_tiles,
                                        plan.k_blocks_per_tile,
                                        decode_luts_256[
                                            static_cast<size_t>(projection)].value);
                                }
                                else
                                {
                                    const uint8_t *const next_chunk_data =
                                        resolve_next_chunk_data(packed_avx2);
                                    gemvAVX2OrderedPartitions(
                                        packed_avx2,
                                        row0,
                                        destination_for(0),
                                        chunk,
                                        K_blocks,
                                        plan.k_tiles,
                                        plan.k_blocks_per_tile,
                                        decode_luts_256[
                                            static_cast<size_t>(projection)].value,
                                        next_chunk_data,
                                        (shared_lut_ptr && row0 == shared_lut_ptr->source) ? shared_lut_ptr : nullptr);
                                }
                                if (n_columns != 64)
                                {
                                    for (int row_offset = 0;
                                         row_offset < tile_rows;
                                         ++row_offset)
                                    {
                                        const int row = first_row + row_offset;
                                        std::memcpy(
                                            descriptor.outputRow(row) + n_start,
                                            tails[row_offset],
                                            static_cast<size_t>(n_columns) *
                                                sizeof(float));
                                    }
                                }
                                continue;
                            }

                            alignas(64) float stack_partial_sums[
                                4 * MoEProjectionNumericalContract::
                                        ordered_k_partitions *
                                64];
                            float *local_partial_sums =
                                bundle.partial_route == NativeQuantisedFusedPartialRoute::OutputTileWorkspace
                                ? partial_storage.data() + static_cast<size_t>(omp_get_thread_num()) *
                                    bundle.worker_partial_stride
                                : stack_partial_sums;

                            for (int k_tile = 0;
                                 k_tile < plan.k_tiles;
                                 ++k_tile)
                            {
                                execute_partial_tile(
                                    projection,
                                    first_row,
                                    tile_rows,
                                    chunk,
                                    k_tile,
                                    local_partial_sums);
                            }

                            const int n_start = chunk * 64;
                            const int n_columns = std::min(
                                64, descriptor.N - n_start);
                            for (int row_offset = 0;
                                 row_offset < tile_rows;
                                 ++row_offset)
                            {
                                const int row = first_row + row_offset;
                                const float *base = local_partial_sums +
                                    static_cast<size_t>(row_offset) *
                                        plan.k_tiles * 64u;
                                reduceNativeQuantisedKTilePartialsExact(
                                    base,
                                    descriptor.outputRow(row) + n_start,
                                    n_columns,
                                    plan.k_tiles,
                                    use_avx512, descriptor.packed->numerical_policy);
                            }
                        }
                        }
                        // Advance from the original chunk START, never its end.
                        if(range.block_stride>=range.end-block_begin)break;
                        block_begin+=range.block_stride;
                    }
                    execute_pooled_panels();
                    // Empty workers retain the original bias and completion edges.
                    publish_layer_bias();
                };

                OMP_WORKSHARE_REGION_SYNC(execute_layer_local_ordered_tree);
                return true;
            }

            auto execute_layer_k_partitioned = [&]()
            {
#pragma omp for schedule(static, 1)
                for (long long global_task = 0;
                     global_task <
                         static_cast<long long>(total_producer_tasks);
                     ++global_task)
                {
                    const size_t task = static_cast<size_t>(global_task);
                    const auto projection_it = std::lower_bound(
                        producer_task_ends.begin(),
                        producer_task_ends.begin() + num_descs,
                        task + 1u);
                    const int projection = static_cast<int>(
                        projection_it - producer_task_ends.begin());
                    const size_t prior_tasks = projection == 0
                        ? 0u
                        : producer_task_ends[
                              static_cast<size_t>(projection - 1)];
                    const size_t local_task = task - prior_tasks;
                    const auto &plan =
                        plans[static_cast<size_t>(projection)];

                    if (plan.rows == 1)
                    {
                        const int k_tile = static_cast<int>(
                            local_task % static_cast<size_t>(plan.k_tiles));
                        const int block = static_cast<int>(
                            local_task / static_cast<size_t>(plan.k_tiles));
                        const int chunk_start = block * plan.n_block_chunks;
                        const int chunk_count = std::min(
                            plan.n_block_chunks,
                            plan.n_chunks - chunk_start);
                        for (int offset = 0; offset < chunk_count; ++offset)
                        {
                            execute_partial_tile(
                                projection,
                                /*first_row=*/0,
                                /*tile_rows=*/1,
                                chunk_start + offset,
                                k_tile,
                                /*local_partial_sums=*/nullptr);
                        }
                        continue;
                    }

                    const int k_tile = static_cast<int>(
                        local_task % static_cast<size_t>(plan.k_tiles));
                    const size_t chunk_and_row_tile =
                        local_task / static_cast<size_t>(plan.k_tiles);
                    const int chunk = static_cast<int>(
                        chunk_and_row_tile %
                        static_cast<size_t>(plan.n_chunks));
                    const int row_tile = static_cast<int>(
                        chunk_and_row_tile /
                        static_cast<size_t>(plan.n_chunks));
                    const int row_tile_width =
                        plan.verifier_resolution.physical_row_tile;
                    const int first_row = row_tile * row_tile_width;
                    execute_partial_tile(
                        projection,
                        first_row,
                        std::min(row_tile_width, plan.rows - first_row),
                        chunk,
                        k_tile,
                        /*local_partial_sums=*/nullptr);
                }

#pragma omp for schedule(static) nowait
                for (long long global_task = 0;
                     global_task <
                         static_cast<long long>(total_reduction_tasks);
                     ++global_task)
                {
                    const size_t task = static_cast<size_t>(global_task);
                    const auto projection_it = std::lower_bound(
                        reduction_task_ends.begin(),
                        reduction_task_ends.begin() + num_descs,
                        task + 1u);
                    const int projection = static_cast<int>(
                        projection_it - reduction_task_ends.begin());
                    const size_t prior_tasks = projection == 0
                        ? 0u
                        : reduction_task_ends[
                              static_cast<size_t>(projection - 1)];
                    const size_t local_task = task - prior_tasks;
                    const auto &descriptor = descs[projection];
                    const auto &plan =
                        plans[static_cast<size_t>(projection)];
                    const int chunk = static_cast<int>(
                        local_task % static_cast<size_t>(plan.n_chunks));
                    const int row = static_cast<int>(
                        local_task / static_cast<size_t>(plan.n_chunks));
                    const int n_start = chunk * 64;
                    const int n_columns = std::min(
                        64, descriptor.N - n_start);
                    const float *base = fused_partial_sums_base +
                        plan.partial_sums_offset +
                        (static_cast<size_t>(row) * plan.n_chunks + chunk) *
                            plan.k_tiles * 64u;
                    reduceNativeQuantisedKTilePartialsExact(
                        base,
                        descriptor.outputRow(row) + n_start,
                        n_columns,
                        plan.k_tiles,
                        use_avx512, descriptor.packed->numerical_policy);
                }

                publish_layer_bias();
            };

            OMP_WORKSHARE_REGION_SYNC(execute_layer_k_partitioned);
            return true;
        }

        auto do_fused_rows = [&]()
        {
            for (int p = 0; p < num_descs; ++p)
            {
                const auto &d = descs[p];
                const auto &packed = *d.packed;
                const Q8_1Block *projection_input =
                    d.input ? d.input : A_q8_all;
                const int N = packed.N;
                auto &plan = plans[static_cast<size_t>(p)];
                const int N_chunks = plan.n_chunks;
                const int n_block_chunks = plan.n_block_chunks;
                const int total_blocks = plan.total_blocks;
                const int projection_rows = plan.rows;

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                const __m512i decode_lut_512 =
                    (use_avx512 && packed.usesNibbleLUT())
                        ? build_decode_lut(packed.codebook_id)
                        : _mm512_setzero_si512();
#endif
                const __m256i decode_lut_256 =
                    (use_avx2 && packed.usesNibbleLUT())
                        ? build_decode_lut_avx2_for_codebook(packed.codebook_id)
                        : _mm256_setzero_si256();

                if (projection_rows == 1 &&
                    nativeQuantisedUsesKPartitions(plan.k_tiles))
                {
                    /*
                     * The fused M=1 path must expose the same forceable
                     * N-block candidates as ordinary decode even when the
                     * frozen arithmetic contract uses K-partials. Each task
                     * owns one `(N block, K tile)` rectangle and writes the
                     * ordinary `[N chunk][K tile][64]` layout. The following
                     * reduction therefore has byte-for-byte the same inputs
                     * and increasing tile order as gemv_native_quantised_preq().
                     */
                    const int k_tiles = plan.k_tiles;
                    const int k_blocks_per_tile = plan.k_blocks_per_tile;
                    float *partial_sums =
                        fused_partial_sums_base + plan.partial_sums_offset;
                    const int total_tasks = total_blocks * k_tiles;
#pragma omp for schedule(static)
                    for (int task = 0; task < total_tasks; ++task)
                    {
                        const int block_idx = task / k_tiles;
                        const int kt = task % k_tiles;
                        const int chunk_start = block_idx * n_block_chunks;
                        const int chunk_count = std::min(
                            n_block_chunks, N_chunks - chunk_start);
                        const int kb_start = orderedKTileBegin(kt, k_blocks_per_tile, K_blocks);
                        const int kb_end = std::min(
                            kb_start + k_blocks_per_tile, K_blocks);
                        for (int offset = 0; offset < chunk_count; ++offset)
                        {
                            const int chunk = chunk_start + offset;
                            float *destination =
                                partial_sums +
                                (static_cast<size_t>(chunk) * k_tiles + kt) *
                                    64;
                            if (use_avx512)
                            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                if (packed.usesNibbleLUT())
                                    gemv_native_quantised_avx512_chunk_native(
                                        packed,
                                        projection_input,
                                        destination,
                                        chunk,
                                        kb_start,
                                        kb_end,
                                        decode_lut_512);
                                else
                                    gemv_native_quantised_avx512_chunk_non_nibble(
                                        packed,
                                        projection_input,
                                        destination,
                                        chunk,
                                        kb_start,
                                        kb_end);
#endif
                            }
                            else if (packed.usesNibbleLUT())
                            {
                                gemv_avx2_chunk_native(
                                    packed,
                                    projection_input,
                                    destination,
                                    chunk,
                                    kb_start,
                                    kb_end,
                                    decode_lut_256);
                            }
                            else
                            {
                                gemv_avx2_chunk_non_nibble(
                                    packed,
                                    projection_input,
                                    destination,
                                    chunk,
                                    kb_start,
                                    kb_end);
                            }
                        }
                    }

#pragma omp for schedule(static)
                    for (int chunk = 0; chunk < N_chunks; ++chunk)
                    {
                        const int n_start = chunk * 64;
                        const int n_columns = std::min(64, N - n_start);
                        const float *base =
                            partial_sums +
                            static_cast<size_t>(chunk) * k_tiles * 64;
                        reduceNativeQuantisedKTilePartialsExact(
                            base,
                            d.outputRow(0) + n_start,
                            n_columns,
                            k_tiles,
                            use_avx512, packed.numerical_policy);
                    }

                    if (d.bias)
                    {
#pragma omp for schedule(static) nowait
                        for (int column = 0; column < d.N; ++column)
                            d.outputRow(0)[column] += d.bias[column];
                    }
                    continue;
                }

                if (nativeQuantisedUsesKPartitions(plan.k_tiles) &&
                    (use_avx512 || use_avx2))
                {
                    /*
                     * Long-K fused verifier projections need K-parallel work
                     * for economy, but they must reduce partials in the exact
                     * same order as the M=1 decode GEMV.  This mirrors
                     * gemm_native_quantised_preq_decode_equivalent_rows(), only
                     * keeping all projections under this one OpenMP team.
                     */
                    const int k_tiles = plan.k_tiles;
                    const int k_blocks_per_tile = plan.k_blocks_per_tile;
                    float *partial_sums =
                        fused_partial_sums_base + plan.partial_sums_offset;

                    /*
                     * Compose a fixed physical row tile across the complete
                     * runtime M. AVX2 shares each decoded B chunk across two
                     * rows; AVX512 shares it across up to four. The final tile
                     * uses the matching 1/2/3-row kernel, so M=5..31 and larger
                     * configured capacities never degrade into independent
                     * one-row K-part tasks.
                     */
                    const int row_tile_width =
                        plan.verifier_resolution.physical_row_tile;
                    const int row_tile_count =
                        (projection_rows - 1) / row_tile_width + 1;
                    const int total_shared_tile_tasks =
                        row_tile_count * N_chunks * k_tiles;
#pragma omp for schedule(static)
                    for (int task = 0; task < total_shared_tile_tasks; ++task)
                    {
                        const int kt = task % k_tiles;
                        const int chunk_and_row_tile = task / k_tiles;
                        const int chunk = chunk_and_row_tile % N_chunks;
                        const int row_tile = chunk_and_row_tile / N_chunks;
                        const int row0 = row_tile * row_tile_width;
                        const int tile_rows =
                            std::min(row_tile_width, projection_rows - row0);
                        const int kb_start = orderedKTileBegin(kt, k_blocks_per_tile, K_blocks);
                        const int kb_end =
                            std::min(kb_start + k_blocks_per_tile, K_blocks);
                        auto partial_for_row = [&](int row)
                        {
                            return partial_sums +
                                   (((static_cast<size_t>(row) * N_chunks + chunk) *
                                     k_tiles) +
                                    kt) *
                                       64;
                        };

                        const Q8_1Block *row0_q8 =
                            projection_input +
                            static_cast<size_t>(row0) * K_blocks;
                        float *dst0 = partial_for_row(row0);
                        if (tile_rows >= 2)
                        {
                            const Q8_1Block *row1_q8 = row0_q8 + K_blocks;
                            float *dst1 = partial_for_row(row0 + 1);

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                            if (use_avx512 && tile_rows == 4)
                            {
                                const Q8_1Block *row2_q8 = row1_q8 + K_blocks;
                                const Q8_1Block *row3_q8 = row2_q8 + K_blocks;
                                float *dst2 = partial_for_row(row0 + 2);
                                float *dst3 = partial_for_row(row0 + 3);
                                if (packed.usesNibbleLUT())
                                    gemm_4row_native_1z_chunk(
                                        packed, row0_q8, row1_q8, row2_q8,
                                        row3_q8, dst0, dst1, dst2, dst3,
                                        chunk, kb_start, kb_end,
                                        decode_lut_512, /*accumulate=*/false);
                                else
                                    gemm_4row_non_nibble_2z_chunk(
                                        packed, row0_q8, row1_q8, row2_q8,
                                        row3_q8, dst0, dst1, dst2, dst3,
                                        chunk, kb_start, kb_end,
                                        /*accumulate=*/false);
                                continue;
                            }
                            if (use_avx512 && tile_rows == 3)
                            {
                                const Q8_1Block *row2_q8 = row1_q8 + K_blocks;
                                float *dst2 = partial_for_row(row0 + 2);
                                if (packed.usesNibbleLUT())
                                    gemm_3row_native_2z_chunk(
                                        packed, row0_q8, row1_q8, row2_q8,
                                        dst0, dst1, dst2, chunk, kb_start,
                                        kb_end, decode_lut_512,
                                        /*accumulate=*/false);
                                else
                                    gemm_3row_non_nibble_2z_chunk(
                                        packed, row0_q8, row1_q8, row2_q8,
                                        dst0, dst1, dst2, chunk, kb_start,
                                        kb_end, /*accumulate=*/false);
                                continue;
                            }
                            if (use_avx512)
                            {
                                if (packed.usesNibbleLUT())
                                    gemm_2row_native_chunk(
                                        packed, row0_q8, row1_q8, dst0, dst1,
                                        chunk, kb_start, kb_end,
                                        decode_lut_512, /*accumulate=*/false);
                                else
                                    gemm_2row_non_nibble_chunk(
                                        packed, row0_q8, row1_q8, dst0, dst1,
                                        chunk, kb_start, kb_end,
                                        /*accumulate=*/false);
                                continue;
                            }
#endif
                            if (packed.usesNibbleLUT())
                                gemm_2row_native_chunk_avx2(
                                    packed, row0_q8, row1_q8, dst0, dst1,
                                    chunk, kb_start, kb_end, decode_lut_256,
                                    /*accumulate=*/false);
                            else
                                gemm_2row_non_nibble_chunk_avx2(
                                    packed, row0_q8, row1_q8, dst0, dst1,
                                    chunk, kb_start, kb_end,
                                    /*accumulate=*/false);
                            continue;
                        }

                        if (use_avx512)
                        {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                            if (packed.usesNibbleLUT())
                                gemv_native_quantised_avx512_chunk_native(
                                    packed, row0_q8, dst0, chunk, kb_start,
                                    kb_end, decode_lut_512);
                            else
                                gemv_native_quantised_avx512_chunk_non_nibble(
                                    packed, row0_q8, dst0, chunk, kb_start,
                                    kb_end);
#endif
                        }
                        else if (packed.usesNibbleLUT())
                        {
                            gemv_avx2_chunk_native(
                                packed, row0_q8, dst0, chunk, kb_start,
                                kb_end, decode_lut_256);
                        }
                        else
                        {
                            gemv_avx2_chunk_non_nibble(
                                packed, row0_q8, dst0, chunk, kb_start,
                                kb_end);
                        }
                    }

#pragma omp for schedule(static)
                    for (int task = 0;
                         task < projection_rows * N_chunks;
                         ++task)
                    {
                        const int chunk = task % N_chunks;
                        const int row = task / N_chunks;
                        const int n_start = chunk * 64;
                        const int n_cols = std::min(64, N - n_start);
                        const float *base =
                            partial_sums +
                            (static_cast<size_t>(row) * N_chunks + chunk) *
                                k_tiles * 64;
                        float *dst = d.outputRow(row) + n_start;
                        reduceNativeQuantisedKTilePartialsExact(
                            base, dst, n_cols, k_tiles, use_avx512, packed.numerical_policy);
                    }

                    if (d.bias)
                    {
#pragma omp for schedule(static) nowait
                        for (int row = 0; row < projection_rows; ++row)
                        {
                            float *row_out = d.outputRow(row);
                            addNativeQuantisedBiasRow(
                                row_out, d.bias, d.N, use_avx512);
                        }
                    }
                    continue;
                }

                const auto compute_full_k_one_row =
                    [&](const Q8_1Block *row_q8, float *destination, int chunk)
                {
                    if (use_avx512)
                    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        if (packed.usesNibbleLUT())
                            gemv_native_quantised_avx512_chunk_native(
                                packed, row_q8, destination, chunk, 0,
                                K_blocks, decode_lut_512);
                        else
                            gemv_native_quantised_avx512_chunk_non_nibble(
                                packed, row_q8, destination, chunk, 0,
                                K_blocks);
#endif
                    }
                    else if (packed.usesNibbleLUT())
                    {
                        gemv_avx2_chunk_native(
                            packed, row_q8, destination, chunk, 0, K_blocks,
                            decode_lut_256);
                    }
                    else
                    {
                        gemv_avx2_chunk_non_nibble(
                            packed, row_q8, destination, chunk, 0, K_blocks);
                    }
                };
                const auto compute_full_k_two_rows =
                    [&](const Q8_1Block *row0_q8,
                        const Q8_1Block *row1_q8,
                        float *destination0,
                        float *destination1,
                        int chunk)
                {
                    if (use_avx512)
                    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        if (packed.usesNibbleLUT())
                            gemm_2row_native_chunk(
                                packed, row0_q8, row1_q8, destination0,
                                destination1, chunk, 0, K_blocks,
                                decode_lut_512, /*accumulate=*/false);
                        else
                            gemm_2row_non_nibble_chunk(
                                packed, row0_q8, row1_q8, destination0,
                                destination1, chunk, 0, K_blocks,
                                /*accumulate=*/false);
#endif
                    }
                    else if (packed.usesNibbleLUT())
                    {
                        gemm_2row_native_chunk_avx2(
                            packed, row0_q8, row1_q8, destination0,
                            destination1, chunk, 0, K_blocks,
                            decode_lut_256, /*accumulate=*/false);
                    }
                    else
                    {
                        gemm_2row_non_nibble_chunk_avx2(
                            packed, row0_q8, row1_q8, destination0,
                            destination1, chunk, 0, K_blocks,
                        /*accumulate=*/false);
                    }
                };
                if (plan.effective_verifier_schedule ==
                    VerifierRowsPolicy::FullKRowChunkGrid)
                {
                    /*
                     * One task owns one `(row, 64-column chunk)`. This exposes
                     * both dimensions to the shared OpenMP team and is usually
                     * strongest on native AVX512, where a two-row task can
                     * otherwise leave too little outer parallelism.
                     */
                    const int total_tasks = projection_rows * N_chunks;
#pragma omp for schedule(static)
                    for (int task = 0; task < total_tasks; ++task)
                    {
                        const int chunk = task / projection_rows;
                        const int row = task % projection_rows;
                        const int n_start = chunk * 64;
                        const int n_columns = std::min(64, N - n_start);
                        const Q8_1Block *row_q8 =
                            projection_input +
                            static_cast<size_t>(row) * K_blocks;
                        float *compact = d.outputRow(row) + n_start;
                        alignas(64) float tail[64];
                        float *destination = n_columns == 64 ? compact : tail;
                        compute_full_k_one_row(row_q8, destination, chunk);
                        if (n_columns < 64)
                        {
                            std::memcpy(
                                compact,
                                tail,
                                static_cast<size_t>(n_columns) * sizeof(float));
                        }
                    }
                    if (d.bias)
                    {
#pragma omp for schedule(static) nowait
                        for (int row = 0; row < projection_rows; ++row)
                        {
                            addNativeQuantisedBiasRow(
                                d.outputRow(row),
                                d.bias,
                                d.N,
                                use_avx512);
                        }
                    }
                    continue;
                }

                if (verifierRowsPolicyUsesFullKNMajor(
                        plan.effective_verifier_schedule))
                {
                    /*
                     * One task owns an N block and visits every verifier row.
                     * Adjacent rows share packed-weight decode through the
                     * two-row microkernel; an odd tail uses the exact serial
                     * chunk kernel. No task shares an output address.
                     */
#pragma omp for schedule(static)
                    for (int block_idx = 0;
                         block_idx < total_blocks;
                         ++block_idx)
                    {
                        const int chunk_start = block_idx * n_block_chunks;
                        const int chunk_count = std::min(
                            n_block_chunks, N_chunks - chunk_start);
                        int row = 0;
                        for (; row + 1 < projection_rows; row += 2)
                        {
                            const Q8_1Block *row0_q8 =
                                projection_input +
                                static_cast<size_t>(row) * K_blocks;
                            const Q8_1Block *row1_q8 = row0_q8 + K_blocks;
                            for (int offset = 0;
                                 offset < chunk_count;
                                 ++offset)
                            {
                                const int chunk = chunk_start + offset;
                                const int n_start = chunk * 64;
                                const int n_columns =
                                    std::min(64, N - n_start);
                                float *compact0 = d.outputRow(row) + n_start;
                                float *compact1 = d.outputRow(row + 1) + n_start;
                                alignas(64) float tail0[64];
                                alignas(64) float tail1[64];
                                float *destination0 =
                                    n_columns == 64 ? compact0 : tail0;
                                float *destination1 =
                                    n_columns == 64 ? compact1 : tail1;
                                compute_full_k_two_rows(
                                    row0_q8,
                                    row1_q8,
                                    destination0,
                                    destination1,
                                    chunk);
                                if (n_columns < 64)
                                {
                                    const size_t bytes =
                                        static_cast<size_t>(n_columns) *
                                        sizeof(float);
                                    std::memcpy(compact0, tail0, bytes);
                                    std::memcpy(compact1, tail1, bytes);
                                }
                            }
                        }
                        if (row < projection_rows)
                        {
                            const Q8_1Block *row_q8 =
                                projection_input +
                                static_cast<size_t>(row) * K_blocks;
                            for (int offset = 0;
                                 offset < chunk_count;
                                 ++offset)
                            {
                                const int chunk = chunk_start + offset;
                                const int n_start = chunk * 64;
                                const int n_columns =
                                    std::min(64, N - n_start);
                                float *compact = d.outputRow(row) + n_start;
                                alignas(64) float tail[64];
                                float *destination =
                                    n_columns == 64 ? compact : tail;
                                compute_full_k_one_row(
                                    row_q8, destination, chunk);
                                if (n_columns < 64)
                                {
                                    std::memcpy(
                                        compact,
                                        tail,
                                        static_cast<size_t>(n_columns) *
                                            sizeof(float));
                                }
                            }
                        }
                    }
                    if (d.bias)
                    {
#pragma omp for schedule(static) nowait
                        for (int row = 0; row < projection_rows; ++row)
                        {
                            addNativeQuantisedBiasRow(
                                d.outputRow(row),
                                d.bias,
                                d.N,
                                use_avx512);
                        }
                    }
                    continue;
                }

                if (use_avx512 && projection_rows >= 3 &&
                    plan.effective_verifier_schedule ==
                        VerifierRowsPolicy::WideRows)
                {
                    /*
                     * WideRows owns bounded AVX512 four-row physical tiles. A
                     * partial tile uses the matching smaller AVX512 kernel.
                     */
                    const int row_tile_count = (projection_rows + 3) / 4;
                    const int total_tasks = row_tile_count * total_blocks;
#pragma omp for schedule(static)
                    for (int task = 0; task < total_tasks; ++task)
                    {
                        const int block_idx = task / row_tile_count;
                        const int row_tile = task % row_tile_count;
                        const int first_row = row_tile * 4;
                        const int tile_rows =
                            std::min(4, projection_rows - first_row);
                        const int chunk_start = block_idx * n_block_chunks;
                        const int chunk_count = std::min(
                            n_block_chunks, N_chunks - chunk_start);
                        const Q8_1Block *row_q8[4] = {};
                        float *row_output[4] = {};
                        for (int row = 0; row < tile_rows; ++row)
                        {
                            row_q8[row] = projection_input +
                                static_cast<size_t>(first_row + row) * K_blocks;
                            row_output[row] = d.outputRow(first_row + row);
                        }
                        for (int offset = 0;
                             offset < chunk_count;
                             ++offset)
                        {
                            const int chunk = chunk_start + offset;
                            const int n_start = chunk * 64;
                            const int n_columns = std::min(64, N - n_start);
                            float *compact[4] = {};
                            float *destination[4] = {};
                            alignas(64) float tail[4][64];
                            for (int row = 0; row < tile_rows; ++row)
                            {
                                compact[row] = row_output[row] + n_start;
                                destination[row] =
                                    n_columns == 64 ? compact[row] : tail[row];
                            }
                            if (tile_rows == 4)
                            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                if (packed.usesNibbleLUT())
                                    gemm_4row_native_1z_chunk(
                                        packed, row_q8[0], row_q8[1], row_q8[2],
                                        row_q8[3], destination[0], destination[1],
                                        destination[2], destination[3], chunk, 0,
                                        K_blocks, decode_lut_512,
                                        /*accumulate=*/false);
                                else
                                    gemm_4row_non_nibble_2z_chunk(
                                        packed, row_q8[0], row_q8[1], row_q8[2],
                                        row_q8[3], destination[0], destination[1],
                                        destination[2], destination[3], chunk, 0,
                                        K_blocks, /*accumulate=*/false);
#endif
                            }
                            else if (tile_rows == 3)
                            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                if (packed.usesNibbleLUT())
                                    gemm_3row_native_2z_chunk(
                                        packed, row_q8[0], row_q8[1],
                                        row_q8[2], destination[0],
                                        destination[1], destination[2],
                                        chunk, 0, K_blocks, decode_lut_512,
                                        /*accumulate=*/false);
                                else
                                    gemm_3row_non_nibble_2z_chunk(
                                        packed, row_q8[0], row_q8[1],
                                        row_q8[2], destination[0],
                                        destination[1], destination[2],
                                        chunk, 0, K_blocks,
                                        /*accumulate=*/false);
#endif
                            }
                            else if (tile_rows == 2)
                            {
                                compute_full_k_two_rows(
                                    row_q8[0], row_q8[1], destination[0],
                                    destination[1], chunk);
                            }
                            else
                            {
                                compute_full_k_one_row(
                                    row_q8[0], destination[0], chunk);
                            }
                            if (n_columns < 64)
                            {
                                const size_t bytes =
                                    static_cast<size_t>(n_columns) *
                                    sizeof(float);
                                for (int row = 0; row < tile_rows; ++row)
                                    std::memcpy(compact[row], tail[row], bytes);
                            }
                        }
                    }
                    if (d.bias)
                    {
#pragma omp for schedule(static) nowait
                        for (int row = 0; row < projection_rows; ++row)
                        {
                            addNativeQuantisedBiasRow(
                                d.outputRow(row),
                                d.bias,
                                d.N,
                                use_avx512);
                        }
                    }
                    continue;
                }

                {
                    const int row_pairs = (projection_rows + 1) / 2;
                    const int total_tasks = row_pairs * total_blocks;
#pragma omp for schedule(static) nowait
                    for (int task = 0; task < total_tasks; ++task)
                    {
                    /*
                     * Interleave pair/tail-row tasks per N-block.  This keeps
                     * fused projection bundles economical for M=3, where the
                     * final verifier row is necessarily a single-row task unless
                     * a wider 3-row microkernel is selected.
                     */
                    const int block_idx = task / row_pairs;
                    const int pair = task % row_pairs;
                    const int row0 = pair * 2;
                    const int row1 = row0 + 1;
                    const int chunk_start = block_idx * n_block_chunks;
                    const int chunk_count = std::min(n_block_chunks, N_chunks - chunk_start);

                    if (row1 < projection_rows)
                    {
                        const Q8_1Block *row0_q8 =
                            projection_input +
                            static_cast<size_t>(row0) * K_blocks;
                        const Q8_1Block *row1_q8 =
                            projection_input +
                            static_cast<size_t>(row1) * K_blocks;
                        float *row0_out = d.outputRow(row0);
                        float *row1_out = d.outputRow(row1);

                        for (int ci = 0; ci < chunk_count; ++ci)
                        {
                            const int chunk = chunk_start + ci;
                            const int n_start = chunk * 64;
                            const int n_cols = std::min(64, N - n_start);
                            float *c0 = row0_out + n_start;
                            float *c1 = row1_out + n_start;
                            float *dst0 = c0;
                            float *dst1 = c1;
                            alignas(64) float tmp0[64];
                            alignas(64) float tmp1[64];
                            if (n_cols < 64)
                            {
                                dst0 = tmp0;
                                dst1 = tmp1;
                            }

                            if (use_avx512)
                            {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                                if (packed.usesNibbleLUT())
                                    gemm_2row_native_chunk(
                                        packed, row0_q8, row1_q8, dst0, dst1,
                                        chunk, 0, K_blocks, decode_lut_512,
                                        /*accumulate=*/false);
                                else
                                    gemm_2row_non_nibble_chunk(
                                        packed, row0_q8, row1_q8, dst0, dst1,
                                        chunk, 0, K_blocks,
                                        /*accumulate=*/false);
#endif
                            }
                            else
                            {
                                if (packed.usesNibbleLUT())
                                    gemm_2row_native_chunk_avx2(
                                        packed, row0_q8, row1_q8, dst0, dst1,
                                        chunk, 0, K_blocks, decode_lut_256,
                                        /*accumulate=*/false);
                                else
                                    gemm_2row_non_nibble_chunk_avx2(
                                        packed, row0_q8, row1_q8, dst0, dst1,
                                        chunk, 0, K_blocks,
                                        /*accumulate=*/false);
                            }

                            if (n_cols < 64)
                            {
                                std::memcpy(c0, tmp0, static_cast<size_t>(n_cols) * sizeof(float));
                                std::memcpy(c1, tmp1, static_cast<size_t>(n_cols) * sizeof(float));
                            }
                        }
                        continue;
                    }

                    const Q8_1Block *row_q8 =
                        projection_input +
                        static_cast<size_t>(row0) * K_blocks;
                    float *row_out = d.outputRow(row0);
                    if (use_avx512)
                    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        gemv_native_quantised_avx512_block(
                            packed, row_q8, row_out,
                            chunk_start, chunk_count, K_blocks, N,
                            decode_lut_512);
#endif
                    }
                    else
                    {
                        gemv_avx2_block(
                            packed, row_q8, row_out,
                        chunk_start, chunk_count, K_blocks, N,
                        decode_lut_256);
                    }
                    }
                }

                if (d.bias)
                {
#pragma omp barrier
#pragma omp for schedule(static) nowait
                    for (int row = 0; row < projection_rows; ++row)
                    {
                        float *row_out = d.outputRow(row);
                        addNativeQuantisedBiasRow(
                            row_out, d.bias, d.N, use_avx512);
                    }
                }
            }
#pragma omp barrier
        };

        OMP_WORKSHARE_REGION(do_fused_rows);
        return true;
    }

    // =========================================================================
    // Full GEMM dispatcher (M>1) — quantizes then delegates to preq path
    // =========================================================================

    /**
     * @brief Quantize complete rows into admitted storage and run ordinary grouped GEMM.
     * @param activation_storage Reusable bank for M complete Q8 rows, including K tails.
     * Other geometry and arithmetic contracts are identical to the prequantized entrypoint.
     */
    inline void gemm_native_quantised(
        const CPUNativeQuantisedPackedWeights &packed,
        const float *A_fp32,
        float *C,
        std::span<float> partial_storage,
        int M,
        int ldc,
        std::span<Q8_1Block> activation_storage)
    {
        requireAdmittedNativeQuantisedWeights(packed);
        const int K = packed.K;
        const int K_blocks = packed.blocks_per_row;

        // Pre-quantize all M rows into the caller's admitted, reusable bank.
        const size_t required_blocks =
            static_cast<size_t>(M) * static_cast<size_t>(K_blocks);
        if (activation_storage.size() < required_blocks)
            throw std::runtime_error("CPU NativeQuantised GEMM requires admitted Q8 input storage");
        quantize_activations_to_q8_1(
            A_fp32,
            activation_storage.data(),
            M,
            K,
            K_blocks,
            packed.numerical_policy);

        // Delegate to pre-quantized compute path
        gemm_native_quantised_preq(
            packed,
            activation_storage.data(),
            C,
            partial_storage,
            M,
            ldc);
    }

    /**
     * @brief Execute NativeQuantised GEMV/GEMM with the complete BLAS output epilogue.
     *
     * The canonical inference contract (`alpha=1`, `beta=0`) writes directly to
     * @p C and has no auxiliary output traffic. A non-zero beta must preserve
     * the prior destination, so that uncommon contract computes the complete
     * matrix product once into admitted invocation storage and applies one
     * vectorizable epilogue. It never replays individual rows through GEMV.
     *
     * @param packed Permanently prepared native-format weights.
     * @param A_fp32 Row-major FP32 activations.
     * @param C Row-major destination and, when beta is non-zero, prior addend.
     * @param M Runtime row count.
     * @param N Logical output width and destination row stride.
     * @param alpha Product scale.
     * @param beta Prior-destination scale.
     * @param activation_storage Invocation-owned Q8 bank shared by this one projection.
     * @param product_storage Independent FP32 product bank; unused when beta is zero.
     * @param partial_storage Invocation-owned shared bank for ordered K reductions.
     * @param work Optional original M1 admission, independent of decode arithmetic policy.
     */
    inline void multiply_native_quantised_with_epilogue(
        const CPUNativeQuantisedPackedWeights &packed,
        const float *A_fp32,
        float *C,
        int M,
        int N,
        float alpha,
        float beta,
        std::span<Q8_1Block> activation_storage,
        std::span<float> product_storage,
        std::span<float> partial_storage,
        const ProjectionRowWork *work = nullptr)
    {
        requireAdmittedNativeQuantisedWeights(packed);
        if(work&&M!=1)throw std::invalid_argument("CPU ordinary work-selected projection requires its original M1 route");
        const CPUProjectionRowGrid row_grid(M,work);
        if(!row_grid.beginWorkshare())return;
        auto multiply_into = [&](float *destination)
        {
            if (M == 1)
                gemv_native_quantised(packed, A_fp32, destination, partial_storage, activation_storage);
            else
                gemm_native_quantised(packed, A_fp32, destination, partial_storage, M, N, activation_storage);
        };

        if (beta == 0.0f)
        {
            multiply_into(C);
            if (alpha == 1.0f)
                return;

            const size_t elements =
                static_cast<size_t>(M) * static_cast<size_t>(N);
            auto scale = [&]() {
#pragma omp for simd schedule(static)
                for (size_t i = 0; i < elements; ++i)
                    C[i] *= alpha;
            };
            // Ordinary direct calls need no new team just for an epilogue.
            // An existing workshare must update each destination exactly once.
            if (omp_in_parallel()) scale();
            else
            {
#pragma omp simd
                for (size_t i = 0; i < elements; ++i) C[i] *= alpha;
            }
            return;
        }

        const size_t elements =
            static_cast<size_t>(M) * static_cast<size_t>(N);
        if (product_storage.size() < elements)
            throw std::runtime_error("CPU beta epilogue requires admitted product storage");
        multiply_into(product_storage.data());

        auto accumulate = [&]() {
#pragma omp for simd schedule(static)
            for (size_t i = 0; i < elements; ++i)
                C[i] = std::fma(alpha, product_storage[i], beta * C[i]);
        };
        if (omp_in_parallel()) accumulate();
        else
        {
#pragma omp simd
            for (size_t i = 0; i < elements; ++i)
                C[i] = std::fma(alpha, product_storage[i], beta * C[i]);
        }
    }

    // =========================================================================
    // Bias epilogue: C[m, j] += bias[j] for all M rows
    // =========================================================================

    /**
     * @brief Add unchanged bias only to authored original output rows.
     * @param C Physical-M destination matrix, including dirty unused rows.
     * @param bias Original immutable output-column bias values.
     * @param M Original physical row capacity.
     * @param N Logical authored columns per row.
     * @param ldc Original physical destination row stride.
     * @param work Optional invocation-owned original-row admission.
     * @throws std::invalid_argument For inconsistent work/publication geometry.
     */
    inline void apply_bias_epilogue(float *C, const float *bias, int M, int N, int ldc,
        const ProjectionRowWork *work = nullptr)
    {
        const CPUProjectionRowGrid row_grid(M, work);
        const auto add_row = [&](int m) {
            if (!row_grid.active(m))
                return;
            float *row = C + static_cast<size_t>(m) * static_cast<size_t>(ldc);
            int j = 0;
#if defined(__AVX512F__)
            if (activeISALevel() >= ISALevel::AVX512)
            {
                for (; j + 15 < N; j += 16)
                {
                    __m512 c = _mm512_loadu_ps(row + j);
                    __m512 b = _mm512_loadu_ps(bias + j);
                    _mm512_storeu_ps(row + j, _mm512_add_ps(c, b));
                }
            }
#endif
#if defined(__AVX2__)
            if (activeISALevel() >= ISALevel::AVX2)
            {
                for (; j + 7 < N; j += 8)
                {
                    __m256 c = _mm256_loadu_ps(row + j);
                    __m256 b = _mm256_loadu_ps(bias + j);
                    _mm256_storeu_ps(row + j, _mm256_add_ps(c, b));
                }
            }
#endif
            for (; j < N; ++j)
                row[j] += bias[j];
        };
#ifdef _OPENMP
        if (omp_in_parallel())
        {
#pragma omp for schedule(static)
            for (int m = 0; m < M; ++m)
                add_row(m);
            return;
        }
#endif
        for (int m = 0; m < M; ++m)
            add_row(m);
    }

    // =========================================================================
    // Fused multi-projection GEMV (single OMP region, all formats)
    // =========================================================================



    /**
     * @brief Fused multi-projection GEMV in a single OMP region.
     *
     * Processes all projections without re-entering the OMP parallel region.
     * Uses `nowait` between projections so threads finishing one projection
     * can immediately start the next — critical for work balancing when
     * projection sizes differ (e.g., Q=3584, K=512, V=512 with 56 threads).
     *
     * @param A_q8              Pre-quantized Q8_1 activations [K_blocks]
     * @param descs             Array of projection descriptors
     * @param partial_storage   Admitted bank shared by all invocation workers
     * @param num_descs         Number of projections
     * @param isa_path          Runtime ISA selection used by every projection
     * @param schedule_override Forceable M=1 ownership policy for training
     *
     * @throws std::invalid_argument if descriptors do not share one K width.
     * @throws std::runtime_error if the shared grouped engine rejects the
     *         production bundle or no vector implementation is available.
     */
    inline void gemv_native_quantised_fused_preq(
        const Q8_1Block *__restrict A_q8,
        const FusedGemvDesc *descs,
        std::span<float> partial_storage,
        int num_descs,
        ISAPath isa_path = ISAPath::AUTO,
        DecodeSchedulePolicy schedule_override = DecodeSchedulePolicy::Auto)
    {
        requireNativeQuantisedISAPath(isa_path);
        for (int p = 0; descs && p < num_descs; ++p)
            if (descs[p].packed)
                requireAdmittedNativeQuantisedWeights(*descs[p].packed);
        constexpr int kMaxFusedDecodeProjections = NativeQuantisedFusedRowsPlan::capacity;
        if (!A_q8 || !descs || num_descs <= 0 ||
            num_descs > kMaxFusedDecodeProjections)
            throw std::invalid_argument(
                "CPU NativeQuantised fused decode requires input and descriptors");

        const int K_blocks = descs[0].packed
                                 ? descs[0].packed->blocks_per_row
                                 : 0;
        if (K_blocks <= 0)
            throw std::invalid_argument(
                "CPU NativeQuantised fused decode has an invalid first projection");

        std::array<FusedVerifierRowsDesc, kMaxFusedDecodeProjections>
            fused_rows = {};
        for (int projection = 0; projection < num_descs; ++projection)
        {
            const FusedGemvDesc &d = descs[projection];
            if (!d.packed || !d.output || d.N <= 0 ||
                d.packed->blocks_per_row != K_blocks)
            {
                throw std::invalid_argument(
                    "CPU NativeQuantised fused decode descriptors must have valid "
                    "outputs and one shared K width");
            }
            fused_rows[static_cast<size_t>(projection)] = FusedVerifierRowsDesc{
                .packed = d.packed,
                .output = d.output,
                .bias = d.bias,
                .N = d.N,
                .ldc = d.N,
                .input = nullptr,
                .decode_schedule = schedule_override,
                .policy_n = d.policy_n,
            };
        }

        if (!gemm_native_quantised_fused_verifier_rows_preq(
                A_q8,
                fused_rows.data(),
                partial_storage,
                num_descs,
                1,
                K_blocks,
                isa_path))
        {
            throw std::runtime_error(
                "CPU NativeQuantised fused decode bundle was rejected");
        }
    }

#if defined(__AVX2__)
    /**
     * @brief Contiguous full-K AVX2 M=1 bundle workshare inside an active team (no trailing barrier).
     *
     * Eliminates cyclic `schedule(static, 1)` DRAM bank thrashing and per-layer fused-row planning
     * across non-Q8_0 multi-projection decode bundles (e.g. Q4_K/Q5_K/Q6_K gdn_2_qkvz, qsa_2_qkv_key,
     * shared_gate+up). Every worker executes a contiguous chunk range `[c_begin, c_end)` using the
     * exact same leaf kernels and full-K order (`0..k_blocks`) as serial decode (0-ULP bit-identical).
     * Returns true if executed, false if any descriptor requires K-partitioning or unsupported path.
     */
    inline bool gemv_native_quantised_bundle_avx2_contiguous_in_team(
        const Q8_1Block *__restrict active_q8,
        const FusedGemvDesc *descs,
        int num_descs,
        int k_blocks,
        int on_cols_desc_idx = -1,
        void (*on_cols_written)(int col_begin, int col_end, void *ctx) = nullptr,
        void *on_cols_ctx = nullptr)
    {
        if (!active_q8 || !descs || num_descs < 1 || num_descs > 8 || k_blocks <= 0)
            return false;
        const int nt = std::max(1, omp_get_num_threads());
        const auto &cache = CPUExecutionGeometry::local().cache;
        std::array<int, 8> chunk_ends{};
        __m256i luts[8];
        int total_chunks = 0;
        for (int p = 0; p < num_descs; ++p)
        {
            const auto &d = descs[p];
            if (!d.packed || !d.output || d.bias != nullptr || d.N <= 0 ||
                d.packed->blocks_per_row != k_blocks)
                return false;
            const int policy_n = d.policy_n > 0 ? d.policy_n : d.N;
            const auto cfg = serialTileConfigForPreparedProjection(
                d.packed->preparedFootprint(), d.packed->codebook_id,
                d.packed->numerical_policy, policy_n, d.packed->K, nt, cache);
            if (nativeQuantisedUsesKPartitions(cfg.k_tiles))
                return false;
            total_chunks += (d.N + 63) / 64;
            chunk_ends[static_cast<size_t>(p)] = total_chunks;
            luts[static_cast<size_t>(p)] = d.packed->usesNibbleLUT()
                ? build_decode_lut_avx2_for_codebook(d.packed->codebook_id)
                : _mm256_setzero_si256();
        }
        if (total_chunks < nt)
            return false;
        const int tid = omp_get_thread_num();
        const int c_base = total_chunks / nt;
        const int c_rem = total_chunks % nt;
        const int c_begin = tid * c_base + std::min(tid, c_rem);
        const int c_end = c_begin + c_base + (tid < c_rem ? 1 : 0);
        bool any_q6 = false, any_q5k = false;
        if (c_end - c_begin >= 2 && k_blocks <= avx2_cache_plan::Activation4BitLutAVX2::kMaxBlocks)
        {
            for (int q = 0; q < num_descs; ++q)
            {
                const auto *pk = descs[q].packed;
                if (pk->usesQ6KNativeDualScale())
                    any_q6 = true;
                else if (pk->usesCompactMultiScale() && (pk->codebook_id == 7 || pk->codebook_id == 9))
                    any_q5k = true;
            }
        }
        const avx2_cache_plan::Activation4BitLutAVX2 *act_lut_ptr = nullptr;
        if (any_q6 || any_q5k)
        {
            thread_local std::unique_ptr<avx2_cache_plan::Activation4BitLutAVX2> tl_local_lut;
            if (!tl_local_lut)
                tl_local_lut = std::make_unique<avx2_cache_plan::Activation4BitLutAVX2>();
            avx2_cache_plan::buildActivation4BitLutAVX2(
                active_q8, k_blocks, any_q6, *tl_local_lut,
                [](uint16_t d) noexcept { return nativeQuantisedFP16ScaleToFP32(d); });
            act_lut_ptr = tl_local_lut.get();
        }
        int p = 0;
        for (int gc = c_begin; gc < c_end; ++gc)
        {
            while (p + 1 < num_descs && gc >= chunk_ends[static_cast<size_t>(p)])
                ++p;
            const int prev_end = (p > 0) ? chunk_ends[static_cast<size_t>(p - 1)] : 0;
            const int local_chunk = gc - prev_end;
            const auto &d = descs[p];
            const int col_start = local_chunk * 64;
            const int valid = std::min(64, d.N - col_start);
            const uint8_t *next_chunk_data = nullptr;
            if (gc + 1 < c_end)
            {
                int np = p;
                while (np + 1 < num_descs && (gc + 1) >= chunk_ends[static_cast<size_t>(np)])
                    ++np;
                const int nprev = (np > 0) ? chunk_ends[static_cast<size_t>(np - 1)] : 0;
                const auto *npk = descs[np].packed;
                if (np == p ||
                    (npk->encoding == d.packed->encoding &&
                     npk->codebook_id == d.packed->codebook_id &&
                     npk->interleaved_block_stride == d.packed->interleaved_block_stride &&
                     npk->blocks_per_row == d.packed->blocks_per_row))
                {
                    next_chunk_data = npk->interleavedBase() + npk->blockOffset((gc + 1) - nprev, 0);
                }
            }
            alignas(32) float tail[64];
            float *dst = (valid == 64) ? (d.output + col_start) : tail;
            if (d.packed->usesNibbleLUT())
                gemv_avx2_chunk_native(*d.packed, active_q8, dst, local_chunk, 0, k_blocks, luts[static_cast<size_t>(p)], false, 64, next_chunk_data);
            else
                gemv_avx2_chunk_non_nibble(*d.packed, active_q8, dst, local_chunk, 0, k_blocks, false, 64, next_chunk_data, act_lut_ptr);
            if (valid < 64)
                std::memcpy(d.output + col_start, tail, static_cast<size_t>(valid) * sizeof(float));
            if (p == on_cols_desc_idx && on_cols_written != nullptr)
                on_cols_written(col_start, col_start + valid, on_cols_ctx);
        }
        return true;
    }
#endif

    // =========================================================================
    // Fused multi-input GEMV (single OMP region, different Q8_1 input per desc)
    // =========================================================================



    /**
     * @brief Fused multi-input GEMV: multiple projections with different inputs.
     * @param descs Independent input/weight/output projections sharing one K width.
     * @param partial_storage Invocation-owned bank, reused after all partial readers finish.
     * @param num_descs Number of populated descriptors.
     * @param isa_path Explicit or automatically resolved vector implementation.
     * @param schedule_override Optional diagnostic decode ownership schedule.
     * @throws std::invalid_argument For incomplete or incompatible descriptors.
     * @throws std::runtime_error For missing storage or unavailable implementation.
     *
     * Saves OMP fork/join overhead (3×~8µs per MoE layer for 4 experts)
     * and improves load balance via nowait between projections
     * (128 total chunks vs 4×32 = better utilization with 28 threads).
     */
    inline void gemv_fused_multi_input_preq(
        const FusedGemvMultiInputDesc *descs,
        std::span<float> partial_storage,
        int num_descs,
        ISAPath isa_path = ISAPath::AUTO,
        DecodeSchedulePolicy schedule_override = DecodeSchedulePolicy::Auto)
    {
        requireNativeQuantisedISAPath(isa_path);
        for (int p = 0; descs && p < num_descs; ++p)
            if (descs[p].packed)
                requireAdmittedNativeQuantisedWeights(*descs[p].packed);
        constexpr int kMaxFusedMultiInputProjections = NativeQuantisedFusedRowsPlan::capacity;
        if (!descs || num_descs <= 0 ||
            num_descs > kMaxFusedMultiInputProjections)
            throw std::invalid_argument(
                "CPU NativeQuantised fused multi-input decode requires descriptors");

        const int K_blocks = descs[0].packed
                                 ? descs[0].packed->blocks_per_row
                                 : 0;
        if (K_blocks <= 0)
            throw std::invalid_argument(
                "CPU NativeQuantised fused multi-input decode has an invalid first "
                "projection");

        std::array<FusedVerifierRowsDesc, kMaxFusedMultiInputProjections>
            fused_rows = {};
        for (int projection = 0; projection < num_descs; ++projection)
        {
            const FusedGemvMultiInputDesc &d = descs[projection];
            if (!d.A_q8 || !d.packed || !d.output || d.N <= 0 ||
                d.packed->blocks_per_row != K_blocks)
            {
                throw std::invalid_argument(
                    "CPU NativeQuantised fused multi-input descriptors must have "
                    "valid buffers and one shared K width");
            }
            fused_rows[static_cast<size_t>(projection)] = FusedVerifierRowsDesc{
                .packed = d.packed,
                .output = d.output,
                .bias = nullptr,
                .N = d.N,
                .ldc = d.N,
                .input = d.A_q8,
                .decode_schedule = schedule_override,
            };
        }

        if (!gemm_native_quantised_fused_verifier_rows_preq(
                nullptr,
                fused_rows.data(),
                partial_storage,
                num_descs,
                1,
                K_blocks,
                isa_path))
        {
            throw std::runtime_error(
                "CPU NativeQuantised fused multi-input decode bundle was rejected");
        }
    }

} // namespace llaminar2::cpu::native_quantised
#endif // Native architecture implementation
