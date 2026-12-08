/**
 * @file CUDAMoEGroupedPrefillKernels.h
 * @brief Typed launch ABI for device-planned CUDA grouped MoE IMMA prefill.
 *
 * Long grouped prefill is represented by a compact directory authored from
 * device-resident expert counts. Projection launches consume that directory
 * without host inspection, dynamic allocation, synchronization, or replay-time
 * topology changes. Every launch uses the public serial-M1 K-partition tree so
 * tensor-core integer dot products remain byte-equivalent to decode.
 * IQ4_XS physical format 24 preserves the original half base and raw six-bit
 * coefficient in separate 16-bit planes. Its LUT payload and source4 reduction
 * schedule are unchanged; the coefficient is storage metadata, never a minimum.
 * Both physical IQ4 formats retain the measured source4 launch regime; the
 * descriptor still owns each format's distinct scale reconstruction.
 */

#pragma once

#include "../../common/MoEGroupedDirectory.h"

#include "tensors/NativeQuantisedFormatInfo.h"

#include "../../common/DeviceNativeQuantisedMatrixDesc.h"
#include "../../common/MoEGroupedSourceRows.h"
#include "../../common/MoEPrefillProjectionExecution.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace llaminar2::cuda::moe
{
    /** Number of grouped rows consumed by one CUDA IMMA work item. */
    inline constexpr int kGroupedImmaTileRows = 16;

    /** Maximum descriptor-table width encoded by one directory entry. */
    inline constexpr int kGroupedImmaMaximumExperts =
        moe_grouped_directory::kMaximumExperts;

    /**
     * @brief Compiled output-column ownership for one grouped IMMA CTA.
     *
     * Each warp owns one eight-column `m16n8k32` fragment. Wider CTAs reuse
     * the same 16-row activation tile across more output columns and reduce
     * directory/CTA overhead, at the cost of fewer resident CTAs. These are
     * geometry-only choices: every output element retains the same K-block and
     * K-partition arithmetic order.
     */
    enum class GroupedImmaColumns : uint16_t
    {
        Columns32 = 32,
        Columns64 = 64,
        Columns128 = 128,
        Columns256 = 256,
    };

    /**
     * @brief Warp ownership policy for the fused gate/up projection.
     *
     * `ParallelProjections` assigns disjoint warp banks to gate and up. The
     * `PairedProjections` candidate assigns both projections for one column
     * fragment to the same warp, reuses one A fragment, and retains gate/up in
     * registers until exact SwiGLU publication. Both schedules use identical
     * per-projection reduction trees and 32-column quantization reductions.
     */
    enum class GroupedImmaGateUpSchedule : uint8_t
    {
        ParallelProjections = 0,
        PairedProjections = 1,
    };

    /** Capture-time geometry for the two grouped MoE projection phases. */
    struct GroupedImmaLaunchPolicy
    {
        GroupedImmaColumns gate_up_columns = GroupedImmaColumns::Columns32;
        GroupedImmaColumns down_columns = GroupedImmaColumns::Columns32;
        GroupedImmaGateUpSchedule gate_up_schedule =
            GroupedImmaGateUpSchedule::PairedProjections;
        bool exact_overlay = false;
    };

    /** NativeQuantised execution codebook used by IQ4_XS routed projections. */
    inline constexpr int kQwenIQ4ExecutionCodebook =
        kNativeQuantisedIQ4XSSourceScaleCodebook;

    /** NativeQuantised execution codebook used by Q6_K routed projections. */
    inline constexpr int kQwenQ6KExecutionCodebook = 8;

    /** NativeQuantised execution codebook used by IQ3_S routed projections. */
    inline constexpr int kQwenIQ3SExecutionCodebook = 11;

    /** NativeQuantised execution codebook used by IQ2_S routed projections. */
    inline constexpr int kQwenIQ2SExecutionCodebook = 13;

    /**
     * @brief One measured codebook regime for the Qwen 35B-A3B geometry.
     *
     * The threshold is intentionally contiguous rather than a literal list of
     * per-bucket minima. Candidate differences below one percent occasionally
     * changed sign at an isolated bucket, while adjacent buckets and p95 kept
     * the same regime. A contiguous boundary preserves the robust physical
     * mode shift and remains total for M values between or beyond captures.
     */
    struct GroupedImmaCodebookRegime
    {
        int gate_up_codebook = -1;
        int down_codebook = -1;
        int columns32_max_rows = 0;
    };

    /**
     * Capture-time overlays measured across every production bucket M=64..4096.
     *
     * These tuples cover Qwen3.6-35B-A3B UD-IQ3_S's forty main routed layers
     * (`37 x IQ2_S/IQ4_XS`, `2 x IQ2_S/Q6_K`, and `1 x IQ3_S/Q6_K`) plus the
     * already-swept IQ2_S/IQ3_S tuple used by Qwen3.5/3.6 variants. The IQ3_S
     * gate/up regime never produced a stable reason to widen its CTA, so its
     * threshold deliberately extends across every positive `int` M.
     */
    inline constexpr std::array<GroupedImmaCodebookRegime, 4>
        kQwen35BGroupedImmaCodebookRegimes{{
            {
                .gate_up_codebook = kQwenIQ2SExecutionCodebook,
                .down_codebook = kQwenIQ4ExecutionCodebook,
                .columns32_max_rows = 768,
            },
            {
                .gate_up_codebook = kQwenIQ2SExecutionCodebook,
                .down_codebook = kQwenQ6KExecutionCodebook,
                .columns32_max_rows = 600,
            },
            {
                .gate_up_codebook = kQwenIQ3SExecutionCodebook,
                .down_codebook = kQwenQ6KExecutionCodebook,
                .columns32_max_rows = std::numeric_limits<int>::max(),
            },
            {
                .gate_up_codebook = kQwenIQ2SExecutionCodebook,
                .down_codebook = kQwenIQ3SExecutionCodebook,
                .columns32_max_rows = 768,
            },
        }};

    /**
     * @brief Select a total capture-time grouped-IMMA launch policy.
     *
     * Paired projection ownership is the generic schedule because it removes a
     * duplicate A-fragment load and gate/up shared-memory round trip while
     * preserving each projection's public serial-M1 reduction tree. Exact
     * Qwen 35B-A3B overlays come from production-graph tournaments over every
     * captured bucket. Positive unseen M values remain total by extending the
     * adjacent measured regime rather than requiring an exact bucket lookup.
     *
     * @param operation Actual phase/publication/grouping qualification; only
     *        complete full-width token-row all-route measurements are installed.
     * @param gateup_codebook Sole gate/up execution codebook, or a negative
     *        value when a mixed descriptor table has no single codebook.
     * @param down_codebook Sole down execution codebook, or a negative value
     *        when a mixed descriptor table has no single codebook.
     * @param seq_len Captured grouped-row bucket.
     * @param hidden_size Model hidden width.
     * @param expert_width Routed expert intermediate width.
     * @param expert_count Routed expert table width.
     * @param top_k Routed experts selected per token.
     * @return Complete compiled policy; exact overlays are identified so the
     *         caller can publish their provenance through PerfStats.
     */
    [[nodiscard]] inline constexpr GroupedImmaLaunchPolicy
    selectGroupedImmaLaunchPolicy(
        MoEPrefillMeasuredOperation operation,
        int gateup_codebook,
        int down_codebook,
        int seq_len,
        int hidden_size,
        int expert_width,
        int expert_count,
        int top_k) noexcept
    {
        GroupedImmaLaunchPolicy policy{};
        const bool qwen_35b_geometry =
            hidden_size == 2048 && expert_width == 512 &&
            expert_count == 256 && top_k == 8;
        if (operation != MoEPrefillMeasuredOperation::CompleteFullWidthTokenRowsAllRoutes ||
            !qwen_35b_geometry)
            return policy;

        for (const auto &regime : kQwen35BGroupedImmaCodebookRegimes)
        {
            // Physical4 (IQ4_NL) and physical24 (IQ4_XS source tuple) share
            // the measured source4 schedule, not their factor representation.
            // Preserve the previously admitted physical4 regime when adding24.
            const bool measured_down_regime =
                down_codebook == regime.down_codebook ||
                (regime.down_codebook == kQwenIQ4ExecutionCodebook &&
                 down_codebook == 4);
            if (gateup_codebook == regime.gate_up_codebook &&
                measured_down_regime)
            {
                policy.gate_up_columns =
                    seq_len <= regime.columns32_max_rows
                        ? GroupedImmaColumns::Columns32
                        : GroupedImmaColumns::Columns64;
                policy.exact_overlay = true;
                break;
            }
        }
        return policy;
    }

    /** @return the integer column width represented by a typed geometry. */
    [[nodiscard]] inline constexpr int groupedImmaColumns(
        GroupedImmaColumns geometry) noexcept
    {
        return static_cast<int>(geometry);
    }

    /** @return true when a geometry is compiled for fused gate/up execution. */
    [[nodiscard]] inline constexpr bool validGroupedImmaGateUpColumns(
        GroupedImmaColumns geometry) noexcept
    {
        const int columns = groupedImmaColumns(geometry);
        return columns == 32 || columns == 64 || columns == 128;
    }

    /** @return true when a geometry is compiled for down-projection execution. */
    [[nodiscard]] inline constexpr bool validGroupedImmaDownColumns(
        GroupedImmaColumns geometry) noexcept
    {
        const int columns = groupedImmaColumns(geometry);
        return columns == 32 || columns == 64 || columns == 128 ||
               columns == 256;
    }

    /** @return true when one row count names a compiled grouped-IMMA Down tile. */
    [[nodiscard]] inline constexpr bool validGroupedImmaDownTileRows(
        int tile_rows) noexcept
    {
        return tile_rows == 16 || tile_rows == 32 || tile_rows == 64;
    }

    /** @return whether the compiled wide-tile specialization exists at a width.
     * The 32- and 64-row tiles are compiled only for the production CTA widths
     * (32/64 output columns); wider CTAs keep the 16-row tile where their
     * register budget was qualified.  This is a dispatch-time boundary of the
     * shared compiled body, not a new default. */
    [[nodiscard]] inline constexpr bool groupedImmaDownWideTileAdmitted(
        int tile_rows, GroupedImmaColumns columns) noexcept
    {
        return tile_rows == 16 ||
               (groupedImmaColumns(columns) <= 64);
    }

    /** @brief Exact legal CUDA grid for one projection directory launch. */
    struct GroupedImmaProjectionGrid
    {
        unsigned int x = 0; ///< Column-tile count.
        unsigned int y = 0; ///< Directory-entry rows.
        unsigned int z = 0; ///< Directory-entry planes.
    };

    /** @return the exact grid produced by the standalone projection launcher. */
    [[nodiscard]] inline constexpr GroupedImmaProjectionGrid
    groupedImmaProjectionGrid(int n, int directory_entries, int columns_per_block) noexcept
    {
        constexpr unsigned int kGridDimensionLimit = 65535u;
        if (n <= 0 || directory_entries <= 0 || columns_per_block <= 0)
            return {};
        const unsigned int rows =
            static_cast<unsigned int>(directory_entries);
        const unsigned int rows_y = std::min(rows, kGridDimensionLimit);
        const unsigned int rows_z = (rows + rows_y - 1u) / rows_y;
        if (rows_z == 0 || rows_z > kGridDimensionLimit)
            return {};
        GroupedImmaProjectionGrid grid{};
        grid.x = static_cast<unsigned int>(
            (n + columns_per_block - 1) / columns_per_block);
        grid.y = rows_y;
        grid.z = rows_z;
        return grid;
    }

    /** @return true when a gate/up warp schedule names a compiled kernel. */
    [[nodiscard]] inline constexpr bool validGroupedImmaGateUpSchedule(
        GroupedImmaGateUpSchedule schedule) noexcept
    {
        return schedule == GroupedImmaGateUpSchedule::ParallelProjections ||
               schedule == GroupedImmaGateUpSchedule::PairedProjections;
    }

    /**
     * @brief Return the conservative graph-captured directory capacity.
     *
     * Every active expert contributes at most one partially occupied row tile.
     * All remaining tiles are bounded by `ceil(total_slots / tile_rows)`. The
     * returned capacity therefore covers every possible route distribution
     * without reserving a dense expert-by-row rectangle.
     *
     * @param total_slots Number of grouped route rows in the captured bucket.
     * @param num_experts Descriptor-table width.
     * @return Positive number of packed directory words required.
     */
    [[nodiscard]] inline constexpr std::size_t groupedImmaDirectoryEntries(
        std::size_t total_slots,
        std::size_t num_experts,
        int tile_rows = kGroupedImmaTileRows) noexcept
    {
        total_slots = std::max<std::size_t>(1, total_slots);
        num_experts = std::max<std::size_t>(1, num_experts);
        const std::size_t row_count =
            tile_rows <= 0 ? static_cast<std::size_t>(kGroupedImmaTileRows)
                           : static_cast<std::size_t>(tile_rows);
        const std::size_t active_expert_bound =
            std::min(total_slots, num_experts);
        return std::min(
            total_slots,
            active_expert_bound +
                (total_slots + row_count - 1) / row_count);
    }

    /**
     * @brief Exact live directory entries for one route count vector.
     * @details This is the arithmetic the device directory builder executes
     * per expert (`ceil(count/tile_rows)`), summed over owners with work.
     * Device-free oracle for the submitted live extent.
     * @param per_expert_counts Exact route count per expert (host).
     * @param tile_rows Rows per compiled tile.
     * @return Live directory entries, zero only when every expert is empty.
     */
    [[nodiscard]] inline constexpr std::size_t groupedImmaLiveDirectoryEntries(
        const int *per_expert_counts, std::size_t num_experts,
        int tile_rows = kGroupedImmaTileRows) noexcept
    {
        if (per_expert_counts == nullptr || tile_rows <= 0 ||
            num_experts == 0)
            return 0;
        std::size_t live = 0;
        for (std::size_t i = 0; i < num_experts; ++i)
        {
            const int count = per_expert_counts[i];
            if (count > 0)
                live += (static_cast<std::size_t>(count) +
                         static_cast<std::size_t>(tile_rows) - 1u) /
                    static_cast<std::size_t>(tile_rows);
        }
        return live;
    }

    /**
     * @brief Exact count of partial (owner tail) live tiles.
     * @details One partial tile per owner whose live count is not an exact
     * multiple of the tile row width; it executes fewer live rows and pads
     * the remainder with zeros in the staged activation tile.
     */
    [[nodiscard]] inline constexpr std::size_t groupedImmaPartialLiveTiles(
        const int *per_expert_counts, std::size_t num_experts,
        int tile_rows = kGroupedImmaTileRows) noexcept
    {
        if (per_expert_counts == nullptr || tile_rows <= 0 ||
            num_experts == 0)
            return 0;
        std::size_t partial = 0;
        for (std::size_t i = 0; i < num_experts; ++i)
        {
            const int count = per_expert_counts[i];
            if (count > 0 && (count % tile_rows) != 0)
                ++partial;
        }
        return partial;
    }

    /**
     * @brief Exact zero-padded rows executed inside live tiles.
     * @details Sum of `ceil(count/tile_rows)*tile_rows - count` over owners
     * with work. This is extra MMA row capacity inside live tiles (staged
     * zero rows), distinct from wholly inactive CTAs.
     */
    [[nodiscard]] inline constexpr std::size_t groupedImmaPaddedRows(
        const int *per_expert_counts, std::size_t num_experts,
        int tile_rows = kGroupedImmaTileRows) noexcept
    {
        if (per_expert_counts == nullptr || tile_rows <= 0 ||
            num_experts == 0)
            return 0;
        std::size_t padded = 0;
        for (std::size_t i = 0; i < num_experts; ++i)
        {
            const int count = per_expert_counts[i];
            if (count > 0)
            {
                const std::size_t tiles =
                    (static_cast<std::size_t>(count) +
                     static_cast<std::size_t>(tile_rows) - 1u) /
                    static_cast<std::size_t>(tile_rows);
                padded += tiles * static_cast<std::size_t>(tile_rows) -
                    static_cast<std::size_t>(count);
            }
        }
        return padded;
    }

    /**
     * @brief Wholly inactive compute CTAs in a submitted capacity grid.
     * @details Every directory slot beyond the live tile count launches
     * one CTA per column tile (grid.x) that exits on the unused-entry
     * sentinel before any arithmetic. It is an early-exit capacity artefact,
     * NOT required protocol: the launch state and correctness do not depend
     * on those CTAs completing.
     * @param grid_x Column tile count (grid.x).
     * @param grid_y Directory slots (grid.y).
     * @param grid_z Directory slot partitions (grid.z).
     * @param live_tiles Exact live directory entries.
     * @return Wholly inactive compute CTAs = idle slots x grid.x.
     */
    [[nodiscard]] inline constexpr std::size_t groupedImmaInactiveComputeCtAs(
        std::size_t grid_x, std::size_t grid_y, std::size_t grid_z,
        std::size_t live_tiles) noexcept
    {
        if (grid_x == 0 || grid_y == 0 || grid_z == 0)
            return 0;
        const std::size_t slots = grid_y * grid_z;
        return slots > live_tiles ? (slots - live_tiles) * grid_x : 0;
    }

    /**
     * @brief Physical layout of the original graph-owned grouped IMMA directory bank.
     * @details The first word belongs to the in-grid extent publisher. The
     * standalone directory owns the same tile plane but never reads that
     * extent word; its separately ordered launch retains its current ABI.
     */
    struct GroupedImmaDirectoryStorage
    {
        static constexpr std::size_t kTileOffset = 1u;
        std::size_t tileCapacity; ///< Maximum representable entries; not an issued work extent.

        /** @brief Quote one spectrum-complete arena bank from original slot and expert axes. */
        [[nodiscard]] static constexpr GroupedImmaDirectoryStorage forGeometry(std::size_t slots, std::size_t experts) noexcept
        {
            return {groupedImmaDirectoryEntries(slots, experts)};
        }
        /** @return Allocation extent including the dedicated logical count publication. */
        [[nodiscard]] constexpr std::size_t words() const noexcept { return kTileOffset + tileCapacity; }
    };
} // namespace llaminar2::cuda::moe

extern "C"
{
    /**
     * @brief Build the compact grouped-row directory on the producer stream.
     *
     * @param d_group_counts Device-resident row count for every expert.
     * @param d_directory Persistent graph-owned packed directory storage.
     * @param num_experts Number of descriptor/count entries.
     * @param total_slots Exact grouped route-row capacity.
     * @param directory_entries Captured conservative directory capacity.
     * @param device_idx CUDA ordinal owning every pointer.
     * @param stream Exact non-null producer stream.
     * @return true when the planner launch was accepted by CUDA.
     */
    bool cudaMoEGroupedImma_buildDirectory(
        const int *d_group_counts,
        uint32_t *d_directory,
        int num_experts,
        int total_slots,
        int directory_entries,
        int tile_rows,
        int device_idx,
        void *stream);

    /**
     * @brief Launch all codebook-specialized IMMA projections in one table.
     *
     * The codebook mask may contain several formats. Each specialization walks
     * the same compact directory and accepts only descriptors carrying its own
     * codebook id, so mixed expert tables remain one device-owned operation.
     * Output rows retain grouped-slot order.
     *
     * @param d_A_int8 Grouped blockwise-INT8 activation rows `[slots,K]`.
     * @param d_scales_A Per-row/per-32-value activation scales.
     * @param d_desc_table Device descriptor table indexed by expert id.
     * @param d_group_counts Device-resident row count per expert.
     * @param d_group_offsets Device-resident first grouped slot per expert.
     * @param d_directory Packed `(expert, local_first_row)` work directory.
     * @param d_route_weights Optional route weight for every grouped row. When
     *        non-null, it is applied once after the ordered K-partition fold;
     *        gate/up projections pass null.
     * @param d_output FP32 grouped projection output `[slots,N]`.
     * @param directory_entries Captured conservative directory capacity.
     * @param num_experts Descriptor-table width.
     * @param total_slots Exact grouped route-row capacity.
     * @param N Projection output width.
     * @param K Projection reduction width.
     * @param codebook_mask OR-mask of every descriptor codebook in the table.
     * @param k_partitions Public serial-M1 partition count.
     * @param columns Capture-time output-column ownership per CTA.
     * @param tile_rows Rows per grouped-Down work tile; 16 is the production
     *        value, 32/64 are benchmark-only compiled specializations.
     * @param device_idx CUDA ordinal owning every pointer.
     * @param stream Exact non-null producer stream.
     * @return true when every required specialization launch was accepted.
     */
    bool cudaMoEGroupedImma_project(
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
        void *stream);

    /**
     * @brief Fuse gate/up IMMA projection with exact SwiGLU requantization.
     *
     * Gate and up descriptor upload guarantees one execution codebook per
     * expert pair. A single CTA assigns four warps to each projection, shares
     * the activation tile, retains each projection's canonical K-partition
     * arithmetic, and emits the blockwise-INT8 down-projection input directly.
     * The operation therefore removes FP32 gate/up intermediates from the
     * production grouped-IMMA path without changing a serial-row result byte.
     * Original hidden rows are borrowed through the route map rather than
     * gathered into duplicate rows for every routed expert.
     *
     * @param d_A_int8 Original blockwise-INT8 token rows `[tokens,K]`.
     * @param d_scales_A Per-row/per-32-value activation scales.
     * @param source_rows Checked grouped-route to original-token address view.
     * @param d_gate_desc_table Device gate descriptor table by expert id.
     * @param d_up_desc_table Device up descriptor table by expert id.
     * @param d_group_counts Device-resident row count per expert.
     * @param d_group_offsets Device-resident first grouped slot per expert.
     * @param d_directory Packed `(expert, local_first_row)` work directory.
     * @param d_swiglu_int8 Blockwise-INT8 down-projection input `[slots,N]`.
     * @param d_swiglu_scales Per-row/per-32-value SwiGLU scales.
     * @param directory_entries Captured conservative directory capacity.
     * @param num_experts Descriptor-table width.
     * @param total_slots Exact grouped route-row capacity.
     * @param N Gate/up output and SwiGLU width; must be divisible by 32.
     * @param K Gate/up reduction width; must be divisible by 32.
     * @param codebook_mask OR-mask of every paired descriptor codebook.
     * @param k_partitions Public serial-M1 gate/up partition count.
     * @param columns Capture-time output-column ownership per CTA.
     * @param schedule Capture-time projection-to-warp ownership policy.
     * @param device_idx CUDA ordinal owning every pointer.
     * @param stream Exact non-null producer stream.
     * @param swiglu_limit Positive DeepSeek-V4 operand clamp, or 0 for plain SwiGLU.
     * @return true when every required specialization launch was accepted.
     */
    bool cudaMoEGroupedImma_projectGateUpSwiGlu(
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
        float swiglu_limit);

    /**
     * @brief Inspect one compiled codebook specialization without launching it.
     *
     * This setup-only API supplies the all-format spill and occupancy gate.
     * It performs no allocation, transfer, launch, or synchronization.
     *
     * @param codebook_id NativeQuantised execution codebook specialization.
     * @param columns Exact compiled down-projection geometry to inspect.
     * @param registers_per_thread Receives compiler-assigned registers/thread.
     * @param local_memory_bytes_per_thread Receives compiler local-memory use.
     * @param static_shared_memory_bytes Receives static shared-memory bytes.
     * @param max_threads_per_block Receives the compiled thread limit.
     * @param max_active_blocks_per_sm Receives occupancy at production width.
     * @return true when the specialization exists and every query succeeds.
     */
    bool cudaMoEGroupedImma_queryKernelResources(
        uint8_t codebook_id,
        llaminar2::cuda::moe::GroupedImmaColumns columns,
        int tile_rows,
        int *registers_per_thread,
        std::size_t *local_memory_bytes_per_thread,
        std::size_t *static_shared_memory_bytes,
        int *max_threads_per_block,
        int *max_active_blocks_per_sm);

    /**
     * @brief Inspect one fused gate/up/SwiGLU specialization without launching.
     *
     * The setup-only resource query lets the all-format performance suite reject
     * spills or an uneconomical occupancy change before model-level timing.
     *
     * @param codebook_id NativeQuantised execution codebook specialization.
     * @param columns Exact compiled gate/up geometry to inspect.
     * @param schedule Exact compiled projection-to-warp schedule to inspect.
     * @param registers_per_thread Receives compiler-assigned registers/thread.
     * @param local_memory_bytes_per_thread Receives compiler local-memory use.
     * @param static_shared_memory_bytes Receives static shared-memory bytes.
     * @param max_threads_per_block Receives the compiled thread limit.
     * @param max_active_blocks_per_sm Receives occupancy at production width.
     * @return true when the specialization exists and every query succeeds.
     */
    bool cudaMoEGroupedImma_queryGateUpKernelResources(
        uint8_t codebook_id,
        llaminar2::cuda::moe::GroupedImmaColumns columns,
        llaminar2::cuda::moe::GroupedImmaGateUpSchedule schedule,
        int *registers_per_thread,
        std::size_t *local_memory_bytes_per_thread,
        std::size_t *static_shared_memory_bytes,
        int *max_threads_per_block,
        int *max_active_blocks_per_sm);
}
