/**
 * @file ROCmMappedFollowerMoEGrouped.h
 * @brief Single-kernel resident ROCm mapped-overlay follower megakernel for grouped M=2..16 rows.
 *
 * Extends the single-row ROCm mapped follower megakernel (`ROCmMappedFollowerMoE`) to
 * grouped MTP verifier and small-prefill buckets (`physical_rows` in `2..16`, `top_k <= 16`,
 * `live_entries <= 256`), collapsing the 3-stage (~18-kernel/layer, ~890-node/48L) unfused
 * follower chain into ONE cooperative resident kernel per layer (~52 nodes/48L).
 *
 * Key architectural invariants:
 *   - Strict 0-ULP serial-row byte equivalence with M=1 `ROCmMappedFollowerMoE`:
 *     every `(row, route)` entry executes the identical `FastQ8Block48` hidden quantization,
 *     ordered K-partition Gate/Up/SwiGLU, and ascending-K preweighted Down arithmetic.
 *   - Zero PCIe read amplification: Block 0 reads each active mapped hidden row ONCE into
 *     L2 `FastQ8Block48` scratch (`<= 60 KiB` for `M=16, H=2560`), and all CTAs pull from L2.
 *   - Identical LDS footprint to M=1 (`<= 36 KiB`) via 16-entry Down tiling, compiling with
 *     zero memory register spills (`private_bytes == 0`) on both `gfx906` and `gfx1100`.
 *   - Empty-layer fast path (`live_entries == 0`): Block 0 publishes the return descriptor and
 *     system-release timeline before Barrier 0; all CTAs exit with zero hidden/route PCIe reads.
 *   - Supports both canonical FP32 direct-to-mapped returns (`GroupedMTPVerifier`, `MTPDraft`,
 *     `FP32Canonical`) and `FixedPoint32Adaptive16` folded returns (`MainPrefill` <= 16 rows).
 */
#pragma once

#include "backends/DeviceId.h"
#include "execution/moe/DeviceMoEOverlayServiceTelemetry.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/rocm/gemm/ROCmResidentMoEFFN.h"
#include "kernels/rocm/moe/ROCmMappedFollowerMoE.h"
#include "kernels/rocm/moe/ROCmNativeRuntimeBankView.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    struct DeviceMoELayerRuntime;
}

namespace llaminar2::rocm
{
    inline constexpr int kMaxMappedFollowerGroupedRows = 16;
    inline constexpr int kMaxMappedFollowerGroupedTopK = 16;
    inline constexpr int kMaxMappedFollowerGroupedEntries =
        kMaxMappedFollowerGroupedRows * kMaxMappedFollowerGroupedTopK; // 256

    /** @brief L2-resident multi-row broadcast header written by Block 0 before Barrier 0. */
    struct alignas(64) MappedFollowerGroupedHeader
    {
        std::uint32_t live_rows;
        std::uint32_t live_entries;
        std::uint32_t local_live_count;
        std::uint32_t expert_count;
        std::uint32_t use_prefill_wire;
        std::uint32_t num_groups;
        std::uint32_t next_gu_tile;
        std::uint32_t next_dn_tile;
        const native_runtime_abi::DeviceMoEExpertDescriptorView *experts_table;
        const std::uint8_t *local_compute_mask;
        std::int32_t entry_offsets[kMaxMappedFollowerGroupedRows + 1];
        std::int32_t row_ids[kMaxMappedFollowerGroupedRows];
        std::int32_t pad1[3];
        std::int32_t entry_row[kMaxMappedFollowerGroupedEntries];
        std::int32_t experts[kMaxMappedFollowerGroupedEntries];
        float weights[kMaxMappedFollowerGroupedEntries];
        std::int32_t original_slots[kMaxMappedFollowerGroupedEntries];
        std::int32_t group_expert[kMaxMappedFollowerGroupedEntries];
        std::uint16_t group_begin[kMaxMappedFollowerGroupedEntries];
        std::uint16_t grouped_entry_idx[kMaxMappedFollowerGroupedEntries];
        std::uint8_t group_cnt[kMaxMappedFollowerGroupedEntries];
    };
    static_assert(alignof(MappedFollowerGroupedHeader) == 64u);

    /**
     * @brief Byte layout of the serialized per-participant grouped follower scratch buffer.
     *
     * Sized once for `max_rows` (up to 16) and reused sequentially across all layers and all
     * `1..max_rows` follower shapes (`~475 KiB` total for `M=16, top_k=10, H=2560, F=640`).
     */
    struct MappedFollowerGroupedScratchLayout
    {
        static constexpr std::size_t kBarrierOffset = 0u;
        static constexpr std::size_t kHeaderOffset = 64u;
        static constexpr std::size_t kHeaderBytes =
            (sizeof(MappedFollowerGroupedHeader) + 63u) & ~std::size_t(63u);
        static constexpr std::size_t kHiddenQ8Offset = kHeaderOffset + kHeaderBytes;

        static constexpr std::size_t hiddenRowQ8Bytes(int d_model) noexcept
        {
            const std::size_t blocks = static_cast<std::size_t>(d_model) / 32u;
            return ((blocks * 48u) + 63u) & ~std::size_t(63u);
        }

        static constexpr std::size_t hiddenQ8Bytes(int max_rows, int d_model) noexcept
        {
            return static_cast<std::size_t>(max_rows) * hiddenRowQ8Bytes(d_model);
        }

        static constexpr std::size_t gatePartialsOffset(int max_rows, int d_model) noexcept
        {
            return kHiddenQ8Offset + hiddenQ8Bytes(max_rows, d_model);
        }

        static constexpr std::size_t totalBytes(
            int max_rows, int d_model, int top_k, int intermediate) noexcept
        {
            const std::size_t gate_bytes =
                static_cast<std::size_t>(max_rows) *
                static_cast<std::size_t>(top_k) *
                static_cast<std::size_t>(intermediate) * sizeof(float);
            return ((gatePartialsOffset(max_rows, d_model) + gate_bytes) + 63u) & ~std::size_t(63u);
        }
    };

    /** @brief Frozen arguments for one layer of the grouped M=2..16 ROCm mapped follower megakernel. */
    struct MappedFollowerMoEGroupedArgs
    {
        std::uint32_t *barrier_state = nullptr;
        MappedFollowerGroupedHeader *scratch_header = nullptr;
        void *scratch_hidden_q8 = nullptr;           ///< `physical_rows * hiddenRowQ8Bytes(H)` L2 Q8 scratch.
        float *scratch_gate_partials = nullptr;      ///< `physical_rows * top_k * F` FP32 SwiGLU scratch.
        MoEOverlayActivationDispatchConsumeLaunch dispatch_packet{};
        MoEOverlayActivationTimelineWaitDeviceBinding dispatch_acquire{};
        MoEOverlayActivationReturnPackLaunch return_packet{};
        MoEOverlayActivationTimelinePublishDeviceBinding return_publication{};
        MoEOverlayActivationTimelineWaitDeviceBinding admission_acquire{};
        DeviceMoELayerRuntime *runtime = nullptr;
        DeviceMoEOverlayServiceTelemetryCell *service_telemetry_layer = nullptr;
        DeviceMoEOverlayServiceTelemetrySample *service_telemetry_sample = nullptr;
        const MoEOverlayInferenceGraphRole *service_graph_role = nullptr;
        std::uint64_t wall_clock_ns_per_tick_q32 = 0u;
        int physical_rows = 0;
        int hidden_columns = 0;
        int routed_columns = 0;
        int experts = 0;
        int top_k = 0;
        ResidentMoEPartitionPolicy routed_gate_policy{};
        ResidentMoEPartitionPolicy routed_down_policy{};
        std::uint32_t gate_execution_mask = 0u;
        std::uint32_t down_execution_mask = 0u;
        std::uint32_t max_group_c = 4u;
        std::uint8_t has_admission_acquire = 0u;
        std::uint8_t observe_histogram = 1u;
    };

    /** @brief Lookup Shard 0 grouped follower specializations (standard K-quants & legacy). */
    const void *fastMappedFollowerMoEGroupedShard0Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept;

    /** @brief Lookup Shard 1 grouped follower specializations (IQ1/IQ2/IQ3/IQ4 & Unsloth mixed pairs). */
    const void *fastMappedFollowerMoEGroupedShard1Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept;

    /** @brief Return the explicit slow dynamic compatibility-layer grouped follower kernel. */
    const void *fastMappedFollowerMoEGroupedCompatFunction() noexcept;

    /** @brief Lookup only compile-time specialized non-compat grouped follower kernels. */
    inline const void *fastMappedFollowerMoEGroupedSpecializedFunction(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        if (const void *fn = fastMappedFollowerMoEGroupedShard0Function(gate_mask, down_mask))
            return fn;
        return fastMappedFollowerMoEGroupedShard1Function(gate_mask, down_mask);
    }

    /** @brief Return whether @p fn is the slow dynamic compatibility-layer grouped follower kernel. */
    inline bool isFastMappedFollowerMoEGroupedCompatFunction(const void *fn) noexcept
    {
        return fn != nullptr && fn == fastMappedFollowerMoEGroupedCompatFunction();
    }

    /** @brief Resolve the compiled grouped follower kernel (specialized first, then slow compat layer). */
    inline const void *fastMappedFollowerMoEGroupedKernelFunction(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        if (const void *fn = fastMappedFollowerMoEGroupedSpecializedFunction(gate_mask, down_mask))
            return fn;
        if (gate_mask != 0u && down_mask != 0u)
            return fastMappedFollowerMoEGroupedCompatFunction();
        return nullptr;
    }

    /**
     * @brief Validate geometry, resolve partition policies, and cold-admit the grouped follower megakernel.
     *
     * Reserves up to 6 CUs for concurrent dynamic expert movement and enforces
     * strict zero register spills (`private_bytes == 0`) before capture.
     */
    PreparedMappedFollowerMoE prepareMappedFollowerMoEGrouped(
        DeviceId device,
        MappedFollowerMoEGroupedArgs &args,
        std::uint64_t generation);

    /**
     * @brief Record the prepared grouped follower megakernel on an exact non-default HIP stream.
     */
    void launchMappedFollowerMoEGrouped(
        const PreparedMappedFollowerMoE &program,
        const MappedFollowerMoEGroupedArgs &args,
        void *stream,
        std::uint64_t generation);

} // namespace llaminar2::rocm
