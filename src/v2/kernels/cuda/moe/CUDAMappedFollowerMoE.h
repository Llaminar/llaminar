/**
 * @file CUDAMappedFollowerMoE.h
 * @brief Single-kernel resident CUDA mapped-overlay follower megakernel interface.
 *
 * Symmetric CUDA counterpart to `ROCmMappedFollowerMoE`, collapsing the full
 * per-layer mapped follower pipeline (`DispatchConsume -> MoEExpertCompute ->
 * ReturnPack`, including timeline acquire/release, cooperative dispatch
 * validation, RCU execution-bank acquisition, histogram observation, hidden Q8
 * quantization, paired Gate+Up+SwiGLU-Q8, direct-to-mapped preweighted Down,
 * and device service telemetry) into ONE resident cooperative CUDA megakernel
 * per layer (`~52` captured nodes across a 48-layer model).
 *
 * Supports all three production execution regimes in one unified contract:
 *   - Single-row decode (`M = 1`, `CompactRows`, FP32 wire).
 *   - Grouped MTP verification (`M = 2..16`, `SharedPhysicalRows` or
 *     `CompactRows`, strict 0-ULP byte-identical to serial `M = 1` and staged
 *     `CUDAMoEKernel` via the exact 16-partition ordered-K tree).
 *   - Prefill (`M <= 512` and arbitrary bounded `M`, supporting both standard
 *     FP32 wire and `FixedPoint32Adaptive16` + ExactQ8 prefill wire compaction).
 *
 * Complete coverage across all 19 NativeQuantised physical codebooks (all 18
 * sub-byte/K/IQ/MXFP4/Q2_0 codebooks + `Q8_0`), zero memory spills on `sm_86`,
 * zero fallback paths, and zero hot-path allocations or host synchronizations.
 */
#pragma once

#include "backends/DeviceId.h"
#include "execution/moe/DeviceMoEOverlayServiceTelemetry.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "kernels/common/NativeCooperativeKernel.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    struct DeviceMoELayerRuntime;
}

namespace llaminar2::cuda::mapped_follower_moe
{
    /** @brief Sentinel template codebook activating the 19-codebook dynamic compat switch. */
    inline constexpr std::uint8_t kDynamicCodebook = 255u;

    /** @brief Maximum supported `top_k` routes per row. */
    inline constexpr int kMaxTopK = 16;

    /**
     * @brief Device-resident broadcast header written by Block 0 before Barrier 0.
     *
     * Trivial POD shared between L2 scratch and per-CTA `__shared__` memory.
     */
    struct alignas(64) MappedFollowerHeader
    {
        std::uint32_t live_rows;
        std::uint32_t live_entries;
        std::uint32_t local_live_count;
        std::uint32_t expert_count;
        std::uint32_t valid_active;
        std::uint32_t use_q8_wire;
        std::uint32_t use_fp_return;
        std::uint32_t hist_source;
        const void *experts_table;       ///< Opaque `const DeviceMoEExpertDescriptorView *`.
        const std::uint8_t *local_compute_mask;
        std::uint32_t num_groups;
        std::uint32_t pad0;
        std::uint64_t pad1;
    };
    static_assert(sizeof(MappedFollowerHeader) == 64u &&
                  alignof(MappedFollowerHeader) == 64u);

    /**
     * @brief Byte layout of one serialized per-participant CUDA follower scratch buffer.
     *
     * Allocated once per CUDA follower participant at `max_rows` (immutable
     * device address across serial `M=1`, `M=2..16`, and `Prefill` graph
     * families) via `TransferEngine`/`PhysicalMemoryAuthority`, and reused
     * sequentially across all layers of each captured follower graph.
     */
    struct MappedFollowerScratchLayout
    {
        static constexpr std::size_t align64(std::size_t n) noexcept
        {
            return (n + 63u) & ~std::size_t(63u);
        }

        std::size_t header_offset = 0u;
        std::size_t row_ids_offset = 0u;
        std::size_t entry_offsets_offset = 0u;
        std::size_t entry_row_offset = 0u;
        std::size_t entry_expert_offset = 0u;
        std::size_t entry_weight_offset = 0u;
        std::size_t entry_orig_slot_offset = 0u;
        std::size_t hidden_q8_codes_offset = 0u;
        std::size_t hidden_q8_scales_offset = 0u;
        std::size_t swiglu_q8_codes_offset = 0u;
        std::size_t swiglu_q8_scales_offset = 0u;
        std::size_t row_fixed32_offset = 0u;
        std::size_t group_eid_offset = 0u;
        std::size_t group_meta_offset = 0u;
        std::size_t sorted_entries_offset = 0u;
        std::size_t total_bytes = 0u;

        static constexpr MappedFollowerScratchLayout compute(
            int max_rows, int d_model, int top_k, int intermediate) noexcept
        {
            MappedFollowerScratchLayout l{};
            if (max_rows <= 0 || d_model <= 0 || top_k <= 0 || intermediate <= 0 ||
                (d_model & 31) != 0 || (intermediate & 31) != 0)
            {
                return l;
            }
            const std::size_t rows = static_cast<std::size_t>(max_rows);
            const std::size_t entries = rows * static_cast<std::size_t>(top_k);
            const std::size_t H = static_cast<std::size_t>(d_model);
            const std::size_t F = static_cast<std::size_t>(intermediate);

            std::size_t cur = 0u;
            l.header_offset = cur;
            cur += align64(sizeof(MappedFollowerHeader));

            l.row_ids_offset = cur;
            cur += align64(rows * sizeof(std::int32_t));

            l.entry_offsets_offset = cur;
            cur += align64((rows + 1u) * sizeof(std::int32_t));

            l.entry_row_offset = cur;
            cur += align64(entries * sizeof(std::int32_t));

            l.entry_expert_offset = cur;
            cur += align64(entries * sizeof(std::int32_t));

            l.entry_weight_offset = cur;
            cur += align64(entries * sizeof(float));

            l.entry_orig_slot_offset = cur;
            cur += align64(entries * sizeof(std::int32_t));

            l.hidden_q8_codes_offset = cur;
            cur += align64(rows * H * sizeof(std::int8_t));

            l.hidden_q8_scales_offset = cur;
            cur += align64(rows * (H / 32u) * sizeof(float));

            l.swiglu_q8_codes_offset = cur;
            cur += align64(entries * F * sizeof(std::int8_t));

            l.swiglu_q8_scales_offset = cur;
            cur += align64(entries * (F / 32u) * sizeof(float));

            l.row_fixed32_offset = cur;
            cur += align64(rows * H * sizeof(std::int32_t));

            l.group_eid_offset = cur;
            cur += align64(entries * sizeof(std::int32_t));

            l.group_meta_offset = cur;
            cur += align64(entries * sizeof(std::uint32_t));

            l.sorted_entries_offset = cur;
            cur += align64(entries * sizeof(std::int32_t));

            l.total_bytes = cur;
            return l;
        }

        static constexpr std::size_t totalBytes(
            int max_rows, int d_model, int top_k, int intermediate) noexcept
        {
            return compute(max_rows, d_model, top_k, intermediate).total_bytes;
        }
    };

    /** @brief Frozen capture-safe operands for one layer of `CUDAMappedFollowerMoE`. */
    struct MappedFollowerMoEArgs
    {
        MappedFollowerHeader *scratch_header = nullptr;
        std::int32_t *scratch_row_ids = nullptr;
        std::int32_t *scratch_entry_offsets = nullptr;
        std::int32_t *scratch_entry_row = nullptr;
        std::int32_t *scratch_entry_expert = nullptr;
        float *scratch_entry_weight = nullptr;
        std::int32_t *scratch_entry_orig_slot = nullptr;
        std::int8_t *scratch_hidden_q8_codes = nullptr;
        float *scratch_hidden_q8_scales = nullptr;
        std::int8_t *scratch_swiglu_q8_codes = nullptr;
        float *scratch_swiglu_q8_scales = nullptr;
        std::int32_t *scratch_row_fixed32 = nullptr;
        std::int32_t *scratch_group_eid = nullptr;
        std::uint32_t *scratch_group_meta = nullptr;
        std::int32_t *scratch_sorted_entries = nullptr;

        MoEOverlayActivationDispatchConsumeLaunch dispatch{};
        MoEOverlayActivationReturnPackLaunch returned{};
        MoEOverlayActivationTimelineWaitDeviceBinding admission_acquire{};
        MoEOverlayActivationTimelineWaitDeviceBinding dispatch_acquire{};
        MoEOverlayActivationTimelinePublishDeviceBinding return_publication{};

        DeviceMoELayerRuntime *runtime = nullptr;
        DeviceMoEOverlayServiceTelemetryCell *service_telemetry_layer = nullptr;
        DeviceMoEOverlayServiceTelemetrySample *service_telemetry_sample = nullptr;
        const MoEOverlayInferenceGraphRole *service_graph_role = nullptr;

        int hidden_columns = 0;
        int routed_columns = 0;
        int experts = 0;
        int top_k = 0;
        int physical_rows = 0;
        std::uint32_t gate_execution_mask = 0u;
        std::uint32_t down_execution_mask = 0u;
        std::uint8_t has_admission_acquire = 0u;
        std::uint8_t observe_histogram = 1u;
    };

    /** @brief Bind all scratch pointers in @p args from a validated base pointer. */
    inline void bindScratchPointers(
        MappedFollowerMoEArgs &args,
        std::uint8_t *scratch_base,
        const MappedFollowerScratchLayout &layout) noexcept
    {
        args.scratch_header = reinterpret_cast<MappedFollowerHeader *>(scratch_base + layout.header_offset);
        args.scratch_row_ids = reinterpret_cast<std::int32_t *>(scratch_base + layout.row_ids_offset);
        args.scratch_entry_offsets = reinterpret_cast<std::int32_t *>(scratch_base + layout.entry_offsets_offset);
        args.scratch_entry_row = reinterpret_cast<std::int32_t *>(scratch_base + layout.entry_row_offset);
        args.scratch_entry_expert = reinterpret_cast<std::int32_t *>(scratch_base + layout.entry_expert_offset);
        args.scratch_entry_weight = reinterpret_cast<float *>(scratch_base + layout.entry_weight_offset);
        args.scratch_entry_orig_slot = reinterpret_cast<std::int32_t *>(scratch_base + layout.entry_orig_slot_offset);
        args.scratch_hidden_q8_codes = reinterpret_cast<std::int8_t *>(scratch_base + layout.hidden_q8_codes_offset);
        args.scratch_hidden_q8_scales = reinterpret_cast<float *>(scratch_base + layout.hidden_q8_scales_offset);
        args.scratch_swiglu_q8_codes = reinterpret_cast<std::int8_t *>(scratch_base + layout.swiglu_q8_codes_offset);
        args.scratch_swiglu_q8_scales = reinterpret_cast<float *>(scratch_base + layout.swiglu_q8_scales_offset);
        args.scratch_row_fixed32 = reinterpret_cast<std::int32_t *>(scratch_base + layout.row_fixed32_offset);
        args.scratch_group_eid = reinterpret_cast<std::int32_t *>(scratch_base + layout.group_eid_offset);
        args.scratch_group_meta = reinterpret_cast<std::uint32_t *>(scratch_base + layout.group_meta_offset);
        args.scratch_sorted_entries = reinterpret_cast<std::int32_t *>(scratch_base + layout.sorted_entries_offset);
    }

    /** @brief Cold-admitted resident cooperative launch state for one CUDA follower layer. */
    struct PreparedMappedFollowerMoE
    {
        DeviceId device;
        std::uint64_t generation;
        const void *fn;
        unsigned grid;
        NativeCooperativeKernelAdmission admission;
        bool is_compat;
    };

    /** @brief Lookup Shard 0 specialized CUDA follower kernels (standard K-quants, legacy, Q8_0, MXFP4, Q2_0). */
    const void *cudaMappedFollowerMoEShard0Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept;

    /** @brief Lookup Shard 1 specialized CUDA follower kernels (IQ1/IQ2/IQ3/IQ4 and Unsloth QFN mixed/split pairs). */
    const void *cudaMappedFollowerMoEShard1Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept;

    /** @brief Return the complete 19-codebook dynamic compatibility-layer CUDA follower kernel. */
    const void *cudaMappedFollowerMoECompatFunction() noexcept;

    /** @brief Lookup compile-time specialized non-compat CUDA mapped follower kernels. */
    inline const void *cudaMappedFollowerMoESpecializedFunction(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        if (const void *fn = cudaMappedFollowerMoEShard0Function(gate_mask, down_mask))
            return fn;
        return cudaMappedFollowerMoEShard1Function(gate_mask, down_mask);
    }

    /** @brief Return whether @p fn is the 19-codebook dynamic compatibility kernel. */
    inline bool isCUDAMappedFollowerMoECompatFunction(const void *fn) noexcept
    {
        return fn != nullptr && fn == cudaMappedFollowerMoECompatFunction();
    }

    /** @brief Resolve the compiled CUDA mapped follower kernel (specialized first, then complete compat). */
    inline const void *cudaMappedFollowerMoEKernelFunction(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        if (const void *fn = cudaMappedFollowerMoESpecializedFunction(gate_mask, down_mask))
            return fn;
        if (gate_mask != 0u && down_mask != 0u)
            return cudaMappedFollowerMoECompatFunction();
        return nullptr;
    }

    /**
     * @brief Cold-admit a resident cooperative CUDA mapped follower layer.
     *
     * Initializes CUDA IQ lookup tables, reserves SMs for concurrent dynamic
     * expert movement / peer transfer co-residency, and enforces strict zero
     * private memory (`localSizeBytes == 0`) before graph capture.
     */
    PreparedMappedFollowerMoE prepareMappedFollowerMoE(
        DeviceId device,
        const MappedFollowerMoEArgs &args,
        std::uint64_t generation);

    /**
     * @brief Record the prepared resident CUDA follower megakernel on an exact non-default stream.
     *
     * When `args.has_admission_acquire != 0` (Stage 0 only), enqueues the
     * lightweight 1-warp Stage-0 admission & grant initializer immediately
     * before Layer 0 so the 48-layer follower graph stays within ~52 total
     * captured nodes with zero spills.
     */
    void launchMappedFollowerMoE(
        const PreparedMappedFollowerMoE &program,
        const MappedFollowerMoEArgs &args,
        void *stream,
        std::uint64_t generation);

} // namespace llaminar2::cuda::mapped_follower_moe
