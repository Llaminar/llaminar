/**
 * @file ROCmMappedFollowerMoE.h
 * @brief Single-kernel resident ROCm mapped-overlay follower megakernel interface.
 *
 * Collapses the entire per-layer follower pipeline on ROCm participants (10 separate
 * kernels per layer: single-row dispatch acquire/validate/materialize, float-to-int,
 * runtime route selection, runtime descriptor materialization, Q8 hidden quantize,
 * Gate/Up partial + reduce/SwiGLU, Down partial + reduce, return pack/release, and
 * dynamic service telemetry begin/finish) into ONE cooperative resident megakernel
 * per layer across arbitrary ROCm topologies and all 18 NativeQuantised codebooks.
 *
 * Key architectural properties:
 *   - Wave-overlapped Phase 0 & empty-layer fast path: Wave 0 polls the mapped
 *     dispatch signal in parallel with Wave 3 preloading the 128B HBM2 grant and
 *     runtime bank view, followed by a 3-wave coalesced PCIe metadata burst.
 *     When `live_entries == 0`, Block 0 skips Phase 0b hidden PCIe reads, immediately
 *     publishes the return descriptor + system-release timeline before Barrier 0,
 *     and exits in <2 us with zero PCIe activation traffic.
 *   - Early-woken parallel Phase 0b & GFX9 DPP quantization: as soon as `live_rows > 0`
 *     arrives on Block 0, CTAs 1..p0b_ctas stream `hidden_rows_fp32` ONCE via coalesced
 *     128-bit non-temporal loads and quantize into L2-resident SoA Q8 via GFX9 DPP
 *     reductions (`0-ULP` bit-exact) while Block 0 validates metadata and masks routes.
 *   - Runtime-adaptive single-round P1/P2 & hoisted return descriptor: adapts tile
 *     width across `le` (16c×16q FP32 -> 32c×16q vs 32c×8q SoA Q8 -> 128c×4q on 512t)
 *     to keep both Gate/Up and Down inside 1 resident wave round, overlaps the 80B PCIe
 *     `return_descriptor` store with P2 weight streaming, and uses producer-only weighted
 *     grid barriers (`words[6,7,8,9]` disjoint from `Grouped` `words[0,2,4,10,12]`).
 *   - Dynamic expert movement (RCU bank flips) and service telemetry remain 100%
 *     device-resident with declarative 6-CU co-residency reservation and 0 spills.
 */
#pragma once

#include "backends/DeviceId.h"
#include "execution/moe/DeviceMoEOverlayServiceTelemetry.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/rocm/gemm/ROCmResidentMoEFFN.h"
#include "kernels/rocm/moe/ROCmNativeRuntimeBankView.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    struct DeviceMoELayerRuntime;
}

namespace llaminar2::rocm
{
    /** @brief L2-resident broadcast header written by Block 0 before Barrier 0 (trivial POD for __shared__). */
    struct alignas(64) MappedFollowerScratchHeader
    {
        std::uint32_t live_entries;
        std::uint32_t local_live_count;
        std::uint32_t expert_count;
        std::uint32_t pad0;
        std::int32_t experts[16];
        float weights[16];
        std::int32_t original_slots[16];
        const native_runtime_abi::DeviceMoEExpertDescriptorView *experts_table;
        const std::uint8_t *local_compute_mask;
    };
    static_assert(sizeof(MappedFollowerScratchHeader) <= 256u &&
                  alignof(MappedFollowerScratchHeader) == 64u);

    /**
     * @brief Byte layout of the serialized per-participant device scratch buffer.
     *
     * One ~30 KB buffer per ROCm follower participant is allocated once via
     * TransferEngine/PhysicalMemoryAuthority and reused sequentially across all
     * layers of the single-row follower graph.
     */
    struct MappedFollowerScratchLayout
    {
        static constexpr std::size_t kBarrierOffset = 0u;
        static constexpr std::size_t kHeaderOffset = 64u;
        static constexpr std::size_t kHiddenQ8Offset = 320u;

        static constexpr std::size_t hiddenQ8Bytes(int d_model) noexcept
        {
            const std::size_t blocks = static_cast<std::size_t>(d_model) / 32u;
            return ((blocks * 48u) + 63u) & ~std::size_t(63u);
        }

        static constexpr std::size_t gatePartialsOffset(int d_model) noexcept
        {
            return kHiddenQ8Offset + hiddenQ8Bytes(d_model);
        }

        static constexpr std::size_t rowFixed32Offset(int d_model, int top_k, int intermediate) noexcept
        {
            const std::size_t gate_bytes =
                static_cast<std::size_t>(top_k) * static_cast<std::size_t>(intermediate) * sizeof(float);
            return ((gatePartialsOffset(d_model) + gate_bytes) + 63u) & ~std::size_t(63u);
        }

        static constexpr std::size_t totalBytes(int d_model, int top_k, int intermediate) noexcept
        {
            const std::size_t fixed_bytes = static_cast<std::size_t>(d_model) * sizeof(std::int32_t);
            return ((rowFixed32Offset(d_model, top_k, intermediate) + fixed_bytes) + 63u) & ~std::size_t(63u);
        }
    };

    /** @brief Frozen arguments for one layer of the resident ROCm mapped follower megakernel. */
    struct MappedFollowerMoEArgs
    {
        std::uint32_t *barrier_state = nullptr;            ///< Zero-initialized 64B resident barrier words.
        MappedFollowerScratchHeader *scratch_header = nullptr;
        void *scratch_hidden_q8 = nullptr;                 ///< `(H / 32) * 48` B L2 Q8 hidden scratch.
        float *scratch_gate_partials = nullptr;            ///< `top_k * F` FP32 SwiGLU scratch.
        std::int32_t *scratch_row_fixed32 = nullptr;       ///< `H` int32 L2 accumulator for FixedPoint32Adaptive16 single-row return.
        MoEOverlayActivationSingleRowDispatchConsumeLaunch dispatch_launch{};
        MoEOverlayActivationSingleRowReturnPackLaunch return_launch{};
        MoEOverlayActivationTimelineWaitDeviceBinding admission_acquire{};
        DeviceMoELayerRuntime *runtime = nullptr;
        DeviceMoEOverlayServiceTelemetryCell *service_telemetry_layer = nullptr;
        DeviceMoEOverlayServiceTelemetrySample *service_telemetry_sample = nullptr;
        const MoEOverlayInferenceGraphRole *service_graph_role = nullptr;
        std::uint64_t wall_clock_ns_per_tick_q32 = 0u;     ///< Precomputed ceil((1e6 << 32) / clock_rate_khz) to avoid __udivdi3.
        int hidden_columns = 0;
        int routed_columns = 0;
        int experts = 0;
        int top_k = 0;
        ResidentMoEPartitionPolicy routed_gate_policy{};
        ResidentMoEPartitionPolicy routed_down_policy{};
        std::uint32_t gate_execution_mask = 0u;
        std::uint32_t down_execution_mask = 0u;
        std::uint8_t has_admission_acquire = 0u;
        std::uint8_t observe_histogram = 1u;
    };

    /** @brief Cold-admitted resident launch state for one ROCm mapped follower layer. */
    struct PreparedMappedFollowerMoE
    {
        DeviceId device = DeviceId::invalid();
        std::uint64_t generation = 0u;
        const void *fn = nullptr;
        unsigned grid = 0u;
        unsigned block_dim = 128u;
        unsigned dynamic_bytes = 0u;
        NativeCooperativeKernelResources resources{};
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Return the compile-time block thread count (`512` or `256`) for the single-row follower kernel. */
    unsigned fastMappedFollowerMoEKernelBlockDim(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept;

    /** @brief Lookup Shard 0 mapped follower specializations (standard K-quants & legacy). */
    const void *fastMappedFollowerMoEShard0Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept;

    /** @brief Lookup Shard 1 mapped follower specializations (IQ1/IQ2/IQ3/IQ4 & Unsloth mixed pairs). */
    const void *fastMappedFollowerMoEShard1Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept;

    /** @brief Return the explicit slow dynamic compatibility-layer follower kernel. */
    const void *fastMappedFollowerMoECompatFunction() noexcept;

    /** @brief Lookup only compile-time specialized non-compat mapped follower kernels. */
    inline const void *fastMappedFollowerMoESpecializedFunction(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        if (const void *fn = fastMappedFollowerMoEShard0Function(gate_mask, down_mask))
            return fn;
        return fastMappedFollowerMoEShard1Function(gate_mask, down_mask);
    }

    /** @brief Return whether @p fn is the slow dynamic compatibility-layer follower kernel. */
    inline bool isFastMappedFollowerMoECompatFunction(const void *fn) noexcept
    {
        return fn != nullptr && fn == fastMappedFollowerMoECompatFunction();
    }

    /** @brief Resolve the compiled resident follower kernel (specialized first, then slow compat layer). */
    inline const void *fastMappedFollowerMoEKernelFunction(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        if (const void *fn = fastMappedFollowerMoESpecializedFunction(gate_mask, down_mask))
            return fn;
        if (gate_mask != 0u && down_mask != 0u)
            return fastMappedFollowerMoECompatFunction();
        return nullptr;
    }

    /**
     * @brief Validate geometry, resolve partition policies, and cold-admit the follower megakernel.
     *
     * Reserves up to 6 CUs for concurrent dynamic expert movement and enforces
     * strict zero register spills (`private_bytes == 0`) before capture.
     */
    PreparedMappedFollowerMoE prepareMappedFollowerMoE(
        DeviceId device,
        MappedFollowerMoEArgs &args,
        std::uint64_t generation);

    /**
     * @brief Record the prepared resident follower megakernel on an exact non-default HIP stream.
     */
    void launchMappedFollowerMoE(
        const PreparedMappedFollowerMoE &program,
        const MappedFollowerMoEArgs &args,
        void *stream,
        std::uint64_t generation);

} // namespace llaminar2::rocm
