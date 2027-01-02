/**
 * @file CUDAPrefillCpuHandover.h
 * @brief One cooperative launch that hands a prefill layer's CPU-routed rows to every CPU expert service.
 *
 * A continuation root serves two kinds of CPU consumers: remote ranks read a mapped sparse packet, the
 * colocated CPU reads a mapped ticket. Separate publishers needed nine kernels per layer and always sent the
 * ticket at bucket capacity. This program sends live routes and CPU-routed live rows only.
 *
 * The program records no grid control of its own. Its size depends on the initial live row count alone, so
 * the owner of the layer's shared prefill selector sizes it together with the compute grids.
 */
#pragma once

#include "execution/moe/MoEOverlayActivationPacketABI.h"

#include <cstdint>
#include <span>

#if defined(__CUDACC__)
#define LLAMINAR_CPU_HANDOVER_HD __host__ __device__
#else
#define LLAMINAR_CPU_HANDOVER_HD
#endif

namespace llaminar2::cuda_moe_packet
{
    /** @brief One remote CPU lane: its packet and the system release behind the whole payload. */
    struct PrefillCpuHandoverLane
    {
        MoEOverlayActivationDispatchPackLaunch pack{};
        MoEOverlayActivationTimelinePublishDeviceBinding publication{};
    };

    /** @brief Mapped fields of the colocated CPU ticket, and the release that publishes them. */
    struct PrefillCpuTicket
    {
        std::int32_t *liveRows = nullptr;
        std::uint64_t *placementEpoch = nullptr;
        const std::uint64_t *requestEpoch = nullptr; ///< Device word pinned by this request, source of placementEpoch.
        float *experts = nullptr;                    ///< [capacity, topK]
        float *weights = nullptr;                    ///< [capacity, topK]
        float *hidden = nullptr;                     ///< [capacity, width]; rows without a CPU route keep old bytes.
        MoEOverlayActivationTimelinePublishDeviceBinding publication{};
    };

    /** @brief Immutable operands of one captured hand-over. */
    struct PrefillCpuHandoverArguments
    {
        const PrefillCpuHandoverLane *lanes = nullptr; ///< Device array of laneCount entries.
        std::uint32_t laneCount = 0u;
        std::uint32_t resident = 0u; ///< Grid cap, sealed by preparePrefillCpuHandover().
        PrefillCpuTicket ticket{};
        const float *hidden = nullptr;
        const float *experts = nullptr;
        const float *weights = nullptr;
        const std::int32_t *participants = nullptr; ///< Final [capacity, topK] ledger; negative means a CPU expert.
        const std::int32_t *liveRows = nullptr;
        std::int32_t capacity = 0;
        std::int32_t topK = 0;
        std::int32_t width = 0;
    };

    /** @brief A hand-over whose operands and residency were admitted before capture. */
    struct PrefillCpuHandoverProgram
    {
        PrefillCpuHandoverArguments arguments{};
        const void *function = nullptr;
        unsigned threads = 0u;
    };

    /**
     * @return Blocks for this many live rows. One block remains without rows, because every consumer
     *         still waits for its release and would stall the next layer.
     */
    [[nodiscard]] LLAMINAR_CPU_HANDOVER_HD constexpr unsigned prefillCpuHandoverBlocks(
        unsigned rows, unsigned resident) noexcept
    {
        return rows == 0u ? 1u : rows < resident ? rows : resident;
    }

    /**
     * @brief Check the complete operand image and seal the resident grid.
     * @param device_ordinal Device that owns every source and device array.
     * @param arguments Operands without a resident grid.
     * @param lanes Host copy of the uploaded lane array, for validation.
     * @return Program with a nonzero resident grid.
     * @throws std::invalid_argument If a lane, the ticket or the residency is incomplete or inconsistent.
     */
    [[nodiscard]] PrefillCpuHandoverProgram preparePrefillCpuHandover(int device_ordinal,
        PrefillCpuHandoverArguments arguments, std::span<const PrefillCpuHandoverLane> lanes);
}

#undef LLAMINAR_CPU_HANDOVER_HD
