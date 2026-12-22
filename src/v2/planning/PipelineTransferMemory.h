/**
 * @file PipelineTransferMemory.h
 * @brief Useful pipeline message geometry and exact cross-backend mapped storage BOM.
 *
 * An adjacent boundary has one forward activation slot and one reverse metadata
 * slot. Each GPU leader owns two private cursors. Host bounce allocation affinity
 * follows `preferredPipelineHostEndpoint()`: on heterogeneous CUDA<->ROCm edges
 * both directional bounce pages reside on the CUDA socket (eliminating NVIDIA's
 * ~6-10 us remote-NUMA UPI penalty on both forward activations and reverse packed
 * metadata while AMD MI50 accesses cross-NUMA cleanly); homogeneous cross-rank
 * edges place each directional page on its Consumer socket.
 * This is a typed BOM input, not an admission authority or live allocation ledger.
 */
#pragma once
#include "backends/DeviceType.h"
#include "transfer/CapturedTransferChannelProtocol.h"
#include <cstddef>
#include <cstdint>

namespace llaminar2
{
/** @brief Which layer interval owns one endpoint of an adjacent boundary. */
enum class PipelineBoundarySide : std::uint8_t
{
    EarlierDomain, ///< Publishes forward activation; consumes reverse metadata.
    LaterDomain,   ///< Publishes reverse metadata; consumes forward activation.
};

/** @brief Typed adjacent captured GPU boundary carrying both side and peer backend identity. */
struct CapturedPipelineBoundary
{
    PipelineBoundarySide side = PipelineBoundarySide::EarlierDomain;
    DeviceType peer_type = DeviceType::CPU;

    [[nodiscard]] constexpr bool operator==(const CapturedPipelineBoundary &) const noexcept = default;
};

/**
 * @brief Hardware-grounded cross-NUMA mapped host bounce endpoint selection.
 *
 * Measured across dual-socket heterogeneous `2xRTX 3090 (NUMA-0) <-> 4xMI50 (NUMA-1)`:
 * placing the mapped host bounce page on the CUDA socket strictly wins in BOTH
 * stage orders (`ROCm->CUDA` Consumer: `-9.1 us` 40KB, `-1.4 us` 320KB;
 * `CUDA->ROCm` Producer: `-5.9 us` 40KB, `-4.9 us` 320KB, `-11.6 us` 24MB;
 * packed metadata: `-9.8 us`). Homogeneous cross-rank edges default to Consumer-NUMA.
 */
[[nodiscard]] constexpr CapturedTransferEndpoint preferredPipelineHostEndpoint(
    DeviceType producer_type, DeviceType consumer_type) noexcept
{
    return (producer_type == DeviceType::CUDA && consumer_type == DeviceType::ROCm)
        ? CapturedTransferEndpoint::Producer
        : CapturedTransferEndpoint::Consumer;
}

/** @brief Exact whether this endpoint owns mapped host pages on a captured boundary. */
[[nodiscard]] constexpr bool pipelineBoundaryOwnsHostMemory(
    const CapturedPipelineBoundary &boundary, DeviceType local_type) noexcept
{
    const DeviceType earlier = (boundary.side == PipelineBoundarySide::EarlierDomain) ? local_type : boundary.peer_type;
    const DeviceType later = (boundary.side == PipelineBoundarySide::EarlierDomain) ? boundary.peer_type : local_type;
    const bool owns_activation =
        (preferredPipelineHostEndpoint(earlier, later) == CapturedTransferEndpoint::Producer)
            ? (boundary.side == PipelineBoundarySide::EarlierDomain)
            : (boundary.side == PipelineBoundarySide::LaterDomain);
    const bool owns_metadata =
        (preferredPipelineHostEndpoint(later, earlier) == CapturedTransferEndpoint::Producer)
            ? (boundary.side == PipelineBoundarySide::LaterDomain)
            : (boundary.side == PipelineBoundarySide::EarlierDomain);
    return owns_activation || owns_metadata;
}

/** @brief Exact geometry consumed by both memory admission and materialization. */
struct PipelineTransferMemory
{
    std::size_t activation_capacity_bytes;
    std::size_t metadata_capacity_bytes;
    std::size_t device_bytes_per_boundary;
    std::size_t host_bytes_per_boundary;
    std::size_t activation_host_bytes;
    std::size_t metadata_host_bytes;

    /** @brief Exact mapped host bytes owned by this endpoint on one captured boundary. */
    [[nodiscard]] constexpr std::size_t hostBytesForBoundary(
        const CapturedPipelineBoundary &boundary, DeviceType local_type) const noexcept
    {
        const DeviceType earlier = (boundary.side == PipelineBoundarySide::EarlierDomain) ? local_type : boundary.peer_type;
        const DeviceType later = (boundary.side == PipelineBoundarySide::EarlierDomain) ? boundary.peer_type : local_type;
        const bool owns_activation =
            (preferredPipelineHostEndpoint(earlier, later) == CapturedTransferEndpoint::Producer)
                ? (boundary.side == PipelineBoundarySide::EarlierDomain)
                : (boundary.side == PipelineBoundarySide::LaterDomain);
        const bool owns_metadata =
            (preferredPipelineHostEndpoint(later, earlier) == CapturedTransferEndpoint::Producer)
                ? (boundary.side == PipelineBoundarySide::LaterDomain)
                : (boundary.side == PipelineBoundarySide::EarlierDomain);
        return (owns_activation ? activation_host_bytes : 0u) +
            (owns_metadata ? metadata_host_bytes : 0u);
    }

    /** @brief Size both directions from the actual retained graph envelope.
     * @param width Full replicated FP32 activation row width, not its TP shard.
     * @param prefill_rows Largest retained physical prefill graph.
     * @param verifier_rows Retained grouped verifier rows; one with MTP off.
     * @return TransferEngine's exact page-rounded mappings and private cursors.
     * @throws std::invalid_argument for a zero dimension.
     * @throws std::overflow_error for unrepresentable physical allocation sizes. */
    static PipelineTransferMemory forRows(std::size_t width, std::size_t prefill_rows,
        std::size_t verifier_rows);
    /** @brief Resolve useful native message maxima without quoting mapped payload/control storage.
     * @param width Actual full residual row width. @param prefill_rows Admitted prefill row maximum.
     * @param verifier_rows Admitted exact verifier maximum. @return Useful maxima and zero mapped storage.
     */
    static PipelineTransferMemory nativeForRows(std::size_t width, std::size_t prefill_rows,
        std::size_t verifier_rows);
    /** @return Exact participant-private device receipt/header/error bytes for an incoming native TP fanout. */
    static std::size_t fanoutDeviceBytes() noexcept;
    /** @return Exact page-rounded immutable native fanout operand backing per receiving TP member. */
    static std::size_t fanoutHostBytes();
};
}
