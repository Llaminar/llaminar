/**
 * @file VisionTowerMemoryDemand.h
 * @brief Typed physical-memory BOM input of a request vision tower (--mmproj).
 *
 * A vision tower contributes two typed owner lines to the rank's
 * PhysicalMemoryAuthority plan, never a private reserve:
 *  - PhysicalMemoryOwner::VisionHostTower on the rank's CPU allocator: the host
 *    tower's weights and encode workspace (host placement), or the transient
 *    parsed projector during device load plus the request preprocessing
 *    workspace (device placement);
 *  - PhysicalMemoryOwner::VisionDeviceTower on the continuation GPU: the device
 *    tower's resident weights and its one-image workspace, claimed by the
 *    tower itself when it is created.
 * The model-specific owner computes the bytes from projector metadata; ordinary
 * and ExpertOverlay admission both apply them through bytesFor().
 */
#pragma once

#include "backends/DeviceId.h"
#include "planning/PhysicalMemoryBOM.h"

#include <cstddef>

namespace llaminar2
{
/** @brief Vision tower bytes per physical owner line. */
struct VisionTowerMemoryDemand
{
    DeviceId device_tower = DeviceId::invalid(); ///< GPU holding the device tower; invalid for a host tower.
    std::size_t device_bytes = 0;                ///< VisionDeviceTower bytes on @ref device_tower.
    std::size_t host_bytes = 0;                  ///< VisionHostTower bytes on the rank's CPU allocator.

    /**
     * @brief Bytes this demand places on one admitted resource and owner.
     * @param resource Allocator device of a BOM resource.
     * @param owner VisionHostTower or VisionDeviceTower (others return 0).
     */
    [[nodiscard]] std::size_t bytesFor(DeviceId resource, PhysicalMemoryOwner owner) const noexcept
    {
        if (owner == PhysicalMemoryOwner::VisionHostTower && resource.is_cpu()) return host_bytes;
        if (owner == PhysicalMemoryOwner::VisionDeviceTower && device_tower.is_gpu() && resource == device_tower)
            return device_bytes;
        return 0;
    }
};
} // namespace llaminar2
