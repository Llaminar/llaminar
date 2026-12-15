/**
 * @file PCIeEnumeration.h
 * @brief Full-path PCIe link segment enumeration via Linux sysfs.
 *
 * Exposes every ordered link segment `(bdf, parent_bdf, speed_gts, width)`
 * from root to endpoint without discarding equal-speed or faster ancestor
 * bridges, enabling exact rooted switch-fabric cut attribution across
 * concurrent GPU and host-staged transfers (Track 84).
 */
#pragma once

#include <string>
#include <vector>

namespace llaminar2
{
    namespace pcie_enumeration
    {
        /** @brief One observed PCIe link hop along a device's upstream ancestry. */
        struct PCIeLinkSegmentObservation
        {
            std::string bdf;        ///< PCI domain:bus:device.function of this link segment.
            std::string parent_bdf; ///< Immediate upstream bridge BDF (empty at root port).
            double speed_gts = 0.0; ///< Observed negotiated link speed in GT/s.
            int width = 0;          ///< Observed negotiated lane width (e.g., 8, 16).

            bool operator==(const PCIeLinkSegmentObservation &) const = default;
        };

        /**
         * @brief Read every observed link segment along a device's sysfs ancestry.
         * @param bdf Canonical PCI BDF (e.g., "0000:8f:00.0").
         * @return Segments ordered root-first `[root_port, ..., nearest_bridge, endpoint]`,
         *         retaining equal-speed and faster bridges. Empty if sysfs is unavailable.
         */
        std::vector<PCIeLinkSegmentObservation> read_pcie_link_segments_for_bdf(const std::string &bdf);

        /**
         * @brief Read every observed link segment for a numeric PCI domain/bus/device.
         * @return Segments ordered root-first `[root_port, ..., endpoint]`.
         */
        std::vector<PCIeLinkSegmentObservation> read_pcie_link_segments(
            int pci_domain, int pci_bus, int pci_device);

        /**
         * @brief Deduplicate segment observations by physical BDF, marking conflicts invalid.
         * @param observations Raw segment observations collected across endpoints on one host.
         * @return Unique physical BDF records; conflicting width/speed pairs yield width=0, speed_gts=0.
         */
        std::vector<PCIeLinkSegmentObservation> deduplicate_pcie_link_segments(
            const std::vector<PCIeLinkSegmentObservation> &observations);
    } // namespace pcie_enumeration
} // namespace llaminar2
