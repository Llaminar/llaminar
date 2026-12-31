/**
 * @file PCIDeviceLocality.h
 * @brief The NUMA node of a PCI device, by one rule for CUDA and ROCm.
 */
#pragma once

#include <fstream>
#include <string>

namespace llaminar2
{
    /**
     * @brief Read the NUMA node of a GPU from its sysfs entry.
     * @param numa_node_file `/sys/bus/pci/devices/<address>/numa_node`.
     * @param observed_nodes NUMA nodes of this host.
     * @return The node, or -1 when it is not known.
     *
     * An integrated GPU has no node of its own, and WSL2 has no entry for its GPU
     * at all. On a host with one node that node is the only possible answer. On a
     * host with several, an unknown node stays unknown and ownership is refused.
     */
    [[nodiscard]] inline int pciDeviceNUMANode(const std::string &numa_node_file, int observed_nodes)
    {
        int node = -1;
        std::ifstream file(numa_node_file);
        if (!(file >> node) || node < 0)
            return observed_nodes == 1 ? 0 : -1;
        return node;
    }
} // namespace llaminar2
