/**
 * @file RecordedCUDAHardware.h
 * @brief Recorded physical CUDA cards for device-free planning and weightless graph tests.
 *
 * Planning and DeepSeek-V4 graph construction read the admitted physical
 * facts. A device-free test never admits a card, so its binary defines
 * cudaHardwareMetadata() with one of these inventories instead.
 */
#pragma once
#include "backends/cuda/CUDAHardwareMetadata.h"

namespace llaminar2::test
{
/** @return A valid inventory of equal recorded cards with one compute capability. */
inline CUDAHardwareInventory recordedCUDAHardware(int cards, int smMajor, int smMinor, const std::string &name)
{
    std::vector<CUDADeviceHardware> devices;
    for (int ordinal = 0; ordinal < cards; ++ordinal)
        devices.push_back(CUDADeviceHardware{
            .ordinal = ordinal, .name = name,
            .pci_address = "0000:0" + std::to_string(ordinal + 1) + ":00.0",
            .uuid = {static_cast<std::uint8_t>(ordinal + 1)}, .pci_domain = 0,
            .pci_bus = ordinal + 1, .pci_device = 0, .sm_major = smMajor, .sm_minor = smMinor,
            .sm_count = 108, .native_warp_width = 32, .maximum_threads_per_block = 1024,
            .maximum_threads_per_sm = 2048, .maximum_blocks_per_sm = 32,
            .registers_per_block = 65536, .registers_per_sm = 65536,
            .shared_memory_per_block = 49152, .shared_memory_optin_per_block = 166912,
            .shared_memory_per_sm = 167936, .total_memory = 80ull << 30,
            .maximum_grid_y = 65535});
    return CUDAHardwareInventory(std::move(devices));
}
} // namespace llaminar2::test
