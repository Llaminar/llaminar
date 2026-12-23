/**
 * @file ObservedCUDAArchitecture.h
 * @brief Participant-local CUDA identity for device-free BOM projections.
 *
 * Discovery root may price another rank's ordinal. Its own CUDA metadata
 * is neither necessary nor authoritative for that participant. Retain the
 * original device with the reported capability through each quote.
 */
#pragma once
#include "backends/DeviceId.h"
#include <stdexcept>

namespace llaminar2
{
    struct ObservedCUDAArchitecture
    {
        DeviceId device;
        int sm_major, sm_minor;
        int sm_count = 0; ///< Zero when only the architecture was observed.

        /** @brief Reject foreign or missing architecture observations before selecting scratch or weights. */
        void require(DeviceId target) const
        {
            if (device != target || !device.is_cuda() || !device.is_valid() || sm_major <= 0 || sm_minor < 0)
                throw std::invalid_argument("CUDA planning requires the participant's observed compute capability");
        }
        bool operator==(const ObservedCUDAArchitecture &) const = default;
    };
}
