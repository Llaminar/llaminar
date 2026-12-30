/** @file NativeCollectiveProcessMemory.cpp @brief Process-wide amounts behind NativeCollectiveProcessMemory. */
#include "NativeCollectiveProcessMemory.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
    namespace
    {
        struct Held
        {
            std::mutex mutex;
            std::map<std::pair<DeviceType, int>, long long> bytes;
        };
        /** Never destroyed: coordinators may retire during static destruction. */
        Held &held()
        {
            static auto *const instance = new Held;
            return *instance;
        }
        std::pair<DeviceType, int> key(DeviceId device)
        {
            if (!device.is_gpu()) throw std::invalid_argument("Native collective memory belongs to a GPU");
            return {device.type, device.ordinal};
        }
    }

    std::size_t NativeCollectiveProcessMemory::heldBytes(DeviceId device)
    {
        const auto at = key(device);
        std::lock_guard lock(held().mutex);
        const auto found = held().bytes.find(at);
        return found == held().bytes.end() ? 0u : static_cast<std::size_t>(std::max(found->second, 0ll));
    }

    long long NativeCollectiveProcessMemory::charge(DeviceId device, long long bytes)
    {
        const auto at = key(device);
        std::lock_guard lock(held().mutex);
        return held().bytes[at] += bytes;
    }

    std::size_t NativeCollectiveProcessMemory::release(DeviceId device, long long returned, std::size_t charged)
    {
        const auto at = key(device);
        std::lock_guard lock(held().mutex);
        auto &bytes = held().bytes[at];
        const auto taken = std::clamp(returned, 0ll, std::min(static_cast<long long>(charged), std::max(bytes, 0ll)));
        bytes -= taken;
        return static_cast<std::size_t>(taken);
    }

    void NativeCollectiveProcessMemory::forget(DeviceId device)
    {
        const auto at = key(device);
        std::lock_guard lock(held().mutex);
        held().bytes.erase(at);
    }
}
