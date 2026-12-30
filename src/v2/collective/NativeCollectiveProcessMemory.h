/**
 * @file NativeCollectiveProcessMemory.h
 * @brief What the native collective library of this process holds on each GPU.
 *
 * NCCL keeps part of its device memory after its last communicator is gone, and a new communicator takes only the rest.
 * The memory that one creation took is therefore not what the library holds. This is an observation, not an admission:
 * PhysicalMemoryAuthority stays the only ledger. Every reading of a card's free memory records the amount held at that
 * moment, so a plan adds exactly the part that its reading did not see yet.
 */
#pragma once

#include "backends/DeviceId.h"

#include <cstddef>

namespace llaminar2
{
    /** @brief What a plan has to add for the native collective library on one card. */
    struct NativeCollectiveDeviceMemory
    {
        DeviceId device;
        std::size_t bytes = 0; ///< Not contained in the free-memory reading that the plan uses.
    };

    class NativeCollectiveProcessMemory final
    {
    public:
        /** @return Bytes held on @p device now; zero before the first communicator. */
        [[nodiscard]] static std::size_t heldBytes(DeviceId device);
        /** @brief Add what a creation took. A foreign release at that moment can make it negative. @return The amount held afterwards. */
        static long long charge(DeviceId device, long long bytes);
        /** @brief Take back what a destruction returned, at most @p charged. @return The bytes really taken back. */
        static std::size_t release(DeviceId device, long long returned, std::size_t charged);
        /** @brief A reset of the native runtime destroyed everything on @p device; the next communicator takes all of it again. */
        static void forget(DeviceId device);
        /**
         * @return The part of @p held_now that a free-memory reading with @p held_at_reading did not see.
         * An amount that shrank since the reading adds nothing: the reading was then the more careful one.
         */
        [[nodiscard]] static constexpr std::size_t unseenBytes(std::size_t held_now, std::size_t held_at_reading) noexcept
        {
            return held_now > held_at_reading ? held_now - held_at_reading : 0u;
        }
    };
}
