/**
 * @file ROCmResidentTeam.hip
 * @brief Cold stream-ordered reset of resident team state.
 */
#include "ROCmResidentTeam.h"

#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>

namespace llaminar2::rocm
{
    void resetResidentTeam(ResidentTeamState *state, void *stream)
    {
        const auto native = static_cast<hipStream_t>(stream);
        if (!state || reinterpret_cast<std::uintptr_t>(state) % alignof(ResidentTeamState) || !native ||
            native == hipStreamLegacy || native == hipStreamPerThread)
            throw std::invalid_argument("Resident team reset needs aligned device storage and an exact stream");
        if (const auto status = hipMemsetAsync(state, 0, sizeof(*state), native); status != hipSuccess)
            throw std::runtime_error(std::string("Resident team reset: ") + hipGetErrorString(status));
    }
} // namespace llaminar2::rocm
