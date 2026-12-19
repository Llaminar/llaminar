#pragma once
/** @file CUDADeepSeekV4PrefillK64.h
 * @brief Admission boundary for the isolated private Hopper R4 K64 code object.
 */
namespace llaminar2::deepseek4::cuda::k64_output
{
    /** @brief Loaded kernel and dynamic storage for one resident CTA per SM. */
    struct FusedK64Entry { const void *function; unsigned dynamicShared; };
    [[nodiscard]] FusedK64Entry prepareFusedK64WoEntry();
}
