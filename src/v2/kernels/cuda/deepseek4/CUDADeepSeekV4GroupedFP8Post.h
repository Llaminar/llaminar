/** @file CUDADeepSeekV4GroupedFP8Post.h
 * @brief Hopper cooperative counted post with native MXFP4 weights and FP8 routed prefill only.
 */
#pragma once
#include <cstdint>
namespace llaminar2::deepseek4::cuda::post_attention
{
    /** @brief Unique BF16 middle storage; activation packing aliases compact Down until the GU join. */
    struct GroupedFP8Views { std::uint16_t *activation, *middle; };
    /** @brief Parameters: NativePrefillPostArguments, resident block cap, rounded router plane, GroupedFP8Views. */
    const void *groupedFP8PostEntry();
    /** @brief Same ABI followed by the admitted shared FP8 Wave. */
    const void *groupedFP8SharedFP8PostEntry();
}
