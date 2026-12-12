#pragma once

namespace llaminar2
{
/** @brief Which graph declaration owns routed projection scratch. */
enum class RoutedProjectionWorkspaceOwnership
{
    /** Price generic projection consumers in addition to the MoE family. */
    IncludesGenericProjections,
    /** The certified native DeepSeek-V4 CUDA shard owns only the MoE family. */
    NativeDeepSeekV4CUDAIntermediateShard,
};
}
