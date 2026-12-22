#pragma once
/** @file DeepSeekV4HCMixerObservedLeaf.cuh
 * @brief Explicit replay adapter for the unchanged WMMA signature on repaired 5d02fa41d.
 * This case checks the full production path and original observer, not direct-layout parity.
 */
namespace llaminar2::deepseek4::cuda::post_attention::observed_hc_leaf
{
__device__ __forceinline__ void project(const wave::ResidentProjectionWave<1> &arg,
    unsigned rows, float *parts, cooperative_groups::grid_group grid)
{
    constexpr unsigned warps = kGroupedBF16PostThreads / 32u;
    __shared__ mixer_bf16::Tile tiles[warps];
    mixer_bf16::project(arg, rows, tiles, parts, grid);
}
}
