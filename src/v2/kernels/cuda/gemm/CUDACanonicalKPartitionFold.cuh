/**
 * @file CUDACanonicalKPartitionFold.cuh
 * @brief Ascending FP32 reduction shared by ordinary prefill and its fused consumers.
 *
 * The producer writes every canonical M=1 partition, including legitimate
 * zero slices. Consumers preserve the order and initial +0 even when the
 * physical plane pitch exceeds the live row extent.
 */
#pragma once

namespace llaminar2::cuda
{
/**
 * @brief Sum the same element across the original canonical partitions.
 * @param partials Completed partition-major FP32 producer planes.
 * @param index Element index within one plane.
 * @param pitch Physical element pitch of consecutive planes.
 * @param partitions Number of written partitions, including zero slices.
 */
template <class Pitch>
__device__ __forceinline__ float canonicalKpartSum(const float *__restrict__ partials, int index, Pitch pitch, int partitions)
{
    float sum = 0.0f;
    for (int z = 0; z < partitions; ++z)
        sum += partials[z * pitch + index];
    return sum;
}
} // namespace llaminar2::cuda
