/**
 * @file CUDAResidentPackedExpertDecode.inc
 * @brief Linkable M1 expert tiles sharing the original CUDA split-K and K32 leaves.
 *
 * Included in the standalone CUDA decode translation unit so both retained
 * and standalone work use the same physical format decoders and exact ordered
 * arithmetic. The resident caller supplies one ready expert and a useful CTA
 * stripe, not a row replay or a list of unused experts.
 */
#include "CUDAResidentPackedExpertDecode.cuh"

namespace llaminar2::cuda::moe
{
namespace
{
    constexpr int kPartitionWarps = kResidentExpertDecodeThreads / 32u;

    /** @brief Validate original immutable operand and one complete useful output stripe. */
    __device__ __forceinline__ void requireResidentExpertDecodeTile(
        const DeviceNativeQuantisedMatrixDesc &weight, const std::int8_t *codes, const float *scales, int firstColumn)
    {
        if (blockDim.x != kResidentExpertDecodeThreads || blockDim.y != 1u || blockDim.z != 1u ||
            !codes || !scales || reinterpret_cast<std::uintptr_t>(codes) % 16u ||
            firstColumn < 0 || firstColumn >= weight.n || firstColumn % kResidentExpertDecodeColumns ||
            weight.n % kResidentExpertDecodeColumns || weight.k <= 0 || weight.k % 32 ||
            !native_quantised_desc_shape_ok_dynamic(weight, weight.n, weight.k))
            __trap();
    }

    /** @brief One original split-K partial with no reassociation across partitions. */
    template<int Parts>
    __device__ __forceinline__ float residentExpertPartial(
        const DeviceNativeQuantisedMatrixDesc &weight, const std::int8_t *codes, const float *scales, int column, int part)
    {
        const int packets = weight.k / 32;
        const int width = (packets + Parts - 1) / Parts;
        const int first = part * width;
        const int last = min(packets, first + width);
        if (first >= last) return 0.0f; // Original empty partition identity.
        return native_quantised_dot_desc_range_dynamic<NativeMoEDotOrder::PartitionPartial>(
            weight, column, codes, scales, weight.n, weight.k, first, last);
    }

    /** @brief Consume only the current tile's ready partitions in ascending stream order. */
    __device__ __forceinline__ float appendPartitions(float sum,
        const float (&partial)[kPartitionWarps][kResidentExpertDecodeColumns], unsigned lane, int count)
    {
        for (int p = 0; p < count; ++p) sum = moe_accumulate_rn(sum, partial[p][lane]);
        return sum;
    }
}

/** @copydoc llaminar2::cuda::moe::executeResidentExpertDecodeGateUpTile */
__device__ void executeResidentExpertDecodeGateUpTile(
    const DeviceNativeQuantisedMatrixDesc &gate, const DeviceNativeQuantisedMatrixDesc &up,
    ResidentExpertDecodeScratch &scratch)
{
    const auto *const inputCodes = scratch.inputCodes;
    const auto *const inputScales = scratch.inputScales;
    const auto firstColumn = scratch.column;
    requireResidentExpertDecodeTile(gate, inputCodes, inputScales, firstColumn);
    const auto iq4 = [](std::uint8_t codebook) {
        return codebook == 4u || codebook == kNativeQuantisedIQ4XSSourceScaleCodebook;
    };
    if (!native_quantised_desc_shape_ok_dynamic(up, gate.n, gate.k) ||
        (gate.codebook_id != up.codebook_id && !(iq4(gate.codebook_id) && iq4(up.codebook_id))))
        __trap();
    constexpr int parts = CUDAMoEBatchInvariantPolicy::gate_up_k_partitions;
    const auto lane = threadIdx.x & 31u;
    const auto warp = static_cast<int>(threadIdx.x >> 5u);
    const int column = firstColumn + static_cast<int>(lane);
    float g = 0.0f, u = 0.0f;
    // Warps publish independent partials. Only warp zero reads the ordered
    // scratch; the join before the next wave prevents any overwrite race.
#pragma unroll 1
    for (int base = 0; base < parts; base += kPartitionWarps)
    {
        if (base + warp < parts)
        {
            scratch.first[warp][lane] = residentExpertPartial<parts>(gate, inputCodes, inputScales, column, base + warp);
            scratch.second[warp][lane] = residentExpertPartial<parts>(up, inputCodes, inputScales, column, base + warp);
        }
        __syncthreads();
        if (!warp)
        {
            const int count = min(parts - base, kPartitionWarps);
            g = appendPartitions(g, scratch.first, lane, count);
            u = appendPartitions(u, scratch.second, lane, count);
        }
        __syncthreads();
    }
    if (!warp)
    {
        scratch.first[0][lane] = g;
        scratch.second[0][lane] = u;
    }
}

/** @copydoc llaminar2::cuda::moe::executeResidentExpertDecodeDownTile */
__device__ void executeResidentExpertDecodeDownTile(
    const DeviceNativeQuantisedMatrixDesc &down, ResidentExpertDecodeScratch &scratch)
{
    const auto *const inputCodes = scratch.inputCodes;
    const auto *const inputScales = scratch.inputScales;
    const auto firstColumn = scratch.column;
    const auto routeWeight = scratch.scalar;
    const auto [output, publication] = scratch.output;
    requireResidentExpertDecodeTile(down, inputCodes, inputScales, firstColumn);
    if (!output || (publication != ResidentExpertDecodeDownPublication::PreweightedRoute &&
                    publication != ResidentExpertDecodeDownPublication::PreweightedOrderedGroupedRoute &&
                    publication != ResidentExpertDecodeDownPublication::UnweightedPartial &&
                    publication != ResidentExpertDecodeDownPublication::PreweightedTile))
        __trap();
    constexpr int parts = CUDAMoEBatchInvariantPolicy::down_k_partitions;
    const auto lane = threadIdx.x & 31u;
    const auto warp = static_cast<int>(threadIdx.x >> 5u);
    const int column = firstColumn + static_cast<int>(lane);
    const bool preweighted = publication != ResidentExpertDecodeDownPublication::UnweightedPartial;
    float value = 0.0f;
    // In the narrow preweighted case the existing serial entry publishes
    // one ordered K32 sum. The broader and unweighted cases preserve every
    // split-K partial and its original final fold.
    if (preweighted && publication != ResidentExpertDecodeDownPublication::PreweightedOrderedGroupedRoute && down.k / 32 <= parts)
    {
        if (!warp)
            value = native_quantised_dot_desc_range_dynamic<NativeMoEDotOrder::DecodeK32>(
                down, column, inputCodes, inputScales, down.n, down.k, 0, down.k / 32);
    }
    else
    {
#pragma unroll 1
        for (int base = 0; base < parts; base += kPartitionWarps)
        {
            if (base + warp < parts)
                scratch.first[warp][lane] = residentExpertPartial<parts>(down, inputCodes, inputScales, column, base + warp);
            __syncthreads();
            if (!warp) value = appendPartitions(value, scratch.first, lane, min(parts - base, kPartitionWarps));
            __syncthreads();
        }
    }
    if (!warp)
        output[publication == ResidentExpertDecodeDownPublication::PreweightedTile ? lane : column] =
            preweighted ? moe_weight_route_rn(routeWeight, value) : value;
    __syncthreads();
}
} // namespace llaminar2::cuda::moe
