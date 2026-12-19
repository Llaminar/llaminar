#pragma once
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <stdexcept>
#include <span>
#include "kernels/deepseek4/DeepSeekV4SharedFP8Geometry.h"

namespace llaminar2::deepseek4::cuda::shared_fp8 {
/** @brief Descriptor storage must remain stable in a grid-constant kernel argument or global memory. */
struct TileMaps { CUtensorMap a, b; };

/** @brief Bind allocation addresses before capture. The activation extent is
 * the tile-aligned, admitted capacity, not the current replay's live row count. */
inline TileMaps bindTileMaps(void *activation, const void *weight, unsigned rowCapacity, unsigned n, unsigned k)
{
    void *entry=nullptr;
    cudaDriverEntryPointQueryResult found{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&entry,12000,cudaEnableDefault,&found)!=cudaSuccess ||
        !entry || found!=cudaDriverEntryPointSuccess)
        throw std::runtime_error("DeepSeek-V4 shared FP8 requires the TMA encoder");
    const auto encode=reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(entry);
    TileMaps maps{};
    const auto bind=[&](CUtensorMap &target,const void *base,unsigned height,unsigned boxHeight){
        if (!base || reinterpret_cast<uintptr_t>(base)%16 || !height || !k || k%128 || height%64)
            throw std::invalid_argument("DeepSeek-V4 shared FP8 TMA geometry");
        const cuuint64_t dims[]{k,height}, stride[]{k};
        const cuuint32_t box[]{128,boxHeight}, elements[]{1,1};
        if (encode(&target,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,const_cast<void *>(base),dims,stride,box,elements,
            CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS)
            throw std::invalid_argument("DeepSeek-V4 shared FP8 TMA descriptor rejected");
    };
    bind(maps.a,activation,rowCapacity,64);
    bind(maps.b,weight,n,64);
    return maps;
}

/** @brief A packed plane view resolved from the admitted prepared-weight allocation. */
struct WeightPlaneView {
    std::span<const unsigned char> codes;
    std::span<const unsigned char> scales;
};

inline void requireWeightPlane(WeightPlaneView plane,
    ::llaminar2::deepseek4::SharedFP8Geometry::WeightPlane extent)
{
    const auto a = reinterpret_cast<std::uintptr_t>(plane.codes.data());
    const auto b = reinterpret_cast<std::uintptr_t>(plane.scales.data());
    if (!a || !b || a % 16 || plane.codes.size() != extent.codes || plane.scales.size() != extent.scales ||
        (a <= b ? b - a < extent.codes : a - b < extent.scales))
        throw std::invalid_argument("DeepSeek-V4 shared FP8 prepared weight extent, alignment or overlap");
}

struct BoundActivationBank {
    std::span<unsigned char> codes;
    std::span<float> scales;
};

/** @brief Narrow the retired routed spans to the exact FP8 footprint. */
inline BoundActivationBank bindRetiredActivationBank(std::span<unsigned char> codes,
    std::span<float> scales, unsigned capacity)
{
    using G = ::llaminar2::deepseek4::SharedFP8Geometry;
    const auto codeBytes = G::activationCodes(capacity);
    const auto scaleWords = G::activationScaleWords(capacity);
    if (!capacity || capacity % G::tileRows || !codes.data() || !scales.data() ||
        codes.size() < codeBytes || scales.size() < scaleWords)
        throw std::invalid_argument("DeepSeek-V4 shared FP8 activation bank extent");
    const auto a = reinterpret_cast<std::uintptr_t>(codes.data());
    const auto b = reinterpret_cast<std::uintptr_t>(scales.data());
    if (a % 16 || b % alignof(float) ||
        (a <= b ? b - a < codeBytes : a - b < scaleWords * sizeof(float)))
        throw std::invalid_argument("DeepSeek-V4 shared FP8 activation bank alignment or overlap");
    return {codes.first(codeBytes), scales.first(scaleWords)};
}

}
