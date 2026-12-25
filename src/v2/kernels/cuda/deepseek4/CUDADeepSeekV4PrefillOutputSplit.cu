/**
 * @file CUDADeepSeekV4PrefillOutputSplit.cu
 * @brief Hopper hardware code object for the counted DeepSeek-V4 Wo stage.
 *
 * One cooperative launch performs raw retirement, then wo_a and wo_b,
 * each with an RN-BF16 input plane and a whole-K FP32 accumulator.
 * Each projection keeps its FP32 publication;
 * the explicit participant sum/HC remains outside this stage. No runtime
 * state changes the registered kernel or the bound split bank.
 */
#include "kernels/cuda/ops/CUDAInlineBankSum.cuh"
#include "CUDADeepSeekV4CountedPreAttention.h"
#include "CUDADeepSeekV4PrefillOutputSplit.h"
#include "CUDADeepSeekV4RawRingPack.cuh"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "kernels/deepseek4/DeepSeekV4PrefillDecodedKV.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <limits>
#include <stdexcept>
#include <string>

#define DSV4_BACKEND_NAMESPACE cuda_detail
#define DSV4_SHFL_XOR(v, s) __shfl_xor_sync(0xffffffffu, v, s)
namespace llaminar2::deepseek4::cuda_detail
{
#include "kernels/deepseek4/DeepSeekV4SparseAttentionDevice.inc"
#include "CUDADeepSeekV4TransposedSparse.inc"
}
#undef DSV4_SHFL_XOR
#undef DSV4_BACKEND_NAMESPACE
#include "CUDADeepSeekV4FusedWo.inc"

namespace llaminar2::deepseek4::cuda::split_output
{
namespace
{
#include "CUDADeepSeekV4PrefillOutputSplitDevice.cuh"

[[nodiscard]] __host__ __device__ constexpr unsigned countedWoSharedPadding(unsigned address)
{
    return (0u - address) & (kCountedWoSharedAlignment - 1u);
}

// Regress the failed linked 0x410 layout, an aligned base, and maximum slack.
static_assert(countedWoSharedPadding(0x410) == 0x3f0);
static_assert(countedWoSharedPadding(0x800) == 0);
static_assert(countedWoSharedPadding(1) + kDynamicShared == kCountedWoDynamicShared);

// Admission requires two resident CTAs; constrain registers accordingly.
__global__ __launch_bounds__(Threads,2) void countedWoSplitKernel(
    const __grid_constant__ Arguments a,unsigned resident,const __grid_constant__ Descriptors maps)
{
    const unsigned rows=a.rows.activeRows();
    const unsigned cap=a.rows.physicalRows();
    const auto stripe=ceilUnits(rows,M)*a.stripe.groups*ceilUnits(a.stripe.columns,N);
    const auto full=ceilUnits(rows,M)*ceilUnits(a.full.columns,N);
    const auto raw=a.raw.ring?min(rows,static_cast<unsigned>(a.raw.window)):0u;
    if (!rows || gridDim.x!=min(resident,max(raw,max(stripe,full)))) __trap();
    // A linked cubin can lower the extern base with only 16-byte alignment.
    // Round the actual address before any raw scratch or SW128 tile access.
    extern __shared__ __align__(1024) unsigned char storage[];
    unsigned address;
    // Do not let the C++ frontend fold the correction using the declaration.
    asm volatile("mov.u32 %0, %1;" : "=r"(address) : "r"(sharedAddress(storage)));
    auto *const aligned = storage + countedWoSharedPadding(address);
    if (sharedAddress(aligned) % kCountedWoSharedAlignment) __trap();
    __shared__ std::uint64_t ready[Slots];
    auto grid=cooperative_groups::this_grid();
    if (a.raw.ring)
    {
        auto &pack=*reinterpret_cast<cuda_detail::RawRingPackScratch *>(aligned);
        const auto begin=rows-raw;
        for (auto r=begin+blockIdx.x;r<rows;r+=gridDim.x)
            cuda_detail::packRawRingRow(a.raw,int(r),cuda_detail::contiguousStart(a.raw.positions,int(r))+int(r),pack);
    }
    // Only this one scratch bank is admitted. wo_a consumes it to completion
    // before wo_b packs the freshly published FP32 wo_a rows into the same bank.
#pragma unroll 1
    for (unsigned role=0;role<2u;++role)
    {
        const auto matrix = role==0 ? a.stripe : a.full;
        producePlane(matrix,a.planes,rows,cap);
        // Order each writer's generic stores before another CTA can issue
        // its TMA reads through the async proxy after the grid rendezvous.
        asm volatile("fence.proxy.async.global;" ::: "memory");
        grid.sync();
        projectLive(matrix,role==0 ? maps.stripe : maps.full,reinterpret_cast<Element *>(aligned),ready,rows);
        grid.sync();
    }
}

void require(bool valid,const char *error)
{
    if (!valid) throw std::invalid_argument(error);
}
void check(cudaError_t status,const char *op)
{
    if (status!=cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(status));
}
} // namespace

Descriptors bindFusedDescriptors(const Arguments &a, const std::uint16_t *stripeActivation,
    const std::uint16_t *decodedKeys, unsigned records)
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 split output cannot encode a TMA map during capture");
    void *entry=nullptr;
    cudaDriverEntryPointQueryResult found{};
    check(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&entry,12000,cudaEnableDefault,&found),
        "DeepSeek-V4 split output tensor map driver lookup");
    require(entry && found==cudaDriverEntryPointSuccess,"DeepSeek-V4 split output requires the TMA descriptor encoder");
    const auto encode=reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(entry);
    const auto set=[&](CUtensorMap &target,const void *base,unsigned width,std::uint64_t height,unsigned boxHeight)
    {
        require(base && reinterpret_cast<std::uintptr_t>(base)%16u==0u && width && width%8u==0u && height &&
            height<=std::numeric_limits<std::int32_t>::max(), "DeepSeek-V4 split output requires an aligned original TMA operand");
        const cuuint64_t dims[]{width,height}, strides[]{width*sizeof(std::uint16_t)};
        const cuuint32_t box[]{K,boxHeight}, elements[]{1,1};
        const auto status=encode(&target,CU_TENSOR_MAP_DATA_TYPE_UINT16,2,const_cast<void *>(base),dims,strides,box,elements,
            CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (status!=CUDA_SUCCESS)
            throw std::invalid_argument("DeepSeek-V4 split output TMA descriptor encoding failed: "+std::to_string(status));
    };
    const unsigned cap=a.rows.physicalRows();
    const auto bind=[&](Maps &maps,Matrix m,const std::uint16_t *activation)
    {
        require(m.input && m.output && m.weights && m.groups && m.columns && m.reduction,
            "DeepSeek-V4 split output has incomplete original projection operands");
        // A flattened [group*row,K] descriptor would read the next group
        // for M64 tails. Keep group as its own coordinate: the last partial
        // tile gets TMA zero-fill without any extra activation rows.
        const cuuint64_t width = padded(m.reduction,K);
        const cuuint64_t pitch = width * sizeof(std::uint16_t);
        require(activation && reinterpret_cast<std::uintptr_t>(activation)%16u == 0u && cap && width &&
            width <= std::numeric_limits<std::int32_t>::max() && pitch <= ((1ull << 40) - 1u) / cap &&
            m.groups <= std::numeric_limits<std::int32_t>::max(),
            "DeepSeek-V4 split output requires an aligned, bounded group-major activation");
        const cuuint64_t dims[]{width,cap,m.groups}, strides[]{pitch,pitch*cap};
        const cuuint32_t box[]{K,M,1u}, elements[]{1u,1u,1u};
        const auto status=encode(&maps.a,CU_TENSOR_MAP_DATA_TYPE_UINT16,3,const_cast<std::uint16_t *>(activation),
            dims,strides,box,elements,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (status!=CUDA_SUCCESS)
            throw std::invalid_argument("DeepSeek-V4 group-major activation TMA descriptor encoding failed: "+std::to_string(status));
        maps.mappedWeight=m.reduction%8u==0u && reinterpret_cast<std::uintptr_t>(m.weights)%16u==0u;
        if (maps.mappedWeight)
            set(maps.b,m.weights,m.reduction,std::uint64_t(m.groups)*m.columns,N);
        maps.pairedWeightBound=maps.mappedWeight && cap>=2*M &&
            m.columns%N==0 && m.reduction%K==0;
        if (maps.pairedWeightBound)
            set(maps.pairedWeight,m.weights,m.reduction,std::uint64_t(m.groups)*m.columns,N/2);
    };
    Descriptors result{};
    bind(result.stripe,a.stripe,stripeActivation); bind(result.full,a.full,a.planes);
    if (decodedKeys) set(result.decodedKeys,decodedKeys,512u,records,M);
    return result;
}

Descriptors bindDescriptors(const Arguments &a)
{
    return bindFusedDescriptors(a,a.planes,nullptr,0u);
}

const void *prepareEntry()
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 split output requires cold native admission");
    const auto *entry=reinterpret_cast<const void *>(countedWoSplitKernel);
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes,entry),"DeepSeek-V4 split output compiled resources");
    if (attributes.maxDynamicSharedSizeBytes<int(kCountedWoDynamicShared))
        check(cudaFuncSetAttribute(entry,cudaFuncAttributeMaxDynamicSharedMemorySize,kCountedWoDynamicShared),
            "DeepSeek-V4 split output dynamic shared opt-in");
    return entry;
}
} // namespace llaminar2::deepseek4::cuda::split_output
