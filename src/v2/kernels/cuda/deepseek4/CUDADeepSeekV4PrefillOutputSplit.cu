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
#include "CUDADeepSeekV4PrefillOutputSplit.h"
#include "CUDADeepSeekV4RawRingPack.cuh"
#include "execution/local_execution/graph/GraphCaptureGuard.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <limits>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4::cuda::split_output
{
namespace
{
using namespace cute;
constexpr auto M = kSplitOutputRows, N = kSplitOutputColumns, K = kSplitOutputReduction;
constexpr unsigned Threads = cuda_detail::kRawPackThreads, Slots = kRingSlots;
constexpr unsigned AWords = M*K, BWords = N*K, SlotWords = AWords+BWords;
static_assert(M==64 && N==256 && K==64 && Threads==256);
using Element = bfloat16_t;
using Atom = SM90::GMMA::Layout_K_SW128_Atom<Element>;
using ALayout = decltype(tile_to_shape(Atom{}, Shape<Int<M>, Int<K>>{}));
using BLayout = decltype(tile_to_shape(Atom{}, Shape<Int<N>, Int<K>>{}));
using Mma = SM90::GMMA::MMA_64x128x16_F32BF16BF16_SS<SM90::GMMA::Major::K, SM90::GMMA::Major::K>;
static_assert(Slots * SlotWords * sizeof(Element) == kDynamicShared);
static_assert(sizeof(cuda_detail::RawRingPackScratch) <= kDynamicShared);

constexpr __host__ __device__ unsigned ceilUnits(unsigned v,unsigned tile) { return v/tile + (v%tile != 0u); }
constexpr __host__ __device__ unsigned padded(unsigned v,unsigned tile) { return ceilUnits(v,tile)*tile; }

__device__ __forceinline__ std::uint32_t pairRNE(float lo,float hi)
{
    std::uint32_t word;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(word) : "f"(hi),"f"(lo));
    return word;
}

/** @brief Round each consumed input once (four lanes/vector), materializing
 * exactly the complete tiles in the live slab. Final-tile padding is freshly
 * zeroed, not borrowed from the previous request or assumed clean. */
__device__ __forceinline__ void producePlane(Matrix a,std::uint16_t *plane,unsigned rows,unsigned cap)
{
    const unsigned rowWidth = padded(a.reduction,K), live = padded(rows,M);
    for (auto i=(std::size_t(blockIdx.x)*Threads+threadIdx.x)*4u, end=std::size_t(live)*a.groups*rowWidth;
         i<end; i+=std::size_t(gridDim.x)*Threads*4u)
    {
        const unsigned k = i%rowWidth, g = (i/rowWidth)%a.groups, r = i/(std::size_t(rowWidth)*a.groups);
        uint2 payload{};
        if (r<rows && k<a.reduction)
        {
            const auto *src=a.input+(std::size_t(r)*a.groups+g)*a.reduction+k;
            const auto v = (a.reduction%4u==0u && reinterpret_cast<std::uintptr_t>(a.input)%16u==0u)
                ? *reinterpret_cast<const float4 *>(src) : make_float4(src[0], k+1u<a.reduction?src[1]:0.f,
                    k+2u<a.reduction?src[2]:0.f, k+3u<a.reduction?src[3]:0.f);
            payload=make_uint2(pairRNE(v.x,v.y),pairRNE(v.z,v.w));
        }
        const auto dest=(std::size_t(g)*cap+r)*rowWidth+k;
        *reinterpret_cast<uint2 *>(plane+dest)=payload;
    }
}

__device__ __forceinline__ unsigned sharedAddress(const void *p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void issue(const Maps &maps,Element *slot,std::uint64_t *ready,
    Matrix a,unsigned cap,unsigned g,unsigned row,unsigned col,unsigned k)
{
    if (threadIdx.x==0)
    {
        const unsigned bytes=(AWords+(maps.mappedWeight?BWords:0u))*sizeof(Element);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
            :: "r"(sharedAddress(ready)),"r"(bytes) : "memory");
        SM90_TMA_LOAD_2D::copy(&maps.a,ready,0,slot,int(k),int(g*cap+row));
        if (maps.mappedWeight)
            SM90_TMA_LOAD_2D::copy(&maps.b,ready,0,slot+AWords,int(k),int(g*a.columns+col));
    }
    if (!maps.mappedWeight)
    {
        // Tight non-16-byte source stride cannot be encoded by TMA. Pack the
        // exact same BF16 words into the same shared layout; only transport
        // differs, never the numerical path or its K64 order.
        auto b = make_tensor(make_smem_ptr(slot+AWords),BLayout{});
#pragma unroll 1
        for (unsigned i=threadIdx.x;i<BWords;i+=Threads)
        {
            const unsigned out=col+i/K, kk=k+i%K;
            *reinterpret_cast<std::uint16_t *>(&b(i/K,i%K)) = out<a.columns && kk<a.reduction
                ? a.weights[(std::size_t(g)*a.columns+out)*a.reduction+kk] : 0u;
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
    }
}

__device__ __forceinline__ void waitStage(std::uint64_t *ready,unsigned parity)
{
    unsigned done;
    do {
        asm volatile("{ .reg .pred p;\n"
                     "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n"
                     "selp.u32 %0, 1, 0, p; }"
            : "=r"(done) : "r"(sharedAddress(ready)),"r"(parity) : "memory");
    } while (!done);
}

/** @brief Issue one K64 into the caller-owned FP32 accumulator before releasing the slot. */
template<class WarpMma, class WarpSlice, class Accumulator>
__device__ __forceinline__ void accumulate(WarpMma mma,WarpSlice thr,Element *base,unsigned wg,Accumulator &c)
{
    auto a = make_tensor(make_smem_ptr(base),ALayout{});
    auto b = make_tensor(make_smem_ptr(base+AWords),BLayout{});
    auto bb = local_tile(b,Shape<_128,Int<K>>{},make_coord(wg,_0{}));
    auto fa = thr.make_fragment_A(thr.partition_A(a));
    auto fb = thr.make_fragment_B(thr.partition_B(bb));
    warpgroup_fence_operand(c); warpgroup_arrive();
    gemm(mma,fa,fb,c);
    warpgroup_commit_batch(); warpgroup_wait<0>(); warpgroup_fence_operand(c);
}

/** @brief Consume only live rows and publish just the original FP32 values.
 * Each TMA stage is used by both warp groups before its next write. */
__device__ __forceinline__ void project(const Matrix a,const Maps &maps,Element *storage,std::uint64_t *ready,
    unsigned rows,unsigned cap)
{
    const unsigned wg = threadIdx.x/128u, lane = threadIdx.x%128u;
    const auto mma = make_tiled_mma(Mma{});
    const auto thr = mma.get_slice(lane);
    const auto loc = thr.partition_C(make_identity_tensor(Shape<Int<M>,_128>{}));
    const unsigned nc = ceilUnits(a.columns,N), mr = ceilUnits(rows,M), reduce = ceilUnits(a.reduction,K);
    // Each CTA owns the parity from one tile to the next independent of the
    // device-resident launch width (including partial and one-CTA work grids).
    if (threadIdx.x==0)
    {
#pragma unroll
        for (unsigned i=0;i<Slots;++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sharedAddress(ready+i)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    for (unsigned tile=blockIdx.x, round=0; tile<nc*mr*a.groups; tile+=gridDim.x,++round)
    {
        const unsigned group = tile/(mr*nc), row = tile/nc%mr*M, col = tile%nc*N;
        auto c = partition_fragment_C(mma,Shape<Int<M>,_128>{});
        // Keep the FP32 fragment across all ascending K64 stages.
        clear(c);
#pragma unroll
        for (unsigned i=0;i<Slots;++i)
            if (i<reduce) issue(maps,storage+i*SlotWords,ready+i,a,cap,group,row,col,i*K);
        for (unsigned i=0;i<reduce;++i)
        {
            const unsigned slot = i%Slots;
            const unsigned parity = i/Slots + round*((reduce+Slots-1-slot)/Slots);
            waitStage(ready+slot,parity&1u);
            auto *base = storage+slot*SlotWords;
            accumulate(mma,thr,base,wg,c);
            __syncthreads();
            if (i+Slots<reduce)
                issue(maps,base,ready+slot,a,cap,group,row,col,(i+Slots)*K);
        }
#pragma unroll
        for (unsigned e=0;e<decltype(size(loc))::value;++e)
        {
            const unsigned r=row+get<0>(loc(e)), n=col+wg*128u+get<1>(loc(e));
            if (r<rows && n<a.columns)
                a.output[(std::size_t(r)*a.groups+group)*a.columns+n]=c(e);
        }
    }
    // The global join that follows protects both scratch overlays. Invalidate
    // the retired barriers before their next phase initializes these addresses.
    if (threadIdx.x==0)
    {
#pragma unroll
        for (unsigned i=0;i<Slots;++i)
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(sharedAddress(ready+i)) : "memory");
    }
}

__global__ __launch_bounds__(Threads,1) void countedWoSplitKernel(
    const __grid_constant__ Arguments a,unsigned resident,const __grid_constant__ Descriptors maps)
{
    const unsigned rows=a.rows.activeRows();
    const unsigned cap=padded(a.rows.physicalRows(),M);
    const auto stripe=ceilUnits(rows,M)*a.stripe.groups*ceilUnits(a.stripe.columns,N);
    const auto full=ceilUnits(rows,M)*ceilUnits(a.full.columns,N);
    const auto raw=a.raw.ring?min(rows,static_cast<unsigned>(a.raw.window)):0u;
    if (!rows || gridDim.x!=min(resident,max(raw,max(stripe,full)))) __trap();
    extern __shared__ __align__(1024) unsigned char storage[];
    __shared__ std::uint64_t ready[Slots];
    auto grid=cooperative_groups::this_grid();
    if (a.raw.ring)
    {
        auto &pack=*reinterpret_cast<cuda_detail::RawRingPackScratch *>(storage);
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
        project(matrix,role==0 ? maps.stripe : maps.full,reinterpret_cast<Element *>(storage),ready,rows,cap);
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

Descriptors bindDescriptors(const Arguments &a)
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
    const unsigned cap=padded(a.rows.physicalRows(),M);
    const auto bind=[&](Maps &maps,Matrix m)
    {
        require(m.input && m.output && m.weights && m.groups && m.columns && m.reduction,
            "DeepSeek-V4 split output has incomplete original projection operands");
        set(maps.a,a.planes,padded(m.reduction,K),std::uint64_t(m.groups)*cap,M);
        maps.mappedWeight=m.reduction%8u==0u && reinterpret_cast<std::uintptr_t>(m.weights)%16u==0u;
        if (maps.mappedWeight)
            set(maps.b,m.weights,m.reduction,std::uint64_t(m.groups)*m.columns,N);
    };
    Descriptors result{};
    bind(result.stripe,a.stripe); bind(result.full,a.full);
    return result;
}

const void *prepareEntry()
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 split output requires cold native admission");
    const auto *entry=reinterpret_cast<const void *>(countedWoSplitKernel);
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes,entry),"DeepSeek-V4 split output compiled resources");
    if (attributes.maxDynamicSharedSizeBytes<int(kDynamicShared))
        check(cudaFuncSetAttribute(entry,cudaFuncAttributeMaxDynamicSharedMemorySize,kDynamicShared),
            "DeepSeek-V4 split output dynamic shared opt-in");
    return entry;
}
} // namespace llaminar2::deepseek4::cuda::split_output
