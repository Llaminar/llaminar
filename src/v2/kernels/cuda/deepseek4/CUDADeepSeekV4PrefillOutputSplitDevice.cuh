#pragma once
/** @file CUDADeepSeekV4PrefillOutputSplitDevice.cuh
 * @brief Identical cooperative Wo projection body shared by the standalone and fused owners.
 * Include only inside the split-output implementation namespace, after CUDA/CuTe are loaded.
 */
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
 * the live slab and zeroing the in-bounds tail of its last tile. The
 * activation descriptor supplies zeros beyond the physical row bound. */
__device__ __forceinline__ void producePlane(Matrix a,std::uint16_t *plane,unsigned rows,unsigned cap)
{
    const unsigned rowWidth = padded(a.reduction,K), live = min(cap,padded(rows,M));
    for (auto i=(std::size_t(pre_attention::block())*Threads+pre_attention::thread())*4u, end=std::size_t(live)*a.groups*rowWidth;
         i<end; i+=std::size_t(pre_attention::stride())*Threads*4u)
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

template<bool Paired>
__device__ __forceinline__ void issue(const Maps &maps,Element *slot,std::uint64_t *ready,
    Matrix a,unsigned g,unsigned row,unsigned col,unsigned k)
{
    if (pre_attention::thread()==0)
    {
        const unsigned bytes=(Paired ? 2*AWords+BWords/2 : AWords+(maps.mappedWeight?BWords:0u))*sizeof(Element);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
            :: "r"(sharedAddress(ready)),"r"(bytes) : "memory");
        SM90_TMA_LOAD_3D::copy(&maps.a,ready,0,slot,int(k),int(row),int(g));
        if constexpr (Paired) {
            SM90_TMA_LOAD_3D::copy(&maps.a,ready,0,slot+AWords,int(k),int(row+M),int(g));
            SM90_TMA_LOAD_2D::copy(&maps.pairedWeight,ready,0,slot+2*AWords,int(k),int(g*a.columns+col));
        } else if (maps.mappedWeight)
            SM90_TMA_LOAD_2D::copy(&maps.b,ready,0,slot+AWords,int(k),int(g*a.columns+col));
    }
    if (!Paired && !maps.mappedWeight)
    {
        // Tight non-16-byte source stride cannot be encoded by TMA. Pack the
        // exact same BF16 words into the same shared layout; only transport
        // differs, never the numerical path or its K64 order.
        auto b = make_tensor(make_smem_ptr(slot+AWords),BLayout{});
#pragma unroll 1
        for (unsigned i=pre_attention::thread();i<BWords;i+=Threads)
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
template<bool Paired, class WarpMma, class WarpSlice, class Accumulator>
__device__ __forceinline__ void accumulate(WarpMma mma,WarpSlice thr,Element *base,unsigned wg,Accumulator &c)
{
    using WeightLayout = decltype(tile_to_shape(Atom{}, Shape<Int<Paired ? N/2 : N>, Int<K>>{}));
    auto a = make_tensor(make_smem_ptr(base+(Paired ? wg*AWords : 0)),ALayout{});
    auto b = make_tensor(make_smem_ptr(base+(Paired ? 2*AWords : AWords)),WeightLayout{});
    auto bb = local_tile(b,Shape<_128,Int<K>>{},make_coord(Paired ? 0u : wg,_0{}));
    auto fa = thr.make_fragment_A(thr.partition_A(a));
    auto fb = thr.make_fragment_B(thr.partition_B(bb));
    warpgroup_fence_operand(c); warpgroup_arrive();
    gemm(mma,fa,fb,c);
    warpgroup_commit_batch(); warpgroup_wait<0>(); warpgroup_fence_operand(c);
}

/** @brief Consume only live rows and publish just the original FP32 values.
 * Each TMA stage is used by both warp groups before its next write.
 * @tparam Parked A finished BF16 tile waits in the empty ring for 16-byte stores to @p plane and, with an active @p sum, to the peer.
 * Pairs stored directly would cross the link as single words.
 * @param first First row, a multiple of 2 * M. Earlier rows are neither read nor written. */
template<bool Paired = false, bool Parked = false>
__device__ __forceinline__ void project(const Matrix a,const Maps &maps,Element *storage,std::uint64_t *ready,
    unsigned rows,std::uint16_t *plane=nullptr,const PeerPushBankBinding *sum=nullptr,unsigned first=0u)
{
    const unsigned wg = pre_attention::thread()/128u, lane = pre_attention::thread()%128u;
    const auto mma = make_tiled_mma(Mma{});
    const auto thr = mma.get_slice(lane);
    const auto loc = thr.partition_C(make_identity_tensor(Shape<Int<M>,_128>{}));
    constexpr unsigned Rows = Paired ? 2*M : M, Cols = Paired ? N/2 : N;
    constexpr unsigned Words = Paired ? 2*AWords+BWords/2 : SlotWords;
    static_assert(Slots * Words * sizeof(Element) <= kDynamicShared);
    const unsigned nc = ceilUnits(a.columns,Cols), mr = ceilUnits(rows-first,Rows), reduce = ceilUnits(a.reduction,K);
    // Each CTA owns the parity from one tile to the next independent of the
    // device-resident launch width (including partial and one-CTA work grids).
    if (pre_attention::thread()==0)
    {
#pragma unroll
        for (unsigned i=0;i<Slots;++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sharedAddress(ready+i)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    for (unsigned tile=pre_attention::block(), round=0; tile<nc*mr*a.groups; tile+=pre_attention::stride(),++round)
    {
        const unsigned group = tile/(mr*nc), row = first+tile/nc%mr*Rows, col = tile%nc*Cols;
        auto c = partition_fragment_C(mma,Shape<Int<M>,_128>{});
        // Keep the FP32 fragment across all ascending K64 stages.
        clear(c);
#pragma unroll
        for (unsigned i=0;i<Slots;++i)
            if (i<reduce) issue<Paired>(maps,storage+i*Words,ready+i,a,group,row,col,i*K);
        for (unsigned i=0;i<reduce;++i)
        {
            const unsigned slot = i%Slots;
            const unsigned parity = i/Slots + round*((reduce+Slots-1-slot)/Slots);
            waitStage(ready+slot,parity&1u);
            auto *base = storage+slot*Words;
            accumulate<Paired>(mma,thr,base,wg,c);
            __syncthreads();
            if (i+Slots<reduce)
                issue<Paired>(maps,base,ready+slot,a,group,row,col,(i+Slots)*K);
        }
        if (plane)
        {
            // adjacent fragment values are one row's (even, odd) column pair, the pair producePlane rounds.
            if (get<0>(loc(0))!=get<0>(loc(1)) || get<1>(loc(1))!=get<1>(loc(0))+1 || (get<1>(loc(0))&1)) cuda_detail::invalidDeviceState();
#pragma unroll
            for (unsigned e=0;e<decltype(size(loc))::value;e+=2)
            {
                const unsigned r=row+(Paired ? wg*M : 0)+get<0>(loc(e)), n=col+(Paired ? 0 : wg*128u)+get<1>(loc(e));
                if constexpr (Parked)
                    asm volatile("st.shared.u32 [%0], %1;" ::
                        "r"(sharedAddress(storage)+((r-row)*Cols+(n-col))*2u),"r"(pairRNE(c(e),c(e+1))) : "memory");
                else if (r<rows && n<a.columns)
                    *reinterpret_cast<std::uint32_t *>(plane+(std::size_t(r)*a.groups+group)*a.columns+n)=pairRNE(c(e),c(e+1));
            }
            if constexpr (Parked)
            {
                static_assert(Rows*Cols*sizeof(std::uint16_t)<=Slots*Words*sizeof(Element) && Rows*Cols==64u*Threads);
                __syncthreads();
                auto *const remote = sum->active() ? ::llaminar2::cuda::inline_bank_sum::peerBank(sum->peer) : nullptr;
#pragma unroll
                for (unsigned j=0;j<8u;++j)
                {
                    const unsigned i=pre_attention::thread()+j*Threads, r=row+i/(Cols/8u), n=col+i%(Cols/8u)*8u;
                    uint4 x;
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w) :
                        "r"(sharedAddress(storage)+i*16u) : "memory");
                    if (r>=rows || n>=a.columns) continue;
                    const auto at=std::size_t(r)*a.columns+n;
                    *reinterpret_cast<uint4 *>(plane+at)=x;
                    if (remote) *reinterpret_cast<uint4 *>(remote+at)=x;
                }
                // The next tile arrives in the same words through the async proxy.
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();
            }
        }
        else
#pragma unroll
        for (unsigned e=0;e<decltype(size(loc))::value;++e)
        {
            const unsigned r=row+(Paired ? wg*M : 0)+get<0>(loc(e)), n=col+(Paired ? 0 : wg*128u)+get<1>(loc(e));
            if (r<rows && n<a.columns)
                a.output[(std::size_t(r)*a.groups+group)*a.columns+n]=c(e);
        }
    }
    // The global join that follows protects both scratch overlays. Invalidate
    // the retired barriers before their next phase initializes these addresses.
    if (pre_attention::thread()==0)
    {
#pragma unroll
        for (unsigned i=0;i<Slots;++i)
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(sharedAddress(ready+i)) : "memory");
    }
}

/** @brief Select the exact task geometry using live rows, without changing
 * the tile count: doubling M and halving N preserves complete-grid work. */
template<bool Parked = false>
__device__ __forceinline__ void projectLive(Matrix a, const Maps &maps, Element *storage,
    std::uint64_t *ready, unsigned rows, std::uint16_t *plane=nullptr, const PeerPushBankBinding *sum=nullptr, unsigned first=0u)
{
    if (maps.pairedWeightBound && rows%(2*M)==0)
        project<true,Parked>(a,maps,storage,ready,rows,plane,sum,first);
    else
        project<false,Parked>(a,maps,storage,ready,rows,plane,sum,first);
}
