/**
 * @file CUDAResidentRoutedImma.cu
 * @brief Two-team resident signed-INT8 projection with an exact FP32 K32 fold.
 *
 * Each independent team copies the next packed stripe while issuing current
 * fragments. Symmetric native formats decode directly in fragment registers;
 * other codebooks use the same staged layout and canonical decoder/epilogue,
 * with a narrow accumulator stripe to keep the larger arithmetic spill-free.
 */
#include "CUDAResidentRoutedImma.cuh"
#include "CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "tensors/MXFP4Format.h"

namespace llaminar2::cuda::moe
{
namespace
{
    namespace decode = ::llaminar2::cuda_native_quantised;
    namespace scale = ::llaminar2::native_quantised_scale;
    namespace q8 = ::llaminar2::device_q8_activation_contract;
    using Matrix = DeviceNativeQuantisedMatrixDesc;
    using Geometry = ResidentRoutedImmaGeometry;
    constexpr auto kGeometry = Geometry::compiled();
    constexpr int kRows = kGeometry.rowCapacity, kThreads = Geometry::teamThreads, kRowGroups=kRows/16;

    /** @brief Join just one of the two independently branching teams. */
    __device__ __forceinline__ void join(unsigned team)
    {
        asm volatile("bar.sync %0, %1;" :: "r"(team + 1), "n"(kThreads) : "memory");
    }

    /** @brief Each eight-row ldmatrix group touches all eight 16-byte banks once. */
    __device__ __forceinline__ int swizzled(int row, int word)
    { return row * 8 + (word ^ (row & 4)); }

    template<int Bytes>
    __device__ __forceinline__ void copyOperand(void *dst, const void *src, bool live)
    {
        const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        if constexpr (Bytes == 16)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(address), "l"(src), "r"(live ? Bytes : 0) : "memory");
        else
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(address), "l"(src), "r"(live ? Bytes : 0) : "memory");
    }

    __device__ __forceinline__ void readA(uint32_t (&a)[4], const uint32_t *p, int lane)
    {
        const auto addr=static_cast<uint32_t>(__cvta_generic_to_shared(p+swizzled(lane&15,(lane>>4)*4)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(addr));
    }

    __device__ __forceinline__ void readB(uint32_t (&b)[2], const uint32_t *p, int lane)
    {
        const auto addr=static_cast<uint32_t>(__cvta_generic_to_shared(p+swizzled(lane&7,((lane>>3)&1)*4)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
            : "=r"(b[0]),"=r"(b[1]) : "r"(addr));
    }

    __device__ __forceinline__ void multiply(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
    {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
            : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3])
            : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1),"r"(0));
    }

    template<unsigned CB> inline constexpr bool kDirect =
        CB == kNativeQuantisedMXFP4Codebook || CB == kNativeQuantisedQ8ExecutionCodebook;

    struct GateArgs
    {
        const int8_t *input;
        const float *inputScales;
        MoEGroupedSourceRows source;
    };
    struct DownArgs
    {
        const int8_t *input;
        const float *inputScales;
        float *output;
        const float *routeWeights;
    };

    constexpr int kWidth=2*kGeometry.projectionColumns;
    struct alignas(16) PartitionBank
    {
        int sourceRows[kRows];
        // Each lane exclusively owns one word per fragment: unit bank stride.
        alignas(16) float totals[kRows*kWidth];
    };

    /** @return This team's region of the calling entry's admitted dynamic bank. */
    __device__ __forceinline__ unsigned char *teamBank(unsigned team)
    {
        extern __shared__ __align__(16) unsigned char routedTeamBank[];
        return routedTeamBank+team*kGeometry.teamScratchBytes;
    }

    template<unsigned CB, int Width, int Chunk, int Depth>
    struct alignas(16) TeamBank
    {
        static constexpr auto payloadBytes=decode::CodebookTraits<CB>::payload_bytes;
        static constexpr auto scaleBytes=nativeQuantisedScalePlaneBytes(CB);
        struct alignas(16) Stage
        {
            uint32_t codes[Chunk][kRows*8];
            float activationScales[Chunk][kRows];
            alignas(16) uint8_t packed[Chunk][Width*payloadBytes];
            alignas(16) uint8_t directScales[kDirect<CB> ? Chunk*Width*scaleBytes : 1];
            scale::StagedBlockMetadata metadata[kDirect<CB> ? 1 : Chunk*Width];
        };
        PartitionBank partition;
        Stage stage[Depth];
        alignas(16) uint32_t decoded[kDirect<CB> ? 1 : Width*8];
        int activationSums[kDirect<CB> ? 1 : kRows*4];
    };

    /** @brief Keep the physical IQ4 source peer's scale encoding even in a mixed family. */
    template<unsigned CB>
    __device__ __forceinline__ float canonicalBlock(int lo, int hi, float a, scale::StagedBlockMetadata w,
        int s0, int s1, int s2, int s3, uint16_t qh, uint8_t physical)
    {
        if constexpr (decode::CodebookTraits<CB>::is_iq4_lut)
        {
            const float sw = physical == kNativeQuantisedIQ4XSSourceScaleCodebook
                ? decode::native_quantised_single_scale_rn<kNativeQuantisedIQ4XSSourceScaleCodebook>(w.primary, w.secondary)
                : decode::fp16_bits_to_float(w.primary);
            return device_native_quantised_contract::singleScaleBlock(lo, sw, a);
        }
        else
            return decode::native_quantised_block_contribution_from_reduced_terms_rn<CB>(lo, hi, a,
                w.primary, w.secondary, w.emin, s0+s1+s2+s3, s0+s1, s2+s3, qh, s0,s1,s2,s3);
    }

    template<unsigned CB, int W, int Chunk, int Depth, bool Gate>
    __device__ __forceinline__ void projection(const std::conditional_t<Gate,GateArgs,DownArgs> &io,
        const Matrix &first, const Matrix &second, int n, int k, int parts, ResidentRoutedImmaTicket work,
        unsigned team)
    {
        using Traits=decode::CodebookTraits<CB>;
        using Bank=TeamBank<CB,W,Chunk,Depth>;
        using Stage=typename Bank::Stage;
        static_assert(sizeof(Bank)<=kGeometry.teamScratchBytes);
        static_assert(W%64==0);
        constexpr int NStripe = Gate ? W/2 : W, PB=Traits::payload_bytes;
        constexpr int Mmas=W/32, SB=nativeQuantisedScalePlaneBytes(CB);
        constexpr bool NeedSums = Traits::is_asymmetric || Traits::is_iq1_m || Traits::is_dual_scale_asym;
        const int tid=static_cast<int>(threadIdx.x)%kThreads,lane=tid%32,warp=tid/32;
        static_assert(W==kWidth);
        auto &bank=*reinterpret_cast<Bank *>(teamBank(team));
        const int blocks=k/32, partSpan=(blocks+parts-1)/parts;
        const int chunks=(blocks+Chunk-1)/Chunk, n0=work.column;
        const int liveRows=work.liveRows;
#pragma unroll 1
        for(int i=tid;i<kRows*W;i+=kThreads) bank.partition.totals[i]=0.0f;
        if (tid<kRows)
        {
            const auto group=work.firstGroupedRow+tid;
            if constexpr (Gate) bank.partition.sourceRows[tid]=tid<liveRows?io.source.sourceRow(group):-1;
            else bank.partition.sourceRows[tid]=tid<liveRows?group:-1;
        }
        join(team);
        const auto prefetch=[&](Stage &stage,int chunk)
        {
            if(chunk<chunks)
            {
                // Copy naturally aligned 16-byte halves from the original
                // Q8 bank. A last partial row group uses hardware zero-fill.
#pragma unroll 1
                for(int v=tid;v<Chunk*kRows*2;v+=kThreads)
                {
                    const int kk=v/(kRows*2),r=v/2%kRows,half=v%2,b=chunk*Chunk+kk;
                    const int row=bank.partition.sourceRows[r];
                    const auto a=static_cast<std::size_t>(max(row,0))*blocks+min(b,blocks-1);
                    copyOperand<16>(stage.codes[kk]+swizzled(r,half*4),io.input+a*32+half*16,row>=0&&b<blocks);
                }
#pragma unroll 1
                for(int v=tid;v<Chunk*kRows;v+=kThreads)
                {
                    const int kk=v/kRows,r=v%kRows,b=chunk*Chunk+kk,row=bank.partition.sourceRows[r];
                    const auto a=static_cast<std::size_t>(max(row,0))*blocks+min(b,blocks-1);
                    copyOperand<4>(stage.activationScales[kk]+r,io.inputScales+a,row>=0&&b<blocks);
                }
                // A 32-column-aligned stripe always starts at a 16-byte
                // boundary, even with packed 6/9/13-byte codebooks. Both the
                // output-width tail and K tail share the same ring schedule.
#pragma unroll 1
                for(int v=tid;v<Chunk*W*PB/16;v+=kThreads)
                {
                    constexpr int Span= W*PB/16, Proj=NStripe*PB/16;
                    const int kk=v/Span, vector=v%Span, offset=(vector%Proj)*16,b=chunk*Chunk+kk;
                    const auto *payload = (Gate&&vector>=Proj?second:first).payload;
                    const bool live=b<blocks && offset<(n-n0)*PB;
                    const auto at=static_cast<std::size_t>(min(b,blocks-1))*n*PB+n0*PB+(live?offset:0);
                    copyOperand<16>(stage.packed[kk]+vector*16,payload+at,live);
                }
                if constexpr (kDirect<CB>)
                {
#pragma unroll 1
                    for(int v=tid;v<Chunk*W*SB/16;v+=kThreads)
                    {
                        constexpr int Span=W*SB/16,Proj=NStripe*SB/16;
                        const int kk=v/Span,vector=v%Span,offset=(vector%Proj)*16,b=chunk*Chunk+kk;
                        const auto *plane=static_cast<const uint8_t *>((Gate&&vector>=Proj?second:first).scales);
                        const bool live=b<blocks && offset<(n-n0)*SB;
                        const auto at=(static_cast<std::size_t>(min(b,blocks-1))*n+n0)*SB+(live?offset:0);
                        copyOperand<16>(stage.directScales+v*16,plane+at,live);
                    }
                }
                else
                {
#pragma unroll 1
                    for(int v=tid;v<Chunk*W;v+=kThreads)
                    {
                        const int kk=v/W,c=v%W,b=chunk*Chunk+kk;
                        const int col=n0+c%NStripe;
                        scale::StagedBlockMetadata value{};
                        if (b<blocks && col<n)
                        {
                            const auto planes=scale::metadataPlanes(Gate&&c>=NStripe?second:first);
                            value=scale::loadBlockMetadata<CB>(planes,scale::blockMajorAddress(planes,b,col,n));
                        }
                        stage.metadata[v]=value;
                    }
                }
            }
            // Commit empty tail groups as well, so every thread can use the
            // same constant wait depth even on its last in-flight stage.
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
#pragma unroll 1
        for(int p=0;p<Depth;++p) prefetch(bank.stage[p],p);
        float partial[kRowGroups][Mmas][4]{};
        const auto totalWord=[&](int r,int j,int e) -> float & {
            return bank.partition.totals[((r*Mmas+j)*4+e)*kThreads+tid];
        };
        int end=partSpan, finishedParts=0;
#pragma unroll 1
        for(int chunk=0;chunk<chunks;++chunk)
        {
            asm volatile("cp.async.wait_group %0;" :: "n"(Depth-1):"memory");
            join(team);
            const auto &stage=bank.stage[chunk%Depth];
#pragma unroll 1
            for(int kk=0;kk<Chunk;++kk)
            {
                const int b=chunk*Chunk+kk;
                if(b>=blocks) break;
                const bool fold=b+1==min(end,blocks);
                if constexpr (!kDirect<CB>)
                {
                    // Full-format decoders materialize each packed column
                    // exactly once per stage; all row groups share its bytes.
                    if (tid<W)
                    {
                        int32_t d[8];
                        decode::decode_groups_vec<CB>(stage.packed[kk]+tid*PB,d);
#pragma unroll
                        for(int j=0;j<8;++j) bank.decoded[swizzled(tid,j)]=static_cast<uint32_t>(d[j]);
                    }
                    if constexpr (NeedSums)
                    {
                        if(tid<kRows)
                        {
#pragma unroll
                            for(int j=0;j<4;++j)
                                bank.activationSums[tid*4+j]=
                                    decode::sum_packed_i8(stage.codes[kk][swizzled(tid,j*2)])+
                                    decode::sum_packed_i8(stage.codes[kk][swizzled(tid,j*2+1)]);
                        }
                    }
                    join(team);
                }
                const int r0=lane/4,c0=warp*(W/4)+2*(lane%4);
                uint32_t a[kRowGroups][4];
                float as[kRowGroups][2];
                if constexpr (kDirect<CB>)
                {
#pragma unroll
                    for(int r=0;r<kRowGroups;++r)
                    {
                        if(r*16<liveRows)
                        {
                            readA(a[r],stage.codes[kk]+r*16*8,lane);
                            as[r][0]=stage.activationScales[kk][r*16+r0];
                            as[r][1]=stage.activationScales[kk][r*16+r0+8];
                        }
                    }
                }
#pragma unroll
                for(int j=0;j<Mmas;++j)
                {
                    const int c=c0+j*8, columnStripe=warp*(W/4)+j*8;
                    uint32_t weights[2];
                    float ws0=0,ws1=0;
                    if constexpr (kDirect<CB>)
                    {
                        const int index=columnStripe+lane/4,u=lane%4;
                        const auto *p=reinterpret_cast<const uint32_t *>(stage.packed[kk]+index*PB);
                        if constexpr (Traits::is_mxfp4_lut)
                        {
                            decode::nibble_lut_decode_word<CB>(p[u],weights[0],weights[1]);
                            const auto *exponents=stage.directScales+kk*W;
                            ws0=scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(exponents[c]));
                            ws1=scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(exponents[c+1]));
                        }
                        else
                        {
                            weights[0]=p[u]; weights[1]=p[u+4];
                            const auto *scales=reinterpret_cast<const uint16_t *>(stage.directScales)+kk*W;
                            ws0=decode::fp16_bits_to_float(scales[c]); ws1=decode::fp16_bits_to_float(scales[c+1]);
                        }
                    }
                    else readB(weights,bank.decoded+columnStripe*8,lane);
#pragma unroll
                    for(int r=0;r<kRowGroups;++r)
                    {
                        if(r*16>=liveRows) continue;
                        // For the full metadata formats, only one A fragment
                        // stays live over the canonical contribution resolver.
                        if constexpr (!kDirect<CB>)
                        {
                            readA(a[r],stage.codes[kk]+r*16*8,lane);
                            as[r][0]=stage.activationScales[kk][r*16+r0];
                            as[r][1]=stage.activationScales[kk][r*16+r0+8];
                        }
                        int lo[4],hi[4]{};
                        if constexpr (Traits::is_dual_scale)
                        {
                            multiply(lo,a[r],weights[0],0);
                            multiply(hi,a[r],0,weights[1]);
                        }
                        else multiply(lo,a[r],weights[0],weights[1]);
#pragma unroll
                        for(int e=0;e<4;++e)
                        {
                            float value;
                            if constexpr (kDirect<CB>)
                                value=device_native_quantised_contract::singleScaleBlock(lo[e],e%2?ws1:ws0,as[r][e/2]);
                            else
                            {
                                const int wcol=c+e%2,row=r*16+r0+8*(e/2);
                                int s0=0,s1=0,s2=0,s3=0;
                                if constexpr (NeedSums)
                                {
                                    const auto *s=bank.activationSums+row*4;
                                    s0=s[0];s1=s[1];s2=s[2];s3=s[3];
                                }
                                uint16_t qh=0;
                                if constexpr (Traits::is_iq1_m)
                                {
                                    const auto *bytes=stage.packed[kk]+wcol*PB;
                                    qh=static_cast<uint16_t>(bytes[4])|(static_cast<uint16_t>(bytes[5])<<8);
                                }
                                const auto id=Gate&&wcol>=NStripe?second.codebook_id:first.codebook_id;
                                value=canonicalBlock<CB>(lo[e],hi[e],as[r][e/2],stage.metadata[kk*W+wcol],s0,s1,s2,s3,qh,id);
                            }
                            partial[r][j][e]=__fadd_rn(partial[r][j][e],value);
                        }
                    }
                }
                if constexpr (!kDirect<CB>) join(team); // decoded current stripe may now be reused
                if(fold)
                {
#pragma unroll
                    for(int r=0;r<kRowGroups;++r)
                    {
                        if(r*16>=liveRows) continue;
#pragma unroll
                        for(int j=0;j<Mmas;++j)
#pragma unroll
                            for(int e=0;e<4;++e)
                            {
                                auto &total=totalWord(r,j,e);
                                total=__fadd_rn(total,partial[r][j][e]);
                                partial[r][j][e]=0.0f;
                            }
                    }
                    end+=partSpan;
                    ++finishedParts;
                }
            }
            join(team); // no lane still reads the slot about to be recycled
            prefetch(bank.stage[chunk%Depth],chunk+Depth);
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        if constexpr (!Gate)
        {
#pragma unroll
            for(int r=0;r<kRowGroups;++r)
#pragma unroll
                for(int j=0;j<Mmas;++j)
#pragma unroll
                    for(int e=0;e<4;++e)
                    {
                        const int row=r*16+lane/4+8*(e/2),c=warp*(W/4)+2*(lane%4)+j*8+e%2;
                        if(row>=liveRows || n0+c>=n) continue;
                        auto value=totalWord(r,j,e);
                        // The stock fold also adds every empty partition's +0.
                        for(int p=finishedParts;p<parts;++p) value=__fadd_rn(value,0.0f);
                        const int grouped=work.firstGroupedRow+row;
                        if(io.routeWeights) value=__fmul_rn(io.routeWeights[grouped],value);
                        io.output[static_cast<std::size_t>(grouped)*n+n0+c]=value;
                    }
        }
    }

    template<unsigned CB,bool Gate,class IO>
    __device__ __forceinline__ void invoke(const IO &io, const Matrix &first, const Matrix &second, int n, int k, int parts,
        ResidentRoutedImmaTicket work, unsigned team)
    {
        const auto good=[&](const Matrix &m)
        {
            return m.payload && m.scales && m.n==n && m.k==k && m.blocks_per_row==unsigned(k/32) &&
                decode::native_quantised_descriptor_codebook_matches<CB>(m.codebook_id);
        };
        if(!good(first) || (Gate&&!good(second)) || n%32 || k%32 || k<=0 || parts<=0 ||
            work.liveRows<=0 || work.liveRows>kRows || work.column<0 || work.column>=n) __trap();
        // IQ1_M's four signed subgroup terms shorten its live K stage.
        constexpr int Kc=decode::CodebookTraits<CB>::is_iq1_m ? 1 : (kRows==64 && kDirect<CB> ? 4 : 2);
        constexpr int Depth=kRows==64 && CB==kNativeQuantisedMXFP4Codebook ? 4 : 2;
        projection<CB,kWidth,Kc,Depth,Gate>(io,first,second,n,k,parts,work,team);
    }
}

#define LLAMINAR_DEFINE_ROUTED_TILE(CB) \
__device__ void LLAMINAR_ROUTED_GATE_TILE(CB)(const ResidentExpertGateUp &a, int ex, int first, int live, int col, \
    unsigned team) \
{ \
    const GateArgs io{a.hiddenCodes,a.hiddenScales,a.sourceRows}; \
    invoke<CB,true>(io,a.gate[ex],a.up[ex],a.columns,a.reduction,a.parts,{ex,first,live,col},team); \
} \
__device__ void LLAMINAR_ROUTED_DOWN_TILE(CB)(const ResidentExpertDown &a, int ex, int first, int live, int col, \
    unsigned team) \
{ \
    const auto &d=a.down[ex]; \
    const DownArgs io{a.swigluCodes,a.swigluScales,a.output,a.weights}; \
    invoke<CB,false>(io,d,d,a.columns,a.reduction,a.parts,{ex,first,live,col},team); \
}
    LLAMINAR_RESIDENT_EXPERT_FORMATS(LLAMINAR_DEFINE_ROUTED_TILE);
#undef LLAMINAR_DEFINE_ROUTED_TILE

__device__ void publishRoutedGateUpSwiGLU(const ResidentExpertGateUp &a, int first, int live, int col, unsigned team)
{
    join(team); // Gate/Up's complete ordered partition bank precedes every nonlinear read.
    const auto &bank=*reinterpret_cast<const PartitionBank *>(teamBank(team));
    const int blocks=a.reduction/32, span=(blocks+a.parts-1)/a.parts;
    const int complete=(blocks+span-1)/span;
    const auto readTotal=[&](int row,int column) {
        // Inverse of the m16n8 lane/fragment mapping used by projection.
        const int owner=32*(column/(kWidth/4))+4*(row%8)+(column%8)/2;
        const int fragment=((row/16)*(kWidth/32)+(column%(kWidth/4))/8)*4+(row%16)/8*2+column%2;
        float value=bank.totals[fragment*kThreads+owner];
        for(int p=complete;p<a.parts;++p) value=__fadd_rn(value,0.0f);
        return value;
    };
    static_assert(kWidth==64); // Each epilogue warp owns one complete Q8 packet per row.
    const int tid=static_cast<int>(threadIdx.x)%kThreads,lane=tid%32,warp=tid/32;
    // Reuse the retired ring. XORing row and column banks keeps both access
    // orders conflict-free: one warp stores a row; consecutive lanes own
    // consecutive rows when computing their exact maximum and reciprocal.
    struct alignas(16) SwiGLUBank { float values[kRows*32], inverse[kRows]; };
    static_assert(sizeof(PartitionBank)+sizeof(SwiGLUBank)<=kGeometry.teamScratchBytes);
    auto &glu=*reinterpret_cast<SwiGLUBank *>(teamBank(team)+sizeof(PartitionBank));
    const auto index=[](int row,int column) { return row*32+(column^(row&31)); };
    for(int row=warp;row<live;row+=kThreads/32)
        glu.values[index(row,lane)] =
            device_swiglu_contract::swigluValue(readTotal(row,lane),readTotal(row,32+lane),a.operandLimit);
    join(team);
    if(tid<live)
    {
        unsigned peak=0;
#pragma unroll
        for(int column=0;column<32;++column)
            peak=max(peak,__float_as_uint(glu.values[index(tid,column)])&0x7fffffffu);
        const float s=q8::scale(__uint_as_float(peak));
        glu.inverse[tid]=device_fp32_contract::reciprocalPositive(s);
        const auto out=static_cast<std::size_t>(first+tid)*a.columns+col;
        a.swigluScales[out/32]=s;
    }
    join(team);
    for(int row=warp;row<live;row+=kThreads/32)
    {
        const auto out=static_cast<std::size_t>(first+row)*a.columns+col+lane;
        a.swigluCodes[out]=q8::quantizePreparedInverse(glu.values[index(row,lane)],glu.inverse[row]);
    }
    join(team); // nonlinear reads must retire before the next tile writes this bank
}
} // namespace llaminar2::cuda::moe
