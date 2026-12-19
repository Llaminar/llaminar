/**
 * @file DeepSeekV4PrefillOutputSplitReplay.inc
 * @brief Counted Wo replay against the independently expressed host arithmetic.
 */
#include "backends/BackendManager.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillPostAttention.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillOutputSplit.h"
#include "kernels/deepseek4/DeepSeekV4PrefillOutputWorkspace.h"
#include <bit>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>

namespace
{
/** @brief Optional terminal dump for comparing identical registered replays across sealed cores. */
class DenseReplayWords
{
public:
    explicit DenseReplayWords(const char *file)
    {
        if (const auto *dir = std::getenv("LLAMINAR_TEST_DENSE_REPLAY_WORD_DIR"); dir && *dir)
        {
            stream_.open(std::filesystem::path(dir) / file, std::ios::binary);
            stream_.exceptions(std::ios::failbit | std::ios::badbit);
        }
    }

    void append(std::span<const float> words)
    {
        if (stream_.is_open() && !words.empty())
            stream_.write(reinterpret_cast<const char *>(words.data()), words.size_bytes());
    }

    void finish()
    {
        if (stream_.is_open()) stream_.close();
    }

private:
    std::ofstream stream_;
};

/** @brief Host BF16 RNE bit rounding, independent of CUDA split code. */
float replayBf16(float x)
{
    const auto u=std::bit_cast<std::uint32_t>(x);
    return std::bit_cast<float>((u+0x7fffu+((u>>16)&1u))&0xffff0000u);
}

/** @brief Independent scalar FP32 oracle with one BF16 rounding per operand.
 * The scalar FMA chain does not model the tensor reduction tree; only exactly
 * representable fixtures compare both forms by bytes. */
float replaySingleTermDot(const float *a,const std::uint16_t *w,int k)
{
    float f=0.f;
    for (int i=0;i<k;++i)
        f=std::fma(replayBf16(a[i]),std::bit_cast<float>(std::uint32_t{w[i]}<<16),f);
    return f;
}
}

// The split output entry and its counted Wo kernel are sm_90a members that
// exist only in the Hopper split build (CUDA >= 13.0 + CUTLASS >= 3.6).
// Without it the replays cannot link (prepareEntry is TU-local to the split
// object library), so they are excluded here like DeepSeekV4PrefillK64Replay
// and compile only when the split is ON; the runtime hardware skip below
// still decides on the device.
#if CUDART_VERSION >= 13000 && defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
TEST_F(DeepSeekV4CUDAKernels, CountedPrefillSplitOutputReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal=-1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware,ordinal));
    if (hardware.major!=9 || hardware.minor!=0) GTEST_SKIP()<<"Hopper split Wo requires sm_90a";
    // Ranked shape admits paired projections at 128-row multiples;
    // unpaired, short and empty replays reuse the same graph and banks.
    constexpr int capacity=4096, groups=2;
    constexpr float guard=-333.25f;
    constexpr std::uint64_t generation=42;
    const auto device=llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    DenseReplayWords words("wo.f32");
    // First-use smoke keeps the same physical capacity and loaded native
    // admission, but bounds live work to one padded row, then zero/repeat.
    const auto *smoke = std::getenv("LLAMINAR_TEST_DSV4_COUNTED_WO_TINY_REPLAY");
    const bool tiny = smoke && std::string_view(smoke) == "1";
    const auto ranks = tiny ? std::vector<int>{256} : std::vector<int>{128,129,256};
    const auto rowsToReplay = tiny ? std::vector<int>{1,0,1} :
        std::vector<int>{4096,0,1,16,31,32,63,64,65,127,128,129,511,512,513,4095,4096};
    for (int rank : ranks)
    {
        SCOPED_TRACE(rank);
        const int groupWidth=rank==256 ? 64 : 80;
        const int columns=rank==256 ? 256 : 537;
        const int fullK=groups*rank;
        DeviceBuffer<int> live(3);
        DeviceBuffer<float> input(capacity*groups*groupWidth), low(capacity*fullK+1u), out(capacity*columns+1u);
        DeviceBuffer<std::uint16_t> wa(groups*rank*groupWidth), wb(columns*fullK);
        const auto scratchWords=prefillOutputSplitBytes(capacity,groups,groupWidth,fullK)/sizeof(std::uint16_t);
        DeviceBuffer<std::uint16_t> scratch(scratchWords+128u);
        std::vector<float> x(input.count);
        for (std::size_t i=0;i<x.size();++i)
            x[i]=(1.0f+float(i%7)*0x1p-4f+float(i%19+1)*0x1p-13f+float(i%5+1)*0x1p-22f)*
                ((i&16u)?-1.0f:1.0f);
        auto weights=[](std::size_t n,unsigned s) {
            std::vector<std::uint16_t> w(n);
            for (std::size_t i=0;i<n;++i)
            {
                // Small dyadic weights keep the rounded products and their
                // whole-K sum exactly representable in FP32 on this tape.
                const float v=float(int((i%13+s)%7)-3)*0x1p-8f;
                w[i]=static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v)>>16);
            }
            return w;
        };
        const auto a=weights(wa.count,3u), b=weights(wb.count,5u);
        upload(input,x); upload(wa,a); upload(wb,b);
        const auto rows=llaminar2::DeviceRowRange::deviceCounted(capacity,live.data+1);
        const RowExtent extent{capacity,live.data+1};
        backend::AttentionOutputPartialBinding binding{
            .lowRank={extent,groups,rank,groupWidth,WeightFormat::BF16,wa.data,input.data,low.data},
            .outputWeights=backend::FloatingDecodeProjection{
                backend::FloatingDecodeProjection::Encoding::BF16,wb.data,columns,fullK},
            .partial={out.data,out.count-1u},.columns=columns,
            .splitPlanes={scratch.data,scratchWords}};
        auto shortBank=binding;
        shortBank.splitPlanes=shortBank.splitPlanes.first(scratchWords-1u);
        using Placement = llaminar2::deepseek4::PrefillWoPlacement;
        EXPECT_THROW((void)backend::PrefillAttentionPartialProgram::prepare(
            device,rows,shortBank,Placement::LocalTensorParallel,generation),std::invalid_argument);
        EXPECT_THROW((void)backend::PrefillAttentionPartialProgram::prepare(
            device,rows,binding,Placement::WholeProjection,generation),std::invalid_argument);
        const auto program=backend::PrefillAttentionPartialProgram::prepare(
            device,rows,binding,Placement::LocalTensorParallel,generation);
        EXPECT_THROW(program.record(stream_,generation+1u),std::invalid_argument);
        llaminar2::CUDAGraphCapture graph(stream_,ordinal);
        ASSERT_TRUE(graph.beginCapture());
        program.record(stream_,generation);
        ASSERT_TRUE(graph.endCapture());
        EXPECT_EQ(graph.computeNodeCount(),2u);
        unsigned splitNodes=0;
        const auto inspect=[&](auto &&self,cudaGraph_t g)->void {
            std::size_t count=0;
            CUDA_OK(cudaGraphGetNodes(g,nullptr,&count));
            std::vector<cudaGraphNode_t> nodes(count);
            CUDA_OK(cudaGraphGetNodes(g,nodes.data(),&count));
            for (auto node : nodes)
            {
                cudaGraphNodeType type{};
                CUDA_OK(cudaGraphNodeGetType(node,&type));
                if (type==cudaGraphNodeTypeGraph)
                {
                    cudaGraph_t child{};
                    CUDA_OK(cudaGraphChildGraphNodeGetGraph(node,&child));
                    self(self,child);
                    continue;
                }
                if (type!=cudaGraphNodeTypeKernel) continue;
                cudaKernelNodeParams params{};
                CUDA_OK(cudaGraphKernelNodeGetParams(node,&params));
                if (!params.func) continue;
                const char *name=nullptr;
                CUDA_OK(cudaFuncGetName(&name,params.func));
                ASSERT_NE(name,nullptr);
                if (std::string_view(name).find("countedWoSplitKernel")==std::string_view::npos) continue;
                ++splitNodes;
                EXPECT_EQ(params.sharedMemBytes,backend::split_output::kCountedWoDynamicShared);
                int resident=0;
                CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,params.func,
                    static_cast<int>(params.blockDim.x),params.sharedMemBytes));
                EXPECT_EQ(resident,2);
                std::cout << "loaded split Wo CTA/SM=" << resident << " dynamic shared=" << params.sharedMemBytes << '\n';
            }
        };
        ASSERT_NO_FATAL_FAILURE(inspect(inspect,graph.graph()));
        ASSERT_EQ(splitNodes,1u);
        ASSERT_TRUE(graph.instantiate());
        EXPECT_EQ(graph.loweredLiveLaunchSiteCount(),1u);

        std::vector<float> firstLow, firstOut;
        for (int m : rowsToReplay)
        {
            SCOPED_TRACE(m);
            upload(live,std::vector{567,m,997});
            upload(low,std::vector<float>(low.count,guard));
            upload(out,std::vector<float>(out.count,guard));
            CUDA_OK(cudaMemsetAsync(scratch.data,m&1?0x83:0x7f,scratch.count*sizeof(std::uint16_t),stream_));
            ASSERT_TRUE(graph.launch());
            auto actualLow=download(low), actualOut=download(out);
            ASSERT_EQ(download(live),(std::vector{567,m,997}));
            const auto tailIsGuard=[&](const auto &v,int n) {
                return std::all_of(v.begin()+m*n,v.end(),[&](float v){return v==guard;});
            };
            ASSERT_TRUE(tailIsGuard(actualLow,fullK));
            ASSERT_TRUE(tailIsGuard(actualOut,columns));
            words.append(std::span(actualLow).first(std::size_t(m)*fullK));
            words.append(std::span(actualOut).first(std::size_t(m)*columns));
            const auto planes=download(scratch);
            const auto poison=std::uint16_t(m&1?0x8383:0x7f7f);
            ASSERT_TRUE(std::all_of(planes.begin()+(m?scratchWords:0u),planes.end(),[&](auto v){return v==poison;}));
            if (!m) continue;
            if (firstLow.empty()) { firstLow=actualLow; firstOut=actualOut; }
            else {
                EXPECT_EQ(std::memcmp(firstLow.data(),actualLow.data(),std::size_t(m)*fullK*sizeof(float)),0);
                EXPECT_EQ(std::memcmp(firstOut.data(),actualOut.data(),std::size_t(m)*columns*sizeof(float)),0);
            }
            for (int r : {0,m/2,m-1})
            {
                std::vector<float> wantLow(fullK);
                for (int g=0;g<groups;++g)
                    for (int n=0;n<rank;++n)
                    {
                        auto &oracle=wantLow[g*rank+n];
                        oracle=replaySingleTermDot(x.data()+(r*groups+g)*groupWidth,a.data()+(g*rank+n)*groupWidth,groupWidth);
                        EXPECT_EQ(std::bit_cast<std::uint32_t>(actualLow[r*fullK+g*rank+n]),std::bit_cast<std::uint32_t>(oracle));
                    }
                for (int n=0;n<columns;++n)
                    EXPECT_NEAR(actualOut[r*columns+n],replaySingleTermDot(wantLow.data(),b.data()+n*fullK,fullK),5e-8f);
            }
        }
    }
    words.finish();
}

TEST_F(DeepSeekV4CUDAKernels, CountedPrefillSplitOutputModelRawRingReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal=-1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware,ordinal));
    if (hardware.major!=9 || hardware.minor!=0) GTEST_SKIP()<<"Hopper split Wo requires sm_90a";
    // TP2 final layer: four original K4096 Wo-a groups, each projecting
    // to rank 1024, then Wo-b maps the complete local K4096 to hidden 4096.
    constexpr int cap=4096, groups=4, groupK=4096, rank=1024, fullK=groups*rank, hidden=4096;
    constexpr int window=128, head=512;
    constexpr auto format=PackedKVEntryFormat{head,64};
    constexpr float guard=-333.25f;
    constexpr unsigned generation=43;
    const auto device=llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    DeviceBuffer<int> live(1), positions(cap);
    DeviceBuffer<float> input(std::size_t(cap)*groups*groupK), low(cap*fullK), out(cap*hidden), kv(cap*head);
    DeviceBuffer<std::uint16_t> wa(groups*rank*groupK), wb(hidden*fullK);
    const auto planeWords=prefillOutputSplitBytes(cap,groups,groupK,fullK)/sizeof(std::uint16_t);
    DeviceBuffer<std::uint16_t> planes(planeWords+64);
    const auto rawBytes=std::size_t(window)*format.entryBytes();
    DeviceBuffer<std::uint8_t> ring(rawBytes+16);
    // Exactly representable operands touch both ends of each Wo-a K and
    // read a second group's low-rank sector in Wo-b. The expected column
    // values below are independent of either resident projection schedule.
    const auto sourceA=[](int row,int group){ return 0.0625f*float(1+(row+group)%11); };
    const auto sourceB=[](int row,int group){ return 0.03125f*float(1+(2*row+group)%13); };
    const auto scale=[](int column){ return (column&1) ? 0.5f : 1.0f; };
    const auto expectedLow=[&](int row,int column){
        const int group=column/rank;
        return sourceA(row,group)*scale(column) - 0.5f*sourceB(row,group);
    };
    std::vector<float> x(input.count), rawKV(kv.count);
    for (int row=0; row<cap; ++row)
    {
        for (int group=0; group<groups; ++group)
        {
            const auto base=(std::size_t(row)*groups+group)*groupK;
            x[base]=sourceA(row,group);
            x[base+groupK-1]=sourceB(row,group);
        }
        for (int c=0; c<head; ++c) rawKV[row*head+c]=0.125f*float((row+c)%9-4);
    }
    std::vector<std::uint16_t> a(wa.count), b(wb.count);
    for (int i=0; i<fullK; ++i)
    {
        const auto base=std::size_t(i)*groupK;
        a[base]=qat::encodeBF16(scale(i));
        a[base+groupK-1]=qat::encodeBF16(-0.5f);
    }
    for (int i=0; i<hidden; ++i)
    {
        const auto base=std::size_t(i)*fullK;
        b[base+i]=qat::encodeBF16(1.0f);
        b[base+(i+rank)%fullK]=qat::encodeBF16(-1.0f);
    }
    upload(input,x); upload(kv,rawKV); upload(wa,a); upload(wb,b);
    std::vector<std::uint8_t> expectedRing(ring.count,0xa5);
    upload(ring,expectedRing);
    const auto rows=llaminar2::DeviceRowRange::deviceCounted(cap,live.data);
    const RowExtent extent{cap,live.data};
    backend::AttentionOutputPartialBinding binding{
        .lowRank={extent,groups,rank,groupK,WeightFormat::BF16,wa.data,input.data,low.data},
        .outputWeights=backend::FloatingDecodeProjection{
            backend::FloatingDecodeProjection::Encoding::BF16,wb.data,hidden,fullK},
        .partial={out.data,out.count},.columns=hidden,
        .raw=RawStoreArgs{extent,format,window,positions.data,kv.data,ring.data},
        .splitPlanes={planes.data,planeWords}};
    using Placement=llaminar2::deepseek4::PrefillWoPlacement;
    const auto program=backend::PrefillAttentionPartialProgram::prepare(
        device,rows,binding,Placement::LocalTensorParallel,generation);
    // Query the loaded kernel that the production split admission just sealed.
    const auto *entry=backend::split_output::prepareEntry();
    cudaFuncAttributes attributes{};
    CUDA_OK(cudaFuncGetAttributes(&attributes,entry));
    ASSERT_EQ(attributes.maxThreadsPerBlock,256);
    constexpr auto dynamic=backend::split_output::kCountedWoDynamicShared;
    int resident=0;
    CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,entry,attributes.maxThreadsPerBlock,dynamic));
    ASSERT_EQ(resident,2);
    std::cout << "loaded model split Wo CTA/SM=" << resident << " dynamic shared=" << dynamic << '\n';
    llaminar2::CUDAGraphCapture graph(stream_,ordinal);
    ASSERT_TRUE(graph.beginCapture());
    program.record(stream_,generation);
    ASSERT_TRUE(graph.endCapture());
    ASSERT_TRUE(graph.instantiate());
    ASSERT_EQ(graph.loweredLiveLaunchSiteCount(),1u);
    int first=8192;
    for (const int m : {1,65,4096,0,17,4095,4096})
    {
        SCOPED_TRACE(m);
        std::vector<int> pos(cap);
        for (int r=0; r<cap; ++r) pos[r]=first+r;
        upload(positions,pos);
        upload(live,std::vector{m});
        upload(low,std::vector<float>(low.count,guard));
        upload(out,std::vector<float>(out.count,guard));
        CUDA_OK(cudaMemsetAsync(planes.data,0xa5,planes.count*sizeof(std::uint16_t),stream_));
        ASSERT_TRUE(graph.launch());
        const auto l=download(low), o=download(out);
        const auto p=download(planes);
        ASSERT_TRUE(std::all_of(l.begin()+m*fullK,l.end(),[](float v){return v==guard;}));
        ASSERT_TRUE(std::all_of(o.begin()+m*hidden,o.end(),[](float v){return v==guard;}));
        ASSERT_TRUE(std::all_of(p.begin()+(m?planeWords:0),p.end(),[](auto v){return v==0xa5a5u;}));
        for (const int r : {0,m/2,m-1})
        {
            if (!m) continue;
            for (int i=0; i<hidden; ++i)
            {
                EXPECT_FLOAT_EQ(l[r*fullK+i],expectedLow(r,i));
                EXPECT_FLOAT_EQ(o[r*hidden+i],expectedLow(r,i)-expectedLow(r,(i+rank)%fullK));
            }
        }
        for (int r=std::max(0,m-window); r<m; ++r)
        {
            const auto offset=std::size_t((first+r)%window)*format.entryBytes();
            qat::packKVEntry(format,rawKV.data()+r*head,expectedRing.data()+offset);
        }
        ASSERT_EQ(download(ring),expectedRing);
        first+=137;
    }
}
#endif // CUDART_VERSION >= 13000 && defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
