/** @file DeepSeekV4PrefillK64Replay.inc
 * @brief Exercise production capped R4 launch sizing and the stale Wo-a tail loan.
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4FusedWo.h"
#include <numeric>

#if CUDART_VERSION >= 13000 && defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
TEST_F(DeepSeekV4CUDAKernels, CountedR4K64TailLoanReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    namespace output = backend::split_output;
    int ordinal=-1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device=llaminar2::DeviceId::cuda(ordinal);
    llaminar2::initializeCUDAHardwareMetadata();
    constexpr auto phase=backend::NativeAttentionPhase::CountedTensorParallelPrefill;
    if (!backend::prefillDecodedKVSelected(device,phase,4) ||
        backend::prefillDecodedKVArithmetic()!=DecodedSparseQP::RoundedBF16)
        GTEST_SKIP() << "requires the sm_90a rounded Hopper member";
    constexpr int cap=kR4K64PhysicalRows, heads=32, window=128, topK=512, poolRows=128;
    constexpr unsigned groups=4, woK=4096, cols=128, fullK=groups*cols, fullCols=128;
    constexpr int idxHeads=64, idxWidth=128;
    constexpr PackedKVEntryFormat format{512,64};
    constexpr PackedIndexerKeyFormat idxFormat{idxWidth};
    constexpr float guard=-333.25f;
    constexpr auto generation=91u;
    const auto sm=static_cast<unsigned>(llaminar2::cudaHardwareMetadata().at(ordinal).sm_count);
    ASSERT_GT(sm,8u);
    const auto reserve=llaminar2::NativeCoResidencyReservation::reserveProcessors(sm-8u);

    DeviceBuffer<int> live(1), positions(cap), selected(cap*topK);
    DeviceBuffer<float> q(std::size_t(cap)*heads*format.headDim), kv(cap*format.headDim), sinks(heads),
        low(cap*fullK), result(cap*fullCols), iq(cap*idxHeads*idxWidth), weight(cap*idxHeads), scores(poolRows);
    DeviceBuffer<std::uint8_t> ring(window*format.entryBytes()), pool(poolRows*format.entryBytes()),
        idx(poolRows*idxFormat.entryBytes());
    const auto decodedLayout=PrefillDecodedKVLayout(format.headDim,poolRows,window,cap);
    const auto splitBytes=prefillOutputSplitBytes(cap,groups,woK,fullK);
    DeviceBuffer<std::uint16_t> bank(std::max(decodedLayout.bytes(),splitBytes)/sizeof(std::uint16_t)),
        wa(groups*cols*woK), wb(fullCols*fullK), stripe(q.count);
    DeviceBuffer<unsigned> submitted(6);
    const auto stripeLayout=FusedWoAOperandLayout::bind(cap,heads,format.headDim,groups,woK,stripe.count*sizeof(std::uint16_t));
    const auto zeros=[&](auto &v) { CUDA_OK(cudaMemsetAsync(v.data,0,v.count*sizeof(*v.data),stream_)); };
    zeros(q); zeros(sinks); zeros(iq); zeros(weight); zeros(idx); zeros(scores);
    upload(kv,std::vector<float>(kv.count,0.125f));
    std::vector<std::uint8_t> poolData(pool.count);
    const std::vector<float> value(format.headDim,0.125f);
    for (int i=0;i<poolRows;++i) qat::packKVEntry(format,value.data(),poolData.data()+i*format.entryBytes());
    upload(pool,poolData);
    const auto raw=std::vector<std::uint8_t>(ring.count,0u);
    std::vector<std::uint16_t> hostWA(wa.count), hostWB(wb.count);
    hostWA[0]=hostWB[0]=qat::encodeBF16(1.0f);
    upload(wa,hostWA); upload(wb,hostWB);
    std::vector<int> pos(cap);
    std::iota(pos.begin(),pos.end(),0);
    upload(positions,pos);

    const auto rows=llaminar2::DeviceRowRange::deviceCounted(cap,live.data);
    const RowExtent e{cap,live.data};
    const RawStoreArgs rawArgs{e,format,window,positions.data,kv.data,ring.data};
    const output::Arguments wo{rows,rawArgs,
        {reinterpret_cast<const float *>(stripe.data),wa.data,low.data,groups,cols,woK},
        {low.data,wb.data,result.data,1u,fullCols,fullK},bank.data};
    backend::NativeAttentionBinding binding{rows,
        {.extent=e,.heads=heads,.format=format,.window=window,.ratio=4,.topK=topK,.access=CompressedAccess::Selected,
         .scale=0x1.6a09e6p-5f,.rope={.ropeDim=64,.base=160000.f},.positions=positions.data,.query=q.data,
         .chunkKV=kv.data,.rawRing=ring.data,.pool=pool.data,.selected=selected.data,.sinks=sinks.data,
         .output=reinterpret_cast<float *>(stripe.data)},
        rawArgs,IndexerTopKArgs{e,idxHeads,idxFormat,4,topK,poolRows,1,positions.data,iq.data,weight.data,
            1.0f,idx.data,scores.data,selected.data},phase,backend::NativeDecodedKVBinding{bank.data,decodedLayout},
        std::make_shared<const output::FusedWoOutputCut>(output::FusedWoOutputCut{wo,stripeLayout,stripe.data}),
        512,CountedSparseRecipe::HopperR4K64};
    auto foreign=binding;
    foreign.attention.ratio=128;
    EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device,foreign,generation,reserve),std::invalid_argument);
    auto overlapping=wo;
    overlapping.stripe.output=reinterpret_cast<float *>(bank.data);
    overlapping.full.input=overlapping.stripe.output;
    foreign=binding;
    foreign.fusedWo=std::make_shared<const output::FusedWoOutputCut>(output::FusedWoOutputCut{overlapping,stripeLayout,stripe.data});
    EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device,foreign,generation,reserve),std::invalid_argument);
    const auto program=backend::NativeAttentionProgram::prepare(device,binding,generation,reserve);
    llaminar2::CUDAGraphCapture graph(stream_,ordinal), sizing(stream_,ordinal);
    for (auto *g:{&graph,&sizing})
    {
        ASSERT_TRUE(g->beginCapture());
        program.record(stream_,generation);
        ASSERT_TRUE(g->endCapture());
    }
    cudaGraphNode_t sparse{};
    const auto find=[&](auto &&self,cudaGraph_t g)->void {
        std::size_t n=0;
        CUDA_OK(cudaGraphGetNodes(g,nullptr,&n));
        std::vector<cudaGraphNode_t> nodes(n);
        CUDA_OK(cudaGraphGetNodes(g,nodes.data(),&n));
        for (auto node:nodes)
        {
            cudaGraphNodeType type;
            CUDA_OK(cudaGraphNodeGetType(node,&type));
            if (type==cudaGraphNodeTypeGraph)
            {
                cudaGraph_t child;
                CUDA_OK(cudaGraphChildGraphNodeGetGraph(node,&child));
                self(self,child);
            }
            else if (type==cudaGraphNodeTypeKernel)
            {
                cudaKernelNodeParams params{};
                CUDA_OK(cudaGraphKernelNodeGetParams(node,&params));
                if (!params.func) continue;
                const char *name=nullptr;
                CUDA_OK(cudaFuncGetName(&name,params.func));
                if (std::string_view(name).find("fusedK64WoKernel")!=std::string_view::npos)
                {
                    ASSERT_EQ(sparse,nullptr);
                    sparse=node;
                }
            }
        }
    };
    find(find,sizing.graph());
    ASSERT_NE(sparse,nullptr);
    cudaKernelNodeParams params{};
    CUDA_OK(cudaGraphKernelNodeGetParams(sparse,&params));
    ASSERT_EQ(params.blockDim.x,kR4K64Threads);
    cudaKernelNodeAttrValue cooperative{};
    CUDA_OK(cudaGraphKernelNodeGetAttribute(sparse,cudaKernelNodeAttributeCooperative,&cooperative));
    ASSERT_EQ(cooperative.cooperative,1);
    void *args[]{&submitted.data};
    params.func=backend::test_detail::submittedGridProbeEntry();
    params.sharedMemBytes=0;
    params.kernelParams=args;
    CUDA_OK(cudaGraphKernelNodeSetParams(sparse,&params));
    ASSERT_TRUE(graph.instantiate());
    ASSERT_TRUE(sizing.instantiate());
    ASSERT_EQ(graph.loweredLiveLaunchSiteCount(),2u);

    std::vector<float> beforeSmall, beforeLarge;
    for (int m:{192,5,0,5,192})
    {
        SCOPED_TRACE(m);
        upload(live,std::vector{m});
        upload(ring,raw);
        upload(result,std::vector<float>(result.count,guard));
        // Leave the entire low-rank result and producer tail dirty at the
        // large→small transition. Vary poison before the large replays.
        if (m==192)
            CUDA_OK(cudaMemsetAsync(low.data,beforeLarge.empty()?0xff:0x7f,low.count*sizeof(float),stream_));
        zeros(submitted);
        ASSERT_TRUE(sizing.launch());
        const auto actual=download(submitted);
        EXPECT_EQ(actual[0],r4K64Grid(m,8));
        EXPECT_EQ(actual[3],m?kR4K64Threads:0u);
        ASSERT_TRUE(graph.launch());
        const auto all=download(result);
        const auto valid=std::size_t(m)*fullCols;
        ASSERT_TRUE(std::all_of(all.begin()+valid,all.end(),[](float v){return v==guard;}));
        if (m==0) { EXPECT_EQ(download(ring),raw); continue; }
        // All Q and sink scores are zero. The only nonzero Wo coefficient
        // selects the first head/channel (not a rotary channel) and col 0.
        for (int row=0; row<m; ++row)
        {
            const int keys=std::min(row+1,window)+(row+1)/4;
            EXPECT_NEAR(all[row*fullCols],0.125f*float(keys)/float(keys+1),0.0006f);
            for (unsigned c=1;c<fullCols;++c) EXPECT_EQ(all[row*fullCols+c],0.0f);
        }
        auto &before=m==192?beforeLarge:beforeSmall;
        if (before.empty()) before.assign(all.begin(),all.begin()+valid);
        else EXPECT_TRUE(std::equal(before.begin(),before.end(),all.begin()));
    }
}
#endif
