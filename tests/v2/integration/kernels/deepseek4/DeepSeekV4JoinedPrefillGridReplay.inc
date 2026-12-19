// Included in the packed post replay after preparing its original projection
// and reduced post roles. Exercise the real joined roster, but replace ALL
// arithmetic leaves in this private graph with submitted-grid witnesses.
if (mode == PackedPostReplay::JoinedGrid)
{
    llaminar2::initializeCUDAHardwareMetadata();
    constexpr int poolRows = 1048576 / 4, slabRows = 4, indexHeads = 64, indexDim = 128, shortlistK = 512;
    const auto rope = RopePolicy::make(64, 10000.f, 0, 1.f, 32.f, 1.f);
    const RopePolicy noRope{.ropeDim = 0};
    DeviceBuffer<float> qA(capacity * 16), qB(capacity * rawFormat.headDim), qGain(16), rawGain(rawFormat.headDim),
        aWeight(16 * width), bWeight(16 * rawFormat.headDim), kvWeight(width * rawFormat.headDim),
        ingressNorm(capacity * width), ingressPost(capacity * hc), ingressComb(capacity * hc * hc),
        ingressMix(capacity * mixWidth);
    using F = backend::FloatingDecodeProjection;
    const auto fp32 = [](const float *w, float *out, int columns, int reduction) {
        return backend::DecodeProjectionOutput{F{F::Encoding::FP32,w,columns,reduction},out,columns};
    };
    // Although the arithmetic nodes are replaced, admission still requires a
    // real CSA producer and the very same query slot on the score edge.
    constexpr int indexWidth = indexHeads * indexDim, compactWidth = 2 * indexDim;
    DeviceBuffer<float> indexQuery(capacity * indexWidth), indexWeights(capacity * indexHeads),
        queryMatrix(16 * indexWidth), weightsMatrix(width * indexHeads),
        compactMatrices(4 * width * compactWidth), compactOutputs(4 * capacity * compactWidth);
    const auto compactProjection = [&](int role) {
        return fp32(compactMatrices.data + role * width * compactWidth,
                    compactOutputs.data + role * capacity * compactWidth, compactWidth, width);
    };
    const backend::DecodeIngressBinding ingressBinding{
        .mixes=fp32(mixWeight.data,ingressMix.data,mixWidth,hc*width),
        .read={.extent=extent,.hc=hc,.hidden=width,.trunk=layerTrunk.data,.mixes=ingressMix.data,
            .scale=mixScale.data,.base=mixBase.data,.gain=gain.data,.output=ingressNorm.data,
            .post=ingressPost.data,.comb=ingressComb.data},
        .queryA=fp32(aWeight.data,qA.data,16,width),
        .queryBottleneck={extent,1,16,true,1e-6f,qGain.data,noRope,false,ActivationQuant::None,rawPositions.data,qA.data},
        .queryB=fp32(bWeight.data,qB.data,rawFormat.headDim,16),
        .queryFinish={extent,1,rawFormat.headDim,true,1e-6f,nullptr,rope,false,ActivationQuant::None,rawPositions.data,qB.data},
        .rawKV=fp32(kvWeight.data,rawKV.data,rawFormat.headDim,width),
        .rawFinish={extent,1,rawFormat.headDim,true,1e-6f,rawGain.data,rope,false,
            ActivationQuant::FP8NopeBF16Rope,rawPositions.data,rawKV.data},
        .compressor=backend::DecodeCompressorInputs{compactProjection(0),compactProjection(1)},
        .indexer=backend::DecodeIndexerInputs{
            .compressor={compactProjection(2),compactProjection(3)},
            .weights=fp32(weightsMatrix.data,indexWeights.data,indexHeads,width),
            .query=fp32(queryMatrix.data,indexQuery.data,indexWidth,16),
            .queryFinish={extent,indexHeads,indexDim,false,1e-6f,nullptr,rope,false,
                ActivationQuant::HadamardFP4,rawPositions.data,indexQuery.data}}};
    const auto ingress = backend::PrefillIngressProgram::prepare(device,{rows,ingressBinding},generation,reserve);
    const PackedIndexerKeyFormat keyFormat{indexDim};
    DeviceBuffer<std::uint8_t> indexPool(std::size_t(poolRows)*keyFormat.entryBytes()),
        sparsePool(std::size_t(poolRows)*rawFormat.entryBytes());
    DeviceBuffer<float> score(std::size_t(slabRows)*poolRows), sinks(1), attentionOut(capacity*rawFormat.headDim);
    DeviceBuffer<std::int32_t> shortlist(capacity*shortlistK);
    const PrefillDecodedKVLayout decodedLayout(rawFormat.headDim,poolRows,window,capacity);
    DeviceBuffer<std::uint16_t> decoded(decodedLayout.bytes()/sizeof(std::uint16_t));
    const backend::NativeAttentionBinding attentionBinding{rows,
        {extent,1,rawFormat,window,4,shortlistK,CompressedAccess::Selected,0.125f,rope,rawPositions.data,
            qB.data,rawKV.data,raw.ring,sparsePool.data,shortlist.data,sinks.data,attentionOut.data,nullptr,1},
        raw,
        IndexerTopKArgs{extent,indexHeads,keyFormat,4,shortlistK,poolRows,slabRows,rawPositions.data,
            indexQuery.data,indexWeights.data,0.125f,indexPool.data,score.data,shortlist.data},
        backend::NativeAttentionPhase::CountedTensorParallelPrefill,
        backend::NativeDecodedKVBinding{decoded.data,decodedLayout}};
    const auto nativeAttention=backend::NativeAttentionProgram::prepare(device,attentionBinding,generation,reserve);
    auto joinedPostBinding=suffixBinding;
    joinedPostBinding.boundary=backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::LocalIntermediateShard};
    joinedPostBinding.terminal=HCWriteArgs{.hidden=width};
    joinedPostBinding.routed.demand=llaminar2::MoEGroupedPlanDemand::None;
    DeviceBuffer<std::uint16_t> rounded(countedPrefillPostRoundedBytes(capacity,width)/sizeof(std::uint16_t));
    const auto joinedPost=backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
        device,joinedPostBinding,span(rounded),generation,reserve);
    backend::DenseTPPrefillGridControl joined(device,rows,rawPositions.data,true);
    using Role=backend::DenseTPPrefillGridControl::Role;
    joined.bind(ingress,stream_,generation);
    joined.bind(partial,stream_,generation);
    joined.bind(joinedPost,stream_,generation);
    {
        DeviceBuffer<float> foreignQuery(capacity * indexWidth);
        auto disconnected = attentionBinding;
        disconnected.indexer->query = foreignQuery.data;
        const auto foreign = backend::NativeAttentionProgram::prepare(device,disconnected,generation,reserve);
        joined.bind(foreign,stream_,generation);
        EXPECT_THROW(joined.record(Role::Ingress,stream_,generation), std::invalid_argument);
        joined.retire(Role::Attention);
    }
    joined.bind(nativeAttention,stream_,generation);
    llaminar2::CUDAGraphCapture joinedGraph(stream_,ordinal);
    ASSERT_TRUE(joinedGraph.beginCapture());
    for(auto role:{Role::Ingress,Role::Attention,Role::Projection,Role::Post}) joined.record(role,stream_,generation);
    ASSERT_TRUE(joinedGraph.endCapture());
    DeviceBuffer<unsigned> submitted(5*6);
    unsigned nleaves=0, shortlistLeaf=5, selectors=0;
    const auto replace=[&](auto &&self,cudaGraph_t graph)->void {
        std::size_t n=0;
        CUDA_OK(cudaGraphGetNodes(graph,nullptr,&n));
        std::vector<cudaGraphNode_t> nodes(n);
        CUDA_OK(cudaGraphGetNodes(graph,nodes.data(),&n));
        for(auto node:nodes) {
            cudaGraphNodeType type{};
            CUDA_OK(cudaGraphNodeGetType(node,&type));
            if(type==cudaGraphNodeTypeGraph) {
                cudaGraph_t child{};
                CUDA_OK(cudaGraphChildGraphNodeGetGraph(node,&child));
                self(self,child);
                continue;
            }
            if(type!=cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeParams params{};
            CUDA_OK(cudaGraphKernelNodeGetParams(node,&params));
            const char *entry=nullptr;
            CUDA_OK(cudaFuncGetName(&entry,params.func));
            const std::string_view name(entry);
            if(name.find("selectDensePrefillCSALayer")!=std::string_view::npos) { ++selectors; continue; }
            ASSERT_LT(nleaves,5u);
            if(name.find("competitiveShortlistKernel")!=std::string_view::npos) shortlistLeaf=nleaves;
            auto *slot=submitted.data+6*nleaves++;
            void *args[]{&slot};
            params.func=backend::test_detail::submittedGridProbeEntry();
            params.sharedMemBytes=0;
            params.kernelParams=args;
            CUDA_OK(cudaGraphKernelNodeSetParams(node,&params));
        }
    };
    ASSERT_NO_FATAL_FAILURE(replace(replace,joinedGraph.graph()));
    ASSERT_EQ(nleaves,5u);
    ASSERT_EQ(selectors,1u);
    ASSERT_LT(shortlistLeaf,5u);
    ASSERT_TRUE(joinedGraph.instantiate());
    ASSERT_EQ(joinedGraph.loweredLiveLaunchSiteCount(),5u);
    for(int count:{19,7,0,19}) {
        std::vector<int32_t> positions(capacity,-1);
        for(int i=0;i<count;++i) positions[i]=3070+i;
        upload(rawPositions,positions);
        upload(live,std::vector<int32_t>{-1,count,-1});
        upload(submitted,std::vector<unsigned>(submitted.count,0));
        ASSERT_TRUE(joinedGraph.launch());
        CUDA_OK(cudaStreamSynchronize(stream_));
        const auto actual=download(submitted);
        const auto *seen=actual.data()+6*shortlistLeaf;
        // Positions 3070..3088 admit seven 128-key tiles per 16 rows;
        // the one joined grid serves peak score work or radix rows.
        const auto groups = static_cast<unsigned>((count + 15) / 16);
        const auto resident = llaminar2::cudaHardwareMetadata().at(ordinal).sm_count - 1u;
        const auto peak = std::max(static_cast<unsigned>(count), 7u * groups);
        EXPECT_EQ(seen[0], std::min(resident, peak));
        EXPECT_EQ(seen[3], count ? 512u : 0u);
    }
    // Restore the shared test fixtures for the surrounding post replay.
    upload(rawPositions,rawPositionValues);
}
