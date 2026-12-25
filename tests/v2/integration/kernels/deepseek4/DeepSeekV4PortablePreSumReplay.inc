/** @file DeepSeekV4PortablePreSumReplay.inc
 * @brief Compare a counted two-grid TP layer to the uncontracted CUDA components.
 * Included in the packed post fixture: its Q8 stripe, prepared expert matrices,
 * and counted post are real. No collective is needed in this local replay; the
 * partial itself supplies the post input in both graphs. Q-A and Wo-B share the
 * same K32 scratch addresses, with distinct source matrices in every codebook.
 */
if (portable)
{
    using Grid = backend::DenseTPPrefillGridControl;
    using Role = Grid::Role;
    constexpr int heads = 4, ixHeads = 64, dim = 128, poolRows = 544, top = 512, slab = 4;
    ASSERT_EQ(width, groups * rank);
    ASSERT_EQ(heads * dim, groups * groupWidth);
    ASSERT_EQ(width, intermediate);
    const auto rope = RopePolicy::make(64, 10000.f, 0, 1.f, 32.f, 1.f);
    DeviceBuffer<float> qA(capacity * width), qB(capacity * heads * dim), qWeight(width * heads * dim),
        kvWeight(width * dim), sinks(heads), norm(capacity * width), mix(capacity * mixWidth);
    upload(qWeight, randomVector(qWeight.count, 894u, 0.03125f));
    upload(kvWeight, randomVector(kvWeight.count, 895u, 0.0625f));
    upload(sinks, randomVector(sinks.count, 896u, 0.125f));
    upload(residual, randomVector(residual.count, 897u, 0.25f));
    const auto floatingProjection = [&](const auto &w, float *out, int columns) {
        return backend::DecodeProjectionOutput{Weight{Weight::Encoding::FP32, w.data, columns, width}, out, columns};
    };
    backend::DecodeIngressBinding ops{
        .mixes = {mixProjection, mix.data, mixWidth},
        .read = {.extent=extent, .hc=hc, .hidden=width, .trunk=residual.data, .mixes=mix.data,
            .scale=mixScale.data, .base=mixBase.data, .gain=gain.data, .output=norm.data,
            .post=attnPost.data, .comb=attnComb.data},
        .queryA = {backend::NativeDecodeProjection{rg}, qA.data, width},
        .queryBottleneck = {extent,1,width,true,1e-6f,gain.data,RopePolicy{.ropeDim=0},false,
            ActivationQuant::None,rawPositions.data,qA.data},
        .queryB = floatingProjection(qWeight,qB.data,heads * dim),
        .queryFinish = {extent,heads,dim,true,1e-6f,nullptr,rope,false,ActivationQuant::None,rawPositions.data,qB.data},
        .rawKV = floatingProjection(kvWeight,rawKV.data,dim),
        .rawFinish = {extent,1,dim,true,1e-6f,gain.data,rope,false,ActivationQuant::FP8NopeBF16Rope,
            rawPositions.data,rawKV.data},
        .codes = span(hiddenCodes), .scales = span(hiddenScales)};
    auto output = partialBinding;
    output.outputWeights = backend::NativeDecodeProjection{rd};
    output.codes = ops.codes;
    output.scales = ops.scales;
    const auto projectionOnly = backend::PrefillAttentionPartialProgram::prepare(device, rows, output, placement, generation, reserve);
    auto reduced = suffixBinding;
    reduced.boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::LocalIntermediateShard};
    reduced.terminal = HCWriteArgs{.hidden=width};
    reduced.routed.demand = llaminar2::MoEGroupedPlanDemand::None;
    const auto oraclePost = backend::PackedPrefillPostAttentionProgram::prepare(device, reduced, generation, reserve);
    upload(runtime, firstShardOf(originalRuntime, floating ? floatIntermediate : intermediate));
    DeviceBuffer<int> visits(llaminar2::sampling_math::kDeviceGenerationControlCount);
    reduced.visit = {visits.data + GridVisit::offset(GridPhase::Prefill), 0, 1};
    const auto after = backend::PackedPrefillPostAttentionProgram::prepare(device, reduced, generation, reserve);
    // Cover every dense codebook on window attention; one format additionally
    // crosses both compact-state cadences and the all-fit/competitive boundary.
    for (const int ratio : {0, 128, 4})
    {
        if (ratio && packed != &nativeFormat) continue;
        SCOPED_TRACE(ratio);
        const bool csa = ratio == 4;
        const CompressorGeometry main{ratio,dim,poolRows,CompressedStream::Attention,64};
        const CompressorGeometry ix{4,dim,poolRows,CompressedStream::Indexer,0};
        const int n = main.projectionWidth(), k = ix.projectionWidth();
        DeviceBuffer<float> mainKV(capacity*n), mainGate(capacity*n), mainKVW(width*n), mainGateW(width*n),
            carry(main.stateRows()*n), carryGate(carry.count), ape(ratio*n), ixKV(capacity*k), ixGate(capacity*k),
            ixKVW(width*k), ixGateW(width*k), ixCarry(ix.stateRows()*k), ixCarryGate(ixCarry.count), ixApe(4*k),
            ixQ(csa ? capacity*ixHeads*dim : 0), ixQW(csa ? width*ixHeads*dim : 0), ixW(capacity*ixHeads),
            ixWW(width*ixHeads), score(slab*poolRows);
        DeviceBuffer<std::uint8_t> pool(poolRows*main.entryBytes()), ixPool(poolRows*ix.entryBytes());
        DeviceBuffer<int> selected(capacity*top);
        backend::PrefillIngressBinding src{.rows=rows, .operators=ops,
            .queryArithmetic=PrefillQueryArithmetic::CountedDenseTensorParallel};
        backend::NativeAttentionBinding sparse{.rows=rows,
            .attention={extent,heads,rawFormat,window,ratio,csa ? top : 0,
                csa ? CompressedAccess::Selected : ratio ? CompressedAccess::All : CompressedAccess::None,
                0.125f,rope,rawPositions.data,qB.data,rawKV.data,raw.ring,ratio ? pool.data : nullptr,
                csa ? selected.data : nullptr,sinks.data,attention.data},
            .raw=raw,.phase=backend::NativeAttentionPhase::CountedTensorParallelPrefill};
        if (ratio)
        {
            upload(mainKVW,randomVector(mainKVW.count,911u,0.0625f));
            upload(mainGateW,randomVector(mainGateW.count,912u,0.0625f));
            upload(ape,randomVector(ape.count,913u,0.125f));
            src.operators.compressor = backend::DecodeCompressorInputs{
                floatingProjection(mainKVW,mainKV.data,n),floatingProjection(mainGateW,mainGate.data,n)};
            src.compressedAttention = backend::IngressCompactStateBinding{{extent,main,rawPositions.data,mainKV.data,
                mainGate.data,ape.data,carry.data,carryGate.data,gain.data,1e-6f,rope,pool.data},carry.data,carryGate.data};
        }
        if (csa)
        {
            unsigned seed = 921;
            for (auto *w : {&ixKVW,&ixGateW,&ixQW,&ixWW,&ixApe}) upload(*w,randomVector(w->count,seed++,0.0625f));
            src.operators.indexer = backend::DecodeIndexerInputs{
                {floatingProjection(ixKVW,ixKV.data,k),floatingProjection(ixGateW,ixGate.data,k)},
                floatingProjection(ixWW,ixW.data,ixHeads),floatingProjection(ixQW,ixQ.data,ixHeads*dim),
                {extent,ixHeads,dim,false,1e-6f,nullptr,rope,false,ActivationQuant::HadamardFP4,rawPositions.data,ixQ.data}};
            src.compressedIndexer = backend::IngressCompactStateBinding{{extent,ix,rawPositions.data,ixKV.data,
                ixGate.data,ixApe.data,ixCarry.data,ixCarryGate.data,gain.data,1e-6f,rope,ixPool.data},ixCarry.data,ixCarryGate.data};
            sparse.indexer = IndexerTopKArgs{extent,ixHeads,PackedIndexerKeyFormat{dim},4,top,poolRows,slab,
                rawPositions.data,ixQ.data,ixW.data,0.125f,ixPool.data,score.data,selected.data};
        }
        const auto before = backend::PrefillIngressProgram::prepare(device,src,generation,reserve);
        const auto standalone = backend::NativeAttentionProgram::prepare(device,sparse,generation,reserve);
        Grid joined(device,rows,rawPositions.data,csa,Grid::WoCut::JoinedOriginal,CountedRoutedArithmetic::ExactQ8);
        sparse.joinedIngress = joined.joinedIngress();
        auto disconnected = output;
        disconnected.lowRank.input = qB.data;
        sparse.originalWo = &disconnected;
        EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device,sparse,generation,reserve),std::invalid_argument);
        sparse.originalWo = &output;
        sparse.visit = reduced.visit;
        const auto whole = backend::NativeAttentionProgram::prepare(device,sparse,generation,reserve);
        joined.bind(before,stream_,generation);
        joined.bind(whole,stream_,generation);
        joined.bind(after,stream_,generation);
        EXPECT_THROW(joined.bind(projectionOnly,stream_,generation),std::invalid_argument);
        llaminar2::CUDAGraphCapture oracle(stream_,ordinal), candidate(stream_,ordinal);
        ASSERT_TRUE(oracle.beginCapture());
        before.record(stream_,generation);
        standalone.record(stream_,generation);
        projectionOnly.record(stream_,generation);
        oraclePost.record(stream_,generation);
        ASSERT_TRUE(oracle.endCapture());
        ASSERT_TRUE(oracle.instantiate());
        ASSERT_TRUE(candidate.beginCapture());
        joined.record(Role::Attention,stream_,generation);
        joined.record(Role::Post,stream_,generation);
        ASSERT_TRUE(candidate.endCapture());
        ASSERT_EQ(candidate.computeNodeCount(),3u); // One live selector and exactly two compute entries.
        ASSERT_TRUE(candidate.instantiate());
        ASSERT_EQ(candidate.loweredLiveLaunchSiteCount(),2u);
        const auto replay = [&](auto &capture, int count) {
            std::vector<std::int32_t> pos(capacity,-1);
            for (int r=0;r<count;++r) pos[r]=2046+r;
            upload(rawPositions,pos);
            upload(live,std::vector<std::int32_t>{-1,count,-1});
            auto ring = rawPoison;
            std::fill(ring.begin()+8,ring.end()-8,0);
            upload(rawRing,ring);
            for (auto *out : {&attention,&low,&wo,&combined}) upload(*out,std::vector<float>(out->count,guard));
            if (ratio)
            {
                upload(pool,std::vector<std::uint8_t>(pool.count));
                for (auto *state : {&carry,&carryGate}) upload(*state,std::vector<float>(state->count));
            }
            if (csa)
            {
                upload(ixPool,std::vector<std::uint8_t>(ixPool.count));
                for (auto *state : {&ixCarry,&ixCarryGate}) upload(*state,std::vector<float>(state->count));
                upload(selected,std::vector<int>(selected.count,-7));
            }
            EXPECT_TRUE(capture.launch());
            std::vector<std::uint8_t> bytes;
            const auto append = [&](const auto &buffer) {
                const auto data = download(buffer);
                const auto *p = reinterpret_cast<const std::uint8_t *>(data.data());
                bytes.insert(bytes.end(),p,p+data.size()*sizeof(data[0]));
            };
            append(rawRing); append(attention); append(low); append(wo); append(combined);
            if (ratio) { append(pool); append(carry); append(carryGate); }
            if (csa) { append(ixPool); append(ixCarry); append(ixCarryGate); append(selected); }
            return bytes;
        };
        llaminar2::CUDAGraphCapture witness(stream_,ordinal);
        ASSERT_TRUE(witness.beginCapture());
        joined.record(Role::Attention,stream_,generation);
        joined.record(Role::Post,stream_,generation);
        ASSERT_TRUE(witness.endCapture());
        DeviceBuffer<unsigned> submitted(12);
        ASSERT_NO_FATAL_FAILURE(backend::test_detail::installPreSumWitness(witness.graph(),submitted.data,
            "selectPortablePrefillLayer","deepSeekV4PortablePreSum",
            [](std::string_view name) { return name.contains("nativePrefillPostAttentionKernel"); }));
        ASSERT_TRUE(witness.instantiate());
        for (const int count : {capacity,7,1,0,capacity})
        {
            SCOPED_TRACE(count);
            const auto expected = replay(oracle,count);
            upload(visits, std::vector<int>(visits.count));
            compareBytes(replay(candidate,count),expected,"portable counted pre-sum and reduced post");
            const auto observed = observedGrids(visits, GridPhase::Prefill, count);
            const auto partialRows = download(wo);
            if (count) EXPECT_NE(partialRows.front(),guard);
            EXPECT_TRUE(std::all_of(partialRows.begin()+count*width,partialRows.end(),[&](float x){ return x==guard; }));
            upload(submitted,std::vector<unsigned>(submitted.count));
            ASSERT_TRUE(witness.launch());
            const auto actual = download(submitted);
            // Q-B (plus index Q-B on CSA) dominates the M8 waves. Post
            // peak is either the two packed M16xN64 shared projections or
            // the one-CTA-per-row scatter. One SM is reserved by the fixture.
            const unsigned resident = hardware.multiProcessorCount - 1u;
            const unsigned panels = (count + 7u) / 8u;
            const unsigned beforeWork = panels * (heads + (csa ? ixHeads : 0)) * dim / 8u;
            const unsigned afterWork = std::max(unsigned(count),8u*((count+15u)/16u));
            EXPECT_EQ(observed.preBlocks, actual[0]);
            EXPECT_EQ(observed.postBlocks, actual[6]);
            EXPECT_EQ(actual[0],std::min(resident,beforeWork));
            EXPECT_EQ(actual[6],std::min(resident,afterWork));
            EXPECT_EQ(actual[3],count ? 256u : 0u);
            EXPECT_EQ(actual[9],count ? 256u : 0u);
        }
    }
    continue;
}
