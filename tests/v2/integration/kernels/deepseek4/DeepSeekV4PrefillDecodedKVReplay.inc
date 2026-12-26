#include "DeepSeekV4SparseSingleTermOracle.h"

/** @file DeepSeekV4PrefillDecodedKVReplay.inc
 *  @brief Retained exact sparse replay across chunk seams, restores, and live launch extents. */
#include <string_view>

#if CUDART_VERSION >= 13000
TEST_F(DeepSeekV4CUDAKernels, CountedHopperTPDecodedKVReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    llaminar2::initializeCUDAHardwareMetadata();
    constexpr auto phase = backend::NativeAttentionPhase::CountedTensorParallelPrefill;
    if (!backend::prefillDecodedKVSelected(device, phase, 4)) GTEST_SKIP() << "requires the native sm_90 counted TP lane";
    const bool roundedQP = backend::prefillDecodedKVArithmetic() == DecodedSparseQP::RoundedBF16;
    EXPECT_FALSE(backend::prefillDecodedKVSelected(device, backend::NativeAttentionPhase::CountedPrefillProjectionOwnsRaw, 4));
    EXPECT_FALSE(backend::prefillDecodedKVSelected(device, backend::NativeAttentionPhase::FixedDecodeProjectionOwnsRaw, 4));
    EXPECT_FALSE(backend::prefillDecodedKVSelected(device, phase, 0));
    EXPECT_TRUE(backend::prefillDecodedKVSelected(device, phase, 0, true));

    constexpr int cap = 35, window = 23, poolRows = 4096, topK = 8, scoreRows = 8, idxHeads = 8, idxWidth = 128;
    constexpr int guard = 4, byteGuard = 20, bankGuard = kDecodedKVAlignment / sizeof(std::uint16_t);
    constexpr int idPoison = 0x17171717;
    constexpr std::uint16_t bankPoison = 0x7fc5;
    constexpr auto floatPoison = std::bit_cast<float>(0x7fc11717u);
    const auto sm = static_cast<unsigned>(llaminar2::cudaHardwareMetadata().at(ordinal).sm_count);
    ASSERT_GT(sm, 1u);
    // Use real cold co-residency admission to force multiple logical owners
    // per CTA, not a test kernel or altered graph launch geometry.
    const auto reservedSMs = sm - std::min(sm - 1u, 8u);
    const auto reserve = llaminar2::NativeCoResidencyReservation::reserveProcessors(reservedSMs);
    // 82 channels force a separate CTA padding lifetime: the operand image
    // is 88 words/row, while the second active warp reads a complete slice
    // through column 127. The unused columns must be zero on every dirty replay.
    const std::array cases{std::pair{4,PackedKVEntryFormat{512,64}},
        std::pair{128,PackedKVEntryFormat{126,62}}, std::pair{128,PackedKVEntryFormat{82,18}}};
    for (const auto &[ratio,format] : cases)
    {
        SCOPED_TRACE(ratio);
        SCOPED_TRACE(format.headDim);
        const int heads = ratio == 4 ? 33 : 17;
        const int dim = format.headDim;
        const auto pack = [&](int n, unsigned seed) {
            const auto v = randomVector(std::size_t(n) * dim, seed, 0.125f);
            std::vector<std::uint8_t> bytes(std::size_t(n) * format.entryBytes() + 2 * byteGuard, 0xD5u);
            for (int r = 0; r < n; ++r)
                qat::packKVEntry(format, v.data() + std::size_t(r) * dim, bytes.data() + byteGuard + std::size_t(r)*format.entryBytes());
            // Deliberately include literal signed endpoints, zero and non-BF16
            // products from a synthetic scale outside the packer's range.
            const std::uint8_t codes[]{0x7f,0xff,0x01,0x81,0x00,0x80};
            std::copy(std::begin(codes), std::end(codes), bytes.begin() + byteGuard);
            bytes[byteGuard + format.scaleOffset()] = 1u;
            return bytes;
        };
        const auto ringSeed = pack(window, 2221), poolSeed = pack(poolRows, 2222);
        auto restoredPool = poolSeed;
        restoredPool[byteGuard + 9] ^= 0x80;
        auto kv = randomVector(std::size_t(cap) * dim, 2223, 0.25f);
        for (int r = 0; r < cap; ++r)
            qat::apply(ActivationQuant::FP8NopeBF16Rope, kv.data() + std::size_t(r)*dim, dim, format.ropeDim);
        const PrefillDecodedKVLayout layout(dim, poolRows, window, cap);
        DeviceBuffer<float> q(std::size_t(cap)*heads*dim), chunk(kv.size()), sinks(heads),
            recorded(q.count+2*guard), control(recorded.count);
        DeviceBuffer<std::uint16_t> bank(layout.bytes()/sizeof(std::uint16_t)+2*bankGuard);
        DeviceBuffer<std::uint8_t> ring(ringSeed.size()), pool(poolSeed.size());
        DeviceBuffer<std::int32_t> live(3), positions(cap), tokens(cap), selected(cap*topK+2), controlSelected(selected.count);
        DeviceBuffer<float> iq(cap*idxHeads*idxWidth), weights(cap*idxHeads), scores(scoreRows*poolRows+2), controlScores(scores.count);
        const PackedIndexerKeyFormat keyFormat{idxWidth};
        DeviceBuffer<std::uint8_t> idx(std::size_t(poolRows)*keyFormat.entryBytes());
        DeviceBuffer<unsigned> submitted(6);
        const auto hostQ = randomVector(q.count,2224,0.3f);
        const auto hostSinks = randomVector(sinks.count,2225,0.15f);
        upload(q,hostQ); upload(chunk,kv); upload(sinks,hostSinks);
        upload(ring,ringSeed);
        if (ratio == 4)
        {
            std::vector<float> zero(idxWidth);
            std::vector<std::uint8_t> encoded(idx.count);
            for (int r = 0; r < poolRows; ++r)
                qat::packIndexerKey(keyFormat,zero.data(),encoded.data()+std::size_t(r)*keyFormat.entryBytes());
            upload(idx,encoded); upload(iq,std::vector<float>(iq.count)); upload(weights,std::vector<float>(weights.count,1.f));
        }
        const auto rows = llaminar2::DeviceRowRange::deviceCounted(cap,live.data+1);
        const RowExtent e{cap,live.data+1};
        backend::NativeAttentionBinding binding{rows,
            {.extent=e,.heads=heads,.format=format,.window=window,.ratio=ratio,.topK=topK,
             .access=ratio==4?CompressedAccess::Selected:CompressedAccess::All,.scale=1.f/std::sqrt(float(dim)),
             .rope={.ropeDim=format.ropeDim},.positions=positions.data,.query=q.data,.chunkKV=chunk.data,
             .rawRing=ring.data+byteGuard,.pool=pool.data+byteGuard,.selected=ratio==4?selected.data+1:nullptr,
             .sinks=sinks.data,.output=recorded.data+guard,.tokens=tokens.data,.imageIds={1000,5}},
            {e,format,window,positions.data,chunk.data,ring.data+byteGuard},std::nullopt,phase,
            backend::NativeDecodedKVBinding{bank.data+bankGuard,layout}};
        if (ratio == 4)
            binding.indexer = IndexerTopKArgs{e,idxHeads,keyFormat,ratio,topK,poolRows,scoreRows,positions.data,
                iq.data,weights.data,0.125f,idx.data,scores.data+1,selected.data+1};
        auto original = binding;
        original.phase = backend::NativeAttentionPhase::CountedPrefillProjectionOwnsRaw;
        original.decoded.reset();
        original.attention.output=control.data+guard;
        if (ratio == 4)
        {
            original.attention.selected = original.indexer->selected = controlSelected.data+1;
            original.indexer->scores = controlScores.data+1;
        }
        auto foreign=binding;
        foreign.decoded.reset();
        EXPECT_THROW(static_cast<void>(backend::NativeAttentionProgram::prepare(device,foreign,71,reserve)),std::invalid_argument);
        foreign=binding;
        ++foreign.decoded->operandImage;
        EXPECT_THROW(static_cast<void>(backend::NativeAttentionProgram::prepare(device,foreign,71,reserve)),std::invalid_argument);
        const auto stock=backend::NativeAttentionProgram::prepare(device,original,71,reserve);
        const auto exact=backend::NativeAttentionProgram::prepare(device,binding,71,reserve);
        llaminar2::CUDAGraphCapture oldGraph(stream_,ordinal), newGraph(stream_,ordinal), sizingProbe(stream_,ordinal);
        for (auto *g : {&oldGraph,&newGraph,&sizingProbe})
        {
            ASSERT_TRUE(g->beginCapture());
            (g == &oldGraph ? stock : exact).record(stream_,71);
            ASSERT_TRUE(g->endCapture());
        }
        // Observe the actual device-submitted width without adding any debug
        // pointer to the production kernel or changing its original selector.
        cudaGraphNode_t candidate{};
        const auto find = [&](auto &&self, cudaGraph_t graph) -> void {
            std::size_t count=0;
            CUDA_OK(cudaGraphGetNodes(graph,nullptr,&count));
            std::vector<cudaGraphNode_t> nodes(count);
            CUDA_OK(cudaGraphGetNodes(graph,nodes.data(),&count));
            for (auto node : nodes)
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
                    if (std::string_view(name).find("CountedPredecodedSparseArgs") != std::string_view::npos)
                    {
                        ASSERT_EQ(candidate,nullptr);
                        candidate=node;
                    }
                }
            }
        };
        find(find,sizingProbe.graph());
        ASSERT_NE(candidate,nullptr);
        cudaKernelNodeParams params{};
        CUDA_OK(cudaGraphKernelNodeGetParams(candidate,&params));
        ASSERT_EQ(params.blockDim.x,256u);
        // Three K16 slots; each row rounds to whole 64-channel slices
        // plus one 16-byte skew. Arena rowBytes still pads to only eight.
        const unsigned tileWords = ((static_cast<unsigned>(dim) + 63u) / 64u) * 64u;
        ASSERT_EQ(params.sharedMemBytes,3u * 16u * (2u * tileWords + 16u));
        cudaKernelNodeAttrValue cooperative{};
        CUDA_OK(cudaGraphKernelNodeGetAttribute(candidate,cudaKernelNodeAttributeCooperative,&cooperative));
        ASSERT_EQ(cooperative.cooperative,1);
        int occupancy=0;
        CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,params.func,256,params.sharedMemBytes));
        ASSERT_GE(occupancy,2);
        const auto maxResident=(sm-reservedSMs)*static_cast<unsigned>(occupancy);
        ASSERT_GT(unsigned(cap)*((heads+15)/16),maxResident) << "the large frame must reuse CTA scratch";
        void *arguments[]{&submitted.data};
        params.func=backend::test_detail::submittedGridProbeEntry();
        params.sharedMemBytes=0;
        params.kernelParams=arguments;
        CUDA_OK(cudaGraphKernelNodeSetParams(candidate,&params));
        for (auto *g : {&oldGraph,&newGraph,&sizingProbe})
        {
            ASSERT_TRUE(g->instantiate());
            ASSERT_EQ(g->loweredLiveLaunchSiteCount(),ratio==4?2u:1u);
        }
        struct Frame { int start, rows; bool poisonBank, image, restore; };
        const Frame frames[]{{126,cap,true,true,false},{161,17,false,false,false},{0,0,false,false,false},
            {0,1,true,false,false},{16379,1,true,false,false},{161,7,true,false,true},{126,cap,true,true,false}};
        std::vector<std::uint16_t> previous(bank.count,bankPoison);
        std::vector<float> firstOut;
        bool changedArithmeticBytes = false;
        for (const auto [start,n,poisonBank,image,restore] : frames)
        {
            SCOPED_TRACE(start);
            SCOPED_TRACE(n);
            const auto &hPool=restore?restoredPool:poolSeed;
            upload(pool,hPool);
            const auto work=prefillDecodedKVWork(start,n,ratio,window);
            auto pos=std::vector<std::int32_t>(cap,-1), tok=std::vector<std::int32_t>(cap,7);
            for (int r=0; r<n; ++r) pos[r]=start+r;
            if (image)
            {
                std::fill(tok.begin()+1,tok.begin()+29,1002);
                tok[1]=1000; tok[28]=1004; // Complete image beyond a raw-window width.
            }
            upload(positions,pos); upload(live,{idPoison,n,idPoison}); upload(tokens,tok);
            upload(recorded,std::vector<float>(recorded.count,floatPoison));
            upload(control,std::vector<float>(control.count,floatPoison));
            if (poisonBank)
            {
                std::fill(previous.begin(),previous.end(),bankPoison);
                upload(bank,previous);
            }
            for (auto *buffer : {&selected,&controlSelected}) upload(*buffer,std::vector<std::int32_t>(buffer->count,idPoison));
            for (auto *buffer : {&scores,&controlScores}) upload(*buffer,std::vector<float>(buffer->count,floatPoison));
            ASSERT_TRUE(oldGraph.launch()); ASSERT_TRUE(newGraph.launch());
            const auto reference=download(control), result=download(recorded);
            const int different = std::memcmp(reference.data(),result.data(),result.size()*sizeof(float));
            if (!roundedQP || !n)
                ASSERT_EQ(different,0);
            else
            {
                changedArithmeticBytes |= different != 0;
                // Keep the unchanged leaf as scorer/ID control. Independently
                // evaluate the RN Q/P numerical contract for every live output.
                auto host=binding.attention;
                const auto ids=ratio==4 ? download(controlSelected) : std::vector<std::int32_t>{};
                host.extent={n,nullptr}; host.positions=pos.data(); host.tokens=tok.data();
                host.query=hostQ.data(); host.sinks=hostSinks.data(); host.chunkKV=kv.data();
                host.rawRing=ringSeed.data()+byteGuard; host.pool=hPool.data()+byteGuard;
                host.selected=ratio==4 ? ids.data()+1 : nullptr;
                for (int row=0; row<n; ++row)
                {
                    const auto keys=sparse_replay::readKeys(host,row);
                    for (int h=0; h<heads; ++h)
                    {
                        const auto want=sparse_replay::evaluate(host,row,h,keys);
                        for (int d=0; d<dim; ++d)
                            ASSERT_TRUE(sparse_replay::agrees(result[guard+(std::size_t(row)*heads+h)*dim+d],want,d))
                                << "row " << row << " head " << h << " channel " << d;
                    }
                }
            }
            for (int j=0; j<guard; ++j) EXPECT_EQ(std::bit_cast<std::uint32_t>(result[j]),0x7fc11717u);
            for (std::size_t j=guard+std::size_t(n)*heads*dim; j<result.size(); ++j)
                ASSERT_EQ(std::bit_cast<std::uint32_t>(result[j]),0x7fc11717u);
            if (ratio == 4)
            {
                const auto ids=download(selected), want=download(controlSelected);
                ASSERT_EQ(ids,want);
                if (n && start>=126) ASSERT_EQ(ids[1],0) << "the later chunk consumes a compressed ID already present before the seam";
                const auto gotScores=download(scores), wantScores=download(controlScores);
                ASSERT_EQ(std::memcmp(gotScores.data(),wantScores.data(),gotScores.size()*sizeof(float)),0);
            }
            if (start==126)
            {
                if (firstOut.empty()) firstOut=result;
                else ASSERT_EQ(std::memcmp(firstOut.data(),result.data(),result.size()*sizeof(float)),0);
            }
            // All live bytes must be rewritten and the entire not-live suffix
            // untouched, even when it contains a previous larger decoded image.
            for (unsigned k=0; k<work.total(); ++k)
            for (unsigned d=0; d<layout.rowWords(); ++d)
            {
                std::uint16_t word=0;
                if (d<static_cast<unsigned>(dim))
                {
                    if (k<work.compressed)
                        word=static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(qat::decodeKVChannel(format,
                            hPool.data()+byteGuard+std::size_t(k)*format.entryBytes(),static_cast<int>(d))) >> 16);
                    else if (k<work.compressed+work.carry)
                    {
                        const unsigned p=static_cast<unsigned>(start)-work.carry+k-work.compressed;
                        word=static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(qat::decodeKVChannel(format,
                            ringSeed.data()+byteGuard+std::size_t(p%window)*format.entryBytes(),static_cast<int>(d))) >> 16);
                    }
                    else word=static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(kv[std::size_t(k-work.compressed-work.carry)*dim+d])>>16);
                }
                previous[bankGuard+std::size_t(k)*layout.rowWords()+d]=word;
            }
            ASSERT_EQ(download(bank),previous);
            EXPECT_EQ(download(ring),ringSeed);
            EXPECT_EQ(download(pool),hPool);
            upload(submitted,std::vector<unsigned>(6));
            ASSERT_TRUE(sizingProbe.launch());
            const auto actualGrid=download(submitted);
            const unsigned total=work.total(), groups=(heads+15)/16;
            const unsigned wanted=std::min(maxResident,std::max((total+7)/8,unsigned(n)*groups));
            EXPECT_EQ(actualGrid[0],wanted);
            EXPECT_EQ(actualGrid[3],n?256u:0u);
        }
        EXPECT_EQ(download(chunk),kv);
        EXPECT_EQ(changedArithmeticBytes,roundedQP);
    }
}

/** @test Binary32 half-way Q rounds to one; with one unit V and a unit sink,
 * FP32 max/sum and PV give the exact binary32 value 0.5. The three-term
 * control consumes the retained tie bit, so the same output cannot pass. */
TEST_F(DeepSeekV4CUDAKernels, CountedSparseSingleTermReplay)
{
    using namespace llaminar2::deepseek4;
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    llaminar2::initializeCUDAHardwareMetadata();
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    constexpr auto phase = backend::NativeAttentionPhase::CountedTensorParallelPrefill;
    if (!backend::prefillDecodedKVSelected(device, phase, 128) ||
        backend::prefillDecodedKVArithmetic() != DecodedSparseQP::RoundedBF16)
        GTEST_SKIP() << "requires the counted Hopper TP rounded Q/P member";
    constexpr int cap = 16, dim = 128, window = 23, poolRows = 64, heads = 2;
    const PackedKVEntryFormat format{dim,64};
    const PrefillDecodedKVLayout layout(dim,poolRows,window,cap);
    DeviceBuffer<float> q(cap*heads*dim), kv(cap*dim), sink(heads), result(q.count), exact(q.count);
    DeviceBuffer<std::int32_t> live(1), pos(cap);
    DeviceBuffer<std::uint8_t> ring(window*format.entryBytes()), pool(poolRows*format.entryBytes());
    DeviceBuffer<std::uint16_t> bank(layout.bytes()/sizeof(std::uint16_t));
    std::vector<float> query(q.count);
    for (int h = 0; h < heads; ++h) query[h*dim] = 1.f + 0x1p-8f;
    upload(q,query);
    upload(kv,std::vector<float>(kv.count,1.f));
    upload(sink,std::vector<float>(heads,1.f));
    upload(ring,std::vector<std::uint8_t>(ring.count));
    upload(pool,std::vector<std::uint8_t>(pool.count));
    std::vector<std::int32_t> positions(cap,-1);
    positions[0] = 0;
    upload(pos,positions); upload(live,{1});
    const auto rows = llaminar2::DeviceRowRange::deviceCounted(cap,live.data);
    const RowExtent e{cap,live.data};
    backend::NativeAttentionBinding rounded{rows,
        {.extent=e,.heads=heads,.format=format,.window=window,.ratio=128,.access=CompressedAccess::All,
         .scale=1.f,.rope={.ropeDim=format.ropeDim},.positions=pos.data,.query=q.data,.chunkKV=kv.data,.rawRing=ring.data,
         .pool=pool.data,.sinks=sink.data,.output=result.data},
        {e,format,window,pos.data,kv.data,ring.data},std::nullopt,phase,
        backend::NativeDecodedKVBinding{bank.data,layout}};
    auto control = rounded;
    control.phase = backend::NativeAttentionPhase::CountedPrefillProjectionOwnsRaw;
    control.decoded.reset();
    control.attention.output = exact.data;
    const auto s = backend::NativeAttentionProgram::prepare(device,rounded,31);
    const auto c = backend::NativeAttentionProgram::prepare(device,control,31);
    llaminar2::CUDAGraphCapture sGraph(stream_,ordinal), cGraph(stream_,ordinal);
    for (auto *g : {&sGraph,&cGraph})
    {
        ASSERT_TRUE(g->beginCapture());
        (g == &sGraph ? s : c).record(stream_,31);
        ASSERT_TRUE(g->endCapture());
        ASSERT_TRUE(g->instantiate());
    }
    constexpr auto poison = std::bit_cast<float>(std::uint32_t{0x7fc11717});
    for (int replay = 0; replay < 2; ++replay)
    {
        upload(result,std::vector<float>(result.count,poison));
        upload(exact,std::vector<float>(exact.count,poison));
        upload(bank,std::vector<std::uint16_t>(bank.count,0x7fc5u));
        ASSERT_TRUE(sGraph.launch()); ASSERT_TRUE(cGraph.launch());
        const auto actual = download(result), original = download(exact);
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            if (i < heads*dim)
            {
                ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[i]),std::bit_cast<std::uint32_t>(0.5f));
                ASSERT_GT(original[i],0.5f);
            }
            else ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[i]),std::bit_cast<std::uint32_t>(poison));
        }
    }
}
#endif
