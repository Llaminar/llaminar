// Included in Test__DeepSeekV4CUDAKernels.cpp: compare both retained banks
// against the untouched scalar contract, including original GPU NaN bits.
namespace llaminar2::test
{
    cudaError_t recordDeepSeekV4TerminalFold(bool vector, const unsigned *live, unsigned width, unsigned topK,
        const int *inverse, const float *compact, const float *shared, float *routed, float *combined,
        cudaStream_t stream);
    cudaError_t recordDeepSeekV4GroupedTerminalFold(const unsigned *live, const int *inverse,
        const std::uint16_t *compact, const float *shared, float *routed, float *combined, bool packedOutput, cudaStream_t stream);
}

TEST_F(DeepSeekV4CUDAKernels, PackedPrefillTerminalRouteFoldReplay)
{
    constexpr unsigned capacity = 11, slots = 6;
    struct GraphOwner {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        ~GraphOwner() { if (executable) cudaGraphExecDestroy(executable); if (graph) cudaGraphDestroy(graph); }
    };
    const std::array edge{0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x7f800000u, 0xff800000u, 0x7fc39721u, 0xffa12345u, 0x4b800000u, 0xcb800000u, 0x3f800000u};
    for (const unsigned width : {1u, 16u, 19u, 127u, 128u, 129u, 257u})
    for (const bool withShared : {false,true})
    {
        SCOPED_TRACE(::testing::Message() << "width=" << width << " shared=" << withShared);
        const auto cells = static_cast<std::size_t>(capacity) * width;
        DeviceBuffer<unsigned> live(1);
        DeviceBuffer<int> inverse(capacity * slots);
        DeviceBuffer<float> compact(cells * slots), shared(cells);
        DeviceBuffer<float> oldRouted(cells), oldCombined(cells), newRouted(cells), newCombined(cells);
        ASSERT_TRUE(live.data && inverse.data && compact.data && shared.data && oldRouted.data && oldCombined.data &&
            newRouted.data && newCombined.data);
        for (auto *p : {oldRouted.data, oldCombined.data, newRouted.data, newCombined.data})
            CUDA_OK(cudaMemsetAsync(p, 0xa5, cells * sizeof(float), stream_));
        GraphOwner graph;
        CUDA_OK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        const auto *const sharedData = withShared ? shared.data : nullptr;
        CUDA_OK(llaminar2::test::recordDeepSeekV4TerminalFold(false,live.data,width,slots,inverse.data,compact.data,
            sharedData,oldRouted.data,oldCombined.data,stream_));
        CUDA_OK(llaminar2::test::recordDeepSeekV4TerminalFold(true,live.data,width,slots,inverse.data,compact.data,
            sharedData,newRouted.data,newCombined.data,stream_));
        CUDA_OK(cudaStreamEndCapture(stream_, &graph.graph));
        CUDA_OK(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
        const float poison = std::bit_cast<float>(0xa5a5a5a5u);
        std::vector<float> priorRouted(cells,poison), priorCombined(cells,poison), down(cells*slots), sh(cells);
        std::vector<int> map(capacity * slots);
        unsigned epoch = 0;
        for (const unsigned rows : {11u, 3u, 0u, 9u, 1u, 11u})
        {
            SCOPED_TRACE(::testing::Message() << "live=" << rows << " epoch=" << epoch);
            for (unsigned r = 0; r < capacity; ++r)
                for (unsigned s = 0; s < slots; ++s)
                    map[r * slots + s] = !r || (r != 1 && (r+s+epoch)%4 == 0) ? -1 :
                        static_cast<int>(r*slots+(s+epoch)%slots);
            for (std::size_t i = 0; i < down.size(); ++i)
                down[i] = std::bit_cast<float>(edge[(i + 3u*epoch + (i/width)*2u) % edge.size()]);
            for (std::size_t i = 0; i < sh.size(); ++i)
                sh[i] = std::bit_cast<float>(edge[(i + epoch + 1u) % edge.size()]);
            sh[0] = -0.0f;
            if (width > 1) sh[1] = std::bit_cast<float>(std::uint32_t{1}); // All routes absent: exercise shared-only FTZ.
            if (rows > 1) {
                // The selected route order is 2^24, +1, -2^24, -0, +0, -0:
                // any reassociation that recovers +1 is a regression.
                constexpr std::array cancellation{16777216.0f,1.0f,-16777216.0f,-0.0f,0.0f,-0.0f};
                for (unsigned s = 0; s < slots; ++s) down[std::size_t(map[slots+s])*width] = cancellation[s];
            }
            upload(inverse,map); upload(compact,down); upload(shared,sh);
            CUDA_OK(cudaMemcpyAsync(live.data,&rows,sizeof(rows),cudaMemcpyHostToDevice,stream_));
            CUDA_OK(cudaGraphLaunch(graph.executable,stream_));
            const auto oR = download(oldRouted), oC = download(oldCombined);
            const auto vR = download(newRouted), vC = download(newCombined);
            ASSERT_EQ(std::memcmp(oR.data(),vR.data(),cells*sizeof(float)),0);
            ASSERT_EQ(std::memcmp(oC.data(),vC.data(),cells*sizeof(float)),0);
            const auto cut = static_cast<std::size_t>(rows)*width;
            ASSERT_EQ(std::memcmp(priorRouted.data()+cut,vR.data()+cut,(cells-cut)*sizeof(float)),0);
            ASSERT_EQ(std::memcmp(priorCombined.data()+cut,vC.data()+cut,(cells-cut)*sizeof(float)),0);
            if (rows) {
                EXPECT_EQ(std::bit_cast<std::uint32_t>(vR[0]),0u);
                EXPECT_EQ(std::bit_cast<std::uint32_t>(vC[0]),0u);
            }
            if (rows > 1) EXPECT_EQ(std::bit_cast<std::uint32_t>(vR[width]),0u);
            priorRouted=vR; priorCombined=vC;
            ++epoch;
        }
    }
}

TEST_F(DeepSeekV4CUDAKernels, GroupedBF16TerminalFoldAbsentSlotsReplay)
{
    constexpr unsigned capacity = 4, width = 4096, slots = 6;
    constexpr auto cells = capacity * width;
    DeviceBuffer<unsigned> live(1);
    DeviceBuffer<int> inverse(capacity * slots);
    DeviceBuffer<float> compact(cells * slots), shared(cells);
    DeviceBuffer<std::uint16_t> compactBF16(cells * slots);
    DeviceBuffer<float> packedCombined(cells), unusedRouted(cells);
    DeviceBuffer<float> expectedRouted(cells), expectedCombined(cells), actualRouted(cells), actualCombined(cells);
    for (auto *p : {expectedRouted.data, expectedCombined.data, actualRouted.data, actualCombined.data,
                    packedCombined.data, unusedRouted.data})
        CUDA_OK(cudaMemsetAsync(p, 0xa5, cells * sizeof(float), stream_));
    struct GraphOwner {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        ~GraphOwner() { if (executable) cudaGraphExecDestroy(executable); if (graph) cudaGraphDestroy(graph); }
    } graph;
    CUDA_OK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    CUDA_OK(llaminar2::test::recordDeepSeekV4TerminalFold(false,live.data,width,slots,inverse.data,compact.data,
        shared.data,expectedRouted.data,expectedCombined.data,stream_));
    CUDA_OK(llaminar2::test::recordDeepSeekV4GroupedTerminalFold(live.data,inverse.data,compactBF16.data,
        shared.data,actualRouted.data,actualCombined.data,false,stream_));
    CUDA_OK(llaminar2::test::recordDeepSeekV4GroupedTerminalFold(live.data,inverse.data,compactBF16.data,
        shared.data,unusedRouted.data,packedCombined.data,true,stream_));
    CUDA_OK(cudaStreamEndCapture(stream_, &graph.graph));
    CUDA_OK(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
    const std::vector<int> map{-1,-1,-1,-1,-1,-1, 6,7,8,9,10,11,
                               -1,13,-1,15,-1,17, 18,-1,20,-1,22,-1};
    upload(inverse,map);
    constexpr std::array words{16777216.0f,1.0f,-16777216.0f,-0.0f,0.0f,-0.0f};
    std::vector<float> down(cells * slots), sh(cells,-0.0f);
    for (unsigned i = 0; i < down.size(); ++i) down[i] = words[(i / width + i % width) % slots];
    sh[1] = std::bit_cast<float>(std::uint32_t{1});
    sh[2] = 1.00390625f; // ties on either side of an even BF16 word
    sh[3] = 1.01171875f;
    std::vector<std::uint16_t> encoded(down.size());
    for (unsigned i = 0; i < down.size(); ++i)
    {
        const auto bits = std::bit_cast<std::uint32_t>(down[i]);
        ASSERT_EQ(bits & 0xffffu, 0u);
        encoded[i] = static_cast<std::uint16_t>(bits >> 16);
    }
    upload(compactBF16,encoded);
    upload(compact,down);
    upload(shared,sh);
    const float poison = std::bit_cast<float>(0xa5a5a5a5u);
    std::vector<float> previousRouted(cells,poison), previousCombined(cells,poison);
    std::vector<std::uint16_t> expectedPacked(2 * cells, 0xa5a5u);
    for (const unsigned rows : {4u, 1u, 0u, 3u, 2u, 4u})
    {
        SCOPED_TRACE(rows);
        CUDA_OK(cudaMemcpyAsync(live.data,&rows,sizeof(rows),cudaMemcpyHostToDevice,stream_));
        CUDA_OK(cudaGraphLaunch(graph.executable,stream_));
        const auto refRouted = download(expectedRouted), refCombined = download(expectedCombined);
        auto routed = download(actualRouted), combined = download(actualCombined);
        ASSERT_EQ(std::memcmp(refRouted.data(),routed.data(),cells*sizeof(float)),0);
        ASSERT_EQ(std::memcmp(refCombined.data(),combined.data(),cells*sizeof(float)),0);
        const auto cut = rows * width;
        for (unsigned i = 0; i < cut; ++i)
        {
            const auto bits = std::bit_cast<std::uint32_t>(refCombined[i]);
            expectedPacked[i] = static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        }
        const auto packed = download(packedCombined), untouched = download(unusedRouted);
        ASSERT_EQ(std::memcmp(expectedPacked.data(), packed.data(), cells * sizeof(float)), 0);
        for (float v : untouched) ASSERT_EQ(std::bit_cast<std::uint32_t>(v), 0xa5a5a5a5u);
        ASSERT_EQ(std::memcmp(previousRouted.data()+cut,routed.data()+cut,(cells-cut)*sizeof(float)),0);
        ASSERT_EQ(std::memcmp(previousCombined.data()+cut,combined.data()+cut,(cells-cut)*sizeof(float)),0);
        if (rows) EXPECT_EQ(std::bit_cast<std::uint32_t>(routed[0]),0u);
        if (rows > 1) EXPECT_EQ(std::bit_cast<std::uint32_t>(routed[width]),0u);
        previousRouted = std::move(routed);
        previousCombined = std::move(combined);
    }
}
