/** @file DeepSeekV4PartitionedIndexerReplay.inc
 * @brief Retained SM90 true-depth score, shortlist and submitted-work regression.
 */
#include <numeric>

void DeepSeekV4CUDAKernels::replayPartitionedIndexer(int context, int capacity, int deepRows,
    int idxWidth, int idxHeads, IndexerReplayGeometry geometry)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    llaminar2::initializeCUDAHardwareMetadata();
    const auto &hardware = llaminar2::cudaHardwareMetadata().at(ordinal);
    if (hardware.sm_major != 9 || hardware.sm_minor != 0 || !backend::prefillDecodedKVCompiled())
        GTEST_SKIP() << "Requires the counted Hopper prefill roster";
    constexpr int width = 128, window = 11, ratio = 4, top = 512;
    constexpr unsigned threads = 512;
    constexpr int idGuard = -53;
    constexpr float scoreGuard = -797.f;
    const int poolRows = context / ratio;
    const int slabRows = std::min(capacity, static_cast<int>((64 * 1024 * 1024 / sizeof(float)) / poolRows));
    const PackedIndexerKeyFormat keyFormat{idxWidth};
    const PackedKVEntryFormat kvFormat{width, 64};
    const auto querySize = std::size_t(capacity) * idxHeads * idxWidth;
    const auto slabSize = std::size_t(slabRows) * poolRows;
    const auto outputSize = std::size_t(capacity) * width;
    DeviceBuffer<float> idxQuery(querySize), idxWeights(capacity * idxHeads), scores(slabSize),
        query(outputSize), chunkKV(outputSize), sparse(outputSize), sinks(1);
    DeviceBuffer<std::int32_t> count(3), positions(capacity), ids(std::size_t(capacity) * top);
    DeviceBuffer<std::uint8_t> indexPool(std::size_t(poolRows) * keyFormat.entryBytes()),
        kvPool(std::size_t(poolRows) * kvFormat.entryBytes()), ring(window * kvFormat.entryBytes());
    const PrefillDecodedKVLayout decodedLayout(width, poolRows, window, capacity);
    DeviceBuffer<std::uint16_t> decoded(decodedLayout.bytes() / sizeof(std::uint16_t));
    const auto rows = llaminar2::DeviceRowRange::deviceCounted(capacity, count.data + 1);
    const RowExtent live{rows.physicalRows(), rows.countOwner()};
    const auto rope = RopePolicy::make(64, 10000.f, 0, 1.f, 32.f, 1.f);

    // Nonnegative exact dyadic products: two independently varied E2M1
    // nibbles per key, two lanes per query, and all 64 heads. Scores vary
    // by row and key, with real ties resolved by increasing key ID.
    std::vector<float> q(querySize, 0.f);
    for (int r = 0; r < deepRows; ++r)
        for (int h = 0; h < idxHeads; ++h)
        {
            const auto base = (std::size_t(r) * idxHeads + h) * idxWidth;
            for (int blk = 0; blk < keyFormat.scaleCount(); ++blk)
            {
                q[base + 32u * blk] = static_cast<float>(1 + (r & 1));
                q[base + 32u * blk + 1u] = static_cast<float>(1 + ((r >> 1) & 1));
            }
        }
    upload(idxQuery, q);
    upload(idxWeights, std::vector<float>(idxWeights.count, 1.f));
    std::vector<std::uint8_t> keys(indexPool.count, 0);
    std::array<std::vector<float>,4> exact;
    for (auto &v : exact) v.resize(poolRows);
    constexpr std::array<float,8> e2m1{0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (int k = 0; k < poolRows; ++k)
    {
        const auto base = std::size_t(k) * keyFormat.entryBytes();
        const auto a = (k ^ (k >> 7)) & 7, b = ((k >> 3) ^ (k >> 13)) & 7;
        for (int blk = 0; blk < keyFormat.scaleCount(); ++blk)
        {
            const int aCode = (a + blk) & 7, bCode = (b ^ blk) & 7;
            const int exponent = blk & 1;
            keys[base + 16u * blk] = static_cast<std::uint8_t>(aCode | (bCode << 4));
            keys[base + keyFormat.scaleOffset() + blk] = static_cast<std::uint8_t>(127 + exponent);
            for (int r = 0; r < 4; ++r)
                exact[r][k] += (.125f * idxHeads) * static_cast<float>(1 << exponent) *
                    ((1 + (r & 1)) * e2m1[aCode] + (1 + (r >> 1)) * e2m1[bCode]);
        }
    }
    upload(indexPool, keys);
    const std::vector<float> zero(width, 0.f);
    const auto zeroKV = [&](auto &buffer) {
        std::vector<std::uint8_t> packed(buffer.count);
        for (std::size_t at = 0; at < packed.size(); at += kvFormat.entryBytes())
            qat::packKVEntry(kvFormat, zero.data(), packed.data() + at);
        upload(buffer, packed);
    };
    zeroKV(kvPool);
    zeroKV(ring);
    upload(query, std::vector<float>(outputSize, 0.f));
    upload(chunkKV, std::vector<float>(outputSize, 0.f));
    upload(sinks, std::vector<float>{0.f});
    const backend::NativeAttentionBinding binding{rows,
        {live, 1, kvFormat, window, ratio, top, CompressedAccess::Selected, .125f, rope, positions.data,
            query.data, chunkKV.data, ring.data, kvPool.data, ids.data, sinks.data, sparse.data, nullptr, 1},
        {live, kvFormat, window, positions.data, chunkKV.data, ring.data},
        IndexerTopKArgs{live, idxHeads, keyFormat, ratio, top, poolRows, slabRows, positions.data,
            idxQuery.data, idxWeights.data, .125f, indexPool.data, scores.data, ids.data},
        backend::NativeAttentionPhase::CountedTensorParallelPrefill,
        backend::NativeDecodedKVBinding{decoded.data, decodedLayout}};
    constexpr std::uint64_t generation = 9;
    const auto program = backend::NativeAttentionProgram::prepare(device, binding, generation);
    llaminar2::CUDAGraphCapture graph(stream_, ordinal), probe(stream_, ordinal);
    for (auto *capture : {&graph, &probe})
    {
        ASSERT_TRUE(capture->beginCapture());
        program.record(stream_, generation);
        ASSERT_TRUE(capture->endCapture());
    }
    DeviceBuffer<unsigned> submitted(6);
    unsigned replacements = 0;
    const auto patch = [&](auto &&self, cudaGraph_t owner) -> void {
        std::size_t count = 0;
        CUDA_OK(cudaGraphGetNodes(owner, nullptr, &count));
        std::vector<cudaGraphNode_t> nodes(count);
        CUDA_OK(cudaGraphGetNodes(owner, nodes.data(), &count));
        for (auto node : nodes)
        {
            cudaGraphNodeType type{};
            CUDA_OK(cudaGraphNodeGetType(node, &type));
            if (type == cudaGraphNodeTypeGraph)
            {
                cudaGraph_t child{};
                CUDA_OK(cudaGraphChildGraphNodeGetGraph(node, &child));
                self(self, child);
            }
            if (type != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeParams params{};
            CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
            const char *entry = nullptr;
            CUDA_OK(cudaFuncGetName(&entry, params.func));
            if (std::string_view(entry).find("competitiveShortlistKernel") == std::string_view::npos) continue;
            ++replacements;
            void *args[]{&submitted.data};
            params.func = backend::test_detail::submittedGridProbeEntry();
            params.sharedMemBytes = 0;
            params.kernelParams = args;
            CUDA_OK(cudaGraphKernelNodeSetParams(node, &params));
        }
    };
    ASSERT_NO_FATAL_FAILURE(patch(patch, probe.graph()));
    ASSERT_EQ(replacements, 1u);
    ASSERT_TRUE(graph.instantiate());
    ASSERT_TRUE(probe.instantiate());
    ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), 2u);
    ASSERT_EQ(probe.loweredLiveLaunchSiteCount(), 2u);
    std::vector<float> expectedSlab(slabSize, scoreGuard);
    upload(scores, expectedSlab);
    struct Frame { int start, rows; unsigned grid; };
    const unsigned resident = hardware.sm_count;
    const std::array frames{
        Frame{context-deepRows, deepRows, resident}, Frame{context-7, 7, resident},
        Frame{2051, 11, 11}, Frame{2000, 11, 11}, Frame{0, 0, 0},
        Frame{context-deepRows, deepRows, resident}};
    for (const auto [start, active, grid] : frames)
    {
        SCOPED_TRACE(start);
        SCOPED_TRACE(active);
        std::vector<std::int32_t> pos(capacity, -1), expectedIds(ids.count, idGuard);
        for (int r = 0; r < active; ++r) pos[r] = start + r;
        upload(positions, pos);
        upload(count, std::vector<std::int32_t>{idGuard, active, idGuard});
        upload(ids, expectedIds);
        ASSERT_TRUE(graph.launch());
        CUDA_OK(cudaStreamSynchronize(stream_));
        if (active)
        {
            const int pitch = (start + active) / ratio;
            const int pass = std::min(active, static_cast<int>(slabSize / pitch));
            for (int r = 0; r < active; ++r)
            {
                const int visible = (start + r + 1) / ratio;
                const auto &word = exact[r % 4];
                const auto out = expectedIds.begin() + std::size_t(r) * top;
                std::vector<std::int32_t> take(visible);
                std::iota(take.begin(), take.end(), 0);
                const int keep = std::min(top, visible);
                if (visible > top)
                {
                    std::partial_sort(take.begin(), take.begin()+keep, take.end(), [&](int a, int b) {
                        return word[a] > word[b] || (word[a] == word[b] && a < b);
                    });
                    std::sort(take.begin(), take.begin()+keep);
                    std::copy_n(word.begin(), visible, expectedSlab.begin() + std::size_t(r % pass) * pitch);
                }
                std::copy_n(take.begin(), keep, out);
                std::fill(out+keep, out+top, -1);
            }
        }
        const auto actualSlab = download(scores);
        ASSERT_EQ(std::memcmp(actualSlab.data(), expectedSlab.data(), slabSize * sizeof(float)), 0);
        const auto actualIds = download(ids);
        ASSERT_EQ(std::memcmp(actualIds.data(), expectedIds.data(), ids.count * sizeof(std::int32_t)), 0);
        upload(submitted, std::vector<unsigned>(6, 0));
        ASSERT_TRUE(probe.launch());
        CUDA_OK(cudaStreamSynchronize(stream_));
        const auto observed = download(submitted);
        if (geometry == IndexerReplayGeometry::DeepGrid)
        {
            EXPECT_EQ(observed[0], std::min(grid, resident));
            EXPECT_EQ(observed[3], active ? threads : 0u);
        }
        else if (active)
        {
            EXPECT_GT(observed[0], 0u);
            EXPECT_GT(observed[3], 0u);
            EXPECT_LE(observed[3], threads);
        }
        else EXPECT_EQ(observed, std::vector<unsigned>(6, 0u));
    }
}

TEST_F(DeepSeekV4CUDAKernels, PartitionedIndexer256KReplay)
{
    replayPartitionedIndexer(262144,4096,263,128,64,IndexerReplayGeometry::DeepGrid);
}

TEST_F(DeepSeekV4CUDAKernels, PartitionedIndexer1MReplay)
{
    replayPartitionedIndexer(1048576,3072,137,128,64,IndexerReplayGeometry::DeepGrid);
}

TEST_F(DeepSeekV4CUDAKernels, PartitionedIndexerShapeReplay)
{
    // Odd heads and both sides of the common four-block K32 specialization.
    for (int indexWidth : {32, 64, 128, 256, 512})
    {
        SCOPED_TRACE(indexWidth);
        ASSERT_NO_FATAL_FAILURE(replayPartitionedIndexer(2080,17,11,indexWidth,33,IndexerReplayGeometry::Shape));
    }
}
