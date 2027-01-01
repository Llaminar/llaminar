/**
 * @file DeepSeekV4NativeAttentionReplay.inc
 * @brief Replay original attention, shortlist and raw archives with exact live native work roles.
 *
 * Each frame starts with the same QAT and compact state bytes for the literal
 * standalone and device-counted programs. Includes zero work, all-fit CSA,
 * competitive CSA with several scratch passes, partial head tiles, and a
 * shrinking suffix after an overwriting long raw-ring publication. Fixed
 * decode additionally checks exact live partials and poison in every
 * unsubmitted partition, preserving the original partition arithmetic and
 * the score-dominant fixed-decode launch extent.
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4FixedDecodeGrid.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4NativeAttention.h"

namespace llaminar2::deepseek4::cuda::test_detail
{
void *submittedGridProbeEntry() noexcept;
}

/** @test W, HCA and CSA native attention chains preserve the original outputs and compact bank bytes. */
// A 4096-word suffix holds exactly 64 BF16 keys of width 128.
// Raising admitted context from 224 to 288 adds one 16-key tile.
static_assert(llaminar2::deepseek4::cuda::SparseSpreadGeometry{224, 8, 4, 72, 128, 2, 4096}.fits());
static_assert(!llaminar2::deepseek4::cuda::SparseSpreadGeometry{288, 8, 4, 72, 128, 2, 4096}.fits());

// The signature must distinguish score extents even if a different device
// admits the direct form for both. It must also distinguish the actual form.
static_assert([] {
    using llaminar2::deepseek4::cuda::SparseSpreadGeometry;
    constexpr SparseSpreadGeometry small{288, 8, 4, 72, 128, 2, 4096};
    constexpr SparseSpreadGeometry large{288, 8, 4, 72, 128, 3, 4096};
    return !small.fits() && large.fits() &&
        small.captureIdentity(42, 1) != large.captureIdentity(42, 1) &&
        large.captureIdentity(42, 1) != large.captureIdentity(42, 2);
}());

TEST_F(DeepSeekV4CUDAKernels, ResidentNativeAttentionRoleReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    // This isolated replay has no inference runner. Admit physical facts at
    // its startup boundary before the cooperative CSA resource check.
    llaminar2::initializeCUDAHardwareMetadata();
    // 33 indexer heads cross two complete IMMA cohorts and require an
    // opt-in shared-memory row group, with one live head in the final cohort.
    constexpr int heads = 17, width = 128, idxHeads = 33, idxWidth = 128, window = 8, capacity = 19;
    constexpr int scoreRows = 4, poolRows = 4096, topK = 64;
    constexpr int groups = 1 + (heads - 1) / kDeepSeekV4SparseAttentionHeadTile;
    constexpr int scoreDominantStart = 16379;
    const llaminar2::OrderedVisibleTileWork decodeScore{4, kDeepSeekV4IndexerScoreThreads,
        deepSeekV4IndexerScoreGridX(poolRows)};
    // The admitted row sees 4095 keys (16 score CTAs) while the sparse
    // partitions issue only six. Reusing the counted row bound here would
    // reduce the width to six without changing the result of grid striding.
    constexpr unsigned sparseBlocks = 6, stockBlocks = 16;
    EXPECT_EQ(backend::fixedSelectedDecodeBlocks(decodeScore, scoreDominantStart,
        (topK + 1) * 4 - 1, sparseBlocks, 132), stockBlocks);
    EXPECT_EQ(backend::fixedSelectedDecodeBlocks(decodeScore, scoreDominantStart,
        (topK + 1) * 4 - 1, sparseBlocks, 3), 3u);
    EXPECT_EQ(backend::fixedSelectedDecodeBlocks(decodeScore, 255,
        (topK + 1) * 4 - 1, sparseBlocks, 132), sparseBlocks);
    const PackedKVEntryFormat kvFormat{width, 64};
    const PackedIndexerKeyFormat idxFormat{idxWidth};
    const auto rope = RopePolicy::make(64, 10000.f, 0, 1.f, 32.f, 1.f);
    const auto seedPool = [&](int rows, unsigned seed) {
        std::vector<std::uint8_t> data(static_cast<std::size_t>(rows) * kvFormat.entryBytes() + 32, 0xD5u);
        auto x = randomVector(static_cast<std::size_t>(rows) * width, seed, 0.25f);
        for (int r = 0; r < rows; ++r)
            qat::packKVEntry(kvFormat, x.data() + r * width, data.data() + 16 + r * kvFormat.entryBytes());
        return data;
    };
    const auto ringSeed = seedPool(window, 901), poolSeed = seedPool(poolRows, 902);
    auto keys = randomVector(poolRows * idxWidth, 903, 0.5f);
    std::vector<std::uint8_t> idxSeed(poolRows * idxFormat.entryBytes());
    for (int r = 0; r < poolRows; ++r)
        qat::packIndexerKey(idxFormat, keys.data() + r * idxWidth, idxSeed.data() + r * idxFormat.entryBytes());
    auto indexQuery = randomVector(capacity * idxHeads * idxWidth, 904, 0.125f);
    for (int r = 0; r < capacity * idxHeads; ++r)
        qat::apply(ActivationQuant::HadamardFP4, indexQuery.data() + r * idxWidth, idxWidth, 64);
    // A real competitive row drives the exponent-1 publication. Each query
    // uses legal FP4 values at the E8M0 floor (0, ±0.5 * 2^-126), so
    // its exact score contains nonzero subnormals rather than masking FTZ.
    constexpr int subnormalRow = 3;
    for (int c = 0; c < idxHeads * idxWidth; ++c)
        indexQuery[subnormalRow * idxHeads * idxWidth + c] =
            c % 3 == 0 ? 0.0f : std::ldexp(c % 3 == 1 ? 1.0f : -1.0f, -127);
    auto kv = randomVector(capacity * width, 905, 0.25f);
    for (int r = 0; r < capacity; ++r)
        qat::apply(ActivationQuant::FP8NopeBF16Rope, kv.data() + r * width, width, 64);

    // The original attention epilogue stores float2 pairs. Keep the guard
    // inside the allocation without shifting the original vector alignment.
    constexpr int outGuard = 2;
    DeviceBuffer<float> dQ(capacity * heads * width), dKV(kv.size()), dSinks(heads),
        dOut(dQ.count + 2 * outGuard), dIdxQ(indexQuery.size()), dWeights(capacity * idxHeads), dScores(scoreRows * poolRows + 2),
        dReferenceScores(capacity * poolRows + 2),
        dPartial(deepSeekV4SparseAttentionPartialElements(heads, width) + 2);
    DeviceBuffer<std::uint8_t> dPool(poolSeed.size()), dRaw(ringSeed.size()), dIdx(idxSeed.size());
    DeviceBuffer<std::int32_t> dSelected(capacity * topK + 2), dPositions(capacity), dLive(3), dTokens(capacity);
    upload(dQ, randomVector(dQ.count, 906, 0.3f)); upload(dKV, kv);
    upload(dSinks, randomVector(dSinks.count, 907, 0.1f)); upload(dIdxQ, indexQuery);
    auto weights = randomVector(dWeights.count, 908, 0.2f);
    std::fill_n(weights.begin() + subnormalRow * idxHeads, idxHeads, 1.0f);
    upload(dWeights, weights);
    upload(dPool, poolSeed); upload(dIdx, idxSeed);
    constexpr float poison = -797.f;
    constexpr std::int32_t guard = 117527;
    for (const bool decode : {false, true})
    for (const int ratio : {0, 128, 4})
    for (const bool projectionOwnsRaw : {false, true})
    for (const bool shortArena : {false, true})
    {
        if (shortArena && (!decode || ratio != 4)) continue;
        SCOPED_TRACE(shortArena);
        SCOPED_TRACE(decode);
        SCOPED_TRACE(ratio);
        SCOPED_TRACE(projectionOwnsRaw);
        const auto count = decode ? llaminar2::DeviceRowRange::fullyActive(1)
            : llaminar2::DeviceRowRange::deviceCounted(capacity, dLive.data + 1);
        const RowExtent e{count.physicalRows(), count.countOwner()};
        const auto access = ratio == 4 ? CompressedAccess::Selected : ratio ? CompressedAccess::All : CompressedAccess::None;
        backend::NativeAttentionBinding binding{count,
            {e, heads, kvFormat, window, ratio, topK, access, 1.f / std::sqrt(static_cast<float>(width)), rope,
                dPositions.data, dQ.data, dKV.data, dRaw.data + 16, ratio ? dPool.data + 16 : nullptr,
                ratio == 4 ? dSelected.data + 1 : nullptr, dSinks.data, dOut.data + outGuard,
                decode ? dPartial.data + 1 : nullptr, decode ? kDeepSeekV4SparseAttentionChunks : 1},
            {e, kvFormat, window, dPositions.data, dKV.data, dRaw.data + 16},
            std::nullopt, decode ? backend::NativeAttentionPhase::FixedDecodePosition : backend::NativeAttentionPhase::CountedPrefill};
        if (decode)
        {
            // A sentinel in the only admitted row must not extend attention
            // to a dormant row, even when its matching END is present there.
            binding.attention.tokens = dTokens.data;
            binding.attention.imageIds = {1000, 5};
            auto tokens = std::vector<std::int32_t>(capacity, 1004);
            tokens[0] = 1000;
            upload(dTokens, tokens);
            if (projectionOwnsRaw) binding.phase = backend::NativeAttentionPhase::FixedDecodeProjectionOwnsRaw;
        }
        else if (projectionOwnsRaw)
        {
            // A standalone counted projection can own raw publication without
            // a TP grid owner. This attention program must leave the ring alone
            // and record precisely the live attention/shortlist chain.
            binding.phase = backend::NativeAttentionPhase::CountedPrefillProjectionOwnsRaw;
        }
        if (ratio == 4)
            binding.indexer = IndexerTopKArgs{e, idxHeads, idxFormat, ratio, topK, poolRows, scoreRows,
                dPositions.data, dIdxQ.data, dWeights.data, 1.f / 64.f, dIdx.data, dScores.data + 1, dSelected.data + 1};
        auto foreign = binding;
        ++foreign.raw.ring;
        EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device, foreign, 7u), std::invalid_argument);
        foreign = binding;
        ++foreign.attention.output;
        EXPECT_THROW((void)backend::NativeAttentionProgram::prepare(device, foreign, 7u), std::invalid_argument);
        const auto reserve = binding.indexer
            ? llaminar2::NativeCoResidencyReservation::reserveProcessors(1u)
            : llaminar2::NativeCoResidencyReservation::none();
        if (decode && binding.indexer)
        {
            binding.admittedContext = poolRows * ratio;
            const auto &hardware = llaminar2::cudaHardwareMetadata().at(ordinal);
            // One 4096-word suffix is smaller than 72 × 64 words.
            if (shortArena) binding.indexer->scoreRows = 2;
            EXPECT_EQ(backend::NativeAttentionProgram::prepare(device, binding, 7u, reserve).decodeMode(),
                !shortArena && hardware.sm_major == 9 && hardware.sm_minor == 0 ? backend::NativeAttentionDecodeMode::Spread
                                                                 : backend::NativeAttentionDecodeMode::Direct);
        }
        auto program = backend::NativeAttentionProgram::prepare(device, binding, 7u, reserve);
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        program.record(stream_, 7u);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        const auto countedSites = 1u + (ratio == 4 ? 1u : 0u) + (projectionOwnsRaw ? 0u : 1u);
        EXPECT_EQ(graph.computeNodeCount(), decode ? 2u : 1u + countedSites);
        EXPECT_EQ(graph.loweredLiveLaunchSiteCount(), decode ? 1u : countedSites);
        for (const auto [recordedRows, start] : {std::pair{19, 0}, {7, 2037}, {0, 8}, {1, 23}, {19, 4087},
                                                {7, 255}, {3, 125}, {1, 70}, {0, 0}, {19, 0}, {1, scoreDominantStart}})
        {
            if (start == scoreDominantStart && (!decode || ratio != 4)) continue;
            const int rows = decode ? 1 : recordedRows;
            SCOPED_TRACE(rows);
            SCOPED_TRACE(start);
            auto pos = std::vector<std::int32_t>(capacity, -1);
            for (int r = 0; r < rows; ++r) pos[r] = start + r;
            upload(dPositions, pos);
            if (start == scoreDominantStart || (!decode && ratio == 4 &&
                    ((start == 0 && rows == capacity) || rows == 7 || rows == 0)))
            {
                // Preserve the production selector and native graph lowering.
                // Substitute only the private test graph's leaf so the exact
                // device-submitted width is observable, without a profiler or
                // any observer argument in the production decode kernel.
                DeviceBuffer<unsigned> submitted(6);
                upload(submitted, std::vector<unsigned>(6, 0));
                llaminar2::CUDAGraphCapture probe(stream_, ordinal);
                ASSERT_TRUE(probe.beginCapture());
                program.record(stream_, 7u);
                ASSERT_TRUE(probe.endCapture());
                cudaGraphNode_t anchor{}, selector{}, leaf{};
                cudaGraph_t chain{};
                std::size_t count = 1u;
                CUDA_OK(cudaGraphGetRootNodes(probe.graph(), &anchor, &count));
                ASSERT_EQ(count, 1u);
                CUDA_OK(cudaGraphChildGraphNodeGetGraph(anchor, &chain));
                count = 1u;
                CUDA_OK(cudaGraphGetRootNodes(chain, &selector, &count));
                ASSERT_EQ(count, 1u);
                count = 0u;
                CUDA_OK(cudaGraphGetNodes(chain, nullptr, &count));
                std::vector<cudaGraphNode_t> leaves(count);
                CUDA_OK(cudaGraphGetNodes(chain, leaves.data(), &count));
                cudaKernelNodeParams work{};
                for (auto node : leaves)
                {
                    cudaGraphNodeType type{};
                    CUDA_OK(cudaGraphNodeGetType(node, &type));
                    if (node == selector || type != cudaGraphNodeTypeKernel) continue;
                    cudaKernelNodeParams params{};
                    CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
                    const char *name = nullptr;
                    CUDA_OK(cudaFuncGetName(&name, params.func));
                    if (decode || std::string_view{name}.find("competitiveShortlistKernel") != std::string_view::npos)
                    {
                        ASSERT_EQ(leaf, nullptr);
                        leaf = node;
                        work = params;
                    }
                }
                ASSERT_NE(leaf, nullptr);
                const unsigned submitThreads = work.blockDim.x;
                if (decode) ASSERT_EQ(submitThreads, 256u);
                else ASSERT_TRUE(submitThreads >= 32u && submitThreads <= 512u && submitThreads % 32u == 0u);
                int residentBlocks = 0;
                CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&residentBlocks, work.func,
                    static_cast<int>(work.blockDim.x), work.sharedMemBytes));
                ASSERT_GT(residentBlocks, 0);
                const auto sms = llaminar2::cudaHardwareMetadata().at(ordinal).sm_count;
                ASSERT_GT(sms, 1); // The original program reserves one SM in this fixture.
                const auto resident = static_cast<unsigned>((decode ? residentBlocks : 1) * (sms - 1));
                void *arguments[]{&submitted.data};
                work.func = backend::test_detail::submittedGridProbeEntry();
                work.sharedMemBytes = 0;
                work.kernelParams = arguments;
                CUDA_OK(cudaGraphKernelNodeSetParams(leaf, &work));
                cudaKernelNodeAttrValue cooperative{};
                CUDA_OK(cudaGraphKernelNodeGetAttribute(leaf, cudaKernelNodeAttributeCooperative, &cooperative));
                ASSERT_EQ(cooperative.cooperative, 1);
                ASSERT_TRUE(probe.instantiate());
                ASSERT_EQ(probe.loweredLiveLaunchSiteCount(), decode ? 1u : countedSites);
                if (!decode)
                {
                    // The other ordinary leaves still run. Feed their sparse
                    // reads real in-range IDs for this grid-only probe.
                    upload(dSelected, std::vector<std::int32_t>(dSelected.count, 0));
                    upload(dRaw, ringSeed);
                    upload(dLive, std::vector<std::int32_t>{guard, rows, guard});
                }
                ASSERT_TRUE(probe.launch());
                CUDA_OK(cudaStreamSynchronize(stream_));
                if (!rows)
                    EXPECT_EQ(download(submitted), (std::vector<unsigned>(6, 0)));
                else
                {
                    // These short prefill frames fit in one live-pitch pass.
                    // A competitive key partition can use more CTAs than its
                    // radix row count; all-fit and fixed decode cannot.
                    const auto got = download(submitted);
                    const auto workRows = decode ? stockBlocks : static_cast<unsigned>(rows);
                    if (decode || (start + rows) / ratio <= topK)
                        EXPECT_EQ(got, (std::vector<unsigned>{std::min(resident, workRows), 1, 1, submitThreads, 1, 1}));
                    else
                    {
                        EXPECT_GE(got[0], std::min(resident, workRows));
                        EXPECT_LE(got[0], resident);
                        EXPECT_TRUE(std::equal(got.begin()+1, got.end(), std::array<unsigned,5>{1,1,submitThreads,1,1}.begin()));
                    }
                }
            }
            const auto reset = [&] {
                upload(dOut, std::vector<float>(dOut.count, poison));
                upload(dScores, std::vector<float>(dScores.count, poison));
                upload(dPartial, std::vector<float>(dPartial.count, poison));
                upload(dSelected, std::vector<std::int32_t>(dSelected.count, guard));
                upload(dRaw, ringSeed);
            };
            reset();
            if (rows)
            {
                if (auto i = binding.indexer)
                {
                    // Independent fixed-pitch oracle: retain every logical row
                    // so neither implementation's slab overwrite order is the answer.
                    upload(dReferenceScores, std::vector<float>(dReferenceScores.count, poison));
                    i->extent = {rows, nullptr};
                    i->scores = dReferenceScores.data + 1;
                    i->scoreRows = rows;
                    gpu_->indexerTopK(*i, stream_);
                }
                auto a = binding.attention; auto raw = binding.raw;
                a.extent = raw.extent = {rows, nullptr};
                gpu_->sparseAttention(a, stream_);
                if (!projectionOwnsRaw) gpu_->rawStore(raw, stream_);
                ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess) << "standalone attention oracle";
            }
            const auto out = download(dOut);
            const auto raw = download(dRaw);
            const auto selected = download(dSelected);
            const auto referenceScores = rows && ratio == 4 ? download(dReferenceScores) : std::vector<float>{};
            const auto fullPartials = download(dPartial);
            reset();
            upload(dLive, std::vector<std::int32_t>{guard, rows, guard});
            ASSERT_TRUE(graph.launch());
            ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess) << "retained native attention replay";
            const auto actual = download(dOut);
            for (int i = 0; i < outGuard; ++i)
            {
                EXPECT_EQ(actual[i], poison);
                EXPECT_EQ(actual[actual.size() - 1 - i], poison);
            }
            EXPECT_EQ(std::memcmp(out.data(), actual.data(), out.size() * sizeof(float)), 0);
            EXPECT_EQ(download(dRaw), raw);
            if (projectionOwnsRaw) EXPECT_EQ(raw, ringSeed);
            EXPECT_EQ(download(dSelected), selected);
            EXPECT_EQ(download(dPositions), pos);
            EXPECT_EQ(download(dLive), (std::vector<std::int32_t>{guard, rows, guard}));
            const auto scores = download(dScores);
            EXPECT_EQ(scores.front(), poison); EXPECT_EQ(scores.back(), poison);
            if (ratio == 4 && rows)
            {
                const int lastVisible = std::min((start + rows) / ratio, poolRows);
                const int pitch = decode ? poolRows : std::max(1, lastVisible);
                const int pass = decode ? scoreRows : std::min(rows, scoreRows * poolRows / pitch);
                // Reconstruct physical ownership from the definition, without
                // using the production layout helper. Earlier passes can leave
                // words beyond a later pass's written range untouched.
                auto expected = std::vector<float>(scores.size(), poison);
                for (int r = 0; r < rows; ++r)
                {
                    const int visible = std::min((start + r + 1) / ratio, poolRows);
                    if (visible <= topK) continue;
                    const auto *ref = referenceScores.data() + 1 + r * poolRows;
                    std::copy_n(ref, visible, expected.data() + 1 + (r % pass) * pitch);
                    if (r == subnormalRow)
                        EXPECT_TRUE(std::any_of(ref, ref + visible, [](float x) {
                            const auto magnitude = qat::bitsOf(x) & 0x7fffffffu;
                            return magnitude && magnitude < 0x00800000u;
                        }));
                }
                const bool spread = program.decodeMode() == backend::NativeAttentionDecodeMode::Spread;
                const auto prefix = spread ? 1u + poolRows : scores.size();
                EXPECT_EQ(std::memcmp(scores.data(), expected.data(), prefix * sizeof(float)), 0);
                if (spread)
                {
                    const auto live = std::min(start + 1, window) + std::min(lastVisible, topK);
                    const auto end = prefix + live * (width / 2);
                    EXPECT_EQ(std::memcmp(scores.data() + end, expected.data() + end,
                        (scores.size() - end) * sizeof(float)), 0);
                }
            }
            if (decode)
            {
                const int rawKeys = std::min(start + 1, window);
                const int visible = ratio ? (start + 1) / ratio : 0;
                const int nominal = rawKeys + (ratio == 4 ? topK : visible);
                const int live = rawKeys + (ratio == 4 ? std::min(topK, visible) : visible);
                constexpr int tile = 16, partitionCount = kDeepSeekV4SparseAttentionChunks;
                const int fullTiles = 1 + (nominal - 1) / tile;
                const int partitionTiles = 1 + (fullTiles - 1) / partitionCount;
                const int issued = 1 + (live - 1) / tile / partitionTiles;
                if (start == scoreDominantStart) EXPECT_EQ(unsigned(groups * issued), sparseBlocks);
                constexpr int words = (2 + width) * kDeepSeekV4SparseAttentionHeadTile;
                const auto partials = download(dPartial);
                EXPECT_EQ(partials.front(), poison);
                EXPECT_EQ(partials.back(), poison);
                for (int group = 0; group < groups; ++group)
                {
                    const auto begin = 1 + group * partitionCount * words;
                    // Each consumed partition is byte-identical to the literal
                    // split arithmetic. Skipped suffix memory is not touched.
                    EXPECT_EQ(std::memcmp(partials.data() + begin, fullPartials.data() + begin,
                        issued * words * sizeof(float)), 0);
                    EXPECT_TRUE(std::all_of(partials.begin() + begin + issued * words,
                        partials.begin() + begin + partitionCount * words, [](float v) { return v == poison; }));
                }
            }
            if (ratio != 4 || !rows || (start + rows) / ratio <= topK)
            {
                // All-fit writes no score row, but spread can still stage live keys in its suffix.
                const auto end = program.decodeMode() == backend::NativeAttentionDecodeMode::Spread
                    ? scores.begin() + 1 + poolRows : scores.end();
                EXPECT_TRUE(std::all_of(scores.begin(), end, [](float v) { return v == poison; }));
            }
        }
    }
}
