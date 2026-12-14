/**
 * @file DeepSeekV4GroupedFP8SmallShapeReplay.inc
 * @brief Captured counted Hopper routed replay over distinct and skewed top-six rows.
 *
 * Use generated MXFP4 weights so preflight needs no model files. The route
 * tables and M65-to-small sequences are the same as the recorded diagnostic.
 * Check route membership, stable grouping and ordered FP32 Down fold before
 * comparing repeat bytes on the same captured executable and dirty banks.
 */
#include "kernels/common/MoEIntermediateShardRowExecution.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4GroupedFP8Post.h"

#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
class GroupedFP8Replay : public DeepSeekV4CUDAKernels
{
protected:
    void replayGroupedFP8(bool single);
};

TEST_F(GroupedFP8Replay, SingleRow) { replayGroupedFP8(true); }
TEST_F(GroupedFP8Replay, SmallShapes) { replayGroupedFP8(false); }

void GroupedFP8Replay::replayGroupedFP8(bool single)
{
    namespace ll = llaminar2;
    namespace backend = ll::deepseek4::cuda;
    using Projection = ll::cuda::FloatingDecodeProjection;
    using Matrix = ll::DeviceNativeQuantisedMatrixDesc;
    constexpr int capacity = 65, hidden = 4096, localF = 1024, experts = 256, topK = 6;
    constexpr int hc = 4, mixWidth = (2 + hc) * hc, slots = capacity * topK;
    constexpr int partitions = ll::MoEProjectionNumericalContract::ordered_k_partitions;
    constexpr std::uint64_t generation = 109;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = ll::DeviceId::cuda(ordinal);
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    if (hardware.major != 9 || hardware.minor != 0)
        GTEST_SKIP() << "Grouped FP8 requires Hopper";
    const auto span = []<class T>(DeviceBuffer<T> &buffer) { return std::span<T>{buffer.data, buffer.count}; };
    const auto zeros = [&](auto &buffer) {
        CUDA_OK(cudaMemsetAsync(buffer.data, 0, span(buffer).size_bytes(), stream_));
    };
    const auto poison = [&](auto &buffer) { CUDA_OK(cudaMemsetAsync(buffer.data, 0xff, span(buffer).size_bytes(), stream_)); };

    const auto &format = ll::test::quantizedVerifierFormat("MXFP4");
    auto gateTensor = format.create({localF, hidden}, 9281u);
    auto upTensor = format.create({localF, hidden}, 9282u);
    auto downTensor = format.create({hidden, localF}, 9283u);
    const auto gateWeights = ll::test::makeGpuPreparedGemm(gateTensor.get(), device, "dsv4.grouped.gate");
    const auto upWeights = ll::test::makeGpuPreparedGemm(upTensor.get(), device, "dsv4.grouped.up");
    const auto downWeights = ll::test::makeGpuPreparedGemm(downTensor.get(), device, "dsv4.grouped.down");
    Matrix gate{}, up{}, down{};
    ASSERT_TRUE(gateWeights.kernel->inspectPreparedNativeQuantisedMatrixDesc(gate));
    ASSERT_TRUE(upWeights.kernel->inspectPreparedNativeQuantisedMatrixDesc(up));
    ASSERT_TRUE(downWeights.kernel->inspectPreparedNativeQuantisedMatrixDesc(down));
    ASSERT_EQ(gate.codebook_id, ll::kNativeQuantisedMXFP4Codebook);
    ASSERT_EQ(up.codebook_id, ll::kNativeQuantisedMXFP4Codebook);
    ASSERT_EQ(down.codebook_id, ll::kNativeQuantisedMXFP4Codebook);

    // Generated weights exercise geometry. Keep native payload order and
    // use an exponent inside the measured FP8 reader's admitted range.
    const auto blocks = [](const Matrix &m) { return std::size_t(m.n) * m.blocks_per_row; };
    DeviceBuffer<std::uint8_t> gateExponent(blocks(gate)), upExponent(blocks(up)), downExponent(blocks(down));
    const auto prepare = [&](Matrix &m, auto &exponent) {
        const std::vector<std::uint8_t> values(exponent.count, 121);
        upload(exponent, values);
        CUDA_OK(cudaStreamSynchronize(stream_));
        m.scales = exponent.data;
    };
    ASSERT_NO_FATAL_FAILURE(prepare(gate, gateExponent));
    ASSERT_NO_FATAL_FAILURE(prepare(up, upExponent));
    ASSERT_NO_FATAL_FAILURE(prepare(down, downExponent));

    DeviceBuffer<int> live(1), tokens(capacity), hash(slots), counts(experts), offsets(experts),
        grouped(slots), inverse(slots), runtimeIds(slots), owners(slots);
    DeviceBuffer<float> groupedWeights(slots), runtimeWeights(slots), ids(slots), weights(slots), logits(capacity * experts);
    DeviceBuffer<float> reduced(capacity * hidden), prior(capacity * hc * hidden), trunk(prior.count),
        post(capacity * hc), comb(capacity * hc * hc), mixes(capacity * mixWidth),
        mixer(mixWidth * hc * hidden), base(mixWidth), gain(hidden), scale(3), normalized(capacity * hidden),
        ffnPost(post.count), ffnComb(comb.count), scales(capacity * hidden / 32), middleScales(slots * localF / 32),
        sharedGate(capacity * localF), sharedUp(capacity * localF), shared(capacity * hidden),
        sharedScales(capacity * hidden / 32), compact(slots * hidden), routed(capacity * hidden), combined(routed.count);
    DeviceBuffer<std::int8_t> codes(capacity * hidden), middleCodes(slots * localF), sharedCodes(codes.count);
    DeviceBuffer<std::uint16_t> router(experts * hidden), sg(localF * hidden), su(sg.count), sd(sg.count),
        middle(slots * localF),
        rounded(countedPrefillPostRoundedBytes(capacity, hidden) / sizeof(std::uint16_t));
    DeviceBuffer<std::uint32_t> directory(ll::cuda::moe::groupedImmaDirectoryEntries(slots, experts) + 1u);
    DeviceBuffer<Matrix> gd(experts), ud(experts), dd(experts);
    DeviceBuffer<ll::DeviceMoELayerRuntime> runtime(1);
    std::vector<ll::DeviceMoELayerRuntime> hostRuntime(1);
    auto &source = hostRuntime.front();
    source.participant_id = 0;
    source.participant_count = 2;
    source.active_epoch = 1;
    source.expert_count = experts;
    source.top_k = topK;
    source.banks[0].epoch = 1;
    source.banks[0].expert_count = experts;
    source.prefill_token_capacity = capacity;
    source.prefill_route_capacity = slots;
    source.route_expert_ids = runtimeIds.data;
    source.route_participant_ids = owners.data;
    source.route_weights = runtimeWeights.data;
    source.expert_counts = counts.data;
    source.expert_offsets = offsets.data;
    source.grouped_token_ids = grouped.data;
    source.grouped_route_weights = groupedWeights.data;
    // Replay the pointer-free device ABI for the original TP0 cut. The
    // projection descriptors below point only to this fixture's local weights.
    struct RecordedFragment { ll::MoEOverlayJointRouteTarget target; std::uint32_t h, full, first, local; };
    const RecordedFragment fragment{ll::MoEOverlayJointRouteTarget::fromOriginalCohort(experts, 0, 0, 0),
        hidden, 2 * localF, 0, localF};
    source.intermediate_shard = std::bit_cast<ll::DeviceMoEIntermediateShardBinding>(fragment);
    ASSERT_TRUE(source.intermediate_shard.enabled());
    ASSERT_EQ(source.intermediate_shard.modelColumns(), hidden);
    ASSERT_EQ(source.intermediate_shard.intermediateColumns(), 2 * localF);
    ASSERT_EQ(source.intermediate_shard.firstIntermediateColumn(), 0);
    ASSERT_EQ(source.intermediate_shard.localIntermediateColumns(), localF);
    for (int expert = 0; expert < experts; ++expert)
    {
        auto &bank = source.banks[0];
        bank.local_compute_mask[expert] = 1;
        bank.overlay_route_participant[expert] = fragment.target.cohortTarget();
        bank.experts[expert] = {.gate = gate, .up = up, .down = down, .logical_expert_id = expert,
            .owner_participant = -1, .local_slot = expert,
            .flags = ll::toMoEExpertFlags(ll::DeviceMoEExpertFlags::Valid | ll::DeviceMoEExpertFlags::Resident |
                ll::DeviceMoEExpertFlags::LocalCompute), .projection_set = ll::DeviceMoEProjectionSet::IntermediateShard};
        ASSERT_EQ(ll::selectMoEIntermediateShardRow(source.intermediate_shard, bank, expert, 0).disposition,
            ll::MoEIntermediateShardRowDisposition::Local);
    }
    upload(runtime, hostRuntime);
    std::vector<int> tokenIDs(capacity);
    for (int row = 0; row < capacity; ++row) tokenIDs[row] = row;
    upload(tokens, tokenIDs);
    const auto input = randomVector(reduced.count, 4057u, 0.125f);
    const std::vector<float> onesPost(post.count, 1.0f), onesGain(gain.count, 1.0f), onesScale(scale.count, 1.0f);
    upload(reduced, input);
    zeros(prior); zeros(comb); zeros(mixer); zeros(base); zeros(sg); zeros(su); zeros(sd);
    upload(post, onesPost);
    upload(gain, onesGain);
    upload(scale, onesScale);
    const auto routerValues = randomVector(router.count, 117u, 0.02f);
    std::vector<std::uint16_t> routerWords(router.count);
    std::transform(routerValues.begin(), routerValues.end(), routerWords.begin(), [](float v) {
        return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16);
    });
    upload(router, routerWords);
    CUDA_OK(cudaStreamSynchronize(stream_));

    const auto activationPolicy = ll::ExpertSwiGLUActivationPolicy::fromOperandLimit(10.0f);
    const RowExtent extent{capacity, live.data};
    const backend::PackedPrefillPostAttentionBinding binding{
        .rows = ll::DeviceRowRange::deviceCounted(capacity, live.data),
        .attention = backend::ReducedAttentionHCBinding{
            {extent, hc, hidden, reduced.data, post.data, comb.data, prior.data, trunk.data}, {}, {}},
        .ffnMix = {Projection{Projection::Encoding::FP32, mixer.data, mixWidth, hc * hidden}, mixes.data, mixWidth},
        .ffnRead = {.extent = extent, .hc = hc, .hidden = hidden, .trunk = trunk.data, .mixes = mixes.data,
            .scale = scale.data, .base = base.data, .gain = gain.data, .output = normalized.data,
            .post = ffnPost.data, .comb = ffnComb.data},
        .router = {.gate = span(router), .experts = experts, .topK = topK, .hashTable = hash.data,
            .tokenIDs = tokens.data, .hashVocabulary = capacity, .routeScale = 1.5f,
            .logits = span(logits), .ids = span(ids), .weights = span(weights)},
        .routed = {.runtime = runtime.data, .expertCounts = span(counts), .expertOffsets = span(offsets),
            .groupedSlots = span(grouped), .originalToGrouped = span(inverse), .groupedWeights = span(groupedWeights),
            .projection = backend::PackedExpertPrefillBinding{localF, partitions, partitions, activationPolicy,
                span(directory), span(middleCodes), span(middleScales), span(compact), span(gd), span(ud), span(dd),
                span(codes), span(scales)}, .routed = span(routed)},
        .shared = backend::DenseSharedPrefillBinding{
            {Projection{Projection::Encoding::BF16, sg.data, localF, hidden}, sharedGate.data, localF},
            {Projection{Projection::Encoding::BF16, su.data, localF, hidden}, sharedUp.data, localF},
            {Projection{Projection::Encoding::BF16, sd.data, hidden, localF}, shared.data, hidden},
            activationPolicy, span(sharedCodes), span(sharedScales)},
        .combined = span(combined), .terminal = {.hidden = hidden},
        .boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::LocalIntermediateShard},
        .groupedBF16 = backend::GroupedBF16PostBinding{
            {reinterpret_cast<std::uint16_t *>(compact.data), slots * hidden}, span(middle)},
        .routedArithmetic = ll::deepseek4::startupCountedRoutedArithmetic()};
    ASSERT_EQ(binding.routedArithmetic, ll::deepseek4::CountedRoutedArithmetic::GroupedFP8);
    const auto program = backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
        device, binding, span(rounded), generation);
    ll::CUDAGraphCapture capture(stream_, ordinal);
    ASSERT_TRUE(capture.beginCapture());
    try { program.record(stream_, generation); }
    catch (...) { capture.endCapture(); throw; }
    ASSERT_TRUE(capture.endCapture());
    unsigned groupedNodes = 0;
    const auto inspect = [&](auto &&self, cudaGraph_t graph) -> void {
        std::size_t count = 0;
        CUDA_OK(cudaGraphGetNodes(graph, nullptr, &count));
        std::vector<cudaGraphNode_t> nodes(count);
        CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &count));
        for (const auto node : nodes)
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
            const char *name = nullptr;
            CUDA_OK(cudaFuncGetName(&name, params.func));
            ASSERT_NE(name, nullptr);
            if (std::string_view{name}.find("groupedFP8Post") == std::string_view::npos) continue;
            ++groupedNodes;
            ASSERT_EQ(params.blockDim.x, 256u);
            cudaFuncAttributes attributes{};
            CUDA_OK(cudaFuncGetAttributes(&attributes, params.func));
            ASSERT_EQ(attributes.localSizeBytes, 0u);
        }
    };
    ASSERT_NO_FATAL_FAILURE(inspect(inspect, capture.graph()));
    ASSERT_EQ(groupedNodes, 1u);
    ASSERT_TRUE(capture.instantiate());

    constexpr std::array sizes{1, 2, 3, 7, 29, 63, 65};
    for (const bool skew : {false, true})
    {
        std::vector<int> routes(slots);
        for (int row = 0; row < capacity; ++row)
            for (int k = 0; k < topK; ++k)
                routes[row * topK + k] = !skew ? (row * topK + k) % experts : k == 0 ? 0 :
                    1 + (row * (topK - 1) + k - 1) % (experts - 1);
        upload(hash, routes);
        const auto launch = [&](int n) {
            const std::vector<int> active{n};
            upload(live, active);
            ASSERT_TRUE(capture.launch());
            CUDA_OK(cudaStreamSynchronize(stream_));
        };
        const auto bytes = [&]<class T>(const DeviceBuffer<T> &buffer, int count) {
            const auto result = download(buffer);
            std::vector<std::byte> payload(count * sizeof(T));
            std::memcpy(payload.data(), result.data(), payload.size());
            return payload;
        };
        const auto snapshot = [&](int n) {
            return std::array{bytes(ids, n * topK), bytes(weights, n * topK), bytes(inverse, n * topK),
                bytes(normalized, n * hidden), bytes(routed, n * hidden), bytes(combined, n * hidden)};
        };
        for (const int n : sizes)
        {
            SCOPED_TRACE(::testing::Message() << "M=" << n << " skew=" << skew);
            ASSERT_NO_FATAL_FAILURE(poison(middle));
            ASSERT_NO_FATAL_FAILURE(poison(rounded));
            ASSERT_NO_FATAL_FAILURE(poison(compact));
            ASSERT_NO_FATAL_FAILURE(poison(inverse));
            ASSERT_NO_FATAL_FAILURE(poison(combined));
            ASSERT_NO_FATAL_FAILURE(launch(n));
            const auto actualIds = download(ids), actualRouted = download(routed), actualCombined = download(combined);
            const auto actualInverse = download(inverse);
            const auto actualCompact = download(compact);
            std::array<int, experts> expectedCounts{};
            for (int row = 0; row < n; ++row)
            {
                std::array<int, topK> expected{}, actual{};
                for (int k = 0; k < topK; ++k)
                {
                    const float id = actualIds[row * topK + k];
                    ASSERT_TRUE(std::isfinite(id) && id >= 0.0f && id < experts && std::floor(id) == id);
                    expected[k] = routes[row * topK + k];
                    actual[k] = static_cast<int>(id);
                    ++expectedCounts[expected[k]];
                }
                std::sort(expected.begin(), expected.end());
                std::sort(actual.begin(), actual.end());
                ASSERT_EQ(actual, expected);
            }
            const auto actualCounts = download(counts);
            ASSERT_TRUE(std::equal(actualCounts.begin(), actualCounts.end(), expectedCounts.begin()));
            std::array<int, experts> next{};
            const auto actualOffsets = download(offsets);
            for (int e = 0, offset = 0; e < experts; ++e)
            {
                ASSERT_EQ(actualOffsets[e], offset);
                next[e] = offset;
                offset += expectedCounts[e];
            }
            for (int slot = 0; slot < n * topK; ++slot)
                ASSERT_EQ(actualInverse[slot], next[static_cast<int>(actualIds[slot])]++);
            for (int i = 0; i < n * hidden; ++i)
            {
                float sum = 0.0f;
                for (int k = 0; k < topK; ++k)
                    sum += actualCompact[actualInverse[(i / hidden) * topK + k] * hidden + i % hidden];
                ASSERT_TRUE(std::isfinite(sum));
                ASSERT_EQ(std::bit_cast<std::uint32_t>(actualRouted[i]), std::bit_cast<std::uint32_t>(sum));
                ASSERT_EQ(actualCombined[i], sum); // The generated shared triplet is zero.
            }
            if (single) return; // Isolate exactly one M=1 launch, still using the capacity-65 graph.
            const auto first = snapshot(n);
            for (int repeat = 0; repeat < 2; ++repeat)
            {
                // No scratch reset between large and small on the same executable.
                ASSERT_NO_FATAL_FAILURE(launch(capacity));
                ASSERT_NO_FATAL_FAILURE(launch(n));
                const auto replay = snapshot(n);
                ASSERT_TRUE(replay == first) << "dirty replay " << repeat;
            }
        }
    }
}
#endif
