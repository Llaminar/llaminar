/**
 * @file DeepSeekV4GroupedRoutedSmallShapeReplay.inc
 * @brief Captured counted Hopper routed replay over distinct and skewed top-six rows.
 *
 * Use generated MXFP4 weights so preflight needs no model files. The route
 * tables and large-to-small sequences are the same as the recorded diagnostic.
 * Check route membership, stable grouping and ordered FP32 Down fold before
 * comparing repeat bytes on the same captured executable and dirty banks.
 */
#include "kernels/common/MoEIntermediateShardRowExecution.h"
#include "DeepSeekV4GroupedTransitionTape.h"
#include "DeepSeekV4OrderedHCMixerOracle.h"

#include <iostream>
#include <numeric>
#include <optional>

#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
namespace llaminar2::test
{
cudaError_t recordDeepSeekV4HCMixerOracle(deepseek4::HCReadArgs direct, deepseek4::HCReadArgs original,
    const float *weights, float *directMix, float *originalMix, float *directParts, float *originalParts,
    cudaStream_t stream);
}
TEST_F(DeepSeekV4CUDAKernels, GroupedRoutedSmallShapeReplay)
{
    replayGroupedRoutedSmallShape(CountedRoutedArithmetic::GroupedBF16, PrefillHCMixerArithmetic::OrderedFP32, false);
}

TEST_F(DeepSeekV4CUDAKernels, GroupedBF16SharedLoanReplay)
{
    replayGroupedRoutedSmallShape(CountedRoutedArithmetic::GroupedBF16, PrefillHCMixerArithmetic::OrderedFP32, true);
}

TEST_F(DeepSeekV4CUDAKernels, GroupedFP8SharedLoanReplay)
{
    replayGroupedRoutedSmallShape(CountedRoutedArithmetic::GroupedFP8, PrefillHCMixerArithmetic::OrderedFP32, true);
}

TEST_F(DeepSeekV4CUDAKernels, GroupedHCMixerAdmittedReplay)
{
    replayGroupedRoutedSmallShape(CountedRoutedArithmetic::GroupedBF16, PrefillHCMixerArithmetic::HopperBF16, true);
}

void DeepSeekV4CUDAKernels::replayGroupedRoutedSmallShape(CountedRoutedArithmetic routedArithmetic,
    PrefillHCMixerArithmetic mixerPolicy, bool sharedFP8)
{
    namespace ll = llaminar2;
    namespace backend = ll::deepseek4::cuda;
    ASSERT_EQ(ll::deepseek4::startupCountedRoutedArithmetic(), routedArithmetic);
    ASSERT_EQ(ll::deepseek4::startupPrefillHCMixerArithmetic(), mixerPolicy);
    ASSERT_EQ(ll::deepseek4::startupFastArithmeticValue(ll::deepseek4::FastArithmeticSwitch::Shared), sharedFP8 ? "1" : "0");
    const bool admittedMixer = mixerPolicy == PrefillHCMixerArithmetic::HopperBF16;
    using Projection = ll::cuda::FloatingDecodeProjection;
    using Matrix = ll::DeviceNativeQuantisedMatrixDesc;
    // The FP8 TMA backing requires full 64-row capacity tiles; live rows remain ragged.
    constexpr int capacity = 128, hidden = 4096, localF = 1024, experts = 256, topK = 6;
    constexpr int hc = 4, mixWidth = (2 + hc) * hc, slots = capacity * topK;
    constexpr int partitions = ll::MoEProjectionNumericalContract::ordered_k_partitions;
    constexpr std::uint64_t generation = 109;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = ll::DeviceId::cuda(ordinal);
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    ASSERT_EQ(ordinal, 0) << "Grouped replay must use the ordinal qualified before launch";
    ASSERT_TRUE(hardware.major == 9 && hardware.minor == 0) << "Grouped replay requires SM90 at ordinal zero";
    // These are test setup/replay inputs, not graph nodes. Complete the copy
    // before inspecting either status, so source lifetime never depends on
    // pageable staging, an assertion return, or successful graph submission.
    const auto uploadInput = [&]<class T>(DeviceBuffer<T> &buffer, const std::vector<T> &host) {
        const auto copied = cudaMemcpyAsync(buffer.data, host.data(), host.size() * sizeof(T),
            cudaMemcpyHostToDevice, stream_);
        const auto drained = cudaStreamSynchronize(stream_);
        CUDA_OK(copied);
        CUDA_OK(drained);
    };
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

    const bool routedFP8 = routedArithmetic == CountedRoutedArithmetic::GroupedFP8;
    const auto scaleBlocks = [](const Matrix &m) { return std::size_t(m.n) * m.blocks_per_row; };
    DeviceBuffer<std::uint8_t> gateExponent(routedFP8 ? scaleBlocks(gate) : 1),
        upExponent(routedFP8 ? scaleBlocks(up) : 1), downExponent(routedFP8 ? scaleBlocks(down) : 1);
    if (routedFP8)
    {
        const auto bindExponent = [&](Matrix &matrix, auto &buffer) {
            CUDA_OK(cudaMemsetAsync(buffer.data, 121, buffer.count, stream_));
            matrix.scales = buffer.data;
        };
        ASSERT_NO_FATAL_FAILURE(bindExponent(gate, gateExponent));
        ASSERT_NO_FATAL_FAILURE(bindExponent(up, upExponent));
        ASSERT_NO_FATAL_FAILURE(bindExponent(down, downExponent));
    }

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
        middle(countedPrefillRoutedBytes(capacity, topK, localF) / sizeof(std::uint16_t)),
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
    ASSERT_NO_FATAL_FAILURE(uploadInput(runtime, hostRuntime));
    std::vector<int> tokenIDs(capacity);
    for (int row = 0; row < capacity; ++row) tokenIDs[row] = row;
    ASSERT_NO_FATAL_FAILURE(uploadInput(tokens, tokenIDs));
    const auto input = randomVector(reduced.count, 4057u, 0.125f);
    const std::vector<float> onesPost(post.count, 1.0f), onesGain(gain.count, 1.0f), onesScale(scale.count, 1.0f);
    ASSERT_NO_FATAL_FAILURE(uploadInput(reduced, input));
    zeros(comb); zeros(base); zeros(sg); zeros(su); zeros(sd);
    // Distinct FP32 streams and mixed-sign weights exercise the K mapping rather
    // than comparing trivial all-zero dots. Keep unrelated grouped-FP8 unchanged.
    std::vector<float> priorValues, mixerValues, combValues;
    const auto uploadMixerInputs = [&] {
        priorValues = randomVector(prior.count, 7273u, 0.125f);
        mixerValues = randomVector(mixer.count, 9593u, 0.03125f);
        combValues.resize(comb.count);
        for (int r = 0; r < capacity; ++r)
            for (int i = 0; i < hc; ++i) combValues[(r * hc + i) * hc + i] = 1.0f;
        ASSERT_NO_FATAL_FAILURE(uploadInput(prior, priorValues));
        ASSERT_NO_FATAL_FAILURE(uploadInput(mixer, mixerValues));
        ASSERT_NO_FATAL_FAILURE(uploadInput(comb, combValues));
    };
    if (!routedFP8) { ASSERT_NO_FATAL_FAILURE(uploadMixerInputs()); }
    else { zeros(prior); zeros(mixer); }
    ASSERT_NO_FATAL_FAILURE(uploadInput(post, onesPost));
    ASSERT_NO_FATAL_FAILURE(uploadInput(gain, onesGain));
    ASSERT_NO_FATAL_FAILURE(uploadInput(scale, onesScale));
    const auto routerValues = randomVector(router.count, 117u, 0.02f);
    std::vector<std::uint16_t> routerWords(router.count);
    std::transform(routerValues.begin(), routerValues.end(), routerWords.begin(), [](float v) {
        return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16);
    });
    ASSERT_NO_FATAL_FAILURE(uploadInput(router, routerWords));

    const auto activationPolicy = ll::ExpertSwiGLUActivationPolicy::fromOperandLimit(10.0f);
    const RowExtent extent{capacity, live.data};
    using FP8Geometry = ll::deepseek4::SharedFP8Geometry;
    DeviceBuffer<unsigned char> packedShared(sharedFP8 ? FP8Geometry::packedTripletBytes() : 1);
    std::shared_ptr<const ll::deepseek4::SharedFP8PreparedOwner> fp8Owner;
    if (sharedFP8)
    {
        ASSERT_TRUE(requiresGroupedRoutedPrefillWorkspace(routedArithmetic));
        std::vector<unsigned char> payload(packedShared.count, 0x28); // E4M3 0.25
        const auto gu = FP8Geometry::pairedGateUpPlane();
        std::fill_n(payload.begin() + gu.codes, gu.scales, 127);
        const auto down = FP8Geometry::weightPlane(hidden, localF);
        std::fill_n(payload.begin() + gu.bytes() + down.codes, down.scales, 127);
        ASSERT_NO_FATAL_FAILURE(uploadInput(packedShared, payload));
        fp8Owner = std::make_shared<ll::deepseek4::SharedFP8PreparedOwner>(
            ll::deepseek4::SharedFP8PreparedOwner{
                ll::deepseek4::SharedFP8PreparedPlanes::fromTriplet(span(packedShared)), {}});
    }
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
            activationPolicy, span(sharedCodes), span(sharedScales), fp8Owner},
        .combined = span(combined), .terminal = {.hidden = hidden},
        .boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::LocalIntermediateShard},
        .groupedBF16 = backend::GroupedBF16PostBinding{
            {reinterpret_cast<std::uint16_t *>(compact.data),
             countedPrefillRoutedBytes(capacity, topK, hidden) / sizeof(std::uint16_t)}, span(middle)},
        .routedArithmetic = routedArithmetic};
    // Drop the resolved launch member or its scratch from the actual cold
    // admission hook. Neither change may silently record the other family.
    auto missingMember = binding;
    missingMember.routedArithmetic = CountedRoutedArithmetic::ExactQ8;
    EXPECT_THROW((void)backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
        device, missingMember, span(rounded), generation), std::invalid_argument);
    auto missingScratch = binding;
    missingScratch.groupedBF16.reset();
    EXPECT_THROW((void)backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
        device, missingScratch, span(rounded), generation), std::invalid_argument);
    if (admittedMixer)
    {
        ASSERT_TRUE(sharedFP8 && !routedFP8);
        auto unsupported = binding;
        unsupported.shared->diagnosticFP8.reset();
        try
        {
            (void)backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
                device, unsupported, span(rounded), generation);
            FAIL() << "BF16-shared post must reject production HC mixer admission";
        }
        catch (const std::invalid_argument &e)
        {
            ASSERT_NE(std::string_view(e.what()).find("diagnostic HC mixer requires"), std::string_view::npos);
        }
    }
    const auto program = backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
        device, binding, span(rounded), generation);
    const bool observeMixer = !routedFP8;
    DeviceBuffer<float> directParts(observeMixer ? 8 * capacity * mixWidth : 1), wmmaParts(directParts.count),
        directMix(observeMixer ? mixes.count : 1), wmmaMix(directMix.count),
        directPost(observeMixer ? ffnPost.count : 1), wmmaPost(directPost.count),
        directComb(observeMixer ? ffnComb.count : 1), wmmaComb(directComb.count),
        directNorm(observeMixer ? normalized.count : 1), wmmaNorm(directNorm.count);
    auto directRead = binding.ffnRead, wmmaRead = binding.ffnRead;
    directRead.mixes = directMix.data; directRead.post = directPost.data;
    directRead.comb = directComb.data; directRead.output = directNorm.data;
    wmmaRead.mixes = wmmaMix.data; wmmaRead.post = wmmaPost.data;
    wmmaRead.comb = wmmaComb.data; wmmaRead.output = wmmaNorm.data;
    if (observeMixer)
    {
        ASSERT_EQ(binding.ffnMix.output, binding.ffnRead.mixes);
        ASSERT_EQ(binding.ffnRead.trunk, trunk.data);
        ASSERT_EQ(directRead.trunk, wmmaRead.trunk);
        struct Bank { std::uintptr_t start; std::size_t size; };
        const auto bank = [](const auto &buffer) {
            return Bank{reinterpret_cast<std::uintptr_t>(buffer.data), buffer.count * sizeof(*buffer.data)};
        };
        const std::array banks{bank(trunk), bank(mixer), bank(mixes), bank(ffnPost), bank(ffnComb), bank(normalized),
            bank(rounded), bank(compact), bank(middle), bank(sharedGate), bank(sharedUp), bank(shared),
            bank(codes), bank(scales), bank(sharedCodes), bank(sharedScales), bank(packedShared), bank(routed),
            bank(combined), bank(directParts), bank(wmmaParts), bank(directMix), bank(wmmaMix), bank(directPost),
            bank(wmmaPost), bank(directComb), bank(wmmaComb), bank(directNorm), bank(wmmaNorm)};
        for (std::size_t i = 0; i < banks.size(); ++i)
        {
            ASSERT_NE(banks[i].start,0u) << i;
            ASSERT_GT(banks[i].start + banks[i].size,banks[i].start) << i;
            for (std::size_t j = 0; j < i; ++j)
                ASSERT_TRUE(banks[i].start + banks[i].size <= banks[j].start ||
                    banks[j].start + banks[j].size <= banks[i].start) << i << ':' << j;
        }
    }
    ll::CUDAGraphCapture capture(stream_, ordinal);
    ASSERT_TRUE(capture.beginCapture());
    cudaError_t observeStatus = cudaSuccess;
    try
    {
        program.record(stream_, generation);
        // Observe the two native leaf bodies on the same live FP32 trunk. The
        // complete post owns/reuses its rounded bank, so only leaf partials
        // are observable; admitted production mix and HC read are checked below.
        if (observeMixer)
            observeStatus = ll::test::recordDeepSeekV4HCMixerOracle(directRead, wmmaRead, mixer.data,
                directMix.data, wmmaMix.data, directParts.data, wmmaParts.data, stream_);
    }
    catch (...) { capture.endCapture(); throw; }
    ASSERT_TRUE(capture.endCapture());
    CUDA_OK(observeStatus);
    unsigned groupedNodes = 0, observerNodes = 0, selectorNodes = 0, admittedGrid = 0, selectorGrid = 0;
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
            if (std::string_view{name}.find("observeHCMixer") != std::string_view::npos) ++observerNodes;
            if (!routedFP8 && std::string_view{name}.find("selectGroupedBF16Post") != std::string_view::npos)
            {
                ++selectorNodes;
                ASSERT_NE(params.kernelParams, nullptr);
                ASSERT_NE(params.kernelParams[2], nullptr);
                std::memcpy(&selectorGrid, params.kernelParams[2], sizeof(selectorGrid));
            }
            const auto entry = routedFP8 ? (sharedFP8 ? "groupedFP8SharedFP8Post" : "groupedFP8Post")
                : (sharedFP8 ? "groupedBF16SharedFP8Post" : "groupedBF16Post");
            if (std::string_view{name}.find(entry) == std::string_view::npos) continue;
            ++groupedNodes;
            ASSERT_EQ(params.blockDim.x, routedFP8 ? kGroupedFP8Threads : kGroupedBF16PostThreads);
            if (!routedFP8)
            {
                // Counted capture records a placeholder grid of one. Work argument 1
                // is the sealed maximumGrid, also supplied to the production selector.
                ASSERT_NE(params.kernelParams, nullptr);
                ASSERT_NE(params.kernelParams[1], nullptr);
                // The runtime owns the returned pointer array and its pointees.
                // Copy now, before another GetParams call, recursion or graph mutation.
                std::memcpy(&admittedGrid, params.kernelParams[1], sizeof(admittedGrid));
                ASSERT_GT(admittedGrid, 0u);
            }
            cudaFuncAttributes attributes{};
            CUDA_OK(cudaFuncGetAttributes(&attributes, params.func));
            ASSERT_EQ(attributes.localSizeBytes, 0u);
        }
    };
    ASSERT_NO_FATAL_FAILURE(inspect(inspect, capture.graph()));
    ASSERT_EQ(groupedNodes, 1u);
    ASSERT_EQ(observerNodes, observeMixer ? 2u : 0u);
    if (!routedFP8)
    {
        ASSERT_EQ(selectorNodes, 1u);
        ASSERT_EQ(selectorGrid, admittedGrid);
    }
    ASSERT_TRUE(capture.instantiate());

    namespace transition_tape = ll::test::grouped_transition;
    static_assert(capacity == transition_tape::capacity && hidden == transition_tape::hidden &&
        experts == transition_tape::experts && topK == transition_tape::topK &&
        kGroupedBF16PostThreads == transition_tape::threads);
    const bool transitionCovered = !routedFP8 && transition_tape::supportsStride(admittedGrid);
    if (!routedFP8)
    {
        RecordProperty("GroupedBF16TransitionStride", static_cast<int>(admittedGrid));
        if (!transitionCovered)
        {
            RecordProperty("GroupedBF16TransitionCoverage", "out-of-domain");
            std::cout << "Grouped BF16 P,S,P diagnostic not covered: resident stride " << admittedGrid << '\n';
        }
    }
    for (const unsigned profile : {0u, 1u, 2u})
    {
        const bool transition = profile == 2, skew = profile == 1;
        if (transition && !transitionCovered) continue;
        std::vector<int> routes(slots);
        if (transition)
        {
            // Scatter alone saturates the captured admission bound, so the
            // selector's actual grid for both 64 and 65 is admittedGrid.
            auto tape = transition_tape::makeTape(admittedGrid);
            ASSERT_TRUE(tape.has_value()) << "No in-domain P,S,P fixture for stride " << admittedGrid;
            routes = std::move(*tape);
        }
        else
            for (int row = 0; row < capacity; ++row)
                for (int k = 0; k < topK; ++k)
                    routes[row * topK + k] = !skew ? (row * topK + k) % experts : k == 0 ? 0 :
                        1 + (row * (topK - 1) + k - 1) % (experts - 1);
        ASSERT_NO_FATAL_FAILURE(uploadInput(hash, routes));
        const auto launch = [&](int n) {
            const std::vector<int> active{n};
            ASSERT_NO_FATAL_FAILURE(uploadInput(live, active));
            const bool launched = capture.launch();
            const auto drained = cudaStreamSynchronize(stream_);
            ASSERT_TRUE(launched);
            CUDA_OK(drained);
        };
        const auto bytes = [&]<class T>(const DeviceBuffer<T> &buffer, int count) {
            const auto result = download(buffer);
            std::vector<std::byte> payload(count * sizeof(T));
            std::memcpy(payload.data(), result.data(), payload.size());
            return payload;
        };
        const auto snapshot = [&](int n) {
            return std::array{bytes(ids, n * topK), bytes(weights, n * topK), bytes(inverse, n * topK),
                bytes(normalized, n * hidden), bytes(routed, n * hidden), bytes(shared, n * hidden),
                bytes(combined, n * hidden)};
        };
        if (observeMixer && profile == 0)
        {
            const std::array observed{&directParts, &wmmaParts, &directMix, &wmmaMix, &directPost, &wmmaPost,
                &directComb, &wmmaComb, &directNorm, &wmmaNorm};
            const std::array published{&mixes, &ffnPost, &ffnComb, &normalized};
            const auto collect = [&] {
                std::vector<std::vector<std::byte>> payload;
                for (const auto *buffer : observed) payload.push_back(bytes(*buffer, buffer->count));
                if (admittedMixer)
                    for (const auto *buffer : published) payload.push_back(bytes(*buffer, buffer->count));
                return payload;
            };
            const auto compare = [&](int n, bool checkTail) {
                SCOPED_TRACE(::testing::Message() << "HC M=" << n << " sharedFP8=" << sharedFP8
                    << " admittedMixer=" << admittedMixer);
                const std::array extents{8*n*mixWidth, n*mixWidth, n*hc, n*hc*hc, n*hidden};
                for (unsigned i = 0; i < extents.size(); ++i)
                {
                    const auto actual = download(*observed[2*i]);
                    const auto oracle = download(*observed[2*i+1]);
                    for (int j = 0; j < extents[i]; ++j)
                    {
                        ASSERT_TRUE(std::isfinite(oracle[j])) << i << ':' << j;
                        ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[j]), std::bit_cast<std::uint32_t>(oracle[j]))
                            << "mixer bank " << i << " cell " << j;
                    }
                    if (checkTail)
                        for (auto j = std::size_t(extents[i]); j < oracle.size(); ++j)
                        {
                            ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[j]), 0xffffffffu) << i << ':' << j;
                            ASSERT_EQ(std::bit_cast<std::uint32_t>(oracle[j]), 0xffffffffu) << i << ':' << j;
                        }
                }
                if (admittedMixer)
                {
                    const std::array oracle{&wmmaMix, &wmmaPost, &wmmaComb, &wmmaNorm};
                    for (unsigned i = 0; i < published.size(); ++i)
                    {
                        const auto live = extents[i+1];
                        ASSERT_EQ(bytes(*published[i],live), bytes(*oracle[i],live)) << "production HC bank " << i;
                        if (checkTail)
                        {
                            const auto actual = download(*published[i]);
                            for (auto j = std::size_t(live); j < actual.size(); ++j)
                                ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[j]),0xffffffffu) << i << ':' << j;
                        }
                    }
                }
            };
            std::vector<int> tailSizes(32);
            std::iota(tailSizes.begin(), tailSizes.end(), 1);
            tailSizes.insert(tailSizes.end(), {33, 63, 65, 95, 97, 127});
            for (const auto n : tailSizes)
            {
                for (auto *buffer : observed) ASSERT_NO_FATAL_FAILURE(poison(*buffer));
                ASSERT_NO_FATAL_FAILURE(poison(trunk));
                if (admittedMixer)
                    for (auto *buffer : published) ASSERT_NO_FATAL_FAILURE(poison(*buffer));
                ASSERT_NO_FATAL_FAILURE(launch(n));
                ASSERT_NO_FATAL_FAILURE(compare(n, true));
                // The same deterministic operands must distinguish ordinary
                // ordered FP32 from the WMMA control. Shared-FP8 is run both
                // with and without admission in separate pinned processes.
                if (!admittedMixer && n == 33)
                    ASSERT_NE(bytes(mixes,n*mixWidth), bytes(wmmaMix,n*mixWidth))
                        << "mixer-off did not discriminate from the BF16 oracle";
            }
            ASSERT_NO_FATAL_FAILURE(launch(capacity));
            ASSERT_NO_FATAL_FAILURE(compare(capacity, false));
            const auto large = collect();
            ASSERT_NO_FATAL_FAILURE(launch(33));
            ASSERT_NO_FATAL_FAILURE(compare(33, false));
            const auto partial = collect();
            ASSERT_NO_FATAL_FAILURE(launch(0));
            ASSERT_TRUE(partial == collect()) << "zero replay wrote an observation bank";
            ASSERT_NO_FATAL_FAILURE(launch(capacity));
            ASSERT_NO_FATAL_FAILURE(compare(capacity, false));
            ASSERT_TRUE(large == collect()) << "large replay after partial and zero changed bytes";
        }
        // A transition snapshot is policy-local. Under admitted HC, compare
        // published live HC banks to the native WMMA leaf on each side rather
        // than requiring byte agreement with the mixer-off routed execution.
        const auto checkTransitionHC = [&](int n) {
            if (!transition || !admittedMixer) return;
            const std::array published{&mixes, &ffnPost, &ffnComb, &normalized};
            const std::array oracle{&wmmaMix, &wmmaPost, &wmmaComb, &wmmaNorm};
            const std::array extents{n * mixWidth, n * hc, n * hc * hc, n * hidden};
            for (std::size_t i = 0; i < published.size(); ++i)
                ASSERT_EQ(bytes(*published[i], extents[i]), bytes(*oracle[i], extents[i]))
                    << "transition production HC bank " << i << " live rows " << n;
        };
        std::optional<decltype(snapshot(64))> transition64;
        std::vector<std::byte> compact64, middle64;
        const auto sizes = transition ? std::vector<int>{64, 65} : std::vector<int>{1, 2, 7, 29, 63, 64, 65};
        for (const int n : sizes)
        {
            SCOPED_TRACE(::testing::Message() << "M=" << n << " profile=" << profile);
            ASSERT_NO_FATAL_FAILURE(poison(codes));
            ASSERT_NO_FATAL_FAILURE(poison(scales));
            ASSERT_NO_FATAL_FAILURE(poison(middle));
            ASSERT_NO_FATAL_FAILURE(poison(rounded));
            ASSERT_NO_FATAL_FAILURE(poison(compact));
            ASSERT_NO_FATAL_FAILURE(poison(inverse));
            ASSERT_NO_FATAL_FAILURE(poison(combined));
            ASSERT_NO_FATAL_FAILURE(launch(n));
            ASSERT_NO_FATAL_FAILURE(checkTransitionHC(n));
            const auto actualIds = download(ids), actualRouted = download(routed), actualCombined = download(combined);
            const auto actualInverse = download(inverse);
            const auto actualCompact = download(compact);
            const auto actualShared = download(shared);
            if (sharedFP8)
                ASSERT_TRUE(std::any_of(actualShared.begin(), actualShared.begin() + n * hidden,
                    [](float value) { return std::isfinite(value) && value != 0.0f; }));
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
            if (transition)
            {
                const auto actualDirectory = download(directory);
                const auto expectedDirectory = transition_tape::directory(expectedCounts);
                constexpr auto first = ll::cuda::moe::GroupedImmaDirectoryStorage::kTileOffset;
                ASSERT_EQ(actualDirectory[0], expectedDirectory.size());
                ASSERT_GE(actualDirectory.size(), first + expectedDirectory.size());
                const std::span actualTiles{actualDirectory.data() + first, expectedDirectory.size()};
                ASSERT_TRUE(std::equal(actualTiles.begin(), actualTiles.end(), expectedDirectory.begin()));
                for (const auto width : transition_tape::stripes)
                    ASSERT_EQ(transition_tape::alternates(actualTiles, expectedCounts, admittedGrid, width), n == 65);
                if (n == 64)
                    ASSERT_LE(*std::max_element(actualCounts.begin(), actualCounts.end()), 64);
            }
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
                ASSERT_TRUE(std::isfinite(actualShared[i]));
                ASSERT_EQ(actualCombined[i], actualShared[i] + sum);
                if (!sharedFP8) ASSERT_EQ(actualShared[i], 0.0f);
            }
            ASSERT_EQ(std::accumulate(expectedCounts.begin(), expectedCounts.end(), 0), n * topK);
            // Stable local ownership publishes exactly that many contiguous
            // grouped rows. Never snapshot the untouched capacity tail.
            const auto first = snapshot(n);
            const auto firstCompact = transition ? bytes(compact, n * topK * hidden) : std::vector<std::byte>{};
            const auto firstMiddle = transition ? bytes(middle, n * topK * localF) : std::vector<std::byte>{};
            if (transition && n == 64)
            {
                transition64 = first;
                compact64 = firstCompact;
                middle64 = firstMiddle;
                continue;
            }
            for (int repeat = 0; repeat < 2; ++repeat)
            {
                // Compare both sides of 65 -> 64 -> 65 to independently
                // checked shapes, without resetting captured scratch.
                ASSERT_NO_FATAL_FAILURE(launch(transition ? 64 : capacity));
                if (transition)
                {
                    ASSERT_NO_FATAL_FAILURE(checkTransitionHC(64));
                    ASSERT_TRUE(transition64.has_value());
                    ASSERT_EQ(snapshot(64), *transition64);
                    ASSERT_EQ(bytes(compact, 64 * topK * hidden), compact64);
                    ASSERT_EQ(bytes(middle, 64 * topK * localF), middle64);
                }
                ASSERT_NO_FATAL_FAILURE(launch(n));
                ASSERT_NO_FATAL_FAILURE(checkTransitionHC(n));
                ASSERT_TRUE(snapshot(n) == first) << "dirty replay " << repeat;
                if (transition)
                {
                    ASSERT_EQ(bytes(compact, n * topK * hidden), firstCompact);
                    ASSERT_EQ(bytes(middle, n * topK * localF), firstMiddle);
                }
            }
        }
        // FP8 has no transition profile. Install its nonzero operands only after
        // both original route tapes, without rebinding the captured pointers.
        if (profile == 1 && !admittedMixer)
        {
            if (routedFP8) { ASSERT_NO_FATAL_FAILURE(uploadMixerInputs()); }
            constexpr int reduction = hc * hidden;
            const auto checkOrdered = [&](int n) {
                ASSERT_NO_FATAL_FAILURE(poison(mixes));
                ASSERT_NO_FATAL_FAILURE(launch(n));
                const auto rows = download(trunk);
                const auto actual = download(mixes);
                for (int row = 0; row < n; ++row)
                    for (int column = 0; column < mixWidth; ++column)
                    {
                        const float expected = ll::test::orderedHCMixerCell(rows.data() + row * reduction,
                            mixerValues.data() + column * reduction, reduction);
                        ASSERT_TRUE(std::isfinite(expected));
                        ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[row * mixWidth + column]),
                                  std::bit_cast<std::uint32_t>(expected)) << n << ':' << row << ':' << column;
                    }
                for (std::size_t i = n * mixWidth; i < actual.size(); ++i)
                    ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[i]), 0xffffffffu) << n << ':' << i;
            };
            for (const int n : {17, 7, 0, 17})
            {
                ASSERT_NO_FATAL_FAILURE(checkOrdered(n));
            }
        }
    }
    if (transitionCovered) RecordProperty("GroupedBF16TransitionCoverage", "verified");
}
#else
// Manual filters must fail, not pass with zero executed tests. CMake does not
// register these lane names when the Hopper split implementation is absent.
TEST_F(DeepSeekV4CUDAKernels, GroupedRoutedSmallShapeReplay)
{
    FAIL() << "Grouped replay requires the CUDA 13 Hopper split build";
}
TEST_F(DeepSeekV4CUDAKernels, GroupedBF16SharedLoanReplay)
{
    FAIL() << "Grouped replay requires the CUDA 13 Hopper split build";
}
TEST_F(DeepSeekV4CUDAKernels, GroupedFP8SharedLoanReplay)
{
    FAIL() << "Grouped replay requires the CUDA 13 Hopper split build";
}
TEST_F(DeepSeekV4CUDAKernels, GroupedHCMixerAdmittedReplay)
{
    FAIL() << "Grouped replay requires the CUDA 13 Hopper split build";
}
#endif
