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
#include "DeepSeekV4CountedPreSumReplay.inc"
#include "DeepSeekV4CountedPeerReplay.inc"

TEST_F(DeepSeekV4CUDAKernels, GroupedCompensatedHCMixerAdmittedReplay)
{
    replayGroupedPost(GroupedReplay::Mixer);
}

TEST_F(DeepSeekV4CUDAKernels, CountedHCAReplay)
{
    replayGroupedPost(GroupedReplay::JoinedHCA);
}

TEST_F(DeepSeekV4CUDAKernels, CountedCSAReplay)
{
    replayGroupedPost(GroupedReplay::JoinedCSA);
}

/** @test Terminal FP32 partial vs the original five-site counted graph, including both independent Wo matrices. */
TEST_F(DeepSeekV4CUDAKernels, CountedDecodedCSAReplay)
{
    replayGroupedPost(GroupedReplay::JoinedDecoded);
}

TEST_F(DeepSeekV4CUDAKernels, CountedWindowReplay)
{
    replayGroupedPost(GroupedReplay::JoinedWindow);
}

/** @test Window attention in the transposed reader: the joined grid against the standalone reader byte for byte, both against the host. */
TEST_F(DeepSeekV4CUDAKernels, CountedTransposedWindowReplay)
{
    replayGroupedPost(GroupedReplay::TransposedWindow);
}

/** @test The grouped terminal keeps the separate projection's FP32 sum. */
TEST_F(DeepSeekV4CUDAKernels, CountedTerminalWindowReplay)
{
    replayGroupedPost(GroupedReplay::TerminalWindow);
}

TEST_F(DeepSeekV4CUDAKernels, CountedTerminalHCAReplay)
{
    replayGroupedPost(GroupedReplay::TerminalHCA);
}

/** @test Unequal whole-group shards use K16, not the 32-head transposed query reader. */
TEST_F(DeepSeekV4CUDAKernels, CountedInteriorHCAReplay)
{
    replayGroupedPost(GroupedReplay::InteriorHCA);
}

TEST_F(DeepSeekV4CUDAKernels, CountedInteriorCSAReplay)
{
    replayGroupedPost(GroupedReplay::InteriorCSA);
}

/**
 * @test A grouped layer behind a tap layer of a DSpark target: its ingress completes the preceding FFN on the BF16 trunk and
 * publishes the mean of the four finished streams for the rows that the drafter keeps. Trunk and tape against a host model.
 */
TEST_F(DeepSeekV4CUDAKernels, CountedTapedHCAReplay)
{
    replayGroupedPost(GroupedReplay::JoinedHCA, 256, WoReplay::Split, true);
}

TEST_F(DeepSeekV4CUDAKernels, CountedTapedCSAReplay)
{
    replayGroupedPost(GroupedReplay::InteriorCSA, 256, WoReplay::Split, true);
}

/** @test FP32-trunk pre-sums paired with the mapped unweighted route-slot producer. */
TEST_F(DeepSeekV4CUDAKernels, CountedExactWindowReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayGroupedPost(GroupedReplay::ExactWindow, 1));
    replayGroupedPost(GroupedReplay::ExactWindow);
}

/** @test Non-release K320 attention, split and original projections, and a 32x64 top-257 index. */
TEST_F(DeepSeekV4CUDAKernels, CountedVariableWindowReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayGroupedPost(GroupedReplay::VariableWindow, 7));
    replayGroupedPost(GroupedReplay::VariableWindow, 7, WoReplay::NativeDirect);
}

TEST_F(DeepSeekV4CUDAKernels, CountedVariableHCAReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayGroupedPost(GroupedReplay::VariableHCA, 16));
    replayGroupedPost(GroupedReplay::VariableHCA, 16, WoReplay::NativeQ8);
}

TEST_F(DeepSeekV4CUDAKernels, CountedVariableCSAReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayGroupedPost(GroupedReplay::VariableCSA, 13));
    replayGroupedPost(GroupedReplay::VariableCSA, 13, WoReplay::NativeDirect);
}

TEST_F(DeepSeekV4CUDAKernels, CountedExactHCAReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayGroupedPost(GroupedReplay::ExactHCA, 16));
    replayGroupedPost(GroupedReplay::ExactHCA);
}

TEST_F(DeepSeekV4CUDAKernels, CountedExactCSAReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayGroupedPost(GroupedReplay::ExactCSA, 7));
    replayGroupedPost(GroupedReplay::ExactCSA);
}

/** @test Native HC uses a live K32 grid even when the mixer has no BF16 plane. */
TEST_F(DeepSeekV4CUDAKernels, CountedGeneralWindowReplay)
{
    replayGroupedPost(GroupedReplay::GeneralWindow, 7);
}

/** @test Source IQ tables survive the link boundary and repeated decoded-pool retirement. */
TEST_F(DeepSeekV4CUDAKernels, CountedGeneralHCAReplay)
{
    replayGroupedPost(GroupedReplay::GeneralHCA);
}

/** @test A floating raw projection shares the general ingress ring with bounded MXFP4 score passes. */
TEST_F(DeepSeekV4CUDAKernels, CountedGeneralCSAReplay)
{
    replayGroupedPost(GroupedReplay::GeneralCSA, 7);
}

/** @test Exercise both compiled Wo-A readers and both ingress rosters per key source. */
TEST_F(DeepSeekV4CUDAKernels, CountedNativeWoWindowReplay)
{
    for (auto scenario : {GroupedReplay::ExactWindow, GroupedReplay::GeneralWindow})
        for (auto wo : {WoReplay::NativeDirect, WoReplay::NativeQ8})
            ASSERT_NO_FATAL_FAILURE(replayGroupedPost(scenario, 7, wo));
}

TEST_F(DeepSeekV4CUDAKernels, CountedNativeWoHCAReplay)
{
    for (auto scenario : {GroupedReplay::ExactHCA, GroupedReplay::GeneralHCA})
        for (auto wo : {WoReplay::NativeDirect, WoReplay::NativeQ8})
            ASSERT_NO_FATAL_FAILURE(replayGroupedPost(scenario, 16, wo));
}

TEST_F(DeepSeekV4CUDAKernels, CountedNativeWoCSAReplay)
{
    for (auto scenario : {GroupedReplay::ExactCSA, GroupedReplay::GeneralCSA})
        for (auto wo : {WoReplay::NativeDirect, WoReplay::NativeQ8})
            ASSERT_NO_FATAL_FAILURE(replayGroupedPost(scenario, 7, wo));
}

/** @test FP32 Wo partials do not change the grouped residual or final trunk policy. */
TEST_F(DeepSeekV4CUDAKernels, CountedGroupedWoWindowReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayGroupedPost(GroupedReplay::JoinedWindow, 256, WoReplay::NativeDirect));
    replayGroupedPost(GroupedReplay::TerminalWindow, 256, WoReplay::NativeQ8);
}

TEST_F(DeepSeekV4CUDAKernels, CountedGroupedWoHCAReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayGroupedPost(GroupedReplay::JoinedHCA, 256, WoReplay::NativeDirect));
    replayGroupedPost(GroupedReplay::TerminalHCA, 256, WoReplay::NativeQ8);
}

TEST_F(DeepSeekV4CUDAKernels, CountedGroupedWoCSAReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayGroupedPost(GroupedReplay::JoinedCSA, 256, WoReplay::NativeDirect));
    replayGroupedPost(GroupedReplay::JoinedDecoded, 256, WoReplay::NativeQ8);
}

/** @test The exact verifier leaves CPU-owned routes to the cohort and publishes raw fragments for its own. */
TEST_F(DeepSeekV4CUDAKernels, MappedVerifierPostReplay)
{
    replayGroupedPost(GroupedReplay::MappedVerifier, 6);
}

void DeepSeekV4CUDAKernels::replayGroupedPost(GroupedReplay scenario, int capacity, WoReplay woMode, bool priorTape)
{
    namespace ll = llaminar2;
    namespace backend = ll::deepseek4::cuda;
    const bool mapped = usesExactTrunk(scenario);
    const auto routedArithmetic = mapped ? CountedRoutedArithmetic::ExactQ8 : CountedRoutedArithmetic::GroupedBF16;
    using Projection = ll::cuda::FloatingDecodeProjection;
    using Matrix = ll::DeviceNativeQuantisedMatrixDesc;
    // The FP8 TMA backing requires full 64-row capacity tiles; live rows remain ragged.
    ASSERT_TRUE(capacity == 256 || (mapped && capacity > 0 && capacity < 32));
    constexpr int hidden = 4096, localF = 1024, experts = 256, topK = 6;
    constexpr int hc = 4, mixWidth = (2 + hc) * hc;
    const int slots = capacity * topK;
    constexpr int partitions = ll::MoEProjectionNumericalContract::ordered_k_partitions;
    constexpr std::uint64_t generation = 109;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = ll::DeviceId::cuda(ordinal);
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    const int participant = peer_ ? peer_->participant : 0;
    ASSERT_EQ(ordinal, participant) << "Grouped replay must use the ordinal qualified before launch";
    ASSERT_TRUE(hardware.major == 9 && hardware.minor == 0) << "Grouped replay requires SM90";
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
    source.participant_id = participant;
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
    // Replay the pointer-free device ABI for this original TP cut. The
    // projection descriptors below point only to this fixture's local weights.
    struct RecordedFragment { ll::MoEOverlayJointRouteTarget target; std::uint32_t h, full, first, local; };
    const auto firstColumn = static_cast<std::uint32_t>(participant * localF);
    const RecordedFragment fragment{ll::MoEOverlayJointRouteTarget::fromOriginalCohort(experts, participant, 0, 0),
        hidden, 2 * localF, firstColumn, localF};
    source.intermediate_shard = std::bit_cast<ll::DeviceMoEIntermediateShardBinding>(fragment);
    ASSERT_TRUE(source.intermediate_shard.enabled());
    ASSERT_EQ(source.intermediate_shard.modelColumns(), hidden);
    ASSERT_EQ(source.intermediate_shard.intermediateColumns(), 2 * localF);
    ASSERT_EQ(source.intermediate_shard.firstIntermediateColumn(), firstColumn);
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
        ASSERT_EQ(ll::selectMoEIntermediateShardRow(source.intermediate_shard, bank, expert, participant).disposition,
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
    // than comparing trivial all-zero dots.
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
    ASSERT_NO_FATAL_FAILURE(uploadMixerInputs());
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
    DeviceBuffer<float> canonical(mapped ? compact.count : 0);
    DeviceBuffer<unsigned char> packedShared(mapped ? 0 : FP8Geometry::packedTripletBytes());
    std::shared_ptr<const ll::deepseek4::SharedFP8PreparedOwner> fp8Owner;
    if (!mapped)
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
    backend::PackedPrefillPostAttentionBinding binding{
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
    if (mapped)
    {
        // The CPU cohort reducer, not this post, owns weighting and the final
        // fold. Exercise the original local scatter with all slots CUDA-owned.
        binding.boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::MappedIntermediateShard};
        binding.routed.canonical = span(canonical);
        binding.routed.routed = {};
        binding.combined = {};
        binding.groupedBF16.reset();
    }
    if (scenario == GroupedReplay::MappedVerifier)
    {
#include "DeepSeekV4MappedVerifierReplay.inc"
        return;
    }
    if (scenario != GroupedReplay::Mixer)
    {
        if (!mapped)
        {
            // Production grouped HC consumes and updates the same pitched trunk.
            // The independent reduction fixture is dense, with no row padding.
            binding.bf16Trunk = true;
            binding.terminalTrunk = groupedTerminal(scenario);
            binding.bf16AttentionBlock = !binding.terminalTrunk && woMode == WoReplay::Split;
            std::get<backend::ReducedAttentionHCBinding>(binding.attention).trunk.trunk = trunk.data;
            if (binding.bf16AttentionBlock)
            {
                std::vector<float> packed(input.size() / 2);
                for (std::size_t i = 0; i < packed.size(); ++i)
                {
                    const auto lo = std::bit_cast<std::uint32_t>(input[2*i]) >> 16;
                    const auto hi = std::bit_cast<std::uint32_t>(input[2*i+1]) & 0xffff0000u;
                    packed[i] = std::bit_cast<float>(lo | hi);
                }
                ASSERT_NO_FATAL_FAILURE(uploadInput(reduced, packed));
            }
        }
        if (!peer_) ll::initializeCUDAHardwareMetadata();
        std::vector<int> routes(slots);
        for (int i = 0; i < slots; ++i) routes[i] = i % experts;
        ASSERT_NO_FATAL_FAILURE(uploadInput(hash, routes));
        const auto reserve = ll::NativeCoResidencyReservation::reserveProcessors(participant ? hardware.multiProcessorCount - 16u : 1u);
        const auto oraclePost = backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
            device, binding, span(rounded), generation, reserve);
        DeviceBuffer<int> visits(ll::sampling_math::kDeviceGenerationControlCount);
        binding.visit = {visits.data + GridVisit::offset(GridPhase::Prefill), 0, 1};
        const auto joinedPost = backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
            device, binding, span(rounded), generation, reserve);
        // The last layer of an ordinary prefill: its post grid counts the one row that the head reads.
        DeviceBuffer<int> keptRow(2);
        std::optional<backend::PackedPrefillPostAttentionProgram> keptPost;
        if (groupedTerminal(scenario) && woMode == WoReplay::Split && !peer_)
        {
            auto kept = binding;
            const RowExtent one{capacity, keptRow.data};
            kept.rows = ll::DeviceRowRange::deviceCounted(capacity, keptRow.data);
            std::get<backend::ReducedAttentionHCBinding>(kept.attention).trunk.extent = one;
            kept.ffnRead.extent = one;
            kept.router.tokenIDs = keptRow.data + 1;
            kept.visit.terminalRow = true;
            keptPost.emplace(backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
                device, kept, span(rounded), generation, reserve));
        }
        replayCountedPreSum(scenario, woMode, trunk, joinedPost, oraclePost, visits, binding.rows, live, ordinal, generation, priorTape,
            keptPost ? &*keptPost : nullptr, &keptRow);
        return;
    }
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
    {
        auto unsupported = binding;
        unsupported.shared->preparedFP8.reset();
        try
        {
            (void)backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
                device, unsupported, span(rounded), generation);
            FAIL() << "BF16-shared post must reject production HC mixer admission";
        }
        catch (const std::invalid_argument &e)
        {
            ASSERT_NE(std::string_view(e.what()).find("compensated HC requires grouped BF16, shared FP8"), std::string_view::npos);
        }
    }
    const auto program = backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(
        device, binding, span(rounded), generation);
    DeviceBuffer<float> directParts(8 * capacity * mixWidth), wmmaParts(directParts.count),
        directMix(mixes.count), wmmaMix(directMix.count),
        directPost(ffnPost.count), wmmaPost(directPost.count),
        directComb(ffnComb.count), wmmaComb(directComb.count),
        directNorm(normalized.count), wmmaNorm(directNorm.count);
    auto directRead = binding.ffnRead, wmmaRead = binding.ffnRead;
    directRead.mixes = directMix.data; directRead.post = directPost.data;
    directRead.comb = directComb.data; directRead.output = directNorm.data;
    wmmaRead.mixes = wmmaMix.data; wmmaRead.post = wmmaPost.data;
    wmmaRead.comb = wmmaComb.data; wmmaRead.output = wmmaNorm.data;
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
            if (std::string_view{name}.find("selectGroupedBF16Post") != std::string_view::npos)
            {
                ++selectorNodes;
                ASSERT_NE(params.kernelParams, nullptr);
                ASSERT_NE(params.kernelParams[2], nullptr);
                std::memcpy(&selectorGrid, params.kernelParams[2], sizeof(selectorGrid));
            }
            constexpr auto entry = "groupedBF16SharedFP8Post";
            if (std::string_view{name}.find(entry) == std::string_view::npos) continue;
            ++groupedNodes;
            ASSERT_EQ(params.blockDim.x, kGroupedBF16PostThreads);
            // Counted capture records a placeholder grid of one. Work argument 1
            // is the sealed maximumGrid, also supplied to the production selector.
            ASSERT_NE(params.kernelParams, nullptr);
            ASSERT_NE(params.kernelParams[1], nullptr);
            // The runtime owns the returned pointer array and its pointees.
            // Copy now, before another GetParams call, recursion or graph mutation.
            std::memcpy(&admittedGrid, params.kernelParams[1], sizeof(admittedGrid));
            ASSERT_GT(admittedGrid, 0u);
            cudaFuncAttributes attributes{};
            CUDA_OK(cudaFuncGetAttributes(&attributes, params.func));
            ASSERT_EQ(attributes.localSizeBytes, 0u);
        }
    };
    ASSERT_NO_FATAL_FAILURE(inspect(inspect, capture.graph()));
    ASSERT_EQ(groupedNodes, 1u);
    ASSERT_EQ(observerNodes, 2u);
    ASSERT_EQ(selectorNodes, 1u);
    ASSERT_EQ(selectorGrid, admittedGrid);
    ASSERT_TRUE(capture.instantiate());

    namespace transition_tape = ll::test::grouped_transition;
    ASSERT_EQ(capacity, transition_tape::capacity);
    static_assert(hidden == transition_tape::hidden &&
        experts == transition_tape::experts && topK == transition_tape::topK &&
        kGroupedBF16PostThreads == transition_tape::threads);
    const bool transitionCovered = transition_tape::supportsStride(admittedGrid);
    RecordProperty("GroupedBF16TransitionStride", static_cast<int>(admittedGrid));
    if (!transitionCovered)
    {
        RecordProperty("GroupedBF16TransitionCoverage", "out-of-domain");
        std::cout << "Grouped BF16 P,S,P diagnostic not covered: resident stride " << admittedGrid << '\n';
    }
    for (const unsigned profile : {0u, 1u, 2u})
    {
        const bool transition = profile == 2, skew = profile == 1;
        if (transition && !transitionCovered) continue;
        std::vector<int> routes(slots);
        if (transition)
        {
            // Four-column HC/fold work saturates the captured admission bound for both sides.
            ASSERT_EQ(groupedPostLiveBlocks(64, admittedGrid), admittedGrid);
            ASSERT_EQ(groupedPostLiveBlocks(65, admittedGrid), admittedGrid);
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
                bytes(rounded, n * hidden), bytes(routed, n * hidden), bytes(shared, n * hidden),
                bytes(combined, n * hidden)};
        };
        // The grouped owner publishes the once-rounded router input directly.
        // Its FP32 predecessor is not live. Compare each BF16 word to the
        // independently computed WMMA normalization, including ties to even.
        const auto checkRounded = [&](int n, bool checkTail) {
            const auto reference = download(wmmaNorm);
            const auto actual = download(rounded);
            for (int i = 0; i < n * hidden; ++i)
            {
                const auto bits = std::bit_cast<std::uint32_t>(reference[i]);
                const auto expected = static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
                if (!std::isfinite(reference[i]) || actual[i] != expected)
                    FAIL() << "normalized cell " << i << ": " << actual[i] << " != " << expected;
            }
            if (checkTail)
                ASSERT_TRUE(std::all_of(actual.begin() + n * hidden, actual.end(), [](auto v) { return v == 0xffffu; }));
        };
        if (profile == 0)
        {
            const std::array observed{&directParts, &wmmaParts, &directMix, &wmmaMix, &directPost, &wmmaPost,
                &directComb, &wmmaComb, &directNorm, &wmmaNorm};
            const std::array published{&mixes, &ffnPost, &ffnComb};
            const auto collect = [&] {
                std::vector<std::vector<std::byte>> payload;
                for (const auto *buffer : observed) payload.push_back(bytes(*buffer, buffer->count));
                for (const auto *buffer : published) payload.push_back(bytes(*buffer, buffer->count));
                payload.push_back(bytes(rounded, rounded.count));
                return payload;
            };
            const auto compare = [&](int n, bool checkTail) {
                SCOPED_TRACE(::testing::Message() << "HC M=" << n);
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
                {
                    ASSERT_NO_FATAL_FAILURE(checkRounded(n, checkTail));
                    const std::array oracle{&wmmaMix, &wmmaPost, &wmmaComb};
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
                ASSERT_NO_FATAL_FAILURE(poison(rounded));
                for (auto *buffer : published) ASSERT_NO_FATAL_FAILURE(poison(*buffer));
                ASSERT_NO_FATAL_FAILURE(launch(n));
                ASSERT_NO_FATAL_FAILURE(compare(n, true));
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
        // Compare both sides of each transition to the independent WMMA leaf.
        const auto checkTransitionHC = [&](int n) {
            if (!transition) return;
            ASSERT_NO_FATAL_FAILURE(checkRounded(n, false));
            const std::array published{&mixes, &ffnPost, &ffnComb};
            const std::array oracle{&wmmaMix, &wmmaPost, &wmmaComb};
            const std::array extents{n * mixWidth, n * hc, n * hc * hc};
            for (std::size_t i = 0; i < published.size(); ++i)
                ASSERT_EQ(bytes(*published[i], extents[i]), bytes(*oracle[i], extents[i]))
                    << "transition production HC bank " << i << " live rows " << n;
        };
        std::optional<decltype(snapshot(64))> transition64;
        std::vector<std::byte> compact64, middle64;
        // A hot expert spans one, two, then three panels and finally spills
        // into a second ticket. Check all four cases against the same directory.
        const auto sizes = transition ? std::vector<int>{64, 65} : std::vector<int>{1, 2, 7, 29, 63, 64, 65, 128, 129, 192, 193};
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
            const auto image = download(compact);
            std::vector<std::uint16_t> actualCompact(n * topK * hidden);
            std::memcpy(actualCompact.data(), image.data(), actualCompact.size() * sizeof(std::uint16_t));
            const auto actualShared = download(shared);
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
            {
                const auto actualDirectory = download(directory);
                const auto expectedDirectory = transition_tape::directory(expectedCounts);
                constexpr auto first = ll::cuda::moe::GroupedImmaDirectoryStorage::kTileOffset;
                ASSERT_EQ(actualDirectory[0], expectedDirectory.size());
                ASSERT_GE(actualDirectory.size(), first + expectedDirectory.size());
                const std::span actualTiles{actualDirectory.data() + first, expectedDirectory.size()};
                ASSERT_TRUE(std::equal(actualTiles.begin(), actualTiles.end(), expectedDirectory.begin()));
                if (transition)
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
                {
                    const auto word = actualCompact[actualInverse[(i / hidden) * topK + k] * hidden + i % hidden];
                    sum += std::bit_cast<float>(std::uint32_t{word} << 16);
                }
                ASSERT_TRUE(std::isfinite(sum));
                ASSERT_EQ(std::bit_cast<std::uint32_t>(actualRouted[i]), std::bit_cast<std::uint32_t>(sum));
                ASSERT_TRUE(std::isfinite(actualShared[i]));
                ASSERT_EQ(actualCombined[i], actualShared[i] + sum);
            }
            ASSERT_EQ(std::accumulate(expectedCounts.begin(), expectedCounts.end(), 0), n * topK);
            // Stable local ownership publishes exactly that many contiguous
            // grouped rows. Never snapshot the untouched capacity tail.
            const auto first = snapshot(n);
            const auto firstCompact = transition ? bytes(compact, n * topK * hidden / 2) : std::vector<std::byte>{};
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
                    ASSERT_EQ(bytes(compact, 64 * topK * hidden / 2), compact64);
                    ASSERT_EQ(bytes(middle, 64 * topK * localF), middle64);
                }
                ASSERT_NO_FATAL_FAILURE(launch(n));
                ASSERT_NO_FATAL_FAILURE(checkTransitionHC(n));
                ASSERT_TRUE(snapshot(n) == first) << "dirty replay " << repeat;
                if (transition)
                {
                    ASSERT_EQ(bytes(compact, n * topK * hidden / 2), firstCompact);
                    ASSERT_EQ(bytes(middle, n * topK * localF), firstMiddle);
                }
            }
        }
    }
    if (transitionCovered) RecordProperty("GroupedBF16TransitionCoverage", "verified");
}
#else
// Manual filters must fail, not pass with zero executed tests. CMake does not
// register this replay when the Hopper split implementation is absent.
TEST_F(DeepSeekV4CUDAKernels, GroupedCompensatedHCMixerAdmittedReplay)
{
    FAIL() << "Grouped replay requires the CUDA 13 Hopper split build";
}
#endif
