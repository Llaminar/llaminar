/**
 * @file DeepSeekV4HopperPostReplay.inc
 * @brief Exercise the SM90a reduced-HC owner, not the generic packed post.
 *
 * One nonzero per shared weight row makes every K128 product observable
 * without simulating tensor cores. The original standalone MoE operators
 * supply the routed oracle; the test never calls another resident fold.
 */
#if CUDART_VERSION >= 13000 && defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PackedDecodePostAttention.h"
#include "kernels/cuda/moe/CUDAMoEKernelInternal.h"

TEST_F(DeepSeekV4CUDAKernels, HopperPostReplay) { replayHopperPost(false); }
/** @test The dataflow against the same oracle, with both placement banks and a bank of its own that all launches share. */
TEST_F(DeepSeekV4CUDAKernels, PostAttentionFlowReplay) { replayHopperPost(true); }

void DeepSeekV4CUDAKernels::replayHopperPost(bool flow)
{
    namespace backend = llaminar2::deepseek4::cuda;
    using G = SharedFP8Geometry;
    using Post = backend::PackedDecodePostAttentionProgram;
    using Floating = backend::FloatingDecodeProjection;
    using Desc = llaminar2::DeviceNativeQuantisedMatrixDesc;
    using Runtime = llaminar2::DeviceMoELayerRuntime;
    using Policy = llaminar2::CUDAMoEBatchInvariantPolicy;
    constexpr int width = G::hidden, f = G::intermediate, hc = 4, mix = hc * (2 + hc);
    constexpr int gateParts = Policy::gate_up_k_partitions, downParts = Policy::down_k_partitions;
    constexpr float guard = -1799.125f, clamp = 0.125f, routeScale = 1.125f;
    constexpr std::uint64_t generation = 110;
    constexpr RowExtent extent{1, nullptr};
    const auto span = []<class T>(DeviceBuffer<T> &b) { return std::span<T>{b.data, b.count}; };
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    if (hardware.major != 9 || hardware.minor != 0) GTEST_SKIP() << "Requires the Hopper split post";
    if (flow && !decode_flow::PostAttentionSchedule::admits(decode_flow::kResidents * unsigned(hardware.multiProcessorCount)))
        GTEST_SKIP() << "The dataflow needs more SMs than this device has";
    llaminar2::initializeCUDAHardwareMetadata();
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));

    // Uniform positive hidden and gains of at least one saturate both shared operands at
    // the clamp. Scale rows are separate from the interleaved Gate/Up bytes.
    constexpr auto paired = G::pairedGateUpPlane(), downPlane = G::weightPlane(width, f);
    DeviceBuffer<unsigned char> packed(G::packedTripletBytes());
    std::vector<unsigned char> plane(packed.count, 0);
    std::fill_n(plane.begin() + paired.codes, paired.scales, 127);
    std::fill_n(plane.begin() + paired.bytes() + downPlane.codes, downPlane.scales, 127);
    for (unsigned i = 0; i < f; ++i)
        for (bool up : {false, true})
            plane[G::pairedRow(i, up) * width + (i * 13 + up) % width] = qat::encodeE4M3(1.f);
    for (unsigned c = 0; c < width; ++c)
        plane[paired.bytes() + c * f + c % f] = qat::encodeE4M3(c % 2 ? -1.f : 1.f);
    upload(packed, plane);
    const auto owner = std::make_shared<SharedFP8PreparedOwner>(
        SharedFP8PreparedOwner{SharedFP8PreparedPlanes::fromTriplet(span(packed)), {}});
    const float activated = qat::decodeBF16(qat::encodeBF16(clamp / (1.f + std::exp(-clamp)) * clamp));
    const float scale = qat::exp2i(qat::fp8ScaleExponent(activated));
    const float sharedValue = scale * qat::decodeE4M3(qat::encodeE4M3(activated / scale));
    ASSERT_GT(sharedValue, 0.f);

    // Offset every FP32 borrow by one float. In particular a vector load
    // directly from the Gate base would be misaligned on the Down wave.
    DeviceBuffer<float> trunk(hc * width + 2), residual(hc * width), wo(width), post(hc), comb(hc * hc),
        mixer(mix * hc * width), mixes(mix), mixScale(3), base(mix), gain(width), normalized(width),
        ffnPost(hc), ffnComb(hc * hc), gateScratch(f + 2), upScratch(f + 2), shared(width + 2),
        routed(width + 2), combined(width + 2), hiddenScales(width / 32);
    DeviceBuffer<std::int8_t> hiddenCodes(width);
    upload(residual, std::vector<float>(residual.count, 1.f));
    upload(wo, std::vector<float>(width, 1.f));
    upload(post, std::vector<float>(hc, 1.f));
    upload(comb, std::vector<float>(hc * hc, 0.25f));
    upload(mixer, std::vector<float>(mixer.count, 0.f));
    upload(mixScale, std::vector<float>(3, 1.f));
    upload(base, std::vector<float>(mix, 0.f));
    // Distinct gains across every lane's 256-column stride expose a gain applied to the wrong column.
    std::vector<float> columnGain(width);
    for (unsigned c = 0; c < width; ++c) columnGain[c] = 1.f + float(c % 127u) / 2048.f;
    upload(gain, columnGain);
    const HCWriteArgs attention{extent, hc, width, wo.data, post.data, comb.data, residual.data, trunk.data + 1};
    const HCReadArgs read{.extent = extent, .hc = hc, .hidden = width, .trunk = trunk.data + 1,
        .mixes = mixes.data, .scale = mixScale.data, .base = base.data, .gain = gain.data,
        .output = normalized.data, .post = ffnPost.data, .comb = ffnComb.data};
    const HCWriteArgs terminal{extent, hc, width, combined.data + 1, ffnPost.data, ffnComb.data, trunk.data + 1, trunk.data + 1};
    const auto activation = llaminar2::ExpertSwiGLUActivationPolicy::fromOperandLimit(clamp);
    const auto &format = llaminar2::test::quantizedMoEVerifierFormat("MXFP4");
    // Each selected slot must name a distinct triplet, including the second
    // pass through the eight publisher warps. Equal weights eight slots apart
    // would hide an overwrite before a warp retires its preceding descriptor.
    constexpr int triplets = 16;
    std::vector<decltype(format.create({f, width}, 0u))> sources;
    std::vector<llaminar2::TensorBase *> views;
    for (int i = 0; i < triplets; ++i)
    {
        sources.push_back(format.create({f, width}, 9281u + 3u * i));
        sources.push_back(format.create({f, width}, 9282u + 3u * i));
        sources.push_back(format.create({width, f}, 9283u + 3u * i));
    }
    for (const auto &w : sources) views.push_back(w.get());
    auto prepared = llaminar2::test::makeGpuPreparedGemmBatch(views, device, "dsv4.qfn.decode.hopper");
    for (int topK : {6, 7, 9, 16})
    {
        if (flow && topK != 6) continue; // Admitted for 256 experts and six routes only.
        SCOPED_TRACE(topK);
        const int experts = topK == 6 ? 256 : topK == 7 ? 8 : 32;
        DeviceBuffer<float> bias(experts), logits(experts), ids(topK), weights(topK), scales(topK * f / 32),
            gatePartials(f * gateParts * topK), upPartials(f * gateParts * topK),
            downPartials(width * downParts * topK), canonical(topK * width);
        DeviceBuffer<std::uint16_t> router(experts * width);
        DeviceBuffer<std::int8_t> codes(topK * f);
        DeviceBuffer<int> owners(topK), control(topK);
        DeviceBuffer<Desc> gate(experts), up(experts), down(experts);
        DeviceBuffer<Runtime> runtime(1);
        std::vector<Runtime> initial(1);
        auto &r = initial.front();
        r.active_epoch = r.banks[0].epoch = 1;
        r.expert_count = r.banks[0].expert_count = experts;
        r.top_k = r.prefill_route_capacity = topK;
        r.route_participant_ids = owners.data;
        std::vector<Desc> g(experts), u(experts), d(experts);
        for (int i = 0; i < experts; ++i)
        {
            const int j = 3 * (i % triplets);
            ASSERT_TRUE(prepared[j].kernel->inspectPreparedNativeQuantisedMatrixDesc(g[i]));
            ASSERT_TRUE(prepared[j + 1].kernel->inspectPreparedNativeQuantisedMatrixDesc(u[i]));
            ASSERT_TRUE(prepared[j + 2].kernel->inspectPreparedNativeQuantisedMatrixDesc(d[i]));
            r.banks[0].local_compute_mask[i] = r.banks[0].resident_participant_mask[i] = 1;
            r.banks[0].experts[i] = {.gate = g[i], .up = u[i], .down = d[i], .logical_expert_id = i,
                .owner_participant = 0, .local_slot = i};
        }
        // The second placement has the same logical IDs, but a different
        // physical source for each. The oracle below always uses bank zero's
        // tables, with the permutation applied independently to its input IDs.
        r.banks[1] = r.banks[0];
        for (int i = 0; i < experts; ++i)
        {
            auto &target = r.banks[1].experts[i];
            const int next = (i + 1) % experts;
            target.gate = g[next];
            target.up = u[next];
            target.down = d[next];
        }
        upload(gate, g); upload(up, u); upload(down, d);
        upload(router, std::vector<std::uint16_t>(router.count, 0));
        const backend::FloatingDecodeSharedExpertBinding spec{
            {nullptr, f, width}, {nullptr, f, width}, {nullptr, width, f}, llaminar2::DeviceMoEWeightFormat::BF16,
            activation, span(gateScratch).subspan(1, f), span(upScratch).subspan(1, f), span(shared).subspan(1, width), owner};
        DeviceBuffer<int> visits(llaminar2::sampling_math::kDeviceGenerationControlCount);
        DeviceBuffer<std::uint8_t> bank(flow ? sizeof(decode_flow::PostAttentionBank) : 1u);
        upload(bank, std::vector<std::uint8_t>(bank.count, 0u));
        const backend::PackedDecodePostAttentionBinding binding{
            .attention = backend::ReducedAttentionHCBinding{attention, {}, {}},
            .ffnMix = {Floating{Floating::Encoding::FP32, mixer.data, mix, hc * width}, mixes.data, mix},
            .ffnRead = read,
            .router = {.gate = span(router), .experts = experts, .topK = topK, .selectionBias = bias.data,
                .routeScale = routeScale, .logits = span(logits), .ids = span(ids), .weights = span(weights)},
            .runtime = runtime.data, .localOwnership = llaminar2::RoutedExpertRowExecutionPolicy::FullyReplicatedLocal,
            .demand = backend::DecodeDemandPublication::OriginalDeviceLedger,
            .hiddenCodes = span(hiddenCodes), .hiddenScales = span(hiddenScales),
            .routedScratch = backend::PackedDecodeExpertWorkspace{span(codes), span(scales), f, activation},
            .shared = spec, .routed = span(routed).subspan(1, width), .combined = span(combined).subspan(1, width),
            .terminal = terminal, .boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::CompleteReplica},
            .visit = {visits.data + GridVisit::offset(GridPhase::Decode), 0, 1},
            .flow = flow ? reinterpret_cast<decode_flow::PostAttentionBank *>(bank.data) : nullptr};
        auto bad = binding;
        std::get<backend::FloatingDecodeSharedExpertBinding>(*bad.shared).upScratch = span(gateScratch).subspan(2, f);
        EXPECT_THROW(Post::prepare(device, bad, generation), std::invalid_argument);
        bad = binding;
        bad.terminal.output = trunk.data + 2;
        EXPECT_THROW(Post::prepare(device, bad, generation), std::invalid_argument);
        const auto program = Post::prepare(device, binding, generation, llaminar2::NativeCoResidencyReservation::reserveProcessors(flow ? 0u : 1u));
        EXPECT_THROW(program.record(stream_, generation + 1), std::logic_error);
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        program.record(stream_, generation);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_EQ(graph.computeNodeCount(), 1u);
        std::size_t count = 0;
        CUDA_OK(cudaGraphGetNodes(graph.graph(), nullptr, &count));
        ASSERT_EQ(count, 1u);
        cudaGraphNode_t leaf{};
        CUDA_OK(cudaGraphGetNodes(graph.graph(), &leaf, &count));
        cudaKernelNodeParams params{};
        CUDA_OK(cudaGraphKernelNodeGetParams(leaf, &params));
        cudaKernelNodeAttrValue cooperative{};
        CUDA_OK(cudaGraphKernelNodeGetAttribute(leaf, cudaKernelNodeAttributeCooperative, &cooperative));
        ASSERT_EQ(cooperative.cooperative, 1);
        ASSERT_EQ(params.blockDim.x, 256u);
        ASSERT_EQ(params.sharedMemBytes, 0u);
        int resident = 0;
        CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, params.func, 256, 0));
        ASSERT_GE(resident, 2);
        ASSERT_EQ(params.gridDim.x, flow ? decode_flow::PostAttentionSchedule::kGrid : std::min(258u, unsigned(resident * (hardware.multiProcessorCount - 1))));
        ASSERT_TRUE(graph.instantiate());
        std::vector<float> first;
        // The middle requests select the same IDs from different banks.
        // Reuse the captured graph and finish on the original placement.
        for (int direction : {1, -1, 0, 1})
        {
            SCOPED_TRACE(direction);
            r.active_bank = direction < 0 ? 1u : 0u;
            r.banks[r.active_bank].epoch = ++r.active_epoch;
            std::vector<float> scores(experts);
            for (int e = 0; e < experts; ++e) scores[e] = direction * e * 0.125f;
            upload(bias, scores);
            upload(runtime, initial);
            upload(owners, std::vector<int>(topK, -919));
            for (auto *b : {&trunk, &mixes, &normalized, &ffnPost, &ffnComb, &gateScratch, &upScratch,
                            &shared, &routed, &combined, &scales, &hiddenScales, &logits, &ids, &weights})
                upload(*b, std::vector<float>(b->count, guard));
            for (auto *b : {&codes, &hiddenCodes}) upload(*b, std::vector<std::int8_t>(b->count, -128));
            seedDecodePost(visits);
            ASSERT_TRUE(graph.launch());
            observedGrids(visits, GridPhase::Decode, 1);
            const auto selected = download(ids), actual = download(routed), total = download(combined);
            const auto output = download(trunk), common = download(shared), x = download(normalized);
            for (auto *b : {&gateScratch, &upScratch, &shared, &routed, &combined, &trunk})
            {
                const auto values = download(*b);
                ASSERT_EQ(values.front(), guard);
                ASSERT_EQ(values.back(), guard);
            }
            const auto ledger = download(runtime);
            const auto probabilities = download(weights);
            const int begin = direction > 0 ? experts - topK : 0;
            std::vector<int> oracleIds(topK);
            for (int i = 0; i < topK; ++i)
            {
                ASSERT_EQ(selected[i], begin + i);
                ASSERT_EQ(ledger.front().topk_expert_ids[i], begin + i);
                ASSERT_EQ(qat::bitsOf(ledger.front().topk_weights[i]), qat::bitsOf(probabilities[i]));
                oracleIds[i] = (begin + i + int(r.active_bank)) % experts;
            }
            for (int i = 0; i < experts; ++i)
            {
                const unsigned expected = i >= begin && i < begin + topK;
                ASSERT_EQ(ledger.front().decode_histogram[i], expected);
                ASSERT_EQ(ledger.front().decode_local_histogram[i], expected);
            }
            ASSERT_EQ(download(owners), std::vector<int>(topK, 0));
            ASSERT_TRUE(std::all_of(x.begin(), x.end(), [](float v) { return v > 0.9f && v < 1.1f; }));
            for (unsigned c = 0; c < width; ++c)
                ASSERT_EQ(qat::bitsOf(x[c]), qat::bitsOf(x[0] * columnGain[c])) << c; // columnGain[0] is one
            upload(control, oracleIds);
            ASSERT_TRUE(cudaMoE_grouped_gate_up_native_quantised_decode_table_kpart(normalized.data,
                gate.data, up.data, control.data, nullptr, nullptr, hiddenCodes.data, hiddenScales.data, true,
                gatePartials.data, upPartials.data, topK, f, width, experts, g.front().codebook_id, gateParts,
                ordinal, stream_, {codes.data, scales.data, clamp}));
            ASSERT_TRUE(cudaMoE_grouped_swiglu_down_native_quantised_decode_table_kpart(nullptr, nullptr,
                down.data, control.data, weights.data, codes.data, scales.data, downPartials.data, nullptr, canonical.data,
                topK, width, f, experts, d.front().codebook_id, downParts, ordinal, stream_,
                llaminar2::CUDAMoEDecodeDownInput::PublishedSwiGLU, clamp));
            const auto rows = download(canonical);
            for (int c = 0; c < width; ++c)
            {
                const float sum = llaminar2::device_ordered_route_fold::sum(rows.data() + c, width, topK);
                ASSERT_EQ(common[c + 1], c % 2 ? -sharedValue : sharedValue);
                ASSERT_EQ(qat::bitsOf(actual[c + 1]), qat::bitsOf(sum));
                ASSERT_EQ(qat::bitsOf(total[c + 1]), qat::bitsOf(common[c + 1] + sum));
            }
            if (first.empty()) first = output;
            else if (direction == 1) ASSERT_EQ(std::memcmp(first.data(), output.data(), output.size() * sizeof(float)), 0);
        }
        if (flow)
        {
            std::uint32_t launches = 0;
            std::memcpy(&launches, download(bank).data() + offsetof(decode_flow::PostAttentionBank, signals) + offsetof(decode_flow::Signals, launches), 4u);
            ASSERT_EQ(launches, 4u) << "every launch must close its own number";
        }
    }
}
#endif
