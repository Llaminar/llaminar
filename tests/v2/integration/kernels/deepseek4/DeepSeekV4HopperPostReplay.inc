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
#include <chrono>
#include <cstdio>
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PackedDecodePostAttention.h"
#include "kernels/cuda/moe/CUDAMoEKernelInternal.h"
#include "kernels/common/MoEIntermediateShardRowExecution.h"

TEST_F(DeepSeekV4CUDAKernels, HopperPostReplay) { replayHopperPost(false); }
/** @test The dataflow against the same oracle, with both placement banks and a bank of its own that all launches share. */
TEST_F(DeepSeekV4CUDAKernels, PostAttentionFlowReplay) { replayHopperPost(true); }

/**
 * @test Dense random operands in every role: the dataflow must repeat each word that the program with phases writes.
 *
 * The replay above makes single products observable and compares them with the original operators, but its mixers and router rows are zero. Here the
 * hidden row, the choice of the experts and all products depend on every input. Both forms of the FFN output are used: complete streams on one card, and
 * a local shard whose attention output and FFN output are summed with another card inside the kernel.
 */
TEST_F(DeepSeekV4CUDAKernels, PostAttentionFlowEqualsPhases)
{
    namespace backend = llaminar2::deepseek4::cuda;
    using G = SharedFP8Geometry;
    using Post = backend::PackedDecodePostAttentionProgram;
    using Floating = backend::FloatingDecodeProjection;
    using Desc = llaminar2::DeviceNativeQuantisedMatrixDesc;
    using Runtime = llaminar2::DeviceMoELayerRuntime;
    constexpr int width = G::hidden, f = G::intermediate, hc = 4, mix = hc * (2 + hc), experts = 256, topK = 6, matrices = 8;
    constexpr float limit = 10.f, poison = -1799.125f;
    constexpr std::uint64_t generation = 111;
    constexpr RowExtent extent{1, nullptr};
    const auto span = []<class T>(DeviceBuffer<T> &b) { return std::span<T>{b.data, b.count}; };
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    if (hardware.major != 9 || hardware.minor != 0) GTEST_SKIP() << "Requires the Hopper split post";
    if (!decode_flow::PostAttentionSchedule::admits(decode_flow::kResidents * unsigned(hardware.multiProcessorCount)))
        GTEST_SKIP() << "The dataflow needs more SMs than this device has";
    llaminar2::initializeCUDAHardwareMetadata();
    const auto device = llaminar2::DeviceId::cuda(ordinal);

    std::mt19937 random(8101);
    // Shared expert: any E4M3 code except NaN, neighbouring blocks with different factors.
    constexpr auto paired = G::pairedGateUpPlane(), downPlane = G::weightPlane(width, f);
    DeviceBuffer<unsigned char> packed(G::packedTripletBytes());
    {
        std::vector<unsigned char> plane(packed.count);
        for (auto &code : plane)
        {
            code = static_cast<unsigned char>(random());
            if ((code & 127u) == 127u) --code;
        }
        const auto factors = [&](std::size_t at, std::size_t count) {
            for (std::size_t i = 0; i < count; ++i) plane[at + i] = static_cast<unsigned char>(114u + random() % 4u);
        };
        factors(paired.codes, paired.scales);
        factors(paired.bytes() + downPlane.codes, downPlane.scales);
        upload(packed, plane);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    const auto owner = std::make_shared<SharedFP8PreparedOwner>(SharedFP8PreparedOwner{SharedFP8PreparedPlanes::fromTriplet(span(packed)), {}});
    // Routed experts: raw MXFP4 planes. Every sixteen bytes hold 32 inputs of one column, and one exponent belongs to them.
    constexpr std::size_t payloadBytes = std::size_t(width) * f / 2u, exponentBytes = std::size_t(width) * f / 32u;
    DeviceBuffer<std::uint8_t> payload(payloadBytes * 3u * matrices), exponents(exponentBytes * 3u * matrices);
    {
        std::vector<std::uint8_t> nibbles(payload.count), scales(exponents.count);
        for (auto &v : nibbles) v = static_cast<std::uint8_t>(random());
        for (auto &v : scales) v = static_cast<std::uint8_t>(119u + random() % 4u);
        upload(payload, nibbles);
        upload(exponents, scales);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    const auto matrix = [&](int expert, int role) {
        const std::size_t at = 3u * unsigned(expert % matrices) + unsigned(role);
        Desc d{};
        d.payload = payload.data + at * payloadBytes;
        d.scales = exponents.data + at * exponentBytes;
        d.n = role == 2 ? width : f;
        d.k = role == 2 ? f : width;
        d.blocks_per_row = static_cast<std::uint32_t>(d.k) / 32u;
        d.codebook_id = llaminar2::kNativeQuantisedMXFP4Codebook;
        d.allocation_payload_bytes_per_block = 16;
        return d;
    };

    DeviceBuffer<float> trunk(hc * width), residual(hc * width), wo(width), post(hc), comb(hc * hc), mixer(mix * hc * width), mixes(mix), mixScale(3), base(mix),
        gain(width), normalized(width), ffnPost(hc), ffnComb(hc * hc), gateScratch(f), upScratch(f), shared(width), routed(width), combined(width),
        hiddenScales(width / 32), bias(experts), logits(experts), ids(topK), weights(topK), scales(topK * f / 32);
    DeviceBuffer<std::int8_t> hiddenCodes(width), codes(topK * f);
    DeviceBuffer<std::uint16_t> router(experts * width);
    DeviceBuffer<int> owners(topK), visits(llaminar2::sampling_math::kDeviceGenerationControlCount);
    DeviceBuffer<Runtime> runtime(1);
    DeviceBuffer<std::uint8_t> bank(sizeof(decode_flow::PostAttentionBank));
    upload(residual, randomVector(residual.count, 8102, 0.7f));
    upload(mixer, randomVector(mixer.count, 8103, 0.01f));
    upload(mixScale, std::vector<float>{0.7f, 1.3f, 0.9f});
    upload(base, randomVector(mix, 8104, 0.5f));
    upload(gain, randomVector(width, 8105, 1.f));
    auto positive = randomVector(hc * hc + hc, 8106, 0.2f);
    for (auto &v : positive) v = std::fabs(v) + 0.05f;
    upload(comb, std::vector<float>(positive.begin(), positive.begin() + hc * hc));
    upload(post, std::vector<float>(positive.begin() + hc * hc, positive.end()));
    {
        const auto rows = randomVector(router.count, 8107, 0.02f);
        std::vector<std::uint16_t> gate(rows.size());
        std::transform(rows.begin(), rows.end(), gate.begin(), [](float v) { return qat::encodeBF16(v); });
        upload(router, gate);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    std::vector<Runtime> initial(1);
    Runtime complete{};
    complete.active_epoch = complete.banks[0].epoch = 1;
    complete.expert_count = complete.banks[0].expert_count = experts;
    complete.top_k = complete.prefill_route_capacity = topK;
    complete.route_participant_ids = owners.data;
    for (int i = 0; i < experts; ++i)
    {
        complete.banks[0].local_compute_mask[i] = complete.banks[0].resident_participant_mask[i] = 1;
        complete.banks[0].experts[i] = {.gate = matrix(i, 0), .up = matrix(i, 1), .down = matrix(i, 2), .logical_expert_id = i, .owner_participant = 0, .local_slot = i};
    }
    complete.banks[1] = complete.banks[0];
    for (int i = 0; i < experts; ++i)
    {
        auto &moved = complete.banks[1].experts[i];
        moved.gate = matrix(i + 3, 0);
        moved.up = matrix(i + 3, 1);
        moved.down = matrix(i + 3, 2);
    }

    // The first layers of the model do not rank their experts. The input token names them.
    constexpr int vocabulary = 97;
    DeviceBuffer<std::int32_t> table(vocabulary * topK), token(1);
    {
        std::vector<std::int32_t> names(table.count);
        for (int t = 0; t < vocabulary; ++t)
            for (int k = 0; k < topK; ++k) names[t * topK + k] = (t * 29 + k * 43) % experts;
        upload(table, names);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }

    for (const bool shard : {false, true})
    for (const bool hashed : {false, true})
    {
        SCOPED_TRACE(shard);
        SCOPED_TRACE(hashed);
        auto &r = initial.front();
        r = complete;
        if (shard)
        {
            // Second member of an original pair that splits every expert along its intermediate width.
            struct Fragment
            {
                llaminar2::MoEOverlayJointRouteTarget target;
                std::uint32_t hidden, full, first, columns;
            };
            const Fragment fragment{llaminar2::MoEOverlayJointRouteTarget::fromOriginalCohort(experts, 1, 0, 0), unsigned(width), 2u * f, f, f};
            r.intermediate_shard = std::bit_cast<llaminar2::DeviceMoEIntermediateShardBinding>(fragment);
            r.participant_id = 1;
            r.participant_count = 2;
            for (auto &placement : r.banks)
                for (int i = 0; i < experts; ++i)
                {
                    using Flags = llaminar2::DeviceMoEExpertFlags;
                    placement.resident_participant_mask[i] = 0;
                    placement.overlay_route_participant[i] = fragment.target.cohortTarget();
                    auto &expert = placement.experts[i];
                    expert.owner_participant = -1;
                    expert.projection_set = llaminar2::DeviceMoEProjectionSet::IntermediateShard;
                    expert.flags = llaminar2::toMoEExpertFlags(Flags::Valid | Flags::Resident | Flags::LocalCompute);
                    ASSERT_EQ(llaminar2::selectMoEIntermediateShardRow(r.intermediate_shard, placement, i, 1).disposition,
                        llaminar2::MoEIntermediateShardRowDisposition::Local);
                }
        }
        std::optional<ScriptedPeer> peer;
        if (shard) peer.emplace(1, stream_);
        const HCWriteArgs attention{extent, hc, width, wo.data, post.data, comb.data, residual.data, trunk.data};
        const HCReadArgs read{.extent = extent, .hc = hc, .hidden = width, .trunk = trunk.data, .mixes = mixes.data, .scale = mixScale.data,
            .base = base.data, .gain = gain.data, .output = normalized.data, .post = ffnPost.data, .comb = ffnComb.data};
        const auto activation = llaminar2::ExpertSwiGLUActivationPolicy::fromOperandLimit(limit);
        const auto bind = [&](bool flow) {
            const backend::FloatingDecodeSharedExpertBinding spec{{nullptr, f, width}, {nullptr, f, width}, {nullptr, width, f},
                llaminar2::DeviceMoEWeightFormat::BF16, activation, span(gateScratch), span(upScratch), span(shared), owner};
            backend::ReducedAttentionHCBinding reduced{attention, {}, {}};
            if (flow && peer) reduced.sum = peer->binding();
            HCWriteArgs terminal{extent, hc, width, combined.data, ffnPost.data, ffnComb.data, trunk.data, trunk.data};
            if (shard) terminal = HCWriteArgs{.extent = extent, .hc = hc, .hidden = width};
            backend::PackedDecodePostAttentionBinding b{
                .attention = reduced,
                .ffnMix = {Floating{Floating::Encoding::FP32, mixer.data, mix, hc * width}, mixes.data, mix},
                .ffnRead = read,
                .router = {.gate = span(router), .experts = experts, .topK = topK, .selectionBias = bias.data,
                    .hashTable = hashed ? table.data : nullptr, .tokenIDs = hashed ? token.data : nullptr, .hashVocabulary = hashed ? vocabulary : 0,
                    .routeScale = 1.125f, .logits = span(logits), .ids = span(ids), .weights = span(weights)},
                .runtime = runtime.data,
                .localOwnership = shard ? llaminar2::RoutedExpertRowExecutionPolicy::IntermediateShardLocal
                                        : llaminar2::RoutedExpertRowExecutionPolicy::FullyReplicatedLocal,
                .demand = shard ? backend::DecodeDemandPublication::None : backend::DecodeDemandPublication::OriginalDeviceLedger,
                .hiddenCodes = span(hiddenCodes), .hiddenScales = span(hiddenScales),
                .routedScratch = backend::PackedDecodeExpertWorkspace{span(codes), span(scales), f, activation},
                .shared = spec, .routed = span(routed), .combined = span(combined), .terminal = terminal,
                .boundary = backend::DeviceOnlyPostAttention{shard ? backend::NativePrefillLocalOwnership::LocalIntermediateShard
                                                                   : backend::NativePrefillLocalOwnership::CompleteReplica},
                .visit = {visits.data + GridVisit::offset(GridPhase::Decode), 0, 1},
                .flow = flow ? reinterpret_cast<decode_flow::PostAttentionBank *>(bank.data) : nullptr};
            if (flow && peer) b.ffnSum = peer->binding();
            return Post::prepare(device, b, generation);
        };
        const std::array programs{bind(false), bind(true)};
        // The launch number and the tags of its packets wrap during the replay.
        std::vector<std::uint8_t> memory(bank.count, 0u);
        const std::uint32_t before = 0xfffffffdu;
        std::memcpy(memory.data() + offsetof(decode_flow::PostAttentionBank, signals) + offsetof(decode_flow::Signals, launches), &before, 4u);
        upload(bank, memory);
        for (unsigned launch = 0; launch < 4u; ++launch)
        {
            SCOPED_TRACE(launch);
            r.active_bank = launch & 1u;
            r.banks[r.active_bank].epoch = ++r.active_epoch;
            const auto own = randomVector(width, 8200 + launch, 0.4f), other = randomVector(width, 8300 + launch, 0.4f);
            const auto favour = randomVector(experts, 8400 + launch, 0.5f);
            std::vector<std::pair<const char *, std::vector<std::uint8_t>>> expected;
            for (const bool flow : {false, true})
            {
                auto block = own;
                if (peer && !flow) std::transform(other.begin(), other.end(), own.begin(), block.begin(), std::plus<float>{}); // in the order of the ranks
                upload(wo, block);
                upload(bias, favour);
                upload(token, std::vector<std::int32_t>{std::int32_t(launch * 31u % vocabulary)});
                upload(runtime, initial);
                upload(owners, std::vector<int>(topK, -919));
                for (auto *b : {&trunk, &mixes, &normalized, &ffnPost, &ffnComb, &gateScratch, &upScratch, &shared, &routed, &combined, &scales, &hiddenScales,
                                &logits, &ids, &weights})
                    upload(*b, std::vector<float>(b->count, poison));
                for (auto *b : {&codes, &hiddenCodes}) upload(*b, std::vector<std::int8_t>(b->count, -128));
                seedDecodePost(visits);
                CUDA_OK(cudaStreamSynchronize(stream_));
                if (peer && flow) peer->deliver(other);
                llaminar2::CUDAGraphCapture graph(stream_, ordinal);
                ASSERT_TRUE(graph.beginCapture());
                programs[flow].record(stream_, generation);
                ASSERT_TRUE(graph.endCapture());
                ASSERT_TRUE(graph.instantiate());
                ASSERT_TRUE(graph.launch());
                std::vector<std::pair<const char *, std::vector<std::uint8_t>>> words;
                const auto keep = [&](const char *role, const auto &buffer) {
                    const auto values = download(buffer);
                    const auto *const bytes = reinterpret_cast<const std::uint8_t *>(values.data());
                    words.emplace_back(role, std::vector<std::uint8_t>(bytes, bytes + values.size() * sizeof(values.front())));
                };
                keep("streams", trunk);
                keep("mixer results", mixes);
                keep("normalized row", normalized);
                keep("stream weights", ffnPost);
                keep("stream combination", ffnComb);
                keep("hidden codes", hiddenCodes);
                keep("hidden scales", hiddenScales);
                keep("router logits", logits);
                keep("expert ids", ids);
                keep("expert weights", weights);
                keep("placement ledger", runtime);
                keep("route owners", owners);
                keep("shared gate", gateScratch);
                keep("shared up", upScratch);
                keep("shared output", shared);
                {
                    // Scratch, whose rows lie in the order in which the dataflow found the experts, and by rank in the other program.
                    const auto cells = download(codes);
                    const auto factors = download(scales);
                    std::vector<std::vector<std::uint8_t>> rows(topK);
                    for (int slot = 0; slot < topK; ++slot)
                    {
                        const auto *const c = reinterpret_cast<const std::uint8_t *>(cells.data() + slot * f);
                        const auto *const x = reinterpret_cast<const std::uint8_t *>(factors.data() + slot * f / 32);
                        rows[slot].assign(c, c + f);
                        rows[slot].insert(rows[slot].end(), x, x + f / 32 * sizeof(float));
                    }
                    std::sort(rows.begin(), rows.end());
                    words.emplace_back("activations of the experts", std::vector<std::uint8_t>{});
                    for (const auto &row : rows) words.back().second.insert(words.back().second.end(), row.begin(), row.end());
                }
                keep("routed output", routed);
                keep("combined output", combined);
                if (peer && flow)
                {
                    ASSERT_TRUE(peer->retired());
                    ASSERT_TRUE(peer->sent(download(combined).data()));
                }
                if (!flow)
                {
                    expected = std::move(words);
                    const auto row = download(combined), hidden = download(normalized);
                    ASSERT_TRUE(std::all_of(row.begin(), row.end(), [](float v) { return std::isfinite(v) && v != poison; }));
                    ASSERT_TRUE(std::all_of(hidden.begin(), hidden.end(), [](float v) { return std::isfinite(v) && v != poison; }));
                    continue;
                }
                ASSERT_EQ(words.size(), expected.size());
                for (std::size_t i = 0; i < words.size(); ++i)
                {
                    ASSERT_EQ(words[i].second.size(), expected[i].second.size());
                    const auto [x, y] = std::mismatch(words[i].second.begin(), words[i].second.end(), expected[i].second.begin());
                    EXPECT_TRUE(x == words[i].second.end()) << words[i].first << " differs first in byte " << (x - words[i].second.begin());
                }
                if (HasFatalFailure() || HasNonfatalFailure()) return;
            }
        }
    }
}

/**
 * @test The dataflow for several rows against the one-row dataflow: every row must repeat each word that its own one-row launch writes.
 *
 * Dense random operands as above, on one card with complete streams. Rows differ in their streams, attention outputs, stream coefficients and
 * input tokens, so they choose different experts. The row counts cover one row, a partial set of stream blocks and the widest forward.
 * The experts share 32 matrices, so rows use about as many matrices together as on real text (21 of 36 at six rows), and some rows name one matrix twice.
 * The test ends with the mean time of a launch per row count. That number is a diagnostic of this build, not a Release timing.
 */
TEST_F(DeepSeekV4CUDAKernels, PostAttentionRowsFlowEqualsOneRow)
{
    namespace backend = llaminar2::deepseek4::cuda;
    using G = SharedFP8Geometry;
    using Post = backend::PackedDecodePostAttentionProgram;
    using Rows = backend::PackedDecodePostAttentionRowsProgram;
    using Floating = backend::FloatingDecodeProjection;
    using Desc = llaminar2::DeviceNativeQuantisedMatrixDesc;
    using Runtime = llaminar2::DeviceMoELayerRuntime;
    using Bank = decode_flow::PostAttentionBank;
    constexpr int width = G::hidden, f = G::intermediate, hc = 4, mix = hc * (2 + hc), experts = 256, topK = 6, matrices = 32;
    constexpr unsigned most = decode_flow::PostAttentionRowsSchedule::kMaxRows;
    constexpr float limit = 10.f, poison = -1799.125f;
    constexpr std::uint64_t generation = 112;
    constexpr RowExtent extent{1, nullptr};
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    if (hardware.major != 9 || hardware.minor != 0) GTEST_SKIP() << "Requires the Hopper split post";
    if (!decode_flow::PostAttentionRowsSchedule::admits(decode_flow::kResidents * unsigned(hardware.multiProcessorCount), most))
        GTEST_SKIP() << "The dataflow needs more SMs than this device has";
    llaminar2::initializeCUDAHardwareMetadata();
    const auto device = llaminar2::DeviceId::cuda(ordinal);

    std::mt19937 random(9101);
    constexpr auto paired = G::pairedGateUpPlane(), downPlane = G::weightPlane(width, f);
    DeviceBuffer<unsigned char> packed(G::packedTripletBytes());
    {
        std::vector<unsigned char> plane(packed.count);
        for (auto &code : plane)
        {
            code = static_cast<unsigned char>(random());
            if ((code & 127u) == 127u) --code;
        }
        const auto factors = [&](std::size_t at, std::size_t count) {
            for (std::size_t i = 0; i < count; ++i) plane[at + i] = static_cast<unsigned char>(114u + random() % 4u);
        };
        factors(paired.codes, paired.scales);
        factors(paired.bytes() + downPlane.codes, downPlane.scales);
        upload(packed, plane);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    const auto owner = std::make_shared<SharedFP8PreparedOwner>(
        SharedFP8PreparedOwner{SharedFP8PreparedPlanes::fromTriplet(std::span<unsigned char>{packed.data, packed.count}), {}});
    constexpr std::size_t payloadBytes = std::size_t(width) * f / 2u, exponentBytes = std::size_t(width) * f / 32u;
    DeviceBuffer<std::uint8_t> payload(payloadBytes * 3u * matrices), exponents(exponentBytes * 3u * matrices);
    {
        std::vector<std::uint8_t> nibbles(payload.count), scales(exponents.count);
        for (auto &v : nibbles) v = static_cast<std::uint8_t>(random());
        for (auto &v : scales) v = static_cast<std::uint8_t>(119u + random() % 4u);
        upload(payload, nibbles);
        upload(exponents, scales);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    const auto matrix = [&](int expert, int role) {
        const std::size_t at = 3u * unsigned(expert % matrices) + unsigned(role);
        Desc d{};
        d.payload = payload.data + at * payloadBytes;
        d.scales = exponents.data + at * exponentBytes;
        d.n = role == 2 ? width : f;
        d.k = role == 2 ? f : width;
        d.blocks_per_row = static_cast<std::uint32_t>(d.k) / 32u;
        d.codebook_id = llaminar2::kNativeQuantisedMXFP4Codebook;
        d.allocation_payload_bytes_per_block = 16;
        return d;
    };

    // Operands and results of all rows, row after row. The weights exist once.
    DeviceBuffer<float> trunk(most * hc * width), residual(most * hc * width), wo(most * width), post(most * hc), comb(most * hc * hc), mixer(mix * hc * width),
        mixes(most * mix), mixScale(3), base(mix), gain(width), normalized(most * width), ffnPost(most * hc), ffnComb(most * hc * hc), gateScratch(most * f),
        upScratch(most * f), shared(most * width), routed(most * width), combined(most * width), hiddenScales(most * width / 32), bias(experts),
        logits(most * experts), ids(most * topK), weights(most * topK), scales(most * topK * f / 32);
    DeviceBuffer<std::int8_t> hiddenCodes(most * width), codes(most * topK * f);
    DeviceBuffer<std::uint16_t> router(experts * width);
    DeviceBuffer<int> owners(topK), visits(llaminar2::sampling_math::kDeviceGenerationControlCount);
    DeviceBuffer<Runtime> runtime(1);
    DeviceBuffer<std::uint8_t> single(sizeof(Bank)), banks(most * sizeof(Bank));
    upload(mixer, randomVector(mixer.count, 9103, 0.01f));
    upload(mixScale, std::vector<float>{0.7f, 1.3f, 0.9f});
    upload(base, randomVector(mix, 9104, 0.5f));
    upload(gain, randomVector(width, 9105, 1.f));
    {
        const auto rows = randomVector(router.count, 9107, 0.02f);
        std::vector<std::uint16_t> gate(rows.size());
        std::transform(rows.begin(), rows.end(), gate.begin(), [](float v) { return qat::encodeBF16(v); });
        upload(router, gate);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    std::vector<Runtime> initial(1);
    auto &r = initial.front();
    r.active_epoch = r.banks[0].epoch = 1;
    r.expert_count = r.banks[0].expert_count = experts;
    r.top_k = r.prefill_route_capacity = topK;
    r.route_participant_ids = owners.data;
    for (int i = 0; i < experts; ++i)
    {
        r.banks[0].local_compute_mask[i] = r.banks[0].resident_participant_mask[i] = 1;
        r.banks[0].experts[i] = {.gate = matrix(i, 0), .up = matrix(i, 1), .down = matrix(i, 2), .logical_expert_id = i, .owner_participant = 0, .local_slot = i};
    }
    r.banks[1] = r.banks[0];
    for (int i = 0; i < experts; ++i)
    {
        auto &moved = r.banks[1].experts[i];
        moved.gate = matrix(i + 3, 0);
        moved.up = matrix(i + 3, 1);
        moved.down = matrix(i + 3, 2);
    }
    // The experts of a draft layer: a fixed table per participant with matrices cut like those of a target layer. Participant h finds its experts in
    // table h, which names the matrices of bank h above, so it must publish the bytes of the grid that finds them there.
    using Expert = llaminar2::DeviceMoEExpertDescriptor;
    DeviceBuffer<Expert> staticExperts(2 * experts);
    {
        std::vector<Expert> named(staticExperts.count);
        for (int half = 0; half < 2; ++half)
            for (int e = 0; e < experts; ++e)
                named[half * experts + e] = {.gate = matrix(e + 3 * half, 0), .up = matrix(e + 3 * half, 1), .down = matrix(e + 3 * half, 2),
                    .logical_expert_id = e, .owner_participant = 0, .local_slot = e};
        upload(staticExperts, named);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    constexpr int vocabulary = 97;
    DeviceBuffer<std::int32_t> hashes(vocabulary * topK), token(most);
    {
        std::vector<std::int32_t> names(hashes.count);
        for (int t = 0; t < vocabulary; ++t)
            for (int k = 0; k < topK; ++k) names[t * topK + k] = (t * 29 + k * 43) % experts;
        upload(hashes, names);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    const auto activation = llaminar2::ExpertSwiGLUActivationPolicy::fromOperandLimit(limit);
    const auto part = []<class T>(DeviceBuffer<T> &b, unsigned row, std::size_t count) { return std::span<T>{b.data + row * count, count}; };

    for (const bool hashed : {false, true})
    {
        SCOPED_TRACE(hashed);
        const auto bind = [&](unsigned row, Bank *bank) {
            const HCWriteArgs attention{extent, hc, width, wo.data + row * width, post.data + row * hc, comb.data + row * hc * hc,
                residual.data + row * hc * width, trunk.data + row * hc * width};
            const HCReadArgs read{.extent = extent, .hc = hc, .hidden = width, .trunk = trunk.data + row * hc * width, .mixes = mixes.data + row * mix,
                .scale = mixScale.data, .base = base.data, .gain = gain.data, .output = normalized.data + row * width, .post = ffnPost.data + row * hc,
                .comb = ffnComb.data + row * hc * hc};
            const backend::FloatingDecodeSharedExpertBinding spec{{nullptr, f, width}, {nullptr, f, width}, {nullptr, width, f},
                llaminar2::DeviceMoEWeightFormat::BF16, activation, part(gateScratch, row, f), part(upScratch, row, f), part(shared, row, width), owner};
            const HCWriteArgs terminal{extent, hc, width, combined.data + row * width, ffnPost.data + row * hc, ffnComb.data + row * hc * hc,
                trunk.data + row * hc * width, trunk.data + row * hc * width};
            return backend::PackedDecodePostAttentionBinding{
                .attention = backend::ReducedAttentionHCBinding{attention, {}, {}},
                .ffnMix = {Floating{Floating::Encoding::FP32, mixer.data, mix, hc * width}, mixes.data + row * mix, mix},
                .ffnRead = read,
                .router = {.gate = std::span<std::uint16_t>{router.data, router.count}, .experts = experts, .topK = topK, .selectionBias = bias.data,
                    .hashTable = hashed ? hashes.data : nullptr, .tokenIDs = hashed ? token.data + row : nullptr, .hashVocabulary = hashed ? vocabulary : 0,
                    .routeScale = 1.125f, .logits = part(logits, row, experts), .ids = part(ids, row, topK), .weights = part(weights, row, topK)},
                .runtime = runtime.data,
                .localOwnership = llaminar2::RoutedExpertRowExecutionPolicy::FullyReplicatedLocal,
                .demand = backend::DecodeDemandPublication::None,
                .hiddenCodes = part(hiddenCodes, row, width), .hiddenScales = part(hiddenScales, row, width / 32),
                .routedScratch = backend::PackedDecodeExpertWorkspace{part(codes, row, topK * f), part(scales, row, topK * f / 32), f, activation},
                .shared = spec, .routed = part(routed, row, width), .combined = part(combined, row, width), .terminal = terminal,
                .boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::CompleteReplica},
                .visit = {visits.data + GridVisit::offset(GridPhase::Decode), 0, 1},
                .flow = bank};
        };
        std::vector<Post> oneRow;
        for (unsigned row = 0; row < most; ++row) oneRow.push_back(Post::prepare(device, bind(row, reinterpret_cast<Bank *>(single.data)), generation));
        upload(single, std::vector<std::uint8_t>(single.count, 0u));
        for (const unsigned count : {1u, 2u, 5u, most})
        {
            SCOPED_TRACE(count);
            std::vector<backend::PackedDecodePostAttentionBinding> bindings;
            for (unsigned row = 0; row < count; ++row) bindings.push_back(bind(row, reinterpret_cast<Bank *>(banks.data) + row));
            upload(banks, std::vector<std::uint8_t>(banks.count, 0u));
            CUDA_OK(cudaStreamSynchronize(stream_));
            const auto program = Rows::prepare(device, bindings, generation);
            ASSERT_EQ(program.rows(), count);
            llaminar2::CUDAGraphCapture grouped(stream_, ordinal);
            ASSERT_TRUE(grouped.beginCapture());
            program.record(stream_, generation);
            ASSERT_TRUE(grouped.endCapture());
            ASSERT_EQ(grouped.computeNodeCount(), 1u);
            ASSERT_TRUE(grouped.instantiate());
            std::vector<std::unique_ptr<llaminar2::CUDAGraphCapture>> halves;
            for (unsigned half = 0; half < (hashed ? 0u : 2u); ++half)
            {
                auto drafted = bindings;
                for (auto &b : drafted)
                {
                    b.runtime = nullptr;
                    b.staticExperts = backend::StaticExperts{staticExperts.data + half * unsigned(experts)};
                    // Two participants sum the halves later, so neither may put its half into the streams.
                    if (count % 2u == 0u) b.terminal = HCWriteArgs{.hidden = width};
                }
                if (count == 1u)
                {
                    auto early = drafted;
                    static llaminar2::PeerPushEndpoint nobody[1];
                    early[0].ffnSum.endpoints = nobody;
                    EXPECT_THROW((void)Rows::prepare(device, early, generation), std::invalid_argument);
                }
                EXPECT_THROW((void)Post::prepare(device, drafted[0], generation).record(stream_, generation), std::logic_error);
                const auto draft = Rows::prepare(device, drafted, generation);
                halves.push_back(std::make_unique<llaminar2::CUDAGraphCapture>(stream_, ordinal));
                ASSERT_TRUE(halves.back()->beginCapture());
                draft.record(stream_, generation);
                ASSERT_TRUE(halves.back()->endCapture());
                ASSERT_EQ(halves.back()->computeNodeCount(), 1u);
                ASSERT_TRUE(halves.back()->instantiate());
            }
            for (unsigned launch = 0; launch < 3u; ++launch)
            {
                SCOPED_TRACE(launch);
                r.active_bank = launch & 1u;
                r.banks[r.active_bank].epoch = ++r.active_epoch;
                upload(residual, randomVector(residual.count, 9200 + 16 * launch + count, 0.7f));
                upload(wo, randomVector(wo.count, 9300 + 16 * launch + count, 0.4f));
                upload(bias, randomVector(experts, 9400 + launch, 0.5f));
                {
                    auto positive = randomVector(post.count + comb.count, 9500 + 16 * launch + count, 0.2f);
                    for (auto &v : positive) v = std::fabs(v) + 0.05f;
                    upload(post, std::vector<float>(positive.begin(), positive.begin() + post.count));
                    upload(comb, std::vector<float>(positive.begin() + post.count, positive.end()));
                    std::vector<std::int32_t> tokens(most);
                    for (unsigned row = 0; row < most; ++row) tokens[row] = std::int32_t((launch * 31u + row * 17u) % vocabulary);
                    upload(token, tokens);
                }
                std::vector<std::pair<const char *, std::vector<std::uint8_t>>> expected;
                enum class Run { RowByRow, Together, StaticHalf };
                for (const Run run : {Run::RowByRow, Run::Together, Run::StaticHalf})
                {
                    if (run == Run::StaticHalf && hashed) continue; // A draft layer has no hash routing.
                    SCOPED_TRACE(int(run));
                    upload(runtime, initial);
                    upload(owners, std::vector<int>(topK, -919));
                    for (auto *b : {&trunk, &mixes, &normalized, &ffnPost, &ffnComb, &gateScratch, &upScratch, &shared, &routed, &combined, &scales, &hiddenScales,
                                    &logits, &ids, &weights})
                        upload(*b, std::vector<float>(b->count, poison));
                    for (auto *b : {&codes, &hiddenCodes}) upload(*b, std::vector<std::int8_t>(b->count, -128));
                    seedDecodePost(visits);
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    if (run == Run::Together) ASSERT_TRUE(grouped.launch());
                    else if (run == Run::StaticHalf) ASSERT_TRUE(halves[r.active_bank]->launch());
                    else
                        for (unsigned row = 0; row < count; ++row)
                        {
                            llaminar2::CUDAGraphCapture graph(stream_, ordinal);
                            ASSERT_TRUE(graph.beginCapture());
                            oneRow[row].record(stream_, generation);
                            ASSERT_TRUE(graph.endCapture());
                            ASSERT_TRUE(graph.instantiate());
                            ASSERT_TRUE(graph.launch());
                            CUDA_OK(cudaStreamSynchronize(stream_));
                        }
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    std::vector<std::pair<const char *, std::vector<std::uint8_t>>> words;
                    const auto keep = [&](const char *role, const auto &buffer, std::size_t perRow) {
                        const auto values = download(buffer);
                        const auto *const bytes = reinterpret_cast<const std::uint8_t *>(values.data());
                        words.emplace_back(role, std::vector<std::uint8_t>(bytes, bytes + count * perRow * sizeof(values.front())));
                    };
                    keep("streams", trunk, hc * width);
                    keep("mixer results", mixes, mix);
                    keep("normalized row", normalized, width);
                    keep("stream weights", ffnPost, hc);
                    keep("stream combination", ffnComb, hc * hc);
                    keep("hidden codes", hiddenCodes, width);
                    keep("hidden scales", hiddenScales, width / 32);
                    keep("router logits", logits, experts);
                    keep("expert ids", ids, topK);
                    keep("expert weights", weights, topK);
                    keep("shared gate", gateScratch, f);
                    keep("shared up", upScratch, f);
                    keep("shared output", shared, width);
                    keep("activations of the experts", codes, topK * f);
                    keep("factors of the experts", scales, topK * f / 32);
                    keep("routed output", routed, width);
                    keep("combined output", combined, width);
                    if (run == Run::RowByRow)
                    {
                        expected = std::move(words);
                        const auto row = download(combined);
                        ASSERT_TRUE(std::all_of(row.begin(), row.begin() + count * width, [](float v) { return std::isfinite(v) && v != poison; }));
                        if (count > 1u) ASSERT_NE(std::memcmp(row.data(), row.data() + width, width * sizeof(float)), 0) << "the rows must differ";
                        continue;
                    }
                    ASSERT_EQ(words.size(), expected.size());
                    if (run == Run::StaticHalf && count % 2u == 0u)
                    {
                        // The streams hold the update of the attention and nothing else.
                        const auto x = download(residual), value = download(wo), p = download(post), c = download(comb);
                        std::vector<float> streams(std::size_t(count) * hc * width);
                        for (unsigned row = 0; row < count; ++row)
                            for (int k = 0; k < hc; ++k)
                                for (int column = 0; column < width; ++column)
                                {
                                    float y = p[row * hc + k] * value[row * width + column];
                                    for (int i = 0; i < hc; ++i) y = std::fma(c[row * hc * hc + i * hc + k], x[(row * hc + i) * width + column], y);
                                    streams[(row * hc + k) * width + column] = y;
                                }
                        ASSERT_STREQ(expected[0].first, "streams");
                        ASSERT_EQ(expected[0].second.size(), streams.size() * sizeof(float));
                        std::memcpy(expected[0].second.data(), streams.data(), expected[0].second.size());
                    }
                    for (std::size_t i = 0; i < words.size(); ++i)
                    {
                        ASSERT_EQ(words[i].second.size(), expected[i].second.size());
                        const auto [x, y] = std::mismatch(words[i].second.begin(), words[i].second.end(), expected[i].second.begin());
                        EXPECT_TRUE(x == words[i].second.end()) << words[i].first << " differs first in byte " << (x - words[i].second.begin());
                    }
                    if (HasFatalFailure() || HasNonfatalFailure()) return;
                }
            }
            // Mean time of a launch with the operands of the last replay. Every launch repeats the same work.
            const auto [warm, cold] = warmAndColdMicroseconds(stream_, [&] { return grouped.launch(); });
            std::printf("POST_ROWS_FLOW rows=%u hashed=%d mean_us_per_launch=%.1f cold=%.1f\n", count, int(hashed), warm, cold);
        }
    }
}

/**
 * @test 4-CTA/SM grouped unique-expert post-attention megakernel across 4..32 target rows and 40 static draft rows:
 *       every output buffer must equal serial 1-row Post bit for bit (0 ULP), including skewed multi-row expert chunks.
 */
TEST_F(DeepSeekV4CUDAKernels, PostAttentionGroupedRowsFlowEqualsOneRow)
{
    namespace backend = llaminar2::deepseek4::cuda;
    using G = SharedFP8Geometry;
    using Post = backend::PackedDecodePostAttentionProgram;
    using Rows = backend::PackedDecodePostAttentionRowsProgram;
    using Floating = backend::FloatingDecodeProjection;
    using Desc = llaminar2::DeviceNativeQuantisedMatrixDesc;
    using Runtime = llaminar2::DeviceMoELayerRuntime;
    using Bank = decode_flow::PostAttentionBank;
    constexpr int width = G::hidden, f = G::intermediate, hc = 4, mix = hc * (2 + hc), experts = 256, topK = 6, matrices = 64;
    constexpr unsigned most = decode_flow::kMaxWideBodyRows;
    constexpr float limit = 10.f, poison = -1799.125f;
    constexpr std::uint64_t generation = 113;
    constexpr RowExtent extent{1, nullptr};
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    if (hardware.major != 9 || hardware.minor != 0) GTEST_SKIP() << "Requires the Hopper split post";
    if (!decode_flow::PostAttentionRowsSchedule::admits(decode_flow::kResidents * unsigned(hardware.multiProcessorCount), decode_flow::PostAttentionRowsSchedule::kMaxRows))
        GTEST_SKIP() << "The dataflow needs more SMs than this device has";
    llaminar2::initializeCUDAHardwareMetadata();
    const auto device = llaminar2::DeviceId::cuda(ordinal);

    std::mt19937 random(9201);
    constexpr auto paired = G::pairedGateUpPlane(), downPlane = G::weightPlane(width, f);
    DeviceBuffer<unsigned char> packed(G::packedTripletBytes());
    {
        std::vector<unsigned char> plane(packed.count);
        for (auto &code : plane)
        {
            code = static_cast<unsigned char>(random());
            if ((code & 127u) == 127u) --code;
        }
        const auto factors = [&](std::size_t at, std::size_t count) {
            for (std::size_t i = 0; i < count; ++i) plane[at + i] = static_cast<unsigned char>(114u + random() % 4u);
        };
        factors(paired.codes, paired.scales);
        factors(paired.bytes() + downPlane.codes, downPlane.scales);
        upload(packed, plane);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    const auto owner = std::make_shared<SharedFP8PreparedOwner>(
        SharedFP8PreparedOwner{SharedFP8PreparedPlanes::fromTriplet(std::span<unsigned char>{packed.data, packed.count}), {}});
    constexpr std::size_t payloadBytes = std::size_t(width) * f / 2u, exponentBytes = std::size_t(width) * f / 32u;
    DeviceBuffer<std::uint8_t> payload(payloadBytes * 3u * matrices), exponents(exponentBytes * 3u * matrices);
    {
        std::vector<std::uint8_t> nibbles(payload.count), scales(exponents.count);
        for (auto &v : nibbles) v = static_cast<std::uint8_t>(random());
        for (auto &v : scales) v = static_cast<std::uint8_t>(119u + random() % 4u);
        upload(payload, nibbles);
        upload(exponents, scales);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    const auto matrix = [&](int expert, int role) {
        const std::size_t at = 3u * unsigned(expert % matrices) + unsigned(role);
        Desc d{};
        d.payload = payload.data + at * payloadBytes;
        d.scales = exponents.data + at * exponentBytes;
        d.n = role == 2 ? width : f;
        d.k = role == 2 ? f : width;
        d.blocks_per_row = static_cast<std::uint32_t>(d.k) / 32u;
        d.codebook_id = llaminar2::kNativeQuantisedMXFP4Codebook;
        d.allocation_payload_bytes_per_block = 16;
        return d;
    };

    DeviceBuffer<float> trunk(most * hc * width), residual(most * hc * width), wo(most * width), post(most * hc), comb(most * hc * hc), mixer(mix * hc * width),
        mixes(most * mix), mixScale(3), base(mix), gain(width), normalized(most * width), ffnPost(most * hc), ffnComb(most * hc * hc), gateScratch(most * f),
        upScratch(most * f), shared(most * width), routed(most * width), combined(most * width), hiddenScales(most * width / 32), bias(experts),
        logits(most * experts), ids(most * topK), weights(most * topK), scales(most * topK * f / 32);
    DeviceBuffer<std::int8_t> hiddenCodes(most * width), codes(most * topK * f);
    DeviceBuffer<std::uint16_t> router(experts * width);
    DeviceBuffer<int> owners(topK), visits(llaminar2::sampling_math::kDeviceGenerationControlCount);
    DeviceBuffer<Runtime> runtime(1);
    DeviceBuffer<std::uint8_t> single(sizeof(Bank)), banks(most * sizeof(Bank));
    DeviceBuffer<std::uint8_t> wideTable(most * 2048u), groupedScratch(Rows::kGroupedScratchBytes);
    upload(mixer, randomVector(mixer.count, 9203, 0.01f));
    upload(mixScale, std::vector<float>{0.7f, 1.3f, 0.9f});
    upload(base, randomVector(mix, 9204, 0.5f));
    upload(gain, randomVector(width, 9205, 1.f));
    {
        const auto rows = randomVector(router.count, 9207, 0.02f);
        std::vector<std::uint16_t> gate(rows.size());
        std::transform(rows.begin(), rows.end(), gate.begin(), [](float v) { return qat::encodeBF16(v); });
        upload(router, gate);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    std::vector<Runtime> initial(1);
    auto &r = initial.front();
    r.active_epoch = r.banks[0].epoch = 1;
    r.expert_count = r.banks[0].expert_count = experts;
    r.top_k = r.prefill_route_capacity = topK;
    r.route_participant_ids = owners.data;
    for (int i = 0; i < experts; ++i)
    {
        r.banks[0].local_compute_mask[i] = r.banks[0].resident_participant_mask[i] = 1;
        r.banks[0].experts[i] = {.gate = matrix(i, 0), .up = matrix(i, 1), .down = matrix(i, 2), .logical_expert_id = i, .owner_participant = 0, .local_slot = i};
    }
    using Expert = llaminar2::DeviceMoEExpertDescriptor;
    DeviceBuffer<Expert> staticExperts(experts);
    {
        std::vector<Expert> named(experts);
        for (int e = 0; e < experts; ++e)
            named[e] = {.gate = matrix(e, 0), .up = matrix(e, 1), .down = matrix(e, 2), .logical_expert_id = e, .owner_participant = 0, .local_slot = e};
        upload(staticExperts, named);
        CUDA_OK(cudaStreamSynchronize(stream_));
    }
    const auto activation = llaminar2::ExpertSwiGLUActivationPolicy::fromOperandLimit(limit);
    const auto part = []<class T>(DeviceBuffer<T> &b, unsigned row, std::size_t count) { return std::span<T>{b.data + row * count, count}; };

    const auto bind = [&](unsigned row, Bank *bank, bool isDraft) {
        const HCWriteArgs attention{extent, hc, width, wo.data + row * width, post.data + row * hc, comb.data + row * hc * hc,
            residual.data + row * hc * width, trunk.data + row * hc * width};
        const HCReadArgs read{.extent = extent, .hc = hc, .hidden = width, .trunk = trunk.data + row * hc * width, .mixes = mixes.data + row * mix,
            .scale = mixScale.data, .base = base.data, .gain = gain.data, .output = normalized.data + row * width, .post = ffnPost.data + row * hc,
            .comb = ffnComb.data + row * hc * hc};
        const backend::FloatingDecodeSharedExpertBinding spec{{nullptr, f, width}, {nullptr, f, width}, {nullptr, width, f},
            llaminar2::DeviceMoEWeightFormat::BF16, activation, part(gateScratch, row, f), part(upScratch, row, f), part(shared, row, width), owner};
        const HCWriteArgs terminal{extent, hc, width, combined.data + row * width, ffnPost.data + row * hc, ffnComb.data + row * hc * hc,
            trunk.data + row * hc * width, trunk.data + row * hc * width};
        return backend::PackedDecodePostAttentionBinding{
            .attention = backend::ReducedAttentionHCBinding{attention, {}, {}},
            .ffnMix = {Floating{Floating::Encoding::FP32, mixer.data, mix, hc * width}, mixes.data + row * mix, mix},
            .ffnRead = read,
            .router = {.gate = std::span<std::uint16_t>{router.data, router.count}, .experts = experts, .topK = topK, .selectionBias = bias.data,
                .routeScale = 1.125f, .logits = part(logits, row, experts), .ids = part(ids, row, topK), .weights = part(weights, row, topK)},
            .runtime = isDraft ? nullptr : runtime.data,
            .localOwnership = llaminar2::RoutedExpertRowExecutionPolicy::FullyReplicatedLocal,
            .demand = backend::DecodeDemandPublication::None,
            .hiddenCodes = part(hiddenCodes, row, width), .hiddenScales = part(hiddenScales, row, width / 32),
            .routedScratch = backend::PackedDecodeExpertWorkspace{part(codes, row, topK * f), part(scales, row, topK * f / 32), f, activation},
            .shared = spec, .routed = part(routed, row, width), .combined = part(combined, row, width), .terminal = terminal,
            .boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::CompleteReplica},
            .visit = {visits.data + GridVisit::offset(GridPhase::Decode), 0, 1},
            .flow = bank,
            .staticExperts = isDraft ? std::optional<backend::StaticExperts>{backend::StaticExperts{staticExperts.data}} : std::nullopt};
    };

    std::vector<Post> oneRow;
    for (unsigned row = 0; row < most; ++row) oneRow.push_back(Post::prepare(device, bind(row, reinterpret_cast<Bank *>(single.data), false), generation));
    upload(single, std::vector<std::uint8_t>(single.count, 0u));

    for (const auto [count, isDraft] : std::array<std::pair<unsigned, bool>, 8>{{{6u, false}, {8u, false}, {16u, false}, {24u, false}, {32u, false}, {40u, true}, {48u, false}, {64u, false}}})
    {
        SCOPED_TRACE(count);
        std::vector<backend::PackedDecodePostAttentionBinding> bindings;
        for (unsigned row = 0; row < count; ++row) bindings.push_back(bind(row, reinterpret_cast<Bank *>(banks.data) + row, isDraft));
        upload(banks, std::vector<std::uint8_t>(banks.count, 0u));
        CUDA_OK(cudaStreamSynchronize(stream_));
        const auto program = Rows::prepare(device, bindings, generation, llaminar2::NativeCoResidencyReservation::none(),
            wideTable.data, wideTable.count, stream_, groupedScratch.data, Rows::groupedScratchBytes(count));
        ASSERT_EQ(program.rows(), count);
        llaminar2::CUDAGraphCapture grouped(stream_, ordinal);
        ASSERT_TRUE(grouped.beginCapture());
        program.record(stream_, generation);
        ASSERT_TRUE(grouped.endCapture());
        ASSERT_EQ(grouped.computeNodeCount(), 1u);
        ASSERT_TRUE(grouped.instantiate());

        // Skewed router bias creates realistic Zipf-like multi-row expert chunks (c=1..10+ rows/expert).
        upload(residual, randomVector(residual.count, 9600 + count, 0.7f));
        upload(wo, randomVector(wo.count, 9700 + count, 0.4f));
        {
            auto b = randomVector(experts, 9800 + count, 0.35f);
            for (int e = 0; e < 24; ++e) b[e] += 0.9f - 0.03f * float(e);
            upload(bias, b);
            auto positive = randomVector(post.count + comb.count, 9900 + count, 0.2f);
            for (auto &v : positive) v = std::fabs(v) + 0.05f;
            upload(post, std::vector<float>(positive.begin(), positive.begin() + post.count));
            upload(comb, std::vector<float>(positive.begin() + post.count, positive.end()));
        }
        std::vector<std::pair<const char *, std::vector<std::uint8_t>>> expected;
        for (const bool runGrouped : {false, true})
        {
            upload(runtime, initial);
            upload(owners, std::vector<int>(topK, -919));
            for (auto *b : {&trunk, &mixes, &normalized, &ffnPost, &ffnComb, &gateScratch, &upScratch, &shared, &routed, &combined, &scales, &hiddenScales,
                            &logits, &ids, &weights})
                upload(*b, std::vector<float>(b->count, poison));
            for (auto *b : {&codes, &hiddenCodes}) upload(*b, std::vector<std::int8_t>(b->count, -128));
            seedDecodePost(visits);
            CUDA_OK(cudaStreamSynchronize(stream_));
            if (runGrouped) ASSERT_TRUE(grouped.launch());
            else
                for (unsigned row = 0; row < count; ++row)
                {
                    llaminar2::CUDAGraphCapture graph(stream_, ordinal);
                    ASSERT_TRUE(graph.beginCapture());
                    oneRow[row].record(stream_, generation);
                    ASSERT_TRUE(graph.endCapture());
                    ASSERT_TRUE(graph.instantiate());
                    ASSERT_TRUE(graph.launch());
                    CUDA_OK(cudaStreamSynchronize(stream_));
                }
            CUDA_OK(cudaStreamSynchronize(stream_));
            std::vector<std::pair<const char *, std::vector<std::uint8_t>>> words;
            const auto keep = [&](const char *role, const auto &buffer, std::size_t perRow) {
                const auto values = download(buffer);
                const auto *const bytes = reinterpret_cast<const std::uint8_t *>(values.data());
                words.emplace_back(role, std::vector<std::uint8_t>(bytes, bytes + count * perRow * sizeof(values.front())));
            };
            keep("streams", trunk, hc * width);
            keep("mixer results", mixes, mix);
            keep("normalized row", normalized, width);
            keep("stream weights", ffnPost, hc);
            keep("stream combination", ffnComb, hc * hc);
            keep("hidden codes", hiddenCodes, width);
            keep("hidden scales", hiddenScales, width / 32);
            keep("router logits", logits, experts);
            keep("expert ids", ids, topK);
            keep("expert weights", weights, topK);
            keep("shared gate", gateScratch, f);
            keep("shared up", upScratch, f);
            keep("shared output", shared, width);
            keep("routed output", routed, width);
            keep("combined output", combined, width);
            if (!runGrouped)
            {
                expected = std::move(words);
                continue;
            }
            for (std::size_t i = 0; i < words.size(); ++i)
            {
                ASSERT_EQ(words[i].second.size(), expected[i].second.size());
                const auto [x, y] = std::mismatch(words[i].second.begin(), words[i].second.end(), expected[i].second.begin());
                EXPECT_TRUE(x == words[i].second.end()) << "rows=" << count << " " << words[i].first << " differs first in byte " << (x - words[i].second.begin());
            }
            if (HasFatalFailure() || HasNonfatalFailure()) return;
        }
        const auto [warm, cold] = warmAndColdMicroseconds(stream_, [&] { return grouped.launch(); });
        CUDA_OK(cudaStreamSynchronize(stream_));
        struct ScratchHdr {
            unsigned numUnique, numChunks;
            unsigned chunkExpert[240], chunkCount[240], chunkPairs[240][8], chunkGuDone[240];
            unsigned long long uniquePayload[240][3], uniqueExponent[240][3];
        };
        ScratchHdr hdr{};
        CUDA_OK(cudaMemcpy(&hdr, groupedScratch.data, sizeof(hdr), cudaMemcpyDeviceToHost));
        unsigned c1Count = 0;
        for (unsigned ci = 0; ci < hdr.numChunks; ++ci)
            if (hdr.chunkCount[ci] == 1u) ++c1Count;
        std::printf("POST_GROUPED_FLOW rows=%u draft=%d mean=%.1f cold=%.1f (43L=%.2f ms) | uniq=%u chunks=%u (c1=%u)\n",
            count, int(isDraft), warm, cold, warm * 43.0 / 1000.0,
            hdr.numUnique, hdr.numChunks, c1Count);
    }

    // Device-counted live-row replay (Issue #163 Stage 2): capture one capacity=32 grouped
    // program reading *dLiveRows and replay ragged live counts 24 -> 9 -> 32 -> 12 for both
    // target (placed runtime) and static-expert draft kernels. Active rows must match 1-row
    // serial execution at 0 ULP, and inactive tail rows must remain untouched (poisoned).
    DeviceBuffer<std::uint32_t> dLiveRows(1);
    for (const bool isDraft : {false, true})
    {
        constexpr unsigned capacity = 32u;
        std::vector<backend::PackedDecodePostAttentionBinding> bindings;
        for (unsigned row = 0; row < capacity; ++row)
            bindings.push_back(bind(row, reinterpret_cast<Bank *>(banks.data) + row, isDraft));
        upload(banks, std::vector<std::uint8_t>(banks.count, 0u));
        CUDA_OK(cudaStreamSynchronize(stream_));
        const auto counted = Rows::prepare(device, bindings, generation, llaminar2::NativeCoResidencyReservation::none(),
            wideTable.data, wideTable.count, stream_, groupedScratch.data, Rows::groupedScratchBytes(capacity), dLiveRows.data);
        ASSERT_EQ(counted.rows(), capacity);
        llaminar2::CUDAGraphCapture countedGraph(stream_, ordinal);
        ASSERT_TRUE(countedGraph.beginCapture());
        counted.record(stream_, generation);
        ASSERT_TRUE(countedGraph.endCapture());
        ASSERT_EQ(countedGraph.computeNodeCount(), 1u);
        ASSERT_TRUE(countedGraph.instantiate());

        for (const unsigned live : {24u, 9u, 32u, 12u})
        {
            SCOPED_TRACE(::testing::Message() << "counted draft=" << isDraft << " live=" << live);
            upload(dLiveRows, std::vector<std::uint32_t>{live});
            upload(residual, randomVector(residual.count, 10600 + live + (isDraft ? 500 : 0), 0.7f));
            upload(wo, randomVector(wo.count, 10700 + live + (isDraft ? 500 : 0), 0.4f));
            {
                auto b = randomVector(experts, 10800 + live, 0.35f);
                for (int e = 0; e < 24; ++e) b[e] += 0.9f - 0.03f * float(e);
                upload(bias, b);
                auto positive = randomVector(post.count + comb.count, 10900 + live, 0.2f);
                for (auto &v : positive) v = std::fabs(v) + 0.05f;
                upload(post, std::vector<float>(positive.begin(), positive.begin() + post.count));
                upload(comb, std::vector<float>(positive.begin() + post.count, positive.end()));
            }
            std::vector<std::pair<const char *, std::vector<std::uint8_t>>> expected;
            for (const bool runCounted : {false, true})
            {
                upload(runtime, initial);
                upload(owners, std::vector<int>(topK, -919));
                for (auto *b : {&trunk, &mixes, &normalized, &ffnPost, &ffnComb, &gateScratch, &upScratch, &shared, &routed, &combined, &scales, &hiddenScales,
                                &logits, &ids, &weights})
                    upload(*b, std::vector<float>(b->count, poison));
                for (auto *b : {&codes, &hiddenCodes}) upload(*b, std::vector<std::int8_t>(b->count, -128));
                seedDecodePost(visits);
                CUDA_OK(cudaStreamSynchronize(stream_));
                if (runCounted) ASSERT_TRUE(countedGraph.launch());
                else
                    for (unsigned row = 0; row < live; ++row)
                    {
                        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
                        ASSERT_TRUE(graph.beginCapture());
                        oneRow[row].record(stream_, generation);
                        ASSERT_TRUE(graph.endCapture());
                        ASSERT_TRUE(graph.instantiate());
                        ASSERT_TRUE(graph.launch());
                        CUDA_OK(cudaStreamSynchronize(stream_));
                    }
                CUDA_OK(cudaStreamSynchronize(stream_));
                std::vector<std::pair<const char *, std::vector<std::uint8_t>>> words;
                const auto keep = [&](const char *role, const auto &buffer, std::size_t perRow) {
                    const auto values = download(buffer);
                    const auto *const bytes = reinterpret_cast<const std::uint8_t *>(values.data());
                    words.emplace_back(role, std::vector<std::uint8_t>(bytes, bytes + live * perRow * sizeof(values.front())));
                };
                keep("streams", trunk, hc * width);
                keep("mixer results", mixes, mix);
                keep("normalized row", normalized, width);
                keep("stream weights", ffnPost, hc);
                keep("stream combination", ffnComb, hc * hc);
                keep("hidden codes", hiddenCodes, width);
                keep("hidden scales", hiddenScales, width / 32);
                keep("router logits", logits, experts);
                keep("expert ids", ids, topK);
                keep("expert weights", weights, topK);
                keep("shared gate", gateScratch, f);
                keep("shared up", upScratch, f);
                keep("shared output", shared, width);
                keep("routed output", routed, width);
                keep("combined output", combined, width);
                if (!runCounted)
                {
                    expected = std::move(words);
                    continue;
                }
                for (std::size_t i = 0; i < words.size(); ++i)
                {
                    ASSERT_EQ(words[i].second.size(), expected[i].second.size());
                    const auto [x, y] = std::mismatch(words[i].second.begin(), words[i].second.end(), expected[i].second.begin());
                    EXPECT_TRUE(x == words[i].second.end()) << "counted live=" << live << " " << words[i].first << " differs first in byte " << (x - words[i].second.begin());
                }
                // Verify inactive rows [live, capacity) stay untouched (poisoned).
                const auto combHost = download(combined);
                for (unsigned row = live; row < capacity; ++row)
                    EXPECT_EQ(combHost[row * width], poison) << "inactive row " << row << " was clobbered";
                if (HasFatalFailure() || HasNonfatalFailure()) return;
            }
        }
    }
}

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
        EXPECT_THROW((void)Post::prepare(device, bad, generation), std::invalid_argument);
        bad = binding;
        bad.terminal.output = trunk.data + 2;
        EXPECT_THROW((void)Post::prepare(device, bad, generation), std::invalid_argument);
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
        std::uint32_t replays = 0; // launches of this captured graph, counted where they happen
        // Low and Tie select the same IDs on different placement banks. The
        // last High restores the original router and must reproduce every byte.
        enum class Ranking { High, Low, Tie, AllUnderflow, OneSurvivor };
        for (Ranking mode : {Ranking::High, Ranking::Low, Ranking::Tie, Ranking::AllUnderflow,
                             Ranking::OneSurvivor, Ranking::High})
        {
            const bool masked = mode == Ranking::AllUnderflow || mode == Ranking::OneSurvivor;
            if (masked && topK != 6) continue;
            SCOPED_TRACE(static_cast<int>(mode));
            ++replays;
            r.active_bank = mode == Ranking::Low || mode == Ranking::OneSurvivor ? 1u : 0u;
            r.banks[r.active_bank].epoch = ++r.active_epoch;
            std::vector<float> scores(experts);
            std::vector<std::uint16_t> gateWords(router.count, 0);
            std::vector<int> expectedIds(topK);
            if (masked)
            {
                // The hidden row is near +1. A single -256 term makes expf
                // underflow, but bias +2 selects that zero score ahead of
                // sqrt(log(2)). In round two, finite -1e30 beats log(0).
                // All six underflow: IDs 6..11 win. With one survivor at
                // ID 255 the remaining ties go to IDs 0..4, not 250..254.
                const bool all = mode == Ranking::AllUnderflow;
                const int start = all ? 0 : experts - topK;
                for (int i = 0; i < topK; ++i)
                {
                    const int e = start + i;
                    scores[e] = 2.f;
                    if (all || e != experts - 1) gateWords[e * width] = qat::encodeBF16(-256.f);
                    expectedIds[i] = all ? topK + i : (i == 0 ? experts - 1 : i - 1);
                }
            }
            else
            {
                const int direction = mode == Ranking::High ? 1 : mode == Ranking::Low ? -1 : 0;
                for (int e = 0; e < experts; ++e) scores[e] = direction * e * 0.125f;
                for (int i = 0; i < topK; ++i) expectedIds[i] = (direction > 0 ? experts - topK : 0) + i;
            }
            upload(router, gateWords);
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
            if (masked)
            {
                const auto distribution = download(logits);
                for (int i = 0; i < experts; ++i)
                {
                    const float expected = mode == Ranking::AllUnderflow ? (i < topK ? 0.f : 1.f / (experts - topK))
                                                                          : (i == experts - 1 ? 1.f : 0.f);
                    ASSERT_EQ(qat::bitsOf(distribution[i]), qat::bitsOf(expected));
                }
            }
            std::vector<int> oracleIds(topK);
            for (int i = 0; i < topK; ++i)
            {
                ASSERT_EQ(selected[i], expectedIds[i]);
                ASSERT_EQ(ledger.front().topk_expert_ids[i], expectedIds[i]);
                ASSERT_EQ(qat::bitsOf(ledger.front().topk_weights[i]), qat::bitsOf(probabilities[i]));
                if (mode == Ranking::OneSurvivor)
                    ASSERT_EQ(qat::bitsOf(probabilities[i]), qat::bitsOf(i == 0 ? routeScale : 0.f));
                oracleIds[i] = (expectedIds[i] + int(r.active_bank)) % experts;
            }
            for (int i = 0; i < experts; ++i)
            {
                const unsigned expected = std::count(expectedIds.begin(), expectedIds.end(), i);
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
            else if (mode == Ranking::High) ASSERT_EQ(std::memcmp(first.data(), output.data(), output.size() * sizeof(float)), 0);
        }
        if (flow)
        {
            std::uint32_t launches = 0;
            std::memcpy(&launches, download(bank).data() + offsetof(decode_flow::PostAttentionBank, signals) + offsetof(decode_flow::Signals, launches), 4u);
            ASSERT_EQ(launches, replays) << "every launch must close its own number";
        }
    }
}
#endif
