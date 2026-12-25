/**
 * @file DeepSeekV4PackedDecodePostAttentionReplay.inc
 * @brief Replay the complete exact-row device-only post kernel against standalone CUDA operators.
 *
 * Distinct prepared expert triples make route-slot permutations observable.
 * Replay uses the original split-K routed functions and a separate shared
 * expert in packed, FP16, BF16 and FP32 encoding. The packed roster reaches
 * the original Q8_0 low-rank and native post-projection, comparing guarded
 * intermediate K32 packing and terminal results. This fixture does not
 * certify the hosted CPU service.
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PackedDecodePostAttention.h"
#include "kernels/cuda/moe/CUDAMoEKernelInternal.h"

/**
 * @brief Drive the actual post-attention graph with dirty, repeated input frames.
 * @param packedFormat Original prepared expert source name, not a physical decoder ID.
 * @param intermediate Expert width for the original direct or split-K example.
 * @param allFloatingRoles Also exercise mixed floating and packed expert roles with FP32 attention projection.
 * @param topK Original router slots per row; values around the K1024 Down panel exercise whole, ragged and repeated panels.
 */
void DeepSeekV4CUDAKernels::replayPackedDecodePost(const char *packedFormat, int intermediate, bool allFloatingRoles, int topK)
{
    namespace backend = llaminar2::deepseek4::cuda;
    namespace q8 = llaminar2::device_q8_activation_contract;
    using llaminar2::DeviceNativeQuantisedMatrixDesc;
    using llaminar2::DeviceMoELayerRuntime;
    using Owner = llaminar2::RoutedExpertRowExecutionPolicy;
    using Weight = backend::FloatingDecodeProjection;
    using Format = llaminar2::DeviceMoEWeightFormat;
    using Floating = llaminar2::DeviceMoEFloatingMatrixDesc;
    // Match the existing all-format fixture's original hidden width while
    // keeping the mixed floating-format cross product small.
    const int width = allFloatingRoles ? 256 : 1024;
    constexpr int hc = 4, mixWidth = (2 + hc) * hc;
    constexpr int groups = 2, rank = 128;
    ASSERT_GE(topK, 2);
    const int experts = topK + 1;
    constexpr float guard = -1799.125f, clamp = 0.125f, routeScale = 1.125f;
    constexpr std::uint64_t generation = 110u;
    constexpr int gateParts = llaminar2::CUDAMoEBatchInvariantPolicy::gate_up_k_partitions;
    constexpr int downParts = llaminar2::CUDAMoEBatchInvariantPolicy::down_k_partitions;
    const RowExtent extent{1, nullptr};
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));
    const auto span = []<class T>(DeviceBuffer<T> &b) { return std::span<T>{b.data, b.count}; };
    DeviceBuffer<float> attention(width), residual(hc * width), trunk(hc * width + 2), low(groups * rank + 2),
        lowWeight(groups * rank * (width / groups)), outWeight(width * groups * rank), mixWeight(mixWidth * hc * width),
        wo(width), mixes(mixWidth), normalized(width), attnPost(hc), attnComb(hc * hc), ffnPost(hc), ffnComb(hc * hc),
        gain(width), mixScale(3), mixBase(mixWidth), logits(experts), ids(topK), weights(topK), bias(experts);
    const auto packedBlocks = groups * rank * (width / groups / 32);
    DeviceBuffer<std::uint8_t> lowWeightQ8(packedBlocks * math::kQ8BlockBytes);
    constexpr int lowRankWidth = groups * rank;
    constexpr std::size_t packGuard = 16;
    DeviceBuffer<std::int8_t> projectionCodes(lowRankWidth + 2 * packGuard);
    DeviceBuffer<float> projectionScales(lowRankWidth / 32 + 2), projectionPartials(width * (lowRankWidth / 32));
    const auto projectionRows = span(projectionCodes).subspan(packGuard, lowRankWidth);
    const auto projectionNorms = span(projectionScales).subspan(1, lowRankWidth / 32);
    DeviceBuffer<std::uint16_t> routerGate(experts * width);
    DeviceBuffer<std::int8_t> hiddenCodes(width), swigluCodes(topK * intermediate), sharedCodes(intermediate);
    DeviceBuffer<float> hiddenScales(width / 32), swigluScales(topK * intermediate / 32), sharedScales(intermediate / 32),
        canonical(topK * width + 2), shared(width + 2), routed(width + 2), combined(width + 2);
    DeviceBuffer<int> controlIDs(topK), owners(topK), sharedID(1);
    DeviceBuffer<DeviceNativeQuantisedMatrixDesc> gate(experts + 1), up(experts + 1), down(experts + 1);
    DeviceBuffer<DeviceMoELayerRuntime> runtime(1);
    DeviceBuffer<float> gatePartials(intermediate * gateParts * topK), upPartials(intermediate * gateParts * topK),
        downPartials(width * downParts * topK);
    DeviceBuffer<const float *> aRefs(1), bRefs(1);
    DeviceBuffer<float *> cRefs(1);

    if (allFloatingRoles)
        upload(lowWeight, randomVector(lowWeight.count, 3218u, 0.07f));
    else
    {
        // Replay the actual resident post with the real Q8_0 low-rank role,
        // not only the standalone output owner. K512 exercises four exact
        // K128 stripes, even/odd sources and two bank retirements. Some
        // scales deliberately widen from subnormal or signed-zero half bits.
        std::vector<std::uint8_t> packed(lowWeightQ8.count);
        for (std::size_t block = 0; block < static_cast<std::size_t>(packedBlocks); ++block)
        {
            auto *const payload = packed.data() + block * math::kQ8BlockBytes;
            constexpr std::array<std::uint16_t, 4> scales{0x1400u, 0x9400u, 0x0001u, 0x8000u};
            // Vary the scale by output/stripe as well as native K32 block.
            const auto scale = scales[(block ^ (block >> 2u) ^ (block >> 7u)) % scales.size()];
            payload[0] = static_cast<std::uint8_t>(scale);
            payload[1] = static_cast<std::uint8_t>(scale >> 8u);
            for (std::size_t i = 2; i < math::kQ8BlockBytes; ++i)
                payload[i] = static_cast<std::uint8_t>(block * 7u + i * 21u);
        }
        upload(lowWeightQ8, packed);
    }
    backend::DecodeProjectionWeights projectionWeights = Weight{Weight::Encoding::FP32, outWeight.data, width, lowRankWidth};
    std::unique_ptr<llaminar2::TensorBase> projectionSource;
    llaminar2::test::GpuPreparedGemm preparedProjection{};
    std::unique_ptr<CUDAGemvContext, decltype(&cudaGemvContext_destroy)> gemv(nullptr, cudaGemvContext_destroy);
    if (allFloatingRoles)
        upload(outWeight, randomVector(outWeight.count, 3252u, 0.07f));
    else
    {
        const auto sources = llaminar2::test::quantizedVerifierFormats();
        const auto format = std::find_if(sources.begin(), sources.end(), [](const auto &f) {
            return f.tensor_type == llaminar2::TensorType::Q8_0;
        });
        ASSERT_NE(format, sources.end());
        projectionSource = format->create({static_cast<std::size_t>(width), lowRankWidth}, 3252u);
        preparedProjection = llaminar2::test::makeGpuPreparedGemm(projectionSource.get(), device, "dsv4.qfn.decode.post.wo_b");
        DeviceNativeQuantisedMatrixDesc original;
        ASSERT_TRUE(preparedProjection.kernel->inspectPreparedNativeQuantisedMatrixDesc(original));
        projectionWeights = backend::NativeDecodeProjection{original};
        gemv.reset(cudaGemvContext_create(ordinal));
        ASSERT_TRUE(gemv);
        cudaGemvContext_bindWorkspace(gemv.get(), projectionPartials.data, projectionPartials.count * sizeof(float));
    }
    upload(mixWeight, randomVector(mixWeight.count, 9417u, 0.04f));
    upload(gain, std::vector<float>(width, 0.9375f));
    upload(mixScale, std::vector<float>{0.25f, 0.5f, 0.375f});
    upload(mixBase, randomVector(mixBase.count, 4146u, 0.18f));
    upload(attnPost, randomVector(attnPost.count, 4441u, 0.25f));
    upload(attnComb, randomVector(attnComb.count, 4447u, 0.25f));
    upload(sharedID, std::vector<int>{0});
    std::vector<std::uint16_t> bits;
    for (auto v : randomVector(routerGate.count, 4057u, 0.063f))
        bits.push_back(static_cast<std::uint16_t>(qat::bitsOf(v) >> 16));
    upload(routerGate, bits);

    const auto &format = llaminar2::test::quantizedVerifierFormat(packedFormat);
    std::vector<DeviceNativeQuantisedMatrixDesc> g(experts + 1), u(experts + 1), d(experts + 1);
    std::vector<DeviceMoELayerRuntime> originalRuntime(1);
    auto &source = originalRuntime.front();
    source.active_epoch = 1u;
    source.expert_count = experts;
    source.top_k = topK;
    source.banks[0].epoch = 1u;
    source.banks[0].expert_count = experts;
    source.prefill_route_capacity = topK;
    source.route_participant_ids = owners.data;
    std::vector<decltype(format.create({intermediate, width}, 0u))> sources;
    std::vector<llaminar2::TensorBase *> views;
    for (int i = 0; i <= experts; ++i)
    {
        sources.push_back(format.create({intermediate, width}, 9281u + 3u * i));
        sources.push_back(format.create({intermediate, width}, 9282u + 3u * i));
        sources.push_back(format.create({width, intermediate}, 9283u + 3u * i));
    }
    for (const auto &w : sources) views.push_back(w.get());
    auto originalWeights = llaminar2::test::makeGpuPreparedGemmBatch(views, device, "dsv4.qfn.decode.post");
    for (int i = 0; i <= experts; ++i)
    {
        ASSERT_TRUE(originalWeights[3 * i].kernel->inspectPreparedNativeQuantisedMatrixDesc(g[i]));
        ASSERT_TRUE(originalWeights[3 * i + 1].kernel->inspectPreparedNativeQuantisedMatrixDesc(u[i]));
        ASSERT_TRUE(originalWeights[3 * i + 2].kernel->inspectPreparedNativeQuantisedMatrixDesc(d[i]));
        if (i == experts) continue;
        source.banks[0].local_compute_mask[i] = 1;
        source.banks[0].resident_participant_mask[i] = 1;
        source.banks[0].experts[i] = {.gate = g[i], .up = u[i], .down = d[i], .logical_expert_id = i,
            .owner_participant = 0, .local_slot = i};
    }
    upload(gate, g); upload(up, u); upload(down, d);
    const auto activation = llaminar2::ExpertSwiGLUActivationPolicy::fromOperandLimit(clamp);
    const HCWriteArgs attentionHC{extent, hc, width, wo.data, attnPost.data, attnComb.data, residual.data, trunk.data + 1};
    const HCReadArgs read{.extent = extent, .hc = hc, .hidden = width, .trunk = trunk.data + 1,
        .mixes = mixes.data, .scale = mixScale.data, .base = mixBase.data, .gain = gain.data,
        .output = normalized.data, .post = ffnPost.data, .comb = ffnComb.data};
    const HCWriteArgs terminal{extent, hc, width, combined.data + 1, ffnPost.data, ffnComb.data, trunk.data + 1, trunk.data + 1};
    const GroupedProjectionArgs grouped{extent, groups, rank, width / groups,
        allFloatingRoles ? WeightFormat::FP32 : WeightFormat::Q8_0,
        allFloatingRoles ? static_cast<const void *>(lowWeight.data) : static_cast<const void *>(lowWeightQ8.data),
        attention.data, low.data + 1};
    // The asymmetric floating expert tests a one-column subgroup tail
    // and a partial final input partition without changing packed K32 geometry.
    constexpr int floatingIntermediate = 769;
    DeviceBuffer<float> floatingGate(floatingIntermediate + 2), floatingUp(floatingIntermediate + 2), unitWeight(1);
    DeviceBuffer<float *> gatePointer(1), upPointer(1);
    DeviceBuffer<const float *> readGatePointer(1), readUpPointer(1);
    DeviceBuffer<float> routedGate(topK * floatingIntermediate + 2), routedUp(topK * floatingIntermediate + 2);
    DeviceBuffer<float *> routeGatePointer(topK), routeUpPointer(topK);
    DeviceBuffer<const float *> routeReadGate(topK), routeReadUp(topK);
    DeviceBuffer<Floating> floatGate(experts + 1), floatUp(experts + 1), floatDown(experts + 1);
    const auto weightsPerProjection = static_cast<std::size_t>(width) * floatingIntermediate;
    DeviceBuffer<float> nativeF32(3 * weightsPerProjection);
    DeviceBuffer<std::uint16_t> native16(3 * weightsPerProjection);
    upload(unitWeight, std::vector<float>{1.f});
    upload(gatePointer, std::vector<float *>{floatingGate.data + 1});
    upload(upPointer, std::vector<float *>{floatingUp.data + 1});
    upload(readGatePointer, std::vector<const float *>{floatingGate.data + 1});
    upload(readUpPointer, std::vector<const float *>{floatingUp.data + 1});
    std::vector<float *> routeGatePtrs, routeUpPtrs;
    for (int slot = 0; slot < topK; ++slot)
    {
        routeGatePtrs.push_back(routedGate.data + 1 + slot * floatingIntermediate);
        routeUpPtrs.push_back(routedUp.data + 1 + slot * floatingIntermediate);
    }
    upload(routeGatePointer, routeGatePtrs);
    upload(routeUpPointer, routeUpPtrs);
    upload(routeReadGate, std::vector<const float *>(routeGatePtrs.begin(), routeGatePtrs.end()));
    upload(routeReadUp, std::vector<const float *>(routeUpPtrs.begin(), routeUpPtrs.end()));
    const auto packedRuntime = originalRuntime;
    const bool directRoutedDown = intermediate / 32 <= downParts;
    for (const auto sharedFormat : {Format::NativeQuantised, Format::FP32, Format::FP16, Format::BF16})
    for (bool floatingRoutes : {false, true})
    {
        if (floatingRoutes && sharedFormat == Format::NativeQuantised) continue;
        // The narrow standalone canonical projection selects the direct sum
        // even for an unweighted shared expert. Do not compare it against the
        // production shared split-K contract. Narrow routed results still
        // traverse the complete captured program, with an original FP32 peer.
        if (!allFloatingRoles && (floatingRoutes ||
            sharedFormat != (directRoutedDown ? Format::FP32 : Format::NativeQuantised))) continue;
        SCOPED_TRACE(static_cast<unsigned>(sharedFormat));
        SCOPED_TRACE(floatingRoutes);
        originalRuntime = packedRuntime;
        backend::DecodeSharedExpertBinding sharedSpec = backend::PackedDecodeSharedExpertBinding{g[experts], u[experts], d[experts],
            {span(sharedCodes), span(sharedScales), intermediate, activation}, span(shared).subspan(1, width)};
        if (sharedFormat != Format::NativeQuantised)
        {
            const auto values = randomVector(3 * weightsPerProjection, 44381u, 0.125f);
            const auto f32 = sharedFormat == Format::FP32;
            if (f32) upload(nativeF32, values);
            else
            {
                std::vector<std::uint16_t> bits(values.size());
                for (std::size_t i = 0; i < bits.size(); ++i)
                {
                    const auto f = qat::bitsOf(values[i]);
                    bits[i] = sharedFormat == Format::BF16 ? static_cast<std::uint16_t>(f >> 16u)
                        : static_cast<std::uint16_t>(0x2800u | ((f >> 16u) & 0x8000u) | ((f >> 13u) & 0x3ffu));
                }
                upload(native16, bits);
            }
            const auto matrix = [&](unsigned i, int n, int k) {
                return Floating{f32 ? static_cast<const void *>(nativeF32.data + i * weightsPerProjection) :
                    static_cast<const void *>(native16.data + i * weightsPerProjection), n, k};
            };
            const auto fg = matrix(0, floatingIntermediate, width);
            const auto fu = matrix(1, floatingIntermediate, width);
            const auto fd = matrix(2, width, floatingIntermediate);
            // Swap Gate/Up weight images for odd experts without changing shape.
            // The serial fixed-tree oracle uses these same selected ID coordinates.
            std::vector<Floating> gateTable(experts + 1, fg), upTable(experts + 1, fu), downTable(experts + 1, fd);
            for (int e = 0; e < experts; ++e)
            {
                if (e % 2) std::swap(gateTable[e], upTable[e]);
                if (!floatingRoutes) continue;
                auto &record = originalRuntime.front().banks[0].experts[e];
                record.gate = {}; record.up = {}; record.down = {};
                record.floating_gate = gateTable[e]; record.floating_up = upTable[e]; record.floating_down = downTable[e];
                record.weight_format = sharedFormat;
            }
            upload(floatGate, gateTable);
            upload(floatUp, upTable);
            upload(floatDown, downTable);
            sharedSpec = backend::FloatingDecodeSharedExpertBinding{fg, fu, fd, sharedFormat, activation,
                span(floatingGate).subspan(1, floatingIntermediate), span(floatingUp).subspan(1, floatingIntermediate),
                span(shared).subspan(1, width)};
        }
        const backend::PackedDecodePostAttentionBinding binding{
            .attention = backend::DecodeOutputBinding{grouped, projectionWeights, wo.data, attentionHC,
                allFloatingRoles ? std::span<std::int8_t>{} : projectionRows,
                allFloatingRoles ? std::span<float>{} : projectionNorms},
            .ffnMix = {Weight{Weight::Encoding::FP32, mixWeight.data, mixWidth, hc * width}, mixes.data, mixWidth},
            .ffnRead = read,
            .router = {.gate = span(routerGate), .experts = experts, .topK = topK, .selectionBias = bias.data,
                .routeScale = routeScale, .logits = span(logits), .ids = span(ids), .weights = span(weights)},
            .runtime = runtime.data, .localOwnership = Owner::FullyReplicatedLocal,
            .demand = backend::DecodeDemandPublication::OriginalDeviceLedger,
            .hiddenCodes = span(hiddenCodes), .hiddenScales = span(hiddenScales),
            .routedScratch = floatingRoutes
                ? backend::DecodeRoutedExpertWorkspace{backend::FloatingDecodeRoutedExpertWorkspace{
                    span(routedGate).subspan(1, topK * floatingIntermediate),
                    span(routedUp).subspan(1, topK * floatingIntermediate), floatingIntermediate, sharedFormat, activation}}
                : backend::DecodeRoutedExpertWorkspace{backend::PackedDecodeExpertWorkspace{
                    span(swigluCodes), span(swigluScales), intermediate, activation}},
            .shared = sharedSpec,
            .routed = span(routed).subspan(1, width),
            .combined = span(combined).subspan(1, width), .terminal = terminal,
            .boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::CompleteReplica},
        };
        auto foreign = binding;
        if (floatingRoutes)
            std::get<backend::FloatingDecodeRoutedExpertWorkspace>(foreign.routedScratch).gateScratch = span(routedGate).first(1);
        else
            std::get<backend::PackedDecodeExpertWorkspace>(foreign.routedScratch).codes = span(swigluCodes).first(intermediate);
        EXPECT_THROW(backend::PackedDecodePostAttentionProgram::prepare(device, foreign, generation), std::invalid_argument);
        foreign = binding;
        foreign.canonical = span(canonical).subspan(1, topK * width);
        EXPECT_THROW(backend::PackedDecodePostAttentionProgram::prepare(device, foreign, generation), std::invalid_argument);
        const auto post = backend::PackedDecodePostAttentionProgram::prepare(device, binding, generation,
            llaminar2::NativeCoResidencyReservation::reserveProcessors(1u));
        EXPECT_THROW(post.record(stream_, generation + 1u), std::logic_error);
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        post.record(stream_, generation);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_EQ(graph.computeNodeCount(), 1u);
        ASSERT_TRUE(graph.instantiate());
        DeviceBuffer<int> visits(llaminar2::sampling_math::kDeviceGenerationControlCount);
        auto suffixBinding = binding;
        suffixBinding.visit = {visits.data + GridVisit::offset(GridPhase::Decode), 0, 1};
        suffixBinding.attention = backend::ReducedAttentionHCBinding{attentionHC, {}, {}};
        foreign = suffixBinding;
        foreign.localOwnership = Owner::ParticipantAssigned;
        foreign.boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::AcquiredRuntimeOwner};
        EXPECT_THROW((void)backend::PackedDecodePostAttentionProgram::prepare(device, foreign, generation), std::invalid_argument);
        const auto suffix = backend::PackedDecodePostAttentionProgram::prepare(device, suffixBinding, generation,
            llaminar2::NativeCoResidencyReservation::reserveProcessors(1u));
        llaminar2::CUDAGraphCapture suffixGraph(stream_, ordinal);
        ASSERT_TRUE(suffixGraph.beginCapture());
        suffix.record(stream_, generation);
        ASSERT_TRUE(suffixGraph.endCapture());
        ASSERT_EQ(suffixGraph.computeNodeCount(), 1u);
        ASSERT_TRUE(suffixGraph.instantiate());
        const auto project = [&](const float *a, const float *b, float *c, int n, int k) {
            const float *av[]{a}, *bv[]{b};
            float *cv[]{c};
            ASSERT_TRUE(cudaFp32_stage_batched_projection_pointers(aRefs.data, bRefs.data, cRefs.data,
                av, bv, cv, 1, ordinal, stream_));
            ASSERT_TRUE(cudaFp32_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data, 1, n, k, 1, ordinal, stream_));
        };
        const auto expertReplay = [&](int count, int inventory, int offset, const int *selected, const float *routeWeights,
            std::int8_t *codes, float *scales, float *values) {
            ASSERT_TRUE(cudaMoE_grouped_gate_up_native_quantised_decode_table_kpart(normalized.data,
                gate.data + offset, up.data + offset, selected, nullptr, nullptr, hiddenCodes.data,
                hiddenScales.data, true, gatePartials.data, upPartials.data, count, intermediate, width, inventory,
                g[offset].codebook_id, gateParts, ordinal, stream_, {codes, scales, clamp}));
            ASSERT_TRUE(cudaMoE_grouped_swiglu_down_native_quantised_decode_table_kpart(nullptr, nullptr,
                down.data + offset, selected, routeWeights, codes, scales, downPartials.data, nullptr, values,
                count, width, intermediate, inventory, d[offset].codebook_id, downParts, ordinal, stream_,
                llaminar2::CUDAMoEDecodeDownInput::PublishedSwiGLU, clamp));
        };
        const std::array observed{&low, &wo, &mixes, &normalized, &ffnPost, &ffnComb, &logits, &ids, &weights,
            &canonical, &routed, &shared, &combined, &trunk, &hiddenScales, &swigluScales, &sharedScales,
            &floatingGate, &floatingUp, &routedGate, &routedUp, &projectionScales};
        const auto reset = [&] {
            for (auto *b : observed) upload(*b, std::vector<float>(b->count, guard));
            for (auto *b : {&hiddenCodes, &swigluCodes, &sharedCodes, &projectionCodes})
                upload(*b, std::vector<std::int8_t>(b->count, -128));
            upload(owners, std::vector<int>(topK, -919));
            upload(runtime, originalRuntime);
        };
        for (const int frame : {1, 2, 3, 1})
        {
            SCOPED_TRACE(frame);
            upload(attention, randomVector(attention.count, 7917u + frame, 0.71875f));
            upload(residual, randomVector(residual.count, 4041u + frame, 0.21875f));
            // Replay distinct scores, then a tie across the selection cutoff, then reset.
            if (frame == 3)
            {
                upload(routerGate, std::vector<std::uint16_t>(routerGate.count, 0));
                upload(bias, std::vector<float>(experts, 0.f));
            }
            else
            {
                upload(routerGate, bits);
                // Three experts keep the original recorded scores; wider
                // rosters use the same descending-then-ascending ramp.
                std::vector<float> scores{1.5f, 0.125f, -0.75f};
                if (experts != 3)
                {
                    scores.resize(experts);
                    for (int e = 0; e < experts; ++e)
                        scores[e] = 1.5f - 2.25f * static_cast<float>(e) / static_cast<float>(experts - 1);
                }
                if (frame != 1) std::reverse(scores.begin(), scores.end());
                upload(bias, scores);
            }
            reset();
            gpu_->groupedProjection(grouped, stream_);
            if (const auto *native = std::get_if<backend::NativeDecodeProjection>(&projectionWeights))
            {
                // The original standalone quantization + canonical M1
                // partition arithmetic is independent of the fused owner.
                const auto &w = native->weights;
                ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwise(grouped.output, projectionRows.data(),
                    projectionNorms.data(), 1, lowRankWidth, ordinal, stream_));
                ASSERT_TRUE(cudaNativeQuantisedGemvTuned_fp32_withPolicy(projectionRows.data(), w.payload,
                    llaminar2::native_quantised_scale::metadataPlanes(w), wo.data, projectionNorms.data(),
                    width, lowRankWidth, 1.0f, 0.0f, nullptr, nullptr, w.codebook_id, w.arithmeticPolicyCodebookId(),
                    ordinal, stream_, gemv.get(), nullptr));
            }
            else ASSERT_NO_FATAL_FAILURE(project(grouped.output, outWeight.data, wo.data, width, lowRankWidth));
            gpu_->hcWrite(attentionHC, stream_);
            ASSERT_NO_FATAL_FAILURE(project(trunk.data + 1, mixWeight.data, mixes.data, mixWidth, hc * width));
            gpu_->hcRead(read, stream_);
            ASSERT_TRUE(cudaMoE_route_logits_bf16(normalized.data, routerGate.data, logits.data, 1, width, experts, ordinal, stream_));
            ASSERT_TRUE(cudaMoE_scored_router_logit_transform(logits.data, 1, experts, topK, bias.data,
                nullptr, 0, nullptr, nullptr, ordinal, stream_, nullptr, 0, 0));
            ASSERT_TRUE(cudaMoE_softmax_topk(logits.data, ids.data, weights.data, 1, experts, topK, true, ordinal, stream_, nullptr));
            ASSERT_TRUE(cudaMoE_scale_route_weights(weights.data, 1, topK, routeScale, nullptr, ordinal, stream_));
            const auto selected = download(ids);
            if (frame == 3)
            {
                // A complete tie selects the lowest original expert IDs in order.
                std::vector<float> lowest(topK);
                std::iota(lowest.begin(), lowest.end(), 0.f);
                EXPECT_EQ(selected, lowest);
            }
            upload(controlIDs, std::vector<int>(selected.begin(), selected.end()));
            const auto x = download(normalized);
            std::vector<std::int8_t> hidden(width);
            std::vector<float> scales(width / 32);
            for (std::size_t p = 0; p < scales.size(); ++p)
            {
                float peak = 0.f;
                for (unsigned l = 0; l < 32u; ++l) peak = q8::maximumAbsoluteValue(peak, x[p * 32u + l]);
                scales[p] = q8::scale(peak);
                for (unsigned l = 0; l < 32u; ++l) hidden[p * 32u + l] = q8::quantize(x[p * 32u + l], scales[p]);
            }
            if (floatingRoutes)
            {
                ASSERT_TRUE(cudaMoE_grouped_gate_up_floating_decode_table(normalized.data, floatGate.data, floatUp.data,
                    controlIDs.data, routeGatePointer.data, routeUpPointer.data, topK, floatingIntermediate, width, experts,
                    sharedFormat, ordinal, stream_));
                ASSERT_TRUE(cudaMoE_grouped_swiglu_down_floating_decode_table(routeReadGate.data, routeReadUp.data, floatDown.data,
                    controlIDs.data, weights.data, routed.data + 1, nullptr, topK, width, floatingIntermediate, experts,
                    sharedFormat, ordinal, stream_, clamp));
            }
            else
            {
                upload(hiddenCodes, hidden); upload(hiddenScales, scales);
                ASSERT_NO_FATAL_FAILURE(expertReplay(topK, experts, 0, controlIDs.data, weights.data,
                    swigluCodes.data, swigluScales.data, canonical.data + 1));
            }
            if (sharedFormat == Format::NativeQuantised)
            {
                ASSERT_NO_FATAL_FAILURE(expertReplay(1, 1, experts, sharedID.data, nullptr,
                    sharedCodes.data, sharedScales.data, shared.data + 1));
            }
            else
            {
                ASSERT_TRUE(cudaMoE_grouped_gate_up_floating_decode_table(normalized.data, floatGate.data + experts, floatUp.data + experts,
                    sharedID.data, gatePointer.data, upPointer.data, 1, floatingIntermediate, width, 1, sharedFormat, ordinal, stream_));
                ASSERT_TRUE(cudaMoE_grouped_swiglu_down_floating_decode_table(readGatePointer.data, readUpPointer.data, floatDown.data + experts,
                    sharedID.data, unitWeight.data, shared.data + 1, nullptr, 1, width, floatingIntermediate, 1, sharedFormat, ordinal, stream_, clamp));
            }
            const auto canonicalRows = download(canonical), sharedRow = download(shared);
            auto routeRow = download(routed);
            std::vector<float> result(width + 2, guard);
            for (int c = 0; c < width; ++c)
            {
                if (!floatingRoutes)
                    routeRow[c + 1] = llaminar2::device_ordered_route_fold::sum(canonicalRows.data() + 1 + c, width, topK);
                result[c + 1] = sharedRow[c + 1] + routeRow[c + 1];
            }
            // The standalone arithmetic needs per-route outputs. The resident
            // device-only fold keeps these values CTA-local: leave a poisoned bank
            // in reach of the fixture and require its complete preservation.
            upload(canonical, std::vector<float>(canonical.count, guard));
            upload(routed, routeRow); upload(combined, result);
            gpu_->hcWrite(terminal, stream_);
            std::vector<std::vector<float>> reference;
            for (auto *b : observed) reference.push_back(download(*b));
            const auto swi = download(swigluCodes), unweighted = download(sharedCodes), outputPack = download(projectionCodes);
            reset();
            ASSERT_TRUE(graph.launch());
            // Floating decode publishes the activated row rather than separate
            // Gate/Up scratch. The independent shared Down output remains a
            // byte oracle; compare activation bytes on the suffix replay too.
            if (sharedFormat != Format::NativeQuantised)
            {
                auto activation = download(floatingGate);
                EXPECT_EQ(activation.front(), guard);
                EXPECT_EQ(activation.back(), guard);
                for (std::size_t j = 1; j + 1 < activation.size(); ++j)
                    EXPECT_NE(activation[j], guard);
                const auto gate = std::find(observed.begin(), observed.end(), &floatingGate);
                ASSERT_NE(gate, observed.end());
                reference[gate - observed.begin()] = std::move(activation);
                const auto up = std::find(observed.begin(), observed.end(), &floatingUp);
                ASSERT_NE(up, observed.end());
                reference[up - observed.begin()].assign(floatingUp.count, guard);
            }
            for (std::size_t i = 0; i < observed.size(); ++i)
            {
                const auto v = download(*observed[i]);
                EXPECT_EQ(std::memcmp(v.data(), reference[i].data(), v.size() * sizeof(float)), 0) << "observed bank " << i;
                if (observed[i] == &low || observed[i] == &projectionScales)
                {
                    EXPECT_EQ(v.front(), guard);
                    EXPECT_EQ(v.back(), guard);
                }
            }
            const auto actualPack = download(projectionCodes);
            EXPECT_EQ(actualPack, outputPack);
            EXPECT_TRUE(std::all_of(actualPack.begin(), actualPack.begin() + packGuard, [](auto code) { return code == -128; }));
            EXPECT_TRUE(std::all_of(actualPack.end() - packGuard, actualPack.end(), [](auto code) { return code == -128; }));
            const auto expectedHidden = floatingRoutes ? std::vector<std::int8_t>(hiddenCodes.count, -128) : hidden;
            EXPECT_EQ(download(hiddenCodes), expectedHidden);
            EXPECT_EQ(download(swigluCodes), swi);
            EXPECT_EQ(download(sharedCodes), unweighted);
            EXPECT_EQ(download(owners), std::vector<int>(topK, 0));
            const auto published = download(runtime);
            for (int e = 0; e < experts; ++e)
            {
                const auto hits = std::count(selected.begin(), selected.end(), static_cast<float>(e));
                EXPECT_EQ(published[0].decode_histogram[e], hits);
                EXPECT_EQ(published[0].decode_local_histogram[e], hits);
            }
            // Borrow the recorded complete output as the suffix input. Its
            // local wo_a and projection pack banks must stay entirely unused.
            reset();
            upload(wo, reference[1]);
            seedDecodePost(visits);
            ASSERT_TRUE(suffixGraph.launch());
            observedGrids(visits, GridPhase::Decode, 1);
            EXPECT_EQ(download(low), std::vector<float>(low.count, guard));
            EXPECT_EQ(download(projectionCodes), std::vector<std::int8_t>(projectionCodes.count, -128));
            EXPECT_EQ(download(projectionScales), std::vector<float>(projectionScales.count, guard));
            for (std::size_t i = 1; i < observed.size() - 1; ++i)
            {
                const auto v = download(*observed[i]);
                EXPECT_EQ(std::memcmp(v.data(), reference[i].data(), v.size() * sizeof(float)), 0) << "suffix bank " << i;
            }
        }
    }
}

/** @test Full M1 output/FFN/shared/residual publication matches the original ordered decode path. */
TEST_F(DeepSeekV4CUDAKernels, PackedDecodePostAttentionReplay)
{
    replayPackedDecodePost("Q4_K", 768, true);
}

/** @test Every admitted packed source drives the actual resident post program, including direct and split-K Down. */
TEST_F(DeepSeekV4CUDAKernels, ResidentPackedExpertDecodeReplay)
{
    for (const auto &format : llaminar2::test::quantizedVerifierFormats())
    {
        SCOPED_TRACE(format.label);
        for (const int width : {256, 768})
        {
            SCOPED_TRACE(width);
            ASSERT_NO_FATAL_FAILURE(replayPackedDecodePost(format.label, width, false));
        }
    }
}

/**
 * @test The K1024 device-only Down panel keeps the ordered split-K arithmetic of the standalone operators.
 * @details Every admitted packed source replays DeepSeek-V4's expert width with a partial panel,
 * exactly one panel, one panel plus a single route, and two panels plus a ragged third, each
 * across dirty repeated frames and a router tie.
 */
TEST_F(DeepSeekV4CUDAKernels, ResidentPackedExpertDecodeK1024PanelReplay)
{
    for (const auto &format : llaminar2::test::quantizedVerifierFormats())
    {
        SCOPED_TRACE(format.label);
        for (const int topK : {2, 6, 7, 13})
        {
            SCOPED_TRACE(topK);
            ASSERT_NO_FATAL_FAILURE(replayPackedDecodePost(format.label, 1024, false, topK));
        }
    }
}
