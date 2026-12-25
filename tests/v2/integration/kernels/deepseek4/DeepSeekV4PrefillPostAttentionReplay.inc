/**
 * @file DeepSeekV4PrefillPostAttentionReplay.inc
 * @brief Captured packed prefill post-attention replay against the original CUDA operator graph.
 *
 * This fixture fixes original FP32 output/mixer projection arithmetic,
 * physical BF16 router weights, prepared routed expert formats, original
 * canonical slot order, and the dense shared branch. It qualifies only the
 * device-only post kernel, not the independent hosted service, original
 * cuBLAS arithmetic, or serving.
 */
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillPostAttention.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.h"
#include "kernels/cuda/gemm/CUDAMoEGroupedPrefillKernels.h"
#include "kernels/cuda/gemm/CUDAQuantisedActivationProducers.h"
#include "kernels/cuda/moe/CUDAMoEKernelInternal.h"
#include "kernels/common/DeviceOrderedRouteFold.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "kernels/common/MoEIntermediateShardRowExecution.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4PrefillPostWorkspace.h"
#include <bit>

void DeepSeekV4CUDAKernels::replayPackedPrefillPost(int capacity, bool replayChunkExtents, int routerExperts,
    std::optional<RoutedMXFP4Shape> mxShape, PackedPostReplay mode)
{
    namespace backend = llaminar2::deepseek4::cuda;
    namespace moe = llaminar2::cuda::moe;
    namespace q8 = llaminar2::device_q8_activation_contract;
    using llaminar2::DeviceMoELayerRuntime;
    using llaminar2::DeviceNativeQuantisedMatrixDesc;
    ASSERT_GE(routerExperts, 0);
    ASSERT_LE(static_cast<unsigned>(routerExperts), llaminar2::moe_runtime_abi::kMaxExperts);
    ASSERT_FALSE(mxShape && (replayChunkExtents || routerExperts));
    // Keep the all-format wave seams. Use a short dense image for dedicated
    // schedule replays, and a forced skew so a tile crosses the 64-row seam.
    const bool scheduleOnly = replayChunkExtents || routerExperts || mxShape.has_value();
    const bool hashedRoutes = replayChunkExtents || mxShape.has_value();
    constexpr int groups = 2, hc = 4, mixWidth = (2 + hc) * hc;
    const int width = mxShape ? mxShape->hidden : routerExperts ? 288 : 256;
    const int intermediate = mxShape ? mxShape->intermediate : scheduleOnly ? 256 : 1024;
    const bool portable = mode == PackedPostReplay::PortablePreSum;
    const int rank = portable ? width / groups : scheduleOnly ? 17 : 129, groupWidth = scheduleOnly ? 256 : 768;
    const int experts = routerExperts ? routerExperts : hashedRoutes ? 4 : 3;
    const int topK = std::min(experts, 2), slots = capacity * topK;
    const auto directoryCapacity = moe::groupedImmaDirectoryEntries(slots, experts);
    constexpr int orderedParts = llaminar2::MoEProjectionNumericalContract::ordered_k_partitions;
    const int gateParts = mxShape ? orderedParts : replayChunkExtents ? 7 : 4;
    const int downParts = mxShape ? orderedParts : replayChunkExtents ? 9 : 4;
    constexpr float clamp = 0.02f, guard = -1799.125f, routeScale = 1.125f;
    constexpr std::uint64_t generation = 109u;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    const bool hopper = hardware.major == 9 && hardware.minor == 0;
    if (portable && hopper) GTEST_SKIP() << "SM90 owns the split arithmetic replays";
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));
    const auto span = []<class T>(DeviceBuffer<T> &b) { return std::span<T>{b.data, b.count}; };
    const auto compareBytes = []<class T>(const std::vector<T> &candidate, const std::vector<T> &control, const char *role) {
        ASSERT_EQ(candidate.size(), control.size());
        EXPECT_EQ(std::memcmp(candidate.data(), control.data(), candidate.size() * sizeof(T)), 0) << role;
    };

    DeviceBuffer<std::int32_t> live(3), tokens(capacity), hashTable(slots);
    if (hashedRoutes)
    {
        std::vector<std::int32_t> ids(capacity), hash(slots);
        for (int row = 0; row < capacity; ++row)
        {
            ids[row] = row;
            hash[row * topK] = 0;
            // Keep the first 128 chunk rows on two experts (all pairs on
            // Hopper), then introduce a third expert with a single ticket.
            hash[row * topK + 1] = row == (replayChunkExtents ? 128 : 0) ? 2 : 1;
        }
        upload(tokens, ids);
        upload(hashTable, hash);
    }
    const auto *const hash = hashedRoutes ? hashTable.data : nullptr;
    const auto *const hashTokens = hashedRoutes ? tokens.data : nullptr;
    const int hashVocabulary = hashedRoutes ? capacity : 0;
    const auto rows = llaminar2::DeviceRowRange::deviceCounted(capacity, live.data + 1);
    const RowExtent extent{capacity, live.data + 1};
    DeviceBuffer<float> attention(capacity * groups * groupWidth), residual(capacity * hc * width), layerTrunk(capacity * hc * width);
    constexpr int retained = 11, tapeLayers = 3, tapeOrdinal = 1;
    DeviceBuffer<float> hcTape(2 + retained * tapeLayers * width);
    const std::vector<float> guardedTape(hcTape.count, guard);
    DeviceBuffer<float> lowWeight(groups * rank * groupWidth), outWeight(width * groups * rank),
        mixWeight(mixWidth * hc * width);
    DeviceBuffer<std::uint16_t> lowWeightBF16(lowWeight.count), outWeightBF16(outWeight.count), mixWeightBF16(mixWeight.count);
    constexpr unsigned q8BlockBytes = 34, q8ValuesPerBlock = 32;
    DeviceBuffer<std::uint8_t> lowWeightQ8(groups * rank * (groupWidth / q8ValuesPerBlock) * q8BlockBytes);
    DeviceBuffer<float> low(capacity * groups * rank), wo(capacity * width), mixes(capacity * mixWidth),
        normalized(capacity * width), attnPost(capacity * hc), attnComb(capacity * hc * hc),
        ffnPost(capacity * hc), ffnComb(capacity * hc * hc), gain(width), mixScale(3), mixBase(mixWidth);
    DeviceBuffer<float> logits(capacity * experts), ids(slots), weights(slots), bias(experts);
    DeviceBuffer<std::uint16_t> routerGate(experts * width);
    DeviceBuffer<std::int8_t> hiddenCodes(capacity * width), swigluCodes(slots * intermediate);
    DeviceBuffer<float> hiddenScales(capacity * width / 32), swigluScales(slots * intermediate / 32),
        compact(slots * width), canonical(slots * width), routed(capacity * width), combined(capacity * width),
        sharedGate(capacity * intermediate), sharedUp(capacity * intermediate), shared(capacity * width),
        sharedScales(capacity * std::max(width, intermediate) / 32), partials(capacity * width * intermediate / 32);
    DeviceBuffer<std::int8_t> sharedCodes(capacity * std::max(width, intermediate));
    DeviceBuffer<std::int32_t> sharedSums(sharedScales.count);
    std::unique_ptr<CUDAPrefillContext, decltype(&cudaPrefillContext_destroy)> denseContext(
        cudaPrefillContext_create(ordinal), cudaPrefillContext_destroy);
    ASSERT_TRUE(denseContext);
    cudaPrefillContext_bindWorkspace(denseContext.get(), partials.data, partials.count * sizeof(float));
    DeviceBuffer<int> counts(experts), offsets(experts), groupedSlots(slots), inverse(slots), runtimeIDs(slots), runtimeOwners(slots);
    DeviceBuffer<float> groupedWeights(slots), runtimeWeights(slots);
    DeviceBuffer<std::uint32_t> directory(directoryCapacity + 1u), referenceDirectory(directoryCapacity);
    DeviceBuffer<DeviceNativeQuantisedMatrixDesc> gate(experts), up(experts), down(experts);
    using FloatMeta = llaminar2::DeviceMoEFloatingMatrixDesc;
    using Format = llaminar2::DeviceMoEWeightFormat;
    constexpr int floatIntermediate = 257;
    const auto floatMatrixSize = static_cast<std::size_t>(width) * floatIntermediate;
    DeviceBuffer<FloatMeta> floatGate(experts), floatUp(experts), floatDown(experts);
    DeviceBuffer<float> floatingF32(3 * floatMatrixSize), floatingSwiGLU(slots * floatIntermediate);
    DeviceBuffer<std::uint16_t> floatingF16(3 * floatMatrixSize);
    DeviceBuffer<DeviceMoELayerRuntime> runtime(1);
    DeviceBuffer<const float *> aRefs(1), bRefs(1);
    DeviceBuffer<float *> cRefs(1);

    std::vector<std::uint8_t> recordedQ8(lowWeightQ8.count);
    constexpr std::array<std::uint16_t, 6> scales{0x1400, 0x1700, 0x1980, 0x0001, 0x8000, 0x9a00};
    for (std::size_t block = 0; block < recordedQ8.size() / q8BlockBytes; ++block)
    {
        auto *const packed = recordedQ8.data() + block * q8BlockBytes;
        const auto scale = scales[block % scales.size()];
        packed[0] = static_cast<std::uint8_t>(scale);
        packed[1] = static_cast<std::uint8_t>(scale >> 8u);
        for (unsigned v = 0; v < q8ValuesPerBlock; ++v)
            packed[2 + v] = static_cast<std::uint8_t>(131u * block + 13u * v + 217u);
    }
    upload(lowWeightQ8, recordedQ8);
    const auto uploadBoth = [&](DeviceBuffer<float> &fp32, DeviceBuffer<std::uint16_t> &bf16,
                                unsigned seed, float scale) {
        const auto values = randomVector(fp32.count, seed, scale);
        std::vector<std::uint16_t> words;
        words.reserve(values.size());
        for (const float v : values) words.push_back(static_cast<std::uint16_t>(qat::bitsOf(v) >> 16));
        upload(fp32, values);
        upload(bf16, words);
    };
    uploadBoth(lowWeight, lowWeightBF16, 3218u, 0.07f);
    uploadBoth(outWeight, outWeightBF16, 3252u, 0.07f);
    const auto hostLowBF16 = download(lowWeightBF16), hostOutBF16 = download(outWeightBF16);
    const auto fp64Oracle = [](const float *a, const std::uint16_t *w, int k) {
        constexpr int blockWidth = 64, partitions = 8;
        const int blocks = (k + blockWidth - 1) / blockWidth;
        float accum = 0;
        for (int p = 0; p < partitions; ++p)
        {
            // High-precision test reference; no reuse of the device MMA or
            // its mapping. Round at the declared K partition boundary.
            long double partial = 0;
            const int begin = p * blocks / partitions * blockWidth;
            const int end = std::min(k, (p + 1) * blocks / partitions * blockWidth);
            for (int d = begin; d < end; ++d)
                partial += static_cast<long double>(a[d]) *
                    std::bit_cast<float>(static_cast<std::uint32_t>(w[d]) << 16);
            const float term = static_cast<float>(partial);
            accum = p == 0 ? term : accum + term;
        }
        return accum;
    };
    uploadBoth(mixWeight, mixWeightBF16, 9417u, 0.04f);
    upload(gain, std::vector<float>(width, 0.9375f));
    upload(mixScale, std::vector<float>{0.25f, 0.5f, 0.375f});
    upload(mixBase, randomVector(mixBase.count, 4146u, 0.18f));
    upload(attnPost, randomVector(attnPost.count, 4441u, 0.25f));
    upload(attnComb, randomVector(attnComb.count, 4447u, 0.25f));
    const std::array<float, 4> biases{1.0f, 0.125f, -0.75f, 0.0f};
    std::vector<float> selectionBias(experts, -0.75f);
    std::copy_n(biases.begin(), std::min(experts, static_cast<int>(biases.size())), selectionBias.begin());
    upload(bias, selectionBias);
    auto gateSource = randomVector(routerGate.count, 4057u, 0.063f);
    std::vector<std::uint16_t> gateBits;
    for (auto v : gateSource) gateBits.push_back(static_cast<std::uint16_t>(qat::bitsOf(v) >> 16));
    upload(routerGate, gateBits);

    const auto &nativeFormat = llaminar2::test::quantizedVerifierFormat(mxShape ? "MXFP4" : routerExperts ? "Q8_0" : "Q4_K");
    auto gateSourceTensor = nativeFormat.create({intermediate, width}, 9281u);
    auto upSourceTensor = nativeFormat.create({intermediate, width}, 9282u);
    auto downSourceTensor = nativeFormat.create({width, intermediate}, 9283u);
    auto preparedGate = llaminar2::test::makeGpuPreparedGemm(gateSourceTensor.get(), device, "dsv4.qfn.post.gate");
    auto preparedUp = llaminar2::test::makeGpuPreparedGemm(upSourceTensor.get(), device, "dsv4.qfn.post.up");
    auto preparedDown = llaminar2::test::makeGpuPreparedGemm(downSourceTensor.get(), device, "dsv4.qfn.post.down");
    DeviceNativeQuantisedMatrixDesc g{}, u{}, d{};
    ASSERT_TRUE(preparedGate.kernel->inspectPreparedNativeQuantisedMatrixDesc(g));
    ASSERT_TRUE(preparedUp.kernel->inspectPreparedNativeQuantisedMatrixDesc(u));
    ASSERT_TRUE(preparedDown.kernel->inspectPreparedNativeQuantisedMatrixDesc(d));
    if (mxShape && mxShape->edgeExponents)
    {
        // Every third K128 chunk gets E8M0 bytes outside the wide body's
        // exact power-of-two fold domain (2^-108, plus +0 columns), so warps
        // take the canonical fold there and the exact form on adjacent
        // chunks. The standalone oracle reads the same prepared bytes.
        for (const auto *m : {&g, &u, &d})
        {
            ASSERT_EQ(m->codebook_id, llaminar2::kNativeQuantisedMXFP4Codebook);
            std::vector<std::uint8_t> plane(std::size_t(m->n) * m->blocks_per_row);
            CUDA_OK(cudaMemcpy(plane.data(), m->scales, plane.size(), cudaMemcpyDeviceToHost));
            for (std::uint32_t b = 0; b < m->blocks_per_row; ++b)
                if ((b / 4u) % 3u == 1u)
                    for (std::uint32_t c = 0; c < m->n; ++c) plane[std::size_t(b) * m->n + c] = c % 5u ? 20u : 0u;
            CUDA_OK(cudaMemcpy(const_cast<void *>(m->scales), plane.data(), plane.size(), cudaMemcpyHostToDevice));
        }
    }

    using llaminar2::moe_runtime_abi::DeviceMoERuntimeHistogramBank;
    namespace history = llaminar2::moe_runtime_abi;
    DeviceBuffer<DeviceMoERuntimeHistogramBank> demandBanks(2);
    DeviceBuffer<std::uint32_t> demandWriter(1);
    std::vector<DeviceMoERuntimeHistogramBank> expectedDemand(2);
    upload(demandBanks, expectedDemand);
    std::vector<DeviceMoELayerRuntime> originalRuntime(1);
    auto &source = originalRuntime.front();
    source.active_epoch = 1u;
    source.expert_count = experts;
    source.top_k = topK;
    source.banks[0].epoch = 1u;
    source.banks[0].expert_count = experts;
    source.prefill_token_capacity = capacity;
    source.prefill_route_capacity = slots;
    source.route_expert_ids = runtimeIDs.data;
    source.route_participant_ids = runtimeOwners.data;
    source.route_weights = runtimeWeights.data;
    source.expert_counts = counts.data;
    source.expert_offsets = offsets.data;
    source.grouped_token_ids = groupedSlots.data;
    source.grouped_route_weights = groupedWeights.data;
    source.runtime_histogram_banks = demandBanks.data;
    source.runtime_histogram_active_bank = demandWriter.data;
    for (int i = 0; i < experts; ++i)
    {
        source.banks[0].local_compute_mask[i] = 1;
        source.banks[0].resident_participant_mask[i] = 1;
        source.banks[0].experts[i] = {.gate = g, .up = u, .down = d,
            .logical_expert_id = i, .owner_participant = 0, .local_slot = i};
    }
    upload(runtime, originalRuntime);

    using Weight = llaminar2::cuda::FloatingDecodeProjection;
    const HCWriteArgs attentionHC{extent, hc, width, wo.data, attnPost.data, attnComb.data, residual.data, layerTrunk.data};
    const HCReadArgs read{.extent = extent, .hc = hc, .hidden = width, .trunk = layerTrunk.data,
        .mixes = mixes.data, .scale = mixScale.data, .base = mixBase.data, .gain = gain.data,
        .output = normalized.data, .post = ffnPost.data, .comb = ffnComb.data};
    const HCWriteArgs terminal{extent, hc, width, combined.data, ffnPost.data, ffnComb.data, layerTrunk.data, layerTrunk.data};
    const auto &q8Format = llaminar2::test::quantizedVerifierFormat("Q8_0");
    auto q8GateSource = q8Format.create({intermediate, width}, 12101u);
    auto q8UpSource = q8Format.create({intermediate, width}, 12107u);
    auto q8DownSource = q8Format.create({width, intermediate}, 12109u);
    auto q8Gate = llaminar2::test::makeGpuPreparedGemm(q8GateSource.get(), device, "dsv4.qfn.post.q8-gate");
    auto q8Up = llaminar2::test::makeGpuPreparedGemm(q8UpSource.get(), device, "dsv4.qfn.post.q8-up");
    auto q8Down = llaminar2::test::makeGpuPreparedGemm(q8DownSource.get(), device, "dsv4.qfn.post.q8-down");
    DeviceNativeQuantisedMatrixDesc qg, qu, qd;
    ASSERT_TRUE(q8Gate.kernel->inspectPreparedNativeQuantisedMatrixDesc(qg));
    ASSERT_TRUE(q8Up.kernel->inspectPreparedNativeQuantisedMatrixDesc(qu));
    ASSERT_TRUE(q8Down.kernel->inspectPreparedNativeQuantisedMatrixDesc(qd));

    // Exercise both dense physical domains and each original floating route
    // family. Floating Gate/Up includes a partial final warp-column stripe.
    const auto packedRuntime = originalRuntime;
    // The same runtime as participant 0 of a two-way intermediate shard with `columns` local columns. A post that is prepared as
    // LocalIntermediateShard traps on a runtime without this record. Pointer-free test image: serving binds the authenticated family.
    const auto firstShardOf = [&](std::vector<DeviceMoELayerRuntime> image, int columns) {
        struct FragmentRecord
        {
            llaminar2::MoEOverlayJointRouteTarget target;
            std::uint32_t hidden, full, first, columns;
        };
        const FragmentRecord fragment{llaminar2::MoEOverlayJointRouteTarget::fromOriginalCohort(experts, 0, 0, 0),
            unsigned(width), unsigned(2 * columns), 0u, unsigned(columns)};
        auto &local = image.front();
        local.intermediate_shard = std::bit_cast<llaminar2::DeviceMoEIntermediateShardBinding>(fragment);
        local.participant_id = 0;
        local.participant_count = 2;
        auto &bank = local.banks[0];
        for (int e = 0; e < experts; ++e)
        {
            bank.resident_participant_mask[e] = 0;
            bank.overlay_route_participant[e] = fragment.target.cohortTarget();
            auto &record = bank.experts[e];
            record.owner_participant = -1;
            record.projection_set = llaminar2::DeviceMoEProjectionSet::IntermediateShard;
            using Flags = llaminar2::DeviceMoEExpertFlags;
            record.flags = llaminar2::toMoEExpertFlags(Flags::Valid | Flags::Resident | Flags::LocalCompute);
            EXPECT_EQ(llaminar2::selectMoEIntermediateShardRow(local.intermediate_shard, bank, e, 0).disposition,
                llaminar2::MoEIntermediateShardRowDisposition::Local);
        }
        return image;
    };
    struct RoutedCase
    {
        bool useQ8;
        Format format;
        const llaminar2::test::QuantizedVerifierFormatCase *packed;
        const llaminar2::test::QuantizedVerifierFormatCase *upPeer = nullptr;
    };
    std::vector<RoutedCase> cases;
    if (routerExperts || mxShape)
    {
        cases.push_back({true, Format::NativeQuantised, &nativeFormat});
        if (mxShape && width == 4096 && intermediate == 1024)
            cases.push_back({true, Format::NativeQuantised, &q8Format}); // Same wide ticket, complete canonical stripe bodies.
    }
    else
    {
        if (!replayChunkExtents)
            cases = {{false, Format::NativeQuantised, &nativeFormat}, {false, Format::FP32, nullptr},
                {true, Format::FP16, nullptr}, {true, Format::BF16, nullptr}};
        for (const auto &packed : llaminar2::test::quantizedVerifierFormats())
            cases.push_back({true, Format::NativeQuantised, &packed});
        const auto &iq4 = llaminar2::test::quantizedVerifierFormat("IQ4_NL");
        const auto &iq4xs = llaminar2::test::quantizedVerifierFormat("IQ4_XS");
        cases.push_back({true, Format::NativeQuantised, &iq4, &iq4xs});
        cases.push_back({true, Format::NativeQuantised, &iq4xs, &iq4});
    }
    if (mode == PackedPostReplay::JoinedGrid)
    {
        if (!hopper || !backend::prefillDecodedKVCompiled())
            GTEST_SKIP() << "Joined grid replay requires the counted Hopper roster";
        cases = {{true, Format::NativeQuantised, &nativeFormat}};
    }
    for (const auto [useQ8, routeFormat, packed, upPeer] : cases)
    {
        SCOPED_TRACE(useQ8 ? "Q8 dense native entry" : "general dense native entry");
        SCOPED_TRACE(packed ? packed->label : (routeFormat == Format::FP32 ? "FP32" :
            routeFormat == Format::FP16 ? "FP16" : "BF16"));
        SCOPED_TRACE(upPeer ? upPeer->label : "same Gate/Up codebook");
        originalRuntime = packedRuntime;
        const auto clampPolicy = llaminar2::ExpertSwiGLUActivationPolicy::fromOperandLimit(clamp);
        const bool floating = routeFormat != Format::NativeQuantised;
        backend::RoutedExpertPrefillProjection projection = backend::PackedExpertPrefillBinding{
            intermediate, gateParts, downParts, clampPolicy, span(directory), span(swigluCodes), span(swigluScales),
            span(compact), span(gate), span(up), span(down), span(hiddenCodes), span(hiddenScales)};
        std::vector<FloatMeta> fg(experts), fu(experts), fd(experts);
        DeviceNativeQuantisedMatrixDesc rg = g, ru = u, rd = d;
        std::vector<std::unique_ptr<llaminar2::TensorBase>> routedSources;
        std::vector<llaminar2::test::GpuPreparedGemm> routedWeights;
        if (packed && packed != &nativeFormat)
        {
            routedSources.push_back(packed->create({intermediate, width}, 9281u));
            routedSources.push_back((upPeer ? upPeer : packed)->create({intermediate, width}, 9282u));
            routedSources.push_back(packed->create({width, intermediate}, 9283u));
            std::vector<llaminar2::TensorBase *> original;
            for (const auto &tensor : routedSources) original.push_back(tensor.get());
            routedWeights = llaminar2::test::makeGpuPreparedGemmBatch(original, device, "dsv4.qfn.prefill.route");
            ASSERT_TRUE(routedWeights[0].kernel->inspectPreparedNativeQuantisedMatrixDesc(rg));
            ASSERT_TRUE(routedWeights[1].kernel->inspectPreparedNativeQuantisedMatrixDesc(ru));
            ASSERT_TRUE(routedWeights[2].kernel->inspectPreparedNativeQuantisedMatrixDesc(rd));
            for (int e = 0; e < experts; ++e)
            {
                auto &record = originalRuntime.front().banks[0].experts[e];
                record.gate = rg; record.up = ru; record.down = rd;
            }
        }
        if (packed)
        {
            ASSERT_EQ(rg.codebook_id, packed->device_execution_codebook_id);
            ASSERT_EQ(ru.codebook_id, (upPeer ? upPeer : packed)->device_execution_codebook_id);
            ASSERT_EQ(rd.codebook_id, packed->device_execution_codebook_id);
        }
        if (floating)
        {
            const auto dense = randomVector(3 * floatMatrixSize, 45297u, 0.125f);
            if (routeFormat == Format::FP32) upload(floatingF32, dense);
            else
            {
                std::vector<std::uint16_t> words(dense.size());
                for (std::size_t i = 0; i < words.size(); ++i)
                {
                    const auto bits = qat::bitsOf(dense[i]);
                    words[i] = routeFormat == Format::BF16 ? static_cast<std::uint16_t>(bits >> 16u)
                        : static_cast<std::uint16_t>(0x2800u | ((bits >> 16u) & 0x8000u) | ((bits >> 13u) & 0x3ffu));
                }
                upload(floatingF16, words);
            }
            const auto matrix = [&](unsigned i, int n, int k) {
                const auto offset = i * floatMatrixSize;
                return FloatMeta{routeFormat == Format::FP32 ? static_cast<const void *>(floatingF32.data + offset)
                    : static_cast<const void *>(floatingF16.data + offset), n, k};
            };
            for (int e = 0; e < experts; ++e)
            {
                fg[e] = matrix(e % 2, floatIntermediate, width);
                fu[e] = matrix(1 - e % 2, floatIntermediate, width);
                fd[e] = matrix(2, width, floatIntermediate);
                auto &record = originalRuntime.front().banks[0].experts[e];
                record.gate = {}; record.up = {}; record.down = {};
                record.floating_gate = fg[e]; record.floating_up = fu[e]; record.floating_down = fd[e];
                record.weight_format = routeFormat;
            }
            projection = backend::FloatingExpertPrefillBinding{floatIntermediate, routeFormat, clampPolicy,
                span(floatGate), span(floatUp), span(floatDown), span(floatingSwiGLU), span(compact)};
        }
        upload(runtime, originalRuntime);
        const auto sharedG = useQ8 ? qg : g, sharedU = useQ8 ? qu : u, sharedD = useQ8 ? qd : d;
        const bool bf16Wave = routeFormat == Format::BF16;
        const bool fp64Output = hopper && bf16Wave;
        const GroupedProjectionArgs grouped{extent, groups, rank, groupWidth,
            useQ8 ? WeightFormat::Q8_0 : bf16Wave ? WeightFormat::BF16 : WeightFormat::FP32,
            useQ8 ? static_cast<const void *>(lowWeightQ8.data) : bf16Wave ? static_cast<const void *>(lowWeightBF16.data)
                : static_cast<const void *>(lowWeight.data), attention.data, low.data};
        expectedDemand.assign(demandBanks.count, {});
        upload(demandBanks, expectedDemand);
        // The BF16 case also uses physical BF16 weights in the resident output
        // and FFN HC projection waves. Retain the standalone fixed-M oracle.
        const Weight outputProjection{bf16Wave ? Weight::Encoding::BF16 : Weight::Encoding::FP32,
            bf16Wave ? static_cast<const void *>(outWeightBF16.data) : outWeight.data, width, groups * rank};
        const Weight mixProjection{bf16Wave ? Weight::Encoding::BF16 : Weight::Encoding::FP32,
            bf16Wave ? static_cast<const void *>(mixWeightBF16.data) : mixWeight.data, mixWidth, hc * width};
        const backend::PackedPrefillPostAttentionBinding binding{
            .rows = rows,
            .attention = backend::DecodeOutputBinding{grouped, outputProjection, wo.data, attentionHC, {}, {}},
            .ffnMix = {mixProjection, mixes.data, mixWidth},
            .ffnRead = read,
            .router = {.gate = span(routerGate), .experts = experts, .topK = topK, .selectionBias = bias.data,
                .hashTable = hash, .tokenIDs = hashTokens, .hashVocabulary = hashVocabulary,
                .routeScale = routeScale, .logits = span(logits), .ids = span(ids), .weights = span(weights)},
            .routed = {.runtime = runtime.data, .expertCounts = span(counts), .expertOffsets = span(offsets),
                .groupedSlots = span(groupedSlots), .originalToGrouped = span(inverse), .groupedWeights = span(groupedWeights),
                .projection = projection,
                .routed = span(routed), .demand = llaminar2::MoEGroupedPlanDemand::OrdinaryPrefill},
            .shared = backend::DenseSharedPrefillBinding{
                {backend::NativeDecodeProjection{sharedG}, sharedGate.data, intermediate},
                {backend::NativeDecodeProjection{sharedU}, sharedUp.data, intermediate},
                {backend::NativeDecodeProjection{sharedD}, shared.data, width},
                llaminar2::ExpertSwiGLUActivationPolicy::fromOperandLimit(clamp), span(sharedCodes), span(sharedScales)},
            .combined = span(combined),
            .terminal = terminal, .boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::CompleteReplica},
        };
        auto foreign = binding;
        if (floating)
            std::get<backend::FloatingExpertPrefillBinding>(foreign.routed.projection).swiglu = span(floatingSwiGLU).first(1);
        else
            std::get<backend::PackedExpertPrefillBinding>(foreign.routed.projection).directory = span(directory).first(directoryCapacity);
        EXPECT_THROW(backend::PackedPrefillPostAttentionProgram::prepare(device, foreign, generation), std::invalid_argument);
        foreign = binding;
        foreign.routed.canonical = span(canonical);
        EXPECT_THROW(backend::PackedPrefillPostAttentionProgram::prepare(device, foreign, generation), std::invalid_argument);
        foreign = binding;
        foreign.routed.demand = llaminar2::MoEGroupedPlanDemand::DeferredAcceptedRows;
        EXPECT_THROW(backend::PackedPrefillPostAttentionProgram::prepare(device, foreign, generation), std::invalid_argument);
        const auto reserve = useQ8 ? llaminar2::NativeCoResidencyReservation::reserveProcessors(1u)
                                   : llaminar2::NativeCoResidencyReservation::none();
        const auto post = backend::PackedPrefillPostAttentionProgram::prepare(device, binding, generation, reserve);
        EXPECT_THROW(post.record(stream_, generation + 1u), std::invalid_argument);
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        post.record(stream_, generation);
        ASSERT_TRUE(graph.endCapture());
        EXPECT_EQ(graph.computeNodeCount(), 2u);
        ASSERT_TRUE(graph.instantiate());
        EXPECT_EQ(graph.loweredLiveLaunchSiteCount(), 1u);

        auto pairedBinding = binding;
        pairedBinding.dsparkTape = backend::DSparkHCTape{span(hcTape).subspan(1, hcTape.count - 2), retained, tapeLayers, tapeOrdinal};
        foreign = pairedBinding;
        foreign.dsparkTape->bank = {compact.data + 1, hcTape.count - 2};
        EXPECT_THROW((void)backend::PackedPrefillPostAttentionProgram::prepare(device, foreign, generation, reserve),
            std::invalid_argument);
        foreign = pairedBinding;
        foreign.boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::AcquiredRuntimeOwner};
        EXPECT_THROW((void)backend::PackedPrefillPostAttentionProgram::prepare(device, foreign, generation, reserve),
            std::invalid_argument);
        const auto paired = backend::PackedPrefillPostAttentionProgram::prepare(device, pairedBinding, generation, reserve);
        llaminar2::CUDAGraphCapture pairedGraph(stream_, ordinal);
        ASSERT_TRUE(pairedGraph.beginCapture());
        paired.record(stream_, generation);
        ASSERT_TRUE(pairedGraph.endCapture());
        ASSERT_EQ(pairedGraph.computeNodeCount(), graph.computeNodeCount());
        ASSERT_TRUE(pairedGraph.instantiate());
        EXPECT_EQ(pairedGraph.loweredLiveLaunchSiteCount(), graph.loweredLiveLaunchSiteCount());

        const auto &originalOutput = std::get<backend::DecodeOutputBinding>(binding.attention);
        backend::AttentionOutputPartialBinding partialBinding{grouped, originalOutput.outputWeights, span(wo), width, {}, {}};
        constexpr auto placement = llaminar2::deepseek4::PrefillWoPlacement::LocalTensorParallel;
        const bool splitWo = deepSeekV4OutputArithmetic(true, placement, hardware.major, hardware.minor) ==
                DeepSeekV4PrefillMember::CountedHopperSplitOutput && grouped.format == WeightFormat::BF16 && bf16Wave;
        DeviceBuffer<std::uint16_t> splitBank(splitWo ? prefillOutputSplitBytes(capacity, groups, groupWidth, groups*rank)/2u : 0u);
        if (splitWo) partialBinding.splitPlanes = span(splitBank);
        auto foreignCount = partialBinding;
        foreignCount.lowRank.extent.liveRows = live.data;
        EXPECT_THROW((void)backend::PrefillAttentionPartialProgram::prepare(device, rows, foreignCount, placement, generation, reserve),
            std::invalid_argument);
        constexpr int window = 11;
        const PackedKVEntryFormat rawFormat{128, 64};
        DeviceBuffer<float> rawKV(capacity * rawFormat.headDim);
        DeviceBuffer<std::int32_t> rawPositions(capacity);
        DeviceBuffer<std::uint8_t> rawRing(window * rawFormat.entryBytes() + 16);
        auto rawInputs = randomVector(rawKV.count, 772, 0.125f);
        std::vector<std::int32_t> rawPositionValues(capacity);
        for (int r = 0; r < capacity; ++r)
        {
            rawPositionValues[r] = 349 + r;
            qat::apply(ActivationQuant::FP8NopeBF16Rope, rawInputs.data() + r * rawFormat.headDim, rawFormat.headDim, rawFormat.ropeDim);
        }
        upload(rawKV, rawInputs);
        upload(rawPositions, rawPositionValues);
        const std::vector<std::uint8_t> rawPoison(rawRing.count, 0xc3u);
        const RawStoreArgs raw{extent, rawFormat, window, rawPositions.data, rawKV.data, rawRing.data + 8};
        partialBinding.raw = raw;
        auto foreignRaw = partialBinding;
        foreignRaw.raw->extent.liveRows = live.data;
        EXPECT_THROW((void)backend::PrefillAttentionPartialProgram::prepare(device, rows, foreignRaw, placement, generation, reserve),
            std::invalid_argument);
        const auto partial = backend::PrefillAttentionPartialProgram::prepare(device, rows, partialBinding, placement, generation, reserve);
        llaminar2::CUDAGraphCapture projectionGraph(stream_, ordinal);
        ASSERT_TRUE(projectionGraph.beginCapture());
        partial.record(stream_, generation);
        ASSERT_TRUE(projectionGraph.endCapture());
        EXPECT_EQ(projectionGraph.computeNodeCount(), 2u);
        ASSERT_TRUE(projectionGraph.instantiate());
        EXPECT_EQ(projectionGraph.loweredLiveLaunchSiteCount(), 1u);
        auto suffixBinding = binding;
        suffixBinding.attention = backend::ReducedAttentionHCBinding{attentionHC, {}, {}};
        foreign = suffixBinding;
        foreign.boundary = backend::DeviceOnlyPostAttention{backend::NativePrefillLocalOwnership::AcquiredRuntimeOwner};
        EXPECT_THROW((void)backend::PackedPrefillPostAttentionProgram::prepare(device, foreign, generation, reserve),
            std::invalid_argument);
        const auto suffix = backend::PackedPrefillPostAttentionProgram::prepare(device, suffixBinding, generation, reserve);
        llaminar2::CUDAGraphCapture suffixGraph(stream_, ordinal);
        ASSERT_TRUE(suffixGraph.beginCapture());
        suffix.record(stream_, generation);
        ASSERT_TRUE(suffixGraph.endCapture());
        EXPECT_EQ(suffixGraph.computeNodeCount(), 2u);
        ASSERT_TRUE(suffixGraph.instantiate());
        EXPECT_EQ(suffixGraph.loweredLiveLaunchSiteCount(), 1u);

#include "DeepSeekV4PortablePreSumReplay.inc"
#include "DeepSeekV4JoinedPrefillGridReplay.inc"

        if (mode == PackedPostReplay::JoinedGrid) return;

        const auto projectFloating = [&](const float *a, const Weight &b, float *c, int m, int n, int k) {
            const float *hostA[]{a}, *hostB[]{static_cast<const float *>(b.weights)};
            float *hostC[]{c};
            ASSERT_TRUE(cudaFp32_stage_batched_projection_pointers(aRefs.data, bRefs.data, cRefs.data,
                hostA, hostB, hostC, 1, ordinal, stream_));
            if (b.encoding == Weight::Encoding::BF16)
                ASSERT_TRUE(cudaFp32x16_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data,
                    m, n, k, 1, 1, ordinal, stream_));
            else
                ASSERT_TRUE(cudaFp32_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data, m, n, k, 1, ordinal, stream_));
        };
        const auto denseProject = [&](const DeviceNativeQuantisedMatrixDesc &w, float *out, int active) {
            ASSERT_TRUE(cudaNativeQuantisedPrefill_fp32_withPolicy(sharedCodes.data, w.payload,
                llaminar2::native_quantised_scale::metadataPlanes(w), out, sharedScales.data, sharedSums.data, active,
                w.n, w.k, 1.f, 0.f, nullptr, nullptr, w.codebook_id, w.arithmeticPolicyCodebookId(), ordinal,
                stream_, denseContext.get()));
        };
        const std::array observed{&low, &wo, &mixes, &normalized, &ffnPost, &ffnComb, &logits, &ids, &weights,
            &compact, &canonical, &routed, &combined, &layerTrunk, &hiddenScales, &swigluScales,
            &sharedGate, &sharedUp, &shared, &sharedScales, &floatingSwiGLU};
        constexpr int directoryGuard = -720113;
        const auto reset = [&] {
            for (auto *b : observed) upload(*b, std::vector<float>(b->count, guard));
            for (auto *b : {&counts, &offsets, &groupedSlots, &inverse, &runtimeIDs, &runtimeOwners})
                upload(*b, std::vector<int>(b->count, directoryGuard));
            for (auto *b : {&groupedWeights, &runtimeWeights})
                upload(*b, std::vector<float>(b->count, guard));
            upload(hiddenCodes, std::vector<std::int8_t>(hiddenCodes.count, -126));
            upload(swigluCodes, std::vector<std::int8_t>(swigluCodes.count, -126));
            upload(sharedCodes, std::vector<std::int8_t>(sharedCodes.count, -126));
            upload(directory, std::vector<std::uint32_t>(directory.count, 0xcac31462u));
        };

        const auto replayRegisterDown = [&] {
#include "DeepSeekV4RegisterDownReplay.inc"
        };
        ASSERT_NO_FATAL_FAILURE(replayRegisterDown());

        // The published two-card shard has 4096 activations and so sixteen ordered terms in each of 256 partitions.
        const bool publishedVerifier = mode == PackedPostReplay::PublishedVerifier;
        if (!floating && (!scheduleOnly || publishedVerifier))
        {
            // Reuse the recorded first trunk/input row without changing its
            // route law or borrowing the ordinary prefill count.
            using SharedFormat = llaminar2::DeviceMoEWeightFormat;
            // The published Vision-Exp target keeps its shared expert in BF16; the original triplet is never requantised.
            const auto floatingShared = [&](unsigned seed, std::size_t count) {
                auto values = randomVector(count, seed, 0.03125f);
                for (auto &v : values)
                    // FP16 has a smaller exponent range, so its cases keep only values that all three encodings hold exactly.
                    v = publishedVerifier && std::fabs(v) < 0x1p-13f ? 0.f : std::bit_cast<float>(std::bit_cast<std::uint32_t>(v) & 0xffff0000u);
                return values;
            };
            const auto fsG = floatingShared(881u, static_cast<std::size_t>(intermediate) * width);
            const auto fsU = floatingShared(882u, static_cast<std::size_t>(intermediate) * width);
            const auto fsD = floatingShared(883u, static_cast<std::size_t>(intermediate) * width);
            DeviceBuffer<float> wideG(fsG.size()), wideU(fsU.size()), wideD(fsD.size());
            DeviceBuffer<std::uint16_t> halfG(fsG.size()), halfU(fsU.size()), halfD(fsD.size());
            upload(wideG, fsG);
            upload(wideU, fsU);
            upload(wideD, fsD);
            const auto uploadHalf = [&](DeviceBuffer<std::uint16_t> &half, const std::vector<float> &values, SharedFormat format) {
                std::vector<std::uint16_t> words(values.size());
                for (std::size_t i = 0; i < values.size(); ++i)
                {
                    const auto bits = std::bit_cast<std::uint32_t>(values[i]), magnitude = bits & 0x7fffffffu;
                    const auto rebiased = magnitude ? (magnitude - (112u << 23u)) >> 13u : 0u;
                    words[i] = static_cast<std::uint16_t>(format == SharedFormat::BF16 ? bits >> 16u : ((bits >> 16u) & 0x8000u) | rebiased);
                }
                upload(half, words);
            };
            // Serial decode's law on the host: 256 ordered K partitions of FMAs, then the 128, 64, ... 1 tree.
            const auto serialDot = [](const float *x, const float *w, int reduction) {
                std::array<float, 256> sums{};
                for (int k = 0; k < reduction; ++k) sums[k % 256] = std::fma(x[k], w[k], sums[k % 256]);
                for (int stride = 128; stride > 0; stride /= 2)
                    for (int i = 0; i < stride; ++i) sums[i] += sums[i + stride];
                return sums[0];
            };
            const auto captureExact = [&](int widthRows, llaminar2::CUDAGraphCapture &capture, std::optional<SharedFormat> format) {
                auto exact = binding;
                const RowExtent fixed{widthRows, nullptr};
                exact.rows = llaminar2::DeviceRowRange::fullyActive(widthRows);
                auto &woPair = std::get<backend::DecodeOutputBinding>(exact.attention);
                woPair.lowRank.extent = fixed;
                woPair.trunk.extent = fixed;
                exact.ffnRead.extent = fixed;
                exact.terminal.extent = fixed;
                exact.routed.demand = llaminar2::MoEGroupedPlanDemand::None;
                exact.verifierShared = backend::GroupedVerifierSharedBinding{
                    sharedG, sharedU, sharedD, gateParts, downParts,
                    llaminar2::ExpertSwiGLUActivationPolicy::fromOperandLimit(clamp),
                    span(sharedCodes), span(sharedScales), span(shared)};
                if (format)
                {
                    const auto matrix = [&](auto &wide, auto &half, int n, int k) {
                        return llaminar2::DeviceMoEFloatingMatrixDesc{*format == SharedFormat::FP32
                            ? static_cast<const void *>(wide.data) : static_cast<const void *>(half.data), n, k};
                    };
                    exact.verifierShared = backend::FloatingVerifierSharedBinding{
                        matrix(wideG, halfG, intermediate, width), matrix(wideU, halfU, intermediate, width),
                        matrix(wideD, halfD, width, intermediate), *format,
                        llaminar2::ExpertSwiGLUActivationPolicy::fromOperandLimit(clamp), span(sharedGate), span(shared)};
                }
                exact.shared.reset();
                exact.dsparkTape = backend::DSparkHCTape{
                    span(hcTape).subspan(1, widthRows * tapeLayers * width), widthRows, tapeLayers, tapeOrdinal};
                const auto program = backend::PackedPrefillPostAttentionProgram::prepareExactVerifier(device, exact, generation);
                ASSERT_TRUE(capture.beginCapture());
                program.record(stream_, generation);
                ASSERT_TRUE(capture.endCapture());
                EXPECT_EQ(capture.computeNodeCount(), 1u);
                ASSERT_TRUE(capture.instantiate());
            };
            using Formats = std::vector<std::optional<SharedFormat>>;
            for (const auto format : publishedVerifier ? Formats{SharedFormat::BF16, SharedFormat::FP16, SharedFormat::FP32}
                                                       : Formats{std::nullopt, SharedFormat::BF16, SharedFormat::FP32})
            {
                SCOPED_TRACE(format ? static_cast<int>(*format) : -1);
                if (format && *format != SharedFormat::FP32)
                {
                    uploadHalf(halfG, fsG, *format);
                    uploadHalf(halfU, fsU, *format);
                    uploadHalf(halfD, fsD, *format);
                }
                llaminar2::CUDAGraphCapture groupedExact(stream_, ordinal), singletonExact(stream_, ordinal);
                ASSERT_NO_FATAL_FAILURE(captureExact(3, groupedExact, format));
                ASSERT_NO_FATAL_FAILURE(captureExact(1, singletonExact, format));
                std::vector<float> first;
                for (auto *capture : {&groupedExact, &singletonExact, &groupedExact})
                {
                    reset();
                    upload(attention, randomVector(attention.count, 541u, 0.71875f));
                    upload(residual, randomVector(residual.count, 542u, 0.21875f));
                    upload(hcTape, std::vector<float>(hcTape.count, guard));
                    ASSERT_TRUE(capture->launch());
                    const auto actual = download(layerTrunk);
                    auto expectedTape = std::vector<float>(hcTape.count, guard);
                    const int live = capture == &singletonExact ? 1 : 3;
                    for (int row = 0; row < live; ++row)
                        for (int col = 0; col < width; ++col)
                        {
                            float mean = actual[row * hc * width + col];
                            for (int lane = 1; lane < hc; ++lane)
                                mean += actual[(row * hc + lane) * width + col];
                            expectedTape[1 + (row * tapeLayers + tapeOrdinal) * width + col] = mean / hc;
                        }
                    const auto tape = download(hcTape);
                    EXPECT_EQ(std::memcmp(tape.data(), expectedTape.data(), tape.size() * sizeof(float)), 0);
                    const auto cells = static_cast<std::size_t>(capture == &singletonExact ? hc * width : 3 * hc * width);
                    ASSERT_TRUE(std::isfinite(actual.front()));
                    EXPECT_NE(actual.front(), guard);
                    EXPECT_TRUE(std::all_of(actual.begin() + cells, actual.end(), [&](float v) { return v == guard; }));
                    if (format)
                    {
                        const auto input = download(normalized), output = download(shared);
                        std::vector<float> middle(intermediate);
                        for (int row = 0; row < live; ++row)
                        {
                            const auto *x = input.data() + row * width;
                            for (int c = 0; c < intermediate; ++c)
                                middle[c] = llaminar2::device_swiglu_contract::swigluValue(
                                    serialDot(x, fsG.data() + static_cast<std::size_t>(c) * width, width),
                                    serialDot(x, fsU.data() + static_cast<std::size_t>(c) * width, width), clamp);
                            for (int c = 0; c < width; ++c)
                            {
                                const float want = 0.f + serialDot(middle.data(), fsD.data() + static_cast<std::size_t>(c) * intermediate, intermediate);
                                ASSERT_EQ(std::bit_cast<std::uint32_t>(output[row * width + c]), std::bit_cast<std::uint32_t>(want))
                                    << "floating shared expert differs from serial decode at row " << row << " column " << c;
                            }
                        }
                        EXPECT_TRUE(std::all_of(output.begin() + live * width, output.end(), [&](float v) { return v == guard; }));
                    }
                    if (first.empty()) first = actual;
                    else EXPECT_EQ(std::memcmp(first.data(), actual.data(), cells * sizeof(float)), 0);
                }
            }
        }

        if (publishedVerifier) return;

        struct RecordedRowPrefix { int active; unsigned seed; std::uint32_t writer; };
        constexpr auto collectDemand = history::makeHistogramWriterState(0, true);
        std::vector<RecordedRowPrefix> prefixes;
        if (replayChunkExtents)
        {
            // Same captured graph owns every width; the last repeat must not
            // inherit a directory or operand from the previous smaller run.
            // M64 tickets: 33 rows gives only singles, 128 only pairs,
            // 129 a mixed odd expert, 2049 exactly 33 tickets on expert 0.
            for (const int active : {4096, 33, 128, 129, 512, 0, 1024, 1536, 1, 2048, 2049, 2560, 3072, 3584, 4096})
                prefixes.push_back({active, static_cast<unsigned>(541 + active), collectDemand});
        }
        else if (routerExperts)
        {
            for (const int active : {67, 8, 9, 0, 1, 67})
                prefixes.push_back({active, static_cast<unsigned>(541 + active), collectDemand});
        }
        else if (mxShape)
        {
            for (const int active : {67, 65, 16, 17, 0, 1, 67})
                prefixes.push_back({active, static_cast<unsigned>(541 + active), collectDemand});
        }
        else
        {
            prefixes = {{67, 541u, collectDemand}, {7, 547u, history::makeHistogramWriterState(0, false)},
                {0, 0u, history::makeHistogramWriterState(1, true)}, {1, 551u, history::makeHistogramWriterState(1, true)},
                {2, 557u, history::makeHistogramWriterState(1, true)}, {4, 563u, collectDemand},
                {16, 569u, collectDemand}, {17, 571u, collectDemand}, {32, 577u, collectDemand},
                {33, 579u, collectDemand}, {64, 583u, collectDemand}, {65, 587u, collectDemand}, {67, 541u, collectDemand}};
        }
        std::vector<std::uint32_t> firstFullDirectory;
        for (const auto [active, seed, writer] : prefixes)
        {
            SCOPED_TRACE(active);
            const auto priorDemand = expectedDemand;
            upload(demandWriter, std::vector{writer});
            upload(attention, randomVector(attention.count, seed, 0.71875f));
            upload(residual, randomVector(residual.count, seed + 1u, 0.21875f));
            reset();
            std::vector<int> expectedCounts(experts, directoryGuard), expectedOffsets(experts, directoryGuard);
            std::vector<int> expectedSlots(slots, directoryGuard), expectedInverse(slots, directoryGuard);
            std::vector<int> expectedIDs(slots, directoryGuard), expectedOwners(slots, directoryGuard);
            std::vector<float> expectedOriginalWeights(slots, guard), expectedGroupedWeights(slots, guard);
            if (active)
            {
                // Replay original standalone operators at exact M. Only the test
                // oracle may observe intermediate device values to build its plan.
                const RowExtent fixed{active, nullptr};
                if (fp64Output)
                {
                    std::vector<float> localLow(low.count, guard), localOut(wo.count, guard);
                    if (useQ8)
                    {
                        // The mixed encoding still executes the original
                        // Q8 grouped stripe; only wo_b uses FP64 MMA here.
                        auto ga = grouped; ga.extent = fixed; gpu_->groupedProjection(ga, stream_);
                        localLow = download(low);
                    }
                    else
                    {
                        const auto input = download(attention);
                        for (int r = 0; r < active; ++r)
                            for (int group = 0; group < groups; ++group)
                                for (int c = 0; c < rank; ++c)
                                    localLow[(r * groups + group) * rank + c] = fp64Oracle(
                                        input.data() + (r * groups + group) * groupWidth,
                                        hostLowBF16.data() + (group * rank + c) * groupWidth, groupWidth);
                        upload(low, localLow);
                    }
                    for (int r = 0; r < active; ++r)
                        for (int c = 0; c < width; ++c)
                            localOut[r * width + c] = fp64Oracle(localLow.data() + r * groups * rank,
                                hostOutBF16.data() + c * groups * rank, groups * rank);
                    upload(wo, localOut);
                }
                else
                {
                    auto ga = grouped; ga.extent = fixed; gpu_->groupedProjection(ga, stream_);
                    ASSERT_NO_FATAL_FAILURE(projectFloating(low.data, outputProjection, wo.data, active, width, groups * rank));
                }
                auto ah = attentionHC; ah.extent = fixed; gpu_->hcWrite(ah, stream_);
                ASSERT_NO_FATAL_FAILURE(projectFloating(layerTrunk.data, mixProjection, mixes.data, active, mixWidth, hc * width));
                auto rh = read; rh.extent = fixed; gpu_->hcRead(rh, stream_);
                ASSERT_TRUE(cudaMoE_route_logits_bf16(normalized.data, routerGate.data, logits.data, active, width, experts, ordinal, stream_));
                ASSERT_TRUE(cudaMoE_scored_router_logit_transform(logits.data, active, experts, topK, bias.data,
                    hash, hashVocabulary, hashTokens, nullptr, ordinal, stream_, nullptr, 0, 0));
                ASSERT_TRUE(cudaMoE_softmax_topk(logits.data, ids.data, weights.data, active, experts, topK, true,
                    ordinal, stream_, nullptr));
                ASSERT_TRUE(cudaMoE_scale_route_weights(weights.data, active, topK, routeScale, nullptr, ordinal, stream_));
                const auto selected = download(ids), selectedWeights = download(weights);
                std::vector<int> sourceSlots, groupCounts(experts), groupOffsets(experts);
                std::vector<float> groupWeights;
                for (int e = 0; e < experts; ++e)
                {
                    groupOffsets[e] = static_cast<int>(sourceSlots.size());
                    for (int slot = 0; slot < active * topK; ++slot)
                        if (selected[slot] == e)
                        {
                            sourceSlots.push_back(slot);
                            groupWeights.push_back(selectedWeights[slot]);
                            ++groupCounts[e];
                        }
                }
                ASSERT_EQ(sourceSlots.size(), active * topK);
                if (hashedRoutes)
                {
                    const int singleton = replayChunkExtents && active <= 128 ? 0 : 1;
                    ASSERT_EQ(groupCounts, (std::vector<int>{active, active - singleton, singleton, 0}));
                }
                expectedCounts = groupCounts;
                expectedOffsets = groupOffsets;
                std::copy(sourceSlots.begin(), sourceSlots.end(), expectedSlots.begin());
                std::copy(groupWeights.begin(), groupWeights.end(), expectedGroupedWeights.begin());
                for (int position = 0; position < active * topK; ++position)
                {
                    expectedInverse[sourceSlots[position]] = position;
                    expectedIDs[position] = static_cast<int>(selected[position]);
                    expectedOwners[position] = 0;
                    expectedOriginalWeights[position] = selectedWeights[position];
                }
                if (history::histogramWriterAdmitsRows(writer))
                {
                    auto &want = expectedDemand[history::histogramWriterBank(writer)];
                    for (int e = 0; e < experts; ++e)
                    {
                        want.selected[1][e] += groupCounts[e];
                        want.local[1][e] += groupCounts[e];
                    }
                }
                upload(counts, groupCounts); upload(offsets, groupOffsets);
                upload(groupedSlots, sourceSlots); upload(groupedWeights, groupWeights);
                if (floating)
                {
                    upload(inverse, expectedInverse);
                    upload(runtimeIDs, expectedIDs);
                    upload(floatGate, fg); upload(floatUp, fu); upload(floatDown, fd);
                    // The retired standalone floating kernel supplies the
                    // original per-route weighted scalar, before the fold.
                    ASSERT_TRUE(cudaMoE_grouped_floating_prefill_pipeline(normalized.data, floatGate.data, floatUp.data,
                        floatDown.data, inverse.data, runtimeIDs.data, groupedWeights.data, floatingSwiGLU.data,
                        nullptr, canonical.data, active, active * topK, topK, width, floatIntermediate, experts,
                        routeFormat, ordinal, stream_, llaminar2::MoEPrefillProjectionExecution::complete(width), clamp));
                    const auto originalTerms = download(canonical);
                    std::vector<float> packedTerms(slots * width, guard);
                    for (int i = 0; i < active * topK; ++i)
                        std::copy_n(originalTerms.data() + sourceSlots[i] * width, width, packedTerms.data() + i * width);
                    upload(compact, packedTerms);
                    upload(canonical, std::vector<float>(canonical.count, guard));
                }
                else
                {
                    upload(gate, std::vector<DeviceNativeQuantisedMatrixDesc>(experts, rg));
                    upload(up, std::vector<DeviceNativeQuantisedMatrixDesc>(experts, ru));
                    upload(down, std::vector<DeviceNativeQuantisedMatrixDesc>(experts, rd));
                    const auto x = download(normalized);
                    std::vector<std::int8_t> codeOracle(active * width);
                    std::vector<float> scaleOracle(active * width / 32);
                    for (std::size_t packet = 0; packet < scaleOracle.size(); ++packet)
                    {
                        float peak = 0.f;
                        for (unsigned lane = 0; lane < 32u; ++lane) peak = q8::maximumAbsoluteValue(peak, x[packet * 32u + lane]);
                        const float s = q8::scale(peak);
                        scaleOracle[packet] = s;
                        for (unsigned lane = 0; lane < 32u; ++lane) codeOracle[packet * 32u + lane] = q8::quantize(x[packet * 32u + lane], s);
                    }
                    upload(hiddenCodes, codeOracle); upload(hiddenScales, scaleOracle);
                    constexpr auto c = moe::GroupedImmaColumns::Columns32;
                    const auto sourceRows = llaminar2::MoEGroupedSourceRows::routeIndices(groupedSlots.data, active, topK);
                    ASSERT_TRUE(cudaMoEGroupedImma_buildDirectory(counts.data, referenceDirectory.data, experts, active * topK,
                        directoryCapacity, llaminar2::cuda::moe::kGroupedImmaTileRows, ordinal, stream_));
                    ASSERT_TRUE(cudaMoEGroupedImma_projectGateUpSwiGlu(hiddenCodes.data, hiddenScales.data, sourceRows,
                        gate.data, up.data, counts.data, offsets.data, referenceDirectory.data, swigluCodes.data, swigluScales.data,
                        directoryCapacity, experts, active * topK, intermediate, width,
                        (1u << rg.codebook_id) | (1u << ru.codebook_id), gateParts,
                        c, moe::GroupedImmaGateUpSchedule::PairedProjections, ordinal, stream_, clamp));
                    ASSERT_TRUE(cudaMoEGroupedImma_project(swigluCodes.data, swigluScales.data, down.data, counts.data,
                        offsets.data, referenceDirectory.data, groupedWeights.data, compact.data, directoryCapacity, experts,
                        active * topK, width, intermediate, 1u << rd.codebook_id, downParts, c,
                        llaminar2::cuda::moe::kGroupedImmaTileRows, ordinal, stream_));
                }
                const auto compactReference = download(compact);
                std::vector<float> canonicalReference(active * topK * width), routedReference(active * width);
                for (std::size_t i = 0; i < sourceSlots.size(); ++i)
                    std::copy_n(compactReference.data() + i * width, width, canonicalReference.data() + sourceSlots[i] * width);
                for (int row = 0; row < active; ++row)
                    for (int col = 0; col < width; ++col)
                        routedReference[row * width + col] = llaminar2::device_ordered_route_fold::sum(
                            canonicalReference.data() + row * topK * width + col, width, topK);
                // The original shared path uses dense K32/SwiGLU and prepared
                // dense projection policy. It is not a one-expert grouped route.
                ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwiseWithSums(normalized.data, sharedCodes.data,
                    sharedScales.data, sharedSums.data, active, width, ordinal, stream_));
                ASSERT_NO_FATAL_FAILURE(denseProject(sharedG, sharedGate.data, active));
                ASSERT_NO_FATAL_FAILURE(denseProject(sharedU, sharedUp.data, active));
                ASSERT_TRUE(cudaMoE_swiglu_clamp_operands(sharedGate.data, sharedUp.data, active * intermediate,
                    clamp, ordinal, stream_));
                ASSERT_TRUE(cudaOps_fused_swiglu_quantize_blockwise_with_sums(sharedGate.data, sharedUp.data,
                    sharedCodes.data, sharedScales.data, sharedSums.data, active, intermediate, ordinal, stream_));
                ASSERT_NO_FATAL_FAILURE(denseProject(sharedD, shared.data, active));
                auto combinedReference = download(shared);
                for (int i = 0; i < active * width; ++i) combinedReference[i] += routedReference[i];
                // The serial-order reference uses original-slot products. The
                // device-only production body must not materialize that mirror.
                upload(routed, routedReference); upload(combined, combinedReference);
                auto th = terminal; th.extent = fixed; gpu_->hcWrite(th, stream_);
            }
            std::vector<std::vector<float>> reference;
            for (auto *b : observed) reference.push_back(download(*b));
            const auto codeReference = download(hiddenCodes), swigluReference = download(swigluCodes);
            const auto sharedCodeReference = download(sharedCodes);
            upload(live, std::vector<std::int32_t>{701, active, 903});
            // Pairing/tape and the component boundary checks belong to the
            // short all-format replay. The large sweep checks every routed
            // format and width directly, without copying those banks again
            // for orthogonal graph roles.
            if (!scheduleOnly)
            {
                const auto nativeTrunk = download(layerTrunk);
                auto expectedTape = guardedTape;
                const auto keep = std::min(active, retained);
                for (int row = 0; row < keep; ++row)
                    for (int col = 0; col < width; ++col)
                    {
                        const auto src = (active - keep + row) * hc * width + col;
                        float mean = nativeTrunk[src];
                        for (int lane = 1; lane < hc; ++lane) mean += nativeTrunk[src + lane * width];
                        expectedTape[1 + (row * tapeLayers + tapeOrdinal) * width + col] = mean / hc;
                    }
                reset();
                upload(hcTape, guardedTape);
                ASSERT_TRUE(pairedGraph.launch());
                ASSERT_NO_FATAL_FAILURE(compareBytes(download(hcTape), expectedTape, "same-write DSpark HC tape and guards"));
                for (std::size_t i = 0; i < observed.size(); ++i)
                    ASSERT_NO_FATAL_FAILURE(compareBytes(download(*observed[i]), reference[i], "paired post FP32 bank"));
                const auto pairedDemand = download(demandBanks);
                EXPECT_EQ(std::memcmp(pairedDemand.data(), expectedDemand.data(), pairedDemand.size() * sizeof(pairedDemand.front())), 0)
                    << "Paired and ordinary execute the same original demand law";
                upload(demandBanks, priorDemand);
            }
            reset();
            ASSERT_TRUE(graph.launch());
            for (std::size_t i = 0; i < observed.size(); ++i)
            {
                SCOPED_TRACE(i);
                ASSERT_NO_FATAL_FAILURE(compareBytes(download(*observed[i]), reference[i], "post FP32 bank"));
            }
            ASSERT_NO_FATAL_FAILURE(compareBytes(download(hiddenCodes), codeReference, "expert hidden K32"));
            ASSERT_NO_FATAL_FAILURE(compareBytes(download(swigluCodes), swigluReference, "expert SwiGLU K32"));
            ASSERT_NO_FATAL_FAILURE(compareBytes(download(sharedCodes), sharedCodeReference, "dense shared SwiGLU K32"));
            EXPECT_EQ(download(live), (std::vector<std::int32_t>{701, active, 903}));
            EXPECT_EQ(download(counts), expectedCounts);
            EXPECT_EQ(download(offsets), expectedOffsets);
            EXPECT_EQ(download(groupedSlots), expectedSlots);
            EXPECT_EQ(download(inverse), expectedInverse);
            EXPECT_EQ(download(runtimeIDs), expectedIDs);
            EXPECT_EQ(download(runtimeOwners), expectedOwners);
            ASSERT_NO_FATAL_FAILURE(compareBytes(download(runtimeWeights), expectedOriginalWeights, "original route weights"));
            ASSERT_NO_FATAL_FAILURE(compareBytes(download(groupedWeights), expectedGroupedWeights, "grouped route weights"));
            const auto demand = download(demandBanks);
            EXPECT_EQ(std::memcmp(demand.data(), expectedDemand.data(), demand.size() * sizeof(demand.front())), 0)
                << "Only the admitted original prefill writer bank may receive selected/local live routes";
            const auto after = download(directory);
            if (!active || floating)
                EXPECT_TRUE(std::all_of(after.begin(), after.end(), [](auto value) { return value == 0xcac31462u; }));
            else
            {
                std::vector<std::uint32_t> expectedDirectory{0};
                const int ticketRows = hopper ? 64 : 32;
                for (int e = 0; e < experts; ++e)
                    for (int first = 0; first < expectedCounts[e]; first += ticketRows)
                        expectedDirectory.push_back(static_cast<unsigned>(first * 1024 + e));
                ASSERT_EQ(after[0], expectedDirectory.size() - 1);
                ASSERT_LT(after[0], after.size());
                EXPECT_TRUE(std::is_permutation(expectedDirectory.begin() + 1, expectedDirectory.end(), after.begin() + 1))
                    << "every original expert/row interval exactly once";
                if (replayChunkExtents && active == capacity)
                {
                    if (firstFullDirectory.empty()) firstFullDirectory = after;
                    else EXPECT_EQ(after, firstFullDirectory) << "repeat after reset and smaller live prefixes";
                }
                if (hopper)
                {
                    const auto priority = [&](unsigned word) {
                        const int count = expectedCounts[word % 1024], row = int(word / 1024);
                        const int partner = ((row / ticketRows) ^ 1) * ticketRows;
                        if (partner < count) return 5;
                        return (count - row + 15) / 16;
                    };
                    std::stable_sort(expectedDirectory.begin() + 1, expectedDirectory.end(),
                        [&](unsigned lhs, unsigned rhs) { return priority(lhs) > priority(rhs); });
                }
                expectedDirectory[0] = expectedDirectory.size() - 1;
                ASSERT_LE(expectedDirectory[0], directoryCapacity);
                expectedDirectory.resize(directory.count, 0xcac31462u);
                EXPECT_EQ(after, expectedDirectory) << "exact live intervals, untouched suffix";
            }
            if (scheduleOnly) continue;
            // Replay the component boundary through the same positive and
            // empty prefixes. The partial producer has no FFN or residual edge.
            reset();
            const auto trunkBefore = download(residual);
            upload(rawRing, rawPoison);
            if (active)
            {
                auto oracle = raw;
                oracle.extent = {active, nullptr};
                gpu_->rawStore(oracle, stream_);
            }
            const auto rawReference = download(rawRing);
            upload(rawRing, rawPoison);
            ASSERT_TRUE(projectionGraph.launch());
            EXPECT_EQ(download(rawRing), rawReference) << "original post-attention raw ring bytes and guards";
            if (splitWo)
            {
                const auto input = download(attention), candLow = download(low), candOut = download(wo);
                for (int r = 0; r < active; ++r)
                {
                    for (int g = 0; g < groups; ++g)
                        for (int c = 0; c < rank; ++c)
                        {
                            const int col = g*rank+c;
                            const float oracle = replaySingleTermDot(input.data()+(r*groups+g)*groupWidth,
                                hostLowBF16.data()+(g*rank+c)*groupWidth,groupWidth);
                            EXPECT_NEAR(candLow[r*groups*rank+col],oracle,3e-5f);
                        }
                    // Wo_B rounds the actual FP32 Wo_A publication, not an
                    // oracle value potentially on the other side of a tie.
                    for (int c = 0; c < width; ++c)
                        EXPECT_NEAR(candOut[r*width+c],replaySingleTermDot(candLow.data()+r*groups*rank,
                            hostOutBF16.data()+c*groups*rank,groups*rank),1e-4f);
                }
                EXPECT_TRUE(std::all_of(candLow.begin()+active*groups*rank,candLow.end(),[&](float v){return v==guard;}));
                EXPECT_TRUE(std::all_of(candOut.begin()+active*width,candOut.end(),[&](float v){return v==guard;}));
            }
            else
            {
                ASSERT_NO_FATAL_FAILURE(compareBytes(download(low), reference[0], "partial low-rank stripe and tail"));
                ASSERT_NO_FATAL_FAILURE(compareBytes(download(wo), reference[1], "FP32 wo_b partial and tail"));
            }
            ASSERT_NO_FATAL_FAILURE(compareBytes(download(residual), trunkBefore, "pre-collective residual"));
            EXPECT_EQ(download(layerTrunk), std::vector<float>(layerTrunk.count, guard));
            // Supply a recorded complete wo_b as input, not a local fake
            // collective. A suffix that accidentally reprojects would write
            // the guarded low-rank stripe, which it does not own.
            reset();
            upload(wo, reference[1]);
            ASSERT_TRUE(suffixGraph.launch());
            EXPECT_EQ(download(low), std::vector<float>(low.count, guard));
            for (std::size_t i = 1; i < observed.size(); ++i)
                ASSERT_NO_FATAL_FAILURE(compareBytes(download(*observed[i]), reference[i], "post-reduction suffix FP32 bank"));
            // The component replay is an independent transaction; restore the
            // cumulative history belonging to the original graph above.
            upload(demandBanks, expectedDemand);
        }
    }
}

/** @test Retained positive and empty post replays match standalone projection and all original routed codebooks. */
TEST_F(DeepSeekV4CUDAKernels, PackedPrefillPostAttentionReplay)
{
    replayPackedPrefillPost(67, false);
}

/** @test Retained routed replay exercises each chunk width and mixed positive/empty expert intervals. */
TEST_F(DeepSeekV4CUDAKernels, PackedPrefillRoutedChunkReplay)
{
    replayPackedPrefillPost(4096, true);
}

/** @test A single packed expert binding witnesses the four-role joined TP grid. */
TEST_F(DeepSeekV4CUDAKernels, PortablePreSumReplay)
{
    replayPackedPrefillPost(33, true, 0, std::nullopt, PackedPostReplay::PortablePreSum);
}

TEST_F(DeepSeekV4CUDAKernels, JoinedPrefillGridReplay)
{
    replayPackedPrefillPost(33, true, 0, std::nullopt, PackedPostReplay::JoinedGrid);
}

/** @test Full router tiles, row/expert/K tails and empty resets retain original router and post words. */
TEST_F(DeepSeekV4CUDAKernels, PackedPrefillRouterTileReplay)
{
    constexpr int maxExperts = llaminar2::moe_runtime_abi::kMaxExperts;
    for (const int experts : {1, 7, 8, 9, 17, 257, maxExperts - 1, maxExperts})
    {
        SCOPED_TRACE(experts);
        ASSERT_NO_FATAL_FAILURE(replayPackedPrefillPost(67, false, experts));
    }
}

/** @test At the published two-card shape, BF16, FP16 and FP32 shared experts of the exact verifier equal serial arithmetic. */
TEST_F(DeepSeekV4CUDAKernels, ExactVerifierPublishedSharedReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayPackedPrefillPost(67, false, 0, RoutedMXFP4Shape{4096, 1024}, PackedPostReplay::PublishedVerifier));
}

/** @test Live MXFP4 fixed K32 partitions and adjacent generic tails preserve the original words. */
TEST_F(DeepSeekV4CUDAKernels, PackedPrefillRoutedMXFP4ShapeReplay)
{
    // Exercise both hot projections, then one hot and one generic projection
    // in the same captured parent. K=1056 has 33 K32 blocks, so an odd
    // partition must use the general projection. N=4128 leaves 32 columns
    // on the register-total path; both compare every live word and guard.
    // The edge-exponent copy mixes the wide body's exact power-of-two fold
    // with its canonical fold inside one ticket, on both Gate/Up and Down.
    for (const auto shape : {RoutedMXFP4Shape{4096, 1024}, RoutedMXFP4Shape{4096, 1056},
                           RoutedMXFP4Shape{4128, 1024}, RoutedMXFP4Shape{4096, 1024, true}})
    {
        SCOPED_TRACE(::testing::Message() << shape.hidden << 'x' << shape.intermediate << (shape.edgeExponents ? " edge" : ""));
        // Exercise the paired-shared entry on 33 tickets of one expert,
        // with a one-row final tile. Its dense shared geometry fixes N=4096.
        const int rows = shape.hidden == 4096 && shape.intermediate == 1024 ? 2049 : 67;
        ASSERT_NO_FATAL_FAILURE(replayPackedPrefillPost(rows, false, 0, shape));
    }
}
