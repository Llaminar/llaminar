/**
 * @file DeepSeekV4PrefillIngressReplay.inc
 * @brief Replay original fixed-format operands and live position prefixes through the retained ingress.
 *
 * The scope is its numerical and compact-bank cut, not complete serving. The
 * original separate arithmetic and pool/carry programs serve as controls;
 * dirty guards authenticate empty and shrinking native replay.
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngress.h"
#include <bit>
#include <cstdio>
#include <utility>

template<bool ExactQueryA> void DeepSeekV4CUDAKernels::replayResidentPrefillIngress()
{
    namespace backend = llaminar2::deepseek4::cuda;
    namespace projection = llaminar2::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));
    // The BF16 fixture deliberately crosses both K256 and N8 tails, as well
    // as M8 tails. Full model-shaped weights are covered by the body A/B.
    static constexpr int hidden = ExactQueryA ? 544 : 256;
    constexpr int rank = ExactQueryA ? 163 : 160;
    constexpr int hc = 4, mixWidth = (2 + hc) * hc, heads = 3, dim = 128;
    constexpr int idxHeads = 11, idxDim = 128, wide = 2 * dim; // Single-row replay leaves a partial head tile.
    cudaDeviceProp hardware{};
    CUDA_OK(cudaGetDeviceProperties(&hardware, ordinal));
    const bool hopper = hardware.major == 9 && hardware.minor == 0;
    constexpr int capacity = ExactQueryA ? 512 : 19;
    DeviceBuffer<std::int32_t> count(3);
    const RowExtent row{capacity, count.data + 1};
    const auto live = llaminar2::DeviceRowRange::deviceCounted(capacity, count.data + 1);
    enum Region { Mixes, Normalized, Post, Comb, QueryA, QueryB, RawKV, CompKV, CompScore,
                  IndexKV, IndexScore, IndexWeights, IndexQuery, RegionCount };
    const std::array<int, RegionCount> widths{mixWidth, hidden, hc, hc * hc, rank, heads * dim, dim,
        wide, wide, 2 * idxDim, 2 * idxDim, idxHeads, idxHeads * idxDim};
    std::array<std::unique_ptr<DeviceBuffer<float>>, RegionCount> banks;
    for (unsigned i = 0u; i < RegionCount; ++i)
        banks[i] = std::make_unique<DeviceBuffer<float>>(capacity * widths[i] + 2u);
    const auto ptr = [&](Region region) { return banks[region]->data + 1; };
    DeviceBuffer<float> trunk(capacity * hc * hidden), scale(3), base(mixWidth), gain(hidden), queryGain(rank), rawGain(dim);
    DeviceBuffer<float> reducedFFN(capacity * hidden);
    upload(reducedFFN, randomVector(reducedFFN.count, 1114, 0.125f));
    DeviceBuffer<std::int32_t> positions(capacity);
    DeviceBuffer<float> matrix(heads * dim * hc * hidden), partials(capacity * 2u * dim * hidden / 32u);
    DeviceBuffer<std::uint16_t> halfMatrix(heads * dim * rank);
    DeviceBuffer<std::int8_t> codes(capacity * hidden);
    DeviceBuffer<float> scales(capacity * hidden / 32);
    DeviceBuffer<std::int32_t> sums(scales.count);
    DeviceBuffer<const float *> aRefs(1), bRefs(1);
    DeviceBuffer<float *> cRefs(1);
    upload(matrix, randomVector(matrix.count, 942, 0.02f));
    std::vector<std::uint16_t> half(halfMatrix.count);
    const auto halfReference = randomVector(half.size(), 921, 0.03f);
    for (std::size_t word = 0; word < half.size(); ++word)
        half[word] = static_cast<std::uint16_t>(qat::bitsOf(halfReference[word]) >> 16);
    upload(halfMatrix, half);
    upload(scale, std::vector<float>{0.25f, 0.50f, 0.375f});
    upload(base, randomVector(base.count, 934, 0.05f));
    upload(gain, std::vector<float>(gain.count, 0.875f));
    upload(queryGain, std::vector<float>(queryGain.count, 1.125f));
    upload(rawGain, std::vector<float>(rawGain.count, 0.93125f));
    const auto positiveRope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const RopePolicy noRope{};
    const auto projected = [&](Region r, int width) {
        return backend::DecodeProjectionOutput{projection::FloatingDecodeProjection{
            projection::FloatingDecodeProjection::Encoding::FP32, matrix.data, widths[r], width}, ptr(r), widths[r]};
    };
    // Keep the original packed fixture alive. The exact normalized roles
    // use distinct BF16 operands and cross a K256 boundary in every role.
    using Enc = projection::FloatingDecodeProjection::Encoding;
    constexpr std::array normalizedRoles{QueryA, RawKV, CompKV, CompScore, IndexKV, IndexScore, IndexWeights};
    constexpr std::array roleNames{"q_a", "kv", "comp_kv", "comp_gate", "idx_kv", "idx_gate", "idx_w"};
    std::array<std::unique_ptr<DeviceBuffer<std::uint16_t>>, RegionCount> normalizedWeights;
    std::array<std::vector<std::uint16_t>, RegionCount> originalWeights;
    const auto normalizedProjection = [&](Region r, int columns) {
        if constexpr (ExactQueryA)
            return backend::DecodeProjectionOutput{projection::FloatingDecodeProjection{
                Enc::BF16, normalizedWeights[r]->data, columns, hidden}, ptr(r), columns};
        else
            return backend::DecodeProjectionOutput{projection::FloatingDecodeProjection{
                Enc::FP32, matrix.data, columns, hidden}, ptr(r), columns};
    };
    auto queryA = projected(QueryA, hidden), rawKV = projected(RawKV, hidden);
    decltype(llaminar2::test::quantizedVerifierFormat("Q8_0").create({rank, hidden}, 207)) nativeA, nativeKV;
    std::optional<llaminar2::test::GpuPreparedGemm> preparedA, preparedKV;
    if constexpr (ExactQueryA)
    {
        static_assert(hidden > 512 && hidden % 256 != 0 && rank % 8 != 0 && idxHeads % 8 != 0);
        for (std::size_t slot = 0; slot < normalizedRoles.size(); ++slot)
        {
            const auto r = normalizedRoles[slot];
            auto &buffer = normalizedWeights[r] = std::make_unique<DeviceBuffer<std::uint16_t>>(widths[r] * hidden);
            auto &bf16 = originalWeights[r];
            const auto weights = randomVector(buffer->count, 920 + 17 * static_cast<int>(slot), 0.03f);
            bf16.resize(weights.size());
            std::transform(weights.begin(), weights.end(), bf16.begin(), [](float w) {
                return static_cast<std::uint16_t>(qat::bitsOf(w) >> 16);
            });
            upload(*buffer, bf16);
        }
        queryA = normalizedProjection(QueryA, rank);
        rawKV = normalizedProjection(RawKV, dim);
    }
    else
    {
        nativeA = llaminar2::test::quantizedVerifierFormat("Q8_0").create({rank, hidden}, 207);
        preparedA.emplace(llaminar2::test::makeGpuPreparedGemm(nativeA.get(), device, "dsv4.qfn.ingress.queryA"));
        nativeKV = llaminar2::test::quantizedVerifierFormat("Q4_K").create({dim, hidden}, 208);
        preparedKV.emplace(llaminar2::test::makeGpuPreparedGemm(nativeKV.get(), device, "dsv4.qfn.ingress.rawKV"));
        llaminar2::DeviceNativeQuantisedMatrixDesc aDesc, kvDesc;
        ASSERT_TRUE(preparedA->kernel->inspectPreparedNativeQuantisedMatrixDesc(aDesc));
        ASSERT_TRUE(preparedKV->kernel->inspectPreparedNativeQuantisedMatrixDesc(kvDesc));
        queryA.weights = projection::NativeDecodeProjection{aDesc};
        rawKV.weights = projection::NativeDecodeProjection{kvDesc};
    }
    const std::unique_ptr<CUDAPrefillContext, decltype(&cudaPrefillContext_destroy)> context(
        cudaPrefillContext_create(ordinal), cudaPrefillContext_destroy);
    ASSERT_TRUE(context);
    cudaPrefillContext_bindWorkspace(context.get(), partials.data, partials.count * sizeof(float));

    const auto project = [&](const backend::DecodeProjectionOutput &p, const float *input, int width, int rows) {
        if (const auto *native = std::get_if<projection::NativeDecodeProjection>(&p.weights))
        {
            const auto &w = native->weights;
            ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwiseWithSums(input, codes.data, scales.data, sums.data,
                rows, width, ordinal, stream_));
            ASSERT_TRUE(cudaNativeQuantisedPrefill_fp32_withPolicy(codes.data, w.payload,
                llaminar2::native_quantised_scale::metadataPlanes(w), p.output, scales.data, sums.data,
                rows, p.columns, width, 1.0f, 0.0f, nullptr, nullptr, w.codebook_id, w.arithmeticPolicyCodebookId(),
                ordinal, stream_, context.get()));
        }
        else
        {
            using Enc = projection::FloatingDecodeProjection::Encoding;
            const auto &w = std::get<projection::FloatingDecodeProjection>(p.weights);
            const float *hostA[]{input};
            const float *hostB[]{static_cast<const float *>(w.weights)};
            float *hostC[]{p.output};
            ASSERT_TRUE(cudaFp32_stage_batched_projection_pointers(aRefs.data, bRefs.data, cRefs.data,
                hostA, hostB, hostC, 1, ordinal, stream_));
            if (w.encoding == Enc::FP32)
                ASSERT_TRUE(cudaFp32_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data,
                    rows, p.columns, width, 1, ordinal, stream_));
            else
                ASSERT_TRUE(cudaFp32x16_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data,
                    rows, p.columns, width, 1, w.encoding == Enc::BF16 ? 1 : 0, ordinal, stream_));
        }
    };
    /** @brief One original carried replay image with poisoned guards around the exact writable views. */
    struct CompactArchive
    {
        CompressorGeometry geometry;
        DeviceBuffer<float> kv, score, ape;
        DeviceBuffer<std::uint8_t> pooled;
        std::vector<float> initialKV, initialScore;
        std::vector<std::uint8_t> initialPool;

        explicit CompactArchive(CompressorGeometry g)
            : geometry(g), kv(g.stateRows() * g.projectionWidth() + 2), score(kv.count),
              ape(g.ratio * g.projectionWidth()), pooled(g.poolRows * g.entryBytes() + 32),
              initialKV(randomVector(kv.count, 1104, 0.125f)), initialScore(randomVector(score.count, 1105, 0.25f)),
              initialPool(pooled.count, 0xD5u) {}
    };
    // W L0, W with prior FFN HC, ratio 128 and ratio 4 with indexer.
    using Family = std::pair<int, bool>;
    const auto families = ExactQueryA ? std::vector<Family>{{0, false}, {0, true}, {128, true}, {4, true}}
                                      : std::vector<Family>{{0, false}, {128, false}, {4, true}};
    for (const auto [ratio, prior] : families)
    {
        SCOPED_TRACE(::testing::Message() << "ratio=" << ratio << " priorFFN=" << prior);
        backend::DecodeIngressBinding inv{
            .mixes = projected(Mixes, hc * hidden),
            .read = {.extent = row, .hc = hc, .hidden = hidden, .trunk = trunk.data, .mixes = ptr(Mixes),
                     .scale = scale.data, .base = base.data, .gain = gain.data, .output = ptr(Normalized),
                     .post = ptr(Post), .comb = ptr(Comb)},
            .queryA = queryA,
            .queryBottleneck = {row, 1, rank, true, 1e-6f, queryGain.data, noRope, false, ActivationQuant::None,
                                positions.data, ptr(QueryA)},
            .queryB = {projection::FloatingDecodeProjection{projection::FloatingDecodeProjection::Encoding::BF16,
                        halfMatrix.data, heads * dim, rank}, ptr(QueryB), heads * dim},
            .queryFinish = {row, heads, dim, true, 1e-6f, nullptr, positiveRope, false, ActivationQuant::None,
                            positions.data, ptr(QueryB)},
            .rawKV = rawKV,
            .rawFinish = {row, 1, dim, true, 1e-6f, rawGain.data, positiveRope, false, ActivationQuant::FP8NopeBF16Rope,
                          positions.data, ptr(RawKV)},
            .codes = {codes.data, codes.count}, .scales = {scales.data, scales.count}};
        // FP32 keeps the same original entry; HCA/CSA exercise Hopper BF16.
        if (!ExactQueryA && !ratio) inv.queryB = projected(QueryB, rank);
        const bool fp64QueryB = hopper && (ExactQueryA || ratio != 0);
        if (ratio != 0)
        {
            const auto columns = ratio == 128 ? dim : wide;
            inv.compressor = backend::DecodeCompressorInputs{
                normalizedProjection(CompKV, columns), normalizedProjection(CompScore, columns)};
        }
        if (ratio == 4)
            inv.indexer = backend::DecodeIndexerInputs{
                {normalizedProjection(IndexKV, 2 * idxDim), normalizedProjection(IndexScore, 2 * idxDim)},
                normalizedProjection(IndexWeights, idxHeads), projected(IndexQuery, rank),
                {row, idxHeads, idxDim, false, 1e-6f, nullptr, positiveRope, false,
                    ActivationQuant::HadamardFP4, positions.data, ptr(IndexQuery)}};
        std::optional<CompactArchive> compressed, indexer;
        if (ratio) compressed.emplace(CompressorGeometry{ratio, dim, 4224 / ratio, CompressedStream::Attention, 64});
        if (ratio == 4) indexer.emplace(CompressorGeometry{4, idxDim, 1056, CompressedStream::Indexer, 0});
        const auto bindArchive = [&](CompactArchive &a, const backend::DecodeCompressorInputs &projection) {
            upload(a.ape, randomVector(a.ape.count, 1106, 0.03f));
            auto *const kv = a.kv.data + 1, *const score = a.score.data + 1;
            return backend::IngressCompactStateBinding{{row, a.geometry, positions.data, projection.kv.output,
                projection.score.output, a.ape.data, kv, score, rawGain.data, 1.e-6f,
                positiveRope, a.pooled.data + 16}, kv, score};
        };
        backend::PrefillIngressBinding binding{live, inv};
        // DSpark observes the streams that the preceding FFN completes: the last `kept` active rows, also when the chunk ends inside a row tile.
        constexpr int kept = 5, tapeLayers = 2, tapeOrdinal = 1;
        constexpr float untaped = -3.5e9f;
        DeviceBuffer<float> tape(static_cast<std::size_t>(kept) * tapeLayers * hidden);
        // Replay the device-only counted policy (the graph owner's selection for non-hosted forwards).
        binding.queryArithmetic = ::llaminar2::deepseek4::PrefillQueryArithmetic::CountedHopperFixedKDouble;
        if (prior)
        {
            binding.priorFFN = backend::IngressFFN{{row, hc, hidden, reducedFFN.data, ptr(Post), ptr(Comb), trunk.data, trunk.data}};
            binding.priorTape = backend::DSparkHCTape{{tape.data, tape.count}, kept, tapeLayers, tapeOrdinal};
            auto foreignPrior = binding;
            foreignPrior.priorFFN->write.extent.liveRows = count.data;
            EXPECT_THROW(backend::PrefillIngressProgram::prepare(device, foreignPrior, 9u), std::invalid_argument);
        }
        std::optional<CompactArchive> compressedReference, indexerReference;
        if (compressed) binding.compressedAttention = bindArchive(*compressed, *inv.compressor);
        if (indexer) binding.compressedIndexer = bindArchive(*indexer, inv.indexer->compressor);
        auto reference = binding;
        if constexpr (ExactQueryA)
        {
            if (compressed)
            {
                compressedReference.emplace(compressed->geometry);
                reference.compressedAttention = bindArchive(*compressedReference, *inv.compressor);
            }
            if (indexer)
            {
                indexerReference.emplace(indexer->geometry);
                reference.compressedIndexer = bindArchive(*indexerReference, inv.indexer->compressor);
            }
        }
        auto foreign = binding;
        foreign.operators.rawFinish.extent.liveRows = count.data;
        EXPECT_THROW(backend::PrefillIngressProgram::prepare(device, foreign, 9u), std::invalid_argument);
        if (inv.indexer)
        {
            foreign = binding;
            foreign.operators.indexer->queryFinish.headDim = 96;
            foreign.operators.indexer->query.columns = idxHeads * 96;
            EXPECT_THROW(backend::PrefillIngressProgram::prepare(device, foreign, 9u), std::invalid_argument);
        }
        if (compressed)
        {
            foreign = binding;
            ++foreign.compressedAttention->stateKV;
            EXPECT_THROW(backend::PrefillIngressProgram::prepare(device, foreign, 9u), std::invalid_argument);
        }
        // Replay the same archived state through the physically reserved
        // competitive ingress case as well as the unreserved W/HCA cases.
        const auto reserve = ratio == 4
            ? llaminar2::NativeCoResidencyReservation::reserveProcessors(1u)
            : llaminar2::NativeCoResidencyReservation::none();
        EXPECT_THROW(backend::PrefillIngressProgram::prepare(device, binding, 9u,
            llaminar2::NativeCoResidencyReservation::reserveProcessors(~0u)), std::invalid_argument);
        const auto candidateProgram = backend::PrefillIngressProgram::prepare(device, binding, 9u, reserve);
        llaminar2::CUDAGraphCapture candidate(stream_, ordinal);
        EXPECT_THROW(candidateProgram.record(stream_, 8u), std::invalid_argument);
        ASSERT_TRUE(candidate.beginCapture());
        candidateProgram.record(stream_, 9u);
        ASSERT_TRUE(candidate.endCapture());
        EXPECT_EQ(candidate.computeNodeCount(), 2u);
        ASSERT_TRUE(candidate.instantiate());
        EXPECT_EQ(candidate.loweredLiveLaunchSiteCount(), 1u);

        // The fixed-format operators are the independent arithmetic oracle,
        // not shape-selected cuBLAS. Keep both carry histories on device; the
        // second chunk consumes the preceding chunk's actual publication.
        struct Frame { int rows, seed, start, pass, chunk; };
        using Image = std::vector<std::vector<std::uint8_t>>;
        std::array<Image, 2> firstPass;
        std::vector<Frame> frames;
        if constexpr (ExactQueryA)
        {
            for (const auto rows : {512, 7, 1})
                for (int pass = 0; pass < 2; ++pass)
                    for (int chunk = 0; chunk < 2; ++chunk)
                        frames.push_back({rows, 701 + chunk, rows * chunk, pass, chunk});
        }
        else
        {
            frames = {{19, 349, 3, 0, 0}, {7, 351, 2052, 0, 0}, {0, 0, 0, 0, 0},
                      {1, 352, 2176, 0, 0}, {19, 349, 3, 0, 0}, {2, 355, 4103, 0, 0},
                      {0, 0, 0, 0, 0}, {8, 353, 4092, 0, 0}};
        }
        for (const auto [rows, seed, start, pass, chunk] : frames)
        {
            SCOPED_TRACE(::testing::Message() << "M=" << rows << " start=" << start << " pass=" << pass);
            const auto record = randomVector(trunk.count, seed, 0.23f);
            constexpr float sentinel = -911.125f;
            constexpr std::int32_t guard = 2039832847;
            const auto poisonOutputs = [&] {
                for (auto &bank : banks) upload(*bank, std::vector<float>(bank->count, sentinel));
                if (binding.priorFFN)
                {
                    for (auto region : {Post, Comb})
                    {
                        auto data = std::vector<float>(banks[region]->count, sentinel);
                        std::fill_n(data.data() + 1, rows * widths[region], 0.25f);
                        upload(*banks[region], data);
                    }
                }
            };
            const auto resetArchives = [&](auto &attention, auto &index) {
                for (auto *archive : {attention ? &*attention : nullptr, index ? &*index : nullptr})
                    if (archive)
                    {
                        upload(archive->kv, archive->initialKV);
                        upload(archive->score, archive->initialScore);
                        upload(archive->pooled, archive->initialPool);
                    }
            };
            const auto snapshot = [&](const auto &attention, const auto &index) {
                Image bytes;
                for (const auto *archive : {attention ? &*attention : nullptr, index ? &*index : nullptr})
                    if (archive)
                    {
                        const auto append = [&](const auto &buffer) {
                            const auto copy = download(buffer);
                            const auto *const begin = reinterpret_cast<const std::uint8_t *>(copy.data());
                            bytes.emplace_back(begin, begin + copy.size() * sizeof(copy[0]));
                        };
                        append(archive->kv); append(archive->score); append(archive->pooled);
                    }
                return bytes;
            };
            const auto replayPosition = [&] {
                std::vector<std::int32_t> pos(positions.count, -1);
                for (int i = 0; i < rows; ++i) pos[i] = start + i;
                return pos;
            }();
            upload(trunk, record);
            upload(positions, replayPosition);
            poisonOutputs();
            if (chunk == 0)
            {
                resetArchives(compressed, indexer);
                resetArchives(compressedReference, indexerReference);
            }
            if (rows != 0)
            {
                auto oracle = inv;
                const RowExtent fixed{rows, nullptr};
                oracle.read.extent = fixed;
                oracle.queryBottleneck.extent = fixed;
                oracle.queryFinish.extent = fixed;
                oracle.rawFinish.extent = fixed;
                if (binding.priorFFN)
                {
                    auto hc = binding.priorFFN->write;
                    hc.extent = fixed;
                    gpu_->hcWrite(hc, stream_);
                }
                ASSERT_NO_FATAL_FAILURE(project(oracle.mixes, trunk.data, hc * hidden, rows));
                gpu_->hcRead(oracle.read, stream_);
                // The independent tiny BF16 operator retains the original
                // stride-256 tree without the ingress's vector stage. Prove
                // every bound role can detect a changed FMA order before any
                // in-place head epilogue reduces its visible precision.
                const auto projectNormalized = [&](Region region, const backend::DecodeProjectionOutput &p) {
                    ASSERT_NO_FATAL_FAILURE(project(p, ptr(Normalized), hidden, rows));
                    if constexpr (ExactQueryA)
                    {
                        if (rows != capacity || pass != 0 || chunk != 0) return;
                        auto x = download(*banks[Normalized]);
                        const auto original = download(*banks[region]);
                        auto swappedWeights = originalWeights[region];
                        // Exchange identical products at k and k+256 in
                        // each chain, not the values of those products.
                        const auto swapSteps = [](auto *data, int count) {
                            for (int r = 0; r < count; ++r, data += hidden)
                                std::swap_ranges(data, data + 256, data + 256);
                        };
                        swapSteps(x.data() + 1, rows);
                        swapSteps(swappedWeights.data(), p.columns);
                        upload(*banks[Normalized], x);
                        upload(*normalizedWeights[region], swappedWeights);
                        ASSERT_NO_FATAL_FAILURE(project(p, ptr(Normalized), hidden, rows));
                        const auto reordered = download(*banks[region]);
                        std::size_t changed = 0;
                        const auto words = rows * p.columns;
                        for (int i = 1; i <= words; ++i)
                            changed += qat::bitsOf(reordered[i]) != qat::bitsOf(original[i]);
                        const auto role = std::find(normalizedRoles.begin(), normalizedRoles.end(), region);
                        ASSERT_NE(role, normalizedRoles.end());
                        const auto name = roleNames[role - normalizedRoles.begin()];
                        EXPECT_GT(changed, 0u) << name;
                        std::printf("%s order negative: ratio=%d prior=%d differing=%zu/%d\n", name, ratio, int(prior), changed, words);
                        swapSteps(x.data() + 1, rows);
                        upload(*banks[Normalized], x);
                        upload(*normalizedWeights[region], originalWeights[region]);
                        upload(*banks[region], original);
                        CUDA_OK(cudaStreamSynchronize(stream_));
                    }
                };
                ASSERT_NO_FATAL_FAILURE(projectNormalized(QueryA, oracle.queryA));
                ASSERT_NO_FATAL_FAILURE(projectNormalized(RawKV, oracle.rawKV));
                gpu_->headNormRope(oracle.queryBottleneck, stream_);
                gpu_->headNormRope(oracle.rawFinish, stream_);
                ASSERT_NO_FATAL_FAILURE(project(oracle.queryB, ptr(QueryA), rank, rows));
                gpu_->headNormRope(oracle.queryFinish, stream_);
                if (oracle.compressor)
                {
                    ASSERT_NO_FATAL_FAILURE(projectNormalized(CompKV, oracle.compressor->kv));
                    ASSERT_NO_FATAL_FAILURE(projectNormalized(CompScore, oracle.compressor->score));
                }
                if (auto &i = oracle.indexer)
                {
                    i->queryFinish.extent = fixed;
                    ASSERT_NO_FATAL_FAILURE(projectNormalized(IndexKV, i->compressor.kv));
                    ASSERT_NO_FATAL_FAILURE(projectNormalized(IndexScore, i->compressor.score));
                    ASSERT_NO_FATAL_FAILURE(projectNormalized(IndexWeights, i->weights));
                    ASSERT_NO_FATAL_FAILURE(project(i->query, ptr(QueryA), rank, rows));
                    gpu_->headNormRope(i->queryFinish, stream_);
                }
                // Fixed verifier ingress starts at the same recorded trunk
                // produced by the prior block, but cannot write durable carry.
                std::array<std::vector<float>, RegionCount> projections;
                for (unsigned i = 0; i < RegionCount; ++i) projections[i] = download(*banks[i]);
                if constexpr (!ExactQueryA)
                {
                    const auto projectedTrunk = download(trunk);
                    poisonOutputs();
                    upload(trunk, projectedTrunk);
                    const auto untouched = snapshot(compressed, indexer);
                    const auto verifier = backend::PrefillIngressProgram::prepareExactProjections(device, oracle, 9u);
                    llaminar2::CUDAGraphCapture exact(stream_, ordinal);
                    ASSERT_TRUE(exact.beginCapture());
                    verifier.record(stream_, 9u);
                    ASSERT_TRUE(exact.endCapture());
                    EXPECT_EQ(exact.computeNodeCount(), 1u);
                    ASSERT_TRUE(exact.instantiate());
                    ASSERT_TRUE(exact.launch());
                    EXPECT_EQ(snapshot(compressed, indexer), untouched);
                    EXPECT_EQ(download(trunk), projectedTrunk);
                    for (unsigned i = 0; i < RegionCount; ++i)
                    {
                        const auto actual = download(*banks[i]);
                        EXPECT_EQ(std::memcmp(projections[i].data(), actual.data(), actual.size() * sizeof(float)), 0) << i;
                    }
                }
                if (fp64QueryB)
                {
                    // Independently compute the BF16 dots from completed FP32
                    // Q_A, using precision wider than the device matrices.
                    // Reuse only the unchanged head finish in this oracle.
                    constexpr int blockWidth = 64, partitions = 8;
                    constexpr int blocks = (rank + blockWidth - 1) / blockWidth;
                    auto ref = std::vector<float>(banks[QueryB]->count, sentinel);
                    const auto &a = projections[QueryA];
                    for (int r = 0; r < rows; ++r)
                        for (int c = 0; c < widths[QueryB]; ++c)
                        {
                            float result = 0.0f;
                            for (int p = 0; p < partitions; ++p)
                            {
                                long double part = 0.0L;
                                const auto begin = p * blocks / partitions * blockWidth;
                                const auto end = std::min(rank, (p + 1) * blocks / partitions * blockWidth);
                                for (int k = begin; k < end; ++k)
                                    part += static_cast<long double>(a[1 + r * rank + k]) *
                                        std::bit_cast<float>(static_cast<std::uint32_t>(half[c * rank + k]) << 16);
                                const auto rounded = static_cast<float>(part);
                                result = p == 0 ? rounded : result + rounded;
                            }
                            ref[1 + r * widths[QueryB] + c] = result;
                        }
                    upload(*banks[QueryB], ref);
                    gpu_->headNormRope(oracle.queryFinish, stream_);
                }
                for (const auto *state : {&reference.compressedAttention, &reference.compressedIndexer})
                    if (*state)
                    {
                        const auto &s = **state;
                        auto pool = s.pool;
                        pool.extent = fixed;
                        gpu_->compressorPool(pool, stream_);
                        gpu_->compressorStore({fixed, pool.geometry, pool.positions, pool.kv, pool.score,
                            pool.ape, s.stateKV, s.stateScore}, stream_);
                    }
            }
            const auto archiveOracle = ExactQueryA ? snapshot(compressedReference, indexerReference) : snapshot(compressed, indexer);
            std::array<std::vector<float>, RegionCount> original;
            for (unsigned i = 0u; i < RegionCount; ++i) original[i] = download(*banks[i]);
            const auto trunkOracle = download(trunk);
            poisonOutputs();
            if constexpr (!ExactQueryA) resetArchives(compressed, indexer);
            upload(trunk, record);
            upload(count, std::vector<std::int32_t>{guard, rows, guard});
            upload(tape, std::vector<float>(tape.count, untaped));
            ASSERT_TRUE(candidate.launch());
            const auto actualTrunk = download(trunk);
            if (prior)
            {
                const auto taped = download(tape);
                const int retained = std::min(rows, kept), skip = rows - retained;
                std::size_t wrong = 0;
                for (int slot = 0; slot < kept; ++slot)
                    for (int layer = 0; layer < tapeLayers; ++layer)
                        for (int column = 0; column < hidden; ++column)
                        {
                            float expected = untaped;
                            if (slot < retained && layer == tapeOrdinal)
                            {
                                const float *lanes = actualTrunk.data() + static_cast<std::size_t>(skip + slot) * hc * hidden + column;
                                volatile float sum = lanes[0];
                                for (int lane = 1; lane < hc; ++lane) sum = sum + lanes[static_cast<std::size_t>(lane) * hidden];
                                expected = sum / static_cast<float>(hc);
                            }
                            wrong += qat::bitsOf(taped[(static_cast<std::size_t>(slot) * tapeLayers + layer) * hidden + column]) != qat::bitsOf(expected);
                        }
                EXPECT_EQ(wrong, 0u) << "the tape holds the lane mean of the last " << retained << " active rows and nothing else";
            }
            EXPECT_EQ(std::memcmp(actualTrunk.data(), trunkOracle.data(), actualTrunk.size() * sizeof(float)), 0);
            EXPECT_EQ(download(count), (std::vector<std::int32_t>{guard, rows, guard}));
            EXPECT_EQ(download(positions), replayPosition);
            auto replayImage = snapshot(compressed, indexer);
            EXPECT_TRUE(replayImage == archiveOracle) << "compact banks including old carry, interval bytes and guards";
            const auto append = [&](const auto &array) {
                const auto *const begin = reinterpret_cast<const std::uint8_t *>(array.data());
                replayImage.emplace_back(begin, begin + array.size() * sizeof(array[0]));
            };
            if constexpr (ExactQueryA) append(actualTrunk);
            for (unsigned i = 0u; i < RegionCount; ++i)
            {
                const auto actual = download(*banks[i]);
                EXPECT_EQ(std::memcmp(original[i].data(), actual.data(), actual.size() * sizeof(float)), 0) << i;
                EXPECT_EQ(actual.front(), sentinel) << i;
                auto columns = widths[i];
                if (i == CompKV || i == CompScore) columns = inv.compressor ? inv.compressor->kv.columns : 0;
                if (i >= IndexKV && !inv.indexer) columns = 0;
                EXPECT_TRUE(std::all_of(actual.begin() + 1u + rows * columns, actual.end(),
                    [](float value) { return value == sentinel; })) << i;
                if constexpr (ExactQueryA)
                {
                    append(actual);
                    if (i == QueryA)
                    {
                        const auto first = actual.begin() + 1, end = first + rows * rank;
                        const auto finiteNonzero = std::count_if(first, end, [](float x) { return std::isfinite(x) && x != 0.0f; });
                        const auto distinctFromFirst = std::count_if(first, end, [word = *first](float x) { return x != word; });
                        EXPECT_GE(100 * finiteNonzero, 99 * rows * rank);
                        EXPECT_GT(distinctFromFirst, 0);
                        std::printf("q_a census: ratio=%d prior=%d M=%d N=%d K=%d start=%d pass=%d finite_nonzero=%td/%d different_from_first=%td\n",
                            ratio, int(prior), rows, rank, hidden, start, pass, finiteNonzero, rows * rank, distinctFromFirst);
                    }
                }
            }
            if constexpr (ExactQueryA)
            {
                if (pass == 0) firstPass[chunk] = std::move(replayImage);
                else EXPECT_TRUE(firstPass[chunk] == replayImage) << "request reset changed published words";
            }
        }
    }
}

/** @test W, HCA and CSA ingress retain FP32 and compact publications across one changing device count. */
TEST_F(DeepSeekV4CUDAKernels, ResidentPrefillIngressReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayResidentPrefillIngress<false>());
}

/** @test Independent normalized BF16 order, tail extents and retained compact state at a chunk seam and after reset. */
TEST_F(DeepSeekV4CUDAKernels, ResidentPrefillQueryAStagingReplay)
{
    ASSERT_NO_FATAL_FAILURE(replayResidentPrefillIngress<true>());
}
