/**
 * @file DeepSeekV4DecodeIngressReplay.inc
 * @brief Captured original-vs-resident CUDA ingress replay across all three layer shapes.
 *
 * Uses the same seed/address inputs and the original standalone projection,
 * HC, norm, RoPE and QAT implementations as an exact oracle. Compact state and
 * attention are not invoked: this fixture qualifies the ingress arithmetic cut.
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeIngress.h"

/** @test Window, HCA and CSA ingress keep each public byte and issue one cooperative computation. */
TEST_F(DeepSeekV4CUDAKernels, DecodeIngressProjectionAndQATReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    namespace projection = llaminar2::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));
    constexpr int hidden = 256, hc = 4, mixWidth = (2 + hc) * hc, heads = 3, dim = 128;
    constexpr int rank = 128, idxHeads = 2, idxDim = 128, wide = 2 * dim;
    constexpr RowExtent row{1, nullptr};
    enum Region { Mixes, Normalized, Post, Comb, QueryA, QueryB, RawKV, CompKV, CompScore,
                  IndexKV, IndexScore, IndexWeights, IndexQuery, RegionCount };
    const std::array<int, RegionCount> widths{mixWidth, hidden, hc, hc * hc, rank, heads * dim, dim,
        wide, wide, 2 * idxDim, 2 * idxDim, idxHeads, idxHeads * idxDim};
    std::array<std::unique_ptr<DeviceBuffer<float>>, RegionCount> banks;
    for (unsigned i = 0u; i < RegionCount; ++i)
        banks[i] = std::make_unique<DeviceBuffer<float>>(widths[i] + 2u);
    const auto ptr = [&](Region region) { return banks[region]->data + 1; };
    DeviceBuffer<float> trunk(hc * hidden), scale(3), base(mixWidth), gain(hidden), queryGain(rank), rawGain(dim);
    DeviceBuffer<std::int32_t> positions(1);
    DeviceBuffer<float> matrix(heads * dim * hc * hidden), gemvScratch(2u * dim * hidden / 32u);
    DeviceBuffer<std::uint16_t> halfMatrix(heads * dim * rank);
    DeviceBuffer<std::int8_t> codes(hidden);
    DeviceBuffer<float> scales(hidden / 32);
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
    const auto nativeA = llaminar2::test::quantizedVerifierFormat("Q8_0").create({rank, hidden}, 207);
    auto preparedA = llaminar2::test::makeGpuPreparedGemm(nativeA.get(), device, "dsv4.qfn.ingress.queryA");
    const auto nativeKV = llaminar2::test::quantizedVerifierFormat("Q4_K").create({dim, hidden}, 208);
    auto preparedKV = llaminar2::test::makeGpuPreparedGemm(nativeKV.get(), device, "dsv4.qfn.ingress.rawKV");
    llaminar2::DeviceNativeQuantisedMatrixDesc aDesc, kvDesc;
    ASSERT_TRUE(preparedA.kernel->inspectPreparedNativeQuantisedMatrixDesc(aDesc));
    ASSERT_TRUE(preparedKV.kernel->inspectPreparedNativeQuantisedMatrixDesc(kvDesc));
    std::unique_ptr<CUDAGemvContext, decltype(&cudaGemvContext_destroy)> gemv(cudaGemvContext_create(ordinal), cudaGemvContext_destroy);
    ASSERT_TRUE(gemv);
    cudaGemvContext_bindWorkspace(gemv.get(), gemvScratch.data, gemvScratch.count * sizeof(float));

    const auto project = [&](const backend::DecodeProjectionOutput &p, const float *input, int width) {
        if (const auto *native = std::get_if<projection::NativeDecodeProjection>(&p.weights))
        {
            const auto &w = native->weights;
            ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwise(input, codes.data, scales.data, 1, width, ordinal, stream_));
            ASSERT_TRUE(cudaNativeQuantisedGemvTuned_fp32_withPolicy(codes.data, w.payload,
                llaminar2::native_quantised_scale::metadataPlanes(w), p.output, scales.data, p.columns, width,
                1.0f, 0.0f, nullptr, nullptr, w.codebook_id, w.arithmeticPolicyCodebookId(), ordinal, stream_, gemv.get(), nullptr));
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
                    1, p.columns, width, 1, ordinal, stream_));
            else
                ASSERT_TRUE(cudaFp32x16_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data,
                    1, p.columns, width, 1, w.encoding == Enc::BF16 ? 1 : 0, ordinal, stream_));
        }
    };
    for (const int ratio : {0, 128, 4})
    {
        SCOPED_TRACE(ratio);
        backend::DecodeIngressBinding inv{
            .mixes = projected(Mixes, hc * hidden),
            .read = {.extent = row, .hc = hc, .hidden = hidden, .trunk = trunk.data, .mixes = ptr(Mixes),
                     .scale = scale.data, .base = base.data, .gain = gain.data, .output = ptr(Normalized),
                     .post = ptr(Post), .comb = ptr(Comb)},
            .queryA = {projection::NativeDecodeProjection{aDesc}, ptr(QueryA), rank},
            .queryBottleneck = {row, 1, rank, true, 1e-6f, queryGain.data, noRope, false, ActivationQuant::None,
                                positions.data, ptr(QueryA)},
            .queryB = {projection::FloatingDecodeProjection{projection::FloatingDecodeProjection::Encoding::BF16,
                        halfMatrix.data, heads * dim, rank}, ptr(QueryB), heads * dim},
            .queryFinish = {row, heads, dim, true, 1e-6f, nullptr, positiveRope, false, ActivationQuant::None,
                            positions.data, ptr(QueryB)},
            .rawKV = {projection::NativeDecodeProjection{kvDesc}, ptr(RawKV), dim},
            .rawFinish = {row, 1, dim, true, 1e-6f, rawGain.data, positiveRope, false, ActivationQuant::FP8NopeBF16Rope,
                          positions.data, ptr(RawKV)},
            .codes = {codes.data, codes.count}, .scales = {scales.data, scales.count}};
        if (ratio != 0)
        {
            auto a = projected(CompKV, hidden);
            auto b = projected(CompScore, hidden);
            if (ratio == 128)
            {
                a.columns = b.columns = dim;
                std::get<projection::FloatingDecodeProjection>(a.weights).columns = dim;
                std::get<projection::FloatingDecodeProjection>(b.weights).columns = dim;
            }
            inv.compressor = backend::DecodeCompressorInputs{a, b};
        }
        if (ratio == 4)
            inv.indexer = backend::DecodeIndexerInputs{
                {projected(IndexKV, hidden), projected(IndexScore, hidden)}, projected(IndexWeights, hidden),
                projected(IndexQuery, rank), {row, idxHeads, idxDim, false, 1e-6f, nullptr, positiveRope, false,
                    ActivationQuant::HadamardFP4, positions.data, ptr(IndexQuery)}};
        DeviceBuffer<float> reducedFFN(hidden);
        if (ratio == 4)
        {
            upload(reducedFFN, randomVector(reducedFFN.count, 1114, 0.125f));
            inv.priorFFN = HCWriteArgs{row, hc, hidden, reducedFFN.data, ptr(Post), ptr(Comb), trunk.data, trunk.data};
        }
        const auto candidateProgram = backend::DecodeIngressProgram::prepare(device, inv, 9u,
            llaminar2::NativeCoResidencyReservation::none());
        llaminar2::CUDAGraphCapture control(stream_, ordinal), candidate(stream_, ordinal);
        ASSERT_TRUE(control.beginCapture());
        if (inv.priorFFN) gpu_->hcWrite(*inv.priorFFN, stream_);
        ASSERT_NO_FATAL_FAILURE(project(inv.mixes, trunk.data, hc * hidden));
        gpu_->hcRead(inv.read, stream_);
        ASSERT_NO_FATAL_FAILURE(project(inv.queryA, ptr(Normalized), hidden));
        ASSERT_NO_FATAL_FAILURE(project(inv.rawKV, ptr(Normalized), hidden));
        gpu_->headNormRope(inv.queryBottleneck, stream_);
        gpu_->headNormRope(inv.rawFinish, stream_);
        ASSERT_NO_FATAL_FAILURE(project(inv.queryB, ptr(QueryA), rank));
        gpu_->headNormRope(inv.queryFinish, stream_);
        if (inv.compressor)
        {
            ASSERT_NO_FATAL_FAILURE(project(inv.compressor->kv, ptr(Normalized), hidden));
            ASSERT_NO_FATAL_FAILURE(project(inv.compressor->score, ptr(Normalized), hidden));
        }
        if (const auto &i = inv.indexer)
        {
            ASSERT_NO_FATAL_FAILURE(project(i->compressor.kv, ptr(Normalized), hidden));
            ASSERT_NO_FATAL_FAILURE(project(i->compressor.score, ptr(Normalized), hidden));
            ASSERT_NO_FATAL_FAILURE(project(i->weights, ptr(Normalized), hidden));
            ASSERT_NO_FATAL_FAILURE(project(i->query, ptr(QueryA), rank));
            gpu_->headNormRope(i->queryFinish, stream_);
        }
        ASSERT_TRUE(control.endCapture());
        ASSERT_TRUE(candidate.beginCapture());
        candidateProgram.record(stream_, 9u);
        ASSERT_TRUE(candidate.endCapture());
        EXPECT_EQ(candidate.computeNodeCount(), 1u);
        std::size_t count = 0u;
        CUDA_OK(cudaGraphGetNodes(candidate.graph(), nullptr, &count));
        ASSERT_EQ(count, 1u);
        cudaGraphNode_t node{};
        CUDA_OK(cudaGraphGetNodes(candidate.graph(), &node, &count));
        cudaKernelNodeParams params{};
        CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
        EXPECT_EQ(params.gridDim.x, candidateProgram.blocks());
        cudaKernelNodeAttrValue cooperative{};
        CUDA_OK(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeCooperative, &cooperative));
        EXPECT_NE(cooperative.cooperative, 0);
        ASSERT_TRUE(control.instantiate() && candidate.instantiate());

        for (const auto [seed, pos] : {std::pair{349, 3}, {351, 2052}, {349, 3}})
        {
            SCOPED_TRACE(pos);
            const auto record = randomVector(trunk.count, seed, 0.23f);
            const auto play = [&](auto &graph) {
                upload(trunk, record);
                upload(positions, std::vector<std::int32_t>{pos});
                for (auto &bank : banks)
                    upload(*bank, std::vector<float>(bank->count, -911.125f));
                if (inv.priorFFN)
                    for (auto region : {Post, Comb})
                    {
                        auto data = std::vector<float>(banks[region]->count, -911.125f);
                        std::fill(data.begin() + 1, data.end() - 1, 0.25f);
                        upload(*banks[region], data);
                    }
                EXPECT_TRUE(graph.launch());
                std::array<std::vector<float>, RegionCount> out;
                for (unsigned i = 0u; i < RegionCount; ++i) out[i] = download(*banks[i]);
                return out;
            };
            const auto original = play(control), actual = play(candidate);
            for (unsigned i = 0u; i < RegionCount; ++i)
            {
                EXPECT_EQ(std::memcmp(original[i].data(), actual[i].data(), actual[i].size() * sizeof(float)), 0) << i;
                EXPECT_EQ(actual[i].front(), -911.125f) << i;
                EXPECT_EQ(actual[i].back(), -911.125f) << i;
            }
        }
    }
}
