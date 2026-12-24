/** @file DeepSeekV4GeneralPreSumReplay.inc
 * @brief Exercise the complete fixed-row grid on real prepared codebooks and
 * floating matrices. The three separately captured owners are a test oracle,
 * never an alternate execution mode of the TP graph.
 */
#if CUDART_VERSION >= 13000
TEST_F(DeepSeekV4CUDAKernels, GeneralPreSumReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    namespace projection = llaminar2::cuda;
    using Encoding = projection::FloatingDecodeProjection::Encoding;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(projection::prepareNativeIQGridTablesCUDA(ordinal));
    constexpr int width = 256, heads = 2, dim = 128, hc = 4, mix = (hc + 2) * hc, window = 23;
    constexpr RowExtent row{1, nullptr};
    const PackedKVEntryFormat fmt{dim, 64};
    const auto rope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    DeviceBuffer<float> trunk(width * hc), mixes(mix), base(mix), scale(3), gain(width), input(width),
        post(hc), comb(hc * hc), qa(width), qb(width), kv(dim), sinks(heads), attention(width + 4),
        partial(deepSeekV4SparseAttentionPartialElements(heads, dim) + 2), low(width + 2), output(width + 2),
        matrix(width * width), scales(width / 32 + 2);
    DeviceBuffer<std::uint16_t> half(matrix.count);
    DeviceBuffer<std::uint8_t> ring(window * fmt.entryBytes() + 32), q8(width * (width / 32) * math::kQ8BlockBytes);
    DeviceBuffer<std::int8_t> codes(width + 32);
    DeviceBuffer<std::int32_t> pos(1);
    upload(base, randomVector(mix, 151, 0.125f));
    upload(scale, std::vector<float>{0.25f, 0.125f, 0.5f});
    upload(gain, std::vector<float>(width, 0.875f));
    upload(sinks, randomVector(heads, 152, 0.125f));
    const auto weights = randomVector(matrix.count, 153, 0.025f);
    upload(matrix, weights);
    std::vector<std::uint8_t> packed(q8.count);
    for (std::size_t i = 0; i < packed.size(); ++i)
    {
        const auto lane = i % math::kQ8BlockBytes;
        packed[i] = lane == 0 ? 0u : lane == 1 ? 0x24u : static_cast<std::uint8_t>(i * 13u);
    }
    upload(q8, packed);
    std::vector<std::uint8_t> raw(ring.count, 0xA7u);
    const auto seed = randomVector(window * dim, 154, 0.0625f);
    for (int i = 0; i < window; ++i)
        qat::packKVEntry(fmt, seed.data() + i * dim, raw.data() + 16 + i * fmt.entryBytes());
    const auto run = [&](const projection::DecodeProjectionWeights &w, WeightFormat format, const void *grouped) {
        const bool quant = std::holds_alternative<projection::NativeDecodeProjection>(w);
        const auto fp = [&](float *dst, int n, int k) {
            return backend::DecodeProjectionOutput{projection::FloatingDecodeProjection{Encoding::FP32, matrix.data, n, k}, dst, n};
        };
        backend::DecodeIngressBinding in{
            .mixes = fp(mixes.data, mix, width * hc),
            .read = {.extent = row, .hc = hc, .hidden = width, .trunk = trunk.data, .mixes = mixes.data,
                .scale = scale.data, .base = base.data, .gain = gain.data, .output = input.data,
                .post = post.data, .comb = comb.data},
            .queryA = {w, qa.data, width},
            .queryBottleneck = {row, 1, width, true, 1e-6f, gain.data, rope, false, ActivationQuant::None, pos.data, qa.data},
            .queryB = {w, qb.data, width},
            .queryFinish = {row, heads, dim, true, 1e-6f, nullptr, rope, false, ActivationQuant::None, pos.data, qb.data},
            .rawKV = fp(kv.data, dim, width),
            .rawFinish = {row, 1, dim, true, 1e-6f, gain.data, rope, false, ActivationQuant::FP8NopeBF16Rope, pos.data, kv.data}};
        backend::NativeAttentionBinding sparse{llaminar2::DeviceRowRange::fullyActive(1),
            {row, heads, fmt, window, 0, 0, CompressedAccess::None, 1.f / std::sqrt(float(dim)), rope,
             pos.data, qb.data, kv.data, ring.data + 16, nullptr, nullptr, sinks.data, attention.data + 2,
             partial.data + 1, kDeepSeekV4SparseAttentionChunks},
            {row, fmt, window, pos.data, kv.data, ring.data + 16}, std::nullopt,
            backend::NativeAttentionPhase::FixedDecodeProjectionOwnsRaw};
        backend::AttentionOutputPartialBinding out{{row, 1, width, width, format, grouped, attention.data + 2, low.data + 1},
            w, {output.data + 1, width}, width, {}, {}, sparse.raw};
        if (quant)
        {
            // Model the two leases of the same capped K32 workspace, not
            // private ingress/output planes that could mask a missing join.
            in.codes = {codes.data + 16, width};
            in.scales = {scales.data + 1, width / 32};
            out.codes = in.codes;
            out.scales = in.scales;
        }
        const auto reserve = llaminar2::NativeCoResidencyReservation::none();
        const auto prepare = [&](const auto &middle, const auto &last) {
            return backend::NativeAttentionProgram::preparePreSum(device, in, middle, last, 17u, reserve,
                DecodeAttentionLayout::GeneralPreSum);
        };
        auto bad = sparse;
        ++bad.attention.query;
        ASSERT_THROW((void)prepare(bad, out), std::invalid_argument);
        bad = sparse;
        bad.attention.partial = qb.data + 1;
        ASSERT_THROW((void)prepare(bad, out), std::invalid_argument);
        auto foreign = out;
        foreign.lowRank.output = output.data + 2;
        ASSERT_THROW((void)prepare(sparse, foreign), std::invalid_argument);
        foreign = out;
        foreign.raw.reset();
        ASSERT_THROW((void)prepare(sparse, foreign), std::invalid_argument);
        if (const auto *const q = std::get_if<projection::NativeDecodeProjection>(&w);
            q && q->weights.codebook_id == 19u && !q->weights.mins && !q->weights.emins && !q->weights.metadata_layout)
        {
            auto odd = *q; // The Q8_0 tile loads sixteen weight bytes at once: a GPU traps on another address.
            odd.weights.payload += 8;
            foreign = out;
            foreign.outputWeights = odd;
            ASSERT_THROW((void)prepare(sparse, foreign), std::invalid_argument);
        }
        DeviceBuffer<int> visits(llaminar2::sampling_math::kDeviceGenerationControlCount);
        auto measured = sparse;
        measured.visit = {visits.data + GridVisit::offset(GridPhase::Decode), 0, 1};
        auto joined = prepare(measured, out);
        ASSERT_EQ(joined.decodeMode(), backend::NativeAttentionDecodeMode::GeneralDirect);
        auto first = backend::DecodeIngressProgram::prepare(device, in, 17u, reserve);
        auto middle = backend::NativeAttentionProgram::prepare(device, sparse, 17u, reserve);
        auto last = backend::DecodeOutputProgram::preparePartial(device, out, 17u, reserve);
        llaminar2::CUDAGraphCapture candidate(stream_, ordinal), reference(stream_, ordinal);
        ASSERT_TRUE(reference.beginCapture());
        first.record(stream_, 17u);
        middle.record(stream_, 17u);
        last.record(stream_, 17u);
        ASSERT_TRUE(reference.endCapture() && reference.instantiate());
        ASSERT_TRUE(candidate.beginCapture());
        joined.record(stream_, 17u);
        ASSERT_TRUE(candidate.endCapture() && candidate.instantiate());
        ASSERT_EQ(candidate.computeNodeCount(), 1u);
        ASSERT_EQ(candidate.loweredLiveLaunchSiteCount(), 0u);
        std::size_t n = 1;
        cudaGraphNode_t node{};
        CUDA_OK(cudaGraphGetNodes(candidate.graph(), &node, &n));
        ASSERT_EQ(n, 1u);
        cudaKernelNodeParams params{};
        cudaKernelNodeAttrValue cooperative{};
        CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
        CUDA_OK(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeCooperative, &cooperative));
        ASSERT_EQ(cooperative.cooperative, 1);
        ASSERT_EQ(params.blockDim.x, 256u);
        const char *entry = nullptr;
        CUDA_OK(cudaFuncGetName(&entry, params.func));
        const auto *const codebook = std::get_if<projection::NativeDecodeProjection>(&w);
        const bool dispatches = codebook && !(codebook->weights.codebook_id == 19u && !codebook->weights.mins && !codebook->weights.emins &&
                                              !codebook->weights.metadata_layout);
        ASSERT_STREQ(entry, dispatches ? "deepSeekV4GeneralPreSum" : "deepSeekV4GeneralPreSumQ8") << "only other codebooks need the dispatch per block";
        int sms = 0, resident = 0;
        CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ordinal));
        CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, params.func, 256, params.sharedMemBytes));
        // Query-A and Raw-KV share the normalized wave. K32 owns 32 columns per tile.
        ASSERT_EQ(params.gridDim.x, std::min(unsigned(sms * resident), unsigned(dim + (quant ? width / 32 : width))));
        for (int position : {0, 22, 23, 4095, 0})
        {
            SCOPED_TRACE(position);
            std::vector<std::uint8_t> expected;
            for (int pass = 0; pass < 3; ++pass)
            {
                upload(pos, std::vector<int>{position});
                upload(trunk, randomVector(trunk.count, 155 + position, 0.25f));
                upload(ring, raw);
                if (quant)
                {
                    upload(codes, std::vector<std::int8_t>(codes.count, 99));
                    upload(scales, std::vector<float>(scales.count, -911.f));
                }
                for (auto *b : {&attention, &partial, &low, &output}) upload(*b, std::vector<float>(b->count, -911.f));
                upload(visits, std::vector<int>(visits.count));
                ASSERT_TRUE((pass ? candidate : reference).launch());
                checkDecodePreSum(visits, pass != 0);
                std::vector<std::uint8_t> actual;
                const auto save = [&](const auto &b) {
                    const auto v = download(b);
                    const auto *p = reinterpret_cast<const std::uint8_t *>(v.data());
                    actual.insert(actual.end(), p, p + v.size() * sizeof(v[0]));
                };
                for (auto *b : {&mixes, &input, &post, &comb, &qa, &qb, &kv, &attention, &low, &output}) save(*b);
                save(ring);
                if (quant)
                {
                    const auto q = download(codes);
                    const auto s = download(scales);
                    ASSERT_TRUE(std::all_of(q.begin(), q.begin() + 16, [](auto v) { return v == 99; }));
                    ASSERT_TRUE(std::all_of(q.end() - 16, q.end(), [](auto v) { return v == 99; }));
                    ASSERT_EQ(s.front(), -911.f);
                    ASSERT_EQ(s.back(), -911.f);
                    save(codes);
                    save(scales);
                }
                const auto result = download(output);
                ASSERT_EQ(result.front(), -911.f);
                ASSERT_EQ(result.back(), -911.f);
                ASSERT_TRUE(std::all_of(result.begin() + 1, result.end() - 1,
                    [](float x) { return x != -911.f && std::isfinite(x); }));
                if (pass) ASSERT_EQ(actual, expected);
                else expected = std::move(actual);
            }
        }
    };
    for (const auto &format : llaminar2::test::quantizedVerifierFormats())
    {
        SCOPED_TRACE(format.label);
        auto source = format.create({width, width}, 156);
        auto prepared = llaminar2::test::makeGpuPreparedGemm(source.get(), device, std::string("dsv4.presum.") + format.label);
        llaminar2::DeviceNativeQuantisedMatrixDesc descriptor;
        ASSERT_TRUE(prepared.kernel->inspectPreparedNativeQuantisedMatrixDesc(descriptor));
        ASSERT_NO_FATAL_FAILURE(run(projection::NativeDecodeProjection{descriptor}, WeightFormat::Q8_0, q8.data));
    }
    ASSERT_NO_FATAL_FAILURE(run(projection::FloatingDecodeProjection{Encoding::FP32, matrix.data, width, width},
        WeightFormat::FP32, matrix.data));
    for (auto encoding : {Encoding::FP16, Encoding::BF16})
    {
        std::vector<std::uint16_t> words(weights.size());
        for (std::size_t i = 0; i < words.size(); ++i)
            words[i] = encoding == Encoding::BF16 ? static_cast<std::uint16_t>(qat::bitsOf(weights[i]) >> 16)
                : static_cast<std::uint16_t>(0x2400u | ((i * 13u) & 0x03ffu) | ((i & 1u) << 15));
        upload(half, words);
        ASSERT_NO_FATAL_FAILURE(run(projection::FloatingDecodeProjection{encoding, half.data, width, width},
            encoding == Encoding::BF16 ? WeightFormat::BF16 : WeightFormat::FP32,
            encoding == Encoding::BF16 ? static_cast<const void *>(half.data) : matrix.data));
    }
}
#endif
