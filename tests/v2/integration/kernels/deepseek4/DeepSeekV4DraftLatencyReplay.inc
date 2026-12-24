/**
 * @file DeepSeekV4DraftLatencyReplay.inc
 * @brief The draft mixer with one warp per output, and the Markov bias with its operands held, against host arithmetic.
 *
 * Included after DeepSeekV4DSparkGreedyMarkovReplay.inc in Test__DeepSeekV4CUDAKernels.cpp.
 */

/**
 * @test A one-group projection of a few fixed rows equals the original lane order bit for bit.
 * Widths cover the release mixer, a width with a short tail and (BF16/FP32) one that is not a multiple of 32.
 */
TEST_F(DeepSeekV4CUDAKernels, MixerWarpArithmeticReplay)
{
    int device = -1;
    CUDA_OK(cudaGetDevice(&device));
    struct Shape { int rows, rank, width; };
    for (const auto format : {WeightFormat::Q8_0, WeightFormat::BF16, WeightFormat::FP32})
        for (const auto s : {Shape{5, 24, 16384}, Shape{1, 4, 16384}, Shape{6, 24, 544}, Shape{3, 7, 1100}})
        {
            if (format == WeightFormat::Q8_0 && s.width % 32) continue;
            SCOPED_TRACE(testing::Message() << "format " << static_cast<int>(format) << " rows " << s.rows << " rank " << s.rank << " width " << s.width);
            const auto x = randomVector(static_cast<std::size_t>(s.rows) * s.width, 171);
            const auto cells = static_cast<std::size_t>(s.rank) * s.width;
            std::mt19937 rng(172);
            std::vector<std::uint8_t> weight;
            if (format == WeightFormat::Q8_0)
            {
                weight.resize(cells / 32 * math::kQ8BlockBytes);
                for (std::size_t b = 0; b < weight.size(); b += math::kQ8BlockBytes)
                {
                    const auto d = static_cast<std::uint16_t>(0x2000 + rng() % 0x1000);
                    weight[b] = static_cast<std::uint8_t>(d & 0xff);
                    weight[b + 1] = static_cast<std::uint8_t>(d >> 8);
                    for (int i = 2; i < math::kQ8BlockBytes; ++i) weight[b + i] = static_cast<std::uint8_t>(rng());
                }
            }
            else if (format == WeightFormat::BF16)
            {
                weight.resize(cells * sizeof(std::uint16_t));
                auto *const w = reinterpret_cast<std::uint16_t *>(weight.data());
                for (std::size_t i = 0; i < cells; ++i) w[i] = static_cast<std::uint16_t>((0x3c00 + rng() % 0x200 - 0x100) | ((rng() & 1) << 15));
            }
            else
            {
                const auto w = randomVector(cells, 173, 0.05f);
                weight.resize(cells * sizeof(float));
                std::memcpy(weight.data(), w.data(), weight.size());
            }
            const std::size_t outputs = static_cast<std::size_t>(s.rows) * s.rank;
            DeviceBuffer<float> dX(x.size()), dOut(outputs + 8);
            DeviceBuffer<std::uint8_t> dW(weight.size());
            upload(dX, x);
            upload(dW, weight);
            std::vector<float> oracle(dOut.count, -3.0f);
            for (int row = 0; row < s.rows; ++row)
                for (int o = 0; o < s.rank; ++o)
                    oracle[static_cast<std::size_t>(row) * s.rank + o] =
                        warpProjection(format, weight.data(), o, s.width, x.data() + static_cast<std::size_t>(row) * s.width);
            llaminar2::CUDAGraphCapture capture(stream_, device);
            ASSERT_TRUE(capture.beginCapture());
            gpu_->groupedProjection({{s.rows, nullptr}, 1, s.rank, s.width, format, dW.data, dX.data, dOut.data}, stream_);
            ASSERT_TRUE(capture.endCapture());
            ASSERT_EQ(capture.computeNodeCount(), 1u);
            ASSERT_TRUE(capture.instantiate());
            for (int pass = 0; pass < 2; ++pass)
            {
                upload(dOut, std::vector<float>(dOut.count, -3.0f));
                ASSERT_TRUE(capture.launch());
                const auto got = download(dOut);
                EXPECT_EQ(std::memcmp(got.data(), oracle.data(), oracle.size() * sizeof(float)), 0);
            }
        }
}

/**
 * @test The release rank of 256 keeps the bias fold, the biased logits and the winners of the original column dot, and the release width of the confidence keeps
 * the chains of the original single warp.
 */
TEST_F(DeepSeekV4CUDAKernels, DSparkGreedyMarkovHeldRankReplay)
{
    constexpr int vocab = 2500, rows = 5, hidden = 4096, rank = 256, stride = 1, partials = 79;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr); // Admits the physical metadata that prepare() reads.
    using Projection = llaminar2::cuda::FloatingDecodeProjection;
    for (const bool bf16 : {true, false})
    {
        SCOPED_TRACE(bf16);
        DeviceBuffer<float> w1(vocab * rank), h(rows * hidden), confWeight(hidden + rank), conf(rows), embedding(rank), bias(vocab),
            logits(rows * vocab), confInput(hidden + rank), partial(partials), probability(rows);
        DeviceBuffer<std::uint8_t> w2(static_cast<std::size_t>(vocab) * rank * (bf16 ? 2 : 4));
        DeviceBuffer<int> anchor(1), partialId(partials), support(rows), proposal(rows);
        const auto lookup = randomVector(w1.count, 181), prior = randomVector(logits.count, 182);
        auto matrix = randomVector(w1.count, 183);
        std::vector<std::uint8_t> native(w2.count);
        if (bf16)
            for (std::size_t i = 0; i < matrix.size(); ++i)
            {
                std::uint32_t bits;
                std::memcpy(&bits, &matrix[i], 4);
                const auto half = static_cast<std::uint16_t>(bits >> 16);
                std::memcpy(native.data() + i * 2, &half, 2);
                matrix[i] = math::bf16ToFloat(half);
            }
        else std::memcpy(native.data(), matrix.data(), native.size());
        upload(w1, lookup);
        upload(w2, native);
        const auto states = randomVector(h.count, 184), confidenceWeights = randomVector(confWeight.count, 185);
        upload(h, states);
        upload(confWeight, confidenceWeights);
        upload(anchor, std::vector<int>{1234});
        // The host fold of floating_projection::originalWarpDot() for one block of 256 columns.
        const auto dot = [](const float *a, const float *w) {
            float lane[32];
            for (int l = 0; l < 32; ++l)
            {
                float v[8];
                for (int s = 0; s < 8; ++s) v[s] = std::fma(a[l + s * 32], w[l + s * 32], 0.f);
                const float low = (v[0] + v[4]) + (v[2] + v[6]), high = (v[1] + v[5]) + (v[3] + v[7]);
                lane[l] = low + high;
            }
            for (int d = 16; d > 0; d >>= 1)
                for (int l = 0; l < d; ++l) lane[l] += lane[l + d];
            return lane[0];
        };
        auto expected = prior;
        std::vector<int> winners(rows);
        std::vector<float> lastBias(vocab), confidences(rows);
        for (int row = 0, token = 1234; row < rows; ++row)
        {
            float lane[32] = {};
            for (int c = 0; c < hidden + rank; ++c)
                lane[c % 32] = std::fma(confidenceWeights[c], c < hidden ? states[std::size_t(row) * hidden + c] : lookup[std::size_t(token) * rank + c - hidden], lane[c % 32]);
            for (int d = 16; d > 0; d /= 2)
                for (int l = 0; l < d; ++l) lane[l] += lane[l + d];
            confidences[row] = lane[0];
            int best = -1;
            for (int c = 0; c < vocab; ++c)
            {
                lastBias[c] = dot(lookup.data() + std::size_t(token) * rank, matrix.data() + std::size_t(c) * rank);
                float &value = expected[std::size_t(row) * vocab + c];
                value += lastBias[c];
                if (best < 0 || value > expected[std::size_t(row) * vocab + best]) best = c;
            }
            winners[row] = token = best;
        }
        const auto program = CUDADSparkGreedyMarkovProgram::prepare(device, {
            .rows = {vocab, hidden, rank, h.data, embedding.data, bias.data, logits.data, confInput.data,
                confWeight.data, WeightFormat::FP32, conf.data},
            .blockRows = rows, .vocab = vocab, .anchor = anchor.data, .inputWeights = w1.data,
            .biasWeights = Projection{bf16 ? Projection::Encoding::BF16 : Projection::Encoding::FP32, w2.data, vocab, rank},
            .partialIds = {partialId.data, partials}, .partialValues = {partial.data, partials}, .supportStride = stride,
            .support = support.data, .probability = probability.data, .proposal = proposal.data}, 7u);
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        program.record(stream_, 7u);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        for (int pass = 0; pass < 2; ++pass)
        {
            upload(logits, prior);
            ASSERT_TRUE(graph.launch());
            EXPECT_EQ(download(proposal), winners);
            const auto gotConfidences = download(conf);
            EXPECT_EQ(std::memcmp(gotConfidences.data(), confidences.data(), confidences.size() * sizeof(float)), 0);
            const auto gotLogits = download(logits), gotBias = download(bias);
            EXPECT_EQ(std::memcmp(gotLogits.data(), expected.data(), expected.size() * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(gotBias.data(), lastBias.data(), lastBias.size() * sizeof(float)), 0);
        }
    }
}
