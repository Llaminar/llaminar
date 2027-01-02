/**
 * @file DeepSeekV4DraftLatencyReplay.inc
 * @brief The draft mixer with one warp per output, and the Markov bias with its operands held, against host arithmetic.
 *
 * Included after DeepSeekV4DSparkGreedyMarkovReplay.inc in Test__DeepSeekV4CUDAKernels.cpp. Also the split vocabulary head of NextN.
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

/**
 * @return The logits that CUDADraftHeadPlane defines for one row, computed on the CPU with the same roundings: an exact integer dot per block of 32 values and one
 * fused chain over the blocks. With @p chains > 1 every chain takes an equal part of the blocks, and neighbours are added pairwise.
 */
std::vector<float> draftHeadOracle(const std::vector<std::uint16_t> &weights, int columns, int width, const std::vector<float> &input, int chains = 1)
{
    constexpr int block = 32;
    const int blocks = width / block;
    const auto roundRow = [&](const float *x, float unit, std::int8_t *to) {
        for (int k = 0; k < block; ++k) to[k] = static_cast<std::int8_t>(unit > 0.f ? std::nearbyint(x[k] / unit) : 0.f);
    };
    const auto top = [&](const float *x) {
        float m = 0.f;
        for (int k = 0; k < block; ++k) m = std::max(m, std::abs(x[k]));
        return m;
    };
    std::vector<std::int8_t> row(width), codes(width);
    std::vector<float> rowScale(blocks), scale(blocks), values(width), out(columns);
    for (int b = 0; b < blocks; ++b)
    {
        const float unit = top(&input[b * block]) / 127.f;
        roundRow(&input[b * block], unit, &row[b * block]);
        rowScale[b] = unit / 1024.f;
    }
    for (int column = 0; column < columns; ++column)
    {
        for (int k = 0; k < width; ++k) values[k] = std::bit_cast<float>(static_cast<std::uint32_t>(weights[std::size_t(column) * width + k]) << 16);
        for (int b = 0; b < blocks; ++b)
        {
            const float wanted = top(&values[b * block]) / 127.f * 1024.f;
            // The next binary16 number that is not smaller; the test uses normal numbers only.
            int exponent = 0;
            const float mantissa = std::frexp(wanted, &exponent);
            scale[b] = wanted > 0.f ? std::ldexp(std::ceil(mantissa * 2048.f) / 2048.f, exponent) : 0.f;
            roundRow(&values[b * block], scale[b] / 1024.f, &codes[b * block]);
        }
        std::vector<float> sum(chains);
        for (int b = 0; b < blocks; ++b)
        {
            int dot = 0;
            for (int k = 0; k < block; ++k) dot += int(codes[b * block + k]) * int(row[b * block + k]);
            float &chain = sum[b / (blocks / chains)];
            chain = std::fma(static_cast<float>(dot), rowScale[b] * scale[b], chain);
        }
        for (; sum.size() > 1; sum.resize(sum.size() / 2))
            for (std::size_t i = 0; i < sum.size() / 2; ++i) sum[i] = sum[2 * i] + sum[2 * i + 1];
        out[column] = sum[0];
    }
    return out;
}

/**
 * @test The draft exit updates the streams bit for bit as the separate stream write, and gives the raw and normalized head rows of the separate mix and head read within
 * rounding. A row has the same bits with fewer rows behind it, and rows that are not live stay untouched.
 */
TEST_F(DeepSeekV4CUDAKernels, DraftExitReplay)
{
    using llaminar2::deepseek4::CUDADraftExit;
    constexpr int rows = 5, hc = CUDADraftExit::kStreams, hidden = CUDADraftExit::kHidden;
    constexpr float eps = 1e-6f, poison = -77.25f;
    const std::size_t cells = std::size_t(rows) * hidden;
    const auto streams = randomVector(cells * hc, 601, 2.f);
    DeviceBuffer<float> block(cells), post(rows * hc), comb(rows * hc * hc), mixer(std::size_t(hc) * hc * hidden), scale(1), base(hc), gain(hidden);
    upload(block, randomVector(block.count, 602, 3.f));
    upload(post, randomVector(post.count, 603));
    upload(comb, randomVector(comb.count, 604, 0.3f));
    upload(mixer, randomVector(mixer.count, 605, 0.02f));
    upload(scale, std::vector<float>{0.7f});
    upload(base, randomVector(hc, 606));
    upload(gain, randomVector(hidden, 607));
    DeviceBuffer<float> oldTrunk(cells * hc), oldMix(rows * hc), oldRaw(cells), oldNormalized(cells);
    upload(oldTrunk, streams);
    const RowExtent extent{rows, nullptr};
    gpu_->hcWrite({.extent = extent, .hc = hc, .hidden = hidden, .block = block.data, .post = post.data, .comb = comb.data, .trunk = oldTrunk.data, .output = oldTrunk.data}, stream_);
    gpu_->groupedProjection({.extent = extent, .groups = 1, .rank = hc, .groupWidth = hc * hidden, .format = WeightFormat::FP32, .weight = mixer.data, .input = oldTrunk.data,
        .output = oldMix.data}, stream_);
    gpu_->hcRead({.extent = extent, .hc = hc, .hidden = hidden, .head = true, .normEps = eps, .hcEps = eps, .trunk = oldTrunk.data, .mixes = oldMix.data, .scale = scale.data,
        .base = base.data, .gain = gain.data, .outputEps = eps, .mixed = oldRaw.data, .output = oldNormalized.data}, stream_);
    const auto wantedTrunk = download(oldTrunk), wantedRaw = download(oldRaw), wantedNormalized = download(oldNormalized);
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    DeviceBuffer<float> trunk(cells * hc), raw(cells), normalized(cells);
    std::vector<float> allRaw, allNormalized;
    for (const int live : {rows, 1, 3})
    {
        SCOPED_TRACE(live);
        upload(trunk, streams);
        for (auto *b : {&raw, &normalized}) upload(*b, std::vector<float>(cells, poison));
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        llaminar2::deepseek4::recordCUDADraftExit({.rows = live, .block = block.data, .post = post.data, .comb = comb.data, .trunk = trunk.data, .mixer = mixer.data, .scale = scale.data,
            .base = base.data, .gain = gain.data, .normEps = eps, .hcEps = eps, .outputEps = eps, .raw = raw.data, .normalized = normalized.data}, stream_);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_EQ(graph.computeNodeCount(), 1u);
        ASSERT_TRUE(graph.instantiate());
        ASSERT_TRUE(graph.launch());
        const auto gotTrunk = download(trunk), gotRaw = download(raw), gotNormalized = download(normalized);
        const std::size_t done = std::size_t(live) * hidden;
        EXPECT_EQ(std::memcmp(gotTrunk.data(), wantedTrunk.data(), done * hc * sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(gotTrunk.data() + done * hc, streams.data() + done * hc, (cells - done) * hc * sizeof(float)), 0);
        const auto close = [&](const std::vector<float> &got, const std::vector<float> &wanted) {
            float largest = 0.f, apart = 0.f;
            for (std::size_t i = 0; i < done; ++i) largest = std::max(largest, std::abs(wanted[i])), apart = std::max(apart, std::abs(got[i] - wanted[i]));
            EXPECT_GT(largest, 0.1f);
            EXPECT_LE(apart, 4e-6f * largest);
            EXPECT_TRUE(std::all_of(got.begin() + std::ptrdiff_t(done), got.end(), [](float v) { return v == poison; }));
        };
        close(gotRaw, wantedRaw);
        close(gotNormalized, wantedNormalized);
        if (live == rows) allRaw = gotRaw, allNormalized = gotNormalized;
        EXPECT_EQ(std::memcmp(gotRaw.data(), allRaw.data(), done * sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(gotNormalized.data(), allNormalized.data(), done * sizeof(float)), 0);
    }
}

/**
 * @test The step entry gives the trunk that a CPU computes from the same token, residuals and joint matrix, bit for bit, and the row list of the separate publisher.
 *
 * Step zero takes the anchor and the carried residual, step one the first proposal and the trunk of step zero, which it overwrites.
 */
TEST_F(DeepSeekV4CUDAKernels, NextNStepEntryReplay)
{
    using Program = llaminar2::deepseek4::CUDANextNStepEntryProgram;
    using Plane = llaminar2::deepseek4::CUDADraftHeadPlane;
    constexpr int hidden = 4096, hc = Program::kStreams, vocab = 512, frontier = 50;
    constexpr float eps = 1e-6f;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr); // Admits the physical metadata that prepare() reads.
    const auto half = [](float v) { return static_cast<std::uint16_t>(qat::bitsOf(v) >> 16); };
    const auto words = [&](std::size_t n, unsigned seed, float scale) {
        std::vector<std::uint16_t> out(n);
        std::ranges::transform(randomVector(n, seed, scale), out.begin(), half);
        return out;
    };
    const auto table = words(std::size_t(vocab) * hidden, 501, 1.f), matrix = words(std::size_t(hidden) * 2 * hidden, 502, 0.02f);
    const auto carried = randomVector(std::size_t(hc) * hidden, 503, 3.f), embeddingGain = randomVector(hidden, 504), hiddenGain = randomVector(hidden, 505);
    DeviceBuffer<std::uint16_t> embeddings(table.size()), joint(matrix.size());
    DeviceBuffer<float> carry(carried.size()), gainE(hidden), gainH(hidden), trunk(carried.size());
    DeviceBuffer<int> position(1), anchor(1), proposals(2), counts(2), tokens(1), positions(1), residuals(1);
    DeviceBuffer<std::uint8_t> planeBytes(Plane::bytes(hidden, 2 * hidden)), exchange(Program::exchangeBytes());
    upload(embeddings, table);
    upload(joint, matrix);
    upload(carry, carried);
    upload(gainE, embeddingGain);
    upload(gainH, hiddenGain);
    upload(position, std::vector<int>{frontier});
    upload(anchor, std::vector<int>{77});
    upload(proposals, std::vector<int>{vocab - 1, -1});
    upload(trunk, std::vector<float>(trunk.count, -77.25f));
    const auto plane = Plane::encode(joint.data, 0, hidden, 2 * hidden, {reinterpret_cast<std::byte *>(planeBytes.data), planeBytes.count}, stream_);
    // Normalized and scaled as the kernel does it: 256 chains of 16 values, pairs of lanes, then the eight warps in order.
    const auto normalized = [&](const float *x, const std::vector<float> &gain) {
        float all = 0.f;
        for (int warp = 0; warp < 8; ++warp)
        {
            std::array<float, 32> lane{};
            for (int l = 0; l < 32; ++l)
                for (int i = 0; i < hidden / 256; ++i) lane[l] = std::fma(x[i * 256 + warp * 32 + l], x[i * 256 + warp * 32 + l], lane[l]);
            for (int stride = 16; stride > 0; stride >>= 1)
                for (int l = 0; l < stride; ++l) lane[l] += lane[l + stride];
            all += lane[0];
        }
        const float inverse = 1.f / std::sqrt(all / float(hidden) + eps);
        std::vector<float> out(hidden);
        for (int d = 0; d < hidden; ++d) out[d] = x[d] * inverse * gain[d];
        return out;
    };
    auto before = carried;
    for (const int step : {0, 1})
    {
        SCOPED_TRACE(step);
        const int token = step ? vocab - 1 : 77;
        const auto program = Program::prepare(device, {.source = {.frontier = position.data, .anchor = anchor.data, .proposals = proposals.data, .step = step, .contextLimit = 1000, .vocab = vocab},
            .join = {.rows = {counts.data, tokens.data, positions.data, residuals.data}, .capacity = 1, .hidden = hidden, .hc = hc, .vocab = vocab, .normEps = eps,
                .embeddingSource = embeddings.data, .sourceType = llaminar2::TensorType::BF16, .packedLayout = {}, .tables = {}, .leading = carry.data, .residuals = trunk.data,
                .embeddingGain = gainE.data, .hiddenGain = gainH.data},
            .joint = plane, .exchange = {reinterpret_cast<std::byte *>(exchange.data), exchange.count}, .output = trunk.data}, 7u);
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        program.record(stream_, 7u);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_EQ(graph.computeNodeCount(), 1u);
        ASSERT_TRUE(graph.instantiate());
        ASSERT_TRUE(graph.launch());
        const auto got = download(trunk);
        std::vector<float> values(hidden);
        for (int d = 0; d < hidden; ++d) values[d] = std::bit_cast<float>(static_cast<std::uint32_t>(table[std::size_t(token) * hidden + d]) << 16);
        const auto embedded = normalized(values.data(), embeddingGain);
        for (int stream = 0; stream < hc; ++stream)
        {
            auto input = embedded;
            const auto residual = normalized(before.data() + std::ptrdiff_t(stream) * hidden, hiddenGain);
            input.insert(input.end(), residual.begin(), residual.end());
            const auto expected = draftHeadOracle(matrix, hidden, 2 * hidden, input, 8);
            int wrong = 0;
            float apart = 0.f;
            for (int d = 0; d < hidden; ++d)
                if (const float value = got[std::size_t(stream) * hidden + d]; qat::bitsOf(value) != qat::bitsOf(expected[d])) ++wrong, apart = std::max(apart, std::abs(value - expected[d]));
            EXPECT_EQ(wrong, 0) << "stream " << stream << ", at most " << apart << " apart";
        }
        EXPECT_EQ(download(tokens), std::vector<int>{token});
        EXPECT_EQ(download(positions), std::vector<int>{frontier - 1 + step});
        EXPECT_EQ(download(residuals), std::vector<int>{step ? 0 : -1});
        EXPECT_EQ(download(counts), (std::vector<int>{1, hc}));
        before = got;
    }
}

/**
 * @test Each half of the split NextN head gives the logits of the eight-bit copy bit for bit as the CPU computes them, and the winner, masses and confidence of the whole row.
 *
 * The other card is scripted: its best token and its masses come from the whole head. The best token lies in either half, or in both with equal logits,
 * where the lower identifier wins. Token ranges of the other card must stay untouched.
 */
TEST_F(DeepSeekV4CUDAKernels, NextNSplitProposalReplay)
{
    using Program = CUDANextNSplitProposalProgram;
    constexpr int vocab = 10001, width = 4096, step = 1, ranges = CUDANextNProposal{.vocab = vocab}.partialCount(), columns = CUDANextNProposal::kColumnsPerPartial;
    static_assert(ranges == 5 && Program::firstRange(ranges, 1, 2) == 2);
    constexpr float poison = -77.25f;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr); // Admits the physical metadata that prepare() reads.
    DeviceBuffer<float> hidden(width), logits(vocab), whole(vocab), top(1), wholeTop(1), partials(ranges), wholePartials(ranges), probability(2), wholeProbability(2),
        confidence(2), wholeConfidence(2), blockValues(Program::kMaxBlocks);
    DeviceBuffer<std::uint16_t> matrix(std::size_t(vocab) * width);
    DeviceBuffer<int> winner(1), wholeWinner(1), support(2), wholeSupport(2), proposals(2), wholeProposals(2), blockIds(Program::kMaxBlocks);
    DeviceBuffer<std::uint8_t> planeBytes(llaminar2::deepseek4::CUDADraftHeadPlane::bytes(vocab, width));
    const auto input = randomVector(width, 301), noise = randomVector(matrix.count, 302, 0.02f);
    upload(hidden, input);
    const auto half = [](float v) { return static_cast<std::uint16_t>(qat::bitsOf(v) >> 16); };
    for (const auto &best : {std::vector<int>{100}, std::vector<int>{9000}, std::vector<int>{vocab - 1}, std::vector<int>{4095, 4096}})
    {
        SCOPED_TRACE(best.front());
        std::vector<std::uint16_t> words(matrix.count);
        for (std::size_t i = 0; i < words.size(); ++i) words[i] = half(noise[i]);
        for (const int column : best)
            for (int k = 0; k < width; ++k) words[std::size_t(column) * width + k] = half(0.003f * input[k]);
        upload(matrix, words);
        const float *x[]{hidden.data}, *w[]{reinterpret_cast<const float *>(matrix.data)};
        float *y[]{whole.data};
        ASSERT_TRUE(cudaFp32x16_tiny_batched_projection(x, w, y, 1, vocab, width, 1, 1, ordinal, stream_, nullptr, nullptr));
        const auto exact = download(whole);
        const auto all = draftHeadOracle(words, vocab, width, input);
        float largest = 0.f, worst = 0.f;
        for (int i = 0; i < vocab; ++i)
        {
            largest = std::max(largest, std::abs(exact[i]));
            worst = std::max(worst, std::abs(exact[i] - all[i]));
        }
        std::printf("NEXTN_DRAFT_HEAD largest=%.3f worst_error=%.5f\n", largest, worst);
        EXPECT_LT(worst, 0.01f * largest);
        EXPECT_EQ(std::max_element(exact.begin(), exact.end()) - exact.begin(), std::max_element(all.begin(), all.end()) - all.begin());
        upload(whole, all);
        const auto bestOf = [&](int from, int to) { return static_cast<int>(std::max_element(all.begin() + from, all.begin() + to) - all.begin()); };
        const int token = bestOf(0, vocab);
        ASSERT_EQ(token, best.front());
        upload(wholeWinner, std::vector<int>{token});
        upload(wholeTop, std::vector<float>{all[token]});
        for (auto *f : {&wholeProbability, &wholeConfidence}) upload(*f, std::vector<float>(2, poison));
        for (auto *i : {&wholeSupport, &wholeProposals}) upload(*i, std::vector<int>(2, -5));
        recordCUDANextNProposal({.step = step, .vocab = vocab, .supportStride = 1, .logits = whole.data, .winner = wholeWinner.data, .winnerLogit = wholeTop.data,
            .partials = wholePartials.data, .support = wholeSupport.data, .proposals = wholeProposals.data, .probability = wholeProbability.data,
            .confidence = wholeConfidence.data}, stream_);
        const auto masses = download(wholePartials);
        for (const int rank : {0, 1})
        {
            SCOPED_TRACE(rank);
            const auto limit = [&](int r) { return std::min(vocab, Program::firstRange(ranges, r, 2) * columns); };
            const int first = limit(rank), end = limit(rank + 1), other = bestOf(limit(1 - rank), limit(2 - rank));
            ScriptedPeer peer(rank, stream_);
            std::vector<float> champion(ScriptedPeer::columns), rest(ScriptedPeer::columns);
            champion[2 * (1 - rank)] = all[other];
            champion[2 * (1 - rank) + 1] = static_cast<float>(other);
            for (int r = 0; r < ranges; ++r)
                if (r * columns < first || r * columns >= end) rest[r] = masses[r];
            peer.deliver(champion);
            peer.deliverNext(rest);
            for (auto *f : {&logits, &top, &partials, &probability, &confidence}) upload(*f, std::vector<float>(f->count, poison));
            for (auto *i : {&winner, &support, &proposals}) upload(*i, std::vector<int>(i->count, -5));
            const auto [ownFirst, ownCount] = Program::ownColumns(vocab, rank, 2);
            ASSERT_EQ(ownFirst, first);
            ASSERT_EQ(ownFirst + ownCount, end);
            const auto plane = llaminar2::deepseek4::CUDADraftHeadPlane::encode(matrix.data, ownFirst, ownCount, width,
                {reinterpret_cast<std::byte *>(planeBytes.data), planeBytes.count}, stream_);
            const auto program = Program::prepare(device, {.proposal = {.step = step, .vocab = vocab, .supportStride = 1, .logits = logits.data, .winner = winner.data,
                    .winnerLogit = top.data, .partials = partials.data, .support = support.data, .proposals = proposals.data, .probability = probability.data,
                    .confidence = confidence.data}, .hidden = hidden.data, .head = plane, .logits = logits.data, .winner = winner.data,
                .winnerLogit = top.data, .blockValues = blockValues.data, .blockIds = blockIds.data, .peer = peer.binding()}, 7u);
            llaminar2::CUDAGraphCapture graph(stream_, ordinal);
            ASSERT_TRUE(graph.beginCapture());
            program.record(stream_, 7u);
            ASSERT_TRUE(graph.endCapture());
            ASSERT_EQ(graph.computeNodeCount(), 1u);
            ASSERT_TRUE(graph.instantiate());
            ASSERT_TRUE(graph.launch());
            const auto got = download(logits);
            int wrong = 0;
            float apart = 0.f;
            for (int i = first; i < end; ++i)
                if (qat::bitsOf(got[i]) != qat::bitsOf(all[i])) ++wrong, apart = std::max(apart, std::abs(got[i] - all[i]));
            EXPECT_EQ(wrong, 0) << "of " << end - first << " logits, at most " << apart << " apart";
            for (int i = 0; i < vocab; ++i)
                if (i < first || i >= end) ASSERT_EQ(got[i], poison) << i;
            EXPECT_EQ(download(winner), download(wholeWinner));
            EXPECT_EQ(download(support), download(wholeSupport));
            EXPECT_EQ(download(proposals), download(wholeProposals));
            const auto equal = [&](const DeviceBuffer<float> &left, const DeviceBuffer<float> &right) {
                const auto l = download(left), r = download(right);
                return std::memcmp(l.data(), r.data(), l.size() * sizeof(float)) == 0;
            };
            EXPECT_TRUE(equal(top, wholeTop));
            EXPECT_TRUE(equal(partials, wholePartials));
            EXPECT_TRUE(equal(probability, wholeProbability));
            EXPECT_TRUE(equal(confidence, wholeConfidence));
            EXPECT_TRUE(peer.closedFirstLane(2));
        }
    }
}

/**
 * @test Each half of a shared DSpark vocabulary gives the head rows, biased logits, winners and confidences of the whole one, bit for bit.
 *
 * The other card is scripted: its best tokens come from the whole vocabulary. Two rows, because a scripted card can send only two exchanges ahead. The second row
 * depends on the winner of the first one, which lies in either half, or in both with equal logits, where the lower identifier wins.
 */
TEST_F(DeepSeekV4CUDAKernels, DSparkSharedVocabularyReplay)
{
    constexpr int vocab = 9001, rows = 2, hidden = 4096, rank = 256, partials = 282, middle = vocab / 2;
    constexpr float poison = -77.25f;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr); // Admits the physical metadata that prepare() reads.
    using Projection = llaminar2::cuda::FloatingDecodeProjection;
    const auto half = [](float v) { return static_cast<std::uint16_t>(qat::bitsOf(v) >> 16); };
    DeviceBuffer<float> w1(vocab * rank), h(rows * hidden), confWeight(hidden + rank), embedding(rank), confInput(hidden + rank), partial(partials);
    DeviceBuffer<std::uint16_t> w2(vocab * rank), head(std::size_t(vocab) * hidden);
    DeviceBuffer<int> anchor(1), partialId(partials);
    DeviceBuffer<std::uint8_t> planeBytes(llaminar2::deepseek4::CUDADraftHeadPlane::bytes(vocab, hidden));
    int processors = 0;
    CUDA_OK(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, ordinal));
    struct Results
    {
        DeviceBuffer<float> logits{rows * vocab}, bias{vocab}, conf{rows}, probability{rows};
        DeviceBuffer<int> support{rows}, proposal{rows};
    } whole, own, fewer;
    const auto states = randomVector(h.count, 401), noise = randomVector(head.count, 402, 0.02f), bias = randomVector(w2.count, 403, 0.02f);
    upload(h, states);
    const auto inputWeights = randomVector(w1.count, 404);
    upload(w1, inputWeights);
    upload(confWeight, randomVector(confWeight.count, 405));
    upload(anchor, std::vector<int>{1234});
    std::vector<std::uint16_t> biasWords(w2.count);
    std::ranges::transform(bias, biasWords.begin(), half);
    // Head projection of rows [2, hidden] on the columns [first, first + count), dense, then the program.
    DeviceBuffer<std::uint8_t> biasBytes(llaminar2::deepseek4::CUDADraftHeadPlane::bytes(vocab, rank));
    bool held = false; // Whether the blocks hold an eight-bit copy of the bias columns, or read the BF16 matrix in every row.
    const auto run = [&](Results &to, int first, int count, const llaminar2::PeerPushBinding &peer, int proposals) {
        const auto bias = held ? llaminar2::deepseek4::CUDADraftHeadPlane::encode(w2.data, first, count, rank, {reinterpret_cast<std::byte *>(biasBytes.data), biasBytes.count}, stream_)
                               : llaminar2::deepseek4::CUDADraftHeadPlane{};
        for (auto *f : {&to.logits, &to.bias, &to.conf, &to.probability}) upload(*f, std::vector<float>(f->count, poison));
        for (auto *i : {&to.support, &to.proposal}) upload(*i, std::vector<int>(i->count, -5));
        const bool shared = peer.endpoints != nullptr;
        const auto program = CUDADSparkGreedyMarkovProgram::prepare(device, {
            .rows = {vocab, hidden, rank, h.data, embedding.data, to.bias.data, to.logits.data, confInput.data, confWeight.data, WeightFormat::FP32, to.conf.data},
            .blockRows = proposals, .vocab = vocab, .anchor = anchor.data, .inputWeights = w1.data, .biasWeights = Projection{Projection::Encoding::BF16, w2.data, vocab, rank},
            .partialIds = {partialId.data, partials}, .partialValues = {partial.data, partials}, .supportStride = 1, .support = to.support.data,
            .probability = to.probability.data, .proposal = to.proposal.data, .firstColumn = shared ? first : 0, .columns = shared ? count : 0, .peer = peer, .bias = bias}, 7u);
        const auto plane = llaminar2::deepseek4::CUDADraftHeadPlane::encode(head.data, first, count, hidden, {reinterpret_cast<std::byte *>(planeBytes.data), planeBytes.count}, stream_);
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        plane.record(h.data, proposals, to.logits.data, processors, stream_);
        program.record(stream_, 7u);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        ASSERT_TRUE(graph.launch());
    };
    for (const bool copy : {false, true})
    for (const auto &best : {std::vector<int>{100}, std::vector<int>{8000}, std::vector<int>{middle - 1, middle}})
    {
        SCOPED_TRACE(best.front());
        SCOPED_TRACE(copy ? "held bias" : "bias read in every row");
        held = copy;
        std::vector<std::uint16_t> words(head.count);
        std::ranges::transform(noise, words.begin(), half);
        auto biased = biasWords;
        for (const int column : best) // Best token of both rows. Its bias is zero, so equal columns have equal logits.
        {
            for (int k = 0; k < hidden; ++k) words[std::size_t(column) * hidden + k] = half(0.003f * (states[k] + states[hidden + k]));
            std::fill_n(biased.begin() + std::ptrdiff_t(column) * rank, rank, std::uint16_t{0});
        }
        upload(head, words);
        upload(w2, biased);
        ASSERT_NO_FATAL_FAILURE(run(whole, 0, vocab, {}, rows));
        const auto all = download(whole.logits), allBias = download(whole.bias);
        ASSERT_EQ(download(whole.proposal), std::vector<int>(rows, best.front()));
        // The rolling bias is that of the last row. The logits under it are those of the eight-bit head, as the CPU computes them.
        const auto last = draftHeadOracle(words, vocab, hidden, {states.begin() + (rows - 1) * hidden, states.end()});
        int wrong = 0;
        for (int i = 0; i < vocab; ++i) wrong += qat::bitsOf(all[(rows - 1) * vocab + i]) != qat::bitsOf(last[i] + allBias[i]);
        EXPECT_EQ(wrong, 0);
        if (held) // The last row follows the first winner.
        {
            const auto from = inputWeights.begin() + std::ptrdiff_t(best.front()) * rank;
            const auto expected = draftHeadOracle(biased, vocab, rank, {from, from + rank});
            EXPECT_EQ(std::memcmp(allBias.data(), expected.data(), std::size_t(vocab) * sizeof(float)), 0);
        }
        // A drafter whose last rows cannot be verified computes fewer proposals. The first ones keep their bits, and nothing else is written.
        ASSERT_NO_FATAL_FAILURE(run(fewer, 0, vocab, {}, 1));
        const auto expectPrefix = [](const auto &shorter, const auto &longer, std::size_t live, auto untouched) {
            EXPECT_EQ(std::memcmp(shorter.data(), longer.data(), live * sizeof(shorter[0])), 0);
            EXPECT_TRUE(std::all_of(shorter.begin() + std::ptrdiff_t(live), shorter.end(), [&](auto v) { return v == untouched; }));
        };
        expectPrefix(download(fewer.logits), all, vocab, poison);
        expectPrefix(download(fewer.conf), download(whole.conf), 1, poison);
        expectPrefix(download(fewer.probability), download(whole.probability), 1, poison);
        expectPrefix(download(fewer.proposal), download(whole.proposal), 1, -5);
        expectPrefix(download(fewer.support), download(whole.support), 1, -5);
        for (const int side : {0, 1})
        {
            SCOPED_TRACE(side);
            const int first = side ? middle : 0, count = side ? vocab - middle : middle;
            ScriptedPeer peer(side, stream_);
            std::vector<float> champion[rows];
            for (int row = 0; row < rows; ++row)
            {
                const auto from = all.begin() + row * vocab + (side ? 0 : middle), to = all.begin() + row * vocab + (side ? middle : vocab);
                const auto top = std::max_element(from, to); // The first one of equal logits.
                champion[row].resize(ScriptedPeer::columns);
                champion[row][2 * (1 - side)] = *top;
                champion[row][2 * (1 - side) + 1] = static_cast<float>(top - all.begin() - row * vocab);
            }
            peer.deliver(champion[0]);
            peer.deliverNext(champion[1]);
            ASSERT_NO_FATAL_FAILURE(run(own, first, count, peer.binding(), rows));
            const auto got = download(own.logits), gotBias = download(own.bias);
            for (int row = 0; row < rows; ++row)
                EXPECT_EQ(std::memcmp(got.data() + row * count, all.data() + row * vocab + first, std::size_t(count) * sizeof(float)), 0) << "row " << row;
            EXPECT_TRUE(std::all_of(got.begin() + rows * count, got.end(), [](float v) { return v == poison; }));
            EXPECT_EQ(std::memcmp(gotBias.data() + first, allBias.data() + first, std::size_t(count) * sizeof(float)), 0);
            EXPECT_EQ(download(own.proposal), download(whole.proposal));
            EXPECT_EQ(download(own.support), download(whole.support));
            EXPECT_EQ(download(own.probability), download(whole.probability));
            const auto confidence = download(own.conf), wholeConfidence = download(whole.conf);
            EXPECT_EQ(std::memcmp(confidence.data(), wholeConfidence.data(), confidence.size() * sizeof(float)), 0);
            EXPECT_TRUE(peer.closedFirstLane(rows));
        }
    }
}

/**
 * @test Batched eight-bit draft-head projection is bit-for-bit identical to single-row record() across kBanks=1, 2, 3,
 * partial tail banks, strided request blocks (blockStride > proposals), and multi-pass batches (> 24 rows), inside a captured graph.
 */
TEST_F(DeepSeekV4CUDAKernels, DraftHeadBatchReplay)
{
    constexpr int columns = 419, width = 1024;
    constexpr float poison = -77.25f;
    int ordinal = -1, processors = 0;
    CUDA_OK(cudaGetDevice(&ordinal));
    CUDA_OK(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, ordinal));
    const auto half = [](float v) { return static_cast<std::uint16_t>(qat::bitsOf(v) >> 16); };
    const auto weightFloats = randomVector(std::size_t(columns) * width, 701, 0.25f);
    std::vector<std::uint16_t> weightWords(weightFloats.size());
    std::ranges::transform(weightFloats, weightWords.begin(), half);
    DeviceBuffer<std::uint16_t> weights(weightWords.size());
    upload(weights, weightWords);
    DeviceBuffer<std::byte> planeBytes(llaminar2::deepseek4::CUDADraftHeadPlane::bytes(columns, width));
    const auto plane = llaminar2::deepseek4::CUDADraftHeadPlane::encode(
        weights.data, 0, columns, width, {planeBytes.data, planeBytes.count}, stream_);

    struct Case { int requests; int proposals; int blockStride; };
    const Case cases[] = {
        {2, 3, 3}, // 6 rows -> kBanks=1 (kStep=8), partial bank
        {4, 3, 5}, // 12 rows -> kBanks=2 (kStep=4), strided blockStride > proposals, partial bank 1
        {8, 2, 2}, // 16 rows -> kBanks=2 (kStep=4), full 2 banks
        {8, 3, 5}, // 24 rows -> kBanks=3 (kStep=4 on Hopper / kBanks=2 2-pass on smaller SMEM), strided
        {6, 5, 6}, // 30 rows -> multi-pass across base loop, strided, partial tail pass
    };
    for (const Case c : cases)
    {
        SCOPED_TRACE("reqs=" + std::to_string(c.requests) + " props=" + std::to_string(c.proposals) + " stride=" + std::to_string(c.blockStride));
        const int totalRows = c.requests * c.proposals;
        const std::size_t inputRows = std::size_t(c.requests) * c.blockStride;
        const auto hostInput = randomVector(inputRows * width, 710 + totalRows + c.blockStride, 1.5f);
        DeviceBuffer<float> hidden(hostInput.size());
        upload(hidden, hostInput);

        // Reference: project each live row individually with single-row record().
        std::vector<float> expected(std::size_t(totalRows) * columns);
        DeviceBuffer<float> oneRow(columns);
        for (int req = 0; req < c.requests; ++req)
        {
            for (int loc = 0; loc < c.proposals; ++loc)
            {
                const int row = req * c.proposals + loc;
                plane.record(hidden.data + std::size_t(req * c.blockStride + loc) * width, 1, oneRow.data, processors, stream_);
                const auto gotOne = download(oneRow);
                std::memcpy(expected.data() + std::size_t(row) * columns, gotOne.data(), std::size_t(columns) * sizeof(float));
            }
        }

        // Batched projection inside a captured graph with trailing poison guard.
        constexpr std::size_t kGuard = 64;
        DeviceBuffer<float> logits(std::size_t(totalRows) * columns + kGuard);
        upload(logits, std::vector<float>(logits.count, poison));
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        plane.recordBatch(hidden.data, c.requests, c.proposals, c.blockStride, logits.data, processors, stream_);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_EQ(graph.computeNodeCount(), 1u);
        ASSERT_TRUE(graph.instantiate());
        ASSERT_TRUE(graph.launch());
        const auto got = download(logits);
        EXPECT_EQ(std::memcmp(got.data(), expected.data(), expected.size() * sizeof(float)), 0);
        EXPECT_TRUE(std::all_of(got.begin() + std::ptrdiff_t(expected.size()), got.end(), [](float v) { return v == poison; }));
    }
}
