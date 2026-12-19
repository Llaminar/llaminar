/**
 * @file DeepSeekV4DSparkGreedyMarkovReplay.inc
 * @brief Replay literal predecessor histories against the retained CUDA proposal recurrence.
 */
#include "kernels/cuda/deepseek4/CUDADSparkGreedyMarkov.h"
#include "backends/BackendManager.h"

/** @test Independent integer-valued oracle checks predecessor, original confidence and compact stride. */
TEST_F(DeepSeekV4CUDAKernels, DSparkGreedyMarkovReplay)
{
    constexpr int vocab = 17, rows = 4, hidden = 32, rank = 32, stride = 3;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    struct Frame { int anchor; std::array<int, rows> expected; };
    constexpr Frame frames[]{{1, {4, 7, 10, 13}}, {14, {0, 3, 6, 9}}, {1, {4, 7, 10, 13}}};
    DeviceBuffer<float> w1(vocab*rank), w2(vocab*rank), h(rows*hidden), confWeight(hidden+rank), conf(rows),
        embedding(rank), bias(vocab), logits(rows*vocab), confInput(hidden+rank), partial(1), probability(rows*stride);
    DeviceBuffer<int> anchor(1), partialId(1), support(rows*stride), proposal(rows);
    std::vector<float> lookup(w1.count), projection(w2.count), features(h.count), weights(confWeight.count);
    // One-hot W1; W2 awards 16 to (predecessor+3)%vocab, zero elsewhere.
    for (int t = 0; t < vocab; ++t)
    {
        lookup[t*rank+t] = 1.f;
        projection[((t+3)%vocab)*rank+t] = 16.f;
        weights[hidden+t] = float(t+1);
    }
    weights[0] = 2.f;
    for (int row = 0; row < rows; ++row) features[row*hidden] = float(row+1);
    upload(w1, lookup); upload(w2, projection); upload(h, features); upload(confWeight, weights);
    using Projection = llaminar2::cuda::FloatingDecodeProjection;
    const auto prog = CUDADSparkGreedyMarkovProgram::prepare(device, {
        .rows = {vocab, hidden, rank, h.data, embedding.data, bias.data, logits.data, confInput.data,
            confWeight.data, WeightFormat::FP32, conf.data},
        .blockRows = rows, .vocab = vocab, .anchor = anchor.data, .inputWeights = w1.data,
        .biasWeights = Projection{Projection::Encoding::FP32, w2.data, vocab, rank},
        .partialIds = {partialId.data, 1}, .partialValues = {partial.data, 1}, .supportStride = stride,
        .support = support.data, .probability = probability.data, .proposal = proposal.data}, 7u);
    EXPECT_THROW(prog.record(nullptr, 7u), std::invalid_argument);
    llaminar2::CUDAGraphCapture graph(stream_, ordinal);
    ASSERT_TRUE(graph.beginCapture());
    prog.record(stream_, 7u);
    ASSERT_TRUE(graph.endCapture());
    ASSERT_EQ(graph.computeNodeCount(), 1u);
    ASSERT_TRUE(graph.instantiate());
    for (const auto &frame : frames)
    {
        const std::vector<int> newAnchor{frame.anchor}, poisonIds(rows*stride, -9);
        const std::vector<float> newLogits(rows*vocab, 0.f), poisonP(rows*stride, -3.f);
        upload(anchor, newAnchor); upload(logits, newLogits); upload(support, poisonIds); upload(probability, poisonP);
        ASSERT_TRUE(graph.launch());
        EXPECT_EQ(download(proposal), (std::vector<int>(frame.expected.begin(), frame.expected.end())));
        auto expectedIds = poisonIds;
        auto expectedP = poisonP;
        auto expectedLogits = newLogits;
        std::vector<float> expectedConfidence(rows);
        for (int i = 0; i < rows; ++i)
        {
            expectedIds[i*stride] = frame.expected[i];
            expectedP[i*stride] = 1.f;
            expectedLogits[i*vocab+frame.expected[i]] = 16.f;
            expectedConfidence[i] = float(2*(i+1) + 1 + (i == 0 ? frame.anchor : frame.expected[i-1]));
        }
        EXPECT_EQ(download(support), expectedIds);
        EXPECT_EQ(download(probability), expectedP);
        EXPECT_EQ(download(logits), expectedLogits);
        EXPECT_EQ(download(conf), expectedConfidence);
    }
}
