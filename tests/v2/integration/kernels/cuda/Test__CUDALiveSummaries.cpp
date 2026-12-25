/**
 * @file Test__CUDALiveSummaries.cpp
 * @brief One control kernel gives the attention of every layer of a captured decode body its live size.
 */
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/common/PagedBodyRecorder.h"
#include "kernels/cuda/paged/CUDAPagedAttention.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

cudaError_t recordCountedLayer(llaminar2::cuda::paged::LiveSummaries &live, unsigned *count, cudaStream_t stream);

namespace
{
using namespace llaminar2;
using namespace llaminar2::cuda::paged;
using namespace llaminar2::paged_attention;
using serving_pages::PageEntry;
using serving_pages::PagePlace;

void check(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
template <class T> struct Memory
{
    T *device = nullptr;
    std::size_t count;
    explicit Memory(std::size_t n) : count(n) { check(cudaMalloc(&device, n * sizeof(T))); check(cudaMemset(device, 0, n * sizeof(T))); }
    ~Memory() { cudaFree(device); }
    Memory(const Memory &) = delete;
    Memory &operator=(const Memory &) = delete;
    void write(const std::vector<T> &v) { check(cudaMemcpy(device, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> read() const { std::vector<T> v(count); check(cudaMemcpy(v.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
const std::vector<std::vector<std::uint32_t>> kHistories{{0, 0, 0}, {2047, 2048, 5}, {31, 32, 33}, {1, 4000, 700}, {0, 1, 2}, {4095, 4095, 4095}, {0, 0, 0}};

DecodeWork workOf(const std::vector<std::uint32_t> &positions)
{
    DecodeWork work{};
    work.rows = static_cast<int>(positions.size());
    for (std::uint32_t i = 0; i < positions.size(); ++i) work.row[i] = {i, positions[i]};
    planDecodeWork(work);
    return work;
}

class Test__CUDALiveSummaries : public testing::Test
{
protected:
    cudaStream_t stream{};
    void SetUp() override { ensureNvidiaFactoryRegistered(); }
    static IWorkerGPUContext &context() { return GPUDeviceContextPool::instance().getNvidiaContext(0); }
    void onDevice(const std::function<void()> &test)
    {
        context().submitAndWait([&] { stream = static_cast<cudaStream_t>(context().defaultStream()); test(); });
    }
    /** @return A graph that can run: deferred launches get their handles only inside a parent. */
    std::unique_ptr<IGPUGraphCapture> capture(const std::function<cudaError_t()> &work)
    {
        source_ = context().createGraphCapture(stream);
        EXPECT_TRUE(source_->beginCapture());
        EXPECT_EQ(work(), cudaSuccess);
        EXPECT_TRUE(source_->endCapture());
        auto parent = context().createGraphCapture(stream);
        const DeviceControlledLoopFragment body[]{{.name = "decode body", .capture = source_.get()}};
        EXPECT_TRUE(parent->buildDeviceControlledTransaction(body));
        EXPECT_TRUE(parent->instantiate());
        return parent;
    }

private:
    std::unique_ptr<IGPUGraphCapture> source_;
};

TEST_F(Test__CUDALiveSummaries, EveryLayerStartsOneBlockForEachSummary)
{
    onDevice([&] {
        for (const std::size_t layers : {1u, 3u, 32u})
        {
            Memory<DecodeWork> work(1);
            Memory<unsigned> counts(layers);
            constexpr int kGroups = 2;
            LiveSummaries live(layers, kGroups, work.device);
            const auto graph = capture([&] {
                cudaError_t status = cudaSuccess;
                for (std::size_t layer = 0; layer < layers && status == cudaSuccess; ++layer) status = recordCountedLayer(live, counts.device + layer, stream);
                return status;
            });
            EXPECT_TRUE(live.complete());
            EXPECT_EQ(recordCountedLayer(live, counts.device, stream), cudaErrorInvalidValue) << "one layer too many";
            EXPECT_EQ(graph->computeNodeCount(), layers + 1) << "one control kernel for all layers";
            for (const auto &positions : kHistories)
            {
                const auto step = workOf(positions);
                work.write({step});
                counts.write(std::vector<unsigned>(layers, 0));
                ASSERT_TRUE(graph->launch());
                check(cudaStreamSynchronize(stream));
                for (const unsigned blocks : counts.read()) EXPECT_EQ(blocks, static_cast<unsigned>(step.parts * kGroups));
            }
        }
    });
}

TEST_F(Test__CUDALiveSummaries, LayersGiveTheBytesOfDirectLaunches)
{
    onDevice([&] {
        constexpr int kQueries = 12, kKeys = 2, kWidth = 128, kRows = 3, kContext = 4096, kPage = 64, kLayers = 3;
        const std::uint32_t token = kKeys * kWidth * 2, section = 2 * token * kPage, frame = kLayers * section;
        std::mt19937 random(3);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        const auto values = [&](std::size_t n) { std::vector<float> v(n); for (auto &x : v) x = normal(random); return v; };
        Memory<std::uint8_t> pool(std::size_t(kRows) * kContext / kPage * frame);
        Memory<PageEntry> table(kRows * kContext / kPage);
        std::vector<PageEntry> entries;
        for (std::uint32_t i = 0; i < table.count; ++i) entries.push_back(PageEntry::make(PagePlace::Resident, static_cast<std::uint32_t>(table.count) - 1 - i));
        table.write(entries);
        std::vector<Layer> layers;
        for (std::uint32_t l = 0; l < kLayers; ++l)
            layers.push_back({Codec::FP16, {pool.device, table.device, frame, l * section, 0, 2 * token, token, token / kKeys, token / kKeys, kContext / kPage, kPage}, {},
                {kQueries, kKeys, kWidth, kQueries / kKeys}, 1.0f / std::sqrt(float(kWidth))});
        Memory<PrefillWork> chunk(1);
        for (const auto &layer : layers)
            for (std::uint32_t request = 0; request < kRows; ++request)
            {
                Memory<float> K(std::size_t(kContext) * kKeys * kWidth), V(K.count);
                K.write(values(K.count)); V.write(values(V.count));
                chunk.write({{{request, 0}, kContext}});
                check(append(layer, chunk.device, K.device, V.device, kContext * kKeys, stream));
                check(cudaStreamSynchronize(stream));
            }
        const std::size_t vector = std::size_t(kQueries) * kWidth;
        const int most = kRows * mostParts(kContext);
        Memory<float> Q(kLayers * kRows * vector), got(Q.count), want(Q.count), sum(most * vector), highest(most * kQueries), total(most * kQueries);
        Q.write(values(Q.count));
        const SummaryBank bank{sum.device, highest.device, total.device};
        Memory<DecodeWork> work(1);
        LiveSummaries live(kLayers, layers[0].heads.groups(), work.device);
        const auto graph = capture([&] {
            cudaError_t status = cudaSuccess;
            for (int l = 0; l < kLayers && status == cudaSuccess; ++l)
            {
                status = live.record(layers[l], Q.device + l * kRows * vector, bank, stream);
                if (status == cudaSuccess) status = fold(layers[l], work.device, bank, got.device + l * kRows * vector, kRows * kQueries, stream);
            }
            return status;
        });
        for (const auto &positions : kHistories)
        {
            const auto step = workOf(positions);
            work.write({step});
            ASSERT_TRUE(graph->launch());
            check(cudaStreamSynchronize(stream));
            for (int l = 0; l < kLayers; ++l)
            {
                check(summarize(layers[l], work.device, Q.device + l * kRows * vector, bank, step.parts * layers[l].heads.groups(), stream));
                check(fold(layers[l], work.device, bank, want.device + l * kRows * vector, kRows * kQueries, stream));
            }
            check(cudaStreamSynchronize(stream));
            const auto a = got.read(), b = want.read();
            EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
        }
        Layer other = layers[0];
        other.heads = {kQueries, 1, kWidth, kQueries};
        LiveSummaries wrong(1, layers[0].heads.groups(), work.device);
        EXPECT_EQ(wrong.record(other, Q.device, bank, stream), cudaErrorInvalidValue) << "all layers of a body share one number of head groups";
    });
}

/** A body of 40 layers needs two control kernels. Each layer must still give the bytes of direct launches. */
TEST_F(Test__CUDALiveSummaries, ARecordedBodyGivesTheBytesOfDirectLaunches)
{
    onDevice([&] {
        constexpr int kQueries = 4, kKeys = 2, kWidth = 64, kLayers = 40, kContext = 512, kPage = 64, kRequests = 3, kPieceRows = 37;
        const std::uint32_t token = kKeys * kWidth * 2, section = 2 * token * kPage, frame = kLayers * section;
        std::mt19937 random(9);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        const auto values = [&](std::size_t n) { std::vector<float> v(n); for (auto &x : v) x = normal(random); return v; };
        Memory<PageEntry> table(kRequests * kContext / kPage);
        std::vector<PageEntry> entries;
        for (std::uint32_t i = 0; i < table.count; ++i) entries.push_back(PageEntry::make(PagePlace::Resident, static_cast<std::uint32_t>(table.count) - 1 - i));
        table.write(entries);
        // The same body over two pools: one through the captured graph, one through direct launches.
        Memory<std::uint8_t> pool(table.count * frame), reference(pool.count);
        const auto bytes = [&] { std::vector<std::uint8_t> v(pool.count); for (std::size_t i = 0; i + 1 < v.size(); i += 2) { v[i] = random(); v[i + 1] = 0x3au + (random() & 1u) * 0x80u; } return v; }();
        pool.write(bytes); reference.write(bytes);
        const auto layersOf = [&](std::uint8_t *frames) {
            std::vector<Layer> layers;
            for (std::uint32_t l = 0; l < kLayers; ++l)
                layers.push_back({Codec::FP16, {frames, table.device, frame, l * section, 0, 2 * token, token, token / kKeys, token / kKeys, kContext / kPage, kPage}, {},
                    {kQueries, kKeys, kWidth, kQueries / kKeys}, 1.0f / std::sqrt(float(kWidth))});
            return layers;
        };
        const std::size_t query = kQueries * kWidth, key = kKeys * kWidth, most = kRequests * mostParts(kContext);
        Memory<float> Q(kLayers * kPieceRows * query), K(kLayers * kPieceRows * key), V(K.count), got(Q.count), want(Q.count);
        Memory<float> sum(most * query), highest(most * kQueries), total(most * kQueries);
        Q.write(values(Q.count)); K.write(values(K.count)); V.write(values(V.count));
        const SummaryBank bank{sum.device, highest.device, total.device};
        Memory<DecodeWork> decode(1);
        Memory<PrefillWork> piece(1);
        Memory<std::uint32_t> seats(kRequests);
        const auto bodyOf = [&](int rows, bool several) {
            return createCUDAPagedBodyRecorder({.layers = layersOf(pool.device), .decode = several ? decode.device : nullptr,
                .piece = several ? nullptr : piece.device, .summaries = several ? bank : SummaryBank{}, .seats = seats.device, .rows = rows});
        };
        const auto captured = [&](IPagedBodyRecorder &body, int rows) {
            return capture([&] {
                for (int l = 0; l < kLayers; ++l)
                {
                    EXPECT_EQ(body.append(l, K.device + l * rows * key, V.device + l * rows * key, stream), "");
                    EXPECT_EQ(body.attend(l, Q.device + l * rows * query, got.device + l * rows * query, stream), "");
                }
                return body.complete() ? cudaSuccess : cudaErrorInvalidValue;
            });
        };
        const auto same = [&](int rows) {
            check(cudaStreamSynchronize(stream));
            const auto a = got.read(), b = want.read();
            EXPECT_EQ(std::memcmp(a.data(), b.data(), kLayers * rows * query * sizeof(float)), 0) << "attention of " << rows << " rows";
            EXPECT_EQ(pool.read(), reference.read()) << "pages after " << rows << " rows";
        };
        const auto layers = layersOf(reference.device);
        const auto several = bodyOf(kRequests, true), prompt = bodyOf(kPieceRows, false);
        const auto decode_graph = captured(*several, kRequests), piece_graph = captured(*prompt, kPieceRows);
        EXPECT_EQ(decode_graph->computeNodeCount(), 3u * kLayers + 2u) << "append, summaries and fold of each layer, one control kernel for each 32";
        EXPECT_EQ(piece_graph->computeNodeCount(), 2u * kLayers) << "every size of a piece is known at capture";
        for (const auto &positions : std::vector<std::vector<std::uint32_t>>{{0, 1, 2}, {63, 64, 65}, {511, 0, 300}, {31, 32, 33}})
        {
            DecodeWork step{.rows = kRequests};
            // Requests take their rows in another order than their seats.
            for (std::uint32_t i = 0; i < kRequests; ++i) step.row[i] = {(i + 2) % kRequests, positions[i]};
            planDecodeWork(step);
            decode.write({step});
            ASSERT_TRUE(decode_graph->launch());
            for (int l = 0; l < kLayers; ++l)
            {
                check(append(layers[l], decode.device, K.device + l * kRequests * key, V.device + l * kRequests * key, kRequests * kKeys, stream));
                check(summarize(layers[l], decode.device, Q.device + l * kRequests * query, bank, step.parts * layers[l].heads.groups(), stream));
                check(fold(layers[l], decode.device, bank, want.device + l * kRequests * query, kRequests * kQueries, stream));
            }
            same(kRequests);
        }
        for (const Row first : {Row{0, 0}, Row{2, 40}, Row{1, 475}})
        {
            piece.write({{first, kPieceRows}});
            ASSERT_TRUE(piece_graph->launch());
            for (int l = 0; l < kLayers; ++l)
            {
                check(append(layers[l], piece.device, K.device + l * kPieceRows * key, V.device + l * kPieceRows * key, kPieceRows * kKeys, stream));
                check(attend(layers[l], piece.device, Q.device + l * kPieceRows * query, want.device + l * kPieceRows * query, prefillTiles(kPieceRows) * kQueries, stream));
            }
            same(kPieceRows);
        }
    });
}

TEST_F(Test__CUDALiveSummaries, ARecorderRefusesLayersOutOfOrderAndADefaultStream)
{
    onDevice([&] {
        Memory<std::uint8_t> pool(4 * 65536);
        Memory<PageEntry> table(4);
        Memory<PrefillWork> piece(1);
        Memory<std::uint32_t> seats(1);
        Memory<float> x(4096);
        Layer layer{Codec::FP16, {pool.device, table.device, 65536, 0, 0, 512, 256, 128, 128, 4, 64}, {}, {4, 2, 64, 2}, 0.125f};
        const auto body = createCUDAPagedBodyRecorder({.layers = {layer, layer}, .piece = piece.device, .seats = seats.device, .rows = 1});
        EXPECT_NE(body->append(0, x.device, x.device, nullptr), "");
        EXPECT_NE(body->append(1, x.device, x.device, stream), "");
        EXPECT_NE(body->attend(0, x.device, x.device, stream), "") << "attention would read pages without the new rows";
        EXPECT_NE(body->append(-1, x.device, x.device, stream), "");
        EXPECT_FALSE(body->complete());
        layer.section.page_rows = 24;
        EXPECT_THROW((void)createCUDAPagedBodyRecorder({.layers = {layer}, .piece = piece.device, .seats = seats.device, .rows = 1}), std::invalid_argument);
    });
}
} // namespace
