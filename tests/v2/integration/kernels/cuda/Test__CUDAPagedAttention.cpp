/**
 * @file Test__CUDAPagedAttention.cpp
 * @brief Append and attention over pages in any order, for every KV codec that CUDA has.
 *
 * A result must equal a host reference that reads the same page bytes. Decode and prefill must give the same
 * bytes for a row, and so must a row alone and in company, whatever frames its pages are in.
 */
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/cpu/turboquant/TurboQuantCodebook.h"
#include "kernels/cuda/kvcache/CUDATurboQuantKernels.h"
#include "kernels/cuda/paged/CUDAPagedAttention.h"
#include "kernels/kvcache/KVStorageLayout.h"
#include "tensors/BlockStructures.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::cuda::paged;
using namespace llaminar2::paged_attention;
using serving_pages::PageEntry;
using serving_pages::PagePlace;

namespace
{
void check(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }

/** @brief Device memory with a host mirror. */
template <class T> struct Memory
{
    std::vector<T> host;
    T *device = nullptr;
    explicit Memory(std::size_t n) : host(n) { check(cudaMalloc(&device, n * sizeof(T))); check(cudaMemset(device, 0, n * sizeof(T))); }
    ~Memory() { cudaFree(device); }
    Memory(const Memory &) = delete;
    Memory &operator=(const Memory &) = delete;
    void up() { check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> &down() { check(cudaMemcpy(host.data(), device, host.size() * sizeof(T), cudaMemcpyDeviceToHost)); return host; }
};

constexpr const char *kNames[]{"FP32", "FP16", "BF16", "Q8_1", "AnchoredQ8_1", "AnchoredTQ4", "AnchoredTQ8"};
struct Case { Codec codec; int width, keys, per_key; };
std::string nameOf(const testing::TestParamInfo<Case> &i)
{
    return std::string(kNames[static_cast<int>(i.param.codec)]) + "_w" + std::to_string(i.param.width) + "_k" +
           std::to_string(i.param.keys) + "x" + std::to_string(i.param.per_key);
}

class Test__CUDAPagedAttention : public testing::TestWithParam<Case>
{
protected:
    static constexpr int kPageRows = 64, kPairs = 16;
    const int kRequests, kContext, kPages;
    explicit Test__CUDAPagedAttention(int requests = 4, int context = 1152)
        : kRequests(requests), kContext(context), kPages(context / kPageRows) {}
    Case c = GetParam();
    int dims = c.width * c.keys, queries = c.keys * c.per_key;
    cudaStream_t stream{};
    Layer layer{};
    std::unique_ptr<Memory<std::uint8_t>> pool;
    std::unique_ptr<Memory<PageEntry>> table;
    std::unique_ptr<Memory<float>> low, high, rotation, codes, K, V, Q;
    std::mt19937 random{7};

    std::vector<float> normal(std::size_t n, float sigma)
    {
        std::normal_distribution<float> d(0.0f, sigma);
        std::vector<float> v(n);
        for (auto &x : v) x = d(random);
        return v;
    }

    void SetUp() override
    {
        int devices = 0;
        ASSERT_EQ(cudaGetDeviceCount(&devices), cudaSuccess);
        ASSERT_GT(devices, 0);
        check(cudaStreamCreate(&stream));
        static constexpr KVStorageFormat formats[]{KVStorageFormat::FP32, KVStorageFormat::FP16, KVStorageFormat::BF16,
            KVStorageFormat::Q8_1, KVStorageFormat::Q8_1, KVStorageFormat::TQ4, KVStorageFormat::TQ8};
        const auto layout = KVNativeStorageLayout::resolve(isAnchored(c.codec) ? KVCacheFamily::AttentionOnly : KVCacheFamily::Hybrid,
            c.keys, c.width, formats[static_cast<int>(c.codec)], DeviceId::cuda(0)).page();
        // Two layers per frame; the test uses the second, so that a wrong offset is visible.
        const std::size_t section = (layout.section().bytes(kPageRows) + 255) / 256 * 256;
        const int frames = kRequests * kPages;
        layer.codec = c.codec;
        layer.heads = {queries, c.keys, c.width, c.per_key};
        layer.scale = 1.0f / std::sqrt(static_cast<float>(c.width));
        pool = std::make_unique<Memory<std::uint8_t>>(2 * section * frames);
        table = std::make_unique<Memory<PageEntry>>(frames);
        layer.section = {pool->device, table->device, 2 * section, section + layout.basis_bytes, static_cast<std::uint32_t>(layout.basis_bytes),
            static_cast<std::uint32_t>(layout.rowBytes()), static_cast<std::uint32_t>(layout.key_bytes),
            static_cast<std::uint32_t>(layout.key_bytes / c.keys), static_cast<std::uint32_t>(layout.value_bytes / c.keys), static_cast<std::uint32_t>(kPages), kPageRows};
        placePages(1);
        if (isAnchored(c.codec)) makeTables();
        ASSERT_TRUE(supported(layer));
        // Keys share a large common part, as a projection with bias gives. Queries prefer some keys.
        const std::size_t rows = kRequests * kContext;
        K = std::make_unique<Memory<float>>(rows * dims);
        V = std::make_unique<Memory<float>>(rows * dims);
        Q = std::make_unique<Memory<float>>(rows * queries * c.width);
        const auto common = normal(dims, 2.0f);
        K->host = normal(rows * dims, 1.0f);
        for (std::size_t i = 0; i < K->host.size(); ++i) K->host[i] += common[i % dims];
        V->host = normal(rows * dims, 1.0f);
        Q->host = normal(rows * queries * c.width, 1.5f);
        K->up(); V->up(); Q->up();
    }
    void TearDown() override { cudaStreamDestroy(stream); }

    void placePages(unsigned seed)
    {
        std::vector<std::uint32_t> order(kRequests * kPages);
        std::iota(order.begin(), order.end(), 0u);
        std::shuffle(order.begin(), order.end(), std::mt19937(seed));
        for (std::size_t i = 0; i < order.size(); ++i) table->host[i] = PageEntry::make(PagePlace::Resident, order[i]);
        table->up();
    }
    void makeTables()
    {
        low = std::make_unique<Memory<float>>(256 * kPairs * 2);
        high = std::make_unique<Memory<float>>((kContext / 256 + 1) * kPairs * 2);
        const auto fill = [&](Memory<float> &t, int step) {
            for (std::size_t i = 0; i < t.host.size() / 2; ++i)
            {
                const double angle = double(i / kPairs * step) * std::pow(10000.0, -double(i % kPairs) / kPairs);
                t.host[2 * i] = static_cast<float>(std::cos(angle));
                t.host[2 * i + 1] = static_cast<float>(std::sin(angle));
            }
            t.up();
        };
        fill(*low, 1);
        fill(*high, 256);
        layer.tables.rope_low = low->device;
        layer.tables.rope_high = high->device;
        layer.tables.rope_pairs = kPairs;
        if (!isTurbo(c.codec)) return;
        const int w = c.width;
        rotation = std::make_unique<Memory<float>>(std::size_t(c.keys) * w * w);
        for (int head = 0; head < c.keys; ++head)
        {
            const auto raw = normal(w * w, 1.0f);
            std::vector<double> m(raw.begin(), raw.end());
            for (int i = 0; i < w; ++i)
            {
                for (int pass = 0; pass < 2; ++pass)
                    for (int j = 0; j < i; ++j)
                    {
                        const double dot = std::inner_product(&m[i * w], &m[i * w] + w, &m[j * w], 0.0);
                        for (int d = 0; d < w; ++d) m[i * w + d] -= dot * m[j * w + d];
                    }
                const double n = std::sqrt(std::inner_product(&m[i * w], &m[i * w] + w, &m[i * w], 0.0));
                for (int d = 0; d < w; ++d) m[i * w + d] /= n;
            }
            std::copy(m.begin(), m.end(), rotation->host.begin() + std::size_t(head) * w * w);
        }
        rotation->up();
        const bool four = c.codec == Codec::AnchoredTQ4;
        codes = std::make_unique<Memory<float>>(511);
        if (four) { std::ranges::copy(TQ4_CENTROIDS, codes->host.begin()); std::ranges::copy(TQ4_THRESHOLDS, codes->host.begin() + 256); }
        else { std::ranges::copy(TQ8_CENTROIDS, codes->host.begin()); std::ranges::copy(TQ8_THRESHOLDS, codes->host.begin() + 256); }
        codes->up();
        layer.tables.rotation = rotation->device;
        layer.tables.centroids = codes->device;
        layer.tables.thresholds = codes->device + 256;
    }

    std::size_t rowIndex(Row r) const { return std::size_t(r.request) * kContext + r.position; }

    void appendChunk(std::uint32_t request, std::uint32_t first, int rows)
    {
        Memory<PrefillWork> work(1);
        work.host[0] = {{request, first}, rows};
        work.up();
        check(append(layer, work.device, K->device + rowIndex({request, first}) * dims, V->device + rowIndex({request, first}) * dims,
            rows * c.keys, stream));
        check(cudaStreamSynchronize(stream));
    }
    void fillPool() { for (int r = 0; r < kRequests; ++r) for (int p = 0; p < kContext; p += 384) appendChunk(r, p, 384); }

    std::vector<float> gather(const std::vector<Row> &rows, const Memory<float> &from, std::size_t floats) const
    {
        std::vector<float> out;
        for (const Row r : rows) out.insert(out.end(), from.host.begin() + rowIndex(r) * floats, from.host.begin() + (rowIndex(r) + 1) * floats);
        return out;
    }
    std::vector<float> decode(const std::vector<Row> &rows, int divide_grid = 1)
    {
        Memory<DecodeWork> work(1);
        auto &w = work.host[0];
        w.rows = static_cast<int>(rows.size());
        std::ranges::copy(rows, w.row);
        planDecodeWork(w);
        work.up();
        const std::size_t vector = std::size_t(queries) * c.width;
        Memory<float> q(rows.size() * vector), out(rows.size() * vector), sum(w.parts * vector), highest(w.parts * queries), total(w.parts * queries);
        q.host = gather(rows, *Q, vector);
        q.up();
        const SummaryBank bank{sum.device, highest.device, total.device};
        const auto blocks = [&](int units) { return std::max(1, units / divide_grid); };
        check(summarize(layer, work.device, q.device, bank, blocks(w.parts * layer.heads.groups()), stream));
        check(fold(layer, work.device, bank, out.device, blocks(w.rows * queries), stream));
        check(cudaStreamSynchronize(stream));
        return out.down();
    }
    std::vector<float> prefill(Row first, int rows, int divide_grid = 1)
    {
        Memory<PrefillWork> work(1);
        work.host[0] = {first, rows};
        work.up();
        const std::size_t vector = std::size_t(queries) * c.width;
        Memory<float> out(rows * vector);
        check(attend(layer, work.device, Q->device + rowIndex(first) * vector, out.device,
            std::max(1, prefillTiles(rows) * queries / divide_grid), stream));
        check(cudaStreamSynchronize(stream));
        return out.down();
    }

    /** @brief K and V of a row as its page bytes say, in the basis of the model. */
    void decodeRow(const std::vector<std::uint8_t> &bytes, Row at, int head, std::vector<double> &k, std::vector<double> &v) const
    {
        const auto &s = layer.section;
        const auto frame = [&](int page) { return bytes.data() + table->host[at.request * kPages + page].index() * s.frame_bytes + s.rows_offset; };
        const int w = c.width;
        const std::uint8_t *row = frame(at.position / kPageRows) + at.position % kPageRows * s.row_bytes;
        const std::uint8_t *kb = row + head * s.key_head_bytes, *vb = row + s.value_offset + head * s.value_head_bytes;
        std::vector<float> fk(w), fv(w);
        const auto half = [](const std::uint8_t *p, int d) { return kv_hadamard::decodeHalfExact(reinterpret_cast<const std::uint16_t *>(p)[d]); };
        const auto q81 = [&](const std::uint8_t *p, std::vector<float> &to) {
            const auto basis = w & (w - 1) ? kv_hadamard::KVHadamardBasis::None : kv_hadamard::KVHadamardBasis::FullHead;
            kv_hadamard::dequantizeHeadFromQ81Host(reinterpret_cast<const Q8_1Block *>(p), to.data(), w,
                c.codec == Codec::Q8_1 ? basis : kv_hadamard::KVHadamardBasis::None);
        };
        switch (c.codec)
        {
        case Codec::FP32: std::memcpy(fk.data(), kb, w * 4); std::memcpy(fv.data(), vb, w * 4); break;
        case Codec::FP16: for (int d = 0; d < w; ++d) { fk[d] = half(kb, d); fv[d] = half(vb, d); } break;
        case Codec::BF16:
            for (int d = 0; d < w; ++d)
            {
                fk[d] = std::bit_cast<float>(std::uint32_t(reinterpret_cast<const std::uint16_t *>(kb)[d]) << 16);
                fv[d] = std::bit_cast<float>(std::uint32_t(reinterpret_cast<const std::uint16_t *>(vb)[d]) << 16);
            }
            break;
        case Codec::Q8_1: q81(kb, fk); q81(vb, fv); break;
        case Codec::AnchoredQ8_1: q81(vb, fv); break;
        case Codec::AnchoredTQ4:
        case Codec::AnchoredTQ8:
        {
            const float radius = reinterpret_cast<const float *>(vb)[1];
            const std::uint8_t *code = vb + 8;
            for (int d = 0; d < w; ++d)
            {
                double sum = 0;
                for (int j = 0; j < w; ++j)
                {
                    int index = code[c.codec == Codec::AnchoredTQ8 ? j : 0];
                    if (c.codec == Codec::AnchoredTQ4)
                    {
                        const std::uint8_t *three = code + j / 8 * 3;
                        index = (((three[0] | three[1] << 8 | three[2] << 16) >> (j % 8 * 3)) & 7) | ((code[w * 3 / 8 + j / 8] >> (j % 8)) & 1) << 3;
                    }
                    sum += double(rotation->host[(std::size_t(head) * w + j) * w + d]) * codes->host[index];
                }
                fv[d] = static_cast<float>(sum * radius / std::sqrt(double(w)));
            }
        }
        }
        if (isAnchored(c.codec))
        {
            // Every page carries the basis of its request. Read it from this row's own page.
            const auto *basis = reinterpret_cast<const float *>(frame(at.position / kPageRows) - s.basis_bytes) + head * w;
            for (int d = 0; d < w; ++d)
            {
                const double q = reinterpret_cast<const std::int8_t *>(kb + 4)[d];
                fk[d] = static_cast<float>(double(*reinterpret_cast<const float *>(kb)) * q * std::abs(q) + basis[d]);
            }
            for (int i = 0; i < kPairs; ++i)
            {
                const double angle = at.position * std::pow(10000.0, -double(i) / kPairs), x = fk[i], y = fk[i + kPairs];
                fk[i] = static_cast<float>(x * std::cos(angle) - y * std::sin(angle));
                fk[i + kPairs] = static_cast<float>(x * std::sin(angle) + y * std::cos(angle));
            }
        }
        k.assign(fk.begin(), fk.end());
        v.assign(fv.begin(), fv.end());
    }
    /** @brief Attention of one row in FP64 over the page bytes. */
    std::vector<float> reference(const std::vector<std::uint8_t> &bytes, Row row) const
    {
        const int w = c.width;
        std::vector<float> out(std::size_t(queries) * w);
        for (int head = 0; head < c.keys; ++head)
        {
            std::vector<std::vector<double>> k(row.position + 1), v(row.position + 1);
            for (std::uint32_t p = 0; p <= row.position; ++p) decodeRow(bytes, {row.request, p}, head, k[p], v[p]);
            for (int h = head * c.per_key; h < (head + 1) * c.per_key; ++h)
            {
                const float *q = Q->host.data() + (rowIndex(row) * queries + h) * w;
                std::vector<double> score(k.size());
                for (std::size_t p = 0; p < k.size(); ++p) score[p] = layer.scale * std::inner_product(k[p].begin(), k[p].end(), q, 0.0);
                const double top = std::ranges::max(score);
                double total = 0;
                std::vector<double> sum(w);
                for (std::size_t p = 0; p < k.size(); ++p)
                {
                    const double weight = std::exp(score[p] - top);
                    total += weight;
                    for (int d = 0; d < w; ++d) sum[d] += weight * v[p][d];
                }
                for (int d = 0; d < w; ++d) out[std::size_t(h) * w + d] = static_cast<float>(sum[d] / total);
            }
        }
        return out;
    }
    static double difference(const float *a, const float *b, std::size_t n)
    {
        double worst = 0;
        for (std::size_t i = 0; i < n; ++i) worst = std::max(worst, std::isfinite(a[i]) ? std::abs(double(a[i]) - b[i]) : 1e30);
        return worst;
    }
};

TEST_P(Test__CUDAPagedAttention, DecodeMatchesTheReferenceOverTheSameBytes)
{
    fillPool();
    const auto bytes = pool->down();
    const std::vector<Row> rows{{0, 0}, {1, 14}, {2, 15}, {3, 16}, {0, 63}, {1, 64}, {2, 255}, {3, 256}, {0, 300}, {1, 1151}};
    const auto got = decode(rows);
    const std::size_t vector = std::size_t(queries) * c.width;
    // Decoded elements are rounded to 16 bits, as the old kernels do. FP32 keeps two halves of an element.
    const double bound = c.codec == Codec::FP32 ? 2e-4 : 2e-2;
    for (std::size_t i = 0; i < rows.size(); ++i)
        EXPECT_LE(difference(&got[i * vector], reference(bytes, rows[i]).data(), vector), bound) << "row " << i;
}

TEST_P(Test__CUDAPagedAttention, PrefillGivesTheBytesOfDecode)
{
    fillPool();
    const std::size_t vector = std::size_t(queries) * c.width;
    struct Chunk { Row first; int rows; };
    for (const Chunk chunk : {Chunk{{0, 0}, 1}, Chunk{{1, 0}, 40}, Chunk{{2, 250}, 17}, Chunk{{3, 1100}, 52}})
    {
        const auto together = prefill(chunk.first, chunk.rows);
        std::vector<Row> rows;
        for (int i = 0; i < chunk.rows; ++i) rows.push_back({chunk.first.request, chunk.first.position + i});
        const auto serial = decode(rows);
        ASSERT_EQ(std::memcmp(together.data(), serial.data(), chunk.rows * vector * sizeof(float)), 0) << "chunk at " << chunk.first.position;
        const auto few_blocks = prefill(chunk.first, chunk.rows, 3);
        ASSERT_EQ(std::memcmp(together.data(), few_blocks.data(), chunk.rows * vector * sizeof(float)), 0);
    }
}

TEST_P(Test__CUDAPagedAttention, CompanyFramesAndGridDoNotChangeARow)
{
    fillPool();
    const std::vector<Row> rows{{3, 700}, {0, 5}, {1, 511}, {2, 512}, {0, 6}};
    const std::size_t vector = std::size_t(queries) * c.width;
    const auto together = decode(rows);
    const auto few_blocks = decode(rows, 4);
    ASSERT_EQ(std::memcmp(together.data(), few_blocks.data(), together.size() * sizeof(float)), 0);
    placePages(99);
    fillPool();
    for (std::size_t i = 0; i < rows.size(); ++i)
        ASSERT_EQ(std::memcmp(&together[i * vector], decode({rows[i]}).data(), vector * sizeof(float)), 0) << "row " << i;
}

TEST_P(Test__CUDAPagedAttention, AppendGivesTheSameBytesInAnyChunks)
{
    fillPool();
    const auto whole = pool->down();
    check(cudaMemset(pool->device, 0, pool->host.size()));
    // Requests in turns, by prefill chunks and by single rows of several requests in one step.
    for (int r = 0; r < kRequests; ++r) appendChunk(r, 0, 1);
    for (int r = 0; r < kRequests; ++r) appendChunk(r, 1, 126);
    for (std::uint32_t p = 127; p < 130; ++p)
    {
        Memory<DecodeWork> work(1);
        work.host[0].rows = kRequests;
        std::vector<Row> rows;
        for (int r = 0; r < kRequests; ++r) rows.push_back(work.host[0].row[r] = {static_cast<std::uint32_t>(kRequests - 1 - r), p});
        planDecodeWork(work.host[0]);
        work.up();
        Memory<float> k(rows.size() * dims), v(rows.size() * dims);
        k.host = gather(rows, *K, dims);
        v.host = gather(rows, *V, dims);
        k.up(); v.up();
        check(append(layer, work.device, k.device, v.device, 3, stream)); // Fewer blocks than units.
        check(cudaStreamSynchronize(stream));
    }
    for (int r = 0; r < kRequests; ++r) appendChunk(r, 130, kContext - 130);
    EXPECT_EQ(std::memcmp(whole.data(), pool->down().data(), whole.size()), 0);
}

/**
 * @brief Histories at every length where the size of a part changes.
 *
 * Request 1 has the tokens of request 0. It shares the pages before the change and has its own after it, as after a prefix hit.
 */
class Test__CUDAPagedParts : public Test__CUDAPagedAttention
{
protected:
    static constexpr std::uint32_t kChanges[]{2048, 4096, 8192, 16384};
    Test__CUDAPagedParts() : Test__CUDAPagedAttention(2, 16640) {}
    void SetUp() override
    {
        Test__CUDAPagedAttention::SetUp();
        for (auto *m : {K.get(), V.get(), Q.get()})
        {
            std::copy_n(m->host.begin(), m->host.size() / 2, m->host.begin() + m->host.size() / 2);
            m->up();
        }
        for (int p = 0; p < kContext; p += 512) appendChunk(0, p, std::min(512, kContext - p));
    }
};
TEST_P(Test__CUDAPagedParts, EveryChangeOfThePartSizeGivesTheSameBytesOnAllPaths)
{
    const std::size_t vector = std::size_t(queries) * c.width;
    const auto own_table = table->host;
    for (const std::uint32_t change : kChanges)
    {
        SCOPED_TRACE("first row with larger parts: " + std::to_string(change));
        ASSERT_EQ(partKeys(change), 2 * partKeys(change - 1));
        // Request 1 shares whole pages up to the change and computes the rest itself.
        table->host = own_table;
        std::copy_n(own_table.begin(), change / kPageRows, table->host.begin() + kPages);
        table->up();
        appendChunk(1, change, 128);

        // One tile has rows with both sizes; another chunk starts exactly at the change.
        const auto across = prefill({0, change - 20}, 40), from = prefill({0, change}, 17);
        std::vector<float> alone;
        for (std::uint32_t row = change - 20; row < change + 20; ++row)
        {
            const auto one = decode({{0, row}});
            alone.insert(alone.end(), one.begin(), one.end());
        }
        EXPECT_EQ(std::memcmp(across.data(), alone.data(), alone.size() * sizeof(float)), 0) << "inside a tile";
        EXPECT_EQ(std::memcmp(from.data(), &alone[20 * vector], 17 * vector * sizeof(float)), 0) << "at a chunk boundary";
        const auto shared = prefill({1, change}, 17);
        EXPECT_EQ(std::memcmp(shared.data(), from.data(), shared.size() * sizeof(float)), 0) << "after a reused prefix";
        const auto group = decode({{1, change + 1}, {0, change - 1}, {0, 3}, {1, change}, {0, change}});
        const auto same = [&](int row_in_group, std::uint32_t row) {
            return std::memcmp(&group[row_in_group * vector], &alone[(row - (change - 20)) * vector], vector * sizeof(float)) == 0;
        };
        EXPECT_TRUE(same(0, change + 1) && same(1, change - 1) && same(3, change) && same(4, change)) << "in a group";
    }
}
TEST_P(Test__CUDAPagedParts, LongHistoriesMatchTheReference)
{
    const auto bytes = pool->down();
    for (const std::uint32_t row : {2048u, 16383u, 16384u})
        EXPECT_LE(difference(decode({{0, row}}).data(), reference(bytes, {0, row}).data(), std::size_t(queries) * c.width),
            c.codec == Codec::FP32 ? 2e-4 : 2e-2) << "row " << row;
}

/** @brief The page bytes of a row are those of the ring cache that these pages replace. */
class Test__CUDAPagedAnchoredAppend : public Test__CUDAPagedAttention {};
TEST_P(Test__CUDAPagedAnchoredAppend, KeepsTheCodecOfTheRing)
{
    fillPool();
    const auto &bytes = pool->down();
    ASSERT_TRUE(cuda_tq_upload_codebooks(stream));
    const auto &s = layer.section;
    const int rows = 4;
    Memory<std::uint8_t> ring_k(rows * c.keys * s.key_head_bytes), ring_v(rows * c.keys * s.value_head_bytes);
    Memory<float> anchor(dims);
    Memory<int> zero(1);
    const auto mode = c.codec == Codec::AnchoredQ8_1 ? TurboQuantKVMode::AQ8_K_Q8_1_V
                    : c.codec == Codec::AnchoredTQ4 ? TurboQuantKVMode::AQ8_K_TQ4_V : TurboQuantKVMode::AQ8_K_TQ8_V;
    ASSERT_TRUE(cuda_tq_quantize_grouped_ring_dynamic(K->device, V->device, layer.tables.rotation, ring_k.device, ring_v.device, anchor.device,
        zero.device, zero.device, nullptr, rows, rows, c.keys, c.width, false, false, mode, stream));
    check(cudaStreamSynchronize(stream));
    ring_k.down(); ring_v.down();
    for (int row = 0; row < rows; ++row)
    {
        const auto *page = bytes.data() + table->host[0].index() * s.frame_bytes + s.rows_offset + row * s.row_bytes;
        EXPECT_EQ(std::memcmp(page, &ring_k.host[row * c.keys * s.key_head_bytes], c.keys * s.key_head_bytes), 0) << "K row " << row;
        const auto *value = page + s.value_offset, *old = &ring_v.host[row * c.keys * s.value_head_bytes];
        for (int head = 0; head < c.keys; ++head, value += s.value_head_bytes, old += s.value_head_bytes)
            if (isTurbo(c.codec))
            {
                // The norms are sums in another order. The codes are the same.
                for (int i = 0; i < 2; ++i)
                {
                    const float a = reinterpret_cast<const float *>(value)[i], b = reinterpret_cast<const float *>(old)[i];
                    EXPECT_LE(std::abs(a - b), 1e-6f * b);
                }
                EXPECT_EQ(std::memcmp(value + 8, old + 8, s.value_head_bytes - 8), 0) << "V row " << row;
            }
            else
                // The shared quantizer rounds against the scale it stores; the ring rounds against that scale before it is stored.
                for (int block = 0; block < c.width / 32; ++block)
                {
                    const auto &a = reinterpret_cast<const Q8_1Block *>(value)[block], &b = reinterpret_cast<const Q8_1Block *>(old)[block];
                    EXPECT_LE(std::abs(int(a.d) - int(b.d)), 1);
                    for (int i = 0; i < 32; ++i) EXPECT_LE(std::abs(a.qs[i] - b.qs[i]), 1);
                }
    }
}

std::vector<Case> cases()
{
    std::vector<Case> all;
    for (int codec = 0; codec < 7; ++codec)
    {
        const auto c = static_cast<Codec>(codec);
        all.push_back({c, 64, 2, 7});
        all.push_back({c, 128, 2, 3});
        all.push_back({c, 256, 1, 8});
        all.push_back({c, 128, 1, 20});
        if (!isAnchored(c)) all.push_back({c, 96, 3, 1});
    }
    return all;
}
std::vector<Case> anchoredCases()
{
    auto all = cases();
    std::erase_if(all, [](const Case &c) { return !isAnchored(c.codec); });
    return all;
}
INSTANTIATE_TEST_SUITE_P(Codecs, Test__CUDAPagedAttention, testing::ValuesIn(cases()), nameOf);
std::vector<Case> partCases()
{
    std::vector<Case> all;
    for (int codec = 0; codec < 7; ++codec) all.push_back({static_cast<Codec>(codec), 128, 1, codec % 2 ? 3 : 12});
    return all;
}
INSTANTIATE_TEST_SUITE_P(Codecs, Test__CUDAPagedParts, testing::ValuesIn(partCases()), nameOf);
INSTANTIATE_TEST_SUITE_P(Codecs, Test__CUDAPagedAnchoredAppend, testing::ValuesIn(anchoredCases()), nameOf);
} // namespace
