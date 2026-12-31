/**
 * @file Test__PooledSparseServing.cpp
 * @brief Sparse attention of a serving step reads and writes pages as it does banks.
 *
 * Reference: the same kernels over contiguous banks that one request owns. Both
 * get the same projections in the same steps, so outputs, selections and the
 * raw keys of the incomplete pool must be equal byte for byte.
 */
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/compute_stages/stages/qwen4exp/PooledSparseAttentionStage.h"
#include "execution/compute_stages/stages/qwen4exp/ServingRowHistoryStage.h"
#include "execution/serving/JoinedServingSeatState.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/cpu/attention/CPUPagedKVAppend.h"
#include "planning/PagedKVInstance.h"
#include "tensors/Tensors.h"
#include "utils/PagedKVTestPools.h"

#include <gtest/gtest.h>

#include <bit>
#include <cstring>
#include <random>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::qwen4exp;

namespace
{
constexpr int kPage = 16, kChunk = 40, kContext = 2176, kHeads = QwenSparseKVHeads, kDim = QwenSparseHeadDim;
constexpr int kKVWidth = kHeads * kDim, kQueryWidth = QwenSparseQueryHeads * kDim, kIndex = QwenSparseIndexDim;
constexpr int kIndexQuery = QwenSparseIndexHeads * kIndex, kBlocks = kContext / QwenSparsePool;

/** @brief Projections of some consecutive tokens of one request. */
struct Rows
{
    int count;
    std::vector<float> keys, values, index_keys, query, index_query;
    Rows(int rows, std::mt19937 &random) : count(rows)
    {
        std::normal_distribution<float> normal;
        const auto fill = [&](std::vector<float> &out, int width) {
            out.resize(static_cast<std::size_t>(rows) * width);
            for (auto &value : out) value = normal(random);
        };
        fill(keys, kKVWidth);
        fill(values, kKVWidth);
        fill(index_keys, kIndex);
        fill(query, kQueryWidth);
        fill(index_query, kIndexQuery);
    }
};

/** @brief What a request keeps in banks of its own. */
struct Banks
{
    KVStorageFormat format;
    KVPageLayout layout = KVNativeStorageLayout::forCPUPages(format, kHeads, kDim).page();
    std::vector<std::byte> kv = std::vector<std::byte>(layout.basis_bytes + kContext * layout.rowBytes());
    std::vector<float> pools = std::vector<float>(static_cast<std::size_t>(kBlocks) * kIndex);
    std::vector<float> partial = std::vector<float>(static_cast<std::size_t>(QwenSparsePool) * kIndex);
    int position = 0;

    explicit Banks(KVStorageFormat codec) : format(codec) {}

    void appendKV(const Rows &rows)
    {
        if (!position && layout.basis_bytes) std::memcpy(kv.data(), rows.keys.data(), layout.basis_bytes);
        const std::span<const float> basis(reinterpret_cast<const float *>(kv.data()), layout.basis_bytes / sizeof(float));
        appendCPUPagedKVRows({format, kHeads, kDim}, rows.keys, rows.values, basis, [&](int row) {
            return kv.data() + layout.basis_bytes + static_cast<std::size_t>(position + row) * layout.rowBytes(); });
    }

    QwenSparseKV describe() const
    {
        const auto bank = [&](std::size_t offset, std::size_t bytes, TensorType codec) {
            QwenSparseNativeBank result;
            result.data = kv.data() + layout.basis_bytes + offset;
            result.head_stride_bytes = bytes / kHeads;
            result.token_stride_bytes = layout.rowBytes();
            result.codec = codec;
            result.q16_block_size = 128;
            return result;
        };
        const bool anchored = format == KVStorageFormat::Q8_1;
        const auto codec = format == KVStorageFormat::FP32 ? TensorType::FP32
            : format == KVStorageFormat::FP16 ? TensorType::FP16
            : anchored ? TensorType::Q8_1 : TensorType::Q16_1;
        QwenSparseKV result{.keys = bank(0, layout.key_bytes, anchored ? TensorType::AQ8 : codec),
            .values = bank(layout.key_bytes, layout.value_bytes, codec)};
        if (anchored)
        {
            result.keys.anchor = reinterpret_cast<const float *>(kv.data());
            result.values.q81_hadamard_basis = kv_hadamard::resolveKVHadamardValueBasis(kDim);
        }
        return result;
    }
};

/** @brief Gains of the index queries and keys, and the policy both runs share. */
struct Model
{
    FP32Tensor query_norm{{kIndex}}, key_norm{{kIndex}};
    float theta = 1e7f;
    Model()
    {
        for (int i = 0; i < kIndex; ++i)
        {
            query_norm.mutable_data()[i] = 0.7f + 0.01f * static_cast<float>(i % 37);
            key_norm.mutable_data()[i] = 1.2f - 0.01f * static_cast<float>(i % 29);
        }
    }
};

struct Result
{
    std::vector<float> output;
    std::vector<std::int32_t> selected, count;
};

/** @brief One step of one request over its banks. */
Result overBanks(const Model &model, Banks &banks, const Rows &rows)
{
    banks.appendKV(rows);
    const auto n = static_cast<std::size_t>(rows.count);
    Result result{std::vector<float>(n * kQueryWidth), std::vector<std::int32_t>(n * QwenSparseSelected), std::vector<std::int32_t>(n)};
    std::vector<float> prepared(n * kIndexQuery), scores(n * kBlocks);
    const QwenSparseReplay replay{.prefix_tokens = banks.position, .live_rows = rows.count};
    cpuQwenSparseIndexer({.replay = &replay, .query = rows.index_query.data(), .raw_keys = rows.index_keys.data(),
        .partial_keys = banks.partial.data(), .pooled_keys = banks.pools.data(), .query_norm = model.query_norm.data(),
        .key_norm = model.key_norm.data(), .prepared_query = prepared.data(), .scores = scores.data(),
        .selected = result.selected.data(), .selected_count = result.count.data(), .row_capacity = rows.count,
        .token_capacity = kContext, .block_capacity = kBlocks, .position_capacity = 262144,
        .rotary_source = QwenSparseRotarySource::AnalyticTheta, .rope_theta = model.theta,
        .inverse_frequencies = makeQwenSparsePowerFrequencies(model.theta, 64)});
    cpuQwenSparseAttention({.replay = &replay, .query = rows.query.data(), .kv = banks.describe(),
        .selected = result.selected.data(), .selected_count = result.count.data(), .output = result.output.data(),
        .row_capacity = rows.count, .token_capacity = kContext});
    cpuQwenSparseCommitPartial({.replay = &replay, .prior_partial = banks.partial.data(), .raw_keys = rows.index_keys.data(),
        .acceptance = AcceptedRequestPrefixes::counted(DeviceRequestRowRanges::deviceCounted(1, rows.count, &replay.live_rows),
            &replay.live_rows),
        .partial_keys = banks.partial.data()});
    banks.position += rows.count;
    return result;
}

/** @brief Pages with K, V and index keys of one layer, for two requests. */
struct Pages
{
    const DeviceId cpu = DeviceId::cpu();
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    std::optional<PagedKVInstance> instance;

    explicit Pages(KVStorageFormat format)
    {
        auto page = test::kvPage(kPage, kHeads, kDim, format);
        page.sections.push_back({.row_bytes = kIndex * sizeof(float), .row_tokens = QwenSparsePool});
        constexpr std::size_t kSeats = 2, kPages = kContext / kPage;
        const PagedKVPoolBudget budget{.remaining_budget_bytes = 64u << 20, .page = page,
            .request_records = 4 * kSeats, .max_pages_per_request = kPages};
        const PagedKVInstancePolicy policy{kPage, 8 * kSeats, 4, 4 * kSeats,
            PagedKVForwardWorkspacePlan{kSeats, kChunk, kHeads, kDim}, format};
        auto plan = planPagedKVInstance({}, budget, policy, cpu);
        if (!plan) throw std::runtime_error("no plan");
        PhysicalMemoryPlanBuilder memory;
        memory.add({.world_rank = 0, .device = cpu, .total_bytes = plan->total_bytes, .admission_available_bytes = plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(memory.build()), 0);
        instance = PagedKVInstance::create(authority, *plan, cpu);
        if (!instance) throw std::runtime_error("no instance");
        for (std::size_t seat = 0; seat < kSeats; ++seat) instance->forwardSeat(seat).open(seat + 1);
    }
    PooledKVBlockForward &seat(int index) { return instance->forwardSeat(static_cast<std::size_t>(index)); }

    /** @brief Store K and V as the append stage does. */
    void appendKV(int index, const Rows &rows)
    {
        ASSERT_TRUE(seat(index).prepare(rows.count));
        const PhysicalPagePool::FrameSection kv{0};
        seat(index).writeLayer(kv, rows.keys, rows.values);
        ASSERT_TRUE(seat(index).consumeLayer(kv, [](const CPUNativePagedKVView &) { return true; }));
    }
};

/** @brief One step of one or two requests over their pages.
 * @param accepted Rows that stay when the step is the verifier of one request; zero for any other step. */
std::vector<Result> overPages(const Model &model, Pages &pages, std::vector<std::vector<float>> &partial,
    const std::vector<std::pair<int, const Rows *>> &step, int accepted = 0)
{
    const auto each = static_cast<std::size_t>(step.front().second->count), rows = each * step.size();
    FP32Tensor query{{rows, kQueryWidth}}, index_query{{rows, kIndexQuery}}, index_keys{{rows, kIndex}}, output{{rows, kQueryWidth}},
        prepared{{rows, kIndexQuery}}, scores{{rows, kBlocks}};
    INT32Tensor selected{{rows, QwenSparseSelected}}, count{{rows, 1}};
    std::vector<PooledSparseAttentionStage::Request> requests;
    for (std::size_t i = 0; i < step.size(); ++i)
    {
        const auto &[seat, own] = step[i];
        const auto put = [&](FP32Tensor &tensor, const std::vector<float> &from) {
            std::copy(from.begin(), from.end(), tensor.mutable_data() + i * from.size()); };
        put(query, own->query);
        put(index_query, own->index_query);
        put(index_keys, own->index_keys);
        pages.appendKV(seat, *own);
        requests.push_back({&pages.seat(seat), partial[static_cast<std::size_t>(seat)].data()});
    }
    PooledSparseAttentionStage stage({.device_id = DeviceId::cpu(), .requests = requests, .rows = static_cast<int>(rows),
        .section = 0, .token_capacity = kContext, .position_capacity = 262144, .query_heads = QwenSparseQueryHeads,
        .query = &query, .index_query = &index_query, .index_keys = &index_keys, .output = &output,
        .prepared_query = &prepared, .scores = &scores, .selected = &selected, .selected_count = &count,
        .query_norm = &model.query_norm, .key_norm = &model.key_norm, .rope_theta = model.theta, .keeps_partial = !accepted});
    EXPECT_TRUE(stage.execute(nullptr));
    if (accepted)
    {
        std::vector<float> kept(rows * kIndex);
        ServingRowHistoryStage keys({.device_id = DeviceId::cpu(), .seat = requests[0].seat, .source = index_keys.data(),
            .kept = kept.data(), .history = requests[0].partial_keys, .row_bytes = kIndex * sizeof(float),
            .rows = static_cast<int>(rows), .history_rows = QwenSparsePool, .groups = true});
        EXPECT_TRUE(keys.execute(nullptr));
        requests[0].seat->commit(accepted);
        EXPECT_TRUE(keys.planCPUVerifierStateRestoreRow(accepted - 1).ready());
        EXPECT_TRUE(keys.restoreVerifierStateCaptureRow(accepted - 1));
        EXPECT_FALSE(keys.restoreVerifierStateCaptureRow(accepted - 1)) << "a round settles once";
    }
    std::vector<Result> results;
    for (std::size_t i = 0; i < step.size(); ++i)
    {
        if (!accepted)
        {
            EXPECT_TRUE(requests[i].seat->ready());
            requests[i].seat->commit();
        }
        const auto take = [&]<class T>(const T *from, std::size_t width) {
            return std::vector<T>(from + i * each * width, from + (i + 1) * each * width); };
        results.push_back({take(output.data(), kQueryWidth),
            take(static_cast<const std::int32_t *>(selected.raw_data()), QwenSparseSelected),
            take(static_cast<const std::int32_t *>(count.raw_data()), 1)});
    }
    return results;
}

void expectSame(const Result &got, const Result &want, const std::string &where)
{
    ASSERT_EQ(got.count, want.count) << where;
    for (std::size_t row = 0; row < want.count.size(); ++row)
        for (int i = 0; i < want.count[row]; ++i)
            ASSERT_EQ(got.selected[row * QwenSparseSelected + i], want.selected[row * QwenSparseSelected + i])
                << where << ", row " << row << ", selection " << i;
    ASSERT_EQ(std::memcmp(got.output.data(), want.output.data(), want.output.size() * sizeof(float)), 0) << where;
}
} // namespace

class PooledSparseServing : public ::testing::TestWithParam<KVStorageFormat> {};

/** @test Prompt chunks, single rows and grouped rows, below and above the number of pools that need no ranking. */
TEST_P(PooledSparseServing, PagesGiveTheBytesOfBanks)
{
    std::mt19937 random{11};
    const Model model;
    Pages pages(GetParam());
    std::vector<Banks> banks{Banks(GetParam()), Banks(GetParam())};
    std::vector<std::vector<float>> partial(2, banks.front().partial);
    const auto step = [&](const std::vector<int> &seats, int rows, const std::string &where) {
        std::vector<Rows> projected;
        for (std::size_t i = 0; i < seats.size(); ++i) projected.emplace_back(rows, random);
        std::vector<std::pair<int, const Rows *>> request;
        for (std::size_t i = 0; i < seats.size(); ++i) request.emplace_back(seats[i], &projected[i]);
        const auto got = overPages(model, pages, partial, request);
        for (std::size_t i = 0; i < seats.size(); ++i)
        {
            const auto seat = static_cast<std::size_t>(seats[i]);
            const auto name = where + ", request " + std::to_string(seat);
            expectSame(got[i], overBanks(model, banks[seat], projected[i]), name);
            EXPECT_EQ(partial[seat], banks[seat].partial) << name;
            EXPECT_EQ(pages.seat(seats[i]).position(), banks[seat].position) << name;
        }
    };
    for (const int rows : {1, 40, 23, 2}) step({0}, rows, "chunk of " + std::to_string(rows));

    // The other request has a long history. Its attention is not computed here, only stored.
    std::normal_distribution<float> normal;
    while (banks[1].position < 2080)
    {
        const Rows rows(kChunk, random);
        banks[1].appendKV(rows);
        pages.appendKV(1, rows);
        auto &seat = pages.seat(1);
        const PhysicalPagePool::FrameSection index{1};
        const auto pools = seat.openRows(index);
        for (int pool = pools.firstFresh(); pool < pools.rows(); ++pool)
        {
            auto *kept = banks[1].pools.data() + static_cast<std::size_t>(pool) * kIndex;
            for (int i = 0; i < kIndex; ++i) kept[i] = normal(random);
            std::memcpy(pools.fresh(pool), kept, pools.rowBytes());
        }
        seat.completeRows(index);
        seat.commit();
        banks[1].position += rows.count;
    }
    step({1}, 3, "chunk that ranks");
    for (int row = 0; row < 5; ++row) step({0, 1}, 1, "grouped row " + std::to_string(row));

    // A verifier computes every row as a step of its own would, and the rejected rows leave nothing behind.
    for (const int accepted : {1, 4, 2, 3, 4, 1})
        for (const int seat : {0, 1})
        {
            const auto name = "verifier that accepts " + std::to_string(accepted) + ", request " + std::to_string(seat);
            const Rows rows(4, random);
            const auto got = overPages(model, pages, partial, {{seat, &rows}}, accepted).front();
            auto &own = banks[static_cast<std::size_t>(seat)];
            for (int row = 0; row < accepted; ++row)
            {
                Rows one = rows;
                one.count = 1;
                const auto cut = [&](std::vector<float> &values) {
                    const auto width = values.size() / 4;
                    values = {values.begin() + row * width, values.begin() + (row + 1) * width};
                };
                for (auto *values : {&one.keys, &one.values, &one.index_keys, &one.query, &one.index_query}) cut(*values);
                const auto want = overBanks(model, own, one);
                expectSame({{got.output.begin() + row * kQueryWidth, got.output.begin() + (row + 1) * kQueryWidth},
                               {got.selected.begin() + row * QwenSparseSelected, got.selected.begin() + (row + 1) * QwenSparseSelected},
                               {got.count[static_cast<std::size_t>(row)]}}, want, name + ", row " + std::to_string(row));
            }
            EXPECT_EQ(pages.seat(seat).position(), own.position) << name;
            const auto waiting = static_cast<std::ptrdiff_t>(own.position % QwenSparsePool) * kIndex;
            EXPECT_TRUE(std::equal(own.partial.begin(), own.partial.begin() + waiting, partial[static_cast<std::size_t>(seat)].begin())) << name;
        }
    step({0, 1}, 1, "grouped row after the verifiers");
}

/** @test The last rows of a request move on by the accepted rows only. */
TEST(ServingRowHistoryStage, KeepsTheLastAcceptedRows)
{
    Pages pages(KVStorageFormat::FP32);
    std::vector<std::int32_t> all{-2, -1}, history = all;
    std::mt19937 random{5};
    for (int round = 0; round < 40; ++round)
    {
        const int rows = 1 + static_cast<int>(random() % 5), accepted = 1 + static_cast<int>(random() % static_cast<unsigned>(rows));
        std::vector<std::int32_t> source, kept(static_cast<std::size_t>(rows));
        for (int row = 0; row < rows; ++row) source.push_back(100 * round + row);
        ServingRowHistoryStage stage({.device_id = DeviceId::cpu(), .seat = &pages.seat(0), .source = source.data(),
            .kept = kept.data(), .history = history.data(), .row_bytes = sizeof(std::int32_t), .rows = rows, .history_rows = 2});
        EXPECT_EQ(stage.planCPUVerifierStateRestoreRow(0).status, CPUVerifierStateRestorePlanStatus::Invalid) << "nothing is kept yet";
        ASSERT_TRUE(stage.execute(nullptr));
        std::fill(source.begin(), source.end(), -9); // Later layers reuse the tensor of the rows.
        EXPECT_EQ(stage.planCPUVerifierStateRestoreRow(rows).status, CPUVerifierStateRestorePlanStatus::Invalid);
        ASSERT_TRUE(stage.restoreVerifierStateCaptureRow(accepted - 1));
        for (int row = 0; row < accepted; ++row) all.push_back(100 * round + row);
        EXPECT_EQ(history, std::vector<std::int32_t>(all.end() - 2, all.end())) << round;
    }
}

/** @test Each request of a verifier takes its own accepted row. */
TEST(ServingRowHistoryStage, TakesTheRowsOfItsRequest)
{
    Pages pages(KVStorageFormat::FP32);
    const std::vector<std::int32_t> source{10, 11, 12, 20, 21, 22};
    std::vector<std::int32_t> history{-2, -1}, kept(3);
    ServingRowHistoryStage second({.device_id = DeviceId::cpu(), .seat = &pages.seat(1), .source = source.data() + 3,
        .kept = kept.data(), .history = history.data(), .row_bytes = sizeof(std::int32_t), .rows = 3, .request = 1, .history_rows = 2});
    ASSERT_TRUE(second.execute(nullptr));
    std::vector<CPUVerifierStateRestorePlan> plans;
    const int own[]{0, 4}, foreign[]{4, 1};
    EXPECT_FALSE(second.planCPUVerifierStateRestoreRows(own, 1, plans)) << "the request is not in the verifier";
    EXPECT_FALSE(second.planCPUVerifierStateRestoreRows(foreign, 2, plans)) << "row 1 belongs to the first request";
    plans.clear();
    ASSERT_TRUE(second.planCPUVerifierStateRestoreRows(own, 2, plans));
    ASSERT_EQ(plans.size(), 1u);
    EXPECT_TRUE(plans.front().ready());
    ASSERT_TRUE(second.restoreVerifierStateCaptureRows(own, 2, nullptr));
    EXPECT_EQ(history, (std::vector<std::int32_t>{20, 21}));
}

INSTANTIATE_TEST_SUITE_P(EveryCodec, PooledSparseServing,
    ::testing::Values(KVStorageFormat::FP32, KVStorageFormat::FP16, KVStorageFormat::Q16_1, KVStorageFormat::Q8_1),
    [](const auto &info) { return std::string(KVStorageFormatName(info.param)); });

/** @test A seat whose state lies in a bank and in arena tensors is saved, restored and cleared as one. */
TEST(JoinedServingSeatState, TreatsEveryPieceOfASeatAsOneState)
{
    struct Bank final : IServingSeatState
    {
        std::vector<float> values = std::vector<float>(6);
        int seats() const noexcept override { return 3; }
        std::size_t seatFloats() const noexcept override { return 2; }
        bool copySeat(int seat, std::span<float> image) const noexcept override
        {
            std::copy_n(values.begin() + 2 * seat, 2, image.begin());
            return true;
        }
        bool loadSeat(int seat, std::span<const float> image) noexcept override
        {
            std::copy_n(image.begin(), 2, values.begin() + 2 * seat);
            return true;
        }
        bool resetSeat(int seat) noexcept override
        {
            if (seat < 0 || seat >= 3) return false;
            std::fill_n(values.begin() + 2 * seat, 2, 0.0f);
            return true;
        }
        void resetAll() noexcept override {}
        std::vector<std::uint64_t> layoutIdentity() const override { return {9}; }
    } bank;
    std::vector<float> tokens(12, 5.0f), history(9, 6.0f);
    const auto empty = std::bit_cast<float>(std::int32_t{248044});
    JoinedServingSeatState state(bank, {{tokens.data(), 2, 4, empty}, {history.data(), 3, 3}});
    ASSERT_EQ(state.seatFloats(), 7u);
    EXPECT_EQ(state.layoutIdentity(), (std::vector<std::uint64_t>{9, 2, 3}));
    EXPECT_EQ(tokens, (std::vector<float>{empty, empty, 5, 5, empty, empty, 5, 5, empty, empty, 5, 5})) << "gaps are not state";

    std::iota(bank.values.begin(), bank.values.end(), 1.0f);
    std::iota(tokens.begin(), tokens.end(), 20.0f);
    std::iota(history.begin(), history.end(), 40.0f);
    std::vector<float> image(7);
    ASSERT_TRUE(state.copySeat(1, image));
    EXPECT_EQ(image, (std::vector<float>{3, 4, 24, 25, 43, 44, 45}));
    ASSERT_TRUE(state.loadSeat(2, image));
    std::vector<float> back(7);
    ASSERT_TRUE(state.copySeat(2, back));
    EXPECT_EQ(back, image);
    ASSERT_TRUE(state.resetSeat(1));
    ASSERT_TRUE(state.copySeat(1, back));
    EXPECT_EQ(back, (std::vector<float>{0, 0, empty, empty, 0, 0, 0}));
    EXPECT_FALSE(state.copySeat(3, back));
    EXPECT_FALSE(state.loadSeat(0, std::span(image).first(6)));
    EXPECT_THROW(JoinedServingSeatState(bank, {{tokens.data(), 4, 2}}), std::invalid_argument);
}
