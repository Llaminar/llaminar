/**
 * @file Test__PooledVerifierRowsDecodeEquivalence.cpp
 * @brief Pooled multi-row attention of one request equals its serial one-row decodes byte for byte.
 *
 * MTP verification appends the fed token and its drafts as one multi-row
 * transaction on the request's pooled seat and attends all of them at once.
 * Every committed token must be the serial decoder's sample, so each verifier
 * row's attention output must equal the output the same row produces when it
 * is decoded alone, one row per step, at the same position.
 *
 * Contract proven through the production `PooledKVAppendStage` and
 * `AttentionComputeStage` over a real PMA-admitted packed instance, for
 * every codec, with the Qwen3.5 attention geometry (head_dim 256,
 * GQA 4): after a committed prefix that ends inside a page, a verifier step
 * of R rows (R = 1..9, crossing a page boundary for some R) produces, for
 * every row, the bytes of the serial one-row decode of that row.
 *
 * Device-free; no model.
 */
#include "execution/compute_stages/stages/AttentionComputeStage.h"
#include "execution/compute_stages/stages/PooledKVAppendStage.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "kernels/cpu/turboquant/TurboQuantContext.h"
#include "planning/PagedKVInstance.h"
#include "tensors/TensorFactory.h"
#include "utils/MPIContext.h"

#include "../../../../utils/PagedKVTestPools.h"
#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace llaminar2
{
namespace
{
constexpr int kDimension = 256;
constexpr int kKVHeads = 2;
constexpr int kQueryHeads = 8;
constexpr int kWidth = kDimension * kKVHeads;
constexpr int kQueryWidth = kDimension * kQueryHeads;
constexpr int kPage = 8;
constexpr int kChunk = 16;
constexpr int kContext = 64;
/// Committed prompt rows before the verifier step; ends inside the second page.
constexpr int kPrefix = 13;
constexpr int kMaxVerifierRows = 9;

/** @brief Deterministic small-magnitude bank (exactly representable steps). */
std::vector<float> bank(std::size_t count, std::uint32_t seed)
{
    std::vector<float> values(count);
    for (auto &value : values)
    {
        seed = 1664525u * seed + 1013904223u;
        value = static_cast<float>(static_cast<int>(seed >> 23) - 256) / 512.0f;
    }
    return values;
}

/** @brief One packed seat over a PMA-admitted instance, with the production stages. */
class PooledSeat
{
public:
    explicit PooledSeat(KVStorageFormat format)
    {
        constexpr std::size_t available = 16u << 20;
        const PhysicalMemoryResource resource{0, cpu_, available, available};
        const auto plan = test::planServingKV(PhysicalMemoryBOMBuilder(resource).build(), {},
            {kPage, kChunk}, 1, kContext, 1, kKVHeads, kDimension, format);
        if (!plan)
            throw std::runtime_error("packed plan refused");
        PhysicalMemoryPlanBuilder admitted;
        admitted.add(resource, PhysicalMemoryOwner::KVCache, plan->total_bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(admitted.build()), 0);
        instance_ = PagedKVInstance::create(authority, *plan, cpu_);
        if (!instance_)
            throw std::runtime_error("packed instance refused");
        static const TurboQuantContext shared(kDimension);
        if (format == KVStorageFormat::TQ4 || format == KVStorageFormat::TQ8) rotations_ = &shared;
        forward_ = &instance_->forwardSeat(0);
        forward_->open(11);
    }

    /**
     * @brief Append and attend @p rows rows starting at the seat's position as one transaction.
     * @return The live attention output rows.
     */
    std::vector<float> step(std::span<const float> q, std::span<const float> k, std::span<const float> v, int rows)
    {
        const int at = forward_->position();
        EXPECT_TRUE(forward_->prepare(rows));
        auto key = exact(k, kWidth), value = exact(v, kWidth), query = exact(q, kQueryWidth);
        auto out = factory_.createFP32({static_cast<std::size_t>(rows), kQueryWidth}, cpu_);
        PooledKVAppendStage::Params append;
        append.device_id = cpu_;
        append.K = key.get();
        append.V = value.get();
        append.forward = forward_;
        append.layer_idx = 0;
        append.live_rows = rows;
        append.turboquant_ctx = rotations_;
        EXPECT_TRUE(PooledKVAppendStage(append).execute(&context_));
        AttentionComputeStage::Params attention;
        attention.device_id = cpu_;
        attention.Q = query.get();
        attention.output = out.get();
        attention.batch_size = 1;
        attention.seq_len = rows;
        attention.kv_len = at + rows;
        attention.n_heads = kQueryHeads;
        attention.n_kv_heads = kKVHeads;
        attention.head_dim = kDimension;
        attention.causal = true;
        attention.window_size = -1;
        attention.mpi_ctx = &mpi_;
        attention.pooled_forwards = {forward_};
        attention.pooled_layer = 0;
        EXPECT_TRUE(AttentionComputeStage(attention).execute(&context_));
        forward_->commit();
        EXPECT_EQ(forward_->position(), at + rows);
        return {out->data(), out->data() + static_cast<std::size_t>(rows) * kQueryWidth};
    }

private:
    std::unique_ptr<FP32Tensor> exact(std::span<const float> data, int width)
    {
        auto result = factory_.createFP32({data.size() / width, static_cast<std::size_t>(width)}, cpu_);
        std::memcpy(result->mutable_data(), data.data(), data.size_bytes());
        return result;
    }

    const DeviceId cpu_ = DeviceId::cpu();
    MPIContext mpi_{0, 1, MPI_COMM_WORLD};
    CPUDeviceContext context_{cpu_};
    TensorFactory factory_{mpi_};
    std::optional<PagedKVInstance> instance_;
    PooledKVBlockForward *forward_ = nullptr;
    const TurboQuantContext *rotations_ = nullptr; ///< Of tq4 and tq values.
};

/** @brief Run the prefix, then the R verifier rows either as one step or as R one-row steps. */
std::vector<float> verifierRows(KVStorageFormat format, int rows, bool one_transaction)
{
    const int total = kPrefix + rows;
    const auto q = bank(static_cast<std::size_t>(total) * kQueryWidth, 0x1234567u);
    const auto k = bank(static_cast<std::size_t>(total) * kWidth, 0x89abcdefu);
    const auto v = bank(static_cast<std::size_t>(total) * kWidth, 0x0badf00du);
    PooledSeat seat(format);
    const auto slice = [&](const std::vector<float> &values, int width, int first, int count) {
        return std::span(values).subspan(static_cast<std::size_t>(first) * width,
                                         static_cast<std::size_t>(count) * width);
    };
    (void)seat.step(slice(q, kQueryWidth, 0, kPrefix), slice(k, kWidth, 0, kPrefix),
                    slice(v, kWidth, 0, kPrefix), kPrefix);
    if (one_transaction)
        return seat.step(slice(q, kQueryWidth, kPrefix, rows), slice(k, kWidth, kPrefix, rows),
                         slice(v, kWidth, kPrefix, rows), rows);
    std::vector<float> result;
    for (int row = kPrefix; row < total; ++row)
    {
        const auto out = seat.step(slice(q, kQueryWidth, row, 1), slice(k, kWidth, row, 1),
                                   slice(v, kWidth, row, 1), 1);
        result.insert(result.end(), out.begin(), out.end());
    }
    return result;
}

void expectVerifierRowsEqualSerialDecode(KVStorageFormat format)
{
    for (int rows = 1; rows <= kMaxVerifierRows; ++rows)
    {
        SCOPED_TRACE(rows);
        const auto grouped = verifierRows(format, rows, true);
        const auto serial = verifierRows(format, rows, false);
        ASSERT_EQ(grouped.size(), serial.size());
        for (std::size_t i = 0; i < grouped.size(); ++i)
            if (std::bit_cast<std::uint32_t>(grouped[i]) != std::bit_cast<std::uint32_t>(serial[i]))
                FAIL() << "verifier row " << i / kQueryWidth << " differs from its serial decode (float "
                       << i % kQueryWidth << ")";
    }
}
} // namespace

class PooledVerifierRowsDecodeEquivalence : public testing::TestWithParam<KVStorageFormat>
{
};

/** @test Every verifier row equals its serial one-row decode. */
TEST_P(PooledVerifierRowsDecodeEquivalence, RowsEqualSerialDecode) { expectVerifierRowsEqualSerialDecode(GetParam()); }

INSTANTIATE_TEST_SUITE_P(EveryCodec, PooledVerifierRowsDecodeEquivalence,
    testing::Values(KVStorageFormat::FP32, KVStorageFormat::FP16, KVStorageFormat::Q8_1, KVStorageFormat::Q16_1,
        KVStorageFormat::TQ4, KVStorageFormat::TQ8),
    [](const auto &info) { return std::string(KVStorageFormatName(info.param)); });
} // namespace llaminar2
