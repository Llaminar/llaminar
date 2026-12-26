/**
 * @file Test__PooledGroupDecode.cpp
 * @brief Requests that decode together get the bytes that each of them gets alone.
 *
 * A decode step computes the attention of all running requests in one call. The
 * call may give every thread a complete request or put all threads on one
 * request after the other. Neither that choice, nor the thread count, nor the
 * lengths of the other requests may change a request's output. The histories
 * here end inside, on and after a page and a canonical span of 256 rows. A
 * verifier computes several rows of every request in the same way.
 *
 * Device-free; no model.
 */
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "kernels/cpu/attention/CPUFlashAttentionKernelT.h"
#include "kernels/cpu/turboquant/TurboQuantContext.h"
#include "planning/PagedKVInstance.h"
#include "tensors/TensorFactory.h"
#include "utils/MPIContext.h"

#include "../../../../utils/PagedKVTestPools.h"
#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <omp.h>
#include <optional>
#include <tuple>
#include <vector>

namespace llaminar2
{
namespace
{
constexpr int kDimension = 64;
constexpr int kKVHeads = 2;
constexpr int kQueryHeads = 6;
constexpr int kWidth = kDimension * kKVHeads;
constexpr int kQueryWidth = kDimension * kQueryHeads;
constexpr int kPage = 16;
constexpr int kChunk = 64;
constexpr int kContext = 1040;
const std::vector<int> kHistories{1, 15, 16, 17, 255, 256, 257, 600, 1025};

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

/** @brief One seat per history, each with a different prompt, and the rows of the step staged. */
class PooledGroupDecode : public testing::TestWithParam<std::tuple<KVStorageFormat, int>>
{
protected:
    void SetUp() override
    {
        const auto format = std::get<0>(GetParam());
        static const TurboQuantContext shared(kDimension);
        const auto *rotations = format == KVStorageFormat::TQ4 || format == KVStorageFormat::TQ8 ? &shared : nullptr;
        constexpr std::size_t available = 128u << 20;
        const PhysicalMemoryResource resource{0, cpu_, available, available};
        const auto plan = test::planServingKV(PhysicalMemoryBOMBuilder(resource).build(), {}, {kPage, kChunk},
            static_cast<int>(kHistories.size()), kContext, 1, kKVHeads, kDimension, format);
        ASSERT_TRUE(plan);
        PhysicalMemoryPlanBuilder admitted;
        admitted.add(resource, PhysicalMemoryOwner::KVCache, plan->total_bytes);
        instance_ = PagedKVInstance::create(std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(admitted.build()), 0), *plan, cpu_);
        ASSERT_TRUE(instance_);
        for (std::size_t request = 0; request < kHistories.size(); ++request)
        {
            auto &seat = instance_->forwardSeat(request);
            seat.open(request + 1);
            const int total = kHistories[request] - 1 + rows_;
            const auto rows = bank(static_cast<std::size_t>(total) * kWidth, 77 + static_cast<std::uint32_t>(request));
            for (int at = 0; at < total;)
            {
                // The last rows are the step of this request.
                const int left = kHistories[request] - 1 - at;
                const int step = left > 0 ? std::min(left, kChunk) : rows_;
                ASSERT_TRUE(seat.prepare(step));
                const auto part = std::span(rows).subspan(static_cast<std::size_t>(at) * kWidth, static_cast<std::size_t>(step) * kWidth);
                seat.writeLayer({0}, part, part, nullptr, rotations);
                at += step;
                if (at == total) break;
                ASSERT_TRUE(seat.consumeLayer({0}, [](const auto &) { return true; }));
                seat.commit();
            }
            seats_.push_back(&seat);
        }
        query_ = factory_.createFP32({kHistories.size() * static_cast<std::size_t>(rows_), static_cast<std::size_t>(kQueryWidth)}, cpu_);
        const auto queries = bank(kHistories.size() * own_, 5);
        std::memcpy(query_->mutable_data(), queries.data(), queries.size() * sizeof(float));
    }
    void TearDown() override
    {
        omp_set_num_threads(threads_);
        for (auto *seat : seats_) seat->clear();
    }

    /** @brief Compute the step of the given requests in one call. */
    std::vector<float> decode(const std::vector<std::size_t> &requests)
    {
        const auto rows = requests.size() * static_cast<std::size_t>(rows_);
        auto query = factory_.createFP32({rows, static_cast<std::size_t>(kQueryWidth)}, cpu_);
        auto output = factory_.createFP32({rows, static_cast<std::size_t>(kQueryWidth)}, cpu_);
        std::vector<PooledKVBlockForward *> members;
        std::vector<int> positions;
        for (std::size_t row = 0; row < requests.size(); ++row)
        {
            std::memcpy(query->mutable_data() + row * own_, query_->data() + requests[row] * own_, own_ * sizeof(float));
            members.push_back(seats_[requests[row]]);
            positions.push_back(seats_[requests[row]]->position());
        }
        std::vector<PooledKVBlockForward::PooledKVReadViewLease> reads(requests.size());
        std::vector<PagedKVReadView> views(requests.size());
        bool computed = false;
        // The step stays open, so that the same rows can be decoded again.
        (void)PooledKVBlockForward::consumeLayerGroup({0}, members, reads, views, [&](std::span<const PagedKVReadView> ready) {
            std::vector<const PagedKVReadView *> pointers;
            for (const auto &view : ready) pointers.push_back(&view);
            computed = kernel_.compute_pooled_request_batch_decoder(query.get(), pointers.data(), positions.data(), output.get(),
                static_cast<int>(requests.size()), kQueryHeads, kKVHeads, kDimension, true, -1, 0, 0, {});
            return false;
        });
        EXPECT_TRUE(computed);
        return {output->data(), output->data() + requests.size() * own_};
    }

    const int rows_ = std::get<1>(GetParam()); ///< New rows of every request.
    const std::size_t own_ = static_cast<std::size_t>(rows_) * kQueryWidth;
    const DeviceId cpu_ = DeviceId::cpu();
    const int threads_ = omp_get_max_threads();
    MPIContext mpi_{0, 1, MPI_COMM_WORLD};
    TensorFactory factory_{mpi_};
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> kernel_;
    std::optional<PagedKVInstance> instance_;
    std::vector<PooledKVBlockForward *> seats_;
    std::unique_ptr<FP32Tensor> query_;
};
} // namespace

/** @test Every group size and thread count gives each request the bytes it gets alone. */
TEST_P(PooledGroupDecode, EveryRequestDecodesAsIfAlone)
{
    omp_set_num_threads(1);
    std::vector<std::vector<float>> alone;
    for (std::size_t request = 0; request < kHistories.size(); ++request) alone.push_back(decode({request}));
    for (const int threads : {1, 2, 3, 5, 8, 16})
    {
        omp_set_num_threads(threads);
        for (std::size_t size = 1; size <= kHistories.size(); ++size)
        {
            SCOPED_TRACE(testing::Message() << threads << " threads, " << size << " requests");
            std::vector<std::size_t> group;
            for (std::size_t i = 0; i < size; ++i) group.push_back((i * 4 + static_cast<std::size_t>(threads)) % kHistories.size());
            const auto together = decode(group);
            for (std::size_t row = 0; row < size; ++row)
                EXPECT_EQ(std::memcmp(together.data() + row * own_, alone[group[row]].data(), own_ * sizeof(float)), 0)
                    << "request with " << kHistories[group[row]] << " rows";
        }
    }
}

INSTANTIATE_TEST_SUITE_P(EveryCodec, PooledGroupDecode,
    testing::Combine(testing::Values(KVStorageFormat::FP32, KVStorageFormat::FP16, KVStorageFormat::Q8_1, KVStorageFormat::Q16_1,
        KVStorageFormat::TQ4, KVStorageFormat::TQ8), testing::Values(1, 3)),
    [](const auto &info) { return std::string(KVStorageFormatName(std::get<0>(info.param))) + "_" + std::to_string(std::get<1>(info.param)); });
} // namespace llaminar2
