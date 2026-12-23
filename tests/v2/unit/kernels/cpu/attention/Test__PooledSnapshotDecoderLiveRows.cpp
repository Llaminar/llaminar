/**
 * @file Test__PooledSnapshotDecoderLiveRows.cpp
 * @brief Pooled single-request attention works on the live rows, never the Q/output bank capacity.
 *
 * Regression for a production defect: `compute_pooled_snapshot_decoder` took
 * its query row count from the arena Q tensor's capacity. On a model whose
 * arena Q bank is larger than the rows a request appended (Qwen3.5: 1024
 * rows), `q16_1` refused every forward and `fp32` attended capacity rows that
 * were never live.
 *
 * The contract proven here, through the production `AttentionComputeStage`
 * and `PooledKVAppendStage` over a real PMA-admitted packed instance:
 *  - the Q and output banks are oversized arena-style tensors (capacity rows
 *    beyond the live rows, filled with sentinel bits);
 *  - a request appends a partial first page, then a continued chunk that
 *    crosses a page boundary, then one decode row;
 *  - every live output row is byte-identical to the serial ring program
 *    (KVCacheAppendStage + compute_tensor over the ring cache) for the same
 *    rows, for every codec of a CPU cache;
 *  - output rows past the live rows keep their sentinel bits, and the query
 *    bank is not modified.
 *
 * Device-free; no model.
 */
#include "execution/compute_stages/stages/AttentionComputeStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/compute_stages/stages/PooledKVAppendStage.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "kernels/cpu/CPURingKVCache.h"
#include "kernels/cpu/attention/CPUFlashAttentionKernelT.h"
#include "planning/PagedKVInstance.h"
#include "tensors/TensorFactory.h"
#include "utils/MPIContext.h"

#include "../../../../utils/PagedKVTestPools.h"
#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace llaminar2
{
namespace
{
constexpr int kDimension = 64;
constexpr int kKVHeads = 2;
constexpr int kQueryHeads = 4;
constexpr int kWidth = kDimension * kKVHeads;
constexpr int kQueryWidth = kDimension * kQueryHeads;
constexpr int kPage = 8;
constexpr int kChunk = 16;
constexpr int kContext = 32;
/// Arena capacity of the Q/output banks; far more than any live step here.
constexpr int kBankRows = 64;
/// Partial first page, a continued chunk crossing a page boundary, one decode row.
constexpr std::array kSteps{11, 5, 1};
constexpr std::uint32_t kSentinel = 0x7fc0dead; // quiet NaN with a recognisable payload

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

/** @brief Test participant using the actual CPU stage and tensor contracts. */
struct Participant
{
    const DeviceId cpu = DeviceId::cpu();
    MPIContext mpi{0, 1, MPI_COMM_WORLD};
    CPUDeviceContext context{cpu};
    TensorFactory factory{mpi};

    /** @brief FP32 tensor of exactly @p rows rows copied from @p data. */
    std::unique_ptr<FP32Tensor> exact(std::span<const float> data, int width)
    {
        auto result = factory.createFP32({data.size() / width, static_cast<std::size_t>(width)}, cpu);
        std::memcpy(result->mutable_data(), data.data(), data.size_bytes());
        return result;
    }

    /** @brief Arena-style bank of kBankRows rows: @p live first, sentinel bits after. */
    std::unique_ptr<FP32Tensor> oversized(std::span<const float> live, int width)
    {
        auto result = factory.createFP32({static_cast<std::size_t>(kBankRows), static_cast<std::size_t>(width)}, cpu);
        auto *data = result->mutable_data();
        for (std::size_t i = 0; i < static_cast<std::size_t>(kBankRows) * width; ++i)
            data[i] = std::bit_cast<float>(kSentinel);
        std::memcpy(data, live.data(), live.size_bytes());
        return result;
    }
};

/** @brief One request's projection banks for every step. */
struct Request
{
    int total = 0;
    std::vector<float> q, k, v;
};

Request makeRequest()
{
    Request request;
    for (int rows : kSteps)
        request.total += rows;
    request.q = bank(static_cast<std::size_t>(request.total) * kQueryWidth, 0x1234567u);
    request.k = bank(static_cast<std::size_t>(request.total) * kWidth, 0x89abcdefu);
    request.v = bank(static_cast<std::size_t>(request.total) * kWidth, 0x0badf00du);
    return request;
}

/** @brief A codec, and the ring cache that serves as its oracle. */
struct Codec
{
    KVStorageFormat format;
    ActivationPrecision ring;
    KVCacheLayoutMode layout = KVCacheLayoutMode::POSITION_MAJOR;
    /** @return The rotations of tq4 and tq values, or null. */
    const TurboQuantContext *rotations() const
    {
        static const TurboQuantContext shared(kDimension);
        return format == KVStorageFormat::TQ4 || format == KVStorageFormat::TQ8 ? &shared : nullptr;
    }
};

/** @brief Serial ring oracle: exact-size Q per step, ring append, native ring attention. */
std::vector<float> runRing(const Request &request, const Codec &codec)
{
    Participant fx;
    const auto cache = createCPURingKVCache(codec.ring, fx.mpi, 1, 1, kContext, kKVHeads, kDimension, fx.cpu,
        codec.layout, codec.rotations());
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> attention;
    std::vector<float> result;
    int at = 0;
    for (const int rows : kSteps)
    {
        auto q = fx.exact(std::span(request.q).subspan(at * kQueryWidth, rows * kQueryWidth), kQueryWidth);
        auto k = fx.exact(std::span(request.k).subspan(at * kWidth, rows * kWidth), kWidth);
        auto v = fx.exact(std::span(request.v).subspan(at * kWidth, rows * kWidth), kWidth);
        auto out = fx.factory.createFP32({static_cast<std::size_t>(rows), kQueryWidth}, fx.cpu);
        KVCacheAppendStage::Params append;
        append.device_id = fx.cpu;
        append.K = k.get();
        append.V = v.get();
        append.kv_cache = cache.get();
        append.turboquant_ctx = codec.rotations();
        append.layer_idx = 0;
        append.seq_idx = 0;
        append.batch_size = 1;
        append.seq_len = append.num_tokens = rows;
        append.head_dim = kDimension;
        EXPECT_TRUE(KVCacheAppendStage(append).execute(&fx.context));
        const ITensor *key = nullptr, *value = nullptr;
        int visible = 0;
        EXPECT_TRUE(cache->get_kv(0, 0, &key, &value, &visible));
        EXPECT_EQ(visible, at + rows);
        attention::AttentionExecutionPolicy policy;
        if (codec.format == KVStorageFormat::Q8_1) policy.q81_hadamard = cache->q81HadamardPolicy();
        EXPECT_TRUE(attention.compute_tensor(q.get(), key, value, out.get(), 1, rows, visible,
            kQueryHeads, kKVHeads, kDimension, true, -1, nullptr, nullptr, nullptr, -1, 0, -1, -1, 0, policy));
        result.insert(result.end(), out->data(), out->data() + rows * kQueryWidth);
        at += rows;
    }
    return result;
}

/** @brief Packed stage with oversized arena Q/output banks; checks guards after every step. */
std::vector<float> runPackedWithArenaBanks(const Request &request, const Codec &codec)
{
    Participant fx;
    constexpr std::size_t available = 4u << 20;
    const PhysicalMemoryResource resource{0, fx.cpu, available, available};
    const auto plan = test::planServingKV(PhysicalMemoryBOMBuilder(resource).build(), {}, {kPage, kChunk},
        1, kContext, 1, kKVHeads, kDimension, codec.format);
    EXPECT_TRUE(plan.has_value());
    if (!plan)
        return {};
    PhysicalMemoryPlanBuilder admitted;
    admitted.add(resource, PhysicalMemoryOwner::KVCache, plan->total_bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(admitted.build()), 0);
    auto instance = PagedKVInstance::create(authority, *plan, fx.cpu);
    EXPECT_TRUE(instance.has_value());
    if (!instance)
        return {};
    auto &forward = instance->forwardSeat(0);
    forward.open(7);
    std::vector<float> result;
    int at = 0;
    for (const int rows : kSteps)
    {
        SCOPED_TRACE(rows);
        EXPECT_TRUE(forward.prepare(rows));
        auto k = fx.exact(std::span(request.k).subspan(at * kWidth, rows * kWidth), kWidth);
        auto v = fx.exact(std::span(request.v).subspan(at * kWidth, rows * kWidth), kWidth);
        PooledKVAppendStage::Params append;
        append.device_id = fx.cpu;
        append.K = k.get();
        append.V = v.get();
        append.forward = &forward;
        append.layer_idx = 0;
        append.live_rows = rows;
        append.turboquant_ctx = codec.rotations();
        EXPECT_TRUE(PooledKVAppendStage(append).execute(&fx.context));

        const auto live_q = std::span(request.q).subspan(at * kQueryWidth, rows * kQueryWidth);
        auto q = fx.oversized(live_q, kQueryWidth);
        auto out = fx.oversized({}, kQueryWidth);
        const std::vector<float> q_before(q->data(), q->data() + kBankRows * kQueryWidth);
        AttentionComputeStage::Params attention;
        attention.device_id = fx.cpu;
        attention.Q = q.get();
        attention.output = out.get();
        attention.batch_size = 1;
        attention.seq_len = rows;
        attention.kv_len = at + rows;
        attention.n_heads = kQueryHeads;
        attention.n_kv_heads = kKVHeads;
        attention.head_dim = kDimension;
        attention.causal = true;
        attention.window_size = -1;
        attention.mpi_ctx = &fx.mpi;
        attention.pooled_forwards = {&forward};
        attention.pooled_layer = 0;
        EXPECT_TRUE(AttentionComputeStage(attention).execute(&fx.context))
            << "a live extent smaller than the arena bank must not be refused";
        forward.commit();
        EXPECT_EQ(forward.position(), at + rows);

        // The query bank is an input; the work never writes past the live
        // output rows, so the sentinel capacity rows survive bit for bit.
        EXPECT_EQ(std::memcmp(q->data(), q_before.data(), q_before.size() * sizeof(float)), 0);
        const auto *guard = reinterpret_cast<const std::uint32_t *>(out->data() + rows * kQueryWidth);
        std::size_t touched = 0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(kBankRows - rows) * kQueryWidth; ++i)
            touched += guard[i] != kSentinel;
        EXPECT_EQ(touched, 0u) << "output capacity rows past the live rows were written";
        result.insert(result.end(), out->data(), out->data() + rows * kQueryWidth);
        at += rows;
    }
    return result;
}

/** @brief Byte comparison with the first differing float index for diagnostics. */
void expectSameBytes(const std::vector<float> &got, const std::vector<float> &want)
{
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < got.size(); ++i)
        if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(want[i]))
            FAIL() << "first differing output float " << i << " (row " << i / kQueryWidth << ")";
}
} // namespace

class PooledSnapshotDecoderLiveRows : public testing::TestWithParam<Codec>
{
};

/** @test Live rows equal the serial ring and capacity rows stay untouched. */
TEST_P(PooledSnapshotDecoderLiveRows, ArenaBanksMatchSerialRing)
{
    const auto request = makeRequest();
    expectSameBytes(runPackedWithArenaBanks(request, GetParam()), runRing(request, GetParam()));
}

INSTANTIATE_TEST_SUITE_P(EveryCodec, PooledSnapshotDecoderLiveRows,
    testing::Values(Codec{KVStorageFormat::FP32, ActivationPrecision::FP32},
        Codec{KVStorageFormat::FP16, ActivationPrecision::FP16},
        Codec{KVStorageFormat::Q8_1, ActivationPrecision::Q8_1},
        Codec{KVStorageFormat::Q16_1, ActivationPrecision::Q16_1, KVCacheLayoutMode::HEAD_MAJOR},
        Codec{KVStorageFormat::TQ4, ActivationPrecision::TQ4},
        Codec{KVStorageFormat::TQ8, ActivationPrecision::TQ8}),
    [](const auto &info) { return std::string(KVStorageFormatName(info.param.format)); });
} // namespace llaminar2
