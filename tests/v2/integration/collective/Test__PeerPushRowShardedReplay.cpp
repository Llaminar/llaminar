/**
 * @file Test__PeerPushRowShardedReplay.cpp
 * @brief Captured-graph replay proof for row-sharded PeerPush collectives (Sequence-Parallel HC, 0-ULP).
 *
 * Exercises production LocalTPContext::peerPushReduceScatterRowsOnStream (FP32 & FP32ViaFP16),
 * peerPushAllGatherRowsFP32OnStream (H and 4H widths), and peerPushBroadcastLastRowFP32OnStream
 * interleaved with ordinary allreduceOnStream inside ONE retained captured GPU graph replayed
 * across dynamic live row counts L in {512, 83, 64, 17, 1, 0, 255, 512}.
 *
 * Proves:
 *   1. Exact bit-identity (memcmp == 0) of ReduceScatterRows FP32 & FP32ViaFP16 vs PeerPush AllReduce.
 *   2. Exact bitwise uint32 identity (including NaNs, -0.0f, subnormals) of AllGatherRowsFP32 & BroadcastLastRowFP32.
 *   3. Exact live-only payload byte extents (zero allocation-capacity padding sent for partial/empty L).
 *   4. Untouched inactive tails [L, M) and race-free interleaving with ordinary PeerPush AllReduce.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "collective/LocalTPContext.h"
#include "collective/RankOrderedPeerPushOptIn.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"
#include "planning/CollectiveMemoryEstimator.h"
#include "tensors/Tensors.h"
#include "utils/MPIContext.h"

using namespace llaminar2;

namespace
{
    void require(bool ok, const char *message)
    {
        if (!ok)
            throw std::runtime_error(message);
    }

    float recordedFloat(int replay, int rank, std::size_t row, std::size_t col) noexcept
    {
        const std::uint32_t h = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(replay + 1) * 0x9e3779b9u) ^
            (static_cast<std::uint64_t>(rank + 3) * 0x85ebca6bu) ^
            (static_cast<std::uint64_t>(row + 7) * 0xc2b2ae35u) ^
            (static_cast<std::uint64_t>(col + 11) * 0x27d4eb2fu));
        const int signed_v = static_cast<int>(h & 0x3ffu) - 512;
        return static_cast<float>(signed_v) * 0.001953125f + static_cast<float>(rank - 1) * 0.03125f;
    }

    std::uint32_t recordedRawWord(int replay, std::size_t row, std::size_t col) noexcept
    {
        if (col < 8u && row == 0u)
        {
            static constexpr std::array<std::uint32_t, 8> kSpecial{
                0x7f800001u, 0x7fc12345u, 0x80000000u, 0x00000001u,
                0x7f7fffffu, 0xff800000u, 0xffffffffu, 0x00000000u};
            return kSpecial[(col + static_cast<std::size_t>(replay)) % kSpecial.size()];
        }
        const std::uint32_t x = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(replay + 5) * 0x9e3779b9u) ^
            (static_cast<std::uint64_t>(row + 1) * 0x85ebca6bu) ^
            (static_cast<std::uint64_t>(col + 1) * 0xc2b2ae35u));
        return x ^ (x >> 16);
    }

    void runPeerPushRowShardedCapturedReplay(DeviceId first, int degree)
    {
        auto *backend = getBackendFor(first);
        ASSERT_NE(backend, nullptr);
        if (backend->deviceCount() < degree)
            GTEST_SKIP() << "Requires " << degree << " native GPUs";

        if (const auto mpi = MPIContextFactory::global())
            (void)mpi->clusterInventory();

        std::vector<DeviceId> devices;
        std::vector<GlobalDeviceAddress> endpoints;
        devices.reserve(degree);
        endpoints.reserve(degree);
        for (int i = 0; i < degree; ++i)
        {
            devices.push_back(first.is_cuda() ? DeviceId::cuda(i) : DeviceId::rocm(i));
            endpoints.push_back(first.is_cuda() ? GlobalDeviceAddress::cuda(i) : GlobalDeviceAddress::rocm(i));
        }

        const auto collective_backend = first.is_cuda()
            ? CollectiveBackendType::NCCL
            : CollectiveBackendType::RCCL;
        auto tp = createLocalTPContext(
            std::move(endpoints), {}, collective_backend, RankOrderedQuotePolicy::MeasuredDomain);
        ASSERT_NE(tp, nullptr);

        constexpr std::size_t kMaxPeerPushElements = 262144u;
        const auto bom = CollectiveMemoryEstimator::localTP(1, kMaxPeerPushElements, collective_backend);
        const auto quote = tp->rankOrderedResources();

        PhysicalMemoryPlanBuilder plan;
        std::size_t host_bytes = 0u;
        for (int i = 0; i < degree; ++i)
        {
            std::size_t dev_bytes = bom.perDeviceBytes() +
                CollectiveMemoryEstimator::nativePipelineBoundaryBytes(collective_backend);
            for (const auto &item : quote)
            {
                if (item.device == devices[i])
                {
                    dev_bytes += item.device_bytes;
                    host_bytes += item.hostBytes();
                }
            }
            plan.add({0, devices[i], dev_bytes, dev_bytes}, PhysicalMemoryOwner::LocalCollective, dev_bytes);
        }
        if (host_bytes > 0u)
            plan.add({0, DeviceId::cpu(), host_bytes, host_bytes}, PhysicalMemoryOwner::LocalCollective, host_bytes);

        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
        ASSERT_TRUE(tp->reserveCollectiveResources(
            bom.backend_payload_capacity_bytes, bom.fp16_scratch_elements, authority));
        if (!tp->supportsPeerPushRowShardedOnStream())
            GTEST_SKIP() << "Direct P2P PeerPush not ready on this topology";

        constexpr std::size_t kRows = 512u;
        constexpr std::size_t kCols = 2560u;
        constexpr std::size_t kTrunkCols = 10240u;
        constexpr std::size_t kGateCols = 4u;
        const std::size_t kLocalRows = static_cast<std::size_t>(
            qwen4ExpSPLocalRowCapacity(static_cast<int>(kRows), degree));
        const std::array<int, 8> kReplayLiveRows{512, 83, 64, 17, 1, 0, 255, 512};

        std::barrier rendezvous(degree);
        std::vector<std::exception_ptr> errors(degree);
        std::vector<std::thread> threads(degree);

        for (int participant = 0; participant < degree; ++participant)
        {
            threads[participant] = std::thread([&, participant]
            {
                try
                {
                    const auto device = devices[participant];
                    auto &gpu = GPUDeviceContextPool::instance().getContext(device);
                    gpu.submitAndWait([&]
                    {
                        void *const stream = gpu.getOrCreateAuxiliaryStream("peer_push_row_sharded_replay");

                        FP32Tensor rs_in_fp32({kRows, kCols}, device);
                        FP32Tensor rs_out_fp32({kLocalRows, kCols}, device);
                        FP32Tensor ref_ar_fp32({kRows, kCols}, device);

                        FP32Tensor rs_in_fp16({kRows, kCols}, device);
                        FP32Tensor rs_out_fp16({kLocalRows, kCols}, device);
                        FP32Tensor ref_ar_fp16({kRows, kCols}, device);

                        FP32Tensor ag_in({kLocalRows, kCols}, device);
                        FP32Tensor ag_out({kRows, kCols}, device);

                        FP32Tensor trunk_shard({kLocalRows, kTrunkCols}, device);
                        FP32Tensor trunk_row0({kTrunkCols}, device);
                        FP32Tensor gates_shard({kLocalRows, kGateCols}, device);
                        FP32Tensor gates_row0({kGateCols}, device);

                        INT32Tensor live_rows_dev({1}, std::vector<std::int32_t>{static_cast<std::int32_t>(kRows)});
                        // 8 uint64 counters (payload + metadata for 4 ops) stored as 16 INT32 words.
                        INT32Tensor counters_dev({16}, std::vector<std::int32_t>(16, 0));

                        for (auto *t : std::array<TensorBase *, 14>{
                                 &rs_in_fp32, &rs_out_fp32, &ref_ar_fp32,
                                 &rs_in_fp16, &rs_out_fp16, &ref_ar_fp16,
                                 &ag_in, &ag_out, &trunk_shard, &trunk_row0,
                                 &gates_shard, &gates_row0, &live_rows_dev, &counters_dev})
                            require(t->ensureOnDevice(device, stream), "upload tensor failed");
                        require(gpu.synchronizeStreamChecked(stream), "initial sync failed");

                        auto *live_ptr = static_cast<const std::int32_t *>(live_rows_dev.gpu_data_ptr());
                        auto *ctr_u64 = static_cast<unsigned long long *>(counters_dev.gpu_data_ptr());

                        // Capture ONE retained graph interleaving ordinary AllReduce and all 4 row-sharded PeerPush ops.
                        auto capture = gpu.createGraphCapture(stream);
                        rendezvous.arrive_and_wait();
                        {
                            GraphCaptureGuard capture_scope;
                            require(capture->beginCapture(), "beginCapture failed");

                            require(tp->allreduceOnStream(
                                        &ref_ar_fp32, "ref_ar_fp32", kRows * kCols, stream, "fp32"),
                                    "captured ref_ar_fp32 failed");
                            require(tp->peerPushReduceScatterRowsOnStream(
                                        static_cast<const float *>(rs_in_fp32.gpu_data_ptr()),
                                        static_cast<float *>(rs_out_fp32.gpu_data_ptr()),
                                        live_ptr, kRows, kCols, /*via_fp16=*/false,
                                        participant, stream, "rs_rows_fp32",
                                        ctr_u64 + 0, ctr_u64 + 1),
                                    "captured rs_rows_fp32 failed");

                            require(tp->allreduceOnStream(
                                        &ref_ar_fp16, "ref_ar_fp16", kRows * kCols, stream, "fp16"),
                                    "captured ref_ar_fp16 failed");
                            require(tp->peerPushReduceScatterRowsOnStream(
                                        static_cast<const float *>(rs_in_fp16.gpu_data_ptr()),
                                        static_cast<float *>(rs_out_fp16.gpu_data_ptr()),
                                        live_ptr, kRows, kCols, /*via_fp16=*/true,
                                        participant, stream, "rs_rows_fp16",
                                        ctr_u64 + 2, ctr_u64 + 3),
                                    "captured rs_rows_fp16 failed");

                            require(tp->peerPushAllGatherRowsFP32OnStream(
                                        static_cast<const float *>(ag_in.gpu_data_ptr()),
                                        static_cast<float *>(ag_out.gpu_data_ptr()),
                                        live_ptr, kRows, kCols,
                                        participant, stream, "ag_rows_fp32",
                                        ctr_u64 + 4, ctr_u64 + 5),
                                    "captured ag_rows_fp32 failed");

                            require(tp->peerPushBroadcastLastRowFP32OnStream(
                                        static_cast<const float *>(trunk_shard.gpu_data_ptr()),
                                        static_cast<float *>(trunk_row0.gpu_data_ptr()),
                                        kTrunkCols,
                                        static_cast<const float *>(gates_shard.gpu_data_ptr()),
                                        static_cast<float *>(gates_row0.gpu_data_ptr()),
                                        kGateCols,
                                        live_ptr, kRows,
                                        participant, stream, "bcast_last_row",
                                        ctr_u64 + 6, ctr_u64 + 7),
                                    "captured bcast_last_row failed");

                            require(capture->endCapture(), "endCapture failed");
                        }
                        require(capture->instantiate(), "instantiate failed");
                        rendezvous.arrive_and_wait();

                        std::vector<float> h_in(kRows * kCols);
                        std::vector<float> h_rs_fp32_out(kLocalRows * kCols);
                        std::vector<float> h_ref_fp32_out(kRows * kCols);
                        std::vector<float> h_rs_fp16_out(kLocalRows * kCols);
                        std::vector<float> h_ref_fp16_out(kRows * kCols);
                        std::vector<std::uint32_t> h_ag_in(kLocalRows * kCols);
                        std::vector<std::uint32_t> h_ag_out(kRows * kCols);
                        std::vector<std::uint32_t> h_ag_poison(kRows * kCols);
                        std::vector<std::uint32_t> h_trunk_in(kLocalRows * kTrunkCols);
                        std::vector<std::uint32_t> h_trunk_out(kTrunkCols);
                        std::vector<std::uint32_t> h_gates_in(kLocalRows * kGateCols);
                        std::vector<std::uint32_t> h_gates_out(kGateCols);
                        std::array<unsigned long long, 8> h_counters{};

                        for (int replay = 0; replay < static_cast<int>(kReplayLiveRows.size()); ++replay)
                        {
                            const int L = kReplayLiveRows[static_cast<std::size_t>(replay)];
                            const auto own_slice = computeQwen4ExpSPRowSlice(L, participant, degree);
                            const std::uint32_t poison = 0xdead0000u | static_cast<std::uint32_t>(replay << 4) | static_cast<std::uint32_t>(participant);

                            for (std::size_t r = 0; r < kRows; ++r)
                                for (std::size_t c = 0; c < kCols; ++c)
                                    h_in[r * kCols + c] = recordedFloat(replay, participant, r, c);

                            std::fill(h_ag_in.begin(), h_ag_in.end(), poison);
                            for (int lr = 0; lr < own_slice.row_count; ++lr)
                            {
                                const std::size_t gr = static_cast<std::size_t>(own_slice.row_start + lr);
                                for (std::size_t c = 0; c < kCols; ++c)
                                    h_ag_in[static_cast<std::size_t>(lr) * kCols + c] = recordedRawWord(replay, gr, c);
                            }
                            std::fill(h_ag_poison.begin(), h_ag_poison.end(), poison);

                            std::fill(h_trunk_in.begin(), h_trunk_in.end(), poison);
                            std::fill(h_gates_in.begin(), h_gates_in.end(), poison);
                            for (int lr = 0; lr < own_slice.row_count; ++lr)
                            {
                                const std::size_t gr = static_cast<std::size_t>(own_slice.row_start + lr);
                                for (std::size_t c = 0; c < kTrunkCols; ++c)
                                    h_trunk_in[static_cast<std::size_t>(lr) * kTrunkCols + c] = recordedRawWord(replay + 10, gr, c);
                                for (std::size_t c = 0; c < kGateCols; ++c)
                                    h_gates_in[static_cast<std::size_t>(lr) * kGateCols + c] = recordedRawWord(replay + 20, gr, c);
                            }

                            std::vector<std::uint32_t> zero_ctrs(16, 0u);
                            std::vector<std::uint32_t> poison_trunk0(kTrunkCols, poison);
                            std::vector<std::uint32_t> poison_gates0(kGateCols, poison);

                            require(backend->hostToDeviceOnStream(rs_in_fp32.gpu_data_ptr(), h_in.data(), h_in.size() * sizeof(float), participant, stream), "h2d rs_in_fp32");
                            require(backend->hostToDeviceOnStream(ref_ar_fp32.gpu_data_ptr(), h_in.data(), h_in.size() * sizeof(float), participant, stream), "h2d ref_ar_fp32");
                            require(backend->hostToDeviceOnStream(rs_in_fp16.gpu_data_ptr(), h_in.data(), h_in.size() * sizeof(float), participant, stream), "h2d rs_in_fp16");
                            require(backend->hostToDeviceOnStream(ref_ar_fp16.gpu_data_ptr(), h_in.data(), h_in.size() * sizeof(float), participant, stream), "h2d ref_ar_fp16");
                            require(backend->hostToDeviceOnStream(ag_in.gpu_data_ptr(), h_ag_in.data(), h_ag_in.size() * sizeof(std::uint32_t), participant, stream), "h2d ag_in");
                            require(backend->hostToDeviceOnStream(ag_out.gpu_data_ptr(), h_ag_poison.data(), h_ag_poison.size() * sizeof(std::uint32_t), participant, stream), "h2d ag_out poison");
                            require(backend->hostToDeviceOnStream(trunk_shard.gpu_data_ptr(), h_trunk_in.data(), h_trunk_in.size() * sizeof(std::uint32_t), participant, stream), "h2d trunk_shard");
                            require(backend->hostToDeviceOnStream(trunk_row0.gpu_data_ptr(), poison_trunk0.data(), poison_trunk0.size() * sizeof(std::uint32_t), participant, stream), "h2d trunk_row0 poison");
                            require(backend->hostToDeviceOnStream(gates_shard.gpu_data_ptr(), h_gates_in.data(), h_gates_in.size() * sizeof(std::uint32_t), participant, stream), "h2d gates_shard");
                            require(backend->hostToDeviceOnStream(gates_row0.gpu_data_ptr(), poison_gates0.data(), poison_gates0.size() * sizeof(std::uint32_t), participant, stream), "h2d gates_row0 poison");
                            require(backend->hostToDeviceOnStream(live_rows_dev.gpu_data_ptr(), &L, sizeof(L), participant, stream), "h2d live_rows");
                            require(backend->hostToDeviceOnStream(counters_dev.gpu_data_ptr(), zero_ctrs.data(), zero_ctrs.size() * sizeof(std::uint32_t), participant, stream), "h2d counters");
                            require(gpu.synchronizeStreamChecked(stream), "pre-replay sync failed");

                            rendezvous.arrive_and_wait();
                            require(capture->launchOnStream(stream), "graph replay failed");
                            require(gpu.synchronizeStreamChecked(stream), "post-replay sync failed");

                            require(backend->deviceToHostOnStream(h_rs_fp32_out.data(), rs_out_fp32.gpu_data_ptr(), h_rs_fp32_out.size() * sizeof(float), participant, stream), "d2h rs_fp32");
                            require(backend->deviceToHostOnStream(h_ref_fp32_out.data(), ref_ar_fp32.gpu_data_ptr(), h_ref_fp32_out.size() * sizeof(float), participant, stream), "d2h ref_fp32");
                            require(backend->deviceToHostOnStream(h_rs_fp16_out.data(), rs_out_fp16.gpu_data_ptr(), h_rs_fp16_out.size() * sizeof(float), participant, stream), "d2h rs_fp16");
                            require(backend->deviceToHostOnStream(h_ref_fp16_out.data(), ref_ar_fp16.gpu_data_ptr(), h_ref_fp16_out.size() * sizeof(float), participant, stream), "d2h ref_fp16");
                            require(backend->deviceToHostOnStream(h_ag_out.data(), ag_out.gpu_data_ptr(), h_ag_out.size() * sizeof(std::uint32_t), participant, stream), "d2h ag_out");
                            require(backend->deviceToHostOnStream(h_trunk_out.data(), trunk_row0.gpu_data_ptr(), h_trunk_out.size() * sizeof(std::uint32_t), participant, stream), "d2h trunk_row0");
                            require(backend->deviceToHostOnStream(h_gates_out.data(), gates_row0.gpu_data_ptr(), h_gates_out.size() * sizeof(std::uint32_t), participant, stream), "d2h gates_row0");
                            require(backend->deviceToHostOnStream(h_counters.data(), counters_dev.gpu_data_ptr(), sizeof(h_counters), participant, stream), "d2h counters");
                            require(gpu.synchronizeStreamChecked(stream), "download sync failed");

                            // 1. ReduceScatterRows FP32 & FP16 must be 0-ULP bit-identical to PeerPush AllReduce.
                            if (own_slice.row_count > 0)
                            {
                                const std::size_t off = static_cast<std::size_t>(own_slice.row_start) * kCols;
                                const std::size_t bytes = static_cast<std::size_t>(own_slice.row_count) * kCols * sizeof(float);
                                if (std::memcmp(h_rs_fp32_out.data(), h_ref_fp32_out.data() + off, bytes) != 0)
                                    throw std::runtime_error("RS_FP32 bit mismatch replay=" + std::to_string(replay) + " L=" + std::to_string(L));
                                if (std::memcmp(h_rs_fp16_out.data(), h_ref_fp16_out.data() + off, bytes) != 0)
                                    throw std::runtime_error("RS_FP16 bit mismatch replay=" + std::to_string(replay) + " L=" + std::to_string(L));
                            }

                            // 2. AllGatherRowsFP32 must be bitwise exact on [0, L) and leave [L, M) untouched.
                            for (int gr = 0; gr < L; ++gr)
                            {
                                for (std::size_t c = 0; c < kCols; ++c)
                                {
                                    const std::uint32_t exp = recordedRawWord(replay, static_cast<std::size_t>(gr), c);
                                    if (h_ag_out[static_cast<std::size_t>(gr) * kCols + c] != exp)
                                        throw std::runtime_error("AG_FP32 bit mismatch replay=" + std::to_string(replay) + " L=" + std::to_string(L));
                                }
                            }
                            for (std::size_t gr = static_cast<std::size_t>(L); gr < kRows; ++gr)
                            {
                                for (std::size_t c = 0; c < kCols; ++c)
                                {
                                    if (h_ag_out[gr * kCols + c] != poison)
                                        throw std::runtime_error("AG_FP32 overwrote inactive tail replay=" + std::to_string(replay));
                                }
                            }

                            // 3. BroadcastLastRowFP32 must deliver exact row (L - 1) on every rank (or leave untouched if L == 0).
                            if (L > 0)
                            {
                                const std::size_t last_r = static_cast<std::size_t>(L - 1);
                                for (std::size_t c = 0; c < kTrunkCols; ++c)
                                    if (h_trunk_out[c] != recordedRawWord(replay + 10, last_r, c))
                                        throw std::runtime_error("BroadcastLastRow trunk mismatch replay=" + std::to_string(replay));
                                for (std::size_t c = 0; c < kGateCols; ++c)
                                    if (h_gates_out[c] != recordedRawWord(replay + 20, last_r, c))
                                        throw std::runtime_error("BroadcastLastRow gates mismatch replay=" + std::to_string(replay));
                            }
                            else
                            {
                                for (std::size_t c = 0; c < kTrunkCols; ++c)
                                    if (h_trunk_out[c] != poison)
                                        throw std::runtime_error("BroadcastLastRow touched output on L=0");
                            }

                            // 4. Exact live-only outgoing payload bytes (zero capacity padding).
                            const std::size_t rs_sent_elems = static_cast<std::size_t>(L - own_slice.row_count) * kCols;
                            const std::size_t ag_sent_elems = static_cast<std::size_t>(own_slice.row_count) * kCols * static_cast<std::size_t>(degree - 1);
                            const auto owner_last = locateQwen4ExpSPLastRow(L, degree);
                            const std::size_t bcast_sent_bytes = (L > 0 && participant == owner_last.owner_rank)
                                ? ((kTrunkCols + kGateCols) * sizeof(float) * static_cast<std::size_t>(degree - 1))
                                : 0u;
                            if (h_counters[0] != rs_sent_elems * sizeof(float))
                                throw std::runtime_error("RS_FP32 payload bytes mismatch L=" + std::to_string(L));
                            if (h_counters[2] != rs_sent_elems * 2u)
                                throw std::runtime_error("RS_FP16 payload bytes mismatch L=" + std::to_string(L));
                            if (h_counters[4] != ag_sent_elems * sizeof(float))
                                throw std::runtime_error("AG_FP32 payload bytes mismatch L=" + std::to_string(L));
                            if (h_counters[6] != bcast_sent_bytes)
                                throw std::runtime_error("BroadcastLastRow payload bytes mismatch L=" + std::to_string(L));
                        }
                    });
                }
                catch (...)
                {
                    errors[participant] = std::current_exception();
                }
            });
        }
        for (auto &t : threads)
            t.join();
        for (auto &e : errors)
            if (e)
                std::rethrow_exception(e);
    }
} // namespace

#ifdef HAVE_CUDA
TEST(Test__PeerPushRowShardedReplay, CUDA2)
{
    runPeerPushRowShardedCapturedReplay(DeviceId::cuda(0), 2);
}
#endif

#ifdef HAVE_ROCM
TEST(Test__PeerPushRowShardedReplay, ROCm2)
{
    runPeerPushRowShardedCapturedReplay(DeviceId::rocm(0), 2);
}

TEST(Test__PeerPushRowShardedReplay, ROCm4)
{
    runPeerPushRowShardedCapturedReplay(DeviceId::rocm(0), 4);
}
#endif
